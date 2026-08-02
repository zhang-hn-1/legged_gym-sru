from __future__ import annotations

import torch

from isaacgym.torch_utils import quat_rotate_inverse

from legged_gym.envs.rotunbot.target_point.rotunbot_target_depth import RotunbotTargetDepth
from legged_gym.envs.rotunbot.target_point.paper_sru_depth_encoder import (
    RotunbotPaperSRUDepthEncoder,
)


class RotunbotTargetPaperSRU(RotunbotTargetDepth):
    PAPER_SRU_PROPRIO_DIM = 13
    PAPER_SRU_IMAGE_SHAPE = (64, 5, 8)
    PAPER_SRU_IMAGE_DIM = 64 * 5 * 8
    PAPER_SRU_STEREO_IMAGE_DIM = 2 * PAPER_SRU_IMAGE_DIM
    PAPER_SRU_HEIGHT_DIM = 64 * 7 * 7
    PAPER_SRU_ACTOR_OBS_DIM = 13 + PAPER_SRU_STEREO_IMAGE_DIM
    PAPER_SRU_CRITIC_OBS_DIM = 13 + 1 + PAPER_SRU_HEIGHT_DIM + PAPER_SRU_STEREO_IMAGE_DIM

    def __init__(
        self,
        cfg,
        sim_params,
        physics_engine,
        sim_device,
        headless,
    ):
        self.paper_sru_depth_encoder = None
        self.paper_sru_depth_features = None

        super().__init__(
            cfg,
            sim_params,
            physics_engine,
            sim_device,
            headless,
        )

    def _get_paper_sru_depth_encoder(self):
        if self.paper_sru_depth_encoder is None:
            self.paper_sru_depth_encoder = (
                RotunbotPaperSRUDepthEncoder()
                .to(self.device)
            )
            self.paper_sru_depth_encoder.eval()

        return self.paper_sru_depth_encoder

    def _get_goal_position_world(self):
        candidate_names = (
            "target_positions",
            "target_pos",
            "target_position",
            "goal_positions",
            "goal_position",
            "commands",
        )

        for name in candidate_names:
            value = getattr(self, name, None)

            if not torch.is_tensor(value):
                continue

            if value.shape[0] != self.num_envs:
                continue

            if value.shape[-1] >= 3:
                return value[:, :3]

            if value.shape[-1] >= 2:
                goal = torch.zeros(
                    self.num_envs,
                    3,
                    device=self.device,
                    dtype=value.dtype,
                )
                goal[:, :2] = value[:, :2]
                goal[:, 2] = self.root_states[:, 2]
                return goal

        goal = self.root_states[:, :3].clone()
        return goal

    def _compute_paper_sru_proprio(self):
        goal_world = self._get_goal_position_world()
        goal_delta_world = goal_world - self.root_states[:, :3]

        goal_delta_body = quat_rotate_inverse(
            self.base_quat,
            goal_delta_world,
        )

        previous_actions = self.actions[:, :2]

        proprio = torch.cat(
            (
                goal_delta_body[:, :2],
                self.base_lin_vel,
                self.base_ang_vel,
                self.projected_gravity,
                previous_actions,
            ),
            dim=-1,
        )

        if proprio.shape != (
            self.num_envs,
            self.PAPER_SRU_PROPRIO_DIM,
        ):
            raise RuntimeError(
                "Paper-SRU proprio shape error: "
                + str(tuple(proprio.shape))
            )

        return proprio

    def _compute_paper_sru_height_features(self):
        # 当前Rotunbot没有官方51×51高度扫描器。
        # 首次接入使用零特征占位，保持Critic接口5710维。
        return torch.zeros(
            self.num_envs,
            self.PAPER_SRU_HEIGHT_DIM,
            device=self.device,
            dtype=torch.float32,
        )

    def compute_observations(self):
        # 保留原深度环境的相机刷新、历史状态和内部观测更新。
        super().compute_observations()

        if not hasattr(self, "depth_history"):
            raise RuntimeError(
                "RotunbotTargetDepth没有生成depth history。"
            )

        encoder = self._get_paper_sru_depth_encoder()
        metric_depth = self.get_depth_meters()

        with torch.no_grad():
            if metric_depth.dim() == 3:
                depth_features = encoder(metric_depth)
            elif metric_depth.dim() == 4:
                batch_size, num_cameras, height, width = (
                    metric_depth.shape
                )
                if num_cameras != 2:
                    raise RuntimeError(
                        "Dual Paper-SRU expects exactly two cameras."
                    )
                encoded_batch = encoder(
                    metric_depth.reshape(
                        batch_size * num_cameras,
                        height,
                        width,
                    )
                )
                encoded_batch = encoded_batch.reshape(
                    batch_size,
                    num_cameras,
                    *self.PAPER_SRU_IMAGE_SHAPE,
                )
                left_feature = encoded_batch[:, 0]
                right_feature = encoded_batch[:, 1]
            else:
                raise RuntimeError(
                    "Unexpected metric depth shape: "
                    + str(tuple(metric_depth.shape))
                )

        if metric_depth.dim() == 4:
            # Preserve the two frozen shared-encoder feature maps.  The
            # trainable 128->64 fusion is owned by the policy, so PPO can
            # optimize it end-to-end from the two camera views.
            depth_features = encoded_batch

        self.paper_sru_depth_features = depth_features

        depth_flat = depth_features.reshape(self.num_envs, -1)

        proprio = self._compute_paper_sru_proprio()

        self.obs_buf = torch.cat(
            (
                proprio,
                depth_flat,
            ),
            dim=-1,
        )

        normalized_time = (
            self.episode_length_buf.float().unsqueeze(-1)
            / float(self.max_episode_length)
        )

        height_features = (
            self._compute_paper_sru_height_features()
        )

        self.privileged_obs_buf = torch.cat(
            (
                proprio,
                normalized_time,
                height_features,
                depth_flat,
            ),
            dim=-1,
        )

        if self.obs_buf.shape != (
            self.num_envs,
            self.PAPER_SRU_ACTOR_OBS_DIM,
        ):
            raise RuntimeError(
                "Paper-SRU actor observation shape error: "
                + str(tuple(self.obs_buf.shape))
            )

        if self.privileged_obs_buf.shape != (
            self.num_envs,
            self.PAPER_SRU_CRITIC_OBS_DIM,
        ):
            raise RuntimeError(
                "Paper-SRU critic observation shape error: "
                + str(tuple(self.privileged_obs_buf.shape))
            )
