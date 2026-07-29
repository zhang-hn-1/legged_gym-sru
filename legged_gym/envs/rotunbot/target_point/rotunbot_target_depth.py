"""Rotunbot environment with GPU depth-camera observations."""

from __future__ import annotations

import math
from typing import Dict

from isaacgym import gymapi, gymtorch

import torch

from .rotunbot_target_lh import RotunbotTargetLH
from .rotunbot_target_depth_config import (
    RotunbotTargetDepthCfg,
)


class RotunbotTargetDepth(RotunbotTargetLH):
    """Rotunbot target-point task with a depth-camera buffer.

    The original proprioceptive observation remains unchanged.
    Depth images are exposed through get_depth_observations().
    """

    cfg: RotunbotTargetDepthCfg

    def __init__(
        self,
        cfg,
        sim_params,
        physics_engine,
        sim_device,
        headless,
    ):
        # These lists must exist before BaseTask calls _create_envs().
        self.camera_handles = []
        self.camera_depth_tensors = []

        self.depth_update_counter = 0

        super().__init__(
            cfg,
            sim_params,
            physics_engine,
            sim_device,
            headless,
        )

        self._acquire_camera_tensors()

        height = int(self.cfg.depth.height)
        width = int(self.cfg.depth.width)
        history_length = int(
            self.cfg.depth.history_length
        )

        self.depth_meters = torch.full(
            (
                self.num_envs,
                height,
                width,
            ),
            float(self.cfg.depth.far_plane),
            dtype=torch.float32,
            device=self.device,
        )

        self.depth_history = torch.ones(
            (
                self.num_envs,
                history_length,
                height,
                width,
            ),
            dtype=torch.float32,
            device=self.device,
        )

        self.depth_initialized = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

    def _camera_rotation(self) -> gymapi.Quat:
        name = str(
            self.cfg.depth.rotation_name
        )

        rotations: Dict[str, gymapi.Quat] = {
            "identity": gymapi.Quat(
                0.0,
                0.0,
                0.0,
                1.0,
            ),
            "pitch_negative_90":
                gymapi.Quat.from_axis_angle(
                    gymapi.Vec3(
                        0.0,
                        1.0,
                        0.0,
                    ),
                    -0.5 * math.pi,
                ),
            "pitch_positive_90":
                gymapi.Quat.from_axis_angle(
                    gymapi.Vec3(
                        0.0,
                        1.0,
                        0.0,
                    ),
                    0.5 * math.pi,
                ),
            "yaw_180":
                gymapi.Quat.from_axis_angle(
                    gymapi.Vec3(
                        0.0,
                        0.0,
                        1.0,
                    ),
                    math.pi,
                ),
        }

        if name not in rotations:
            raise ValueError(
                "Unsupported depth-camera rotation: "
                f"{name}"
            )

        return rotations[name]

    def _create_envs(self):
        """Create standard Rotunbot environments and add cameras."""
        super()._create_envs()

        properties = gymapi.CameraProperties()
        properties.width = int(
            self.cfg.depth.width
        )
        properties.height = int(
            self.cfg.depth.height
        )
        properties.horizontal_fov = float(
            self.cfg.depth.horizontal_fov
        )
        properties.near_plane = float(
            self.cfg.depth.near_plane
        )
        properties.far_plane = float(
            self.cfg.depth.far_plane
        )
        properties.enable_tensors = True
        properties.use_collision_geometry = bool(
            self.cfg.depth.use_collision_geometry
        )

        rotation = self._camera_rotation()
        position = self.cfg.depth.position

        for env_id in range(self.num_envs):
            env_handle = self.envs[env_id]
            actor_handle = self.actor_handles[env_id]

            camera_handle = (
                self.gym.create_camera_sensor(
                    env_handle,
                    properties,
                )
            )

            if camera_handle < 0:
                raise RuntimeError(
                    "CAMERA_CREATE_FAILED:"
                    f"env={env_id}"
                )

            body_handle = (
                self.gym.find_actor_rigid_body_handle(
                    env_handle,
                    actor_handle,
                    self.cfg.depth.mount_body,
                )
            )

            if body_handle < 0:
                raise RuntimeError(
                    "CAMERA_MOUNT_BODY_NOT_FOUND:"
                    f"env={env_id},"
                    f"body={self.cfg.depth.mount_body}"
                )

            transform = gymapi.Transform()

            transform.p = gymapi.Vec3(
                float(position[0]),
                float(position[1]),
                float(position[2]),
            )

            transform.r = rotation

            self.gym.attach_camera_to_body(
                camera_handle,
                env_handle,
                body_handle,
                transform,
                gymapi.FOLLOW_TRANSFORM,
            )

            self.camera_handles.append(
                camera_handle
            )

        if len(self.camera_handles) != self.num_envs:
            raise RuntimeError(
                "CAMERA_COUNT_MISMATCH:"
                f"{len(self.camera_handles)}"
                f"!={self.num_envs}"
            )

    def _acquire_camera_tensors(self):
        """Acquire GPU depth tensors after prepare_sim()."""
        self.camera_depth_tensors = []

        for env_id in range(self.num_envs):
            descriptor = (
                self.gym.get_camera_image_gpu_tensor(
                    self.sim,
                    self.envs[env_id],
                    self.camera_handles[env_id],
                    gymapi.IMAGE_DEPTH,
                )
            )

            tensor = gymtorch.wrap_tensor(
                descriptor
            )

            self.camera_depth_tensors.append(
                tensor
            )

        if (
            len(self.camera_depth_tensors)
            != self.num_envs
        ):
            raise RuntimeError(
                "CAMERA_TENSOR_COUNT_MISMATCH"
            )

    def _update_depth_observations(self):
        """Render all cameras and update normalized depth history."""
        self.gym.fetch_results(
            self.sim,
            True,
        )

        self.gym.step_graphics(
            self.sim
        )

        self.gym.render_all_camera_sensors(
            self.sim
        )

        self.gym.start_access_image_tensors(
            self.sim
        )

        try:
            raw_depth = torch.stack(
                [
                    tensor.clone()
                    for tensor
                    in self.camera_depth_tensors
                ],
                dim=0,
            )
        finally:
            self.gym.end_access_image_tensors(
                self.sim
            )

        # Isaac Gym depth images use negative distances.
        depth = -raw_depth

        far_plane = float(
            self.cfg.depth.far_plane
        )
        near_plane = float(
            self.cfg.depth.near_plane
        )

        depth = torch.nan_to_num(
            depth,
            nan=far_plane,
            posinf=far_plane,
            neginf=far_plane,
        )

        depth = torch.clamp(
            depth,
            min=near_plane,
            max=far_plane,
        )

        self.depth_meters[:] = depth

        normalized = (
            depth - near_plane
        ) / (
            far_plane - near_plane
        )

        normalized = torch.clamp(
            normalized,
            min=0.0,
            max=1.0,
        )

        self.depth_history[:, :-1] = (
            self.depth_history[:, 1:].clone()
        )

        self.depth_history[:, -1] = (
            normalized
        )

        initialization_mask = (
            ~self.depth_initialized
        )

        if torch.any(initialization_mask):
            repeated = normalized[
                initialization_mask
            ].unsqueeze(1).expand(
                -1,
                self.depth_history.shape[1],
                -1,
                -1,
            )

            self.depth_history[
                initialization_mask
            ] = repeated

        self.depth_initialized[:] = True

    def step(self, actions):
        result = super().step(actions)

        self.depth_update_counter += 1

        update_interval = max(
            1,
            int(
                self.cfg.depth.update_interval
            ),
        )

        if (
            self.depth_update_counter
            % update_interval
            == 0
        ):
            self._update_depth_observations()

        return result

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)

        if hasattr(
            self,
            "depth_initialized",
        ):
            self.depth_initialized[
                env_ids
            ] = False

    def get_depth_observations(self):
        """Return normalized depth history in [0,1]."""
        return self.depth_history

    def get_depth_meters(self):
        """Return the latest depth image in metres."""
        return self.depth_meters
