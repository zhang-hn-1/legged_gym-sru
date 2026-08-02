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
        self.left_camera_handles = []
        self.right_camera_handles = []
        self.left_camera_depth_tensors = []
        self.right_camera_depth_tensors = []

        self.depth_update_counter = 0
        # BaseTask calls _create_envs() during super().__init__().  Read this
        # from the incoming configuration, because self.cfg does not exist yet.
        self.num_cameras = int(
            getattr(cfg.depth, "num_cameras", 1)
        )

        if self.num_cameras not in (1, 2):
            raise ValueError(
                "depth.num_cameras must be 1 or 2, got "
                f"{self.num_cameras}"
            )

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

        if self.num_cameras == 1:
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
        else:
            self.left_depth_meters = torch.full(
                (
                    self.num_envs,
                    height,
                    width,
                ),
                float(self.cfg.depth.far_plane),
                dtype=torch.float32,
                device=self.device,
            )
            self.right_depth_meters = torch.full_like(
                self.left_depth_meters,
                float(self.cfg.depth.far_plane),
            )
            self.depth_history = torch.ones(
                (
                    self.num_envs,
                    2,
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

    @staticmethod
    def _camera_rotation_from_rpy_deg(
        rpy_deg,
    ) -> gymapi.Quat:
        """Convert configured roll/pitch/yaw degrees using Isaac Gym's ZYX API."""
        if len(rpy_deg) != 3:
            raise ValueError(
                "Camera rpy_deg must contain roll, pitch and yaw."
            )

        roll_deg, pitch_deg, yaw_deg = (
            float(value) for value in rpy_deg
        )

        return gymapi.Quat.from_euler_zyx(
            math.radians(yaw_deg),
            math.radians(pitch_deg),
            math.radians(roll_deg),
        )

    def _camera_pose(self, side):
        """Return a configured local camera pose without guessing units."""
        if self.num_cameras == 1:
            position = self.cfg.depth.position

            if hasattr(self.cfg.depth, "rpy_deg"):
                return (
                    position,
                    self._camera_rotation_from_rpy_deg(
                        self.cfg.depth.rpy_deg
                    ),
                )

            return position, self._camera_rotation()

        position = getattr(
            self.cfg.depth,
            f"{side}_position",
        )
        rotation = self._camera_rotation_from_rpy_deg(
            getattr(self.cfg.depth, f"{side}_rpy_deg")
        )

        return position, rotation

    def _validate_dual_camera_geometry(self):
        if self.num_cameras != 2:
            return

        left_position, left_rotation = self._camera_pose("left")
        right_position, right_rotation = self._camera_pose("right")

        baseline = math.sqrt(
            sum(
                (
                    float(left_position[index])
                    - float(right_position[index])
                ) ** 2
                for index in range(3)
            )
        )

        configured_baseline = float(
            self.cfg.depth.baseline_m
        )
        tolerance = float(
            self.cfg.depth.baseline_tolerance_m
        )

        if abs(baseline - configured_baseline) > tolerance:
            raise ValueError(
                "Actual camera baseline does not match configured "
                f"baseline: {baseline:.6f}m != "
                f"{configured_baseline:.6f}m"
            )

        if not (
            math.isclose(
                float(left_position[0]),
                float(right_position[0]),
                abs_tol=tolerance,
            )
            and math.isclose(
                float(left_position[1]),
                -float(right_position[1]),
                abs_tol=tolerance,
            )
            and math.isclose(
                float(left_position[2]),
                float(right_position[2]),
                abs_tol=tolerance,
            )
        ):
            raise ValueError(
                "Dual camera positions must be symmetric about y=0."
            )

        print(
            "[Rotunbot] dual-camera geometry: "
            f"parent={self.cfg.depth.parent_body_name}; "
            f"left={list(left_position)}; "
            f"right={list(right_position)}; "
            f"baseline={baseline:.6f}m; "
            f"source={self.cfg.depth.baseline_source}; "
            "urdf_verified="
            f"{self.cfg.depth.baseline_verified_from_urdf}; "
            f"left_rotation={left_rotation}; "
            f"right_rotation={right_rotation}"
        )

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

        self._validate_dual_camera_geometry()

        parent_body_name = str(
            getattr(
                self.cfg.depth,
                "parent_body_name",
                self.cfg.depth.mount_body,
            )
        )

        for env_id in range(self.num_envs):
            env_handle = self.envs[env_id]
            actor_handle = self.actor_handles[env_id]

            body_handle = (
                self.gym.find_actor_rigid_body_handle(
                    env_handle,
                    actor_handle,
                    parent_body_name,
                )
            )

            if body_handle < 0:
                raise RuntimeError(
                    "CAMERA_MOUNT_BODY_NOT_FOUND:"
                    f"env={env_id},"
                    f"body={parent_body_name}"
                )

            camera_sides = (
                ("single",)
                if self.num_cameras == 1
                else ("left", "right")
            )

            for side in camera_sides:
                camera_handle = self.gym.create_camera_sensor(
                    env_handle,
                    properties,
                )

                if camera_handle < 0:
                    raise RuntimeError(
                        "CAMERA_CREATE_FAILED:"
                        f"env={env_id},side={side}"
                    )

                position, rotation = self._camera_pose(side)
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

                if side == "left":
                    self.left_camera_handles.append(camera_handle)
                elif side == "right":
                    self.right_camera_handles.append(camera_handle)
                else:
                    self.camera_handles.append(camera_handle)

        if (
            self.num_cameras == 1
            and len(self.camera_handles) != self.num_envs
        ):
            raise RuntimeError(
                "CAMERA_COUNT_MISMATCH:"
                f"{len(self.camera_handles)}"
                f"!={self.num_envs}"
            )

        if (
            self.num_cameras == 2
            and (
                len(self.left_camera_handles) != self.num_envs
                or len(self.right_camera_handles) != self.num_envs
            )
        ):
            raise RuntimeError("DUAL_CAMERA_COUNT_MISMATCH")

    def _acquire_camera_tensors(self):
        """Acquire GPU depth tensors after prepare_sim()."""
        def acquire(handles):
            tensors = []

            for env_id, camera_handle in enumerate(handles):
                descriptor = self.gym.get_camera_image_gpu_tensor(
                    self.sim,
                    self.envs[env_id],
                    camera_handle,
                    gymapi.IMAGE_DEPTH,
                )
                tensors.append(gymtorch.wrap_tensor(descriptor))

            return tensors

        if self.num_cameras == 1:
            self.camera_depth_tensors = acquire(
                self.camera_handles
            )

            if len(self.camera_depth_tensors) != self.num_envs:
                raise RuntimeError("CAMERA_TENSOR_COUNT_MISMATCH")
        else:
            self.left_camera_depth_tensors = acquire(
                self.left_camera_handles
            )
            self.right_camera_depth_tensors = acquire(
                self.right_camera_handles
            )

            if (
                len(self.left_camera_depth_tensors) != self.num_envs
                or len(self.right_camera_depth_tensors) != self.num_envs
            ):
                raise RuntimeError(
                    "DUAL_CAMERA_TENSOR_COUNT_MISMATCH"
                )

    def _process_depth_tensor(self, raw_depth):
        """Match the established single-camera Isaac Gym depth convention."""
        far_plane = float(self.cfg.depth.far_plane)
        near_plane = float(self.cfg.depth.near_plane)
        depth = -raw_depth
        depth = torch.nan_to_num(
            depth,
            nan=far_plane,
            posinf=far_plane,
            neginf=far_plane,
        )
        return torch.clamp(
            depth,
            min=near_plane,
            max=far_plane,
        )

    @staticmethod
    def _read_camera_batch(camera_tensors):
        return torch.stack(
            [tensor.clone() for tensor in camera_tensors],
            dim=0,
        )

    def _normalize_depth(self, depth):
        near_plane = float(self.cfg.depth.near_plane)
        far_plane = float(self.cfg.depth.far_plane)
        return torch.clamp(
            (depth - near_plane) / (far_plane - near_plane),
            min=0.0,
            max=1.0,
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
            if self.num_cameras == 1:
                raw_depth = self._read_camera_batch(
                    self.camera_depth_tensors
                )
            else:
                raw_left_depth = self._read_camera_batch(
                    self.left_camera_depth_tensors
                )
                raw_right_depth = self._read_camera_batch(
                    self.right_camera_depth_tensors
                )
        finally:
            self.gym.end_access_image_tensors(
                self.sim
            )

        initialization_mask = ~self.depth_initialized

        if self.num_cameras == 1:
            depth = self._process_depth_tensor(raw_depth)
            self.depth_meters[:] = depth
            normalized = self._normalize_depth(depth)
            self.depth_history[:, :-1] = self.depth_history[:, 1:].clone()
            self.depth_history[:, -1] = normalized

            if torch.any(initialization_mask):
                repeated = normalized[initialization_mask].unsqueeze(1).expand(
                    -1,
                    self.depth_history.shape[1],
                    -1,
                    -1,
                )
                self.depth_history[initialization_mask] = repeated
        else:
            left_depth = self._process_depth_tensor(raw_left_depth)
            right_depth = self._process_depth_tensor(raw_right_depth)
            self.left_depth_meters[:] = left_depth
            self.right_depth_meters[:] = right_depth

            normalized = torch.stack(
                (
                    self._normalize_depth(left_depth),
                    self._normalize_depth(right_depth),
                ),
                dim=1,
            )
            self.depth_history = torch.roll(
                self.depth_history,
                shifts=-1,
                dims=2,
            )
            self.depth_history[:, :, -1] = normalized

            if torch.any(initialization_mask):
                repeated = normalized[initialization_mask].unsqueeze(2).expand(
                    -1,
                    -1,
                    self.depth_history.shape[2],
                    -1,
                    -1,
                )
                self.depth_history[initialization_mask] = repeated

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
        """Return [N,T,H,W] or [N,2,T,H,W] normalized depth history."""
        return self.depth_history

    def get_depth_meters(self):
        """Return metric depth, with a camera dimension in dual mode."""
        if self.num_cameras == 2:
            return torch.stack(
                (
                    self.left_depth_meters,
                    self.right_depth_meters,
                ),
                dim=1,
            )
        return self.depth_meters
