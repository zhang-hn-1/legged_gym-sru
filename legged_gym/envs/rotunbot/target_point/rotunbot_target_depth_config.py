"""Configuration for the Rotunbot depth-camera task."""

from .rotunbot_target_sru_lh_config import (
    RotunbotTargetSRULHCfg,
    RotunbotTargetSRULHCfgPPO,
)


class RotunbotTargetDepthCfg(RotunbotTargetSRULHCfg):
    """Rotunbot task with a forward-facing depth camera."""

    class env(RotunbotTargetSRULHCfg.env):
        num_envs = 16

    class depth:
        use_camera = True

        # Keep the existing single-camera mode as the default so existing
        # depth tasks and checkpoints continue to use their original tensor
        # layout. Paper-SRU overrides this to two cameras.
        num_cameras = 1

        width = 128
        height = 72
        horizontal_fov = 87.0

        near_plane = 0.10
        far_plane = 4.00

        # Verified from Rotunbot.urdf: base_link is the fixed internal frame;
        # link1 is the continuously rolling outer shell and must not be used.
        mount_body = "base_link"
        parent_body_name = mount_body
        position = [0.46, 0.0, 0.08]
        # New pose settings use metres and degrees. rotation_name remains as a
        # legacy fallback for out-of-tree configurations.
        rpy_deg = [0.0, 0.0, 0.0]
        rotation_name = "identity"

        # The side mount-face centres are measured directly from
        # resources/robots/Rotunbot/meshes/base_link.STL.
        baseline_m = 0.6810
        baseline_source = (
            "Rotunbot_base_link.STL_symmetric_side_mount_faces"
        )
        baseline_verified_from_urdf = False
        baseline_verified_from_stl = True
        baseline_tolerance_m = 1e-4

        left_position = [0.0, 0.3405, 0.0]
        right_position = [0.0, -0.3405, 0.0]
        left_rpy_deg = [0.0, 0.0, 0.0]
        right_rpy_deg = [0.0, 0.0, 0.0]

        use_collision_geometry = True

        update_interval = 2
        history_length = 3

        camera_dropout_enabled = False
        camera_dropout_probability = 0.05

        save_debug_images = False
        debug_save_interval = 100


class RotunbotTargetDepthCfgPPO(
    RotunbotTargetSRULHCfgPPO
):
    """Trainable PPO configuration for the depth-camera task."""

    class runner(RotunbotTargetSRULHCfgPPO.runner):
        policy_class_name = "ActorCriticSRULH"
        algorithm_class_name = "PPO"

        experiment_name = "rotunbot_target_depth"
        run_name = "sru_depth_environment_smoke"

        num_steps_per_env = 8
        max_iterations = 1
