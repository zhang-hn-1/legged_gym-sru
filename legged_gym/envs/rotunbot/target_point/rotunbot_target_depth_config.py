"""Configuration for the Rotunbot depth-camera task."""

from .rotunbot_target_lh_config import (
    RotunbotTargetLHCfg,
    RotunbotTargetLHCfgPPO,
)


class RotunbotTargetDepthCfg(RotunbotTargetLHCfg):
    """Rotunbot task with a forward-facing depth camera."""

    class env(RotunbotTargetLHCfg.env):
        # Start with one environment. Increase only after validation.
        num_envs = 16

    class depth:
        use_camera = True

        width = 128
        height = 72
        horizontal_fov = 87.0

        near_plane = 0.10
        far_plane = 4.00

        mount_body = "base_link"

        # Local camera position relative to base_link.
        position = [0.46, 0.0, 0.08]

        # Use the orientation selected by the standalone smoke test.
        # Supported values:
        # identity
        # pitch_negative_90
        # pitch_positive_90
        # yaw_180
        rotation_name = "identity"

        use_collision_geometry = True

        update_interval = 2
        history_length = 3


class RotunbotTargetDepthCfgPPO(
    RotunbotTargetLHCfgPPO
):
    """Temporary PPO configuration for environment validation."""

    class runner(RotunbotTargetLHCfgPPO.runner):
        experiment_name = "rotunbot_target_depth"
        run_name = "camera_environment_smoke"
        num_steps_per_env = 24
        max_iterations = 1
