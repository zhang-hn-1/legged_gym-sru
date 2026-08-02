"""Configuration for the formal Rotunbot Depth Paper-SRU Maze model.

The baseline camera configuration remains unchanged.

The main model uses a rigid side-axle camera:
- rigidly attached to base_link
- positioned on the shell rolling axis
- no virtual stabilization
- no roll or pitch compensation
"""

from .rotunbot_target_paper_sru_maze_64_config import (
    RotunbotTargetPaperSRUMaze64Cfg,
    RotunbotTargetPaperSRUMaze64CfgPPO,
)


class RotunbotTargetPaperSRUMazeMainCfg(
    RotunbotTargetPaperSRUMaze64Cfg
):
    """Formal main-model environment configuration."""

    class depth(
        RotunbotTargetPaperSRUMaze64Cfg.depth
    ):
        use_camera = True

        width = 128
        height = 72
        horizontal_fov = 87.0

        near_plane = 0.10
        far_plane = 4.00

        # Rigid attachment to the non-rolling internal base.
        mount_body = "base_link"

        # Right-side axle installation.
        #
        # The shell radius is approximately 0.40 m.
        # The camera optical center is placed 0.06 m
        # outside the shell along the rolling axis.
        position = [0.0, -0.46, 0.0]

        # The camera continues to face the robot's +x direction.
        rotation_name = "identity"

        # The camera remains a rigid FOLLOW_TRANSFORM sensor.
        use_collision_geometry = True

        update_interval = 2
        history_length = 3

    class commands(
        RotunbotTargetPaperSRUMaze64Cfg.commands
    ):
        # Spherical-robot paper success condition.
        stop_distance = 0.20
        stop_vel = 0.10


class RotunbotTargetPaperSRUMazeMainCfgPPO(
    RotunbotTargetPaperSRUMaze64CfgPPO
):
    """PPO configuration for the formal main model."""

    seed = 3

    class runner(
        RotunbotTargetPaperSRUMaze64CfgPPO.runner
    ):
        resume = False

        experiment_name = (
            "rotunbot_depth_paper_sru_maze_main"
        )

        run_name = (
            "side_axle_rigid_camera_validation"
        )

        num_steps_per_env = 64
        max_iterations = 1
        save_interval = 1
        init_at_random_ep_len = False
