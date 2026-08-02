"""Stage-1 stable training configuration for dual-depth maze navigation."""

from .rotunbot_target_paper_sru_maze_64_config import (
    RotunbotTargetPaperSRUMaze64Cfg,
    RotunbotTargetPaperSRUMaze64CfgPPO,
)


class RotunbotTargetPaperSRUMazeStableCfg(RotunbotTargetPaperSRUMaze64Cfg):
    class env(RotunbotTargetPaperSRUMaze64Cfg.env):
        num_envs = 32

    class rewards(RotunbotTargetPaperSRUMaze64Cfg.rewards):
        wall_collision_force_threshold = 10.0
        class scales(RotunbotTargetPaperSRUMaze64Cfg.rewards.scales):
            close_to_target = 0.0
            to_target = 0.0
            stop = 0.0
            time = 0.0
            away_to_target = 0.0
            maze_progress = 1.0
            maze_success = 10.0
            maze_collision = -5.0
            maze_action_rate = -0.02
            maze_time = -0.02


class RotunbotTargetPaperSRUMazeStableCfgPPO(RotunbotTargetPaperSRUMaze64CfgPPO):
    class algorithm(RotunbotTargetPaperSRUMaze64CfgPPO.algorithm):
        learning_rate = 2.e-4
        schedule = "fixed"
        num_learning_epochs = 2
        num_mini_batches = 4
        max_grad_norm = 0.5
        entropy_coef = 0.005

    class runner(RotunbotTargetPaperSRUMaze64CfgPPO.runner):
        resume = False
        experiment_name = "rotunbot_dual_depth_maze_stable"
        run_name = "stage1_fixed_maze_32env_100iter"
        max_iterations = 100
        save_interval = 20
