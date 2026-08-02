"""64-environment fixed-route Maze stability configuration."""

from .rotunbot_target_paper_sru_maze_config import (
    RotunbotTargetPaperSRUMazeCfg,
    RotunbotTargetPaperSRUMazeCfgPPO,
)


class RotunbotTargetPaperSRUMaze64Cfg(
    RotunbotTargetPaperSRUMazeCfg
):
    """64 parallel environments sharing maze_easy_v0."""

    class env(
        RotunbotTargetPaperSRUMazeCfg.env
    ):
        num_envs = 64

        num_observations = 5133
        num_privileged_obs = 8270
        num_actions = 2

        episode_length_s = 60.0
        env_spacing = 32.0


class RotunbotTargetPaperSRUMaze64CfgPPO(
    RotunbotTargetPaperSRUMazeCfgPPO
):
    """Short 64-environment stability run."""

    seed = 3

    class algorithm(
        RotunbotTargetPaperSRUMazeCfgPPO.algorithm
    ):
        num_mini_batches = 4

    class runner(
        RotunbotTargetPaperSRUMazeCfgPPO.runner
    ):
        resume = False

        experiment_name = (
            "rotunbot_depth_paper_sru_maze"
        )
        run_name = (
            "maze_easy_v0_fixed_64env_50iter"
        )

        num_steps_per_env = 64
        max_iterations = 50
        save_interval = 10

        init_at_random_ep_len = False
