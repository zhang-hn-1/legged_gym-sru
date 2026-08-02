"""Fixed-Maze baseline using the official SRU reward structure."""

from .rotunbot_target_paper_sru_maze_64_config import (
    RotunbotTargetPaperSRUMaze64Cfg,
    RotunbotTargetPaperSRUMaze64CfgPPO,
)


class RotunbotTargetPaperSRUMazeSRURewardCfg(
    RotunbotTargetPaperSRUMaze64Cfg
):
    """64-environment fixed-route SRU reward baseline."""

    class commands(
        RotunbotTargetPaperSRUMaze64Cfg.commands
    ):
        # Official SRU navigation goal threshold.
        stop_distance = 0.5

    class rewards(
        RotunbotTargetPaperSRUMaze64Cfg.rewards
    ):
        class scales(
            RotunbotTargetPaperSRUMaze64Cfg.rewards.scales
        ):
            # Disable the original flat-ground distance shaping.
            close_to_target = 0.0
            to_target = 0.0
            time = 0.0
            away_to_target = 0.0

            # Official SRU-style goal rewards.
            sru_goal_soft = 0.25
            sru_goal_tight = 1.5

            # Official SRU-style action smoothness penalty.
            sru_action_rate_l1 = -0.1

            # Keep the existing Rotunbot success reward.
            stop = 0.0

            # Penalize abnormal termination, excluding timeout and success.
            termination = -50.0

        only_positive_rewards = False


class RotunbotTargetPaperSRUMazeSRURewardCfgPPO(
    RotunbotTargetPaperSRUMaze64CfgPPO
):
    """Short fixed-route test of the SRU reward baseline."""

    seed = 3

    class runner(
        RotunbotTargetPaperSRUMaze64CfgPPO.runner
    ):
        resume = True
        load_run = "flat_seed3_1p5m_model1500"
        checkpoint = 1500

        experiment_name = (
            "rotunbot_depth_paper_sru_maze"
        )
        run_name = (
            "maze_easy_v0_sru_reward_"
            "from_flat1500_64env_1000iter"
        )

        num_steps_per_env = 64
        max_iterations = 1000
        save_interval = 50

        init_at_random_ep_len = False
