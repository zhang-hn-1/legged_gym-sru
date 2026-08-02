"""Configuration for the Rotunbot proprioceptive SRU baseline."""

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfgPPO
from legged_gym.envs.rotunbot.target_point.rotunbot_target_lh_config import (
    RotunbotTargetLHCfg,
    RotunbotTargetLHCfgPPO,
)


class RotunbotTargetSRULHCfg(RotunbotTargetLHCfg):
    """Rotunbot target-point task using ten-frame proprioceptive history."""

    class env(RotunbotTargetLHCfg.env):
        pass


class RotunbotTargetSRULHCfgPPO(RotunbotTargetLHCfgPPO):
    """PPO configuration for the fixed-window proprioceptive SRU baseline."""

    seed = 3
    runner_class_name = "OnPolicyRunner"

    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 0.2

        actor_hidden_dims = [256, 64, 32]
        critic_hidden_dims = [256, 64, 32]
        activation = "elu"

        in_channels = RotunbotTargetSRULHCfg.env.frame_stack
        num_proprio_obs = RotunbotTargetSRULHCfg.env.num_single_obs

        num_short_obs = (
            RotunbotTargetSRULHCfg.env.short_frame_stack
            * RotunbotTargetSRULHCfg.env.num_single_obs
        )

        sru_hidden_size = 64
        sru_memory_size = 32
        sru_num_layers = 2
        spatial_feature_mode = "rotunbot_18d"

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        num_mini_batches = 4

    class runner(LeggedRobotCfgPPO.runner):
        policy_class_name = "ActorCriticSRULH"
        algorithm_class_name = "PPO"

        experiment_name = "rotunbot_target_sru_baseline"
        run_name = "seed3"

        num_steps_per_env = 24
        max_iterations = 500
        save_interval = 50
