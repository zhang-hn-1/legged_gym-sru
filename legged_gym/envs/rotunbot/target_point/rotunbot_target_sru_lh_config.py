from legged_gym.envs.rotunbot.target_point.rotunbot_target_lh_config import (
    RotunbotTargetLHCfg,
    RotunbotTargetLHCfgPPO,
)


class RotunbotTargetSRULHCfg(RotunbotTargetLHCfg):
    """Same Rotunbot target-point environment, with SRU policy config."""

    class env(RotunbotTargetLHCfg.env):
        pass


class RotunbotTargetSRULHCfgPPO(RotunbotTargetLHCfgPPO):
    seed = 3
    runner_class_name = 'LHOnPolicyRunner'

    class policy(RotunbotTargetLHCfgPPO.policy):
        lh_output_dim = 32
        in_channels = RotunbotTargetSRULHCfg.env.frame_stack
        sru_hidden_size = 64
        sru_num_layers = 2
        spatial_dim = 9

    class runner(RotunbotTargetLHCfgPPO.runner):
        policy_class_name = 'ActorCriticSRULH'
        algorithm_class_name = 'PPOLH'
        run_name = ''
        experiment_name = 'rotunbot_target_sru_lh'

