"""Ten-frame fixed-window SRU configuration for ANYmal C flat."""

from .anymal_c_flat_config import AnymalCFlatCfg, AnymalCFlatCfgPPO


class AnymalCFlatSRU10Cfg(AnymalCFlatCfg):
    class env(AnymalCFlatCfg.env):
        history_steps = 10
        single_observation_size = 48

        # Actor receives ten stacked observations.
        num_observations = 480

        # Critic receives only the current 48-dimensional observation.
        num_privileged_obs = 48


class AnymalCFlatSRU10CfgPPO(AnymalCFlatCfgPPO):
    class policy(AnymalCFlatCfgPPO.policy):
        in_channels = 10
        num_proprio_obs = 48

        # Direct actor branch receives the latest complete frame.
        num_short_obs = 48

        # ANYmal does not use the Rotunbot-specific 18-D layout.
        spatial_feature_mode = "indices"
        spatial_indices = list(range(48))

        sru_hidden_size = 64
        sru_memory_size = 32
        sru_num_layers = 1

        actor_hidden_dims = [128, 64, 32]
        critic_hidden_dims = [128, 64, 32]

        activation = "elu"
        init_noise_std = 1.0

    class runner(AnymalCFlatCfgPPO.runner):
        policy_class_name = "ActorCriticSRULH"
        experiment_name = "anymal_c_flat_sru10"
        run_name = "history_10_smoke"
        max_iterations = 2
