"""Single-frame SRU smoke-test configuration for ANYmal C flat."""

from .anymal_c_flat_config import AnymalCFlatCfg, AnymalCFlatCfgPPO


class AnymalCFlatSRUCfg(AnymalCFlatCfg):
    """Environment configuration remains identical to anymal_c_flat."""

    pass


class AnymalCFlatSRUCfgPPO(AnymalCFlatCfgPPO):
    class policy(AnymalCFlatCfgPPO.policy):
        # Current smoke test receives one 48-dimensional observation frame.
        in_channels = 1
        num_proprio_obs = 48
        num_short_obs = 48

        # ANYmal does not use the Rotunbot-specific feature layout.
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
        experiment_name = "anymal_c_flat_sru"
        run_name = "single_frame_smoke"
        max_iterations = 2
