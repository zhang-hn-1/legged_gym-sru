"""Example configuration fragment; merge it with your existing Rotunbot config."""


class SRUPolicySettings:
    # Names expected by ActorCriticSRULH.
    in_channels = 10
    sru_hidden_size = 128
    sru_memory_size = 32
    sru_num_layers = 1

    # Default mode derives a 9-D body-related spatial feature from an 18-D frame:
    # relative_goal_xy, quaternion, linear_velocity_xy, angular_velocity_z.
    # Verify the feature ordering against compute_observations() before training.
    spatial_feature_mode = "rotunbot_18d"

    # Generic alternative:
    # spatial_feature_mode = "indices"
    # spatial_indices = [0, 1, 4, 5, 6, 7, 8, 9, 13]

    actor_hidden_dims = [256, 256, 128]
    critic_hidden_dims = [256, 256, 128]
    activation = "elu"
    init_noise_std = 1.0


# Merge into the real config, for example:
# class RotunbotTargetSRULHCfgPPO(RotunbotTargetLHCfgPPO):
#     class policy(RotunbotTargetLHCfgPPO.policy, SRUPolicySettings):
#         pass
#
#     class runner(RotunbotTargetLHCfgPPO.runner):
#         policy_class_name = "ActorCriticSRULH"
#         experiment_name = "rotunbot_target_sru_lh"
