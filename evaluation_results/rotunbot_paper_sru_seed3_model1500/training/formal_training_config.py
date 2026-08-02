from legged_gym.envs.rotunbot.target_point.rotunbot_target_depth_config import RotunbotTargetDepthCfg
from legged_gym.envs.rotunbot.target_point.rotunbot_target_depth_config import RotunbotTargetDepthCfgPPO


class RotunbotTargetPaperSRUCfg(RotunbotTargetDepthCfg):
    class env(RotunbotTargetDepthCfg.env):
        num_envs = 16
        num_observations = 2573
        num_privileged_obs = 5710
        num_actions = 2

    class paper_sru:
        proprio_dim = 13
        image_shape = (64, 5, 8)
        height_shape = (64, 7, 7)
        encoder_input_shape = (1, 40, 64)
        encoder_weight = r"/root/autodl-tmp/legged_workspace/official_sru/sru-navigation-sim/isaaclab_nav_task/navigation/assets/data/Policies/depth_encoder/vae_pretrain_new.pth"
        freeze_depth_encoder = True


class RotunbotTargetPaperSRUCfgPPO(RotunbotTargetDepthCfgPPO):
    seed = 3

    class policy(RotunbotTargetDepthCfgPPO.policy):
        init_noise_std = 0.5
        actor_hidden_dims = [256, 64, 32]
        critic_hidden_dims = [256, 64, 32]
        activation = "elu"

        image_input_dims = (64, 5, 8)
        height_input_dims = (64, 7, 7)
        num_cameras = 1

        rnn_type = "lstm_sru"
        rnn_hidden_size = 32
        rnn_num_layers = 1
        time_embed_dim = 8
        dropout = 0.2

    class runner(RotunbotTargetDepthCfgPPO.runner):
        resume = False
        num_steps_per_env = 64
        policy_class_name = "ActorCriticPaperSRU"
        algorithm_class_name = "PPO"
        runner_class_name = "OnPolicyRunner"
        experiment_name = "rotunbot_depth_paper_sru"
        run_name = "formal_seed3_1p5m_steps"
        max_iterations = 1500
        save_interval = 100
