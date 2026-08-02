from legged_gym.envs.rotunbot.target_point.rotunbot_target_depth_config import RotunbotTargetDepthCfg
from legged_gym.envs.rotunbot.target_point.rotunbot_target_depth_config import RotunbotTargetDepthCfgPPO


class RotunbotTargetPaperSRUCfg(RotunbotTargetDepthCfg):
    class env(RotunbotTargetDepthCfg.env):
        num_envs = 16
        num_observations = 5133
        num_privileged_obs = 8270
        num_actions = 2

    class depth(RotunbotTargetDepthCfg.depth):
        # Paper Figure 2 and Rotunbot's STL agree that the cameras are
        # mounted on the two stable side shells rigidly connected to the
        # main axis (base_link), not on the rolling link1 shell.
        num_cameras = 2
        parent_body_name = "base_link"
        mount_body = parent_body_name

        left_position = [0.0, 0.3405, 0.0]
        right_position = [0.0, -0.3405, 0.0]
        left_rpy_deg = [0.0, 0.0, 0.0]
        right_rpy_deg = [0.0, 0.0, 0.0]

        baseline_m = 0.6810
        baseline_source = "Rotunbot_base_link.STL_side_mount_faces"
        baseline_verified_from_urdf = False
        baseline_verified_from_stl = True

        # The mount centres are inside Rotunbot's simplified spherical
        # collision proxy, so collision geometry would self-occlude them.
        use_collision_geometry = False

    class paper_sru:
        proprio_dim = 13
        image_shape = (64, 5, 8)
        height_shape = (64, 7, 7)
        encoder_input_shape = (1, 40, 64)
        encoder_weight = r"/root/autodl-tmp/legged_workspace/official_sru/sru-navigation-sim/isaaclab_nav_task/navigation/assets/data/Policies/depth_encoder/vae_pretrain_new.pth"
        freeze_depth_encoder = True
        # The original single virtual camera was centred at y=0, so the
        # average preserves its symmetric prior while exposing both views.
        fusion_initial_camera = "average"


class RotunbotTargetPaperSRUCfgPPO(RotunbotTargetDepthCfgPPO):
    seed = 3

    class policy(RotunbotTargetDepthCfgPPO.policy):
        init_noise_std = 0.5
        actor_hidden_dims = [256, 64, 32]
        critic_hidden_dims = [256, 64, 32]
        activation = "elu"

        image_input_dims = (64, 5, 8)
        height_input_dims = (64, 7, 7)
        num_cameras = 2
        fusion_initial_camera = "average"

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
