from .rotunbot_target_paper_sru_config import (
    RotunbotTargetPaperSRUCfg,
    RotunbotTargetPaperSRUCfgPPO,
)


class RotunbotTargetPaperSRUEvalCfg(
    RotunbotTargetPaperSRUCfg
):
    class env(
        RotunbotTargetPaperSRUCfg.env
    ):
        num_envs = 1
        num_observations = 2573
        num_privileged_obs = 5710
        num_actions = 2
        episode_length_s = 60.0
        env_spacing = 16.0

    class terrain(
        RotunbotTargetPaperSRUCfg.terrain
    ):
        # 仍使用plane入口，由评估环境覆盖_create_ground_plane
        mesh_type = "plane"
        measure_heights = False
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.0

    class commands(
        RotunbotTargetPaperSRUCfg.commands
    ):
        resampling_time = 1000000.0

    class domain_rand(
        RotunbotTargetPaperSRUCfg.domain_rand
    ):
        randomize_friction = False
        randomize_base_mass = False
        push_robots = False

    class noise(
        RotunbotTargetPaperSRUCfg.noise
    ):
        add_noise = False


class RotunbotTargetPaperSRUEvalCfgPPO(
    RotunbotTargetPaperSRUCfgPPO
):
    seed = 3

    class policy(
        RotunbotTargetPaperSRUCfgPPO.policy
    ):
        # act_inference使用确定性均值动作
        init_noise_std = 0.0

    class runner(
        RotunbotTargetPaperSRUCfgPPO.runner
    ):
        resume = True
        experiment_name = (
            "rotunbot_depth_paper_sru"
        )
        run_name = "scene_eval"
