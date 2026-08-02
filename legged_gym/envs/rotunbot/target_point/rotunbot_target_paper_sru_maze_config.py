"""Configuration for the fixed maze_easy_v0 Paper-SRU task."""

from .rotunbot_target_paper_sru_config import (
    RotunbotTargetPaperSRUCfg,
    RotunbotTargetPaperSRUCfgPPO,
)


class RotunbotTargetPaperSRUMazeCfg(
    RotunbotTargetPaperSRUCfg
):
    """Single-environment Maze integration configuration."""

    class env(
        RotunbotTargetPaperSRUCfg.env
    ):
        num_envs = 1
        # Two shared-encoder views are fused by the trainable policy module.
        num_observations = 5133
        num_privileged_obs = 8270
        num_actions = 2

        episode_length_s = 60.0
        env_spacing = 32.0

    class terrain(
        RotunbotTargetPaperSRUCfg.terrain
    ):
        # The environment overrides _create_ground_plane().
        mesh_type = "plane"
        measure_heights = False

        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.0

    class commands(
        RotunbotTargetPaperSRUCfg.commands
    ):
        # Keep the selected Maze goal fixed for the whole episode.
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


class RotunbotTargetPaperSRUMazeCfgPPO(
    RotunbotTargetPaperSRUCfgPPO
):
    """One-iteration configuration for Maze integration checks."""

    seed = 3

    class policy(
        RotunbotTargetPaperSRUCfgPPO.policy
    ):
        init_noise_std = 0.2

    class algorithm(
        RotunbotTargetPaperSRUCfgPPO.algorithm
    ):
        # One recurrent mini-batch requires at least one environment.
        num_mini_batches = 1

    class runner(
        RotunbotTargetPaperSRUCfgPPO.runner
    ):
        resume = False

        experiment_name = (
            "rotunbot_depth_paper_sru_maze"
        )
        run_name = "maze_easy_v0_smoke"

        num_steps_per_env = 8
        max_iterations = 1
        init_at_random_ep_len = False
        save_interval = 1
