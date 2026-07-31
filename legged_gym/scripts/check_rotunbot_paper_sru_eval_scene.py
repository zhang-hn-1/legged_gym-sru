import os
import sys

from isaacgym import gymapi

import torch

from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry


def disable_torch_jit_fusion():
    settings = [
        ("_jit_set_nvfuser_enabled", False),
        ("_jit_override_can_fuse_on_gpu", False),
        ("_jit_override_can_fuse_on_cpu", False),
        ("_jit_set_texpr_fuser_enabled", False),
        ("_jit_set_profiling_executor", False),
        ("_jit_set_profiling_mode", False),
    ]

    for name, value in settings:
        operation = getattr(
            torch._C,
            name,
            None,
        )

        if operation is not None:
            try:
                operation(value)
            except Exception:
                pass


def main():
    disable_torch_jit_fusion()

    args = get_args()
    args.headless = True

    env_cfg, _ = task_registry.get_cfgs(
        name=args.task
    )

    env_cfg.env.num_envs = 1

    env, _ = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg,
    )

    observations = env.get_observations()

    if observations.shape != (1, 2573):
        raise RuntimeError(
            "Unexpected actor observation shape: "
            + str(tuple(observations.shape))
        )

    if env.privileged_obs_buf.shape != (
        1,
        5710,
    ):
        raise RuntimeError(
            "Unexpected critic observation shape: "
            + str(
                tuple(
                    env.privileged_obs_buf.shape
                )
            )
        )

    actions = torch.zeros(
        1,
        2,
        device=env.device,
    )

    for _ in range(10):
        observations, _, _, _, _ = env.step(
            actions
        )

    depth = env.depth_meters

    if depth.shape[0] != 1:
        raise RuntimeError(
            "Unexpected depth batch shape: "
            + str(tuple(depth.shape))
        )

    if not torch.isfinite(depth).all():
        raise RuntimeError(
            "depth_meters contains NaN or Inf."
        )

    print(
        "SCENE="
        + env.eval_scene_name
    )
    print(
        "ACTOR_OBS_SHAPE="
        + str(tuple(observations.shape))
    )
    print(
        "CRITIC_OBS_SHAPE="
        + str(
            tuple(
                env.privileged_obs_buf.shape
            )
        )
    )
    print(
        "DEPTH_SHAPE="
        + str(tuple(depth.shape))
    )
    print(
        "DEPTH_MIN="
        + str(float(depth.min().item()))
    )
    print(
        "DEPTH_MAX="
        + str(float(depth.max().item()))
    )
    print(
        env.eval_scene_name.upper()
        + "_ENVIRONMENT=PASS"
    )

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
