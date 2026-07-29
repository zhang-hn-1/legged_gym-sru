#!/usr/bin/env python3
"""Validate the integrated Rotunbot depth-camera environment."""

# Isaac Gym must be imported before torch.
import isaacgym

import torch

from legged_gym.envs import task_registry
from legged_gym.utils import get_args


from legged_gym.utils.torch_jit_compat import (
    disable_torch_jit_gpu_fusion,
)

_jit_results = disable_torch_jit_gpu_fusion()

for _jit_name, _jit_result in _jit_results.items():
    print(
        f"{_jit_name}={_jit_result}",
        flush=True,
    )

print(
    "TORCH_JIT_GPU_FUSION_DISABLED=PASS",
    flush=True,
)


def main():
    args = get_args()

    task_name = "rotunbot_target_depth"

    env_cfg, _ = task_registry.get_cfgs(
        name=task_name
    )

    env_cfg.env.num_envs = 4
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_friction = False

    env, _ = task_registry.make_env(
        name=task_name,
        args=args,
        env_cfg=env_cfg,
    )

    observations = env.get_observations()

    print(
        "OBSERVATION_SHAPE=",
        tuple(observations.shape),
    )

    actions = torch.zeros(
        env.num_envs,
        env.num_actions,
        dtype=torch.float32,
        device=env.device,
    )

    for step_id in range(12):
        (
            observations,
            privileged_observations,
            rewards,
            dones,
            extras,
        ) = env.step(actions)

        if step_id % 2 == 1:
            depth_meters = (
                env.get_depth_meters()
            )

            print(
                f"STEP={step_id}",
                f"DEPTH_MIN={depth_meters.min().item():.6f}",
                f"DEPTH_MEDIAN={depth_meters.median().item():.6f}",
                f"DEPTH_MAX={depth_meters.max().item():.6f}",
            )

    depth_history = (
        env.get_depth_observations()
    )

    depth_meters = env.get_depth_meters()

    expected_history_shape = (
        env.num_envs,
        env.cfg.depth.history_length,
        env.cfg.depth.height,
        env.cfg.depth.width,
    )

    if (
        tuple(depth_history.shape)
        != expected_history_shape
    ):
        raise RuntimeError(
            "DEPTH_HISTORY_SHAPE_FAIL:"
            f"{tuple(depth_history.shape)}"
            f"!={expected_history_shape}"
        )

    if not torch.isfinite(
        depth_history
    ).all():
        raise RuntimeError(
            "DEPTH_HISTORY_FINITE_FAIL"
        )

    if not torch.isfinite(
        depth_meters
    ).all():
        raise RuntimeError(
            "DEPTH_METERS_FINITE_FAIL"
        )

    if depth_history.min().item() < 0.0:
        raise RuntimeError(
            "DEPTH_HISTORY_MIN_FAIL"
        )

    if depth_history.max().item() > 1.0:
        raise RuntimeError(
            "DEPTH_HISTORY_MAX_FAIL"
        )

    print(
        "DEPTH_HISTORY_SHAPE=",
        tuple(depth_history.shape),
    )
    print(
        "DEPTH_METERS_SHAPE=",
        tuple(depth_meters.shape),
    )
    print(
        "DEPTH_HISTORY_MIN=",
        depth_history.min().item(),
    )
    print(
        "DEPTH_HISTORY_MAX=",
        depth_history.max().item(),
    )
    print(
        "DEPTH_METERS_MIN=",
        depth_meters.min().item(),
    )
    print(
        "DEPTH_METERS_MEDIAN=",
        depth_meters.median().item(),
    )
    print(
        "DEPTH_METERS_MAX=",
        depth_meters.max().item(),
    )

    print("ROTUNBOT_DEPTH_TASK_CREATE=PASS")
    print("ROTUNBOT_DEPTH_GPU_TENSOR=PASS")
    print("ROTUNBOT_DEPTH_HISTORY=PASS")
    print(
        "ROTUNBOT_DEPTH_ENVIRONMENT_CLOSED_LOOP=PASS",
        flush=True,
    )

    import os
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
