from __future__ import annotations

import os
import sys
from pathlib import Path

# Isaac Gym必须先导入
import isaacgym  # noqa: F401

import torch


def disable_jit_fusion() -> None:
    settings = [
        ("_jit_set_nvfuser_enabled", False),
        ("_jit_override_can_fuse_on_gpu", False),
        ("_jit_override_can_fuse_on_cpu", False),
        ("_jit_set_texpr_fuser_enabled", False),
        ("_jit_set_profiling_executor", False),
        ("_jit_set_profiling_mode", False),
    ]

    applied = {}

    for name, value in settings:
        function = getattr(torch._C, name, None)

        if function is None:
            continue

        try:
            function(value)
            applied[name] = "DISABLED"
        except Exception as error:
            applied[name] = type(error).__name__

    print("TORCH_JIT_COMPAT=", applied)


disable_jit_fusion()

from legged_gym.envs import *  # noqa: F401,F403,E402
from legged_gym.utils import get_args, task_registry  # noqa: E402


def save_final_checkpoint(runner) -> Path:
    log_dir = getattr(runner, "log_dir", None)

    if not log_dir:
        raise RuntimeError("OnPolicyRunner没有有效的log_dir。")

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    iteration = getattr(
        runner,
        "current_learning_iteration",
        "final",
    )

    final_path = log_dir / f"model_{iteration}_final.pt"

    runner.save(str(final_path))

    if not final_path.exists():
        raise RuntimeError(
            f"最终checkpoint没有生成：{final_path}"
        )

    print("FINAL_CHECKPOINT:", final_path)
    print("FINAL_CHECKPOINT_SIZE:", final_path.stat().st_size)
    print("ROTUNBOT_PAPER_SRU_FINAL_SAVE=PASS")

    return final_path


def main() -> int:
    args = get_args()

    if args.task != "rotunbot_target_paper_sru":
        raise ValueError(
            "本训练入口仅用于rotunbot_target_paper_sru。"
        )

    env, env_cfg = task_registry.make_env(
        name=args.task,
        args=args,
    )

    runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
    )

    print("=" * 88)
    print("ROTUNBOT PAPER-SRU FORMAL TRAINING")
    print("=" * 88)
    print("num_envs:", env.num_envs)
    print(
        "max_iterations:",
        train_cfg.runner.max_iterations,
    )
    print(
        "num_steps_per_env:",
        train_cfg.runner.num_steps_per_env,
    )
    print("log_dir:", runner.log_dir)

    runner.learn(
        num_learning_iterations=(
            train_cfg.runner.max_iterations
        ),
        init_at_random_ep_len=True,
    )

    save_final_checkpoint(runner)

    print("ROTUNBOT_PAPER_SRU_FORMAL_RUN=PASS")

    sys.stdout.flush()
    sys.stderr.flush()

    return 0


if __name__ == "__main__":
    exit_code = 1

    try:
        exit_code = main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        exit_code = 1

    # 避开Isaac Gym退出阶段的GPU对象析构段错误。
    os._exit(exit_code)
