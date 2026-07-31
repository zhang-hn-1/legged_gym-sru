from __future__ import annotations

import os
import sys
import shutil
import subprocess
from pathlib import Path

# Isaac Gym必须先于torch导入
import isaacgym  # noqa: F401

import torch


def disable_torch_jit_fusion() -> None:
    functions = (
        "_jit_set_nvfuser_enabled",
        "_jit_override_can_fuse_on_gpu",
        "_jit_override_can_fuse_on_cpu",
        "_jit_set_texpr_fuser_enabled",
        "_jit_set_profiling_executor",
        "_jit_set_profiling_mode",
    )

    result = {}

    for name in functions:
        function = getattr(torch._C, name, None)

        if function is None:
            continue

        try:
            function(False)
            result[name] = "DISABLED"
        except Exception as error:
            result[name] = type(error).__name__

    print("TORCH_JIT_COMPAT=", result)


disable_torch_jit_fusion()

from legged_gym.envs import *  # noqa: F401,F403,E402
from legged_gym.utils import get_args, task_registry  # noqa: E402


ROOT = Path.home() / "autodl-tmp/legged_workspace"

CONFIG_PATH = (
    ROOT
    / "legged_gym/legged_gym/envs/rotunbot/target_point"
    / "rotunbot_target_paper_sru_config.py"
)


def command_output(command, cwd):
    try:
        result = subprocess.run(
            command,
            cwd=str(cwd),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        return result.stdout.strip()
    except Exception as error:
        return f"{type(error).__name__}: {error}"


def save_experiment_manifest(
    log_dir: Path,
    env,
    train_cfg,
) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)

    if CONFIG_PATH.exists():
        shutil.copy2(
            CONFIG_PATH,
            log_dir / "formal_training_config.py",
        )

    manifest = [
        "experiment=Rotunbot-Depth-Paper-SRU",
        "stage=formal-main-model",
        "seed=3",
        f"num_envs={env.num_envs}",
        (
            "num_steps_per_env="
            f"{train_cfg.runner.num_steps_per_env}"
        ),
        (
            "max_iterations="
            f"{train_cfg.runner.max_iterations}"
        ),
        "expected_total_timesteps=819200",
        "depth_source=depth_meters",
        "depth_encoder_weight=vae_pretrain_new.pth",
        "depth_encoder_frozen=True",
        "depth_feature_shape=64x5x8",
        "actor_observation_dim=2573",
        "critic_observation_dim=5710",
        "critic_height_feature=zero_placeholder",
        "",
        "[legged_gym git]",
        command_output(
            ["git", "status", "--short", "--branch"],
            ROOT / "legged_gym",
        ),
        "",
        "[rsl_rl git]",
        command_output(
            ["git", "status", "--short", "--branch"],
            ROOT / "rsl_rl",
        ),
    ]

    path = log_dir / "experiment_manifest.txt"
    path.write_text(
        "\n".join(manifest) + "\n",
        encoding="utf-8",
    )

    print("EXPERIMENT_MANIFEST:", path)


def main():
    args = get_args()

    if args.task != "rotunbot_target_paper_sru":
        raise ValueError(
            "正式训练入口仅允许任务"
            "rotunbot_target_paper_sru"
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

    log_dir = Path(runner.log_dir)

    save_experiment_manifest(
        log_dir,
        env,
        train_cfg,
    )

    print("=" * 88)
    print("ROTUNBOT-DEPTH-PAPER-SRU FORMAL EXPERIMENT")
    print("=" * 88)
    print("seed:", train_cfg.seed)
    print("num_envs:", env.num_envs)
    print(
        "num_steps_per_env:",
        train_cfg.runner.num_steps_per_env,
    )
    print(
        "max_iterations:",
        train_cfg.runner.max_iterations,
    )
    print("log_dir:", log_dir)
    print("=" * 88)

    runner.learn(
        num_learning_iterations=(
            train_cfg.runner.max_iterations
        ),
        init_at_random_ep_len=True,
    )

    final_checkpoint = (
        log_dir
        / "model_formal_seed3_final.pt"
    )

    runner.save(str(final_checkpoint))

    if not final_checkpoint.exists():
        raise RuntimeError(
            "正式训练最终checkpoint未生成："
            f"{final_checkpoint}"
        )

    print("FINAL_CHECKPOINT:", final_checkpoint)
    print(
        "FINAL_CHECKPOINT_BYTES:",
        final_checkpoint.stat().st_size,
    )
    print("ROTUNBOT_PAPER_SRU_FORMAL_SEED3=PASS")

    sys.stdout.flush()
    sys.stderr.flush()

    # 不触发Isaac Gym退出时的GPU资源析构。
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
