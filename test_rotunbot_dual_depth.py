#!/usr/bin/env python3
"""Rotunbot双深度相机自动验证脚本。

运行位置：
    legged_gym仓库根目录

示例：
    python test_rotunbot_dual_depth.py \
        --task rotunbot_target_paper_sru \
        --num_envs 4 \
        --steps 20

可选短训练：
    python test_rotunbot_dual_depth.py \
        --task rotunbot_target_paper_sru \
        --num_envs 4 \
        --steps 20 \
        --train_iterations 5
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from typing import Any, Iterable

# Isaac Gym must initialize before importing PyTorch.
from isaacgym import gymapi

import torch


EXPECTED_PARENT_BODY = "base_link"
EXPECTED_LEFT_POSITION = (0.0, 0.3405, 0.0)
EXPECTED_RIGHT_POSITION = (0.0, -0.3405, 0.0)
EXPECTED_RPY_DEG = (0.0, 0.0, 0.0)
EXPECTED_BASELINE_M = 0.6810
EXPECTED_ACTOR_DIM = 5133
EXPECTED_CRITIC_DIM = 8270
EXPECTED_FEATURE_SHAPE = (64, 5, 8)
EXPECTED_ACTION_DIM = 2


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


class TestFailure(RuntimeError):
    pass


def _as_tuple(value: Any) -> tuple:
    if torch.is_tensor(value):
        return tuple(value.detach().cpu().tolist())
    return tuple(value)


def _get_nested_attr(root: Any, path: str) -> Any:
    current = root
    for name in path.split("."):
        current = getattr(current, name)
    return current


def _find_attr(root: Any, candidates: Iterable[str]) -> tuple[str, Any]:
    errors = []
    for path in candidates:
        try:
            return path, _get_nested_attr(root, path)
        except (AttributeError, TypeError) as exc:
            errors.append(f"{path}: {exc}")
    raise AttributeError(
        "没有找到候选属性：\n" + "\n".join(errors)
    )


def _record(
    results: list[CheckResult],
    name: str,
    condition: bool,
    detail: str,
) -> None:
    results.append(CheckResult(name, bool(condition), detail))


def _assert_finite(name: str, tensor: torch.Tensor) -> None:
    if not torch.is_tensor(tensor):
        raise TestFailure(f"{name}不是torch.Tensor")
    if not torch.isfinite(tensor).all():
        invalid = (~torch.isfinite(tensor)).sum().item()
        raise TestFailure(f"{name}包含{invalid}个非有限值")


def validate_fixed_geometry(results: list[CheckResult]) -> None:
    left = torch.tensor(EXPECTED_LEFT_POSITION, dtype=torch.float64)
    right = torch.tensor(EXPECTED_RIGHT_POSITION, dtype=torch.float64)
    baseline = torch.linalg.vector_norm(left - right).item()

    _record(
        results,
        "固定基线计算",
        math.isclose(baseline, EXPECTED_BASELINE_M, abs_tol=1e-9),
        f"计算值={baseline:.6f}m，配置值={EXPECTED_BASELINE_M:.6f}m",
    )

    symmetric = (
        math.isclose(left[0].item(), right[0].item(), abs_tol=1e-12)
        and math.isclose(left[1].item(), -right[1].item(), abs_tol=1e-12)
        and math.isclose(left[2].item(), right[2].item(), abs_tol=1e-12)
    )
    _record(
        results,
        "左右位置对称",
        symmetric,
        f"left={EXPECTED_LEFT_POSITION}，right={EXPECTED_RIGHT_POSITION}",
    )

    sphere_radius = 0.4
    radial_distance = torch.linalg.vector_norm(left).item()
    inside_sphere = radial_distance < sphere_radius
    _record(
        results,
        "安装点与0.8m球体几何关系",
        inside_sphere,
        (
            f"安装点到球心距离={radial_distance:.6f}m，"
            f"球体半径={sphere_radius:.6f}m，"
            f"径向余量={sphere_radius-radial_distance:.6f}m"
        ),
    )


def validate_config(env_cfg: Any, results: list[CheckResult]) -> None:
    depth_cfg = getattr(env_cfg, "depth", None)
    if depth_cfg is None:
        raise TestFailure("env_cfg中不存在depth配置")

    parent_path, parent_body = _find_attr(
        depth_cfg,
        ("parent_body_name", "mount_body"),
    )
    _record(
        results,
        "相机父刚体",
        str(parent_body) == EXPECTED_PARENT_BODY,
        f"{parent_path}={parent_body}",
    )

    _, left_position = _find_attr(
        depth_cfg,
        ("left_position", "left_camera_position"),
    )
    _, right_position = _find_attr(
        depth_cfg,
        ("right_position", "right_camera_position"),
    )

    left_position = tuple(float(x) for x in _as_tuple(left_position))
    right_position = tuple(float(x) for x in _as_tuple(right_position))

    _record(
        results,
        "左相机位置",
        all(
            math.isclose(a, b, abs_tol=1e-9)
            for a, b in zip(left_position, EXPECTED_LEFT_POSITION)
        ),
        f"实际值={left_position}，期望值={EXPECTED_LEFT_POSITION}",
    )
    _record(
        results,
        "右相机位置",
        all(
            math.isclose(a, b, abs_tol=1e-9)
            for a, b in zip(right_position, EXPECTED_RIGHT_POSITION)
        ),
        f"实际值={right_position}，期望值={EXPECTED_RIGHT_POSITION}",
    )

    calculated_baseline = math.dist(left_position, right_position)
    baseline_path, configured_baseline = _find_attr(
        depth_cfg,
        ("baseline_m", "camera_baseline_m"),
    )
    configured_baseline = float(configured_baseline)

    _record(
        results,
        "配置基线一致性",
        (
            math.isclose(
                calculated_baseline,
                EXPECTED_BASELINE_M,
                abs_tol=1e-9,
            )
            and math.isclose(
                configured_baseline,
                EXPECTED_BASELINE_M,
                abs_tol=1e-9,
            )
        ),
        (
            f"位置计算值={calculated_baseline:.6f}m，"
            f"{baseline_path}={configured_baseline:.6f}m"
        ),
    )

    source = getattr(depth_cfg, "baseline_source", "")
    _record(
        results,
        "基线来源记录",
        source == "Rotunbot_base_link.STL_side_mount_faces",
        f"baseline_source={source}",
    )

    left_rpy = tuple(
        float(x)
        for x in _as_tuple(
            getattr(depth_cfg, "left_rpy_deg", EXPECTED_RPY_DEG)
        )
    )
    right_rpy = tuple(
        float(x)
        for x in _as_tuple(
            getattr(depth_cfg, "right_rpy_deg", EXPECTED_RPY_DEG)
        )
    )
    _record(
        results,
        "左右相机姿态",
        left_rpy == EXPECTED_RPY_DEG and right_rpy == EXPECTED_RPY_DEG,
        f"left_rpy={left_rpy}，right_rpy={right_rpy}",
    )

    num_cameras = int(getattr(depth_cfg, "num_cameras", -1))
    _record(
        results,
        "双相机配置",
        num_cameras == 2,
        f"num_cameras={num_cameras}",
    )

    # 该位置位于简化球形碰撞体内部。
    # 使用collision geometry渲染时必须通过运行时深度图检查排除自遮挡。
    use_collision_geometry = bool(
        getattr(depth_cfg, "use_collision_geometry", False)
    )
    _record(
        results,
        "碰撞几何渲染风险提示",
        not use_collision_geometry,
        (
            f"use_collision_geometry={use_collision_geometry}。"
            "左右相机位于半径0.4m球体内部，建议先使用视觉网格，"
            "并通过左右深度有效像素率判断是否发生自遮挡。"
        ),
    )


def _camera_count(env: Any, side: str) -> int:
    candidates = (
        f"{side}_camera_handles",
        f"camera_handles_{side}",
    )
    _, value = _find_attr(env, candidates)
    return len(value)


def _extract_depth_meters(env: Any) -> tuple[torch.Tensor, torch.Tensor]:
    # 优先支持左右独立张量。
    try:
        _, left = _find_attr(
            env,
            ("left_depth_meters", "depth_meters_left"),
        )
        _, right = _find_attr(
            env,
            ("right_depth_meters", "depth_meters_right"),
        )
        return left, right
    except AttributeError:
        pass

    # 支持统一张量(N,2,H,W)。
    _, depth = _find_attr(
        env,
        ("depth_meters", "dual_depth_meters"),
    )
    if depth.ndim != 4 or depth.shape[1] != 2:
        raise TestFailure(
            "统一depth_meters应具有(N,2,H,W)形状，"
            f"实际形状={tuple(depth.shape)}"
        )
    return depth[:, 0], depth[:, 1]


def validate_runtime_env(
    env: Any,
    num_envs: int,
    results: list[CheckResult],
) -> None:
    left_count = _camera_count(env, "left")
    right_count = _camera_count(env, "right")
    _record(
        results,
        "左右相机句柄数量",
        left_count == num_envs and right_count == num_envs,
        f"left={left_count}，right={right_count}，num_envs={num_envs}",
    )

    _, left_tensors = _find_attr(
        env,
        ("left_camera_depth_tensors", "camera_depth_tensors_left"),
    )
    _, right_tensors = _find_attr(
        env,
        ("right_camera_depth_tensors", "camera_depth_tensors_right"),
    )
    _record(
        results,
        "GPU深度张量数量",
        len(left_tensors) == num_envs and len(right_tensors) == num_envs,
        f"left={len(left_tensors)}，right={len(right_tensors)}",
    )

    left_depth, right_depth = _extract_depth_meters(env)
    _assert_finite("left_depth", left_depth)
    _assert_finite("right_depth", right_depth)

    expected_hw = (
        int(env.cfg.depth.height),
        int(env.cfg.depth.width),
    )
    expected_depth_shape = (num_envs, *expected_hw)
    _record(
        results,
        "左右深度图形状",
        (
            tuple(left_depth.shape) == expected_depth_shape
            and tuple(right_depth.shape) == expected_depth_shape
        ),
        (
            f"left={tuple(left_depth.shape)}，"
            f"right={tuple(right_depth.shape)}，"
            f"期望={expected_depth_shape}"
        ),
    )

    _, history = _find_attr(env, ("depth_history",))
    expected_history_shape = (
        num_envs,
        2,
        int(env.cfg.depth.history_length),
        *expected_hw,
    )
    _record(
        results,
        "双相机历史张量形状",
        tuple(history.shape) == expected_history_shape,
        f"实际={tuple(history.shape)}，期望={expected_history_shape}",
    )
    _assert_finite("depth_history", history)

    difference = torch.mean(torch.abs(left_depth - right_depth)).item()
    _record(
        results,
        "左右视图差异",
        difference > 1e-5,
        f"平均绝对差={difference:.8f}",
    )

    near_plane = float(env.cfg.depth.near_plane)
    far_plane = float(env.cfg.depth.far_plane)
    left_valid_ratio = (
        (left_depth > near_plane + 1e-4)
        & (left_depth < far_plane - 1e-4)
    ).float().mean().item()
    right_valid_ratio = (
        (right_depth > near_plane + 1e-4)
        & (right_depth < far_plane - 1e-4)
    ).float().mean().item()

    _record(
        results,
        "深度有效像素率",
        left_valid_ratio > 0.01 and right_valid_ratio > 0.01,
        (
            f"left_valid_ratio={left_valid_ratio:.4f}，"
            f"right_valid_ratio={right_valid_ratio:.4f}"
        ),
    )

    obs = env.get_observations()
    if isinstance(obs, tuple):
        obs = obs[0]
    _assert_finite("obs", obs)
    _record(
        results,
        "Actor观测维度",
        tuple(obs.shape) == (num_envs, EXPECTED_ACTOR_DIM),
        f"实际={tuple(obs.shape)}，期望={(num_envs, EXPECTED_ACTOR_DIM)}",
    )

    privileged = getattr(env, "privileged_obs_buf", None)
    if privileged is not None:
        _assert_finite("privileged_obs_buf", privileged)
        _record(
            results,
            "Critic观测维度",
            tuple(privileged.shape)
            == (num_envs, EXPECTED_CRITIC_DIM),
            (
                f"实际={tuple(privileged.shape)}，"
                f"期望={(num_envs, EXPECTED_CRITIC_DIM)}"
            ),
        )


def validate_policy(
    env: Any,
    runner: Any,
    results: list[CheckResult],
) -> None:
    model = runner.alg.actor_critic

    encoder = getattr(env, "paper_sru_depth_encoder", None)
    _record(
        results,
        "环境侧共享冻结深度编码器",
        encoder is not None and not encoder.training,
        f"encoder={type(encoder).__name__ if encoder is not None else None}",
    )

    forbidden = [
        name
        for name, _ in model.named_modules()
        if (
            "left_depth_encoder" in name
            or "right_depth_encoder" in name
        )
    ]
    _record(
        results,
        "不存在左右独立编码器",
        not forbidden,
        f"独立编码器={forbidden}",
    )

    fusion_candidates = [
        (name, module)
        for name, module in model.named_modules()
        if "fusion" in name.lower()
    ]
    _record(
        results,
        "策略网络包含融合模块",
        bool(fusion_candidates),
        f"融合模块={[name for name, _ in fusion_candidates]}",
    )

    fusion_params = [
        parameter
        for name, parameter in model.named_parameters()
        if "fusion" in name.lower()
    ]
    fusion_param_count = sum(p.numel() for p in fusion_params)
    _record(
        results,
        "融合模块参数量",
        fusion_param_count == 8256,
        f"实际参数量={fusion_param_count}，期望参数量=8256",
    )

    # The policy must consume the two views through the fusion projection,
    # rather than merely registering a dormant module.
    model.zero_grad()
    model.memory_a.hidden_states = None
    model.memory_c.hidden_states = None
    actions = model.act_inference(env.get_observations())
    actions.square().mean().backward()
    fusion_grad_norm = sum(
        parameter.grad.abs().sum().item()
        for name, parameter in model.named_parameters()
        if "fusion" in name.lower() and parameter.grad is not None
    )
    _record(
        results,
        "融合模块可反向传播",
        fusion_grad_norm > 0.0,
        f"fusion_grad_l1={fusion_grad_norm:.8f}",
    )
    model.zero_grad()
    model.memory_a.hidden_states = None
    model.memory_c.hidden_states = None


def print_results(results: list[CheckResult]) -> int:
    print("\n" + "=" * 88)
    print("ROTUNBOT_DUAL_DEPTH_TEST_RESULTS")
    print("=" * 88)

    failures = 0
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.name}: {result.detail}")
        if not result.passed:
            failures += 1

    print("=" * 88)
    print(f"TOTAL={len(results)} PASS={len(results)-failures} FAIL={failures}")
    print("=" * 88)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        default="rotunbot_target_paper_sru",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--train_iterations",
        type=int,
        default=0,
    )
    args_local, remaining = parser.parse_known_args()

    # 保留legged_gym自己的命令行参数。
    sys.argv = [sys.argv[0], "--task", args_local.task, "--headless", *remaining]

    results: list[CheckResult] = []
    validate_fixed_geometry(results)

    try:
        import importlib
        importlib.import_module("legged_gym.envs")
        from legged_gym.utils import get_args, task_registry
    except Exception as exc:
        print_results(results)
        print(f"\nIMPORT_FAILED: {type(exc).__name__}: {exc}")
        return 2

    gym_args = get_args()
    env_cfg, train_cfg = task_registry.get_cfgs(
        name=args_local.task
    )
    env_cfg.env.num_envs = args_local.num_envs

    validate_config(env_cfg, results)

    try:
        env, _ = task_registry.make_env(
            name=args_local.task,
            args=gym_args,
            env_cfg=env_cfg,
        )
    except Exception as exc:
        print_results(results)
        print(f"\nENV_CREATE_FAILED: {type(exc).__name__}: {exc}")
        return 3

    zero_actions = torch.zeros(
        args_local.num_envs,
        EXPECTED_ACTION_DIM,
        device=env.device,
    )

    try:
        for _ in range(args_local.steps):
            env.step(zero_actions)
        validate_runtime_env(
            env,
            args_local.num_envs,
            results,
        )
    except Exception as exc:
        print_results(results)
        print(f"\nRUNTIME_ENV_TEST_FAILED: {type(exc).__name__}: {exc}")
        return 4

    runner = None
    try:
        runner, _ = task_registry.make_alg_runner(
            env=env,
            name=args_local.task,
            args=gym_args,
            train_cfg=train_cfg,
        )
        validate_policy(env, runner, results)
    except Exception as exc:
        _record(
            results,
            "策略网络构建",
            False,
            f"{type(exc).__name__}: {exc}",
        )

    if args_local.train_iterations > 0 and runner is not None:
        try:
            runner.learn(
                num_learning_iterations=args_local.train_iterations,
                init_at_random_ep_len=False,
            )
            _record(
                results,
                "短训练",
                True,
                f"完成{args_local.train_iterations}轮训练",
            )
        except Exception as exc:
            import traceback
            traceback.print_exc()
            _record(
                results,
                "短训练",
                False,
                f"{type(exc).__name__}: {exc}",
            )

    failures = print_results(results)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
