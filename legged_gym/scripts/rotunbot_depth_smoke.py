#!/usr/bin/env python3
"""Rotunbot深度相机GPU张量冒烟验证。"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

# Isaac Gym必须先于torch导入。
from isaacgym import gymapi, gymtorch

import numpy as np
import torch


def write_pgm(path: Path, image: np.ndarray) -> None:
    """保存不依赖PIL或OpenCV的灰度图。"""
    if image.ndim != 2:
        raise ValueError(
            f"PGM图像必须是二维数组，实际形状为{image.shape}"
        )

    image = np.asarray(image, dtype=np.uint8)
    height, width = image.shape

    with path.open("wb") as file:
        file.write(
            f"P5\n{width} {height}\n255\n".encode("ascii")
        )
        file.write(image.tobytes())


def camera_candidates() -> List[Tuple[str, gymapi.Quat]]:
    """覆盖Isaac Gym常见的相机光轴方向。"""
    identity = gymapi.Quat(
        0.0,
        0.0,
        0.0,
        1.0,
    )

    pitch_negative_90 = gymapi.Quat.from_axis_angle(
        gymapi.Vec3(0.0, 1.0, 0.0),
        -0.5 * math.pi,
    )

    pitch_positive_90 = gymapi.Quat.from_axis_angle(
        gymapi.Vec3(0.0, 1.0, 0.0),
        0.5 * math.pi,
    )

    yaw_180 = gymapi.Quat.from_axis_angle(
        gymapi.Vec3(0.0, 0.0, 1.0),
        math.pi,
    )

    return [
        ("identity", identity),
        ("pitch_negative_90", pitch_negative_90),
        ("pitch_positive_90", pitch_positive_90),
        ("yaw_180", yaw_180),
    ]


def convert_depth(
    raw_depth: torch.Tensor,
    near_plane: float,
    far_plane: float,
) -> torch.Tensor:
    """将Isaac Gym负深度转换为正距离。"""
    depth = -raw_depth

    depth = torch.nan_to_num(
        depth,
        nan=far_plane,
        posinf=far_plane,
        neginf=far_plane,
    )

    return torch.clamp(
        depth,
        min=near_plane,
        max=far_plane,
    )


def evaluate_depth(
    depth: np.ndarray,
    far_plane: float,
) -> Dict[str, float]:
    """评估前方障碍物是否出现在图像中央。"""
    height, width = depth.shape

    center = depth[
        height // 4: 3 * height // 4,
        width // 4: 3 * width // 4,
    ]

    target_fraction = float(
        np.mean(
            (center >= 0.8)
            & (center <= 3.2)
        )
    )

    near_fraction = float(
        np.mean(center < 0.30)
    )

    far_fraction = float(
        np.mean(center >= far_plane - 0.05)
    )

    finite_fraction = float(
        np.mean(np.isfinite(depth))
    )

    score = (
        2.0 * target_fraction
        - 2.0 * near_fraction
        - 0.25 * far_fraction
    )

    return {
        "target_fraction": target_fraction,
        "near_fraction": near_fraction,
        "far_fraction": far_fraction,
        "finite_fraction": finite_fraction,
        "score": score,
        "minimum": float(np.min(depth)),
        "median": float(np.median(depth)),
        "maximum": float(np.max(depth)),
    }


def create_fixed_box(
    gym,
    sim,
    env,
    name: str,
    size: Tuple[float, float, float],
    position: Tuple[float, float, float],
) -> None:
    options = gymapi.AssetOptions()
    options.fix_base_link = True
    options.disable_gravity = True

    asset = gym.create_box(
        sim,
        size[0],
        size[1],
        size[2],
        options,
    )

    if asset is None:
        raise RuntimeError(
            f"BOX_ASSET_CREATE=FAIL:{name}"
        )

    pose = gymapi.Transform()
    pose.p = gymapi.Vec3(
        position[0],
        position[1],
        position[2],
    )

    actor = gym.create_actor(
        env,
        asset,
        pose,
        name,
        0,
        0,
    )

    if actor < 0:
        raise RuntimeError(
            f"BOX_ACTOR_CREATE=FAIL:{name}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--compute_device_id",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--graphics_device_id",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--width",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--height",
        type=int,
        default=72,
    )

    parser.add_argument(
        "--near_plane",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--far_plane",
        type=float,
        default=4.00,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]

    asset_path = (
        repo_root
        / "resources"
        / "robots"
        / "Rotunbot"
        / "urdf"
        / "Rotunbot.urdf"
    )

    if not asset_path.is_file():
        raise FileNotFoundError(
            f"ROTUNBOT_URDF_NOT_FOUND={asset_path}"
        )

    if args.output_dir is None:
        output_dir = (
            repo_root
            / "artifacts"
            / "rotunbot_depth_smoke"
        )
    else:
        output_dir = args.output_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA_AVAILABLE=FAIL"
        )

    torch.cuda.set_device(
        args.compute_device_id
    )

    gym = gymapi.acquire_gym()

    sim_params = gymapi.SimParams()
    sim_params.dt = 1.0 / 60.0
    sim_params.substeps = 2
    sim_params.up_axis = gymapi.UP_AXIS_Z
    sim_params.gravity = gymapi.Vec3(
        0.0,
        0.0,
        -9.81,
    )

    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    sim_params.physx.solver_type = 1
    sim_params.physx.num_position_iterations = 4
    sim_params.physx.num_velocity_iterations = 1
    sim_params.physx.num_threads = 4

    sim = gym.create_sim(
        args.compute_device_id,
        args.graphics_device_id,
        gymapi.SIM_PHYSX,
        sim_params,
    )

    if sim is None:
        raise RuntimeError(
            "ISAAC_GYM_SIM_CREATE=FAIL"
        )

    try:
        plane = gymapi.PlaneParams()
        plane.normal = gymapi.Vec3(
            0.0,
            0.0,
            1.0,
        )
        plane.static_friction = 1.0
        plane.dynamic_friction = 1.0
        plane.restitution = 0.0

        gym.add_ground(
            sim,
            plane,
        )

        env_lower = gymapi.Vec3(
            -5.0,
            -5.0,
            0.0,
        )
        env_upper = gymapi.Vec3(
            5.0,
            5.0,
            3.0,
        )

        env = gym.create_env(
            sim,
            env_lower,
            env_upper,
            1,
        )

        if env is None:
            raise RuntimeError(
                "ENV_CREATE=FAIL"
            )

        robot_options = gymapi.AssetOptions()
        robot_options.fix_base_link = True
        robot_options.collapse_fixed_joints = False
        robot_options.disable_gravity = False
        robot_options.default_dof_drive_mode = (
            gymapi.DOF_MODE_NONE
        )
        robot_options.use_mesh_materials = True

        robot_asset = gym.load_asset(
            sim,
            str(asset_path.parent),
            asset_path.name,
            robot_options,
        )

        if robot_asset is None:
            raise RuntimeError(
                "ROTUNBOT_ASSET_LOAD=FAIL"
            )

        print(
            "ROTUNBOT_RIGID_BODIES=",
            gym.get_asset_rigid_body_names(
                robot_asset
            ),
        )

        robot_pose = gymapi.Transform()
        robot_pose.p = gymapi.Vec3(
            0.0,
            0.0,
            0.40,
        )

        robot_actor = gym.create_actor(
            env,
            robot_asset,
            robot_pose,
            "Rotunbot",
            0,
            0,
        )

        if robot_actor < 0:
            raise RuntimeError(
                "ROTUNBOT_ACTOR_CREATE=FAIL"
            )

        base_link_handle = (
            gym.find_actor_rigid_body_handle(
                env,
                robot_actor,
                "base_link",
            )
        )

        if base_link_handle < 0:
            raise RuntimeError(
                "BASE_LINK_HANDLE=FAIL"
            )

        # 前方宽墙，用于判断哪个候选相机朝向机器人正前方。
        create_fixed_box(
            gym=gym,
            sim=sim,
            env=env,
            name="front_wall",
            size=(0.30, 3.00, 1.50),
            position=(2.00, 0.00, 0.75),
        )

        # 左右两个辅助障碍物。
        create_fixed_box(
            gym=gym,
            sim=sim,
            env=env,
            name="left_box",
            size=(0.50, 0.50, 0.80),
            position=(2.80, 1.10, 0.40),
        )

        create_fixed_box(
            gym=gym,
            sim=sim,
            env=env,
            name="right_box",
            size=(0.50, 0.50, 0.80),
            position=(3.00, -1.10, 0.40),
        )

        camera_properties = (
            gymapi.CameraProperties()
        )

        camera_properties.width = args.width
        camera_properties.height = args.height
        camera_properties.horizontal_fov = 87.0
        camera_properties.near_plane = args.near_plane
        camera_properties.far_plane = args.far_plane
        camera_properties.enable_tensors = True

        # 冒烟阶段使用碰撞几何，确保球壳和障碍物都能稳定渲染。
        camera_properties.use_collision_geometry = True

        camera_records = []

        for name, rotation in camera_candidates():
            camera_handle = (
                gym.create_camera_sensor(
                    env,
                    camera_properties,
                )
            )

            if camera_handle < 0:
                raise RuntimeError(
                    f"CAMERA_CREATE=FAIL:{name}"
                )

            local_transform = gymapi.Transform()

            # 球体半径约0.4m，相机放在球壳前方。
            local_transform.p = gymapi.Vec3(
                0.46,
                0.0,
                0.08,
            )

            local_transform.r = rotation

            gym.attach_camera_to_body(
                camera_handle,
                env,
                base_link_handle,
                local_transform,
                gymapi.FOLLOW_TRANSFORM,
            )

            camera_records.append(
                {
                    "name": name,
                    "handle": camera_handle,
                }
            )

        # 所有环境、Actor和相机创建完成后再准备Tensor API。
        gym.prepare_sim(sim)

        for record in camera_records:
            descriptor = (
                gym.get_camera_image_gpu_tensor(
                    sim,
                    env,
                    record["handle"],
                    gymapi.IMAGE_DEPTH,
                )
            )

            record["tensor"] = (
                gymtorch.wrap_tensor(
                    descriptor
                )
            )

        print(
            f"CAMERA_COUNT={len(camera_records)}"
        )

        for _ in range(args.steps):
            gym.simulate(sim)
            gym.fetch_results(sim, True)

        gym.step_graphics(sim)
        gym.render_all_camera_sensors(sim)
        gym.start_access_image_tensors(sim)

        copied_depth = {
            record["name"]:
            record["tensor"].clone()
            for record in camera_records
        }

        torch.cuda.synchronize()
        gym.end_access_image_tensors(sim)

        result_rows = []
        best_name = None
        best_score = -float("inf")

        for name, raw_depth in copied_depth.items():
            depth_tensor = convert_depth(
                raw_depth,
                args.near_plane,
                args.far_plane,
            )

            depth = (
                depth_tensor
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            statistics = evaluate_depth(
                depth,
                args.far_plane,
            )

            result_rows.append(
                (
                    name,
                    statistics,
                )
            )

            np.save(
                output_dir
                / f"{name}_depth_m.npy",
                depth,
            )

            normalized = (
                depth - args.near_plane
            ) / (
                args.far_plane
                - args.near_plane
            )

            # 近处显示为白色，远处显示为黑色。
            preview = np.clip(
                (1.0 - normalized) * 255.0,
                0.0,
                255.0,
            ).astype(np.uint8)

            write_pgm(
                output_dir
                / f"{name}_preview.pgm",
                np.flipud(preview),
            )

            if statistics["score"] > best_score:
                best_score = statistics["score"]
                best_name = name

        stats_file = (
            output_dir
            / "depth_statistics.tsv"
        )

        with stats_file.open(
            "w",
            encoding="utf-8",
        ) as file:
            file.write(
                "camera\t"
                "target_fraction\t"
                "near_fraction\t"
                "far_fraction\t"
                "finite_fraction\t"
                "score\t"
                "minimum\t"
                "median\t"
                "maximum\n"
            )

            for name, statistics in result_rows:
                file.write(
                    f"{name}\t"
                    f"{statistics['target_fraction']:.8f}\t"
                    f"{statistics['near_fraction']:.8f}\t"
                    f"{statistics['far_fraction']:.8f}\t"
                    f"{statistics['finite_fraction']:.8f}\t"
                    f"{statistics['score']:.8f}\t"
                    f"{statistics['minimum']:.8f}\t"
                    f"{statistics['median']:.8f}\t"
                    f"{statistics['maximum']:.8f}\n"
                )

        if best_name is None:
            raise RuntimeError(
                "CAMERA_SELECTION=FAIL"
            )

        best_statistics = next(
            statistics
            for name, statistics in result_rows
            if name == best_name
        )

        print(
            f"SELECTED_CAMERA_ROTATION={best_name}"
        )
        print(
            "SELECTED_TARGET_FRACTION="
            f"{best_statistics['target_fraction']:.6f}"
        )
        print(
            "SELECTED_NEAR_FRACTION="
            f"{best_statistics['near_fraction']:.6f}"
        )
        print(
            "SELECTED_FAR_FRACTION="
            f"{best_statistics['far_fraction']:.6f}"
        )
        print(
            "SELECTED_DEPTH_MIN_M="
            f"{best_statistics['minimum']:.6f}"
        )
        print(
            "SELECTED_DEPTH_MEDIAN_M="
            f"{best_statistics['median']:.6f}"
        )
        print(
            "SELECTED_DEPTH_MAX_M="
            f"{best_statistics['maximum']:.6f}"
        )
        print(
            f"OUTPUT_DIR={output_dir}"
        )

        if (
            best_statistics["finite_fraction"]
            < 1.0
        ):
            raise RuntimeError(
                "DEPTH_FINITE_CHECK=FAIL"
            )

        if (
            best_statistics["near_fraction"]
            >= 0.60
        ):
            raise RuntimeError(
                "CAMERA_SHELL_OCCLUSION=FAIL"
            )

        if (
            best_statistics["target_fraction"]
            <= 0.10
        ):
            raise RuntimeError(
                "FRONT_OBSTACLE_VISIBILITY=FAIL"
            )

        print("ROTUNBOT_ASSET_LOAD=PASS")
        print("BASE_LINK_HANDLE=PASS")
        print("CAMERA_ATTACH=PASS")
        print("GPU_DEPTH_TENSOR=PASS")
        print("CAMERA_SHELL_OCCLUSION=PASS")
        print("FRONT_OBSTACLE_VISIBILITY=PASS")
        print(
            "ROTUNBOT_DEPTH_SENSOR_SMOKE=PASS"
        )

    finally:
        gym.destroy_sim(sim)


if __name__ == "__main__":
    main()
