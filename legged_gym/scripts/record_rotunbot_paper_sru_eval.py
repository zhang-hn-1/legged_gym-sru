import csv
import math
import os
import sys
from pathlib import Path

from isaacgym import gymapi

import cv2
import numpy as np
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry


RGB_WIDTH = 640
RGB_HEIGHT = 360
HEADER_HEIGHT = 48

VIDEO_SECONDS = float(
    os.environ.get(
        "VIDEO_SECONDS",
        "40",
    )
)

VIDEO_FPS = float(
    os.environ.get(
        "VIDEO_FPS",
        "20",
    )
)

DEPTH_NEAR = float(
    os.environ.get(
        "DEPTH_NEAR",
        "0.10",
    )
)

DEPTH_FAR = float(
    os.environ.get(
        "DEPTH_FAR",
        "5.00",
    )
)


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


def color_robot(env):
    env_handle = env.envs[0]
    actor_handle = env.actor_handles[0]

    body_count = (
        env.gym.get_actor_rigid_body_count(
            env_handle,
            actor_handle,
        )
    )

    colors = [
        gymapi.Vec3(0.10, 0.45, 0.95),
        gymapi.Vec3(0.95, 0.20, 0.12),
        gymapi.Vec3(0.95, 0.72, 0.08),
        gymapi.Vec3(0.15, 0.78, 0.35),
        gymapi.Vec3(0.65, 0.20, 0.90),
    ]

    for body_index in range(body_count):
        env.gym.set_rigid_body_color(
            env_handle,
            actor_handle,
            body_index,
            gymapi.MESH_VISUAL,
            colors[
                body_index % len(colors)
            ],
        )

    print(
        "ROBOT_RIGID_BODY_COUNT="
        + str(body_count)
    )


def update_observer_camera(env):
    root_position = (
        env.root_states[0, 0:3]
        .detach()
        .cpu()
        .numpy()
    )

    offset = np.asarray(
        env.eval_scene.camera_offset,
        dtype=np.float64,
    )

    camera_position = root_position + offset
    camera_target = root_position + np.asarray(
        [0.0, 0.0, 0.20],
        dtype=np.float64,
    )

    env.gym.set_camera_location(
        env.observer_camera_handles[0],
        env.envs[0],
        gymapi.Vec3(
            float(camera_position[0]),
            float(camera_position[1]),
            float(camera_position[2]),
        ),
        gymapi.Vec3(
            float(camera_target[0]),
            float(camera_target[1]),
            float(camera_target[2]),
        ),
    )


def read_rgb_frame(env):
    image = env.gym.get_camera_image(
        env.sim,
        env.envs[0],
        env.observer_camera_handles[0],
        gymapi.IMAGE_COLOR,
    )

    array = np.asarray(
        image,
        dtype=np.uint8,
    )

    expected_size = (
        RGB_WIDTH
        * RGB_HEIGHT
        * 4
    )

    if array.size != expected_size:
        raise RuntimeError(
            "Unexpected RGB image size: "
            + str(array.shape)
        )

    rgba = array.reshape(
        RGB_HEIGHT,
        RGB_WIDTH,
        4,
    )

    return cv2.cvtColor(
        rgba,
        cv2.COLOR_RGBA2BGR,
    )


def colorize_depth(depth):
    depth = np.nan_to_num(
        depth,
        nan=DEPTH_FAR,
        posinf=DEPTH_FAR,
        neginf=DEPTH_FAR,
    )

    valid = depth > 0.0

    clipped = np.clip(
        depth,
        DEPTH_NEAR,
        DEPTH_FAR,
    )

    normalized = (
        clipped - DEPTH_NEAR
    ) / max(
        DEPTH_FAR - DEPTH_NEAR,
        1e-6,
    )

    normalized = 1.0 - normalized

    image = np.uint8(
        np.clip(
            255.0 * normalized,
            0.0,
            255.0,
        )
    )

    image = cv2.applyColorMap(
        image,
        cv2.COLORMAP_TURBO,
    )

    image[~valid] = 0

    return cv2.resize(
        image,
        (RGB_WIDTH, RGB_HEIGHT),
        interpolation=cv2.INTER_NEAREST,
    )


def make_frame(
    scene_name,
    rgb,
    depth,
    step,
    simulation_time,
    goal_distance,
    reward,
):
    frame = np.zeros(
        (
            RGB_HEIGHT + HEADER_HEIGHT,
            RGB_WIDTH * 2,
            3,
        ),
        dtype=np.uint8,
    )

    frame[
        HEADER_HEIGHT:,
        0:RGB_WIDTH,
    ] = rgb

    frame[
        HEADER_HEIGHT:,
        RGB_WIDTH:RGB_WIDTH * 2,
    ] = depth

    cv2.putText(
        frame,
        "Rotunbot RGB",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        "depth_meters",
        (RGB_WIDTH + 16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    information = (
        f"scene={scene_name} "
        f"step={step} "
        f"time={simulation_time:.2f}s "
        f"distance={goal_distance:.3f}m "
        f"reward={reward:.3f}"
    )

    cv2.putText(
        frame,
        information,
        (
            14,
            RGB_HEIGHT
            + HEADER_HEIGHT
            - 12,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return frame


def open_writer(
    output_path,
    fps,
):
    for codec in ("mp4v", "avc1"):
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(
                *codec
            ),
            fps,
            (
                RGB_WIDTH * 2,
                RGB_HEIGHT
                + HEADER_HEIGHT,
            ),
        )

        if writer.isOpened():
            print(
                "VIDEO_CODEC="
                + codec
            )
            return writer

        writer.release()

    raise RuntimeError(
        "Unable to create MP4 writer."
    )


def main():
    disable_torch_jit_fusion()

    args = get_args()
    args.headless = True

    env_cfg, train_cfg = (
        task_registry.get_cfgs(
            name=args.task
        )
    )

    env_cfg.env.num_envs = 1
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_base_mass = False

    train_cfg.runner.resume = True
    train_cfg.runner.load_run = (
        args.load_run
    )
    train_cfg.runner.checkpoint = (
        args.checkpoint
    )

    env, _ = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg,
    )

    runner, _ = (
        task_registry.make_alg_runner(
            env=env,
            name=args.task,
            args=args,
            train_cfg=train_cfg,
        )
    )

    actor_critic = (
        runner.alg.actor_critic
    )
    actor_critic.eval()

    policy = runner.get_inference_policy(
        device=env.device
    )

    color_robot(env)

    scene_name = env.eval_scene_name

    run_name = str(args.load_run)

    output_dir = (
        Path(LEGGED_GYM_ROOT_DIR)
        / "logs"
        / "rotunbot_depth_paper_sru"
        / run_name
        / "visual_results"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    video_path = (
        output_dir
        / f"{scene_name}_robot_rgb_depth.mp4"
    )
    csv_path = (
        output_dir
        / f"{scene_name}_episode.csv"
    )
    summary_path = (
        output_dir
        / f"{scene_name}_summary.txt"
    )

    control_dt = float(env.dt)
    control_frequency = 1.0 / control_dt

    capture_interval = max(
        1,
        int(
            round(
                control_frequency
                / VIDEO_FPS
            )
        ),
    )

    actual_video_fps = (
        control_frequency
        / capture_interval
    )

    total_steps = int(
        math.ceil(
            VIDEO_SECONDS
            / control_dt
        )
    )

    writer = open_writer(
        video_path,
        actual_video_fps,
    )

    observations = env.get_observations()

    goal_x, goal_y = (
        env.eval_scene.goal_position
    )

    previous_position = (
        env.root_states[0, 0:3]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    initial_goal_distance = math.hypot(
        goal_x - previous_position[0],
        goal_y - previous_position[1],
    )

    minimum_goal_distance = (
        initial_goal_distance
    )
    final_goal_distance = (
        initial_goal_distance
    )
    path_length = 0.0
    cumulative_reward = 0.0
    frame_count = 0
    termination_step = None
    success = False

    csv_file = csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    )

    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(
        [
            "step",
            "simulation_time",
            "robot_x",
            "robot_y",
            "robot_z",
            "goal_distance",
            "linear_speed",
            "angular_speed",
            "action_1",
            "action_2",
            "reward",
            "done",
        ]
    )

    with torch.no_grad():
        for step in range(total_steps):
            actions = policy(
                observations.detach()
            )

            (
                observations,
                privileged_observations,
                rewards,
                dones,
                infos,
            ) = env.step(
                actions.detach()
            )

            reward_value = float(
                rewards[0].item()
            )
            cumulative_reward += reward_value

            done_value = bool(
                dones[0].item()
            )

            if done_value:
                termination_step = step
                break

            position = (
                env.root_states[0, 0:3]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )

            path_length += float(
                np.linalg.norm(
                    position[:2]
                    - previous_position[:2]
                )
            )

            previous_position = position

            final_goal_distance = math.hypot(
                goal_x - position[0],
                goal_y - position[1],
            )

            minimum_goal_distance = min(
                minimum_goal_distance,
                final_goal_distance,
            )

            stop_distance = float(
                getattr(
                    env,
                    "stop_distance",
                    env.cfg.commands.stop_distance,
                )
            )

            if final_goal_distance < stop_distance:
                success = True

            linear_speed = float(
                torch.norm(
                    env.base_lin_vel[0]
                ).item()
            )
            angular_speed = float(
                torch.norm(
                    env.base_ang_vel[0]
                ).item()
            )

            simulation_time = (
                step * control_dt
            )

            csv_writer.writerow(
                [
                    step,
                    simulation_time,
                    float(position[0]),
                    float(position[1]),
                    float(position[2]),
                    final_goal_distance,
                    linear_speed,
                    angular_speed,
                    float(actions[0, 0].item()),
                    float(actions[0, 1].item()),
                    reward_value,
                    int(done_value),
                ]
            )

            if step % capture_interval == 0:
                update_observer_camera(env)

                env.gym.step_graphics(
                    env.sim
                )
                env.gym.render_all_camera_sensors(
                    env.sim
                )

                rgb = read_rgb_frame(env)

                depth = (
                    env.depth_meters[0]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                )

                depth_color = (
                    colorize_depth(depth)
                )

                frame = make_frame(
                    scene_name=scene_name,
                    rgb=rgb,
                    depth=depth_color,
                    step=step,
                    simulation_time=simulation_time,
                    goal_distance=final_goal_distance,
                    reward=reward_value,
                )

                writer.write(frame)
                frame_count += 1

    csv_file.close()
    writer.release()

    summary_lines = [
        f"scene={scene_name}",
        f"load_run={args.load_run}",
        f"checkpoint={args.checkpoint}",
        f"video_path={video_path}",
        f"csv_path={csv_path}",
        f"frames_written={frame_count}",
        f"control_dt={control_dt}",
        f"video_fps={actual_video_fps}",
        f"initial_goal_distance={initial_goal_distance}",
        f"final_goal_distance={final_goal_distance}",
        f"minimum_goal_distance={minimum_goal_distance}",
        f"path_length={path_length}",
        f"cumulative_reward={cumulative_reward}",
        f"success={success}",
        f"termination_step={termination_step}",
    ]

    summary_path.write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    print(
        "SCENE="
        + scene_name
    )
    print(
        "OUTPUT_VIDEO="
        + str(video_path)
    )
    print(
        "OUTPUT_CSV="
        + str(csv_path)
    )
    print(
        "OUTPUT_SUMMARY="
        + str(summary_path)
    )
    print(
        "FINAL_GOAL_DISTANCE="
        + str(final_goal_distance)
    )
    print(
        "MINIMUM_GOAL_DISTANCE="
        + str(minimum_goal_distance)
    )
    print(
        "SUCCESS="
        + str(success)
    )
    print(
        scene_name.upper()
        + "_VIDEO=PASS"
    )

    sys.stdout.flush()
    sys.stderr.flush()

    os._exit(0)


if __name__ == "__main__":
    main()
