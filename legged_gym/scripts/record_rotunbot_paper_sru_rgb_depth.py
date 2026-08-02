import os
import sys
import math
from pathlib import Path

# Isaac Gym必须先于torch导入
from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_from_euler_xyz

import cv2
import numpy as np
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry


# ----------------------------------------------------------------------
# PyTorch1.10与当前GPU的兼容设置
# ----------------------------------------------------------------------

def disable_torch_jit_fusion():
    operations = [
        ("_jit_set_nvfuser_enabled", False),
        ("_jit_override_can_fuse_on_gpu", False),
        ("_jit_override_can_fuse_on_cpu", False),
        ("_jit_set_texpr_fuser_enabled", False),
        ("_jit_set_profiling_executor", False),
        ("_jit_set_profiling_mode", False),
    ]

    for operation_name, value in operations:
        operation = getattr(torch._C, operation_name, None)

        if operation is not None:
            try:
                operation(value)
            except Exception:
                pass


disable_torch_jit_fusion()


# ----------------------------------------------------------------------
# 环境变量
# ----------------------------------------------------------------------

SCENARIO = os.environ.get("SCENARIO", "default").lower()

VIDEO_SECONDS = float(
    os.environ.get("VIDEO_SECONDS", "30")
)

REQUESTED_VIDEO_FPS = float(
    os.environ.get("VIDEO_FPS", "25")
)

RGB_WIDTH = int(
    os.environ.get("RGB_WIDTH", "640")
)

RGB_HEIGHT = int(
    os.environ.get("RGB_HEIGHT", "360")
)

DEPTH_NEAR = float(
    os.environ.get("DEPTH_NEAR", "0.10")
)

DEPTH_FAR = float(
    os.environ.get("DEPTH_FAR", "5.00")
)

GOAL_ATTR_OVERRIDE = os.environ.get(
    "GOAL_ATTR",
    "",
).strip()

RUN_NAME = os.environ.get(
    "RUN_NAME",
    "Jul31_15-52-31_formal_seed3_1p5m_steps",
)

DEFAULT_OUTPUT_DIR = Path(
    LEGGED_GYM_ROOT_DIR
) / "logs" / "rotunbot_depth_paper_sru" / RUN_NAME / "visual_results"

OUTPUT_DIR = Path(
    os.environ.get(
        "OUTPUT_DIR",
        str(DEFAULT_OUTPUT_DIR),
    )
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_MP4 = Path(
    os.environ.get(
        "OUTPUT_MP4",
        str(
            OUTPUT_DIR
            / f"{SCENARIO}_robot_rgb_depth.mp4"
        ),
    )
)

OUTPUT_SUMMARY = OUTPUT_MP4.with_suffix(".txt")


# ----------------------------------------------------------------------
# 固定场景
# goal_offset表示目标点相对于初始位置的二维偏移
# yaw表示机器人初始偏航角，单位为弧度
# ----------------------------------------------------------------------

SCENARIOS = {
    "near": {
        "goal_offset": (1.5, 0.5),
        "yaw": 0.0,
    },
    "medium": {
        "goal_offset": (3.5, 1.5),
        "yaw": 0.0,
    },
    "far": {
        "goal_offset": (6.0, 2.0),
        "yaw": 0.0,
    },
    "heading": {
        "goal_offset": (4.0, 0.0),
        "yaw": math.pi,
    },
}


# ----------------------------------------------------------------------
# 目标点变量查找
# ----------------------------------------------------------------------

GOAL_ATTRIBUTE_CANDIDATES = [
    "target_positions",
    "target_position",
    "target_pos",
    "target_points",
    "target_point",
    "goal_positions",
    "goal_position",
    "goal_pos",
    "goals",
    "goal",
]


def is_goal_tensor(value, num_envs):
    if not torch.is_tensor(value):
        return False

    if value.ndim == 1:
        return value.numel() >= 2

    if value.ndim >= 2:
        return (
            value.shape[0] >= num_envs
            and value.shape[-1] >= 2
        )

    return False


def find_goal_storage(env):
    candidates = []

    if GOAL_ATTR_OVERRIDE:
        candidates.append(GOAL_ATTR_OVERRIDE)

    candidates.extend(GOAL_ATTRIBUTE_CANDIDATES)

    checked = set()

    for attribute_name in candidates:
        if attribute_name in checked:
            continue

        checked.add(attribute_name)

        if not hasattr(env, attribute_name):
            continue

        value = getattr(env, attribute_name)

        if is_goal_tensor(value, env.num_envs):
            return attribute_name, value

    # commands仅作为最后的兼容候选
    if hasattr(env, "commands"):
        value = getattr(env, "commands")

        if is_goal_tensor(value, env.num_envs):
            return "commands", value

    return None, None


def read_goal_xy(goal_tensor):
    if goal_tensor is None:
        return None

    if goal_tensor.ndim == 1:
        return (
            float(goal_tensor[0].item()),
            float(goal_tensor[1].item()),
        )

    return (
        float(goal_tensor[0, 0].item()),
        float(goal_tensor[0, 1].item()),
    )


def write_goal_xy(goal_tensor, goal_xy):
    if goal_tensor.ndim == 1:
        goal_tensor[0] = goal_xy[0]
        goal_tensor[1] = goal_xy[1]
        return

    goal_tensor[0, 0] = goal_xy[0]
    goal_tensor[0, 1] = goal_xy[1]


# ----------------------------------------------------------------------
# 场景设置
# ----------------------------------------------------------------------

def reset_policy_memory(actor_critic, device):
    done_mask = torch.ones(
        1,
        dtype=torch.bool,
        device=device,
    )

    try:
        actor_critic.reset(done_mask)
    except TypeError:
        try:
            actor_critic.reset()
        except Exception:
            pass
    except Exception:
        pass


def apply_scenario(env, actor_critic):
    goal_name, goal_tensor = find_goal_storage(env)

    start_x = float(env.root_states[0, 0].item())
    start_y = float(env.root_states[0, 1].item())
    start_z = float(env.root_states[0, 2].item())

    scenario_information = {
        "scenario": SCENARIO,
        "goal_storage": goal_name,
        "start_x": start_x,
        "start_y": start_y,
        "start_z": start_z,
    }

    if SCENARIO == "default":
        current_goal = read_goal_xy(goal_tensor)

        if current_goal is not None:
            scenario_information["goal_x"] = current_goal[0]
            scenario_information["goal_y"] = current_goal[1]

        return scenario_information

    if SCENARIO not in SCENARIOS:
        raise RuntimeError(
            f"未知场景：{SCENARIO}。"
            f"可选场景为default、near、medium、far、heading。"
        )

    if goal_tensor is None:
        related_attributes = [
            name
            for name in dir(env)
            if "goal" in name.lower()
            or "target" in name.lower()
        ]

        raise RuntimeError(
            "没有自动找到目标点Tensor。\n"
            f"包含goal或target的环境属性：{related_attributes}\n"
            "可以通过GOAL_ATTR指定实际目标点属性名。"
        )

    setting = SCENARIOS[SCENARIO]

    goal_offset_x, goal_offset_y = setting["goal_offset"]
    initial_yaw = setting["yaw"]

    goal_x = start_x + goal_offset_x
    goal_y = start_y + goal_offset_y

    with torch.no_grad():
        write_goal_xy(
            goal_tensor,
            (goal_x, goal_y),
        )

        roll_tensor = torch.zeros(
            1,
            device=env.device,
        )
        pitch_tensor = torch.zeros(
            1,
            device=env.device,
        )
        yaw_tensor = torch.tensor(
            [initial_yaw],
            dtype=torch.float32,
            device=env.device,
        )

        quaternion = quat_from_euler_xyz(
            roll_tensor,
            pitch_tensor,
            yaw_tensor,
        )[0]

        env.root_states[0, 3:7] = quaternion
        env.root_states[0, 7:13] = 0.0

        if hasattr(env, "episode_length_buf"):
            env.episode_length_buf[0] = 0

        if hasattr(env, "reset_buf"):
            env.reset_buf[0] = 0

        if hasattr(env, "last_actions"):
            env.last_actions[0] = 0.0

        if hasattr(env, "actions"):
            env.actions[0] = 0.0

    env.gym.set_actor_root_state_tensor(
        env.sim,
        gymtorch.unwrap_tensor(env.root_states),
    )

    reset_policy_memory(
        actor_critic,
        env.device,
    )

    if hasattr(env, "compute_observations"):
        env.compute_observations()

    scenario_information.update(
        {
            "goal_x": goal_x,
            "goal_y": goal_y,
            "initial_yaw": initial_yaw,
        }
    )

    return scenario_information


# ----------------------------------------------------------------------
# 机器人着色
# ----------------------------------------------------------------------

def color_robot(env):
    environment_handle = env.envs[0]

    actor_handle = env.gym.get_actor_handle(
        environment_handle,
        0,
    )

    rigid_body_count = env.gym.get_actor_rigid_body_count(
        environment_handle,
        actor_handle,
    )

    body_colors = [
        gymapi.Vec3(0.10, 0.45, 0.95),
        gymapi.Vec3(0.95, 0.25, 0.15),
        gymapi.Vec3(0.95, 0.75, 0.10),
        gymapi.Vec3(0.20, 0.80, 0.35),
        gymapi.Vec3(0.70, 0.25, 0.90),
    ]

    for body_index in range(rigid_body_count):
        body_color = body_colors[
            body_index % len(body_colors)
        ]

        env.gym.set_rigid_body_color(
            environment_handle,
            actor_handle,
            body_index,
            gymapi.MESH_VISUAL_AND_COLLISION,
            body_color,
        )

    print(
        f"ROBOT_RIGID_BODY_COUNT={rigid_body_count}"
    )


# ----------------------------------------------------------------------
# 第三人称RGB相机
# ----------------------------------------------------------------------

def create_observer_camera(env):
    properties = gymapi.CameraProperties()

    properties.width = RGB_WIDTH
    properties.height = RGB_HEIGHT
    properties.horizontal_fov = 70.0
    properties.enable_tensors = False

    # 使用机器人实际视觉模型
    properties.use_collision_geometry = False

    camera_handle = env.gym.create_camera_sensor(
        env.envs[0],
        properties,
    )

    if camera_handle < 0:
        raise RuntimeError(
            "第三人称RGB相机创建失败。"
        )

    return camera_handle


def update_observer_camera(env, camera_handle):
    """Use a high oblique camera that remains above the Maze walls."""

    root_position = (
        env.root_states[0, 0:3]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    # Maze墙高约2.185m。
    # 相机位于机器人斜上方，避免观察相机进入墙体。
    camera_position = root_position + np.array(
        [1.8, -1.8, 6.5],
        dtype=np.float64,
    )

    camera_target = root_position + np.array(
        [0.0, 0.0, 0.25],
        dtype=np.float64,
    )

    env.gym.set_camera_location(
        camera_handle,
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

def read_rgb_frame(env, camera_handle):
    image = env.gym.get_camera_image(
        env.sim,
        env.envs[0],
        camera_handle,
        gymapi.IMAGE_COLOR,
    )

    image_array = np.asarray(
        image,
        dtype=np.uint8,
    )

    expected_size = RGB_HEIGHT * RGB_WIDTH * 4

    if image_array.size != expected_size:
        raise RuntimeError(
            "RGB图像尺寸不正确："
            f"得到{image_array.shape}，"
            f"预期元素数量为{expected_size}。"
        )

    rgba = image_array.reshape(
        RGB_HEIGHT,
        RGB_WIDTH,
        4,
    )

    return cv2.cvtColor(
        rgba,
        cv2.COLOR_RGBA2BGR,
    )


# ----------------------------------------------------------------------
# 深度图
# ----------------------------------------------------------------------

def read_depth_frame(env):
    if not hasattr(env, "get_depth_meters"):
        raise RuntimeError(
            "当前环境没有get_depth_meters()接口。"
        )

    depth = env.get_depth_meters()
    if depth.dim() == 4:
        # The policy consumes both cameras.  Show left and right metric-depth
        # frames side by side instead of the legacy single-camera buffer.
        depth = torch.cat((depth[0, 0], depth[0, 1]), dim=1)
    elif depth.dim() == 3:
        depth = depth[0]
    else:
        raise RuntimeError(
            f"Unsupported metric depth shape: {tuple(depth.shape)}"
        )

    depth = (
        depth
        .detach()
        .float()
        .cpu()
        .numpy()
    )

    depth = np.nan_to_num(
        depth,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return depth


def colorize_depth(depth):
    valid_mask = (
        np.isfinite(depth)
        & (depth > 0.0)
    )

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

    # 近处为暖色，远处为冷色
    normalized = 1.0 - normalized

    depth_uint8 = np.uint8(
        np.clip(
            normalized * 255.0,
            0.0,
            255.0,
        )
    )

    color_depth = cv2.applyColorMap(
        depth_uint8,
        cv2.COLORMAP_TURBO,
    )

    color_depth[~valid_mask] = 0

    color_depth = cv2.resize(
        color_depth,
        (RGB_WIDTH, RGB_HEIGHT),
        interpolation=cv2.INTER_NEAREST,
    )

    return color_depth, valid_mask


# ----------------------------------------------------------------------
# 视频画面
# ----------------------------------------------------------------------

def make_combined_frame(
    rgb_frame,
    depth_frame,
    depth_valid_mask,
    step_index,
    reward_value,
    goal_distance,
):
    header_height = 44

    combined = np.zeros(
        (
            RGB_HEIGHT + header_height,
            RGB_WIDTH * 2,
            3,
        ),
        dtype=np.uint8,
    )

    combined[
        header_height:,
        0:RGB_WIDTH,
    ] = rgb_frame

    combined[
        header_height:,
        RGB_WIDTH:RGB_WIDTH * 2,
    ] = depth_frame

    cv2.putText(
        combined,
        "Robot RGB",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        combined,
        "Depth input: left | right metric depth",
        (RGB_WIDTH + 18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    information = (
        f"scenario={SCENARIO}  "
        f"step={step_index}  "
        f"reward={reward_value:.3f}"
    )

    if goal_distance is not None:
        information += (
            f"  goal_distance={goal_distance:.3f}m"
        )

    cv2.putText(
        combined,
        information,
        (16, RGB_HEIGHT + header_height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    valid_depth_values = depth_valid_mask.sum()

    cv2.putText(
        combined,
        (
            f"range={DEPTH_NEAR:.1f}m"
            f" to {DEPTH_FAR:.1f}m"
            f"  valid_pixels={valid_depth_values}"
        ),
        (
            RGB_WIDTH + 16,
            RGB_HEIGHT + header_height - 14,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return combined


def open_video_writer(
    output_path,
    fps,
    frame_width,
    frame_height,
):
    codec_candidates = [
        "mp4v",
        "avc1",
        "H264",
    ]

    for codec in codec_candidates:
        fourcc = cv2.VideoWriter_fourcc(
            *codec
        )

        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (frame_width, frame_height),
        )

        if writer.isOpened():
            print(f"VIDEO_CODEC={codec}")
            return writer

        writer.release()

    raise RuntimeError(
        "无法创建MP4编码器。"
        "请确认opencv-python-headless已正确安装。"
    )


# ----------------------------------------------------------------------
# 主程序
# ----------------------------------------------------------------------

def main():
    args = get_args()

    # 本脚本始终不创建Viewer
    args.headless = True

    # 无界面时仍保留图形设备，用于RGB和深度相机渲染
    if hasattr(args, "graphics_device_id"):
        if args.graphics_device_id < 0:
            args.graphics_device_id = getattr(
                args,
                "compute_device_id",
                0,
            )

    env_cfg, train_cfg = task_registry.get_cfgs(
        name=args.task
    )

    env_cfg.env.num_envs = 1

    if hasattr(env_cfg.env, "episode_length_s"):
        env_cfg.env.episode_length_s = max(
            float(env_cfg.env.episode_length_s),
            VIDEO_SECONDS + 5.0,
        )

    train_cfg.runner.resume = True
    train_cfg.runner.load_run = args.load_run
    train_cfg.runner.checkpoint = args.checkpoint

    env, _ = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg,
    )

    runner, _ = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
    )

    actor_critic = runner.alg.actor_critic
    actor_critic.eval()

    policy = runner.get_inference_policy(
        device=env.device
    )

    color_robot(env)

    camera_handle = create_observer_camera(env)

    scenario_information = apply_scenario(
        env,
        actor_critic,
    )

    goal_name, goal_tensor = find_goal_storage(env)

    observations = env.get_observations()

    control_dt = float(
        getattr(env, "dt", 0.02)
    )

    control_frequency = 1.0 / control_dt

    capture_interval = max(
        1,
        int(
            round(
                control_frequency
                / REQUESTED_VIDEO_FPS
            )
        ),
    )

    actual_video_fps = (
        control_frequency
        / capture_interval
    )

    total_control_steps = int(
        math.ceil(
            VIDEO_SECONDS
            / control_dt
        )
    )

    output_width = RGB_WIDTH * 2
    output_height = RGB_HEIGHT + 44

    writer = open_video_writer(
        OUTPUT_MP4,
        actual_video_fps,
        output_width,
        output_height,
    )

    frame_count = 0
    cumulative_reward = 0.0
    final_goal_distance = None
    termination_step = None

    print(
        f"SCENARIO={SCENARIO}"
    )
    print(
        f"CONTROL_DT={control_dt}"
    )
    print(
        f"CONTROL_FREQUENCY={control_frequency}"
    )
    print(
        f"CAPTURE_INTERVAL={capture_interval}"
    )
    print(
        f"ACTUAL_VIDEO_FPS={actual_video_fps}"
    )
    print(
        f"TOTAL_CONTROL_STEPS={total_control_steps}"
    )
    print(
        f"OUTPUT_MP4={OUTPUT_MP4}"
    )
    print(
        f"GOAL_STORAGE={goal_name}"
    )

    with torch.no_grad():
        for step_index in range(
            total_control_steps
        ):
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

            if hasattr(actor_critic, "reset"):
                try:
                    actor_critic.reset(dones)
                except Exception:
                    pass

            depth_debug_interval = max(
                1,
                int(round(1.0 / control_dt)),
            )

            if step_index % depth_debug_interval == 0:
                raw_depth = env.get_depth_meters()[0].detach()
                finite_mask = torch.isfinite(raw_depth)

                if torch.any(finite_mask):
                    finite_depth = raw_depth[finite_mask]

                    print(
                        "DEPTH_RAW "
                        f"step={step_index} "
                        f"min={finite_depth.min().item():.6f} "
                        f"max={finite_depth.max().item():.6f} "
                        f"mean={finite_depth.mean().item():.6f} "
                        f"std={finite_depth.std().item():.6f} "
                        f"finite={finite_depth.numel()}"
                    )
                else:
                    print(
                        f"DEPTH_RAW step={step_index} "
                        "NO_FINITE_PIXELS"
                    )

            if step_index % capture_interval == 0:
                update_observer_camera(
                    env,
                    camera_handle,
                )

                env.gym.step_graphics(
                    env.sim
                )

                env.gym.render_all_camera_sensors(
                    env.sim
                )

                rgb_frame = read_rgb_frame(
                    env,
                    camera_handle,
                )

                raw_depth = read_depth_frame(
                    env
                )

                (
                    visual_depth,
                    valid_depth_mask,
                ) = colorize_depth(
                    raw_depth
                )

                goal_xy = read_goal_xy(
                    goal_tensor
                )

                if goal_xy is not None:
                    root_x = float(
                        env.root_states[0, 0].item()
                    )
                    root_y = float(
                        env.root_states[0, 1].item()
                    )

                    final_goal_distance = math.sqrt(
                        (goal_xy[0] - root_x) ** 2
                        + (goal_xy[1] - root_y) ** 2
                    )
                else:
                    final_goal_distance = None

                combined_frame = make_combined_frame(
                    rgb_frame=rgb_frame,
                    depth_frame=visual_depth,
                    depth_valid_mask=valid_depth_mask,
                    step_index=step_index,
                    reward_value=reward_value,
                    goal_distance=final_goal_distance,
                )

                writer.write(
                    combined_frame
                )

                frame_count += 1

            if bool(dones[0].item()):
                termination_step = step_index

                print(
                    f"EPISODE_DONE_AT_STEP={step_index}"
                )

                break

    writer.release()

    summary_lines = [
        f"scenario={SCENARIO}",
        f"checkpoint={args.checkpoint}",
        f"load_run={args.load_run}",
        f"video_seconds_requested={VIDEO_SECONDS}",
        f"control_dt={control_dt}",
        f"video_fps={actual_video_fps}",
        f"frames_written={frame_count}",
        f"cumulative_reward={cumulative_reward}",
        f"termination_step={termination_step}",
        f"final_goal_distance={final_goal_distance}",
        f"goal_storage={goal_name}",
        f"output_mp4={OUTPUT_MP4}",
    ]

    for key, value in scenario_information.items():
        summary_lines.append(
            f"{key}={value}"
        )

    OUTPUT_SUMMARY.write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    print(
        f"FRAMES_WRITTEN={frame_count}"
    )
    print(
        f"CUMULATIVE_REWARD={cumulative_reward}"
    )
    print(
        f"FINAL_GOAL_DISTANCE={final_goal_distance}"
    )
    print(
        f"OUTPUT_SUMMARY={OUTPUT_SUMMARY}"
    )
    print(
        "ROTUNBOT_RGB_DEPTH_VIDEO=PASS"
    )

    sys.stdout.flush()
    sys.stderr.flush()

    # 绕过Isaac Gym相机析构阶段的Segmentation fault
    os._exit(0)


if __name__ == "__main__":
    main()
