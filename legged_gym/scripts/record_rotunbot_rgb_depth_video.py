import os
import sys
import math
from pathlib import Path

# Isaac Gym必须先于torch导入。
import isaacgym
from isaacgym import gymapi
import torch
import numpy as np

from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.torch_jit_compat import (
    disable_torch_jit_gpu_fusion,
)
from legged_gym.envs.rotunbot.target_point.rotunbot_target_depth import (
    RotunbotTargetDepth,
)


RGB_WIDTH = 640
RGB_HEIGHT = 360
VIDEO_STEPS = 300
VIDEO_FPS = 30


# 保存原始_create_envs方法。
_original_create_envs = RotunbotTargetDepth._create_envs


def _create_envs_with_video_camera(self):
    """
    在原有机器人深度相机之外，为第一个环境增加第三人称RGB相机。

    该方法在gym.prepare_sim之前执行，因此可以安全创建相机传感器。
    """
    _original_create_envs(self)

    camera_properties = gymapi.CameraProperties()
    camera_properties.width = RGB_WIDTH
    camera_properties.height = RGB_HEIGHT
    camera_properties.horizontal_fov = 75.0
    camera_properties.near_plane = 0.05
    camera_properties.far_plane = 20.0
    camera_properties.enable_tensors = False
    camera_properties.use_collision_geometry = False

    self.video_camera_handle = self.gym.create_camera_sensor(
        self.envs[0],
        camera_properties,
    )

    if self.video_camera_handle < 0:
        raise RuntimeError(
            "THIRD_PERSON_CAMERA_CREATE=FAIL"
        )

    self.video_camera_width = RGB_WIDTH
    self.video_camera_height = RGB_HEIGHT

    print(
        "THIRD_PERSON_CAMERA_CREATE=PASS",
        flush=True,
    )


# 临时修改已注册的环境类，不修改正式环境源文件。
RotunbotTargetDepth._create_envs = (
    _create_envs_with_video_camera
)


def save_ppm(
    path: Path,
    image: np.ndarray,
) -> None:
    """
    保存RGB格式的二进制PPM图像。
    """
    if image.dtype != np.uint8:
        raise TypeError(
            f"图像数据类型应为uint8，当前为{image.dtype}"
        )

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"图像形状错误：{image.shape}"
        )

    height, width, _ = image.shape

    with path.open("wb") as file:
        file.write(
            f"P6\n{width} {height}\n255\n".encode(
                "ascii"
            )
        )
        file.write(image.tobytes())


def depth_to_rgb(
    depth_meters: torch.Tensor,
    near_plane: float,
    far_plane: float,
) -> np.ndarray:
    """
    将深度图转换为灰度RGB图。

    近处显示为白色，远处显示为黑色。
    """
    depth = depth_meters.detach().float()

    depth = torch.nan_to_num(
        depth,
        nan=far_plane,
        posinf=far_plane,
        neginf=far_plane,
    )

    depth = torch.clamp(
        depth,
        min=near_plane,
        max=far_plane,
    )

    normalized = (
        far_plane - depth
    ) / (
        far_plane - near_plane
    )

    gray = torch.clamp(
        normalized * 255.0,
        min=0.0,
        max=255.0,
    ).to(torch.uint8)

    gray_numpy = gray.cpu().numpy()

    # 128×72放大为640×360。
    scale_y = RGB_HEIGHT // gray_numpy.shape[0]
    scale_x = RGB_WIDTH // gray_numpy.shape[1]

    gray_numpy = np.repeat(
        gray_numpy,
        scale_y,
        axis=0,
    )
    gray_numpy = np.repeat(
        gray_numpy,
        scale_x,
        axis=1,
    )

    gray_numpy = gray_numpy[
        :RGB_HEIGHT,
        :RGB_WIDTH,
    ]

    return np.repeat(
        gray_numpy[:, :, None],
        3,
        axis=2,
    )


def quaternion_to_yaw(
    quaternion: torch.Tensor,
) -> float:
    """
    根据四元数计算机器人偏航角。

    quaternion依次包含x、y、z、w四个分量。
    """
    x = float(quaternion[0])
    y = float(quaternion[1])
    z = float(quaternion[2])
    w = float(quaternion[3])

    sin_yaw = 2.0 * (
        w * z + x * y
    )
    cos_yaw = 1.0 - 2.0 * (
        y * y + z * z
    )

    return math.atan2(
        sin_yaw,
        cos_yaw,
    )


def update_third_person_camera(
    env,
) -> None:
    """
    将第三人称相机放在机器人后上方，并保持斜侧视角。
    """
    root_state = env.root_states[0]

    robot_x = float(root_state[0])
    robot_y = float(root_state[1])
    robot_z = float(root_state[2])

    yaw = quaternion_to_yaw(
        root_state[3:7]
    )

    forward_x = math.cos(yaw)
    forward_y = math.sin(yaw)

    side_x = -forward_y
    side_y = forward_x

    # 后方3.2m、侧方1.3m、上方1.8m。
    camera_x = (
        robot_x
        - 3.2 * forward_x
        + 1.3 * side_x
    )
    camera_y = (
        robot_y
        - 3.2 * forward_y
        + 1.3 * side_y
    )
    camera_z = robot_z + 1.8

    # 相机朝向机器人前方略高的位置。
    target_x = robot_x + 0.35 * forward_x
    target_y = robot_y + 0.35 * forward_y
    target_z = robot_z + 0.25

    env.gym.set_camera_location(
        env.video_camera_handle,
        env.envs[0],
        gymapi.Vec3(
            camera_x,
            camera_y,
            camera_z,
        ),
        gymapi.Vec3(
            target_x,
            target_y,
            target_z,
        ),
    )


def get_rgb_frame(
    env,
) -> np.ndarray:
    """
    读取第三人称相机的RGB图像。
    """
    raw_image = env.gym.get_camera_image(
        env.sim,
        env.envs[0],
        env.video_camera_handle,
        gymapi.IMAGE_COLOR,
    )

    image = np.asarray(
        raw_image,
        dtype=np.uint8,
    )

    expected_size = (
        RGB_HEIGHT
        * RGB_WIDTH
        * 4
    )

    if image.size != expected_size:
        raise RuntimeError(
            "RGB_IMAGE_SIZE_FAIL:"
            f"{image.size}!={expected_size}"
        )

    rgba = image.reshape(
        RGB_HEIGHT,
        RGB_WIDTH,
        4,
    )

    return rgba[:, :, :3].copy()


def main() -> None:
    jit_results = (
        disable_torch_jit_gpu_fusion()
    )

    for name, result in jit_results.items():
        print(
            f"{name}={result}",
            flush=True,
        )

    print(
        "TORCH_JIT_GPU_FUSION_DISABLED=PASS",
        flush=True,
    )

    args = get_args()

    env_cfg, _ = task_registry.get_cfgs(
        name=args.task
    )

    # 视频仅创建一个环境。
    env_cfg.env.num_envs = 1

    # 每个策略步更新深度图。
    env_cfg.depth.update_interval = 1
    env_cfg.depth.rotation_name = "identity"

    env, _ = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg,
    )

    repo_root = (
        Path(__file__).resolve().parents[2]
    )

    output_root = (
        repo_root
        / "artifacts"
        / "rotunbot_rgb_depth_video"
    )

    frame_dir = output_root / "frames"

    frame_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for old_frame in frame_dir.glob(
        "frame_*.ppm"
    ):
        old_frame.unlink()

    near_plane = float(
        env.cfg.depth.near_plane
    )
    far_plane = float(
        env.cfg.depth.far_plane
    )

    actions = torch.zeros(
        (
            env.num_envs,
            env.num_actions,
        ),
        device=env.device,
        dtype=torch.float32,
    )

    print(
        f"VIDEO_OUTPUT_DIR={output_root}",
        flush=True,
    )
    print(
        f"VIDEO_STEPS={VIDEO_STEPS}",
        flush=True,
    )

    for step in range(VIDEO_STEPS):
        phase = step * 0.04

        # 给两个关节加入低幅周期动作。
        actions[:, 0] = (
            0.18 * math.sin(phase)
        )

        if env.num_actions > 1:
            actions[:, 1] = (
                0.12
                * math.cos(
                    phase * 0.65
                )
            )

        env.step(actions)

        update_third_person_camera(env)

        env.gym.step_graphics(env.sim)
        env.gym.render_all_camera_sensors(
            env.sim
        )

        rgb_frame = get_rgb_frame(env)

        depth_meters = (
            env.get_depth_meters()[0]
        )

        depth_frame = depth_to_rgb(
            depth_meters=depth_meters,
            near_plane=near_plane,
            far_plane=far_plane,
        )

        # 中间加入4像素白色分隔线。
        separator = np.full(
            (
                RGB_HEIGHT,
                4,
                3,
            ),
            255,
            dtype=np.uint8,
        )

        composite = np.concatenate(
            (
                rgb_frame,
                separator,
                depth_frame,
            ),
            axis=1,
        )

        frame_path = (
            frame_dir
            / f"frame_{step:06d}.ppm"
        )

        save_ppm(
            frame_path,
            composite,
        )

        if (
            step == 0
            or (step + 1) % 50 == 0
        ):
            print(
                f"VIDEO_STEP={step + 1} "
                f"DEPTH_MIN="
                f"{float(depth_meters.min()):.6f} "
                f"DEPTH_MEDIAN="
                f"{float(depth_meters.median()):.6f} "
                f"DEPTH_MAX="
                f"{float(depth_meters.max()):.6f}",
                flush=True,
            )

    print(
        "ROTUNBOT_RGB_DEPTH_VIDEO_FRAMES=PASS",
        flush=True,
    )

    sys.stdout.flush()
    sys.stderr.flush()

    # 当前EGL环境在正常销毁Vulkan上下文时可能段错误。
    os._exit(0)


if __name__ == "__main__":
    main()
