import os
import sys
from pathlib import Path

import isaacgym
from isaacgym import gymapi
import torch
import numpy as np

from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.torch_jit_compat import (
    disable_torch_jit_gpu_fusion,
)


def save_pgm(
    path: Path,
    image: np.ndarray,
) -> None:
    """保存8位灰度PGM图像。"""
    if image.dtype != np.uint8:
        raise TypeError(
            f"PGM图像必须为uint8，当前为{image.dtype}"
        )

    height, width = image.shape

    with path.open("wb") as file:
        header = (
            f"P5\n{width} {height}\n255\n"
        ).encode("ascii")

        file.write(header)
        file.write(image.tobytes())


def depth_to_gray(
    depth_meters: torch.Tensor,
    near_plane: float,
    far_plane: float,
) -> np.ndarray:
    """
    将深度转换为灰度图。

    近处为亮色，远处为暗色。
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

    return gray.cpu().numpy()


def main() -> None:
    jit_results = disable_torch_jit_gpu_fusion()

    for name, result in jit_results.items():
        print(
            f"{name}={result}",
            flush=True,
        )

    args = get_args()

    env_cfg, _ = task_registry.get_cfgs(
        name=args.task
    )

    # 视频只使用一个环境。
    env_cfg.env.num_envs = 1

    # 每个仿真步都更新深度图，使视频更连贯。
    env_cfg.depth.update_interval = 1
    env_cfg.depth.rotation_name = "identity"

    env, _ = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg,
    )

    output_root = Path(
        "artifacts/rotunbot_depth_video"
    ).resolve()

    frame_dir = output_root / "frames"
    frame_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 清除旧帧，防止混入上一次录制。
    for old_frame in frame_dir.glob(
        "frame_*.pgm"
    ):
        old_frame.unlink()

    near_plane = float(
        env.cfg.depth.near_plane
    )
    far_plane = float(
        env.cfg.depth.far_plane
    )

    num_steps = 300

    actions = torch.zeros(
        (
            env.num_envs,
            env.num_actions,
        ),
        device=env.device,
        dtype=torch.float32,
    )

    print(
        f"VIDEO_FRAME_DIR={frame_dir}",
        flush=True,
    )
    print(
        f"VIDEO_NUM_STEPS={num_steps}",
        flush=True,
    )

    for step in range(num_steps):
        # 使用小幅周期动作，让相机视角产生运动。
        phase = step * 0.04

        actions[:, 0] = (
            0.18
            * torch.sin(
                torch.tensor(
                    phase,
                    device=env.device,
                )
            )
        )

        if env.num_actions > 1:
            actions[:, 1] = (
                0.10
                * torch.cos(
                    torch.tensor(
                        phase * 0.6,
                        device=env.device,
                    )
                )
            )

        env.step(actions)

        depth_meters = (
            env.get_depth_meters()[0]
        )

        gray = depth_to_gray(
            depth_meters=depth_meters,
            near_plane=near_plane,
            far_plane=far_plane,
        )

        frame_path = (
            frame_dir
            / f"frame_{step:06d}.pgm"
        )

        save_pgm(
            frame_path,
            gray,
        )

        if (
            step == 0
            or (step + 1) % 50 == 0
        ):
            print(
                f"VIDEO_STEP={step + 1} "
                f"DEPTH_MIN={float(depth_meters.min()):.6f} "
                f"DEPTH_MEDIAN={float(depth_meters.median()):.6f} "
                f"DEPTH_MAX={float(depth_meters.max()):.6f}",
                flush=True,
            )

    print(
        "ROTUNBOT_DEPTH_VIDEO_FRAMES=PASS",
        flush=True,
    )

    sys.stdout.flush()
    sys.stderr.flush()

    # 当前EGL环境在销毁Vulkan仿真时可能发生段错误。
    # 视频帧已经全部写入，因此直接正常结束测试进程。
    os._exit(0)


if __name__ == "__main__":
    main()
