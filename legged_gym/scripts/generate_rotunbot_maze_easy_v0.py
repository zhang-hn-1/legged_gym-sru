"""Generate one official SRU Maze terrain without IsaacLab or CUDA."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


def install_torch_stub() -> None:
    """Provide only the torch.from_numpy interface used by the terrain code."""

    class ArrayWrapper:
        def __init__(self, array):
            self.array = np.asarray(array)

        def unsqueeze(self, axis):
            return np.expand_dims(self.array, axis)

    torch_module = types.ModuleType("torch")
    torch_module.from_numpy = lambda array: ArrayWrapper(array)

    sys.modules["torch"] = torch_module


def install_isaaclab_stub() -> None:
    """Replace the IsaacLab mesh decorator with an identity decorator."""

    isaaclab_module = types.ModuleType("isaaclab")
    terrains_module = types.ModuleType("isaaclab.terrains")
    height_field_module = types.ModuleType(
        "isaaclab.terrains.height_field"
    )
    utils_module = types.ModuleType(
        "isaaclab.terrains.height_field.utils"
    )

    def height_field_to_mesh(function):
        return function

    utils_module.height_field_to_mesh = height_field_to_mesh

    isaaclab_module.terrains = terrains_module
    terrains_module.height_field = height_field_module
    height_field_module.utils = utils_module

    sys.modules["isaaclab"] = isaaclab_module
    sys.modules["isaaclab.terrains"] = terrains_module
    sys.modules[
        "isaaclab.terrains.height_field"
    ] = height_field_module
    sys.modules[
        "isaaclab.terrains.height_field.utils"
    ] = utils_module


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(
        module_name,
        str(path),
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Unable to load module from {path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def create_preview(
    heights: np.ndarray,
    valid_mask: np.ndarray,
    spawn_mask: np.ndarray,
) -> np.ndarray:
    height_image = np.zeros(
        (*heights.shape, 3),
        dtype=np.uint8,
    )

    height_image[heights == 0] = (40, 40, 40)
    height_image[heights > 0] = (235, 235, 235)
    height_image[heights < 0] = (40, 40, 230)

    valid_image = np.zeros_like(height_image)
    valid_image[valid_mask] = (80, 200, 80)
    valid_image[~valid_mask] = (30, 30, 30)

    spawn_image = np.zeros_like(height_image)
    spawn_image[spawn_mask] = (220, 180, 50)
    spawn_image[~spawn_mask] = (30, 30, 30)

    preview = np.concatenate(
        [
            height_image,
            valid_image,
            spawn_image,
        ],
        axis=1,
    )

    return cv2.resize(
        preview,
        None,
        fx=2.0,
        fy=2.0,
        interpolation=cv2.INTER_NEAREST,
    )


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]

    source_dir = (
        repository_root
        / "legged_gym"
        / "envs"
        / "rotunbot"
        / "target_point"
        / "paper_sru_maze_official"
    )

    if not source_dir.is_dir():
        raise RuntimeError(
            f"Official terrain directory not found: {source_dir}"
        )

    install_torch_stub()
    install_isaaclab_stub()

    package_name = "official_sru_terrains_runtime"

    package_module = types.ModuleType(package_name)
    package_module.__path__ = [str(source_dir)]
    sys.modules[package_name] = package_module

    load_module(
        f"{package_name}.terrain_constants",
        source_dir / "terrain_constants.py",
    )

    terrain_module = load_module(
        f"{package_name}.hf_terrains_maze",
        source_dir / "hf_terrains_maze.py",
    )

    seed = 3
    difficulty = 0.5

    cfg = SimpleNamespace(
        size=(30.0, 30.0),
        horizontal_scale=0.1,
        vertical_scale=0.005,
        grid_size=(15, 15),
        cell_size=2.0,
        wall_height=1.5,
        open_probability=0.9,
        add_noise_to_flat=False,
        add_goal=True,
        randomize_wall=False,
        random_wall_ratio=0.5,
        non_maze_terrain=False,
        stairs=False,
        add_stairs_to_maze=False,
        dynamic_obstacles=False,
        rng=np.random.default_rng(seed),
        height_field_visual=None,
        height_field_valid_mask=None,
        height_field_platform_mask=None,
        height_field_spawn_mask=None,
    )

    heights = terrain_module.maze_terrain(
        difficulty=difficulty,
        cfg=cfg,
    )

    heights = np.asarray(heights)
    visual_heights = np.asarray(
        cfg.height_field_visual
    )[0]
    valid_mask = np.asarray(
        cfg.height_field_valid_mask
    )[0].astype(bool)
    platform_mask = np.asarray(
        cfg.height_field_platform_mask
    )[0].astype(bool)
    spawn_mask = np.asarray(
        cfg.height_field_spawn_mask
    )[0].astype(bool)

    expected_shape = (300, 300)

    if heights.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected height-field shape: {heights.shape}"
        )

    if visual_heights.shape != expected_shape:
        raise RuntimeError(
            "Unexpected visual height-field shape: "
            f"{visual_heights.shape}"
        )

    if valid_mask.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected valid-mask shape: {valid_mask.shape}"
        )

    if spawn_mask.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected spawn-mask shape: {spawn_mask.shape}"
        )

    if not np.array_equal(
        heights,
        visual_heights,
    ):
        raise RuntimeError(
            "Returned heights differ from stored visual heights."
        )

    if not np.any(heights > 0):
        raise RuntimeError(
            "Maze contains no positive-height obstacles."
        )

    if not np.any(valid_mask):
        raise RuntimeError(
            "Maze contains no valid goal positions."
        )

    if not np.any(spawn_mask):
        raise RuntimeError(
            "Maze contains no valid spawn positions."
        )

    if np.any(spawn_mask & ~valid_mask):
        raise RuntimeError(
            "Spawn mask contains cells outside valid mask."
        )

    output_dir = (
        repository_root
        / "evaluation_results"
        / "official_maze_generator_smoke"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    stem = f"maze_easy_v0_seed{seed}_difficulty{difficulty:.2f}"

    npz_path = output_dir / f"{stem}.npz"
    preview_path = output_dir / f"{stem}_preview.png"
    summary_path = output_dir / f"{stem}_summary.txt"

    np.savez_compressed(
        npz_path,
        heights=heights,
        valid_mask=valid_mask,
        spawn_mask=spawn_mask,
        platform_mask=platform_mask,
        seed=np.asarray(seed),
        difficulty=np.asarray(difficulty),
        horizontal_scale=np.asarray(
            cfg.horizontal_scale
        ),
        vertical_scale=np.asarray(
            cfg.vertical_scale
        ),
    )

    preview = create_preview(
        heights=heights,
        valid_mask=valid_mask,
        spawn_mask=spawn_mask,
    )

    if not cv2.imwrite(
        str(preview_path),
        preview,
    ):
        raise RuntimeError(
            f"Failed to write preview: {preview_path}"
        )

    wall_cells = int(
        np.count_nonzero(heights > 0)
    )
    pit_cells = int(
        np.count_nonzero(heights < 0)
    )
    ground_cells = int(
        np.count_nonzero(heights == 0)
    )
    valid_cells = int(
        np.count_nonzero(valid_mask)
    )
    spawn_cells = int(
        np.count_nonzero(spawn_mask)
    )
    platform_cells = int(
        np.count_nonzero(platform_mask)
    )

    summary_lines = [
        f"seed={seed}",
        f"difficulty={difficulty}",
        f"shape={heights.shape}",
        f"dtype={heights.dtype}",
        f"minimum_height_units={int(heights.min())}",
        f"maximum_height_units={int(heights.max())}",
        (
            "maximum_height_meters="
            f"{float(heights.max()) * cfg.vertical_scale:.6f}"
        ),
        f"wall_cells={wall_cells}",
        f"pit_cells={pit_cells}",
        f"ground_cells={ground_cells}",
        f"valid_goal_cells={valid_cells}",
        f"valid_spawn_cells={spawn_cells}",
        f"platform_cells={platform_cells}",
        f"npz_path={npz_path}",
        f"preview_path={preview_path}",
        "maze_easy_v0_numpy=PASS",
    ]

    summary_path.write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(summary_lines))
    print(f"summary_path={summary_path}")


if __name__ == "__main__":
    main()
