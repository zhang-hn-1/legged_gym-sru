"""Load and validate the fixed maze_easy_v0 integration asset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class PaperSRUMazeAsset:
    """Validated Triangle Mesh and fixed navigation pair."""

    name: str
    vertices: np.ndarray
    triangles: np.ndarray
    valid_mask: np.ndarray
    spawn_mask: np.ndarray

    start_index: Tuple[int, int]
    goal_index: Tuple[int, int]

    start_position: Tuple[float, float, float]
    goal_position: Tuple[float, float]

    metadata: Dict[str, Any]


def repository_root() -> Path:
    """Return the legged_gym repository root."""

    return Path(__file__).resolve().parents[4]


def default_asset_directory() -> Path:
    """Return the directory containing generated Maze assets."""

    return (
        repository_root()
        / "evaluation_results"
        / "official_maze_generator_smoke"
    )


def validate_asset(asset: PaperSRUMazeAsset) -> None:
    """Validate mesh arrays, masks and fixed navigation positions."""

    vertices = asset.vertices
    triangles = asset.triangles
    valid_mask = asset.valid_mask
    spawn_mask = asset.spawn_mask

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise RuntimeError(
            f"Invalid vertices shape: {vertices.shape}"
        )

    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise RuntimeError(
            f"Invalid triangles shape: {triangles.shape}"
        )

    if vertices.dtype != np.float32:
        raise RuntimeError(
            f"Vertices must use float32, received {vertices.dtype}"
        )

    if triangles.dtype != np.uint32:
        raise RuntimeError(
            f"Triangles must use uint32, received {triangles.dtype}"
        )

    if not vertices.flags.c_contiguous:
        raise RuntimeError(
            "Vertices must be C-contiguous."
        )

    if not triangles.flags.c_contiguous:
        raise RuntimeError(
            "Triangles must be C-contiguous."
        )

    if not np.isfinite(vertices).all():
        raise RuntimeError(
            "Vertices contain NaN or Inf."
        )

    if triangles.size == 0:
        raise RuntimeError(
            "Triangle array is empty."
        )

    if int(triangles.max()) >= len(vertices):
        raise RuntimeError(
            "Triangle index exceeds vertex count."
        )

    if valid_mask.shape != spawn_mask.shape:
        raise RuntimeError(
            "Valid mask and spawn mask have different shapes."
        )

    if valid_mask.dtype != np.bool_:
        raise RuntimeError(
            f"Invalid valid_mask dtype: {valid_mask.dtype}"
        )

    if spawn_mask.dtype != np.bool_:
        raise RuntimeError(
            f"Invalid spawn_mask dtype: {spawn_mask.dtype}"
        )

    start_row, start_column = asset.start_index
    goal_row, goal_column = asset.goal_index

    rows, columns = valid_mask.shape

    for name, row, column in (
        ("start", start_row, start_column),
        ("goal", goal_row, goal_column),
    ):
        if row < 0 or row >= rows:
            raise RuntimeError(
                f"{name} row is out of range: {row}"
            )

        if column < 0 or column >= columns:
            raise RuntimeError(
                f"{name} column is out of range: {column}"
            )

    if not spawn_mask[start_row, start_column]:
        raise RuntimeError(
            "Fixed start index is outside spawn_mask."
        )

    if not valid_mask[goal_row, goal_column]:
        raise RuntimeError(
            "Fixed goal index is outside valid_mask."
        )

    minimum_xyz = vertices.min(axis=0)
    maximum_xyz = vertices.max(axis=0)

    start_x, start_y, start_z = asset.start_position
    goal_x, goal_y = asset.goal_position

    if not (
        minimum_xyz[0] <= start_x <= maximum_xyz[0]
        and minimum_xyz[1] <= start_y <= maximum_xyz[1]
    ):
        raise RuntimeError(
            "Fixed start position is outside the mesh bounds."
        )

    if not (
        minimum_xyz[0] <= goal_x <= maximum_xyz[0]
        and minimum_xyz[1] <= goal_y <= maximum_xyz[1]
    ):
        raise RuntimeError(
            "Fixed goal position is outside the mesh bounds."
        )

    if start_z <= float(minimum_xyz[2]):
        raise RuntimeError(
            f"Invalid start height: {start_z}"
        )

    point_a = vertices[triangles[:, 0]]
    point_b = vertices[triangles[:, 1]]
    point_c = vertices[triangles[:, 2]]

    double_areas = np.linalg.norm(
        np.cross(
            point_b - point_a,
            point_c - point_a,
        ),
        axis=1,
    )

    if np.any(double_areas <= 1e-10):
        raise RuntimeError(
            "Degenerate triangle detected."
        )


def load_maze_easy_v0(
    asset_directory: Path = None,
) -> PaperSRUMazeAsset:
    """Load the fixed maze_easy_v0 mesh and training pair."""

    if asset_directory is None:
        asset_directory = default_asset_directory()

    asset_directory = Path(asset_directory).resolve()

    mesh_path = (
        asset_directory
        / "maze_easy_v0_seed3_difficulty0.50_mesh.npz"
    )

    pair_path = (
        asset_directory
        / "maze_easy_v0_train_pair.json"
    )

    if not mesh_path.is_file():
        raise FileNotFoundError(
            f"Maze mesh file not found: {mesh_path}"
        )

    if not pair_path.is_file():
        raise FileNotFoundError(
            f"Maze pair file not found: {pair_path}"
        )

    mesh_data = np.load(
        mesh_path,
        allow_pickle=False,
    )

    pair_data = json.loads(
        pair_path.read_text(
            encoding="utf-8",
        )
    )

    vertices = np.ascontiguousarray(
        np.asarray(
            mesh_data["vertices"],
            dtype=np.float32,
        )
    )

    triangles = np.ascontiguousarray(
        np.asarray(
            mesh_data["triangles"],
            dtype=np.uint32,
        )
    )

    valid_mask = np.ascontiguousarray(
        np.asarray(
            mesh_data["valid_mask"],
            dtype=bool,
        )
    )

    spawn_mask = np.ascontiguousarray(
        np.asarray(
            mesh_data["spawn_mask"],
            dtype=bool,
        )
    )

    start_index_values = pair_data["start_index"]
    goal_index_values = pair_data["goal_index"]

    start_position_values = pair_data[
        "start_position"
    ]
    goal_position_values = pair_data[
        "goal_position"
    ]

    asset = PaperSRUMazeAsset(
        name=str(
            pair_data.get(
                "terrain_name",
                "maze_easy_v0",
            )
        ),
        vertices=vertices,
        triangles=triangles,
        valid_mask=valid_mask,
        spawn_mask=spawn_mask,
        start_index=(
            int(start_index_values[0]),
            int(start_index_values[1]),
        ),
        goal_index=(
            int(goal_index_values[0]),
            int(goal_index_values[1]),
        ),
        start_position=(
            float(start_position_values[0]),
            float(start_position_values[1]),
            float(start_position_values[2]),
        ),
        goal_position=(
            float(goal_position_values[0]),
            float(goal_position_values[1]),
        ),
        metadata=pair_data,
    )

    validate_asset(asset)

    return asset
