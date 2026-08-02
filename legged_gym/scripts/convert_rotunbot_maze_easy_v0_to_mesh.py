"""Convert an official SRU Maze height field to an Isaac Gym triangle mesh."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def build_triangle_mesh(
    heights_meters: np.ndarray,
    horizontal_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a regular height field into vertices and uint32 triangles."""

    if heights_meters.ndim != 2:
        raise ValueError(
            "heights_meters must be a two-dimensional array, "
            f"received shape={heights_meters.shape}"
        )

    rows, columns = heights_meters.shape

    if rows < 2 or columns < 2:
        raise ValueError(
            "Height field must contain at least two rows and columns."
        )

    terrain_size_x = rows * horizontal_scale
    terrain_size_y = columns * horizontal_scale

    x_coordinates = (
        np.arange(rows, dtype=np.float32)
        * horizontal_scale
        - 0.5 * terrain_size_x
    )

    y_coordinates = (
        np.arange(columns, dtype=np.float32)
        * horizontal_scale
        - 0.5 * terrain_size_y
    )

    grid_x, grid_y = np.meshgrid(
        x_coordinates,
        y_coordinates,
        indexing="ij",
    )

    vertices = np.column_stack(
        (
            grid_x.reshape(-1),
            grid_y.reshape(-1),
            heights_meters.astype(
                np.float32,
                copy=False,
            ).reshape(-1),
        )
    ).astype(
        np.float32,
        copy=False,
    )

    vertex_indices = np.arange(
        rows * columns,
        dtype=np.uint32,
    ).reshape(rows, columns)

    vertex_00 = vertex_indices[:-1, :-1].reshape(-1)
    vertex_10 = vertex_indices[1:, :-1].reshape(-1)
    vertex_11 = vertex_indices[1:, 1:].reshape(-1)
    vertex_01 = vertex_indices[:-1, 1:].reshape(-1)

    cell_count = (rows - 1) * (columns - 1)

    triangles = np.empty(
        (2 * cell_count, 3),
        dtype=np.uint32,
    )

    triangles[0::2, 0] = vertex_00
    triangles[0::2, 1] = vertex_10
    triangles[0::2, 2] = vertex_11

    triangles[1::2, 0] = vertex_00
    triangles[1::2, 1] = vertex_11
    triangles[1::2, 2] = vertex_01

    return (
        np.ascontiguousarray(vertices),
        np.ascontiguousarray(triangles),
    )


def validate_mesh(
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> float:
    """Validate shape, type, bounds and triangle area."""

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

    if not np.isfinite(vertices).all():
        raise RuntimeError(
            "Vertices contain NaN or Inf."
        )

    if triangles.size == 0:
        raise RuntimeError(
            "Triangle array is empty."
        )

    maximum_index = int(triangles.max())

    if maximum_index >= len(vertices):
        raise RuntimeError(
            "Triangle index exceeds vertex count: "
            f"maximum_index={maximum_index}, "
            f"vertices={len(vertices)}"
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

    minimum_double_area = float(
        double_areas.min()
    )

    if minimum_double_area <= 1e-10:
        raise RuntimeError(
            "Degenerate triangle detected: "
            f"minimum_double_area={minimum_double_area}"
        )

    return minimum_double_area


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]

    source_path = (
        repository_root
        / "evaluation_results"
        / "official_maze_generator_smoke"
        / "maze_easy_v0_seed3_difficulty0.50.npz"
    )

    if not source_path.is_file():
        raise FileNotFoundError(
            f"Height-field file not found: {source_path}"
        )

    source = np.load(
        source_path,
        allow_pickle=False,
    )

    heights_units = np.asarray(
        source["heights"],
        dtype=np.int16,
    )

    horizontal_scale = float(
        source["horizontal_scale"]
    )
    vertical_scale = float(
        source["vertical_scale"]
    )

    heights_meters = (
        heights_units.astype(np.float32)
        * vertical_scale
    )

    vertices, triangles = build_triangle_mesh(
        heights_meters=heights_meters,
        horizontal_scale=horizontal_scale,
    )

    minimum_double_area = validate_mesh(
        vertices=vertices,
        triangles=triangles,
    )

    output_dir = source_path.parent
    output_path = (
        output_dir
        / "maze_easy_v0_seed3_difficulty0.50_mesh.npz"
    )
    summary_path = (
        output_dir
        / "maze_easy_v0_seed3_difficulty0.50_mesh_summary.txt"
    )

    np.savez_compressed(
        output_path,
        vertices=vertices,
        triangles=triangles,
        height_field_shape=np.asarray(
            heights_units.shape,
            dtype=np.int32,
        ),
        horizontal_scale=np.asarray(
            horizontal_scale,
            dtype=np.float32,
        ),
        vertical_scale=np.asarray(
            vertical_scale,
            dtype=np.float32,
        ),
        valid_mask=np.asarray(
            source["valid_mask"],
            dtype=bool,
        ),
        spawn_mask=np.asarray(
            source["spawn_mask"],
            dtype=bool,
        ),
    )

    minimum_position = vertices.min(axis=0)
    maximum_position = vertices.max(axis=0)

    summary_lines = [
        f"source_path={source_path}",
        f"output_path={output_path}",
        f"height_field_shape={heights_units.shape}",
        f"horizontal_scale={horizontal_scale}",
        f"vertical_scale={vertical_scale}",
        f"vertices_shape={vertices.shape}",
        f"vertices_dtype={vertices.dtype}",
        f"triangles_shape={triangles.shape}",
        f"triangles_dtype={triangles.dtype}",
        f"triangle_index_min={int(triangles.min())}",
        f"triangle_index_max={int(triangles.max())}",
        (
            "mesh_min_xyz="
            f"({minimum_position[0]:.6f},"
            f"{minimum_position[1]:.6f},"
            f"{minimum_position[2]:.6f})"
        ),
        (
            "mesh_max_xyz="
            f"({maximum_position[0]:.6f},"
            f"{maximum_position[1]:.6f},"
            f"{maximum_position[2]:.6f})"
        ),
        f"minimum_double_area={minimum_double_area:.12f}",
        (
            "vertices_bytes="
            f"{vertices.nbytes}"
        ),
        (
            "triangles_bytes="
            f"{triangles.nbytes}"
        ),
        "maze_easy_v0_triangle_mesh=PASS",
    ]

    summary_path.write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(summary_lines))
    print(f"summary_path={summary_path}")


if __name__ == "__main__":
    main()
