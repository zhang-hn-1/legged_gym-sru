from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import math
import numpy as np


@dataclass(frozen=True)
class SceneSpec:
    name: str
    start_position: Tuple[float, float, float]
    goal_position: Tuple[float, float]
    camera_offset: Tuple[float, float, float]
    vertices: np.ndarray
    triangles: np.ndarray


class MeshBuilder:
    def __init__(self):
        self.vertices: List[Tuple[float, float, float]] = []
        self.triangles: List[Tuple[int, int, int]] = []

    def add_box(
        self,
        center: Sequence[float],
        size: Sequence[float],
    ):
        cx, cy, cz = [float(value) for value in center]
        sx, sy, sz = [float(value) for value in size]

        hx = 0.5 * sx
        hy = 0.5 * sy
        hz = 0.5 * sz

        base = len(self.vertices)

        self.vertices.extend(
            [
                (cx - hx, cy - hy, cz - hz),
                (cx + hx, cy - hy, cz - hz),
                (cx + hx, cy + hy, cz - hz),
                (cx - hx, cy + hy, cz - hz),
                (cx - hx, cy - hy, cz + hz),
                (cx + hx, cy - hy, cz + hz),
                (cx + hx, cy + hy, cz + hz),
                (cx - hx, cy + hy, cz + hz),
            ]
        )

        faces = [
            (0, 2, 1), (0, 3, 2),
            (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4),
            (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6),
            (3, 0, 4), (3, 4, 7),
        ]

        self.triangles.extend(
            [
                (base + a, base + b, base + c)
                for a, b, c in faces
            ]
        )

    def add_cylinder(
        self,
        center: Sequence[float],
        radius: float,
        height: float,
        segments: int = 16,
    ):
        cx, cy, cz = [float(value) for value in center]
        radius = float(radius)
        height = float(height)

        bottom_z = cz - 0.5 * height
        top_z = cz + 0.5 * height

        base = len(self.vertices)

        self.vertices.append((cx, cy, bottom_z))
        self.vertices.append((cx, cy, top_z))

        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            x = cx + radius * math.cos(angle)
            y = cy + radius * math.sin(angle)

            self.vertices.append((x, y, bottom_z))
            self.vertices.append((x, y, top_z))

        for index in range(segments):
            next_index = (index + 1) % segments

            bottom_i = base + 2 + 2 * index
            top_i = bottom_i + 1
            bottom_j = base + 2 + 2 * next_index
            top_j = bottom_j + 1

            self.triangles.append(
                (base, bottom_j, bottom_i)
            )
            self.triangles.append(
                (base + 1, top_i, top_j)
            )
            self.triangles.append(
                (bottom_i, bottom_j, top_j)
            )
            self.triangles.append(
                (bottom_i, top_j, top_i)
            )

    def arrays(self):
        vertices = np.asarray(
            self.vertices,
            dtype=np.float32,
        )
        triangles = np.asarray(
            self.triangles,
            dtype=np.uint32,
        )

        return (
            np.ascontiguousarray(vertices),
            np.ascontiguousarray(triangles),
        )


def add_floor(
    builder: MeshBuilder,
    size_x: float = 14.0,
    size_y: float = 14.0,
    thickness: float = 0.10,
):
    builder.add_box(
        center=(0.0, 0.0, -0.5 * thickness),
        size=(size_x, size_y, thickness),
    )


def build_pillars_scene() -> SceneSpec:
    builder = MeshBuilder()
    add_floor(builder)

    pillar_positions = [
        (-3.6, -2.0),
        (-3.2, 1.8),
        (-2.0, 0.0),
        (-1.4, 3.2),
        (-0.8, -3.2),
        (0.3, 1.4),
        (1.1, -1.2),
        (1.8, 3.0),
        (2.6, 0.4),
        (3.1, -2.8),
        (4.1, 2.0),
        (4.5, -0.5),
    ]

    for x, y in pillar_positions:
        builder.add_cylinder(
            center=(x, y, 0.75),
            radius=0.32,
            height=1.50,
            segments=16,
        )

    vertices, triangles = builder.arrays()

    return SceneSpec(
        name="pillars",
        start_position=(-5.5, 0.0, 0.45),
        goal_position=(5.5, 0.0),
        camera_offset=(-3.2, -3.2, 2.2),
        vertices=vertices,
        triangles=triangles,
    )


def build_maze_scene() -> SceneSpec:
    builder = MeshBuilder()
    add_floor(builder)

    wall_height = 1.50
    wall_thickness = 0.20

    outer_walls = [
        ((0.0, -6.5, 0.75), (13.0, wall_thickness, wall_height)),
        ((0.0, 6.5, 0.75), (13.0, wall_thickness, wall_height)),
        ((-6.5, 0.0, 0.75), (wall_thickness, 13.0, wall_height)),
        ((6.5, 0.0, 0.75), (wall_thickness, 13.0, wall_height)),
    ]

    for center, size in outer_walls:
        builder.add_box(center, size)

    # 三道交替开口墙，形成长距离S形通道
    builder.add_box(
        center=(-2.5, -1.75, 0.75),
        size=(wall_thickness, 8.50, wall_height),
    )
    builder.add_box(
        center=(0.0, 1.75, 0.75),
        size=(wall_thickness, 8.50, wall_height),
    )
    builder.add_box(
        center=(2.5, -1.75, 0.75),
        size=(wall_thickness, 8.50, wall_height),
    )

    # 短死胡同
    builder.add_box(
        center=(-4.4, 1.8, 0.75),
        size=(3.0, wall_thickness, wall_height),
    )

    vertices, triangles = builder.arrays()

    return SceneSpec(
        name="maze",
        start_position=(-5.4, -5.4, 0.45),
        goal_position=(5.4, 5.4),
        camera_offset=(-3.8, -3.8, 2.8),
        vertices=vertices,
        triangles=triangles,
    )


def build_stairs_scene() -> SceneSpec:
    builder = MeshBuilder()
    add_floor(builder)

    wall_height = 1.20

    # 两侧墙体限制机器人从楼梯侧面绕行
    builder.add_box(
        center=(0.0, -2.0, 0.60),
        size=(12.0, 0.20, wall_height),
    )
    builder.add_box(
        center=(0.0, 2.0, 0.60),
        size=(12.0, 0.20, wall_height),
    )

    step_depth = 0.45
    step_height = 0.08
    stair_width = 3.60
    ascending_count = 8

    ascending_start_x = -2.80

    for index in range(ascending_count):
        height = step_height * (index + 1)
        x = ascending_start_x + step_depth * index

        builder.add_box(
            center=(x, 0.0, 0.5 * height),
            size=(step_depth, stair_width, height),
        )

    plateau_height = step_height * ascending_count

    builder.add_box(
        center=(1.05, 0.0, 0.5 * plateau_height),
        size=(1.20, stair_width, plateau_height),
    )

    descending_start_x = 1.875

    for index in range(ascending_count):
        height = step_height * (ascending_count - index)
        x = descending_start_x + step_depth * index

        builder.add_box(
            center=(x, 0.0, 0.5 * height),
            size=(step_depth, stair_width, height),
        )

    vertices, triangles = builder.arrays()

    return SceneSpec(
        name="stairs",
        start_position=(-5.5, 0.0, 0.45),
        goal_position=(5.5, 0.0),
        camera_offset=(-3.8, -3.2, 2.6),
        vertices=vertices,
        triangles=triangles,
    )


def point_inside_rectangle(
    x: float,
    y: float,
    rectangle: Tuple[float, float, float, float],
) -> bool:
    center_x, center_y, size_x, size_y = rectangle

    return (
        abs(x - center_x) < 0.5 * size_x
        and abs(y - center_y) < 0.5 * size_y
    )


def build_pits_scene() -> SceneSpec:
    builder = MeshBuilder()

    floor_half_size = 6.5
    cell_size = 0.5
    floor_thickness = 0.10
    pit_depth = 0.80

    pits = [
        (-1.60, 0.00, 1.20, 2.00),
        (1.60, 0.00, 1.20, 2.00),
        (0.00, 2.70, 2.00, 1.20),
    ]

    grid_count = int(
        round(2.0 * floor_half_size / cell_size)
    )

    for row in range(grid_count):
        for column in range(grid_count):
            x = (
                -floor_half_size
                + 0.5 * cell_size
                + row * cell_size
            )
            y = (
                -floor_half_size
                + 0.5 * cell_size
                + column * cell_size
            )

            if any(
                point_inside_rectangle(x, y, pit)
                for pit in pits
            ):
                continue

            builder.add_box(
                center=(
                    x,
                    y,
                    -0.5 * floor_thickness,
                ),
                size=(
                    cell_size,
                    cell_size,
                    floor_thickness,
                ),
            )

    for center_x, center_y, size_x, size_y in pits:
        # 坑底
        builder.add_box(
            center=(
                center_x,
                center_y,
                -pit_depth - 0.05,
            ),
            size=(
                size_x,
                size_y,
                0.10,
            ),
        )

        wall_thickness = 0.08
        wall_height = pit_depth

        # 坑壁
        builder.add_box(
            center=(
                center_x - 0.5 * size_x,
                center_y,
                -0.5 * pit_depth,
            ),
            size=(
                wall_thickness,
                size_y,
                wall_height,
            ),
        )
        builder.add_box(
            center=(
                center_x + 0.5 * size_x,
                center_y,
                -0.5 * pit_depth,
            ),
            size=(
                wall_thickness,
                size_y,
                wall_height,
            ),
        )
        builder.add_box(
            center=(
                center_x,
                center_y - 0.5 * size_y,
                -0.5 * pit_depth,
            ),
            size=(
                size_x,
                wall_thickness,
                wall_height,
            ),
        )
        builder.add_box(
            center=(
                center_x,
                center_y + 0.5 * size_y,
                -0.5 * pit_depth,
            ),
            size=(
                size_x,
                wall_thickness,
                wall_height,
            ),
        )

    vertices, triangles = builder.arrays()

    return SceneSpec(
        name="pits",
        start_position=(-5.5, 0.0, 0.45),
        goal_position=(5.5, 0.0),
        camera_offset=(-3.5, -3.5, 2.6),
        vertices=vertices,
        triangles=triangles,
    )


BUILDERS = {
    "pillars": build_pillars_scene,
    "maze": build_maze_scene,
    "stairs": build_stairs_scene,
    "pits": build_pits_scene,
}


def build_scene(scene_name: str) -> SceneSpec:
    scene_name = str(scene_name).lower().strip()

    if scene_name not in BUILDERS:
        raise ValueError(
            f"Unsupported scene: {scene_name}. "
            f"Available scenes: {sorted(BUILDERS)}"
        )

    return BUILDERS[scene_name]()


def validate_scene(scene: SceneSpec):
    vertices = scene.vertices
    triangles = scene.triangles

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise RuntimeError(
            f"{scene.name}: invalid vertices shape "
            f"{vertices.shape}"
        )

    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise RuntimeError(
            f"{scene.name}: invalid triangles shape "
            f"{triangles.shape}"
        )

    if not np.isfinite(vertices).all():
        raise RuntimeError(
            f"{scene.name}: vertices contain NaN or Inf"
        )

    if triangles.min() < 0:
        raise RuntimeError(
            f"{scene.name}: negative triangle index"
        )

    if triangles.max() >= len(vertices):
        raise RuntimeError(
            f"{scene.name}: triangle index out of range"
        )

    point_a = vertices[triangles[:, 0]]
    point_b = vertices[triangles[:, 1]]
    point_c = vertices[triangles[:, 2]]

    double_area = np.linalg.norm(
        np.cross(
            point_b - point_a,
            point_c - point_a,
        ),
        axis=1,
    )

    if np.any(double_area <= 1e-8):
        raise RuntimeError(
            f"{scene.name}: degenerate triangle detected"
        )


if __name__ == "__main__":
    for name in BUILDERS:
        scene = build_scene(name)
        validate_scene(scene)

        print(
            f"{name.upper()}_MESH=PASS "
            f"vertices={len(scene.vertices)} "
            f"triangles={len(scene.triangles)} "
            f"start={scene.start_position} "
            f"goal={scene.goal_position}"
        )

    print("ALL_EVAL_SCENE_MESHES=PASS")
