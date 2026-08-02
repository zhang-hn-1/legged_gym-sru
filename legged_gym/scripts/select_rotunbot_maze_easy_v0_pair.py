"""Select a deterministic connected spawn-goal pair for maze_easy_v0."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import label


def breadth_first_distances(
    allowed_mask: np.ndarray,
    start: tuple[int, int],
) -> np.ndarray:
    """Return four-neighbour shortest-path distances from start."""

    rows, columns = allowed_mask.shape
    distances = np.full(
        (rows, columns),
        -1,
        dtype=np.int32,
    )

    start_row, start_column = start

    if not allowed_mask[start_row, start_column]:
        raise ValueError(
            f"Start cell is invalid: {start}"
        )

    queue = deque([(start_row, start_column)])
    distances[start_row, start_column] = 0

    while queue:
        row, column = queue.popleft()
        next_distance = distances[row, column] + 1

        neighbours = (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        )

        for next_row, next_column in neighbours:
            if (
                next_row < 0
                or next_row >= rows
                or next_column < 0
                or next_column >= columns
            ):
                continue

            if not allowed_mask[next_row, next_column]:
                continue

            if distances[next_row, next_column] >= 0:
                continue

            distances[next_row, next_column] = next_distance
            queue.append((next_row, next_column))

    return distances


def recover_path(
    distances: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> np.ndarray:
    """Recover one shortest path by descending the distance field."""

    if distances[goal] < 0:
        raise RuntimeError(
            "Goal is unreachable from start."
        )

    current = goal
    reversed_path = [current]

    while current != start:
        row, column = current
        current_distance = distances[row, column]

        candidates = (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        )

        next_cell = None

        for next_row, next_column in candidates:
            if (
                next_row < 0
                or next_row >= distances.shape[0]
                or next_column < 0
                or next_column >= distances.shape[1]
            ):
                continue

            if (
                distances[next_row, next_column]
                == current_distance - 1
            ):
                next_cell = (
                    next_row,
                    next_column,
                )
                break

        if next_cell is None:
            raise RuntimeError(
                "Failed to recover shortest path."
            )

        current = next_cell
        reversed_path.append(current)

    reversed_path.reverse()

    return np.asarray(
        reversed_path,
        dtype=np.int32,
    )


def index_to_world(
    index: tuple[int, int],
    horizontal_scale: float,
    terrain_size_x: float,
    terrain_size_y: float,
) -> tuple[float, float]:
    """Map a height-field index to the centered mesh coordinates."""

    row, column = index

    world_x = (
        row * horizontal_scale
        - 0.5 * terrain_size_x
    )
    world_y = (
        column * horizontal_scale
        - 0.5 * terrain_size_y
    )

    return float(world_x), float(world_y)


def select_candidate_starts(
    spawn_indices: np.ndarray,
    sample_count: int,
    seed: int,
) -> np.ndarray:
    """Select deterministic distributed spawn candidates."""

    if len(spawn_indices) == 0:
        raise RuntimeError(
            "No valid spawn cells were found."
        )

    extreme_indices = [
        int(np.argmin(spawn_indices[:, 0])),
        int(np.argmax(spawn_indices[:, 0])),
        int(np.argmin(spawn_indices[:, 1])),
        int(np.argmax(spawn_indices[:, 1])),
    ]

    rng = np.random.default_rng(seed)

    random_count = min(
        sample_count,
        len(spawn_indices),
    )

    random_indices = rng.choice(
        len(spawn_indices),
        size=random_count,
        replace=False,
    )

    selected_indices = np.unique(
        np.concatenate(
            [
                np.asarray(
                    extreme_indices,
                    dtype=np.int64,
                ),
                random_indices,
            ]
        )
    )

    return spawn_indices[selected_indices]


def create_preview(
    heights: np.ndarray,
    valid_mask: np.ndarray,
    spawn_mask: np.ndarray,
    path_indices: np.ndarray,
    start_index: tuple[int, int],
    goal_index: tuple[int, int],
) -> np.ndarray:
    """Create a top-down route preview."""

    image = np.zeros(
        (*heights.shape, 3),
        dtype=np.uint8,
    )

    image[heights == 0] = (35, 35, 35)
    image[heights > 0] = (225, 225, 225)

    image[valid_mask & (heights == 0)] = (
        55,
        75,
        55,
    )
    image[spawn_mask] = (
        75,
        75,
        45,
    )

    for row, column in path_indices:
        image[row, column] = (
            220,
            130,
            30,
        )

    start_row, start_column = start_index
    goal_row, goal_column = goal_index

    cv2.circle(
        image,
        (start_column, start_row),
        5,
        (40, 220, 40),
        thickness=-1,
    )
    cv2.circle(
        image,
        (goal_column, goal_row),
        5,
        (40, 40, 230),
        thickness=-1,
    )

    return cv2.resize(
        image,
        None,
        fx=2.0,
        fy=2.0,
        interpolation=cv2.INTER_NEAREST,
    )


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]

    maze_path = (
        repository_root
        / "evaluation_results"
        / "official_maze_generator_smoke"
        / "maze_easy_v0_seed3_difficulty0.50.npz"
    )

    if not maze_path.is_file():
        raise FileNotFoundError(maze_path)

    data = np.load(
        maze_path,
        allow_pickle=False,
    )

    heights = np.asarray(
        data["heights"],
        dtype=np.int16,
    )
    valid_mask = np.asarray(
        data["valid_mask"],
        dtype=bool,
    )
    spawn_mask = np.asarray(
        data["spawn_mask"],
        dtype=bool,
    )

    horizontal_scale = float(
        data["horizontal_scale"]
    )
    vertical_scale = float(
        data["vertical_scale"]
    )

    if heights.shape != valid_mask.shape:
        raise RuntimeError(
            "Height field and valid mask have different shapes."
        )

    if heights.shape != spawn_mask.shape:
        raise RuntimeError(
            "Height field and spawn mask have different shapes."
        )

    connectivity_structure = np.asarray(
        [
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )

    component_labels, component_count = label(
        valid_mask,
        structure=connectivity_structure,
    )

    component_sizes = np.bincount(
        component_labels.reshape(-1)
    )

    if len(component_sizes) <= 1:
        raise RuntimeError(
            "No connected valid component was found."
        )

    component_sizes[0] = 0

    largest_component_id = int(
        component_sizes.argmax()
    )
    largest_component_size = int(
        component_sizes[largest_component_id]
    )

    connected_valid_mask = (
        component_labels == largest_component_id
    )
    connected_spawn_mask = (
        spawn_mask & connected_valid_mask
    )

    spawn_indices = np.argwhere(
        connected_spawn_mask
    )

    candidate_starts = select_candidate_starts(
        spawn_indices=spawn_indices,
        sample_count=8,
        seed=3,
    )

    print(
        "CANDIDATE_START_COUNT="
        f"{len(candidate_starts)}",
        flush=True,
    )

    best_start = None
    best_goal = None
    best_distance_steps = -1
    best_distances = None

    for candidate_index, start_array in enumerate(
        candidate_starts,
        start=1,
    ):
        start = (
            int(start_array[0]),
            int(start_array[1]),
        )

        print(
            f"BFS_PROGRESS={candidate_index}/"
            f"{len(candidate_starts)} "
            f"START={start}",
            flush=True,
        )

        distances = breadth_first_distances(
            allowed_mask=connected_valid_mask,
            start=start,
        )

        goal_distances = np.where(
            connected_valid_mask,
            distances,
            -1,
        )

        flat_goal_index = int(
            np.argmax(goal_distances)
        )
        goal = tuple(
            int(value)
            for value in np.unravel_index(
                flat_goal_index,
                goal_distances.shape,
            )
        )

        distance_steps = int(
            goal_distances[goal]
        )

        if distance_steps > best_distance_steps:
            best_start = start
            best_goal = goal
            best_distance_steps = distance_steps
            best_distances = distances

    if (
        best_start is None
        or best_goal is None
        or best_distances is None
    ):
        raise RuntimeError(
            "Failed to select a connected start-goal pair."
        )

    path_indices = recover_path(
        distances=best_distances,
        start=best_start,
        goal=best_goal,
    )

    terrain_size_x = (
        heights.shape[0] * horizontal_scale
    )
    terrain_size_y = (
        heights.shape[1] * horizontal_scale
    )

    start_x, start_y = index_to_world(
        best_start,
        horizontal_scale,
        terrain_size_x,
        terrain_size_y,
    )
    goal_x, goal_y = index_to_world(
        best_goal,
        horizontal_scale,
        terrain_size_x,
        terrain_size_y,
    )

    start_terrain_z = (
        float(heights[best_start])
        * vertical_scale
    )
    goal_terrain_z = (
        float(heights[best_goal])
        * vertical_scale
    )

    robot_base_height = 0.45
    start_z = (
        start_terrain_z
        + robot_base_height
    )

    path_length_meters = (
        best_distance_steps
        * horizontal_scale
    )
    euclidean_distance_meters = float(
        np.hypot(
            goal_x - start_x,
            goal_y - start_y,
        )
    )

    if not spawn_mask[best_start]:
        raise RuntimeError(
            "Selected start is outside spawn mask."
        )

    if not valid_mask[best_goal]:
        raise RuntimeError(
            "Selected goal is outside valid mask."
        )

    if heights[best_start] != 0:
        raise RuntimeError(
            "Selected start is not on flat ground."
        )

    if heights[best_goal] != 0:
        raise RuntimeError(
            "Selected goal is not on flat ground."
        )

    if path_length_meters < 8.0:
        raise RuntimeError(
            "Selected path is too short: "
            f"{path_length_meters:.3f}m"
        )

    output_dir = (
        repository_root
        / "evaluation_results"
        / "official_maze_generator_smoke"
    )

    pair_path = (
        output_dir
        / "maze_easy_v0_fixed_pair.json"
    )
    route_path = (
        output_dir
        / "maze_easy_v0_fixed_route.npz"
    )
    preview_path = (
        output_dir
        / "maze_easy_v0_fixed_route_preview.png"
    )

    pair_data = {
        "terrain_name": "maze_easy_v0",
        "terrain_seed": 3,
        "difficulty": 0.5,
        "component_count": int(component_count),
        "largest_component_id": largest_component_id,
        "largest_component_size": largest_component_size,
        "start_index": [
            int(best_start[0]),
            int(best_start[1]),
        ],
        "goal_index": [
            int(best_goal[0]),
            int(best_goal[1]),
        ],
        "start_position": [
            start_x,
            start_y,
            start_z,
        ],
        "goal_position": [
            goal_x,
            goal_y,
        ],
        "start_terrain_z": start_terrain_z,
        "goal_terrain_z": goal_terrain_z,
        "path_steps": best_distance_steps,
        "path_length_meters": path_length_meters,
        "euclidean_distance_meters": (
            euclidean_distance_meters
        ),
        "horizontal_scale": horizontal_scale,
        "vertical_scale": vertical_scale,
    }

    pair_path.write_text(
        json.dumps(
            pair_data,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    np.savez_compressed(
        route_path,
        path_indices=path_indices,
        start_index=np.asarray(
            best_start,
            dtype=np.int32,
        ),
        goal_index=np.asarray(
            best_goal,
            dtype=np.int32,
        ),
        connected_valid_mask=connected_valid_mask,
        connected_spawn_mask=connected_spawn_mask,
    )

    preview = create_preview(
        heights=heights,
        valid_mask=valid_mask,
        spawn_mask=spawn_mask,
        path_indices=path_indices,
        start_index=best_start,
        goal_index=best_goal,
    )

    if not cv2.imwrite(
        str(preview_path),
        preview,
    ):
        raise RuntimeError(
            f"Failed to write preview: {preview_path}"
        )

    print(
        f"COMPONENT_COUNT={component_count}"
    )
    print(
        "LARGEST_COMPONENT_SIZE="
        f"{largest_component_size}"
    )
    print(
        f"START_INDEX={best_start}"
    )
    print(
        f"GOAL_INDEX={best_goal}"
    )
    print(
        "START_POSITION="
        f"({start_x:.3f},{start_y:.3f},{start_z:.3f})"
    )
    print(
        "GOAL_POSITION="
        f"({goal_x:.3f},{goal_y:.3f})"
    )
    print(
        f"PATH_STEPS={best_distance_steps}"
    )
    print(
        "PATH_LENGTH_METERS="
        f"{path_length_meters:.3f}"
    )
    print(
        "EUCLIDEAN_DISTANCE_METERS="
        f"{euclidean_distance_meters:.3f}"
    )
    print(
        f"PAIR_PATH={pair_path}"
    )
    print(
        f"ROUTE_PATH={route_path}"
    )
    print(
        f"PREVIEW_PATH={preview_path}"
    )
    print(
        "MAZE_EASY_V0_PAIR_SELECTION=PASS"
    )


if __name__ == "__main__":
    main()
