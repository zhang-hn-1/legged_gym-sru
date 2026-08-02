"""Select a safe medium-range training pair for maze_easy_v0."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import label

from select_rotunbot_maze_easy_v0_pair import (
    breadth_first_distances,
    create_preview,
    index_to_world,
    recover_path,
)


SAFE_BORDER_MARGIN_METERS = 1.0

MIN_PATH_LENGTH_METERS = 12.0
MAX_PATH_LENGTH_METERS = 18.0
TARGET_PATH_LENGTH_METERS = 15.0

MIN_EUCLIDEAN_DISTANCE_METERS = 8.0
MIN_DETOUR_RATIO = 1.15

CANDIDATE_START_COUNT = 16
SEED = 3


def build_interior_mask(
    shape: tuple[int, int],
    margin_cells: int,
) -> np.ndarray:
    """Exclude cells too close to the finite mesh boundary."""

    if margin_cells <= 0:
        raise ValueError(
            f"margin_cells must be positive, received {margin_cells}"
        )

    if 2 * margin_cells >= min(shape):
        raise ValueError(
            f"Margin {margin_cells} is too large for shape {shape}"
        )

    mask = np.ones(
        shape,
        dtype=bool,
    )

    mask[:margin_cells, :] = False
    mask[-margin_cells:, :] = False
    mask[:, :margin_cells] = False
    mask[:, -margin_cells:] = False

    return mask


def sample_candidate_starts(
    spawn_indices: np.ndarray,
    count: int,
    seed: int,
) -> np.ndarray:
    """Sample deterministic start candidates without using boundary extremes."""

    if len(spawn_indices) == 0:
        raise RuntimeError(
            "No safe spawn positions were found."
        )

    rng = np.random.default_rng(seed)

    selected_count = min(
        count,
        len(spawn_indices),
    )

    selected = rng.choice(
        len(spawn_indices),
        size=selected_count,
        replace=False,
    )

    return spawn_indices[selected]


def select_goal_for_start(
    distances: np.ndarray,
    valid_mask: np.ndarray,
    start: tuple[int, int],
    horizontal_scale: float,
):
    """Select a goal satisfying path and geometry constraints."""

    goal_indices = np.argwhere(
        valid_mask & (distances >= 0)
    )

    if len(goal_indices) == 0:
        return None

    goal_path_steps = distances[
        goal_indices[:, 0],
        goal_indices[:, 1],
    ]

    path_lengths = (
        goal_path_steps.astype(np.float64)
        * horizontal_scale
    )

    delta_indices = (
        goal_indices
        - np.asarray(
            start,
            dtype=np.int32,
        )
    )

    euclidean_distances = (
        np.linalg.norm(
            delta_indices.astype(np.float64),
            axis=1,
        )
        * horizontal_scale
    )

    detour_ratios = (
        path_lengths
        / np.maximum(
            euclidean_distances,
            1e-6,
        )
    )

    admissible = (
        (path_lengths >= MIN_PATH_LENGTH_METERS)
        & (path_lengths <= MAX_PATH_LENGTH_METERS)
        & (
            euclidean_distances
            >= MIN_EUCLIDEAN_DISTANCE_METERS
        )
        & (detour_ratios >= MIN_DETOUR_RATIO)
    )

    if not np.any(admissible):
        return None

    admissible_indices = np.flatnonzero(
        admissible
    )

    admissible_path_lengths = path_lengths[
        admissible_indices
    ]
    admissible_detour_ratios = detour_ratios[
        admissible_indices
    ]

    # Prefer routes close to 15 m while retaining a meaningful turn requirement.
    scores = (
        admissible_detour_ratios
        - 0.08
        * np.abs(
            admissible_path_lengths
            - TARGET_PATH_LENGTH_METERS
        )
    )

    selected_local_index = int(
        np.argmax(scores)
    )
    selected_index = int(
        admissible_indices[selected_local_index]
    )

    goal = (
        int(goal_indices[selected_index, 0]),
        int(goal_indices[selected_index, 1]),
    )

    return {
        "goal": goal,
        "path_steps": int(
            goal_path_steps[selected_index]
        ),
        "path_length_meters": float(
            path_lengths[selected_index]
        ),
        "euclidean_distance_meters": float(
            euclidean_distances[selected_index]
        ),
        "detour_ratio": float(
            detour_ratios[selected_index]
        ),
        "score": float(
            scores[selected_local_index]
        ),
    }


def boundary_clearance_meters(
    index: tuple[int, int],
    shape: tuple[int, int],
    horizontal_scale: float,
) -> float:
    """Return minimum center distance to the finite mesh boundary."""

    row, column = index

    clearance_cells = min(
        row,
        column,
        shape[0] - 1 - row,
        shape[1] - 1 - column,
    )

    return (
        clearance_cells
        * horizontal_scale
    )


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]

    source_path = (
        repository_root
        / "evaluation_results"
        / "official_maze_generator_smoke"
        / "maze_easy_v0_seed3_difficulty0.50.npz"
    )

    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    source = np.load(
        source_path,
        allow_pickle=False,
    )

    heights = np.asarray(
        source["heights"],
        dtype=np.int16,
    )
    valid_mask = np.asarray(
        source["valid_mask"],
        dtype=bool,
    )
    spawn_mask = np.asarray(
        source["spawn_mask"],
        dtype=bool,
    )

    horizontal_scale = float(
        source["horizontal_scale"]
    )
    vertical_scale = float(
        source["vertical_scale"]
    )

    margin_cells = int(
        np.ceil(
            SAFE_BORDER_MARGIN_METERS
            / horizontal_scale
        )
    )

    interior_mask = build_interior_mask(
        heights.shape,
        margin_cells,
    )

    safe_valid_mask = (
        valid_mask
        & interior_mask
        & (heights == 0)
    )

    safe_spawn_mask = (
        spawn_mask
        & safe_valid_mask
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
        safe_valid_mask,
        structure=connectivity_structure,
    )

    component_sizes = np.bincount(
        component_labels.reshape(-1)
    )

    if len(component_sizes) <= 1:
        raise RuntimeError(
            "No safe connected component was found."
        )

    component_sizes[0] = 0

    largest_component_id = int(
        np.argmax(component_sizes)
    )

    largest_component_size = int(
        component_sizes[largest_component_id]
    )

    connected_valid_mask = (
        component_labels
        == largest_component_id
    )

    connected_spawn_mask = (
        safe_spawn_mask
        & connected_valid_mask
    )

    spawn_indices = np.argwhere(
        connected_spawn_mask
    )

    candidate_starts = sample_candidate_starts(
        spawn_indices=spawn_indices,
        count=CANDIDATE_START_COUNT,
        seed=SEED,
    )

    print(
        f"SAFE_BORDER_MARGIN_METERS="
        f"{SAFE_BORDER_MARGIN_METERS:.3f}",
        flush=True,
    )
    print(
        f"MARGIN_CELLS={margin_cells}",
        flush=True,
    )
    print(
        f"COMPONENT_COUNT={component_count}",
        flush=True,
    )
    print(
        f"LARGEST_COMPONENT_SIZE="
        f"{largest_component_size}",
        flush=True,
    )
    print(
        f"CANDIDATE_START_COUNT="
        f"{len(candidate_starts)}",
        flush=True,
    )

    best_result = None
    best_distances = None

    for candidate_number, start_array in enumerate(
        candidate_starts,
        start=1,
    ):
        start = (
            int(start_array[0]),
            int(start_array[1]),
        )

        print(
            f"BFS_PROGRESS={candidate_number}/"
            f"{len(candidate_starts)} "
            f"START={start}",
            flush=True,
        )

        distances = breadth_first_distances(
            allowed_mask=connected_valid_mask,
            start=start,
        )

        goal_result = select_goal_for_start(
            distances=distances,
            valid_mask=connected_valid_mask,
            start=start,
            horizontal_scale=horizontal_scale,
        )

        if goal_result is None:
            continue

        result = {
            "start": start,
            **goal_result,
        }

        if (
            best_result is None
            or result["score"] > best_result["score"]
        ):
            best_result = result
            best_distances = distances

    if best_result is None or best_distances is None:
        raise RuntimeError(
            "No start-goal pair satisfied the training constraints."
        )

    start = best_result["start"]
    goal = best_result["goal"]

    path_indices = recover_path(
        distances=best_distances,
        start=start,
        goal=goal,
    )

    terrain_size_x = (
        heights.shape[0]
        * horizontal_scale
    )
    terrain_size_y = (
        heights.shape[1]
        * horizontal_scale
    )

    start_x, start_y = index_to_world(
        start,
        horizontal_scale,
        terrain_size_x,
        terrain_size_y,
    )

    goal_x, goal_y = index_to_world(
        goal,
        horizontal_scale,
        terrain_size_x,
        terrain_size_y,
    )

    start_terrain_z = (
        float(heights[start])
        * vertical_scale
    )

    goal_terrain_z = (
        float(heights[goal])
        * vertical_scale
    )

    start_z = start_terrain_z + 0.45

    start_boundary_clearance = (
        boundary_clearance_meters(
            start,
            heights.shape,
            horizontal_scale,
        )
    )

    goal_boundary_clearance = (
        boundary_clearance_meters(
            goal,
            heights.shape,
            horizontal_scale,
        )
    )

    if start_boundary_clearance < SAFE_BORDER_MARGIN_METERS:
        raise RuntimeError(
            "Selected start is too close to the mesh boundary."
        )

    if goal_boundary_clearance < SAFE_BORDER_MARGIN_METERS:
        raise RuntimeError(
            "Selected goal is too close to the mesh boundary."
        )

    output_dir = source_path.parent

    pair_path = (
        output_dir
        / "maze_easy_v0_train_pair.json"
    )
    route_path = (
        output_dir
        / "maze_easy_v0_train_route.npz"
    )
    preview_path = (
        output_dir
        / "maze_easy_v0_train_route_preview.png"
    )

    pair_data = {
        "terrain_name": "maze_easy_v0",
        "terrain_seed": SEED,
        "difficulty": 0.5,
        "safe_border_margin_meters": (
            SAFE_BORDER_MARGIN_METERS
        ),
        "component_count": int(
            component_count
        ),
        "largest_component_size": (
            largest_component_size
        ),
        "start_index": [
            int(start[0]),
            int(start[1]),
        ],
        "goal_index": [
            int(goal[0]),
            int(goal[1]),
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
        "start_boundary_clearance_meters": (
            start_boundary_clearance
        ),
        "goal_boundary_clearance_meters": (
            goal_boundary_clearance
        ),
        "path_steps": int(
            best_result["path_steps"]
        ),
        "path_length_meters": float(
            best_result["path_length_meters"]
        ),
        "euclidean_distance_meters": float(
            best_result[
                "euclidean_distance_meters"
            ]
        ),
        "detour_ratio": float(
            best_result["detour_ratio"]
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
            start,
            dtype=np.int32,
        ),
        goal_index=np.asarray(
            goal,
            dtype=np.int32,
        ),
        connected_valid_mask=connected_valid_mask,
        connected_spawn_mask=connected_spawn_mask,
    )

    preview = create_preview(
        heights=heights,
        valid_mask=connected_valid_mask,
        spawn_mask=connected_spawn_mask,
        path_indices=path_indices,
        start_index=start,
        goal_index=goal,
    )

    if not cv2.imwrite(
        str(preview_path),
        preview,
    ):
        raise RuntimeError(
            f"Failed to write preview: {preview_path}"
        )

    print(f"START_INDEX={start}")
    print(f"GOAL_INDEX={goal}")
    print(
        "START_POSITION="
        f"({start_x:.3f},"
        f"{start_y:.3f},"
        f"{start_z:.3f})"
    )
    print(
        "GOAL_POSITION="
        f"({goal_x:.3f},"
        f"{goal_y:.3f})"
    )
    print(
        "START_BOUNDARY_CLEARANCE_METERS="
        f"{start_boundary_clearance:.3f}"
    )
    print(
        "GOAL_BOUNDARY_CLEARANCE_METERS="
        f"{goal_boundary_clearance:.3f}"
    )
    print(
        "PATH_LENGTH_METERS="
        f"{best_result['path_length_meters']:.3f}"
    )
    print(
        "EUCLIDEAN_DISTANCE_METERS="
        f"{best_result['euclidean_distance_meters']:.3f}"
    )
    print(
        "DETOUR_RATIO="
        f"{best_result['detour_ratio']:.3f}"
    )
    print(f"PAIR_PATH={pair_path}")
    print(f"ROUTE_PATH={route_path}")
    print(f"PREVIEW_PATH={preview_path}")
    print(
        "MAZE_EASY_V0_TRAIN_PAIR_SELECTION=PASS"
    )


if __name__ == "__main__":
    main()
