from __future__ import annotations

import os

import torch

from isaacgym import gymapi, gymtorch

from .paper_sru_eval_scene_meshes import (
    build_scene,
    validate_scene,
)
from .rotunbot_target_paper_sru import (
    RotunbotTargetPaperSRU,
)


class RotunbotTargetPaperSRUEval(
    RotunbotTargetPaperSRU
):
    def __init__(
        self,
        cfg,
        sim_params,
        physics_engine,
        sim_device,
        headless,
    ):
        self.eval_scene_name = os.environ.get(
            "ROTUNBOT_EVAL_SCENE",
            "pillars",
        ).lower().strip()

        self.eval_scene = build_scene(
            self.eval_scene_name
        )
        validate_scene(self.eval_scene)

        self.observer_camera_handles = []

        super().__init__(
            cfg,
            sim_params,
            physics_engine,
            sim_device,
            headless,
        )

        print(
            "ROTUNBOT_EVAL_SCENE="
            + self.eval_scene_name
        )
        print(
            "ROTUNBOT_EVAL_START="
            + str(self.eval_scene.start_position)
        )
        print(
            "ROTUNBOT_EVAL_GOAL="
            + str(self.eval_scene.goal_position)
        )

    def _create_ground_plane(self):
        vertices = self.eval_scene.vertices.astype(
            "float32",
            copy=False,
        )
        triangles = self.eval_scene.triangles.astype(
            "uint32",
            copy=False,
        )

        mesh_params = gymapi.TriangleMeshParams()
        mesh_params.nb_vertices = int(
            vertices.shape[0]
        )
        mesh_params.nb_triangles = int(
            triangles.shape[0]
        )

        mesh_params.transform.p.x = 0.0
        mesh_params.transform.p.y = 0.0
        mesh_params.transform.p.z = 0.0

        mesh_params.static_friction = float(
            self.cfg.terrain.static_friction
        )
        mesh_params.dynamic_friction = float(
            self.cfg.terrain.dynamic_friction
        )
        mesh_params.restitution = float(
            self.cfg.terrain.restitution
        )

        self.gym.add_triangle_mesh(
            self.sim,
            vertices.reshape(-1),
            triangles.reshape(-1),
            mesh_params,
        )

        print(
            "EVAL_TRIANGLE_MESH_CREATED "
            f"scene={self.eval_scene_name} "
            f"vertices={len(vertices)} "
            f"triangles={len(triangles)}"
        )

    def _create_envs(self):
        super()._create_envs()

        camera_properties = gymapi.CameraProperties()
        camera_properties.width = 640
        camera_properties.height = 360
        camera_properties.horizontal_fov = 70.0
        camera_properties.enable_tensors = False
        camera_properties.use_collision_geometry = False

        for env_handle in self.envs:
            camera_handle = (
                self.gym.create_camera_sensor(
                    env_handle,
                    camera_properties,
                )
            )

            if camera_handle < 0:
                raise RuntimeError(
                    "Failed to create observer camera."
                )

            self.observer_camera_handles.append(
                camera_handle
            )

    def _resample_commands(self, env_ids):
        goal_x, goal_y = (
            self.eval_scene.goal_position
        )

        self.commands[env_ids, 0] = goal_x
        self.commands[env_ids, 1] = goal_y

        if self.commands.shape[1] >= 3:
            self.commands[env_ids, 2] = 0.0

    def _reset_root_states(self, env_ids):
        super()._reset_root_states(env_ids)

        start_x, start_y, start_z = (
            self.eval_scene.start_position
        )

        self.root_states[env_ids, 0] = start_x
        self.root_states[env_ids, 1] = start_y
        self.root_states[env_ids, 2] = start_z

        self.root_states[env_ids, 3] = 0.0
        self.root_states[env_ids, 4] = 0.0
        self.root_states[env_ids, 5] = 0.0
        self.root_states[env_ids, 6] = 1.0

        self.root_states[env_ids, 7:13] = 0.0

        actor_indices = env_ids.to(
            dtype=torch.int32
        )

        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(
                self.root_states
            ),
            gymtorch.unwrap_tensor(
                actor_indices
            ),
            len(actor_indices),
        )
