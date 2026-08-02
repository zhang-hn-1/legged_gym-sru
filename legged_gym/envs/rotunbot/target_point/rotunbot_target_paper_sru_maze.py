"""Fixed maze_easy_v0 environment for Rotunbot Paper-SRU integration checks."""

from __future__ import annotations

import math

from isaacgym import gymapi, gymtorch
import torch

from .paper_sru_maze_asset import load_maze_easy_v0
from .rotunbot_target_paper_sru import RotunbotTargetPaperSRU


class RotunbotTargetPaperSRUMaze(
    RotunbotTargetPaperSRU
):
    """Paper-SRU task using the fixed maze_easy_v0 Triangle Mesh."""

    def __init__(
        self,
        cfg,
        sim_params,
        physics_engine,
        sim_device,
        headless,
    ):
        self.maze_asset = load_maze_easy_v0()

        start_x, start_y, _ = (
            self.maze_asset.start_position
        )
        goal_x, goal_y = (
            self.maze_asset.goal_position
        )

        # Initial heading faces approximately toward the goal.
        self.maze_initial_yaw = math.atan2(
            goal_y - start_y,
            goal_x - start_x,
        )

        super().__init__(
            cfg,
            sim_params,
            physics_engine,
            sim_device,
            headless,
        )

        self._initialize_fixed_maze_episode()

        print(
            "ROTUNBOT_MAZE_ASSET="
            f"{self.maze_asset.name}"
        )
        print(
            "ROTUNBOT_MAZE_VERTICES="
            f"{len(self.maze_asset.vertices)}"
        )
        print(
            "ROTUNBOT_MAZE_TRIANGLES="
            f"{len(self.maze_asset.triangles)}"
        )
        print(
            "ROTUNBOT_MAZE_START="
            f"{self.maze_asset.start_position}"
        )
        print(
            "ROTUNBOT_MAZE_GOAL="
            f"{self.maze_asset.goal_position}"
        )
        print(
            "ROTUNBOT_MAZE_INITIAL_YAW="
            f"{self.maze_initial_yaw:.6f}"
        )

    def _init_buffers(self):
        """Initialize Maze-specific goal-hold buffers."""

        super()._init_buffers()

        self.goal_hold_steps_buf = torch.zeros(
            self.num_envs,
            device=self.device,
            dtype=torch.long,
        )

        self.required_goal_hold_steps = max(
            1,
            int(round(4.0 / self.dt)),
        )
        self.maze_shell_body_index = (
            self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], "link1"
            )
        )
        if self.maze_shell_body_index < 0:
            raise RuntimeError("Unable to find Rotunbot rolling shell link1.")
        self.maze_collision_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )

    def _initialize_fixed_maze_episode(self):
        """Apply the fixed start and goal before the first policy step."""

        env_ids = torch.arange(
            self.num_envs,
            device=self.device,
            dtype=torch.long,
        )

        self._reset_root_states(env_ids)
        self._resample_commands(env_ids)

        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = False
        self.time_out_buf[env_ids] = False
        self.success_buf[env_ids] = False
        self.arrived_target_buf[env_ids] = False
        self.goal_hold_steps_buf[env_ids] = 0

        self.gym.refresh_actor_root_state_tensor(
            self.sim
        )

        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = 0.0
        self.base_ang_vel[:] = 0.0

        self.base_euler_tensor[:] = 0.0
        self.base_euler_tensor[:, 2] = (
            self.maze_initial_yaw
        )

        self.goal_dist[:] = torch.linalg.norm(
            self.commands[:, :2]
            - self.root_states[:, :2],
            dim=1,
        )
        self.last_goal_dist[:] = self.goal_dist

        mesh_minimum = self.maze_asset.vertices.min(
            axis=0
        )
        mesh_maximum = self.maze_asset.vertices.max(
            axis=0
        )

        boundary_margin = 0.5

        self.maze_x_min = (
            float(mesh_minimum[0])
            + boundary_margin
        )
        self.maze_x_max = (
            float(mesh_maximum[0])
            - boundary_margin
        )
        self.maze_y_min = (
            float(mesh_minimum[1])
            + boundary_margin
        )
        self.maze_y_max = (
            float(mesh_maximum[1])
            - boundary_margin
        )

        print(
            "ROTUNBOT_MAZE_INITIAL_STATE_APPLIED "
            f"position={tuple(self.root_states[0, :3].tolist())} "
            f"goal={tuple(self.commands[0, :2].tolist())}"
        )

    def check_termination(self):
        """Apply SRU-style goal holding and Maze-aware bounds."""

        self.time_out_buf = (
            self.episode_length_buf
            > self.max_episode_length
        )

        self.arrived_target_buf = (
            self.goal_dist
            < self.stop_distance
        )

        if self.cfg.commands.command_yaw:
            self.arrived_orientation_buf = (
                self.orientation_error < 0.1
            )
            self.arrived_target_buf &= (
                self.arrived_orientation_buf
            )

        # The official SRU task requires the robot to remain
        # inside the goal region for four seconds.
        self.goal_hold_steps_buf[
            ~self.arrived_target_buf
        ] = 0

        self.goal_hold_steps_buf[
            self.arrived_target_buf
        ] += 1

        self.success_buf = (
            self.goal_hold_steps_buf
            >= self.required_goal_hold_steps
        )

        # Retain stop_buf for logging and compatibility only.
        robot_velocity = torch.norm(
            self.base_lin_vel,
            dim=1,
        )
        self.stop_buf = robot_velocity < 0.5

        roll_cutoff = (
            torch.abs(
                self.base_euler_tensor[:, 0]
            )
            > 1.2
        )
        pitch_cutoff = (
            torch.abs(
                self.base_euler_tensor[:, 1]
            )
            > 1.2
        )

        x_position = self.root_states[:, 0]
        y_position = self.root_states[:, 1]

        outside_maze = (
            (x_position < self.maze_x_min)
            | (x_position > self.maze_x_max)
            | (y_position < self.maze_y_min)
            | (y_position > self.maze_y_max)
        )

        horizontal_shell_force = torch.linalg.vector_norm(
            self.contact_forces[:, self.maze_shell_body_index, :2], dim=1
        )
        self.maze_collision_buf = horizontal_shell_force > float(
            self.cfg.rewards.wall_collision_force_threshold
        )

        self.reset_buf = self.time_out_buf.clone()
        self.reset_buf |= self.success_buf
        self.reset_buf |= roll_cutoff
        self.reset_buf |= pitch_cutoff
        self.reset_buf |= outside_maze
        self.reset_buf |= self.maze_collision_buf

    def _reward_maze_progress(self):
        """Bounded, dense progress reward in metres per second."""
        return torch.clamp(
            (self.last_goal_dist - self.goal_dist) / self.dt,
            min=-1.0,
            max=1.0,
        )

    def _reward_maze_success(self):
        """One terminal success reward, scaled independently of dt."""
        return self.success_buf.float() / self.dt

    def _reward_maze_collision(self):
        """One terminal horizontal-contact penalty for maze walls."""
        return self.maze_collision_buf.float() / self.dt

    def _reward_maze_action_rate(self):
        return torch.sum(torch.square(self.actions - self.last_actions), dim=1)

    def _reward_maze_time(self):
        return torch.ones(self.num_envs, device=self.device)

    def reset_idx(self, env_ids):
        """Reset the SRU goal-hold counter."""

        self.goal_hold_steps_buf[env_ids] = 0
        super().reset_idx(env_ids)

    def _create_ground_plane(self):
        """Load maze_easy_v0 as one static Triangle Mesh."""

        vertices = self.maze_asset.vertices
        triangles = self.maze_asset.triangles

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
            "ROTUNBOT_MAZE_TRIANGLE_MESH_CREATED "
            f"vertices={len(vertices)} "
            f"triangles={len(triangles)}"
        )

    def _resample_commands(self, env_ids):
        """Use the fixed goal selected from the valid goal mask."""

        goal_x, goal_y = (
            self.maze_asset.goal_position
        )

        self.commands[env_ids, 0] = goal_x
        self.commands[env_ids, 1] = goal_y

        if self.commands.shape[1] >= 3:
            self.commands[env_ids, 2] = 0.0

    def _compute_sru_goal_reward(
        self,
        sigmoid,
        time_scale,
        probability,
    ):
        """Compute the sparse goal reward used by the official SRU task."""

        distance = self.goal_dist

        reward = 1.0 / (
            1.0
            + torch.square(
                distance / float(sigmoid)
            )
        )
        reward = reward / float(time_scale)

        reward_window_steps = max(
            1,
            int(4.0 / self.dt),
        )

        final_window_mask = (
            self.episode_length_buf
            > (
                self.max_episode_length
                - reward_window_steps
            )
        )

        random_check_mask = (
            torch.rand(
                self.num_envs,
                device=self.device,
            )
            < float(probability)
        )

        reward_mask = (
            final_window_mask
            | random_check_mask
            | self.arrived_target_buf
        )

        return reward * reward_mask.float()

    def _reward_sru_goal_soft(self):
        """Official SRU soft goal reward."""

        return self._compute_sru_goal_reward(
            sigmoid=2.5,
            time_scale=1.0,
            probability=0.01,
        )

    def _reward_sru_goal_tight(self):
        """Official SRU tight goal reward."""

        return self._compute_sru_goal_reward(
            sigmoid=0.25,
            time_scale=0.1,
            probability=0.01,
        )

    def _reward_sru_action_rate_l1(self):
        """Official SRU L1 action-change penalty."""

        return torch.sum(
            torch.abs(
                self.actions
                - self.last_actions
            ),
            dim=1,
        )

    def _reset_root_states(self, env_ids):
        """Reset the robot to the fixed safe Maze spawn point."""

        super()._reset_root_states(env_ids)

        start_x, start_y, start_z = (
            self.maze_asset.start_position
        )

        half_yaw = 0.5 * self.maze_initial_yaw

        quat_z = math.sin(half_yaw)
        quat_w = math.cos(half_yaw)

        self.root_states[env_ids, 0] = start_x
        self.root_states[env_ids, 1] = start_y
        self.root_states[env_ids, 2] = start_z

        self.root_states[env_ids, 3] = 0.0
        self.root_states[env_ids, 4] = 0.0
        self.root_states[env_ids, 5] = quat_z
        self.root_states[env_ids, 6] = quat_w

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
