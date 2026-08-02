"""Paper-SRU Maze main model for the Rotunbot spherical robot.

The visual and recurrent policy structure remains unchanged:

Rotunbot
GPU depth camera
pretrained depth encoder
recurrent Paper-SRU
PPO
two-dimensional joint action

This environment adds the spherical-robot reward design described in
Learning Goal-Directed Rolling: Spherical Robot Point-to-Point Control
Through Reinforcement Learning.
"""

import torch

from .rotunbot_target_paper_sru_maze import (
    RotunbotTargetPaperSRUMaze,
)


class RotunbotTargetPaperSRUMazeMain(
    RotunbotTargetPaperSRUMaze
):
    """Paper-SRU main model with spherical-robot-specific rewards."""

    def check_termination(self):
        """Apply the spherical-robot success and failure conditions."""

        self.time_out_buf = (
            self.episode_length_buf
            > self.max_episode_length
        )

        target_reached = (
            self.goal_dist
            <= float(self.cfg.commands.stop_distance)
        )

        planar_speed = torch.norm(
            self.base_lin_vel[:, :2],
            dim=1,
        )

        self.stop_buf = (
            planar_speed
            <= float(self.cfg.commands.stop_vel)
        )

        # Equation (6) in the spherical robot paper:
        # success requires both target proximity and low speed.
        self.success_buf = (
            target_reached
            & self.stop_buf
        )

        self.arrived_target_buf = target_reached

        roll = self.base_euler_tensor[:, 0]
        pitch = self.base_euler_tensor[:, 1]

        roll_cutoff = torch.abs(roll) > 1.2
        pitch_cutoff = torch.abs(pitch) > 1.2

        x_position = self.root_states[:, 0]
        y_position = self.root_states[:, 1]

        outside_maze = (
            (x_position < self.maze_x_min)
            | (x_position > self.maze_x_max)
            | (y_position < self.maze_y_min)
            | (y_position > self.maze_y_max)
        )

        self.reset_buf = self.time_out_buf.clone()
        self.reset_buf |= self.success_buf
        self.reset_buf |= roll_cutoff
        self.reset_buf |= pitch_cutoff
        self.reset_buf |= outside_maze

    def _reward_main_success(self):
        """Reward successful arrival with low planar velocity."""

        return self.success_buf.float()

    def _reward_main_distance(self):
        """Reward proximity to the target point."""

        sigma = float(
            self.cfg.rewards.main_distance_sigma
        )

        return torch.exp(
            -torch.square(self.goal_dist)
            / sigma
        )

    def _reward_main_approach(self):
        """Reward decreasing target distance and penalize divergence."""

        distance_change = (
            self.goal_dist
            - self.last_goal_dist
        )

        return torch.where(
            distance_change < 0.0,
            torch.ones_like(distance_change),
            -torch.ones_like(distance_change),
        )

    def _reward_main_balance(self):
        """Reward small roll and pitch angular velocities."""

        roll_pitch_angular_speed_squared = (
            torch.square(self.base_ang_vel[:, 0])
            + torch.square(self.base_ang_vel[:, 1])
        )

        return torch.exp(
            -roll_pitch_angular_speed_squared
        )

    def _reward_main_torque(self):
        """Penalize squared torques of both joints."""

        return torch.sum(
            torch.square(self.torques),
            dim=1,
        )

    def _reward_main_action_rate(self):
        """Penalize squared changes between consecutive actions."""

        return torch.sum(
            torch.square(
                self.actions
                - self.last_actions
            ),
            dim=1,
        )

    def _reward_main_time(self):
        """Apply a constant time cost at each control step."""

        return torch.ones(
            self.num_envs,
            device=self.device,
        )

    def _reward_main_overturn(self):
        """Penalize excessive combined roll and pitch angles."""

        roll = self.base_euler_tensor[:, 0]
        pitch = self.base_euler_tensor[:, 1]

        overturn = (
            torch.square(roll)
            + torch.square(pitch)
        ) > 1.0

        return overturn.float()

    def _reward_main_base_x_velocity_limit(self):
        """Apply the forward-speed soft constraint."""

        forward_speed = torch.abs(
            self.base_lin_vel[:, 0]
        )

        return (
            forward_speed > 1.5
        ).float()

    def _reward_main_yaw_velocity_limit(self):
        """Apply the spherical-robot minimum-turning-radius constraint."""

        forward_speed = torch.abs(
            self.base_lin_vel[:, 0]
        )

        yaw_angular_speed = torch.abs(
            self.base_ang_vel[:, 2]
        )

        yaw_speed_limit = (
            forward_speed / 1.386
        )

        return (
            yaw_angular_speed
            > yaw_speed_limit
        ).float()
