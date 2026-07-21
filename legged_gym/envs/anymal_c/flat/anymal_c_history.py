"""ANYmal C environment with fixed-length actor observation history."""

import torch

from legged_gym.envs.anymal_c.anymal import Anymal


class AnymalHistory(Anymal):
    """Provide stacked history to the actor and current observation to the critic."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Base environment construction does not guarantee that
        # compute_observations() has already been called.
        self._ensure_history_buffers()

        # Initialize every history position with the current frame so that
        # the first policy action does not receive an artificial zero history.
        self.history_initialized[:] = False
        self.compute_observations()

    def _ensure_history_buffers(self):
        if hasattr(self, "history_buf"):
            return

        self.history_steps = int(self.cfg.env.history_steps)
        self.single_observation_size = int(
            self.cfg.env.single_observation_size
        )

        expected_num_obs = (
            self.history_steps * self.single_observation_size
        )

        if self.num_obs != expected_num_obs:
            raise ValueError(
                f"num_observations must equal history_steps * "
                f"single_observation_size, but got "
                f"{self.num_obs} != {self.history_steps} * "
                f"{self.single_observation_size}"
            )

        self.history_buf = torch.zeros(
            self.num_envs,
            self.history_steps,
            self.single_observation_size,
            dtype=torch.float,
            device=self.device,
        )

        self.history_initialized = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

    def _compute_single_observation(self):
        """Reproduce the standard 48-dimensional ANYmal observation."""

        current_obs = torch.cat(
            (
                self.base_lin_vel * self.obs_scales.lin_vel,
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                self.commands[:, :3] * self.commands_scale,
                (self.dof_pos - self.default_dof_pos)
                * self.obs_scales.dof_pos,
                self.dof_vel * self.obs_scales.dof_vel,
                self.actions,
            ),
            dim=-1,
        )

        if self.cfg.terrain.measure_heights:
            heights = torch.clip(
                self.root_states[:, 2].unsqueeze(1)
                - 0.5
                - self.measured_heights,
                -1.0,
                1.0,
            ) * self.obs_scales.height_measurements

            current_obs = torch.cat((current_obs, heights), dim=-1)

        if current_obs.shape[-1] != self.single_observation_size:
            raise RuntimeError(
                f"single observation dimension mismatch: expected "
                f"{self.single_observation_size}, got "
                f"{current_obs.shape[-1]}"
            )

        if self.add_noise:
            current_obs = current_obs + (
                2.0 * torch.rand_like(current_obs) - 1.0
            ) * self.noise_scale_vec[: self.single_observation_size]

        return current_obs

    def compute_observations(self):
        self._ensure_history_buffers()

        current_obs = self._compute_single_observation()

        # Shift old frames toward the beginning.
        self.history_buf[:, :-1] = self.history_buf[:, 1:].clone()
        self.history_buf[:, -1] = current_obs

        # After an episode reset, fill all history positions with the current
        # frame instead of introducing nine artificial zero frames.
        reset_mask = ~self.history_initialized

        if torch.any(reset_mask):
            repeated = current_obs[reset_mask].unsqueeze(1).expand(
                -1,
                self.history_steps,
                -1,
            )
            self.history_buf[reset_mask] = repeated

        self.history_initialized[:] = True

        self.obs_buf[:] = self.history_buf.reshape(
            self.num_envs,
            -1,
        )

        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf[:] = current_obs

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)

        if hasattr(self, "history_initialized"):
            self.history_initialized[env_ids] = False
