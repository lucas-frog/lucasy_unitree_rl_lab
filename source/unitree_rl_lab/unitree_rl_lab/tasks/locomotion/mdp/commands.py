from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING


class RampVelocityCommand(UniformVelocityCommand):
    """Velocity command generator with linear ramp transitions.

    Instead of jumping to a new command instantly, this class linearly
    interpolates from the previous velocity command to the newly sampled one
    over a configurable ramp duration.
    """

    cfg: RampVelocityCommandCfg

    def __init__(self, cfg: RampVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # Buffer to store the target command (what was sampled)
        self.vel_command_target = torch.zeros(self.num_envs, 3, device=self.device)
        # Buffer to store the previous command (before resample)
        self.vel_command_prev = torch.zeros(self.num_envs, 3, device=self.device)
        # Time elapsed since last resample, per env
        self.ramp_elapsed = torch.full((self.num_envs,), self.cfg.ramp_duration, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        # Save the current command as the start of the ramp
        self.vel_command_prev[env_ids] = self.vel_command_b[env_ids].clone()
        # Reset ramp timer for these envs
        self.ramp_elapsed[env_ids] = 0.0
        # Sample new target command using parent logic
        super()._resample_command(env_ids)

        sampled_target = self.vel_command_b[env_ids].clone()
        prev_cmd = self.vel_command_prev[env_ids]
        num_ids = len(env_ids)

        # 急停训练：以一定概率把目标速度直接置零，强制策略反复练习制动到静止。
        # Intentionally inject stop commands so the policy repeatedly practices braking to zero.
        if self.cfg.stop_probability > 0.0 and num_ids > 0:
            stop_mask = torch.rand(num_ids, device=self.device) < self.cfg.stop_probability
            sampled_target[stop_mask, :] = 0.0

        # 变向训练：以一定概率把 x 方向目标翻转，构造前进<->后退切换样本。
        # Intentionally inject direction flips on x-axis command to train stable forward<->backward transitions.
        if self.cfg.reverse_probability > 0.0 and num_ids > 0:
            moving_prev = torch.abs(prev_cmd[:, 0]) > self.cfg.reverse_min_speed
            reverse_mask = (torch.rand(num_ids, device=self.device) < self.cfg.reverse_probability) & moving_prev
            if torch.any(reverse_mask):
                scale_min, scale_max = self.cfg.reverse_speed_scale_range
                speed_scale = torch.empty(num_ids, device=self.device).uniform_(scale_min, scale_max)

                max_cmd_abs = max(abs(self.cfg.ranges.lin_vel_x[0]), abs(self.cfg.ranges.lin_vel_x[1]))
                reverse_speed = torch.clamp(
                    torch.abs(prev_cmd[:, 0]) * speed_scale,
                    min=self.cfg.reverse_min_speed,
                    max=max_cmd_abs,
                )
                sampled_target[reverse_mask, 0] = -torch.sign(prev_cmd[reverse_mask, 0]) * reverse_speed[reverse_mask]
                # Keep lateral/yaw command smaller for cleaner reverse practice.
                sampled_target[reverse_mask, 1] *= 0.5
                sampled_target[reverse_mask, 2] *= 0.5

        sampled_target[:, 0].clamp_(self.cfg.ranges.lin_vel_x[0], self.cfg.ranges.lin_vel_x[1])
        sampled_target[:, 1].clamp_(self.cfg.ranges.lin_vel_y[0], self.cfg.ranges.lin_vel_y[1])
        sampled_target[:, 2].clamp_(self.cfg.ranges.ang_vel_z[0], self.cfg.ranges.ang_vel_z[1])
        self.vel_command_b[env_ids] = sampled_target
        # Store the newly sampled command as target
        self.vel_command_target[env_ids] = self.vel_command_b[env_ids].clone()

    def _update_command(self):
        # Advance the ramp timer
        self.ramp_elapsed += self._env.step_dt
        # Compute interpolation alpha, clamped to [0, 1]
        alpha = torch.clamp(self.ramp_elapsed / self.cfg.ramp_duration, 0.0, 1.0).unsqueeze(-1)
        # Linearly interpolate: prev + alpha * (target - prev)
        self.vel_command_b[:] = self.vel_command_prev + alpha * (self.vel_command_target - self.vel_command_prev)
        # Then apply standing / heading logic from parent
        super()._update_command()


@configclass
class RampVelocityCommandCfg(UniformVelocityCommandCfg):
    """Velocity command with linear ramp transition between old and new commands.

    When a new command is sampled, the actual command ramps linearly from the
    previous value to the new value over ``ramp_duration`` seconds. This trains
    the robot to handle smooth velocity transitions (e.g. walk → stop).
    """

    class_type: type = RampVelocityCommand

    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING
    """Maximum velocity ranges for curriculum expansion."""

    ramp_duration: float = 1.0
    """Duration (seconds) over which to linearly interpolate from old to new command."""

    reverse_probability: float = 0.3
    # 触发“反向目标注入”的概率；越大越强调前后切换训练。
    """Probability of sampling an intentional x-direction flip during each command resample."""

    reverse_speed_scale_range: tuple[float, float] = (0.8, 1.1)
    # 反向目标速度相对“上一时刻速度”的缩放范围。
    """Scale range applied to previous |x| speed when sampling intentional reverse commands."""

    reverse_min_speed: float = 0.15
    # 只有当前速度超过该阈值时才触发反向注入，避免低速抖动误触发。
    """Minimum |x| speed required to qualify for intentional reverse sampling."""

    stop_probability: float = 0.15
    # 触发“急停目标注入”的概率；越大越强调走->停能力。
    """Probability of sampling a full stop command during each command resample."""
