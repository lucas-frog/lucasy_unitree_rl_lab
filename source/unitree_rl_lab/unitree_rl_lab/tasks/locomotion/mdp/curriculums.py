from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def ang_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_ang_vel_z",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.ang_vel_z = torch.clamp(
                torch.tensor(ranges.ang_vel_z, device=env.device) + delta_command,
                limit_ranges.ang_vel_z[0],
                limit_ranges.ang_vel_z[1],
            ).tolist()

    return torch.tensor(ranges.ang_vel_z[1], device=env.device)

def curriculum_linear_event_param(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    term_name: str,
    param_name: str,
    target_range: tuple[float, float],
    num_steps: int,
    start_range: tuple[float, float] = (0.0, 0.0),
    keys: list[str] | None = None,
):
    """
    根据训练步数，线性增加 EventTerm 的参数范围。
    
    Args:
        term_name: EventCfg 中的属性名 (例如 "push_robot")
        param_name: 参数字典中的键名 (例如 "velocity_range")
        target_range: 训练结束时的最终范围 (min, max)
        num_steps: 达到最终范围所需的步数
        start_range: 初始范围 (默认为 0)
        keys: 如果参数是一个字典(如 x, y)，指定需要修改的键
    """
    # 1. 获取当前的 Event Term
    try:
        term_cfg = env.event_manager.get_term_cfg(term_name)
    except LookupError:
        print(f"[Warning] Curriculum: Event term '{term_name}' not found in EventManager.")
        return

    # 2. 计算当前进度 (0.0 -> 1.0)
    # common_step_counter 是全局步数
    progress = min(float(env.common_step_counter) / float(num_steps), 1.0)

    # 3. 计算插值后的新范围
    # New = Start + (Target - Start) * Progress
    new_min = start_range[0] + (target_range[0] - start_range[0]) * progress
    new_max = start_range[1] + (target_range[1] - start_range[1]) * progress
    current_range = (new_min, new_max)

    # 4. 修改参数
    param_data = term_cfg.params[param_name]

    # 情况 A: 参数是字典 (例如 push velocity 的 x, y)
    if isinstance(param_data, dict) and keys is not None:
        for k in keys:
            if k in param_data:
                param_data[k] = current_range
                
    # 情况 B: 参数是元组 (例如 joints noise)
    else:
        term_cfg.params[param_name] = current_range
