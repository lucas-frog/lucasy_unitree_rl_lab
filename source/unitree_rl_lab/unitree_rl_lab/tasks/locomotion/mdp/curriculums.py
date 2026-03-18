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


def curriculum_linear_event_scalar_param(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    term_name: str,
    param_name: str,
    target_value: float,
    num_steps: int,
    start_value: float = 0.0,
):
    """根据训练步数，线性增加 EventTerm 的标量参数。"""
    # 1. 获取当前 Event Term 配置
    try:
        term_cfg = env.event_manager.get_term_cfg(term_name)
    except LookupError:
        print(f"[Warning] Curriculum: Event term '{term_name}' not found in EventManager.")
        return

    # 2. 计算当前课程进度
    progress = min(float(env.common_step_counter) / float(num_steps), 1.0)

    # 3. 线性插值当前值
    current_value = start_value + (target_value - start_value) * progress

    # 4. 写回参数
    term_cfg.params[param_name] = current_value

def assist_force_decay_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "standing_success", # 这里填你用来衡量“站起来了”的奖励项名称
    decay_step: float = 20.0, # 每次通过考核后，力变为原来的 90%
    threshold: float = 0.8,  # 成功率/奖励阈值
) -> float:
    """
    根据站立成功率减小辅助力。
    """
    # 1. 获取用于判断表现的奖励项
    # 注意：这里我们通常看所有环境的平均表现，或者通过 env_ids 筛选
    # Isaac Lab 的 curriculum 通常在 interval 更新，所以我们看历史平均
    try:
        reward_term = env.reward_manager.get_term_cfg(reward_term_name)
        # 获取该项奖励的平均值 (归一化到 episode 长度)
        # 注意：你需要确保这个 reward_term_name 存在于你的 reward 配置中
        # 它可以是一个 binary reward (1 for success, 0 for fail)
        current_performance = torch.mean(env.reward_manager._episode_sums[reward_term_name]) / env.max_episode_length_s
    except KeyError:
        print(f"[Warning] Curriculum: Reward term '{reward_term_name}' not found. Skipping update.")
        return env.cfg.assist_force_mag

    # 2. 检查是否达到更新条件
    # 这是一个简单的逻辑：如果群体平均分 > 阈值，则降低难度
    if current_performance > threshold:
        old_force = env.cfg.assist_force_mag
        new_force = max(old_force - decay_step, env.cfg.min_assist_force)
        
        if new_force < old_force:
            env.cfg.assist_force_mag = new_force
            print(f"[Curriculum] Performance {current_performance:.2f} > {threshold}. "
                  f"Decaying assist force: {old_force:.1f} -> {new_force:.1f} N")

    # 返回当前的值 (Isaac Lab 的某些接口需要返回值，虽然这里主要是副作用修改)
    return env.cfg.assist_force_mag


def action_scale_decay_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    action_term_name: str = "JointPositionAction", # 对应 ActionsCfg 中的名字
    reward_term_name: str = "stand_success",       # 衡量成功的奖励项
    decay_step: float = 0.02,                       # 每次衰减的比例
    min_scale: float = 0.25,                       # 目标最小值
    threshold: float = 0.8,                        # 触发衰减的阈值
) -> float:
    """
    根据表现，动态减小动作空间的缩放比例 (Action Scale)。
    """
    # 1. 获取表现 (Performance)
    try:
        # 计算当前平均表现 (逻辑同 assist_force)
        current_performance = torch.mean(env.reward_manager._episode_sums[reward_term_name]) / env.max_episode_length_s
    except KeyError:
        return min_scale # 如果找不到奖励项，不做操作

    # 2. 获取 Action Term
    try:
        # 获取动作管理器中的特定项
        action_term = env.action_manager.get_term(action_term_name)
    except LookupError:
        print(f"[Warning] Curriculum: Action term '{action_term_name}' not found.")
        return min_scale

    # 3. 检查并更新 Scale
    # 我们读取当前的配置值
    current_scale = action_term.cfg.scale

    # 如果表现好 且 当前scale还未降到最小值
    if current_performance > threshold and current_scale > min_scale:
        new_scale = max(current_scale - decay_step, min_scale)
        
        # 只有当变化显著时才更新，避免浮点误差重复打印
        if new_scale < current_scale - 1e-5:
            # --- 更新 Config (用于下一次读取) ---
            action_term.cfg.scale = new_scale
            
            # --- 更新内部变量 (物理引擎计算直接使用) ---
            if hasattr(action_term, "_scale"):
                # [修复点]：检查 _scale 是 Tensor 还是 float
                if isinstance(action_term._scale, torch.Tensor):
                    # 如果是 Tensor，保持形状和设备，填入新值
                    action_term._scale = torch.full_like(action_term._scale, new_scale)
                else:
                    # 如果是 float，直接赋值
                    action_term._scale = new_scale
                
            print(f"[Curriculum] Performance {current_performance:.2f} > {threshold}. "
                  f"Decaying Action Scale: {current_scale:.4f} -> {new_scale:.4f} (Step: -{decay_step})")

    return action_term.cfg.scale