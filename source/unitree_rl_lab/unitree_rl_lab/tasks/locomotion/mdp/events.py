from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedEnv
from isaaclab.envs.mdp import reset_root_state_uniform
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz

def prepare_quantity_for_tron(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    foot_radius = 0.127,
):
    """为TRON机器人准备数量参数 / Prepare quantity parameters for TRON robot"""
    asset: Articulation = env.scene[asset_cfg.name]
    env._foot_radius = foot_radius

def apply_external_force_torque_stochastic(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    force_range: dict[str, tuple[float, float]],
    torque_range: dict[str, tuple[float, float]],
    probability: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """随机施加外部力和力矩 / Randomize the external forces and torques applied to the bodies.

    该函数创建从给定范围采样的随机力和力矩集合。力和力矩的数量等于物体数量乘以环境数量。
    力和力矩通过调用``asset.set_external_force_and_torque``应用到物体上。
    只有当在环境中调用``asset.write_data_to_sim()``时，力和力矩才会被应用。
    
    This function creates a set of random forces and torques sampled from the given ranges. The number of forces
    and torques is equal to the number of bodies times the number of environments. The forces and torques are
    applied to the bodies by calling ``asset.set_external_force_and_torque``. The forces and torques are only
    applied when ``asset.write_data_to_sim()`` is called in the environment.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    # clear the existing forces and torques
    asset._external_force_b *= 0
    asset._external_torque_b *= 0

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    random_values = torch.rand(env_ids.shape, device=env_ids.device)
    mask = random_values < probability
    masked_env_ids = env_ids[mask]

    if len(masked_env_ids) == 0:
        return

    # resolve number of bodies
    num_bodies = len(asset_cfg.body_ids) if isinstance(asset_cfg.body_ids, list) else asset.num_bodies

    # sample random forces and torques
    size = (len(masked_env_ids), num_bodies, 3)
    force_range_list = [force_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    force_range = torch.tensor(force_range_list, device=asset.device)
    forces = math_utils.sample_uniform(force_range[:, 0], force_range[:, 1], size, asset.device)
    torque_range_list = [torque_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    torque_range = torch.tensor(torque_range_list, device=asset.device)
    torques = math_utils.sample_uniform(torque_range[:, 0], torque_range[:, 1], size, asset.device)
    # set the forces and torques into the buffers
    # note: these are only applied when you call: `asset.write_data_to_sim()`
    asset.set_external_force_and_torque(forces, torques, env_ids=masked_env_ids, body_ids=asset_cfg.body_ids)


def randomize_rigid_body_mass_inertia(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    mass_inertia_distribution_params: tuple[float, float],
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """通过添加、缩放或设置随机值来随机化物体的惯量 / Randomize the inertia of the bodies by adding, scaling, or setting random values.

    该函数允许随机化资产物体的质量。函数从给定的分布参数中采样随机值，并根据操作将值添加、缩放或设置到物理仿真中。
    
    This function allows randomizing the mass of the bodies of the asset. The function samples random values from the
    given distribution parameters and adds, scales, or sets the values into the physics simulation based on the operation.

    .. tip::
        该函数使用CPU张量来分配物体质量。建议仅在环境初始化期间使用此函数。
        This function uses CPU tensors to assign the body masses. It is recommended to use this function
        only during the initialization of the environment.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    # resolve body indices
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # get the current inertias of the bodies (num_assets, num_bodies)
    inertias = asset.root_physx_view.get_inertias().clone()
    masses = asset.root_physx_view.get_masses().clone()

    masses = _randomize_prop_by_op(
        masses, mass_inertia_distribution_params, env_ids, body_ids, operation=operation, distribution=distribution
    )
    scale = masses / asset.root_physx_view.get_masses()
    inertias *= scale.unsqueeze(-1)

    asset.root_physx_view.set_masses(masses, env_ids)
    asset.root_physx_view.set_inertias(inertias, env_ids)


def randomize_rigid_body_coms(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    com_distribution_params: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """通过为每个维度添加、缩放或设置随机值来随机化物体的重心（COM）
    Randomize the center of mass (COM) of the bodies by adding, scaling, or setting random values for each dimension.
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    coms = asset.root_physx_view.get_coms().clone()

    # Apply randomization to each dimension separately
    for dim in range(3):  # 0=x, 1=y, 2=z
        coms[..., dim] = _randomize_prop_by_op(
            coms[..., dim],
            com_distribution_params[dim],
            env_ids,
            body_ids,
            operation=operation,
            distribution=distribution,
        )

    asset.root_physx_view.set_coms(coms, env_ids)


"""
Internal helper functions.
"""


def _randomize_prop_by_op(
    data: torch.Tensor,
    distribution_parameters: tuple[float | torch.Tensor, float | torch.Tensor],
    dim_0_ids: torch.Tensor | None,
    dim_1_ids: torch.Tensor | slice,
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"],
) -> torch.Tensor:
    """根据给定的操作和分布执行数据随机化 / Perform data randomization based on the given operation and distribution.

    Args:
        data: 要随机化的数据张量。形状为 (dim_0, dim_1) / The data tensor to be randomized. Shape is (dim_0, dim_1).
        distribution_parameters: 用于采样值的分布参数 / The parameters for the distribution to sample values from.
        dim_0_ids: 要随机化的第一维索引 / The indices of the first dimension to randomize.
        dim_1_ids: 要随机化的第二维索引 / The indices of the second dimension to randomize.
        operation: 对数据执行的操作。选项：'add', 'scale', 'abs' / The operation to perform on the data. Options: 'add', 'scale', 'abs'.
        distribution: 采样随机值的分布。选项：'uniform', 'log_uniform', 'gaussian' / The distribution to sample the random values from. Options: 'uniform', 'log_uniform', 'gaussian'.

    Returns:
        随机化后的数据张量。形状为 (dim_0, dim_1) / The data tensor after randomization. Shape is (dim_0, dim_1).

    Raises:
        NotImplementedError: 如果操作或分布不受支持 / If the operation or distribution is not supported.
    """
    # resolve shape
    # -- dim 0
    if dim_0_ids is None:
        n_dim_0 = data.shape[0]
        dim_0_ids = slice(None)
    else:
        n_dim_0 = len(dim_0_ids)
        if not isinstance(dim_1_ids, slice):
            dim_0_ids = dim_0_ids[:, None]
    # -- dim 1
    if isinstance(dim_1_ids, slice):
        n_dim_1 = data.shape[1]
    else:
        n_dim_1 = len(dim_1_ids)

    # resolve the distribution
    if distribution == "uniform":
        dist_fn = math_utils.sample_uniform
    elif distribution == "log_uniform":
        dist_fn = math_utils.sample_log_uniform
    elif distribution == "gaussian":
        dist_fn = math_utils.sample_gaussian
    else:
        raise NotImplementedError(
            f"Unknown distribution: '{distribution}' for joint properties randomization."
            " Please use 'uniform', 'log_uniform', 'gaussian'."
        )
    # perform the operation
    if operation == "add":
        data[dim_0_ids, dim_1_ids] += dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    elif operation == "scale":
        data[dim_0_ids, dim_1_ids] *= dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    elif operation == "abs":
        data[dim_0_ids, dim_1_ids] = dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    else:
        raise NotImplementedError(
            f"Unknown operation: '{operation}' for property randomization. Please use 'add', 'scale', or 'abs'."
        )
    return data

def reset_root_state_random_lying(env, env_ids, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """
    自定义重置函数：随机将机器人初始化为仰卧、俯卧或侧卧。
    """
    # 1. 获取机器人资产
    asset = env.scene[asset_cfg.name]
    
    # 2. 获取默认的 root state (通常用于获取初始位置)
    # 我们使用默认位置，但会覆盖旋转
    default_root_state = asset.data.default_root_state[env_ids].clone()
    
    # 3. 生成随机模式 (0: 仰卧, 1: 俯卧, 2: 左侧卧, 3: 右侧卧)
    # 你可以调整概率，比如让仰卧和俯卧多一些
    num_resets = len(env_ids)
    modes = torch.randint(0, 4, (num_resets,), device=env.device)
    
    # 4. 预定义四元数 (Isaac Lab 使用 w, x, y, z 顺序)
    # 注意：具体轴向取决于你的机器人建模，通常 X向前, Y向左, Z向上
    
    # A. 基础四元数容器
    quats = torch.zeros((num_resets, 4), device=env.device)
    
    # --- 计算不同姿态 ---
    
    # Mode 0: 仰卧 (Supine) - 绕 Y 轴旋转 90度 (Pitch)
    # Euler: (0, PI/2, 0) -> Quat: (0.707, 0, 0.707, 0)
    mask_supine = (modes == 0)
    if mask_supine.any():
        q_supine = quat_from_euler_xyz(
            torch.zeros_like(modes[mask_supine], float),
            torch.ones_like(modes[mask_supine], float) * 1.57, # Pitch 90
            torch.zeros_like(modes[mask_supine], float)
        )
        quats[mask_supine] = q_supine

    # Mode 1: 俯卧 (Prone) - 绕 Y 轴旋转 -90度 (Pitch)
    # Euler: (0, -PI/2, 0) -> Quat: (0.707, 0, -0.707, 0)
    mask_prone = (modes == 1)
    if mask_prone.any():
        q_prone = quat_from_euler_xyz(
            torch.zeros_like(modes[mask_prone], float),
            torch.ones_like(modes[mask_prone], float) * -1.57, # Pitch -90
            torch.zeros_like(modes[mask_prone], float)
        )
        quats[mask_prone] = q_prone

    # Mode 2: 左侧卧 (Left Side) - 绕 X 轴旋转 90度 (Roll)
    # Euler: (PI/2, 0, 0)
    mask_left = (modes == 2)
    if mask_left.any():
        q_left = quat_from_euler_xyz(
            torch.ones_like(modes[mask_left], float) * 1.57, # Roll 90
            torch.zeros_like(modes[mask_left], float),
            torch.zeros_like(modes[mask_left], float)
        )
        quats[mask_left] = q_left

    # Mode 3: 右侧卧 (Right Side) - 绕 X 轴旋转 -90度 (Roll)
    # Euler: (-PI/2, 0, 0)
    mask_right = (modes == 3)
    if mask_right.any():
        q_right = quat_from_euler_xyz(
            torch.ones_like(modes[mask_right], float) * -1.57, # Roll -90
            torch.zeros_like(modes[mask_right], float),
            torch.zeros_like(modes[mask_right], float)
        )
        quats[mask_right] = q_right
    
    # 5. 添加随机偏航角 (Yaw) 扰动
    # 让机器人不要总是头朝同一个方向，增加随机性
    random_yaw = (torch.rand(num_resets, device=env.device) - 0.5) * 6.28 # -PI 到 PI
    # 注意：这里需要做四元数乘法来叠加 Yaw 旋转，或者直接在生成 Euler 时加上 Yaw
    # 为简单起见，我们重新生成带 Yaw 的 Euler 角会更方便（但这需要重写上面的逻辑）。
    # 或者，简单地，我们只给一点微小的随机噪声：
    
    # 这里建议使用写好的工具函数 `reset_root_state_uniform` 配合 override，
    # 但为了完全控制姿态，直接赋值是最准的。
    
    # 将计算好的姿态赋值给 default_root_state
    default_root_state[:, 3:7] = quats
    
    # 6. 设置状态
    asset.write_root_pose_to_sim(default_root_state[:, :7], env_ids=env_ids)
    asset.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids=env_ids)


def reset_root_state_with_random_airborne(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    airborne_probability: float = 0.2,
    airborne_height_range: tuple[float, float] = (0.95, 1.25),
    airborne_roll_range: tuple[float, float] = (-0.4, 0.4),
    airborne_pitch_range: tuple[float, float] = (-0.4, 0.4),
    airborne_yaw_range: tuple[float, float] = (-3.14, 3.14),
    airborne_linear_velocity_range: dict[str, tuple[float, float]] | None = None,
    airborne_angular_velocity_range: dict[str, tuple[float, float]] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """常规重置 + 按概率空中初始化。

    先调用标准 reset_root_state_uniform 完成默认重置，
    再抽取一部分环境从空中初始化，用于训练腾空姿态控制能力。
    """
    # 第一步：先按标准流程重置，保证其余环境行为与原任务一致
    reset_root_state_uniform(
        env,
        env_ids,
        pose_range=pose_range,
        velocity_range=velocity_range,
        asset_cfg=asset_cfg,
    )

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=env.device, dtype=torch.long)

    # 无环境可重置或概率为 0 时直接返回
    if airborne_probability <= 0.0 or len(env_ids) == 0:
        return

    # 从当前重置批次中按概率抽样空中初始化的环境
    airborne_mask = torch.rand(len(env_ids), device=env.device) < airborne_probability
    airborne_env_ids = env_ids[airborne_mask]
    if len(airborne_env_ids) == 0:
        return

    # 空中初始化的默认速度范围（可被配置覆盖）
    if airborne_linear_velocity_range is None:
        airborne_linear_velocity_range = {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "z": (-0.5, 0.0)}
    if airborne_angular_velocity_range is None:
        airborne_angular_velocity_range = {"roll": (-1.0, 1.0), "pitch": (-1.0, 1.0), "yaw": (-0.6, 0.6)}

    asset: Articulation = env.scene[asset_cfg.name]
    # 从默认 root state 拷贝，随后只改选中的空中子集
    root_state = asset.data.default_root_state[airborne_env_ids].clone()
    root_state[:, :3] += env.scene.env_origins[airborne_env_ids]

    num_airborne = len(airborne_env_ids)
    # 位置：x/y 保持原有扰动逻辑，z 覆盖为空中高度区间
    root_state[:, 0] += math_utils.sample_uniform(*pose_range.get("x", (0.0, 0.0)), (num_airborne,), env.device)
    root_state[:, 1] += math_utils.sample_uniform(*pose_range.get("y", (0.0, 0.0)), (num_airborne,), env.device)
    root_state[:, 2] = env.scene.env_origins[airborne_env_ids, 2] + math_utils.sample_uniform(
        *airborne_height_range, (num_airborne,), env.device
    )

    # 姿态：给空中环境采样 roll/pitch/yaw
    roll = math_utils.sample_uniform(*airborne_roll_range, (num_airborne,), env.device)
    pitch = math_utils.sample_uniform(*airborne_pitch_range, (num_airborne,), env.device)
    yaw = math_utils.sample_uniform(*airborne_yaw_range, (num_airborne,), env.device)
    root_state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)

    # 速度：分别采样线速度与角速度，模拟轻微抛掷/下落初态
    root_state[:, 7] = math_utils.sample_uniform(
        *airborne_linear_velocity_range.get("x", (0.0, 0.0)), (num_airborne,), env.device
    )
    root_state[:, 8] = math_utils.sample_uniform(
        *airborne_linear_velocity_range.get("y", (0.0, 0.0)), (num_airborne,), env.device
    )
    root_state[:, 9] = math_utils.sample_uniform(
        *airborne_linear_velocity_range.get("z", (0.0, 0.0)), (num_airborne,), env.device
    )
    root_state[:, 10] = math_utils.sample_uniform(
        *airborne_angular_velocity_range.get("roll", (0.0, 0.0)), (num_airborne,), env.device
    )
    root_state[:, 11] = math_utils.sample_uniform(
        *airborne_angular_velocity_range.get("pitch", (0.0, 0.0)), (num_airborne,), env.device
    )
    root_state[:, 12] = math_utils.sample_uniform(
        *airborne_angular_velocity_range.get("yaw", (0.0, 0.0)), (num_airborne,), env.device
    )

    # 只把空中子集写回仿真，其他环境保持标准 reset 结果
    asset.write_root_pose_to_sim(root_state[:, :7], env_ids=airborne_env_ids)
    asset.write_root_velocity_to_sim(root_state[:, 7:], env_ids=airborne_env_ids)