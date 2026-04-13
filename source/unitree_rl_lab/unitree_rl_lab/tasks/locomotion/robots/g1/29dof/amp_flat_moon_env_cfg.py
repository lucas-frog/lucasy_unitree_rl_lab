import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.assets.robots.unitree import UNITREE_G1_29DOF_CFG as ROBOT_CFG
from unitree_rl_lab.tasks.locomotion import mdp

GRAVITY = 1.62  # Moon gravity [m/s²]
# 空中初始化课程总步数接口：统一在这里改，下面所有 airborne curriculum 共用
AIRBORNE_CURRICULUM_NUM_STEPS = 20_000

COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=9,
    num_cols=21,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),
    },
)


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",  # "plane", "generator"
        terrain_generator=COBBLESTONE_ROAD_CFG,  # None, ROUGH_TERRAINS_CFG
        max_init_terrain_level=COBBLESTONE_ROAD_CFG.num_rows - 1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class EventCfg:
    """Configuration for events."""

    # 启动时事件 / Startup events
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,     # 随机化刚体质量函数 / Randomize rigid body mass function
        mode="startup",                         # 启动模式 / Startup mode
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),  # 目标：机器人基座 / Target: robot base
            "mass_distribution_params": (-1.0, 3.0),  # 质量分布参数 [kg] / Mass distribution parameters [kg]
            "operation": "add",                 # 操作类型：添加 / Operation type: add
        },
        is_global_time=False,                   # 不使用全局时间 / Don't use global time
        min_step_count_between_reset=0,         # 重置间最小步数 / Min steps between resets
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,     # 随机化刚体质量函数 / Randomize rigid body mass function
        mode="startup",                         # 启动模式 / Startup mode
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),  # 目标：机器人基座 / Target: robot base
            "mass_distribution_params": (-1.0, 3.0),  # 质量分布参数 [kg] / Mass distribution parameters [kg]
            "operation": "add",                 # 操作类型：添加 / Operation type: add
        },
        is_global_time=False,                   # 不使用全局时间 / Don't use global time
        min_step_count_between_reset=0,         # 重置间最小步数 / Min steps between resets
    )

    add_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,     # 随机化连杆质量 / Randomize link mass
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="(left|right)_.*"),  # 所有左右连杆 / All left-right links
            "mass_distribution_params": (1.0, 1.0),  # 质量缩放范围 / Mass scaling range
            "operation": "scale",               # 操作类型：缩放 / Operation type: scale
        },
        is_global_time=False,
        min_step_count_between_reset=0,
    )

    radomize_rigid_body_mass_inertia = EventTerm(
        func=mdp.randomize_rigid_body_mass_inertia,  # 随机化质量和惯量 / Randomize mass and inertia
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mass_inertia_distribution_params": (0.8, 1.2),  # 质量惯量分布 / Mass inertia distribution
            "operation": "scale",
        },
    )

    robot_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,     # 随机化物理材质 / Randomize physics material
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 1.2),   # 静摩擦系数范围 / Static friction range
            "dynamic_friction_range": (0.7, 0.9),  # 动摩擦系数范围 / Dynamic friction range
            "restitution_range": (0.0, 1.0),       # 恢复系数范围 / Restitution range
            "num_buckets": 48,                      # 离散化桶数 / Discretization buckets
        },
        is_global_time=False,
        min_step_count_between_reset=0,
    )

    robot_joint_stiffness_and_damping = EventTerm(
        func=mdp.randomize_actuator_gains,          # 随机化执行器增益 / Randomize actuator gains
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (32, 48),   # 刚度分布 / Stiffness distribution
            "damping_distribution_params": (2.0, 3.0),   # 阻尼分布 / Damping distribution
            "operation": "abs",                     # 取绝对值操作 / Absolute value operation
            "distribution": "uniform",              # 均匀分布 / Uniform distribution
        },
        is_global_time=False,
        min_step_count_between_reset=0,
    )

    robot_center_of_mass = EventTerm(
        func=mdp.randomize_rigid_body_coms,         # 随机化重心位置 / Randomize center of mass
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            # 重心偏移范围 (x, y, z) [m] / Center of mass offset range (x, y, z) [m]
            "com_distribution_params": ((-0.075, 0.075), (-0.05, 0.06), (-0.05, 0.05)),
            "operation": "add",
            "distribution": "uniform",
        },
    )

    # 重置时事件 / Reset events
    reset_robot_base = EventTerm(
        func=mdp.reset_root_state_with_random_airborne,  # 常规重置 + 按概率空中初始化
        mode="reset",                               # 重置模式 / Reset mode
        params={
            # 姿态范围 / Pose range
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            # 速度范围 / Velocity range
            # "velocity_range": {
            #     "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
            #     "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.5, 0.5),
            "velocity_range": {
                "x": (-0.0, 0.0), "y": (-0.0, 0.0), "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0), "pitch": (-0.0, 0.0), "yaw": (-0.0, 0.0),
            },
            # 空中初始化概率（例如 0.2 代表 20% 的重置环境从空中开始）
            "airborne_probability": 0.2,
            # 空中初始高度范围（单位 m）
            "airborne_height_range": (0.95, 1.25),
            # 空中初始姿态扰动范围（单位 rad）
            "airborne_roll_range": (-0.35, 0.35),
            "airborne_pitch_range": (-0.35, 0.35),
            "airborne_yaw_range": (-3.14, 3.14),
            # 空中初始线速度扰动（单位 m/s）
            "airborne_linear_velocity_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (-0.5, 0.0),
            },
            # 空中初始角速度扰动（单位 rad/s）
            "airborne_angular_velocity_range": {
                "roll": (-0.8, 0.8),
                "pitch": (-0.8, 0.8),
                "yaw": (-0.5, 0.5),
            },
        },
        is_global_time=False,
        min_step_count_between_reset=0,
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,             # 按比例重置关节 / Reset joints by scale
        mode="reset",
        params={
            "position_range": (0.8, 1.2),         # 位置扰动范围 / Position perturbation range
            "velocity_range": (-0.5, 0.5),          # 速度范围 (重置为0) / Velocity range (reset to 0)
        },
        is_global_time=False,
        min_step_count_between_reset=0,
    )

    # 间隔事件 / Interval events
    push_robot = EventTerm(
        func=mdp.apply_external_force_torque_stochastic,  # 随机外力扰动 / Stochastic external force disturbance
        mode="interval",                            # 间隔模式 / Interval mode
        interval_range_s=(5.0, 10.0),               # 间隔时间范围 / Interval time range
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),  # 目标：机器人基座 / Target: robot base
            # 力的范围 [N] / Force range [N]
            "force_range": {
                "x": (-90.0, 90.0), "y": (-90.0, 90.0), "z": (-30.0, 30.0),
            },
            # 力矩范围 [N⋅m] / Torque range [N⋅m]
            "torque_range": {"x": (-5.0, 5.0), "y": (-5.0, 5.0), "z": (-2.0, 2.0)},
            "probability": 0.0,                   # 发生概率 / Occurrence probability
        },
        is_global_time=False,
        min_step_count_between_reset=0,
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    # 这组参数用于强化“走-停-走 / 正向-反向”切换场景的覆盖率。
    base_velocity = mdp.RampVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(6.0, 8.0),
        rel_standing_envs=0.2,
        rel_heading_envs=1.0,
        heading_command=False,
        debug_vis=True,
        # 加长过渡时间，给策略“刹车并稳住”而不是突变追踪。
        ramp_duration=2.0,
        # 以较高概率注入反向目标，持续训练前后切换稳定性。
        reverse_probability=0.45,
        reverse_speed_scale_range=(0.85, 1.1),
        reverse_min_speed=0.18,
        # 周期性注入零速目标，专门训练急停能力。
        stop_probability=0.2,
        ranges=mdp.RampVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.2, 0.7), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.2, 0.2)
        ),
        limit_ranges=mdp.RampVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.6, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.3, 0.3)
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action)
        joint_effort = ObsTerm(func=mdp.joint_effort)
        feet_contact = ObsTerm(
            func=mdp.feet_contact_binary,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*")},
        )
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 1.5})

        base_height = ObsTerm(func=mdp.base_height_from_terrain, noise=Unoise(n_min=-0.05, n_max=0.05))
        foot_height = ObsTerm(
            func=mdp.foot_heights_from_terrain,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        height_scanner = ObsTerm(func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
            noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        terrain_friction = ObsTerm(func=mdp.terrain_friction, noise=Unoise(n_min=-0.1, n_max=0.1))

        foot_positions = ObsTerm(func=mdp.body_pos_b, 
                                 params={"asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*")}, 
                                 noise=Unoise(n_min=-0.02, n_max=0.02)
        )
        foot_velocities = ObsTerm(func=mdp.body_lin_vel_b, 
                                  params={"asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*")},
                                  noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        base_lin_acc = ObsTerm(func=mdp.base_linear_acceleration, noise=Unoise(n_min=-0.1, n_max=0.1))

        com_offset = ObsTerm(func=mdp.com_offset_randomization_value, noise=Unoise(n_min=-0.02, n_max=0.02))
        # payload_mass = ObsTerm(func=mdp.payload_mass, noise=Unoise(n_min=-0.5, n_max=0.5)) # 负载质量（如果有负载的话），否则为0，范围根据实际负载情况调整 / Payload mass (if any, otherwise 0), range adjusted based on actual payload

        estimated_time_to_touchdown = ObsTerm(func=mdp.estimated_time_to_touchdown, noise=Unoise(n_min=-0.1, n_max=0.1))

        

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()

    @configclass
    class StudentCfg(ObsGroup):
        """Observations for teacher policy (matches PPO training obs without gait_phase)."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action)
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 1.5})

        def __post_init__(self):
            self.history_length = 15
            self.enable_corruption = False
            self.concatenate_terms = True

    student: StudentCfg = StudentCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)
        joint_effort = ObsTerm(func=mdp.joint_effort)
        feet_contact = ObsTerm(
            func=mdp.feet_contact_binary,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*")},
        )
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 1.5})

        base_height = ObsTerm(func=mdp.base_height_from_terrain)
        foot_height = ObsTerm(
            func=mdp.foot_heights_from_terrain,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*")}
        )
        height_scanner = ObsTerm(func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0)
        )
        terrain_friction = ObsTerm(func=mdp.terrain_friction)

        foot_positions = ObsTerm(func=mdp.body_pos_b, 
                                 params={"asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*")},
        )
        foot_velocities = ObsTerm(func=mdp.body_lin_vel_b, 
                                  params={"asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*")}
        )
        base_lin_acc = ObsTerm(func=mdp.base_linear_acceleration)

        com_offset = ObsTerm(func=mdp.com_offset_randomization_value)
        # payload_mass = ObsTerm(func=mdp.payload_mass, noise=Unoise(n_min=-0.5, n_max=0.5)) # 负载质量（如果有负载的话），否则为0，范围根据实际负载情况调整 / Payload mass (if any, otherwise 0), range adjusted based on actual payload

        estimated_time_to_touchdown = ObsTerm(func=mdp.estimated_time_to_touchdown)


        def __post_init__(self):
            self.history_length = 5

    # privileged observations
    critic: CriticCfg = CriticCfg()

    @configclass
    class DiscriminatorCfg(ObsGroup):
        """Observations for AMP discriminator."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, scale=1.0 / GRAVITY)
        # body_pos_b = ObsTerm(func=mdp.body_pos_b)
        # body_quat_b = ObsTerm(func=mdp.body_quat_b)
        # body_lin_vel_b = ObsTerm(func=mdp.base_lin_vel)
        # body_ang_vel_b = ObsTerm(func=mdp.base_ang_vel)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

            # self.adjust_key_body_indexes(
            #     terms=[
            #         # "body_pos_b",
            #         # "body_quat_b",
            #         "body_lin_vel_b",
            #         "body_ang_vel_b",
            #     ],
            #     key_bodys=g1_key_body_names,
            # )

        def adjust_key_body_indexes(self, terms:list, key_bodys:list):
            for term_name in terms:
                term:ObsTerm = getattr(self, term_name)
                if "asset_cfg" in term.params:
                    term.params["asset_cfg"].body_names = key_bodys
                else:
                    term.params["asset_cfg"] = SceneEntityCfg(name="robot", body_names=key_bodys)
            return self

    discriminator: DiscriminatorCfg = DiscriminatorCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # 过渡期抑制躯干晃动（急停/反向时生效）。
    transition_base_stability = RewTerm(
        func=mdp.transition_base_stability_penalty,
        weight=-0.8,
        params={"command_name": "base_velocity"},
    )
    # 过渡期惩罚反向过冲和速度符号错误（命令反向但机体仍朝旧方向冲）。
    transition_velocity_direction = RewTerm(
        func=mdp.transition_velocity_direction_penalty,
        weight=-1.0,
        params={"command_name": "base_velocity", "min_cmd_speed": 0.1},
    )

    alive = RewTerm(func=mdp.is_alive, weight=0.15)

    # -- base
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)

    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_.*_joint",
                    ".*_elbow_joint",
                    ".*_wrist_.*",
                ],
            )
        },
    )
    joint_deviation_waists = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "waist.*",
                ],
            )
        },
    )
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )

    stand_still_penalty = RewTerm(
        func=mdp.stand_still,  # stand_still_soft
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )    

    # -- robot
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    base_height = RewTerm(func=mdp.base_height_l2, weight=-10, params={"target_height": 0.78})

    # -- feet
    gait = RewTerm(
        func=mdp.feet_gait,
        weight=0.5,
        params={
            "period": 1.5,
            "offset": [0.0, 0.5],
            "threshold": 0.45,
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward,
        weight=1.0,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.15,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
        },
    )

    # -- other
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"]),
        },
    )

    # -- 腾空控制 (airborne control)
    # 腾空时保持躯干朝上
    airborne_orientation = RewTerm(
        func=mdp.airborne_orientation_penalty,
        weight=-8.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    # 腾空时抑制角速度，防止旋转发散
    airborne_ang_vel = RewTerm(
        func=mdp.airborne_angular_velocity_penalty,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    # 腾空时保持关节在默认位置附近，防止四肢乱甩
    airborne_joint_default = RewTerm(
        func=mdp.airborne_joint_default_penalty,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )

    # 着地平整度奖励
    ground_parallel = RewTerm(
        func=mdp.foot_flat_orientation_reward,
        weight=1.5,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "foot_regex": ".*ankle_roll.*", # 确保 regex 能匹配到左和右的踝关节
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.15})
    # 放宽姿态限制，允许腾空时更大的倾斜角度 (0.8 rad ≈ 45° → 1.2 rad ≈ 69°)
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.2})


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)

    # 空中初始化课程：随训练推进逐步提高空中初始难度
    airborne_probability_levels = CurrTerm(
        func=mdp.curriculum_linear_event_scalar_param,
        params={
            "term_name": "reset_robot_base",
            "param_name": "airborne_probability",
            "start_value": 0.05,
            "target_value": 0.2,
            "num_steps": AIRBORNE_CURRICULUM_NUM_STEPS,
        },
    )
    airborne_height_levels = CurrTerm(
        func=mdp.curriculum_linear_event_param,
        params={
            "term_name": "reset_robot_base",
            "param_name": "airborne_height_range",
            "start_range": (0.80, 1.00),
            "target_range": (0.95, 1.25),
            "num_steps": AIRBORNE_CURRICULUM_NUM_STEPS,
        },
    )
    airborne_roll_levels = CurrTerm(
        func=mdp.curriculum_linear_event_param,
        params={
            "term_name": "reset_robot_base",
            "param_name": "airborne_roll_range",
            "start_range": (-0.10, 0.10),
            "target_range": (-0.35, 0.35),
            "num_steps": AIRBORNE_CURRICULUM_NUM_STEPS,
        },
    )
    airborne_pitch_levels = CurrTerm(
        func=mdp.curriculum_linear_event_param,
        params={
            "term_name": "reset_robot_base",
            "param_name": "airborne_pitch_range",
            "start_range": (-0.10, 0.10),
            "target_range": (-0.35, 0.35),
            "num_steps": AIRBORNE_CURRICULUM_NUM_STEPS,
        },
    )
    airborne_linear_velocity_levels = CurrTerm(
        func=mdp.curriculum_linear_event_param,
        params={
            "term_name": "reset_robot_base",
            "param_name": "airborne_linear_velocity_range",
            "keys": ["x", "y"],
            "start_range": (-0.05, 0.05),
            "target_range": (-0.2, 0.2),
            "num_steps": AIRBORNE_CURRICULUM_NUM_STEPS,
        },
    )
    airborne_fall_velocity_levels = CurrTerm(
        func=mdp.curriculum_linear_event_param,
        params={
            "term_name": "reset_robot_base",
            "param_name": "airborne_linear_velocity_range",
            "keys": ["z"],
            "start_range": (-0.1, 0.0),
            "target_range": (-0.5, 0.0),
            "num_steps": AIRBORNE_CURRICULUM_NUM_STEPS,
        },
    )
    airborne_angular_velocity_levels = CurrTerm(
        func=mdp.curriculum_linear_event_param,
        params={
            "term_name": "reset_robot_base",
            "param_name": "airborne_angular_velocity_range",
            "keys": ["roll", "pitch"],
            "start_range": (-0.2, 0.2),
            "target_range": (-0.8, 0.8),
            "num_steps": AIRBORNE_CURRICULUM_NUM_STEPS,
        },
    )
    airborne_yaw_rate_levels = CurrTerm(
        func=mdp.curriculum_linear_event_param,
        params={
            "term_name": "reset_robot_base",
            "param_name": "airborne_angular_velocity_range",
            "keys": ["yaw"],
            "start_range": (-0.1, 0.1),
            "target_range": (-0.5, 0.5),
            "num_steps": AIRBORNE_CURRICULUM_NUM_STEPS,
        },
    )


@configclass
class G1FlatMoonEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    getup_curriculum = False

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.sim.gravity = (0.0, 0.0, -1.62)  # 月球重力加速度 [m/s²]

        # update sensor update periods
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        self.scene.robot.init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.8),
            joint_pos={
                "left_hip_pitch_joint": -0.1,
                "right_hip_pitch_joint": -0.1,
                ".*_knee_joint": 0.3,
                ".*_ankle_pitch_joint": -0.2,
                ".*_shoulder_pitch_joint": 0.3,
                "left_shoulder_roll_joint": 0.25,
                "right_shoulder_roll_joint": -0.25,
                ".*_elbow_joint": 0.37,
                "left_wrist_roll_joint": 0.15,
                "right_wrist_roll_joint": -0.15,
            },
            joint_vel={".*": 0.0},
        )

        # Rewards
        # 1. 线速度追踪 (最重要，占 50%)
        self.rewards.track_lin_vel_xy.weight = 1.5  # 原 1.0
        # 2. 角速度追踪 (次重要，占 30%)
        self.rewards.track_ang_vel_z.weight = 0.5   # 原 0.5
        # 过渡期稳定性：重点约束变速/变向时的躯干稳定与反向刹车
        self.rewards.transition_base_stability.weight = -1.0
        self.rewards.transition_velocity_direction.weight = -1.2
        # 3. 辅助动作奖励 (占 20%)
        self.rewards.gait.weight = 0.5              # 原 0.5
        self.rewards.feet_clearance.weight = 1.0    # 原 1.0
        # self.rewards.feet_air_time.weight = 0.5      # 原 0.25
        # 4. 存活奖励 
        # 强迫 Agent 只有“动起来”并且“动得对”才有分，站着不动没分
        self.rewards.alive.weight = 0.20             # 原 0.15
        # 稳定性惩罚
        self.rewards.flat_orientation_l2.weight = -7.0  # 原 -5.0 (防止乱晃)
        self.rewards.base_height.weight = -8.0        # 原 -10.0 (防止蹲太低或跳太高)
        self.rewards.feet_slide.weight = -0.2           # 原 -0.2 (防止滑步，AMP 其实能自动学会这个)
        self.rewards.undesired_contacts.weight = -1.0   # 原 -1.0 (防止膝盖/手着地)
        self.rewards.stand_still_penalty.weight = -1.0    # 原 -0.5 (防止站着乱动)
        # 能量与动作平滑惩罚 (保持微量)
        self.rewards.action_rate.weight = -0.1        # 原 -0.05
        self.rewards.joint_acc.weight = -1.5e-6         # 原 -2.5e-7 (加速度通常数值很大，权重需要给很小)
        self.rewards.joint_vel.weight = -0.005             # 原 -0.001 (AMP 已经约束了速度，通常不需要额外惩罚)
        self.rewards.energy.weight = -2e-5        # 原 -2e-5 (AMP 已经约束了能量，通常不需要额外惩罚)
        # 垂直速度惩罚 (月球重力下适当降低，弹跳是正常的)
        self.rewards.base_linear_velocity.weight = -1.0 # 原 -2.0 (降低 z 轴速度惩罚，月球重力下弹跳不可避免)
        self.rewards.base_angular_velocity.weight = -0.05 # 原 -0.05 (惩罚 xy 轴角速度)
        # 关节限制与偏差
        self.rewards.dof_pos_limits.weight = -5.0       # 原 -5.0
        self.rewards.joint_deviation_arms.weight = -0.1 # 原 -0.1
        self.rewards.joint_deviation_waists.weight = -1.0 # 原 -1.0
        self.rewards.joint_deviation_legs.weight = -1.0 # 原 -1.0

        self.rewards.ground_parallel.weight = 1.8 # 原 1.5 (奖励脚底平行于地面，提升稳定性)

        # 腾空控制奖励
        self.rewards.airborne_orientation.weight = -8.0   # 腾空时保持直立
        self.rewards.airborne_ang_vel.weight = -0.5       # 腾空时抑制角速度
        self.rewards.airborne_joint_default.weight = -0.5 # 腾空时保持默认关节姿态

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class G1FlatMoonPlayEnvCfg(G1FlatMoonEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
