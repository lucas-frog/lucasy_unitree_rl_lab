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

target_height_phase1 = 0.45
target_height_phase3 = 0.75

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
        func=mdp.reset_root_state_uniform,          # 均匀重置根状态 / Uniform reset root state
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
        },
        is_global_time=False,
        min_step_count_between_reset=0,
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,             # 按比例重置关节 / Reset joints by scale
        mode="reset",
        params={
            "position_range": (-0.2, 0.2),         # 位置扰动范围 / Position perturbation range
            "velocity_range": (-0.0, 0.0),          # 速度范围 (重置为0) / Velocity range (reset to 0)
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
                "x": (-500.0, 500.0), "y": (-500.0, 500.0), "z": (-200.0, 200.0),
            },
            # 力矩范围 [N⋅m] / Torque range [N⋅m]
            "torque_range": {"x": (-30.0, 30.0), "y": (-30.0, 30.0), "z": (-15.0, 15.0)},
            "probability": 0.0,                   # 发生概率 / Occurrence probability
        },
        is_global_time=False,
        min_step_count_between_reset=0,
    )

@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=1.0,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.0, 0.0), lin_vel_y=(-0.0, 0.0), ang_vel_z=(-0.0, 0.0)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.0, 0.0), lin_vel_y=(-0.0, 0.0), ang_vel_z=(-0.0, 0.0)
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
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action)
        # gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()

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
        # gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})
        # height_scanner = ObsTerm(func=mdp.height_scan,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        #     clip=(-1.0, 5.0),
        # )

        def __post_init__(self):
            self.history_length = 5

    # privileged observations
    critic: CriticCfg = CriticCfg()

    @configclass
    class DiscriminatorCfg(ObsGroup):
        """Observations for AMP discriminator."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, scale=1.0 / 9.81)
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
    # stand_success = RewTerm(
    #     func=mdp.stand_height_reward,
    #     weight=1.0,
    #     params={
    #         "mode": "binary",
    #         "target_height": target_height_phase3,
    #         "threshold": 0.05,
    #         "asset_cfg": SceneEntityCfg("robot"),
    #         "sensor_cfg": SceneEntityCfg("height_scanner"), # 确保你场景里有这个传感器，没有就填 None
    #     },
    # )

    stand_height = RewTerm(
        func=mdp.stand_height_reward,
        weight=1.5,
        params={
            "mode": "tolerance",
            "target_height": target_height_phase3,
            "threshold": 0.05,
            "target_margin": 0.5,
            "gaussian_scale": 0.05,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("height_scanner"), # 确保你场景里有这个传感器，没有就填 None
        },
    )

    getup_orien_reward = RewTerm(
        func=mdp.reward_up_orientation,
        weight=1.5,
        params={
            "mode": "tolerance",
            "threshold": 0.2,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # faceup_orien_reward = RewTerm(
    #     func=mdp.reward_face_up_orientation,
    #     weight=-1.0,
    #     params={
    #         "threshold_height":target_height_phase1,
    #         "asset_cfg": SceneEntityCfg("robot"), 
    #     }
    # )

    standup_undesired_contact = RewTerm(
        func=mdp.long_time_undesired_contacts,
        weight=-0.5,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", 
                body_names=[
                    "torso_link", 
                    # "pelvis", 
                    ".*shoulder.*", 
                    ".*hip.*",
                    ".*elbow.*",
                    ".*wrist.*",
                ]
            ),
            "tolerance_ratio":0.1,  # 容忍比例，默认0.2
        },
    )

    # 小腿垂直奖励
    shank_orientation = RewTerm(
        func=mdp.shank_orientation_reward,
        weight=6.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "knee_regex": ".*knee_link", # 根据你的 URDF 修改
            "foot_regex": ".*ankle_roll.*",
            "target_height_phase1": target_height_phase1,
            "target_height_phase3": target_height_phase3,
            "margin": 1.0,
            "value_at_margin": 0.1,
        },
    )

    # 着地平整度奖励
    ground_parallel = RewTerm(
        func=mdp.foot_flat_orientation_reward,
        weight=1.5,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "foot_regex": ".*ankle_roll.*", # 确保 regex 能匹配到左和右的踝关节
            "target_height_phase3": target_height_phase3,
        },
    )

    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )

    gait = RewTerm(
        func=mdp.feet_gait,
        weight=0.5,
        params={
            "period": 0.8,
            "offset": [0.0, 0.5],
            "threshold": 0.55,
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward,
        weight=1.0,
        params={
            "std": 0.05,
            "tanh_mult": 2.0,
            "target_height": 0.1,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
        },
    )

    alive = RewTerm(func=mdp.is_alive, weight=0.15)

    flat_orientation_l2 = RewTerm(func=mdp.standup_flat_orientation_l2, weight=-5.0, params={"target_height": target_height_phase3})
    base_height = RewTerm(func=mdp.base_height_l2, weight=-0, params={"target_height": 0.78})
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.standup_undesired_contacts,
        weight=-1,
        params={
            "threshold": 1,
            "target_height": target_height_phase3,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"]),
        },
    )

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)

    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    
    
    
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)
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

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(func=mdp.standup_bad_orientation, params={"limit_angle": 0.8, "target_height": target_height_phase3})

@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    # assist_force = CurrTerm(func=mdp.assist_force_decay_curriculum,
    #     params={
    #         "reward_term_name": "stand_success",
    #         "decay_step": 20.0,
    #         "threshold": 0.8,
    #     },
    # )
    # action_scale = CurrTerm(
    #     func=mdp.action_scale_decay_curriculum,
    #     params={
    #         "action_term_name": "JointPositionAction",
    #         "reward_term_name": "stand_success",
    #         "decay_step": 0.02,   # 每次减 0.02
    #         "min_scale": 0.25,    # 最终降到 0.25 停止
    #         "threshold": 0.8,
    #     },
    # )
    # lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)

@configclass
class G1AMPGetupFlatEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the getup flat environment."""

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
    getup_curriculum = True
    # 初始向上的拉力大小 (牛顿)，例如机器人的重力 mg * 0.5
    initial_assist_force = 200.0 
    # 初始动作缩放比例
    initial_action_scale = 4.0
    # 判定为“接近直立”的阈值 (Z轴投影，1.0为完全垂直，0.0为水平)
    upright_threshold = 0.8
    # 最小辅助力 (课程学习的终点)
    min_assist_force = 0.0
    min_action_scale = 1.0
    # 辅助力衰减步长 (每次衰减多少牛顿)
    force_decay_step = 20.0
    # 动作缩放衰减步长 (每次衰减多少比例)
    scale_decay_step = 0.05
    # 目标站立高度 (米)
    target_stand_height = target_height_phase3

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

        # update sensor update periods
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # 修改机器人初始状态，使其躺下开始
        self.scene.robot.init_state = ArticulationCfg.InitialStateCfg(
            # 1. 修改位置：降低高度 (Z轴)
            # 0.8m 是站立高度，0.25m 左右适合 G1 躺在地上（避免穿模）
            pos=(0.0, 0.0, 0.25), 

            # 2. 新增旋转：让机器人躺下
            # Isaac Lab 使用四元数 (w, x, y, z)
            # 仰卧 (Supine, 脸朝上): 绕 Y 轴旋转 90 度 -> (0.707, 0.0, 0.707, 0.0)
            # 俯卧 (Prone, 脸朝下): 绕 Y 轴旋转 -90 度 -> (0.707, 0.0, -0.707, 0.0)
            rot=(0.707, 0.0, 0.707, 0.0), 

            # 3. 修改关节：设为“松弛”或平直状态
            # 之前的 joint_pos 是为了站立设计的（有预弯曲），躺下时建议归零或设为自然伸直
            joint_pos={
                ".*": 0.0,  # 所有关节归零，模拟像木偶一样倒着
                # 如果有特定关节需要微调，可以在下面覆盖，例如：
                # ".*_knee_joint": 0.1, 
            },
            
            joint_vel={".*": 0.0},
        )

        # rewards
        # self.rewards.stand_success.weight = 2.0  # 原 1.0
        self.rewards.stand_height.weight = 1.5   # 原 1.5
        self.rewards.getup_orien_reward.weight = 3.0  # 原 1.5
        self.rewards.standup_undesired_contact.weight = -0.0  # 原 -0.5
        self.rewards.shank_orientation.weight = 6.0  # 原 6.0
        self.rewards.ground_parallel.weight = 1.5    # 原 1.5
        # self.rewards.faceup_orien_reward.weight = -1.0  # 原 -1.0
        # 1. 线速度追踪 (最重要，占 50%)
        self.rewards.track_lin_vel_xy.weight = 0.0  # 原 0.0
        # 2. 角速度追踪 (次重要，占 30%)
        self.rewards.track_ang_vel_z.weight = 0.0   # 原 0.0
        # 3. 辅助动作奖励 (占 20%)
        self.rewards.gait.weight = 0.0              # 原 0.0
        self.rewards.feet_clearance.weight = 0.0    # 原 0.0
        # self.rewards.feet_air_time.weight = 0.5      # 原 0.25
        # 4. 存活奖励 
        # 强迫 Agent 只有“动起来”并且“动得对”才有分，站着不动没分
        self.rewards.alive.weight = 0.1             # 原 0.0
        # 稳定性惩罚
        self.rewards.flat_orientation_l2.weight = -5.0  # 原 -0.0 (防止乱晃)
        self.rewards.base_height.weight = -0.0        # 原 -0.0 (防止蹲太低或跳太高)
        self.rewards.feet_slide.weight = -0.0           # 原 -0.0 (防止滑步，AMP 其实能自动学会这个)
        self.rewards.undesired_contacts.weight = -1.0   # 原 -0.0 (防止膝盖/手着地)
        # self.rewards.stand_still_penalty.weight = -1.0    # 原 -0.5 (防止站着乱动)
        # 能量与动作平滑惩罚 (保持微量)
        self.rewards.action_rate.weight = -0.07        # 原 -0.05
        self.rewards.joint_acc.weight = -3.0e-7         # 原 -2.5e-7 (加速度通常数值很大，权重需要给很小)
        self.rewards.joint_vel.weight = -0.003             # 原 -0.001 (AMP 已经约束了速度，通常不需要额外惩罚)
        self.rewards.energy.weight = -3e-5        # 原 -2e-5 (AMP 已经约束了能量，通常不需要额外惩罚)
        # 垂直速度惩罚 (防止跳跃)
        self.rewards.base_linear_velocity.weight = -0.0 # 原 -0.0 (惩罚 z 轴速度)
        self.rewards.base_angular_velocity.weight = -0.0  # 原 -0.0 (惩罚 xy 轴角速度)
        # 关节限制与偏差
        self.rewards.dof_pos_limits.weight = -7.0       # 原 -5.0
        self.rewards.joint_deviation_arms.weight = -0.2 # 原 -0.1
        self.rewards.joint_deviation_waists.weight = -2.0 # 原 -1.0
        self.rewards.joint_deviation_legs.weight = -2.0 # 原 -1.0


        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False

@configclass
class G1AMPGetupFlatPlayEnvCfg(G1AMPGetupFlatEnvCfg):
    getup_curriculum = False
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges