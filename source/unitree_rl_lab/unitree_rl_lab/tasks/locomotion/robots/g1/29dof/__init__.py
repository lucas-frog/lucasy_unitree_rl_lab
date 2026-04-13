import gymnasium as gym

gym.register(
    id="Unitree-G1-29dof-Velocity",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_distillation_cfg:G1FlatDistillationRunnerCfg",
    },
)

gym.register(
    id="Isaac-AMP-Velocity-Flat-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.amp_flat_env_cfg:G1FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:G1AMPRunnerCfg",
        "play_env_cfg_entry_point": f"{__name__}.amp_flat_env_cfg:G1FlatPlayEnvCfg",
    },
)

gym.register(
    id="Isaac-AMP-Getup-Flat-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.amp_getup_flat_env_cfg:G1AMPGetupFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:G1AMPGetupRunnerCfg",
        "play_env_cfg_entry_point": f"{__name__}.amp_getup_flat_env_cfg:G1AMPGetupFlatPlayEnvCfg",
    },
)

gym.register(
    id="Isaac-Getup-Flat-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.getup_flat_env_cfg:G1GetupFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:G1GetupRunnerCfg",
        "play_env_cfg_entry_point": f"{__name__}.getup_flat_env_cfg:G1GetupFlatPlayEnvCfg",
    },
)

gym.register(
    id="Isaac-AMP-Moon-Flat-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.amp_flat_moon_env_cfg:G1FlatMoonEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:G1AMPRunnerCfg",
        "play_env_cfg_entry_point": f"{__name__}.amp_flat_moon_env_cfg:G1FlatMoonPlayEnvCfg",
        "rsl_rl_distillation_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_distillation_cfg:G1FlatDistillationRunnerCfg",
    },
)

gym.register(
    id="Isaac-SMP-Velocity-Flat-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.smp_flat_env_cfg:G1FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:G1SMPRunnerCfg",
        "play_env_cfg_entry_point": f"{__name__}.smp_flat_env_cfg:G1FlatPlayEnvCfg",
    },
)