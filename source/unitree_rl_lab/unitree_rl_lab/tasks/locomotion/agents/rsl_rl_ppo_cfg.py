# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, AMPDataCfg

from .config import g1_key_body_names, g1_root_name, g1_ee_names, g1_anchor_name


@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 100
    experiment_name = ""  # same as task name
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

@configclass
class G1AMPRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 200
    experiment_name = "g1_amp"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
    amp_data = AMPDataCfg(
        motion_files=[
            # "/home/lucas/isaac-sim/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/agents/datasetswalking1.npz"
            # "/home/lucas/isaac-sim/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/agents/walkcut.npz"
            # "/home/lucas/isaac-sim/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/agents/runcut.npz"
            "/home/lucas/whole_body_tracking/artifacts/amp_slow_walk:v0/motion.npz"
        ],
        body_names = g1_key_body_names,
        # root_name = g1_root_name[0],
        # ee_names = g1_ee_names,
        amp_obs_terms = [
            # "joint_pos", "joint_vel", "body_pos_b", "body_quat_b", "body_lin_vel_b", "body_ang_vel_b"
            "joint_pos", "joint_vel", "projected_gravity"
        ],
        anchor_name = g1_anchor_name,
        discriminator_lr = 1.0e-4,  # 5.0e-3
        num_learning_epochs=5,
        num_mini_batches=4
    )
    amp_discr_hidden_dims = [1024, 512]
    amp_reward_coef = 1.0
    amp_task_reward_lerp = 0.7


@configclass
class G1AMPGetupRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 200
    experiment_name = "g1_amp"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
    amp_data = AMPDataCfg(
        motion_files=[
            # "/home/lucas/isaac-sim/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/agents/datasetswalking1.npz"
            # "/home/lucas/isaac-sim/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/agents/walkcut.npz"
            # "/home/lucas/isaac-sim/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/agents/runcut.npz"
            "/home/lucas/whole_body_tracking/artifacts/amp_fall1:v0/motion.npz"
        ],
        body_names = g1_key_body_names,
        # root_name = g1_root_name[0],
        # ee_names = g1_ee_names,
        amp_obs_terms = [
            # "joint_pos", "joint_vel", "body_pos_b", "body_quat_b", "body_lin_vel_b", "body_ang_vel_b"
            "joint_pos", "joint_vel", "projected_gravity"
        ],
        anchor_name = g1_anchor_name,
        discriminator_lr = 1.0e-4,  # 5.0e-3
        num_learning_epochs=5,
        num_mini_batches=4
    )
    amp_discr_hidden_dims = [1024, 512]
    amp_reward_coef = 1.0
    amp_task_reward_lerp = 1.0

@configclass
class G1GetupRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 200
    experiment_name = "g1_getup"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
