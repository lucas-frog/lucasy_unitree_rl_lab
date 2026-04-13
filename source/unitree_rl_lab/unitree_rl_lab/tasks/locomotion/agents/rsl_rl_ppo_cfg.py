# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
  RslRlOnPolicyRunnerCfg,
  RslRlPpoActorCriticCfg,
  RslRlPpoAlgorithmCfg,
  AMPDataCfg,
  SMPRunnerCfg,
  SMPPriorCfg,
  SMPStyleCfg,
  SMPGSICfg,
)

from .config import (
    g1_anchor_name,
    g1_ee_names,
    g1_key_body_names,
    g1_root_name,
    g1_smp_feature_block_offsets,
    g1_smp_feature_dim,
    g1_smp_joint_axes,
    g1_smp_joint_names,
    g1_smp_mask_template_name,
    g1_smp_num_diffusion_steps,
    g1_smp_timesteps_k,
    g1_smp_window_size,
)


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
@configclass
class G1SMPRunnerCfg(SMPRunnerCfg):
    """G1 SMP locomotion runner 配置。"""

    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 500
    experiment_name = "g1_smp"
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
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
    smp_prior = SMPPriorCfg(
        checkpoint_path="/home/lucas/isaac-sim/IsaacLab/logs/smp_prior/g1/pretrain_407/model_latest.pt",
        feature_dim=g1_smp_feature_dim,
        window_size=g1_smp_window_size,
        num_diffusion_steps=g1_smp_num_diffusion_steps,
        timesteps_k=g1_smp_timesteps_k,
        reward_scale=1.0,
        style_cfg=SMPStyleCfg(
            mode="single_style",
            target_style_name="walk",
            guidance_scale=1.0,
            mask_name=g1_smp_mask_template_name,
            feature_block_offsets=g1_smp_feature_block_offsets,
            joint_name_order=g1_smp_joint_names,
            joint_axes=g1_smp_joint_axes,
            ee_name_order=g1_ee_names,
            key_body_name_order=g1_key_body_names,
        ),
    )
    smp_reward_coef = 4.0
    task_reward_coef = 0.6
    gsi_cfg = SMPGSICfg()  
