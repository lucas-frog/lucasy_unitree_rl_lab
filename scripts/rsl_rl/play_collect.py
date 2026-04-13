#!/usr/bin/env python3

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

"""Play a trained policy and collect SMP motion windows into an ``.npz`` dataset."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import time

from isaaclab.app import AppLauncher

import cli_args  # isort: skip


parser = argparse.ArgumentParser(description="Play an RSL-RL checkpoint and collect SMP policy windows.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--output",
    "--dump_smp_windows_output",
    dest="output",
    type=str,
    default=None,
    help="Output npz path for collected `smp_motion_window` policy windows.",
)
parser.add_argument(
    "--steps",
    "--dump_smp_windows_steps",
    dest="steps",
    type=int,
    default=None,
    help="Optional number of rollout steps to collect before exiting.",
)
parser.add_argument(
    "--obs_group",
    "--dump_smp_windows_group",
    dest="obs_group",
    type=str,
    default="smp_motion_window",
    help="Observation group name used for SMP rollout collection.",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
import unitree_rl_lab.tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, resolve_runner_class
from isaaclab_rl.rsl_rl.smp_diagnostics import build_window_collector_from_observation
from isaaclab_tasks.utils import get_checkpoint_path
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


def _resolve_checkpoint_path(agent_cfg: RslRlBaseRunnerCfg) -> str:
    """Resolve which checkpoint should be loaded for rollout collection."""
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from directory: {log_root_path}")

    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            raise RuntimeError("A pre-trained checkpoint is currently unavailable for this task.")
        return resume_path

    if args_cli.checkpoint:
        return retrieve_file_path(args_cli.checkpoint)

    return get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)


def _default_output_path(resume_path: str) -> str:
    """Construct the default output path for collected SMP windows."""
    log_dir = os.path.dirname(resume_path)
    return os.path.join(log_dir, "play_collect", "smp_policy_windows.npz")


def main():
    """Play with an RSL-RL agent and collect SMP motion windows."""
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlBaseRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    env_cfg.seed = agent_cfg.seed
    env_cfg.log_dir = None

    resume_path = _resolve_checkpoint_path(agent_cfg)
    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner_class = resolve_runner_class(agent_cfg)
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner.load(resume_path)

    if not hasattr(agent_cfg, "smp_prior"):
        raise ValueError("`play_collect.py` requires an agent configuration with `smp_prior.window_size`.")
    if args_cli.steps is not None and args_cli.steps <= 0:
        raise ValueError(f"`--steps` must be positive, got {args_cli.steps}.")

    policy = runner.get_inference_policy(device=env.unwrapped.device)
    output_path = args_cli.output or _default_output_path(resume_path)
    print(f"[INFO] Collecting observation group: {args_cli.obs_group}")
    if args_cli.steps is None:
        print("[INFO] Collecting until the simulator stops.")
    else:
        print(f"[INFO] Target rollout steps: {args_cli.steps}")
    print(f"[INFO] Output path: {output_path}")

    collector = None
    steps_collected = 0
    dt = env.unwrapped.step_dt
    obs = env.get_observations()

    try:
        while simulation_app.is_running():
            start_time = time.time()
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)

            if collector is None:
                collector = build_window_collector_from_observation(
                    obs,
                    obs_group=args_cli.obs_group,
                    window_size=int(agent_cfg.smp_prior.window_size),
                )
            collector.add(obs)
            steps_collected += 1

            if args_cli.steps is not None and steps_collected >= args_cli.steps:
                break

            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        if collector is not None and collector.num_steps_recorded > 0:
            saved_path = collector.save(output_path)
            print(f"[INFO] Saved SMP policy windows to: {saved_path}")
            print(f"[INFO] Recorded rollout steps: {collector.num_steps_recorded}")
        else:
            print("[WARN] No SMP windows were collected.")
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
