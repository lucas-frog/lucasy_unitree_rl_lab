# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Re-export deploy.yaml for an existing run without training."""

import argparse
import os
import pickle

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Re-export deploy.yaml from an existing run directory.")
parser.add_argument("--task", type=str, required=True, help="Gym task name used by the run.")
parser.add_argument("--run_dir", type=str, required=True, help="Absolute or relative path to the run directory.")
parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
    help="Override environment count for export speed. Set to 1 by default.",
)
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg


def main():
    run_dir = os.path.abspath(args_cli.run_dir)
    env_pkl_path = os.path.join(run_dir, "params", "env.pkl")

    if not os.path.exists(env_pkl_path):
        raise FileNotFoundError(f"env.pkl not found: {env_pkl_path}")

    with open(env_pkl_path, "rb") as f:
        env_cfg = pickle.load(f)

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if getattr(args_cli, "device", None) is not None:
        env_cfg.sim.device = args_cli.device

    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode=None,
    )

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # export_deploy_cfg writes to <run_dir>/params/deploy.yaml
    export_deploy_cfg(env.unwrapped, run_dir)
    print(f"[INFO] Re-exported deploy config: {os.path.join(run_dir, 'params', 'deploy.yaml')}")

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
