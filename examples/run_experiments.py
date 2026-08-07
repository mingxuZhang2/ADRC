"""Run a grid of ADRC-Lagrangian experiments (one task per GPU, via nohup).

Edit ``ALGOS`` and ``ENV_IDS`` below to launch your experiment grid.

Example:
    python examples/run_experiments.py
"""

from __future__ import annotations

import os
import subprocess

# Algorithms to run (must be registered, see omnisafe/algorithms/registry.py).
# e.g. ["CPPOADRC", "CPPOADRC_ESO", "TRPOADRC", "TRPOADRC_ESO", "CPPOPID", "TRPOPID"]
ALGOS = ['CPPOADRC', 'CPPOPID', 'PPOLag']

# Environments to run.
# e.g. ["SafetyPointGoal1-v0", "SafetyCarGoal1-v0", "SafetyPointCircle1-v0", "SafetyCarCircle1-v0"]
ENV_IDS = ['SafetyPointGoal1-v0']

# Base command template.
BASE_COMMAND = (
    'omnisafe train --algo {algo} --env-id {env_id} --parallel 1 '
    '--total-steps 400000 --device {device} '
    '--custom-cfgs logger_cfgs:use_wandb --custom-cfgs True '
    '--custom-cfgs algo_cfgs:steps_per_epoch --custom-cfgs 100'
)

LOG_DIR = 'log'


def main() -> None:
    os.makedirs(LOG_DIR, exist_ok=True)

    tasks: list[str] = []
    output_files: list[str] = []

    for algo in ALGOS:
        for env_id in ENV_IDS:
            tasks.append(BASE_COMMAND.format(algo=algo, env_id=env_id, device='{device}'))
            output_files.append(f'{LOG_DIR}/{algo}_{env_id}.out')

    if not tasks:
        print('No tasks. Check ALGOS / ENV_IDS.')
        return

    cnt = 0
    for task, output_file in zip(tasks, output_files):
        device_id = cnt % 8  # cycle through GPUs 0-7
        cnt += 1
        task_with_device = task.format(device=f'cuda:{device_id}')
        command = f'nohup {task_with_device} > {output_file} 2>&1 &'
        subprocess.run(command, shell=True, check=True)
        print(f'Started: {task_with_device} -> {output_file}')

    print(f'Launched {len(tasks)} task(s). Logs in {LOG_DIR}/.')


if __name__ == '__main__':
    main()
