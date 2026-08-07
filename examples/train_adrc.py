"""Train a single ADRC-Lagrangian agent on a single environment.

Example:
    python examples/train_adrc.py --algo CPPOADRC --env-id SafetyPointGoal1-v0 --total-steps 400000
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description='Train a single ADRC-Lagrangian agent.')
    parser.add_argument('--algo', default='CPPOADRC', help='Algorithm name (e.g. CPPOADRC, TRPOADRC, DDPGADRC, TD3ADRC).')
    parser.add_argument('--env-id', default='SafetyPointGoal1-v0', help='Safety Gymnasium environment id.')
    parser.add_argument('--total-steps', type=int, default=400_000, help='Total training steps.')
    parser.add_argument('--parallel', type=int, default=1, help='Number of parallel environments.')
    parser.add_argument('--device', default='cpu', help='Device, e.g. cpu, cuda:0.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed.')
    args = parser.parse_args()

    cmd = [
        'omnisafe',
        'train',
        '--algo', args.algo,
        '--env-id', args.env_id,
        '--total-steps', str(args.total_steps),
        '--parallel', str(args.parallel),
        '--device', args.device,
        '--seed', str(args.seed),
    ]
    print(f'Running: {" ".join(cmd)}')
    sys.exit(subprocess.call(cmd))


if __name__ == '__main__':
    main()
