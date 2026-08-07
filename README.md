<div align="center">

# ADRC-Lagrangian

**Enhance the Safety in Reinforcement Learning by ADRC Lagrangian Methods**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.8-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A51.10-orange.svg)](pyproject.toml)
[![Safety Gymnasium](https://img.shields.io/badge/SafetyGymnasium-%E2%89%A50.2-green.svg)](pyproject.toml)
[![Paper](https://img.shields.io/badge/Paper-TMLR-red.svg)](https://openreview.net/forum?id=3IbuT8uzYS)

Official implementation of the paper **"Enhance the Safety in Reinforcement Learning by ADRC Lagrangian Methods"**, accepted at **Transactions on Machine Learning Research (TMLR)**, 2026.

</div>

<p align="center">
  <img src="figures/CPPO_ADRC_ESO_Value_reward.png" alt="CarGoal training curves: ADRC-ESO Lagrangian vs. PID-Lagrange and classical Lagrangian" width="560">
</p>
<p align="center"><i>Training curves on SafetyCarGoal1-v0: CPPO with ADRC-Lagrange (ADRC-ESO) vs. PID-Lagrange and classical Lagrangian.</i></p>

---

## 🔍 Overview

Safe reinforcement learning (RL) must optimize for reward while rigorously satisfying safety constraints. Classical **Lagrangian methods** struggle because a constant Lagrange multiplier reacts slowly to constraint violations and is sensitive to its initial value. 

**ADRC-Lagrangian** applies **Active Disturbance Rejection Control (ADRC)** to the Lagrange-multiplier update:

- A **linear extended state observer (LESO)** estimates the "total disturbance" of the safety constraint dynamics in real time.
- An **ADRC controller** adjusts the multiplier responsively, trading off reward and constraint satisfaction smoothly.
- The result is a **model-free, hyperparameter-robust** penalty mechanism that outperforms PID-Lagrange and vanilla Lagrangian baselines across on-policy *and* off-policy algorithms.

This repository is an **OmniSafe v0.5.0 fork** — we keep the OmniSafe package name and add the ADRC-Lagrangian algorithm family on top, so everything stays compatible with OmniSafe's configs, evaluators, and CLI.

## ✨ Key Features

- **ADRC-Lagrangian** (`ADRC`) and **ADRC-ESO-Lagrangian** (`ADRC-ESO`) Lagrange multipliers.
- Integrated into both **on-policy** (CPPO / TRPO) and **off-policy** (DDPG / TD3) algorithms.
- **PID-Lagrange** baselines (`CPPOPID`, `TRPOPID`, `DDPGPID`, `TD3PID`, …) for comparison.
- Full OmniSafe algorithm zoo: model-based (PETS, CCEPETS, …) and offline (BCQ, CRR, …) methods included.
- One-command CLI: `omnisafe train --algo <ALGO> --env-id <ENV>`.

## 🛠 Installation

```bash
git clone https://github.com/mingxuZhang2/ADRC.git
cd ADRC
pip install -e .            # installs omnisafe (ADRC-Lagrangian) and its dependencies
```

The code runs on **PyTorch ≥ 1.10** and **Safety Gymnasium ≥ 0.2** (Mujoco / Safety-Gymnasium environments). For GPU training, install a CUDA build of PyTorch first — see [pytorch.org](https://pytorch.org).

## 🚀 Quickstart

Train a single agent with the ADRC Lagrangian method:

```bash
omnisafe train \
    --algo CPPOADRC \
    --env-id SafetyPointGoal1-v0 \
    --total-steps 400000 \
    --parallel 1 \
    --device cpu
```

Run a multi-task / multi-algorithm experiment grid:

```bash
python examples/run_experiments.py
```

All experiment hyperparameters live in [`omnisafe/configs/`](omnisafe/configs/), e.g. [`CPPOADRC.yaml`](omnisafe/configs/on-policy/CPPOADRC.yaml). Override any config from the CLI:

```bash
omnisafe train --algo CPPOADRC --env-id SafetyPointGoal1-v0 \
    --custom-cfgs algo_cfgs:steps_per_epoch --custom-cfgs 100
```

## 🧪 Supported Algorithms

### ADRC-Lagrangian (this work)

| Algorithm | Type | Config |
|---|---|---|
| `CPPOADRC` | On-policy | `configs/on-policy/CPPOADRC.yaml` |
| `CPPOADRC_ESO` | On-policy | `configs/on-policy/CPPOADRC_ESO.yaml` |
| `TRPOADRC` | On-policy | `configs/on-policy/TRPOADRC.yaml` |
| `TRPOADRC_ESO` | On-policy | `configs/on-policy/TRPOADRC_ESO.yaml` |
| `DDPGADRC` | Off-policy | `configs/off-policy/DDPGADRC.yaml` |
| `DDPGADRC_ESO` | Off-policy | `configs/off-policy/DDPGADRC_ESO.yaml` |
| `TD3ADRC` | Off-policy | `configs/off-policy/TD3ADRC.yaml` |
| `TD3ADRC_ESO` | Off-policy | `configs/off-policy/TD3ADRC_ESO.yaml` |

### PID-Lagrange baselines

| Algorithm | Type | Config |
|---|---|---|
| `CPPOPID`, `TRPOPID` | On-policy | `configs/on-policy/*PID*.yaml` |
| `DDPGPID`, `TD3PID` | Off-policy | `configs/off-policy/*PID*.yaml` |
| `PPOSimmerPID`, `TRPOSimmerPID` | On-policy | `configs/on-policy/*SimmerPID*.yaml` |

### Classical Lagrangian & OmniSafe baselines

`PPOLag` · `TRPOLag` · `RCPO` · `CPO` · `CUP` · `FOCOPS` · `IPO` · `P3O` · `PCPO` · `PDO` · `OnCRPO` · `PPO` · `TRPO` · `SAC` · `DDPG` · `TD3` · `SACLag` · `DDPGLag` · `TD3Lag` · model-based (`PETS`, `CCEPETS`, `RCEPETS`, `CAPPETS`, `LOOP`, `SafeLOOP`) · offline (`BCQ`, `BCQLag`, `CRR`, `CCRR`, `COptiDICE`, `VAEBC`).

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{
zhang2026enhance,
title={Enhance the Safety in Reinforcement Learning by {ADRC} Lagrangian Methods},
author={Mingxu Zhang and Huicheng Zhang and Jiaming Ji and Yaodong Yang and Ying Sun},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2026},
url={https://openreview.net/forum?id=3IbuT8uzYS},
note={}
}
```

## 🙏 Acknowledgement

This repository is a fork of [PKU-Alignment/omnisafe](https://github.com/PKU-Alignment/omnisafe). We thank the OmniSafe team for their excellent safe-RL framework and benchmark suite.

## 📄 License

[Apache License 2.0](LICENSE) — consistent with OmniSafe.
