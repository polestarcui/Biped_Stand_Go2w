# robot_lab

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![Windows platform](https://img.shields.io/badge/platform-windows--64-orange.svg)](https://www.microsoft.com/en-us/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

## Overview

Topsun wheeled robot training in **robot_lab**.

Branch of XJTU development, mainly implementing MoE-CTS algo and configs of general locomotion skill training.

The table below lists all available environments:

| Category   | Robot Model         | Environment Name (ID)                                      | Screenshot |
|------------|---------------------|------------------------------------------------------------|------------|
| **Wheeled** | [Unitree Go2W](https://www.unitree.com/go2-w) | RobotLab-Isaac-Velocity-Rough-Unitree-Go2W-v0 | <img src="./docs/imgs/unitree_go2w.png" alt="unitree_go2w" width="75"> |
|              | [TopSun 250] | Topsun-xjtu-v0 | <img src="./docs/imgs/Topsun-250.png" alt="topsun-250" width="75"> |

## Installation Guide

### 1. Base Installation
Complete the initial setup by following the instructions on the **main** branch or [robot_lab](https://github.com/fan-ziqi/robot_lab/tree/main).

After installation, your environment should satisfies:

```bash
isaacsim <= 5.1.0.0   # tested on 5.1.0.0
isaaclab <= 0.53.1    # tested on 0.53.1
isaaclab-rl <= 0.4.7  # tested on 0.4.7
robot_lab <= 2.3.0 # tested on 2.3.0
```

Higher version may cause conflicts with our customized `rsl_rl==3.3.0`.

### 2. Modified Library Setup
This branch uses a customized version of `rsl_rl`. To install it, run the following commands in your terminal:

```bash
# Navigate to the library path
cd source/rsl_rl

# Install in editable mode
pip install -e .
```

## Train and Play

You can use the following commands to run:

```bash
# Train
python scripts/reinforcement_learning/rsl_rl/train.py --task=Topsun-xjtu-v0 --headless

# Play
python scripts/reinforcement_learning/rsl_rl/play.py --task=Topsun-xjtu-v0
```

## Other

For more details on the training and evaluation process, please refer to the [robot_lab](https://github.com/fan-ziqi/robot_lab/tree/main).
