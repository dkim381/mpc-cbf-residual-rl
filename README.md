# mpc-cbf-residual-rl

Robust and safe autonomous vehicle trajectory tracking with **MPC**, **Control Barrier Functions**, and **residual reinforcement learning** in MuJoCo.

The project uses MPC as a structured nominal controller, learns a small SAC residual correction on top of the MPC action, and keeps a CBF safety filter as the final collision-avoidance layer:

```text
reference trajectory → MPC → residual SAC → CBF filter → MuJoCo vehicle
```

## Project Goal

Model predictive control is interpretable and reliable when the model is accurate, but it can become conservative near obstacles or under mismatch. Reinforcement learning can adapt from simulation, but it is difficult to trust as the only safety mechanism. This project combines them so that:

- MPC tracks circle, figure-eight, and lane-change trajectories.
- Residual SAC learns small corrections instead of replacing MPC.
- CBF minimally modifies the command to satisfy obstacle safety constraints.
- Evaluation covers static obstacles, late detection, dynamic hazards, mixed obstacles, and disturbance settings.

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

MuJoCo vehicle assets are based on the MuSHR MuJoCo model and are stored under `envs/mujoco_assets/mushr`.

## Quick Checks

```powershell
py experiments/run_mpc_only.py
py experiments/run_mpc_mujoco.py --trajectory lane_change
py experiments/run_mpc_cbf.py --cbf-config configs/cbf_lookahead_dynamic.yaml
```

For live MuJoCo visualization:

```powershell
py experiments/run_mpc_mujoco_live.py
py experiments/run_residual_mujoco_live.py
```

## Repository Layout

```text
analysis/       Plotting, summarization, poster/pitch utilities
configs/        MPC, MuJoCo, CBF, disturbance, and RL experiment configs
controllers/    MPC, CBF filters, nominal models, Ackermann adapter
docs/           Experiment notes and final poster PDF
envs/           MuJoCo/Gymnasium environments and MuSHR vehicle assets
experiments/    Runnable MPC, CBF, disturbance, RL, and evaluation scripts
rl/             Residual SAC training and evaluation entry points
trajectories/   Reference trajectory generation utilities
results/        Local generated logs/plots/tables/models, mostly gitignored
```

## Notes for GitHub

Large generated artifacts such as training logs, saved SAC models, tensorboard outputs, and intermediate poster builds are intentionally ignored. The final poster PDF is kept in `docs/poster/poster_kim_donguk.pdf`.
