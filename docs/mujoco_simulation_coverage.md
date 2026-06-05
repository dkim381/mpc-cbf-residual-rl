# MuJoCo Simulation Coverage

All major experiments now have a MuJoCo execution path. Early pure-kinematic scripts remain useful for debugging, but the corresponding MuJoCo versions are listed here.

| Experiment family | Headless MuJoCo script | Live MuJoCo viewer |
| --- | --- | --- |
| MuSHR figure-8 sanity check | `experiments/run_mushr_figure8_direct.py` | `experiments/run_mujoco_visual_suite.ps1 -Preset figure8_direct` |
| MPC trajectory tracking | `experiments/run_mpc_mujoco.py` | `experiments/run_mujoco_visual_suite.ps1 -Preset mpc_lane_change` |
| MPC with disturbance | `experiments/run_mpc_mujoco.py --config configs/mujoco_disturbance.yaml` | `experiments/run_mpc_mujoco_live.py --tracking-config configs/mujoco_disturbance.yaml --trajectory lane_change --mode mpc_only` |
| CBF v1 center static | `experiments/run_mpc_cbf.py --cbf-config configs/cbf.yaml` | `experiments/run_mujoco_visual_suite.ps1 -Preset v1_center_static` |
| CBF v1.5 center bias | `experiments/run_mpc_cbf.py --cbf-config configs/cbf_omega_bias.yaml` | `experiments/run_mujoco_visual_suite.ps1 -Preset v15_center_bias` |
| CBF v2 lookahead static | `experiments/run_mpc_cbf.py --cbf-config configs/cbf_lookahead.yaml` | `experiments/run_mujoco_visual_suite.ps1 -Preset v2_lookahead_static` |
| CBF v3 late detection | `experiments/run_mpc_cbf.py --cbf-config configs/cbf_lookahead_late_detection.yaml` | `experiments/run_mujoco_visual_suite.ps1 -Preset v3_late_detection` |
| Dynamic hazard 14A | `experiments/run_hazard_eval_matrix.py --cbf-config configs/cbf_lookahead_dynamic.yaml` | `experiments/run_mujoco_visual_suite.ps1 -Preset 14a_mixed120k_alpha020` |
| Mixed static+dynamic 14B | `experiments/run_hazard_eval_matrix.py --cbf-config configs/cbf_lookahead_mixed_obstacles.yaml` | `experiments/run_mujoco_visual_suite.ps1 -Preset 14b_mixed120k` |
| Two dynamic hazards 14C | `experiments/run_hazard_eval_matrix.py --cbf-config configs/cbf_lookahead_multi_dynamic.yaml` | `experiments/run_mujoco_visual_suite.ps1 -Preset 14c_mixed120k_seed31` |
| Residual SAC policy variants | `experiments/run_hazard_eval_matrix.py --model-path <checkpoint>` | `experiments/run_residual_mujoco_live.py --policy <preset> --scenario <preset>` |
| Alpha sweep | `experiments/run_alpha_sweep.py` or `experiments/run_mixed120k_alpha_sweep.ps1` | `experiments/run_residual_mujoco_live.py --policy mixed120k --alpha <value>` |
| Disturbance + hazard eval | `experiments/run_disturbance_hazard_eval.py` | `experiments/run_residual_mujoco_live.py --scenario 14a --policy mixed120k --alpha 0.20` |
| Hazard speed sweep | `experiments/run_hazard_speed_sweep.py` | Use `experiments/run_residual_mujoco_live.py --cbf-config <generated speed-sweep config>` |
| Logged replay | Any CSV under `results/logs/` | `experiments/view_mujoco_replay.py --log <csv>` |

Useful live commands:

```powershell
py experiments\run_residual_mujoco_live.py --list-presets
.\experiments\run_mujoco_visual_suite.ps1 -Preset list
.\experiments\run_mujoco_visual_suite.ps1 -Preset 14a_mixed120k_alpha030
.\experiments\run_mujoco_visual_suite.ps1 -Preset 14c_mixed120k_seed31
.\experiments\run_mujoco_visual_suite.ps1 -Preset 14c_top2_seed31
```

Policy presets available in `experiments/run_residual_mujoco_live.py` include `pilot1k`, `sac10k`, `sac50k`, `sac100k`, `hazard_scratch50k`, `hazard_ft30k`, `14c_scratch50k`, `14c_ft30k`, `mixed60k`, `mixed120k`, `mixed_ft50k`, `cbf_burden`, `ft14a`, and `top2`.

Notes:

- `experiments/run_mpc_only.py` is intentionally pure kinematic; use `experiments/run_mpc_mujoco.py` or `experiments/run_mpc_mujoco_live.py` for the MuJoCo equivalent.
- `experiments/run_residual_mujoco_live.py` can run `mpc_only`, `mpc_cbf`, `residual_sac`, and `residual_sac_cbf` inside the same MuJoCo scene.
- Dynamic obstacle positions are seeded and frozen before launching the viewer, so the visual scene matches the controller's CBF filter for that episode.
