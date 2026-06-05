# Residual SAC Training

This step connects `ResidualMPCEnv` to Stable-Baselines3 SAC.

## Dependency Setup

The current default Python is compatible with the package resolver dry run for
Stable-Baselines3 and PyTorch. Install RL dependencies with:

```powershell
py -m pip install -r requirements.txt
```

Then check:

```powershell
py rl\train_residual_sac.py --check-deps
```

## Smoke Training

Use smoke mode before long training:

```powershell
py rl\train_residual_sac.py --smoke --run-name residual_sac_smoke
```

This only verifies that SAC, the residual env, MPC, CBF, and MuJoCo can run
together. It is not intended to learn a useful policy.

By default, training uses reset-time randomization from
`configs/residual_rl.yaml`. For deterministic debugging:

```powershell
py rl\train_residual_sac.py --smoke --disable-randomization
```

## Full Training

```powershell
py rl\train_residual_sac.py --run-name residual_sac_dynamic --total-timesteps 100000
```

The model is saved to:

```text
results/models/residual_sac_dynamic.zip
```

## Evaluation

Evaluate a trained policy:

```powershell
py rl\evaluate_residual_sac.py --model-path results\models\residual_sac_dynamic.zip
```

Evaluation is deterministic by default. To test randomized episodes:

```powershell
py rl\evaluate_residual_sac.py --model-path results\models\residual_sac_dynamic.zip --enable-randomization
```

Evaluate the zero-residual baseline through the same residual env:

```powershell
py rl\evaluate_residual_sac.py --zero-policy --output-path results\logs\zero_residual_eval_lane_change.csv
```
