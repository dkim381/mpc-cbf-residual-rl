# Residual MPC Environment

`envs/residual_mpc_env.py` provides the Gymnasium interface used before SAC
training.

## Control Pipeline

At each step, the environment computes:

```text
u_mpc = MPC(x, reference)
u_residual = residual_scale * residual_action_scale * a_rl
u_nominal = clip(u_mpc + u_residual)
u_safe = CBF(u_nominal)          # optional
u_ackermann = adapter(u_safe)
```

The SAC action is normalized:

```text
a_rl in [-1, 1]^2
```

With the current config:

```text
residual_scale = 0.2
residual_action_scale = [1.0, 1.2]
```

so the residual correction range is approximately:

```text
delta_v     in [-0.20, 0.20] m/s
delta_omega in [-0.24, 0.24] rad/s
```

## Observation

The observation vector has 14 entries:

```text
[
  body_x_error,
  body_y_error,
  yaw_error,
  speed_command,
  steering_command,
  mpc_v,
  mpc_omega,
  nearest_obstacle_body_x,
  nearest_obstacle_body_y,
  nearest_obstacle_distance,
  previous_residual_v,
  previous_residual_omega,
  previous_cbf_active,
  previous_cbf_intervention,
]
```

## Smoke Test

```powershell
py experiments\smoke_residual_mpc_env.py --steps 25
```

Zero-residual MPC+CBF check:

```powershell
py experiments\smoke_residual_mpc_env.py --steps 190 --zero-action --print-every 50
```

The smoke test confirms that random or zero residual actions flow through the
MPC, optional CBF, Ackermann adapter, and MuJoCo environment without requiring
SAC training yet.

## Reset-Time Randomization

`configs/residual_rl.yaml` enables training randomization by default:

- obstacle `x`, `y`
- dynamic obstacle `velocity_x`, `velocity_y`
- friction scale
- observation noise
- action noise

Disable it for deterministic debugging:

```powershell
py experiments\smoke_residual_mpc_env.py --disable-randomization
```
