# CBF v4: Lookahead Dynamic Obstacle

This experiment extends the lookahead CBF from static obstacles to a moving
crossing obstacle. The CBF filter uses the obstacle position and velocity in the
linearized discrete-time constraint.

## Configuration

- Filter: lookahead CBF
- Config: `configs/cbf_lookahead_dynamic.yaml`
- Scenario: lane-change with one circular obstacle
- Initial obstacle position: `(8.0, 2.0)`
- Obstacle velocity: `(0.0, -0.20) m/s`
- The obstacle crosses near `(8.0, 0.0)` around `t = 10 s`

## CBF Update

The static lookahead constraint uses the lookahead point
`p_L = p + d[cos(theta), sin(theta)]`.

For a moving obstacle, the relative dynamics include obstacle velocity:

```text
relative_dot = p_L_dot - p_obs_dot
```

The implemented first-order discrete-time CBF condition is:

```text
2 dt (p_L - p_obs)^T (p_L_dot - v_obs) + gamma h(p_L, p_obs) + slack >= 0
```

This keeps the QP convex because the constraint is still linear in the control
input `[v, omega]`.

## Latest Result

Command:

```powershell
py experiments/run_mpc_cbf.py --trajectory lane_change --mode both --cbf-config configs\cbf_lookahead_dynamic.yaml
```

Summary:

| Controller | RMSE | Safety violations | Collisions | CBF active | Stop count |
| --- | ---: | ---: | ---: | ---: | ---: |
| MPC-only | 0.056 m | 28 | 20 | 0.0% | 0 |
| MPC + dynamic lookahead CBF | 0.236 m | 0 | 0 | 7.8% | 0 |

The dynamic CBF preserves safety without stopping. This is a cleaner result than
late detection: dynamic obstacle prediction gives enough preview for smooth
avoidance, while late detection forces a conservative stop.
