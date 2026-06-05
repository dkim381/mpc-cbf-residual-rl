# CBF v2 Lookahead Notes

CBF v2 uses a separate implementation in `controllers/lookahead_cbf_filter.py`.

Unlike the center-point CBF, the lookahead CBF applies the barrier function to:

```text
p_L = p + d [cos(theta), sin(theta)]
```

Using first-order lookahead-point dynamics gives:

```text
p_L_dot = v [cos(theta), sin(theta)] + d omega [-sin(theta), cos(theta)]
```

So the CBF condition is linear in both `v` and `omega`:

```text
2 (p_L - p_obs)^T p_L_dot dt + gamma h(p_L) + slack >= 0
```

This keeps the filter as a convex QP while allowing the safety layer to modify steering/yaw-rate, not just speed.

Current static lane-change obstacle result:

- `MPC-only`: collisions occur.
- `MPC+center CBF v1`: zero collisions, but RMSE about `3.86 m` because the car stops conservatively.
- `MPC+lookahead CBF v2`: zero collisions and zero safety violations, with RMSE about `0.258 m`.

The lookahead CBF still uses a CBF buffer (`cbf_margin`) larger than the reported safety margin to account for MuSHR actuator lag and the approximate unicycle CBF model.
