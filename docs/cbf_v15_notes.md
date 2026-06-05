# CBF v1.5 Notes

CBF v1.5 adds an optional omega-bias term to the center-point CBF objective.

The safety constraint is unchanged from v1. The QP still enforces the same stop-capable center CBF condition, but the objective now tracks a biased yaw-rate target:

```text
omega_desired = omega_nominal + omega_bias
```

The bias points away from nearby obstacles in the vehicle body frame:

- obstacle on the left side: prefer negative yaw rate
- obstacle on the right side: prefer positive yaw rate
- obstacle directly ahead: pick a deterministic side

This is intentionally not a hard safety constraint. It is only a steering preference inside the QP objective, so the CBF constraint remains the safety mechanism.

Current lane-change static obstacle result:

- `MPC+CBF v1`: RMSE about `3.860 m`, min safety clearance about `0.056 m`, zero collisions.
- `MPC+CBF v1.5`: RMSE about `3.844 m`, min safety clearance about `0.063 m`, zero collisions.

The improvement is small, which is expected: center-point CBF safety is still dominated by slowing/stopping. The main value of v1.5 is that it proves steering preferences can be added cleanly inside the QP objective before moving to a true lookahead CBF.
