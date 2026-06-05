# CBF v1 Notes

Current CBF setup:

- Center-point circular obstacle CBF.
- Static known obstacle from `configs/cbf.yaml`.
- QP runs in unicycle control space `[v, omega]`.
- Safety filter allows `v_min = 0.0`, so it can stop even though MPC tracking uses `v_min = 0.3`.
- No reverse behavior.
- Slack is included with a high penalty for numerical robustness.

The implemented constraint is a linearized discrete-time CBF, equivalent to a first-order Euler approximation of the continuous-time CBF condition:

```text
h_dot * dt + gamma * h + slack >= 0
```

For center-point dynamics, this stays linear in `v`, which keeps the CBF layer as a convex QP.
The exact one-step discrete expression would also include a small `v² dt²` term; this v1 filter intentionally omits that term to keep the QP linear and easy to debug.

The CBF uses an extra buffer radius for the constraint (`cbf_margin`) and reports safety violations against the desired safety margin (`safety_margin`). This compensates for MuSHR actuator lag and dynamics that are not present in the simple center-point CBF model.

Current lane-change obstacle result:

- `MPC-only`: collides with the obstacle.
- `MPC+CBF`: zero safety violations and zero collisions, but higher tracking RMSE because the car stops conservatively.

This is the intended v1 behavior: reliable stop-capable safety before adding steering-aware lookahead CBF.
