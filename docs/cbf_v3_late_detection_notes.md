# CBF v3: Lookahead Late-Detection Obstacle

This experiment keeps the physical obstacle in the MuJoCo scene but hides it from
the CBF filter until the vehicle center is within a configured detection range.

## Configuration

- Filter: lookahead CBF
- Config: `configs/cbf_lookahead_late_detection.yaml`
- Scenario: lane-change with one circular obstacle at `(8.0, 0.0)`
- Detection range: `1.60 m`
- No reverse command: `v_min = 0.0`

## Interpretation

The obstacle is unknown to the controller until late in the approach. Once it is
detected, the CBF QP has much less preview than the known-obstacle case, so it
uses a conservative stop/turn response instead of a smooth early avoidance.

This is useful as an intermediate result:

- MPC-only tracks well but collides because it never accounts for the obstacle.
- Lookahead CBF with known obstacle avoids smoothly with low RMSE.
- Lookahead CBF with late detection remains safe but becomes conservative and
  loses tracking performance.
- Residual RL can later be motivated as a policy that reduces stop count and
  improves recovery after detection while CBF remains the safety backstop.

## Latest Result

Command:

```powershell
py experiments/run_mpc_cbf.py --trajectory lane_change --mode both --cbf-config configs\cbf_lookahead_late_detection.yaml
```

Summary:

| Controller | RMSE | Safety violations | Collisions | First detection | Stop count |
| --- | ---: | ---: | ---: | ---: | ---: |
| MPC-only | 0.056 m | 31 | 23 | 8.35 s | 0 |
| MPC + late-detection lookahead CBF | 4.186 m | 0 | 0 | 8.35 s | 233 |

The result is intentionally conservative: the CBF preserves safety after late
detection, but tracking degrades because the vehicle stops instead of planning a
smooth preemptive avoidance.
