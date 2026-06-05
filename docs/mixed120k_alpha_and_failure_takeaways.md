# Mixed120k Alpha Sweep and Failure Analysis

This note summarizes two follow-up analyses for the mixed-curriculum scratch 120k policy:

1. residual authority alpha sweep on 14A/14C with 20 seeds, and
2. detailed failure analysis for the 14C collision seed.

## Alpha Sweep Takeaways

| Scenario | Best Practical Alpha | Why |
| --- | ---: | --- |
| 14A single dynamic | 0.30 | Lowest RMSE, lowest CBF active rate, lowest stop count, and no collision seeds. |
| 14C two dynamic | 0.20 | Best balance of RMSE, unsafe seeds, collision seeds, and collision severity. |

The alpha sweep shows that residual authority helps in both scenarios, but the best authority is not identical:

- In 14A, increasing alpha monotonically improves tracking and reduces stop-heavy CBF behavior.
- In 14C, alpha 0.20 is safer than alpha 0.30: alpha 0.30 has similar RMSE but doubles unsafe/collision seeds and increases collision severity.
- The report should keep alpha 0.20 as the conservative default for multi-hazard experiments, while mentioning alpha 0.30 as a single-hazard performance setting.

## Key Numbers

| Scenario | Alpha | RMSE | Unsafe Seeds | Collision Seeds | Collisions | CBF Active | Stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14A | 0.00 | 1.007 +/- 1.338 | 2/20 | 0/20 | 0 | 18.2% | 44.5 |
| 14A | 0.20 | 0.568 +/- 0.961 | 1/20 | 0/20 | 0 | 12.7% | 20.4 |
| 14A | 0.30 | 0.410 +/- 0.689 | 1/20 | 0/20 | 0 | 10.6% | 9.8 |
| 14C | 0.00 | 0.730 +/- 0.862 | 2/20 | 2/20 | 21 | 21.0% | 22.7 |
| 14C | 0.20 | 0.469 +/- 0.312 | 1/20 | 1/20 | 13 | 17.3% | 7.9 |
| 14C | 0.30 | 0.473 +/- 0.320 | 2/20 | 2/20 | 27 | 17.5% | 8.8 |

## Failure Seed Takeaway

The 14C failure seed is seed 31. This is an overlapping dynamic-hazard case where both MPC+CBF and Mixed120k+CBF collide:

- MPC+CBF: RMSE 2.214, 12 collision steps, 119 stop steps.
- Mixed120k+CBF: RMSE 1.630, 13 collision steps, 100 stop steps.

This means the failure is not simply caused by the residual policy. The residual policy improves tracking and reduces stop behavior, but the current nearest-obstacle residual observation plus lookahead CBF is still insufficient for every concurrent dynamic obstacle case.

## Report Claim

Use this wording:

> Residual SAC reduces CBF intervention and stop-heavy behavior, especially in single dynamic hazards. For two concurrent dynamic hazards, alpha tuning improves tracking and reduces stops, but rare overlapping-hazard failures remain. These failures motivate future work on multi-obstacle observations or stronger CBF/reward shaping.

Primary artifacts:

- `docs/alpha_sweep_mixed120k.md`
- `docs/mixed120k_failure_seed_analysis.md`
- `results/plots/alpha_sweep/alpha_sweep_mixed120k.png`
- `results/plots/failure_analysis/mixed120k_14c_seed_31_trajectory.png`
