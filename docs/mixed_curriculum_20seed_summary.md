# Mixed Curriculum 20-Seed Evaluation Summary

This evaluation expands the mixed-curriculum scratch policy from the initial 5-seed check to 20 hazard-conditioned seeds. The result is more conservative than the early 5-seed result: mixed curriculum improves the two-dynamic-obstacle case, but it does not dominate the original hazard-scratch policy on the single-dynamic-obstacle case.

## Compared Policies

- `Scratch50k`: hazard-conditioned scratch policy from the alpha sweep, evaluated at `alpha = 0.20`.
- `Mixed60k`: mixed-curriculum scratch policy trained with both single-dynamic and two-dynamic hazard scenarios, evaluated at `alpha = 0.20`.

## 20-Seed Summary

| Scenario | Policy | RMSE | Unsafe Seeds | Collision Seeds | Total Collisions | CBF Active | Mean Stops | Worst Collision Clearance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14A single dynamic | Scratch50k | 0.388 +/- 0.619 | 0/20 | 0/20 | 0 | 9.9% | 8.1 | 0.203 |
| 14A single dynamic | Mixed60k | 0.844 +/- 1.211 | 3/20 | 0/20 | 0 | 16.4% | 35.9 | 0.195 |
| 14C two dynamic | Scratch50k | 0.504 +/- 0.426 | 2/20 | 2/20 | 21 | 17.8% | 10.1 | -0.302 |
| 14C two dynamic | Mixed60k | 0.465 +/- 0.303 | 1/20 | 1/20 | 4 | 17.7% | 8.1 | -0.023 |

## Interpretation

- The 5-seed mixed-curriculum result was optimistic for 14A. With 20 seeds, Mixed60k has more stop-mode outliers than Scratch50k in the single-dynamic setting.
- Mixed60k improves the harder 14C setting: lower mean RMSE, fewer unsafe seeds, fewer collision seeds, and much smaller collision severity than Scratch50k.
- The clean report claim should be a trade-off, not a universal win: mixed curriculum improves multi-hazard robustness but slightly sacrifices single-hazard consistency.

## Report Use

Use this result to support a curriculum/generalization discussion:

> Training on a mixed hazard curriculum improves robustness to concurrent dynamic obstacles, reducing collision frequency and severity in the two-obstacle case. However, the broader curriculum introduces stop-mode outliers in the simpler single-obstacle case, showing a safety-performance trade-off rather than uniform improvement.

Primary source tables:

- `results/tables/hazard_eval_mixed_scratch_20seed_summary.csv`
- `results/tables/multi_dynamic_eval_mixed_scratch_20seed_summary.csv`
- `results/tables/alpha_sweep_scratch50k_summary.csv`
