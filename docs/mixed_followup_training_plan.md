# Mixed Curriculum Follow-Up Training Plan

This overnight batch runs two targeted policies after the 20-seed mixed-curriculum result showed a trade-off: the mixed scratch policy improved 14C two-dynamic robustness but introduced stop-mode outliers in 14A.

## Experiments

| Experiment | Script | Default Output Model | Purpose |
| --- | --- | --- | --- |
| Scratch50k to mixed fine-tune 50k | `experiments/train_mixed_curriculum_finetune_50k.py` | `results/models/residual_sac_mixed_ft_from_hazard_scratch_50k.zip` | Preserve the strong 14A behavior from hazard scratch while adding 14C exposure. |
| Mixed curriculum scratch 120k | `experiments/train_mixed_curriculum_scratch_60k.py` | `results/models/residual_sac_mixed_curriculum_scratch_120k.zip` | Test whether the previous mixed scratch 60k result mainly needed more optimization time. |

## Overnight Runner

Run both training jobs plus 20-seed 14A/14C evaluation:

```powershell
.\experiments\run_overnight_mixed_followups.cmd
```

Dry-run the command sequence without training:

```powershell
.\experiments\run_overnight_mixed_followups.cmd -DryRun
```

Skip evaluation if only the models are needed:

```powershell
.\experiments\run_overnight_mixed_followups.cmd -SkipEvaluation
```

## Expected Morning Artifacts

- `results/models/residual_sac_mixed_ft_from_hazard_scratch_50k.zip`
- `results/models/residual_sac_mixed_curriculum_scratch_120k.zip`
- `results/tables/hazard_eval_mixed_ft_from_hazard_scratch_50k_summary.csv`
- `results/tables/multi_dynamic_eval_mixed_ft_from_hazard_scratch_50k_summary.csv`
- `results/tables/hazard_eval_mixed_curriculum_scratch_120k_summary.csv`
- `results/tables/multi_dynamic_eval_mixed_curriculum_scratch_120k_summary.csv`
- `docs/mixed_followup_training_comparison.md`

## Interpretation

- If fine-tune wins, the strongest story is that curriculum adaptation preserves the single-hazard policy while adding multi-hazard robustness.
- If scratch 120k wins, the mixed curriculum mainly needed more optimization time.
- If both remain weak, the next changes should be reward shaping or obstacle observation design rather than more training steps.
