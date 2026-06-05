# Learning Follow-Up Plan

This batch runs two learning experiments after the Mixed120k alpha sweep and failure-seed analysis.

## Experiments

| Experiment | Script | Default Output Model | Purpose |
| --- | --- | --- | --- |
| CBF-burden fine-tune | `experiments/train_cbf_burden_mixed_finetune_50k.py` | `results/models/residual_sac_cbf_burden_ft_mixed120k_50k.zip` | Make the residual policy explicitly reduce CBF activity, intervention, stop behavior, and safety violations. |
| 14A fine-tune | `experiments/train_mixed120k_finetune_14a_30k.py` | `results/models/residual_sac_mixed120k_ft_14a_30k.zip` | Test whether Mixed120k can recover single-hazard performance without fully losing 14C behavior. |
| Top-2 obstacle scratch | `experiments/train_top2_mixed_curriculum_scratch_80k.py` | `results/models/residual_sac_top2_mixed_scratch_80k.zip` | Test whether observing two nearest obstacles improves 14C concurrent-hazard behavior. |

## Runner

Run all three training jobs plus 20-seed 14A/14C evaluation:

```powershell
.\experiments\run_overnight_learning_followups.cmd
```

Dry-run the command sequence:

```powershell
.\experiments\run_overnight_learning_followups.cmd -DryRun
```

Skip evaluation if only the models are needed:

```powershell
.\experiments\run_overnight_learning_followups.cmd -SkipEvaluation
```

Skip the Top-2 observation experiment if time is limited:

```powershell
.\experiments\run_overnight_learning_followups.cmd -SkipTop2
```

## Expected Artifacts

- `results/models/residual_sac_cbf_burden_ft_mixed120k_50k.zip`
- `results/models/residual_sac_mixed120k_ft_14a_30k.zip`
- `results/models/residual_sac_top2_mixed_scratch_80k.zip`
- `results/tables/learning_followups_comparison.csv`
- `docs/learning_followups_comparison.md`

## Interpretation

- CBF-burden fine-tune is successful if it reduces CBF active rate and stop count while keeping collision count at or below the Mixed120k baseline.
- 14A fine-tune is successful if it improves 14A RMSE/stops without significantly worsening 14C collision frequency.
- Top-2 obstacle scratch is successful if it improves 14C unsafe/collision statistics or reduces collision severity relative to nearest-obstacle Mixed120k.
- If none works, the strongest next step is CBF formulation or obstacle-aware MPC rather than more residual-policy tuning.
