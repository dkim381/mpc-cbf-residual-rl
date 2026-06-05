# Overnight Training Variants

This runner trains three additional residual SAC variants and, by default, evaluates each on 14A single-dynamic and 14C two-dynamic hazard scenarios.

## Variants

| Variant | Script | Default Model |
| --- | --- | --- |
| 14C scratch | `experiments/train_14c_scratch_50k.py` | `results/models/residual_sac_14c_scratch_50k.zip` |
| 14C fine-tune | `experiments/train_14c_finetune_30k.py` | `results/models/residual_sac_14c_ft_from_hazard_scratch_30k.zip` |
| Mixed curriculum scratch | `experiments/train_mixed_curriculum_scratch_60k.py` | `results/models/residual_sac_mixed_curriculum_scratch_60k.zip` |

## Run

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File experiments\run_overnight_training_variants.ps1
```

## Useful Options

```powershell
# Print commands without running.
powershell -NoProfile -ExecutionPolicy Bypass -File experiments\run_overnight_training_variants.ps1 -DryRun

# Train only, skip evaluation.
powershell -NoProfile -ExecutionPolicy Bypass -File experiments\run_overnight_training_variants.ps1 -SkipEvaluation

# Use more evaluation seeds after training.
powershell -NoProfile -ExecutionPolicy Bypass -File experiments\run_overnight_training_variants.ps1 -EvaluationSeeds "11,13,17,19,23,29,31,37,41,43"
```

## Outputs

| Output | Path |
| --- | --- |
| Logs | `results/logs/rl/overnight_training_variants_*.log` |
| Models | `results/models/` |
| Evaluation tables | `results/tables/hazard_eval_*_summary.csv`, `results/tables/multi_dynamic_eval_*_summary.csv` |
| Combined table | `results/tables/training_variants_comparison.csv` |
| Combined notes | `docs/training_variants_comparison.md` |
