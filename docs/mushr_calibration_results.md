# MuSHR Calibration Results

Run:

```powershell
py experiments/calibrate_mushr_dynamics.py
```

Current calibration outputs:

- Raw samples: `results/logs/mushr_calibration_samples.csv`
- Speed sweep summary: `results/tables/mushr_speed_sweep.csv`
- Steering sweep summary: `results/tables/mushr_steering_sweep.csv`
- Overall summary: `results/tables/mushr_calibration_summary.csv`
- Speed plot: `results/plots/mushr_speed_calibration.png`
- Steering plot: `results/plots/mushr_steering_calibration.png`

Observed behavior from the first sweep:

- Median speed gain is about `0.936`, so the MuSHR car moves roughly `6%` slower than the speed command.
- Median effective wheelbase is about `0.313 m`, slightly larger than the nominal `0.2965 m`.
- Median yaw-rate gain vs. the nominal bicycle model is about `0.948`.

Tuning implication:

- Keep the current adapter for the first disturbed/CBF baselines because MPC feedback already tracks well.
- If tracking degrades under sharper paths, try `speed_command_scale ≈ 1.07` and `wheelbase ≈ 0.313`.
- Figure-eight steering saturation is a useful stress case rather than an immediate bug.
