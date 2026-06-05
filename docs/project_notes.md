# Project Notes

## MVP Success Criteria

- `python experiments/run_mpc_only.py` runs without errors.
- A circle tracking plot is saved to `results/plots/mpc_circle_tracking.png`.
- A CSV log is saved to `results/logs/mpc_circle_tracking.csv`.
- The console reports RMSE, max error, mean error, and control effort.

## Next Phases

- Add configurable disturbance scenarios.
- Add a circular-obstacle CBF QP safety filter.
- Wrap the simulator in a Gymnasium-style environment.
- Add residual SAC using Stable-Baselines3.
