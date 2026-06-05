from __future__ import annotations

import argparse
import copy
import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compute_metrics import compute_tracking_metrics_from_records
from analysis.logger import save_records_csv
from envs.mushr_mujoco_direct import DEFAULT_MODEL_PATH
from envs.residual_mpc_env import ResidualMPCEnv
from experiments.run_mpc_mujoco import TRAJECTORY_CHOICES, load_yaml
from experiments.run_mpc_mujoco_live import _sleep_to_realtime, _sync_dynamic_obstacles
from experiments.view_mujoco_replay import _obstacle_geoms, _reference_geoms


METHODS = ("mpc_only", "mpc_cbf", "residual_sac", "residual_sac_cbf")
SCENARIO_PRESETS = {
    "v1_center_static": PROJECT_ROOT / "configs" / "cbf.yaml",
    "v15_center_bias": PROJECT_ROOT / "configs" / "cbf_omega_bias.yaml",
    "v2_lookahead_static": PROJECT_ROOT / "configs" / "cbf_lookahead.yaml",
    "v3_late_detection": PROJECT_ROOT / "configs" / "cbf_lookahead_late_detection.yaml",
    "14a": PROJECT_ROOT / "configs" / "cbf_lookahead_dynamic.yaml",
    "14a_dynamic": PROJECT_ROOT / "configs" / "cbf_lookahead_dynamic.yaml",
    "14b": PROJECT_ROOT / "configs" / "cbf_lookahead_mixed_obstacles.yaml",
    "14b_mixed": PROJECT_ROOT / "configs" / "cbf_lookahead_mixed_obstacles.yaml",
    "14c": PROJECT_ROOT / "configs" / "cbf_lookahead_multi_dynamic.yaml",
    "14c_multi_dynamic": PROJECT_ROOT / "configs" / "cbf_lookahead_multi_dynamic.yaml",
}
POLICY_PRESETS = {
    "pilot1k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_pilot_1k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "sac10k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_10k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "sac50k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_50k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "sac100k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_100k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "mixed120k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_mixed_curriculum_scratch_120k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "mixed60k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_mixed_curriculum_scratch_60k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "mixed_ft50k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_mixed_ft_from_hazard_scratch_50k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "scratch50k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_hazard_scratch_50k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "hazard_scratch50k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_hazard_scratch_50k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "hazard_ft30k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_hazard_ft_30k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "14c_scratch50k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_14c_scratch_50k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "14c_ft30k": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_14c_ft_from_hazard_scratch_30k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "cbf_burden": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_cbf_burden_ft_mixed120k_50k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "ft14a": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_mixed120k_ft_14a_30k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    ),
    "top2": (
        PROJECT_ROOT / "results" / "models" / "residual_sac_top2_mixed_scratch_80k.zip",
        PROJECT_ROOT / "configs" / "residual_rl_top2_hazard_eval.yaml",
    ),
}
TEMP_SCENE_PATH = DEFAULT_MODEL_PATH.with_name(f"residual_live_visual_tmp_{os.getpid()}.xml")
TEMP_CBF_PATH = DEFAULT_MODEL_PATH.with_name(f"residual_live_cbf_tmp_{os.getpid()}.yaml")


def run_live(args: argparse.Namespace) -> tuple[list[dict[str, Any]], Path]:
    tracking_config = load_yaml(args.tracking_config)
    mpc_config = load_yaml(args.mpc_config)
    model_path, residual_config_path = _resolve_policy_paths(args)
    residual_config = load_yaml(residual_config_path)
    cbf_config = load_yaml(_resolve_cbf_config(args))

    if args.alpha is not None:
        residual_config["residual_scale"] = float(args.alpha)

    tracking_config, residual_config, cbf_config, randomization_info = _prepare_episode_configs(
        tracking_config=tracking_config,
        residual_config=residual_config,
        cbf_config=cbf_config,
        trajectory_name=args.trajectory,
        seed=args.seed,
        enable_randomization=args.enable_randomization,
    )
    scene_path = _build_live_scene(
        cbf_config=cbf_config,
        tracking_config_path=args.tracking_config,
        trajectory_name=args.trajectory,
        reference_stride=max(1, args.reference_stride),
    )
    env = ResidualMPCEnv(
        tracking_config=tracking_config,
        mpc_config=mpc_config,
        residual_config=residual_config,
        cbf_config=cbf_config,
        trajectory_name=args.trajectory,
        apply_cbf=_method_uses_cbf(args.method),
        enable_randomization=False,
        terminate_on_collision=args.terminate_on_collision,
        model_path=scene_path,
    )
    model = None if _method_uses_zero_policy(args.method) else _load_model(model_path, env)

    records: list[dict[str, Any]] = []
    try:
        observation, reset_info = env.reset(seed=args.seed)
        print(_format_reset_summary(args, model_path, residual_config_path, randomization_info, reset_info))
        if args.dry_run:
            _run_loop(args, env, model, observation, None, records)
        else:
            import mujoco.viewer

            with mujoco.viewer.launch_passive(env.base_env.direct_env.model, env.base_env.direct_env.data) as viewer:
                _sync_dynamic_obstacles(env.base_env, env.cbf_filter, 0.0)
                viewer.sync()
                _run_loop(args, env, model, observation, viewer, records)
    finally:
        env.close()
        if not args.keep_scene:
            for path in (scene_path, TEMP_CBF_PATH):
                if path.exists():
                    path.unlink()

    output_path = _resolve_output_path(args)
    if output_path is not None:
        save_records_csv(records, output_path)
        print(f"Saved live log to {output_path}")
    return records, scene_path


def _run_loop(
    args: argparse.Namespace,
    env: ResidualMPCEnv,
    model,
    observation: np.ndarray,
    viewer,
    records: list[dict[str, Any]],
) -> None:
    start_wall_time = time.perf_counter()
    max_steps = min(args.max_steps, len(env.trajectory.time) - 1)

    for step_index in range(max_steps):
        if viewer is not None and not viewer.is_running():
            break

        if _method_uses_zero_policy(args.method):
            action = np.zeros(env.action_space.shape, dtype=np.float32)
        else:
            action, _ = model.predict(observation, deterministic=args.deterministic)

        observation, reward, terminated, truncated, info = env.step(action)
        record = _record_from_info(args, env, info, reward)
        records.append(record)

        if viewer is not None:
            _sync_dynamic_obstacles(env.base_env, env.cbf_filter, float(info["next_time"]))
            viewer.sync()
            _sleep_to_realtime(
                start_wall_time=start_wall_time,
                simulated_time=(step_index + 1) * env.dt,
                realtime_speed=args.realtime_speed,
            )

        if args.print_every > 0 and step_index % args.print_every == 0:
            print(
                f"step={step_index:04d} t={float(info['time']):5.2f}s "
                f"err={float(info['tracking_error']):.3f} "
                f"res=({float(info['residual_v']):+.2f}, {float(info['residual_omega']):+.2f}) "
                f"safe=({float(info['safe_v']):.2f}, {float(info['safe_omega']):+.2f}) "
                f"cbf={int(info['cbf_active'])} "
                f"clear={float(info['min_collision_clearance']):+.3f}"
            )

        if terminated or truncated:
            break


def _record_from_info(
    args: argparse.Namespace,
    env: ResidualMPCEnv,
    info: dict[str, Any],
    reward: float,
) -> dict[str, Any]:
    true_observation = info["true_observation"]
    reference_state = env.trajectory.states[env.step_index]
    return {
        "time": float(info["time"]),
        "trajectory": args.trajectory,
        "controller": args.method,
        "state_x": float(true_observation[0]),
        "state_y": float(true_observation[1]),
        "state_yaw": float(true_observation[2]),
        "reference_x": float(reference_state[0]),
        "reference_y": float(reference_state[1]),
        "reference_yaw": float(reference_state[2]),
        "control_v": float(info["safe_v"]),
        "control_omega": float(info["safe_omega"]),
        "mpc_v": float(info["mpc_v"]),
        "mpc_omega": float(info["mpc_omega"]),
        "residual_v": float(info["residual_v"]),
        "residual_omega": float(info["residual_omega"]),
        "tracking_error": float(info["tracking_error"]),
        "yaw_error": float(info["yaw_error"]),
        "reward": float(reward),
        "cbf_active": int(info["cbf_active"]),
        "cbf_intervention_norm": float(info["cbf_intervention_norm"]),
        "min_safety_clearance": float(info["min_safety_clearance"]),
        "min_collision_clearance": float(info["min_collision_clearance"]),
        "safety_violation": int(info["safety_violation"]),
        "collision": int(info["collision"]),
        "stopped": int(info["stopped"]),
        "visible_obstacle_count": int(info["visible_obstacle_count"]),
    }


def _prepare_episode_configs(
    tracking_config: dict[str, Any],
    residual_config: dict[str, Any],
    cbf_config: dict[str, Any],
    trajectory_name: str,
    seed: int,
    enable_randomization: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    tracking_config = copy.deepcopy(tracking_config)
    residual_config = copy.deepcopy(residual_config)
    cbf_config = copy.deepcopy(cbf_config)
    normalized_residual = ResidualMPCEnv._normalize_residual_config(residual_config)
    randomization_config = normalized_residual["randomization"]
    randomization_info: dict[str, Any] = {"enabled": bool(enable_randomization)}

    if enable_randomization and randomization_config["enabled"]:
        rng = np.random.default_rng(seed)
        trajectory = ResidualMPCEnv._build_trajectory(tracking_config, trajectory_name)
        obstacle_info = _randomize_obstacles(cbf_config, randomization_config["obstacles"], trajectory, rng)
        disturbance_info = _randomize_disturbance(
            tracking_config.setdefault("disturbance", {}),
            randomization_config["disturbance"],
            rng,
        )
        randomization_info.update({"obstacles": obstacle_info, "disturbance": disturbance_info})

    residual_config.setdefault("randomization", {})["enabled"] = False
    return tracking_config, residual_config, cbf_config, randomization_info


def _randomize_obstacles(
    cbf_config: dict[str, Any],
    obstacle_randomization: dict[str, Any],
    trajectory,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    obstacle_infos = []
    if not obstacle_randomization["enabled"]:
        return obstacle_infos

    for obstacle in cbf_config.get("obstacles", []):
        if not obstacle.get("enabled", True):
            continue
        obstacle_info: dict[str, Any] = {}
        if obstacle.get("randomize", True):
            if obstacle_randomization["mode"] == "independent":
                _apply_independent_obstacle_randomization(obstacle, obstacle_randomization, rng)
            elif obstacle_randomization["mode"] == "t_cross_conditioned":
                obstacle_info = _apply_t_cross_obstacle_randomization(
                    obstacle,
                    obstacle_randomization,
                    trajectory,
                    rng,
                )
            else:
                raise ValueError(f"Unsupported obstacle randomization mode: {obstacle_randomization['mode']}")

        obstacle_infos.append(
            {
                "name": str(obstacle.get("name", "obstacle")),
                "x": float(obstacle["x"]),
                "y": float(obstacle["y"]),
                "velocity_x": float(obstacle.get("velocity_x", obstacle.get("vx", 0.0))),
                "velocity_y": float(obstacle.get("velocity_y", obstacle.get("vy", 0.0))),
                **obstacle_info,
            }
        )
    return obstacle_infos


def _apply_independent_obstacle_randomization(
    obstacle: dict[str, Any],
    obstacle_randomization: dict[str, Any],
    rng: np.random.Generator,
) -> None:
    if obstacle_randomization["x_range"] is not None:
        obstacle["x"] = _uniform(rng, obstacle_randomization["x_range"])
    if obstacle_randomization["y_range"] is not None:
        obstacle["y"] = _uniform(rng, obstacle_randomization["y_range"])
    if obstacle_randomization["velocity_x_range"] is not None:
        obstacle["velocity_x"] = _uniform(rng, obstacle_randomization["velocity_x_range"])
    if obstacle_randomization["velocity_y_range"] is not None:
        obstacle["velocity_y"] = _uniform(rng, obstacle_randomization["velocity_y_range"])


def _apply_t_cross_obstacle_randomization(
    obstacle: dict[str, Any],
    obstacle_randomization: dict[str, Any],
    trajectory,
    rng: np.random.Generator,
) -> dict[str, float | str]:
    t_cross = _uniform(rng, obstacle_randomization["t_cross_range"])
    trajectory_index = int(np.argmin(np.abs(trajectory.time - t_cross)))
    target_position = trajectory.states[trajectory_index, :2].astype(float)
    velocity_x = float(obstacle.get("velocity_x", obstacle.get("vx", 0.0)))
    velocity_y = float(obstacle.get("velocity_y", obstacle.get("vy", 0.0)))

    if obstacle_randomization["velocity_x_range"] is not None:
        velocity_x = _uniform(rng, obstacle_randomization["velocity_x_range"])
    if obstacle_randomization["velocity_y_range"] is not None:
        velocity_y = _uniform(rng, obstacle_randomization["velocity_y_range"])

    x_offset = _uniform_optional(rng, obstacle_randomization["x_offset_range"])
    y_offset = _uniform_optional(rng, obstacle_randomization["y_offset_range"])
    target_x = float(target_position[0] + x_offset)
    target_y = float(target_position[1] + y_offset)
    obstacle["x"] = target_x - velocity_x * t_cross
    obstacle["y"] = target_y - velocity_y * t_cross
    obstacle["velocity_x"] = velocity_x
    obstacle["velocity_y"] = velocity_y
    return {
        "mode": "t_cross_conditioned",
        "t_cross": float(t_cross),
        "target_x": target_x,
        "target_y": target_y,
    }


def _randomize_disturbance(
    disturbance_config: dict[str, Any],
    disturbance_randomization: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    if not disturbance_randomization["enabled"]:
        return {}
    if disturbance_randomization["friction_scale_range"] is not None:
        disturbance_config["friction_scale"] = _uniform(rng, disturbance_randomization["friction_scale_range"])
    if disturbance_randomization["obs_noise_std_range"] is not None:
        obs_noise_std = _uniform(rng, disturbance_randomization["obs_noise_std_range"])
        disturbance_config["obs_noise_std"] = [obs_noise_std, obs_noise_std, obs_noise_std]
    if disturbance_randomization["action_noise_std_range"] is not None:
        disturbance_config["action_noise_std"] = _uniform(rng, disturbance_randomization["action_noise_std_range"])
    return {
        "friction_scale": float(disturbance_config.get("friction_scale", 1.0)),
        "obs_noise_std": list(disturbance_config.get("obs_noise_std", [0.0, 0.0, 0.0])),
        "action_noise_std": float(disturbance_config.get("action_noise_std", 0.0)),
    }


def _build_live_scene(
    cbf_config: dict[str, Any],
    tracking_config_path: Path,
    trajectory_name: str,
    reference_stride: int,
) -> Path:
    TEMP_CBF_PATH.write_text(yaml.safe_dump(cbf_config, sort_keys=False), encoding="utf-8")
    base_xml = DEFAULT_MODEL_PATH.read_text(encoding="utf-8")
    geoms = []
    geoms.extend(_obstacle_geoms(TEMP_CBF_PATH))
    geoms.extend(_reference_geoms(tracking_config_path, trajectory_name, reference_stride))
    insertion = "\n".join(f"    {geom}" for geom in geoms)
    TEMP_SCENE_PATH.write_text(base_xml.replace("</worldbody>", f"{insertion}\n  </worldbody>"), encoding="utf-8")
    return TEMP_SCENE_PATH


def _load_model(model_path: Path, env: ResidualMPCEnv):
    if importlib.util.find_spec("stable_baselines3") is None:
        raise ImportError("stable-baselines3 is missing. Install with: py -m pip install -r requirements.txt")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    from stable_baselines3 import SAC

    return SAC.load(model_path, env=env)


def _resolve_policy_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    preset_model_path, preset_residual_config = POLICY_PRESETS[args.policy]
    model_path = args.model_path if args.model_path is not None else preset_model_path
    residual_config = args.residual_config if args.residual_config is not None else preset_residual_config
    return model_path, residual_config


def _resolve_cbf_config(args: argparse.Namespace) -> Path:
    if args.cbf_config is not None:
        return args.cbf_config
    return SCENARIO_PRESETS[args.scenario]


def _resolve_output_path(args: argparse.Namespace) -> Path | None:
    if args.no_log:
        return None
    if args.output_path is not None:
        return args.output_path
    alpha_label = "default" if args.alpha is None else str(args.alpha).replace(".", "p")
    return (
        PROJECT_ROOT
        / "results"
        / "logs"
        / "live"
        / f"{args.scenario}_{args.policy}_{args.method}_alpha_{alpha_label}_seed_{args.seed}.csv"
    )


def _format_reset_summary(
    args: argparse.Namespace,
    model_path: Path,
    residual_config_path: Path,
    randomization_info: dict[str, Any],
    reset_info: dict[str, Any],
) -> str:
    lines = [
        f"Live MuJoCo scenario={args.scenario} method={args.method} policy={args.policy} seed={args.seed}",
        f"model={model_path}",
        f"residual_config={residual_config_path}",
        f"observation_dim={len(reset_info['observation_fields'])}",
    ]
    for obstacle in randomization_info.get("obstacles", []):
        lines.append(
            f"obstacle {obstacle['name']}: "
            f"p0=({float(obstacle['x']):.2f}, {float(obstacle['y']):.2f}) "
            f"v=({float(obstacle['velocity_x']):.2f}, {float(obstacle['velocity_y']):.2f})"
        )
    disturbance = randomization_info.get("disturbance", {})
    if disturbance:
        lines.append(
            f"disturbance: friction={float(disturbance['friction_scale']):.2f} "
            f"obs_noise={disturbance['obs_noise_std']} "
            f"action_noise={float(disturbance['action_noise_std']):.3f}"
        )
    return "\n".join(lines)


def _method_uses_zero_policy(method: str) -> bool:
    return method in {"mpc_only", "mpc_cbf"}


def _method_uses_cbf(method: str) -> bool:
    return method in {"mpc_cbf", "residual_sac_cbf"}


def _uniform(rng: np.random.Generator, value_range: list[float]) -> float:
    return float(rng.uniform(float(value_range[0]), float(value_range[1])))


def _uniform_optional(rng: np.random.Generator, value_range: list[float] | None) -> float:
    if value_range is None:
        return 0.0
    return _uniform(rng, value_range)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the trained residual-MPC-CBF stack live in MuJoCo viewer.")
    parser.add_argument("--list-presets", action="store_true", help="Print available scenario and policy presets.")
    parser.add_argument("--scenario", choices=tuple(SCENARIO_PRESETS), default="14a")
    parser.add_argument("--method", choices=METHODS, default="residual_sac_cbf")
    parser.add_argument("--policy", choices=tuple(POLICY_PRESETS), default="mixed120k")
    parser.add_argument("--trajectory", choices=TRAJECTORY_CHOICES, default="lane_change")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--realtime-speed", type=float, default=1.0)
    parser.add_argument("--reference-stride", type=int, default=10)
    parser.add_argument("--print-every", type=int, default=25)
    parser.add_argument("--tracking-config", type=Path, default=PROJECT_ROOT / "configs" / "mujoco_tracking.yaml")
    parser.add_argument("--mpc-config", type=Path, default=PROJECT_ROOT / "configs" / "mpc_mujoco.yaml")
    parser.add_argument("--residual-config", type=Path, default=None)
    parser.add_argument("--cbf-config", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--no-randomization", dest="enable_randomization", action="store_false")
    parser.add_argument("--terminate-on-collision", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-scene", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    parser.set_defaults(enable_randomization=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_presets:
        _print_presets()
        return

    records, _ = run_live(args)
    metrics = compute_tracking_metrics_from_records(records)
    if not records:
        print("No records collected.")
        return
    safety_violations = int(sum(int(record["safety_violation"]) for record in records))
    collisions = int(sum(int(record["collision"]) for record in records))
    cbf_active_rate = float(np.mean([int(record["cbf_active"]) for record in records]))
    stops = int(sum(int(record["stopped"]) for record in records))
    print(f"Completed {len(records)} live steps.")
    print(f"RMSE: {metrics['rmse']:.3f} m")
    print(f"Safety violations: {safety_violations}")
    print(f"Collisions: {collisions}")
    print(f"CBF active: {100.0 * cbf_active_rate:.1f}%")
    print(f"Stops: {stops}")


def _print_presets() -> None:
    print("Scenario presets:")
    for key, path in SCENARIO_PRESETS.items():
        print(f"  {key:<22} -> {path.relative_to(PROJECT_ROOT)}")
    print("")
    print("Policy presets:")
    for key, (model_path, residual_config_path) in POLICY_PRESETS.items():
        model_state = "OK" if model_path.exists() else "MISSING"
        print(
            f"  {key:<20} -> {model_path.relative_to(PROJECT_ROOT)} "
            f"({model_state}), config={residual_config_path.relative_to(PROJECT_ROOT)}"
        )


if __name__ == "__main__":
    main()
