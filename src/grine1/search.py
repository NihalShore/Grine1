"""Sequential, reproducible parameter search on a caller-supplied local target."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from . import MODEL_NAME
from .data import load_stage, read_gene_panel, save_prediction
from .solver import SolverConfig, predict, predict_global_residual


# Published validation-board anchors from the official scoring page. Hidden-test
# anchors are intentionally absent; use this search only with local targets.
ANCHORS = {
    "embryo_val_interp": {
        "de_score": (0.0, 0.8413, "higher"),
        "de_direction": (0.0, 0.9185, "higher"),
        "mmd_u": (0.08571, 0.00307, "lower"),
        "variogram": (0.053533, 0.001264, "lower"),
        "d2_shape": (0.05306, 0.00268, "lower"),
        "occupancy_dice": (0.7047, 0.7661, "higher"),
        "scale_log_ratio": (-0.3063, 0.0053, "zero"),
        "neighborhood_mmd": (0.21105, 0.01128, "lower"),
    },
    "heart_val_interp": {
        "de_score": (0.0, 0.8182, "higher"),
        "de_direction": (0.0, 0.9553, "higher"),
        "mmd_u": (0.0207, 0.00087, "lower"),
        "variogram": (0.023828, 0.001021, "lower"),
        "d2_shape": (0.03079, 0.00412, "lower"),
        "occupancy_dice": (0.6748, 0.8796, "higher"),
        "scale_log_ratio": (0.3284, -0.0119, "zero"),
        "neighborhood_mmd": (0.05728, 0.00432, "lower"),
    },
    "heart_val_extrap": {
        "de_score": (0.0, 0.942, "higher"),
        "de_direction": (0.0, 0.9915, "higher"),
        "mmd_u": (0.02455, 0.00011, "lower"),
        "variogram": (0.031712, 0.000696, "lower"),
        "d2_shape": (0.00933, 0.00342, "lower"),
        "occupancy_dice": (0.7747, 0.9465, "higher"),
        "scale_log_ratio": (-0.268, 0.0074, "zero"),
        "neighborhood_mmd": (0.07184, 0.0004, "lower"),
    },
}
GROUPS = {
    "expression_change": {"de_score": 0.5, "de_direction": 0.5},
    "cell_state_distribution": {"mmd_u": 0.6, "variogram": 0.4},
    "tissue_shape_growth": {"d2_shape": 1 / 3, "occupancy_dice": 1 / 3, "scale_log_ratio": 1 / 3},
    "local_spatial_organization": {"neighborhood_mmd": 1.0},
}


def _skill(value, anchors) -> float:
    floor, ceiling, direction = anchors
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(value):
        return 0.0
    if direction == "zero":
        value, floor, ceiling = abs(value), abs(floor), abs(ceiling)
        direction = "lower"
    if direction == "higher":
        floor_distance = ceiling - floor
        distance = ceiling - value
    else:
        floor_distance = floor - ceiling
        distance = value - ceiling
    if floor_distance <= 0 or distance <= 0:
        return 1.0
    return float(floor_distance / (floor_distance + distance))


def _task_score(metrics: dict, anchors: dict) -> tuple[float, dict[str, float]]:
    metric_skills = {
        name: _skill(metrics.get(name), bound)
        for name, bound in anchors.items()
    }
    groups = {
        group: sum(metric_skills.get(name, 0.0) * weight for name, weight in terms.items())
        for group, terms in GROUPS.items()
    }
    return 100.0 * float(np.mean(list(groups.values()))), groups


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pareto_flags(vectors: list[dict[str, float]]) -> list[bool]:
    keys = list(GROUPS)
    flags = []
    for i, current in enumerate(vectors):
        dominated = any(
            i != j
            and all(other[key] >= current[key] for key in keys)
            and any(other[key] > current[key] for key in keys)
            for j, other in enumerate(vectors)
        )
        flags.append(not dominated)
    return flags


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Grine1's sequential multi-seed validation search")
    parser.add_argument("--board", required=True, choices=tuple(ANCHORS))
    parser.add_argument("--setting", required=True, choices=("embryo", "heart"))
    parser.add_argument("--earlier", required=True)
    parser.add_argument("--later", required=True)
    parser.add_argument("--earlier-time", required=True, type=float)
    parser.add_argument("--later-time", required=True, type=float)
    parser.add_argument("--target-time", required=True, type=float)
    parser.add_argument("--genes", required=True)
    parser.add_argument("--target", required=True, help="Caller-supplied local validation target")
    parser.add_argument("--reference", required=True, help="Reference stage for change metrics")
    parser.add_argument("--output-dir", default="search-output")
    parser.add_argument("--max-cells", type=int, default=1500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--geometry-weights", type=float, nargs="+", default=[0.35, 0.65, 0.85])
    parser.add_argument("--entropies", type=float, nargs="+", default=[0.03, 0.05, 0.08])
    parser.add_argument("--dampings", type=float, nargs="+", default=[0.2, 0.25, 0.3])
    parser.add_argument("--residual-strengths", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--risk-aversion", type=float, default=0.5)
    parser.add_argument("--extrapolate", action="store_true")
    parser.add_argument("--z-spacing", type=float, default=14.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if len(args.geometry_weights) != len(args.entropies) or len(args.geometry_weights) != len(args.dampings):
        raise SystemExit("geometry weights, entropies, and dampings must have matching lengths")
    if args.max_cells < 2:
        raise SystemExit("--max-cells must be at least two")
    if len(args.seeds) < 2:
        raise SystemExit("Use at least two seeds to estimate score variability")
    if len(args.seeds) != len(set(args.seeds)) or any(seed < 0 for seed in args.seeds):
        raise SystemExit("Seeds must be unique non-negative integers")
    if any(not np.isfinite(value) or not 0.0 <= value <= 1.0 for value in args.residual_strengths):
        raise SystemExit("Residual strengths must be finite values between 0 and 1")
    if args.board.startswith("embryo_") != (args.setting == "embryo"):
        raise SystemExit("The selected board and setting do not match")
    if args.board == "heart_val_extrap" and not args.extrapolate:
        raise SystemExit("heart_val_extrap requires --extrapolate")
    if args.board != "heart_val_extrap" and args.extrapolate:
        raise SystemExit("--extrapolate is only valid for heart_val_extrap")
    try:
        from veckit import score as veckit_score
    except ImportError as exc:
        raise SystemExit("Install the optional scorer with: pip install -e '.[score]'") from exc

    out = Path(args.output_dir)
    runs_dir = out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = out / "trajectory.jsonl"
    if trajectory_path.exists():
        trajectory_path.unlink()
    genes = read_gene_panel(args.genes)
    earlier = load_stage(args.earlier, args.earlier_time, genes)
    later = load_stage(args.later, args.later_time, genes)
    anchors = ANCHORS[args.board]
    harness_hash = _sha256(Path(__file__).resolve())

    # The official Task 2 floor copies the final supplied training stage. For
    # the embryo interpolation board, that is E8.0, not the pre-target E7.25.
    baseline_by_seed: dict[int, dict] = {}
    for seed in args.seeds:
        prediction_path = runs_dir / f"copy_last_seed_{seed}.h5ad"
        save_prediction(
            prediction_path,
            later.expression,
            later.coordinates,
            genes,
            model="copy_last",
            setting=args.board,
            target_time=args.target_time,
            max_cells=args.max_cells,
        )
        result = veckit_score(
            task="T2",
            setting=args.setting,
            input=prediction_path,
            target=args.target,
            reference=args.reference,
            seed=seed,
        )
        metrics = result.get("metrics", {})
        score, group_scores = _task_score(metrics, anchors)
        baseline_by_seed[seed] = {
            "seed": seed,
            "metrics": metrics,
            "group_scores": group_scores,
            "task_score": score,
            "prediction": str(prediction_path),
            "prediction_sha256": _sha256(prediction_path),
        }
        with trajectory_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"candidate": "copy_last", **baseline_by_seed[seed]}, ensure_ascii=False, default=str) + "\n")
        print(f"copy_last seed={seed} score={score:.3f}")

    per_candidate: dict[int, list[dict]] = {}
    run_counter = 0
    # Intentionally sequential: each scoring call runs in-process, one at a time.
    for candidate_id, (weight, entropy, damping) in enumerate(zip(args.geometry_weights, args.entropies, args.dampings)):
        per_candidate[candidate_id] = []
        for seed in args.seeds:
            config = SolverConfig(
                geometry_weight=weight,
                entropy=entropy,
                extrapolation_damping=damping,
                z_spacing=args.z_spacing if args.z_spacing > 0 else None,
                seed=seed,
            )
            expression, coordinates = predict(
                earlier,
                later,
                args.target_time,
                config=config,
                max_cells=args.max_cells,
                extrapolate=args.extrapolate,
            )
            prediction_path = runs_dir / f"candidate_{candidate_id:02d}_seed_{seed}.h5ad"
            save_prediction(
                prediction_path,
                expression,
                coordinates,
                genes,
                model=MODEL_NAME,
                setting=args.board,
                target_time=args.target_time,
                max_cells=args.max_cells,
            )
            result = veckit_score(
                task="T2",
                setting=args.setting,
                input=prediction_path,
                target=args.target,
                reference=args.reference,
                seed=seed,
            )
            metrics = result.get("metrics", {})
            score, group_scores = _task_score(metrics, anchors)
            record = {
                "candidate": candidate_id,
                "strategy": "joint_ot_trajectory",
                "seed": seed,
                "hypothesis": "Tune geometry/expression coupling, entropic smoothing, and extrapolation damping against the supplied local target.",
                "params": {"strategy": "joint_ot_trajectory", "geometry_weight": weight, "entropy": entropy, "extrapolation_damping": damping, "seed": seed},
                "metrics": metrics,
                "group_scores": group_scores,
                "task_score": score,
                "prediction": str(prediction_path),
                "prediction_sha256": _sha256(prediction_path),
                "harness_sha256": harness_hash,
            }
            with trajectory_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            per_candidate[candidate_id].append(record)
            run_counter += 1
            print(f"candidate={candidate_id} seed={seed} score={score:.3f}")

    # Keep the later-stage population and tune a single global residual gate.
    # save_prediction applies the same deterministic cell cap to every candidate.
    residual_start = len(args.geometry_weights)
    for candidate_id, strength in enumerate(args.residual_strengths, start=residual_start):
        per_candidate[candidate_id] = []
        for seed in args.seeds:
            expression, coordinates = predict_global_residual(
                earlier,
                later,
                args.target_time,
                strength=strength,
                z_spacing=args.z_spacing if args.z_spacing > 0 else None,
            )
            prediction_path = runs_dir / f"candidate_{candidate_id:02d}_seed_{seed}.h5ad"
            save_prediction(
                prediction_path,
                expression,
                coordinates,
                genes,
                model=MODEL_NAME,
                setting=args.board,
                target_time=args.target_time,
                max_cells=args.max_cells,
            )
            result = veckit_score(
                task="T2",
                setting=args.setting,
                input=prediction_path,
                target=args.target,
                reference=args.reference,
                seed=seed,
            )
            metrics = result.get("metrics", {})
            score, group_scores = _task_score(metrics, anchors)
            record = {
                "candidate": candidate_id,
                "strategy": "copy_last_global_residual",
                "seed": seed,
                "hypothesis": "A single gated population trend may improve expression-change and shape scores while preserving every later-stage cell and its local arrangement.",
                "params": {"strategy": "copy_last_global_residual", "strength": strength, "seed": seed},
                "metrics": metrics,
                "group_scores": group_scores,
                "task_score": score,
                "prediction": str(prediction_path),
                "prediction_sha256": _sha256(prediction_path),
                "harness_sha256": harness_hash,
            }
            with trajectory_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            per_candidate[candidate_id].append(record)
            run_counter += 1
            print(f"residual_strength={strength:.2f} seed={seed} score={score:.3f}")

    summaries = []
    for candidate_id, records in per_candidate.items():
        values = np.asarray([row["task_score"] for row in records], dtype=float)
        deltas = np.asarray(
            [row["task_score"] - baseline_by_seed[row["seed"]]["task_score"] for row in records],
            dtype=float,
        )
        groups = {
            name: float(np.mean([row["group_scores"][name] for row in records]))
            for name in GROUPS
        }
        summaries.append({
            "candidate": candidate_id,
            "strategy": records[0]["strategy"],
            "params": {key: value for key, value in records[0]["params"].items() if key != "seed"},
            "mean_score": float(values.mean()),
            "score_sd": float(values.std(ddof=1)),
            "mean_improvement_over_copy_last": float(deltas.mean()),
            "improvement_sd": float(deltas.std(ddof=1)),
            "risk_adjusted_improvement": float(deltas.mean() - args.risk_aversion * deltas.std(ddof=1)),
            "group_scores": groups,
        })
    pareto = _pareto_flags([row["group_scores"] for row in summaries])
    for row, is_pareto in zip(summaries, pareto):
        row["pareto"] = is_pareto
    winner = max(summaries, key=lambda row: row["risk_adjusted_improvement"])
    improvement_by_seed = {
        row["seed"]: row["task_score"] - baseline_by_seed[row["seed"]]["task_score"]
        for row in per_candidate[winner["candidate"]]
    }
    positive_seeds = [seed for seed in args.seeds if improvement_by_seed[seed] > 0.0]
    baseline_group_means = {
        name: float(np.mean([baseline_by_seed[seed]["group_scores"][name] for seed in args.seeds]))
        for name in GROUPS
    }
    winner_group_means = {
        name: float(np.mean([row["group_scores"][name] for row in per_candidate[winner["candidate"]]]))
        for name in GROUPS
    }
    no_material_group_regression = all(
        winner_group_means[name] >= baseline_group_means[name] - 1.0 for name in GROUPS
    )
    seed0_gain = improvement_by_seed[args.seeds[0]]
    every_seed_improves = len(positive_seeds) == len(args.seeds)
    exceeds_seed_variation = winner["mean_improvement_over_copy_last"] >= winner["improvement_sd"] + 0.5
    model_beats_floor = (
        winner["risk_adjusted_improvement"] > 0.0
        and every_seed_improves
        and exceeds_seed_variation
        and seed0_gain > 0.0
        and no_material_group_regression
    )
    if model_beats_floor:
        representative_seed = min(
            positive_seeds,
            key=lambda seed: abs(
                improvement_by_seed[seed]
                - float(np.median([improvement_by_seed[s] for s in positive_seeds]))
            ),
        )
        winner_run = next(row for row in per_candidate[winner["candidate"]] if row["seed"] == representative_seed)
        selected_model = MODEL_NAME
    else:
        representative_seed = args.seeds[len(args.seeds) // 2]
        baseline_seed = args.seeds[len(args.seeds) // 2]
        winner_run = baseline_by_seed[baseline_seed]
        selected_model = "copy_last"
    best_path = out / "best_prediction.h5ad"
    shutil.copy2(winner_run["prediction"], best_path)
    baseline_values = np.asarray([baseline_by_seed[seed]["task_score"] for seed in args.seeds], dtype=float)
    manifest = {
        "model": MODEL_NAME,
        "board": args.board,
        "setting": args.setting,
        "runs": run_counter,
        "seeds": args.seeds,
        "risk_aversion": args.risk_aversion,
        "best_grine1_candidate": winner["candidate"],
        "selected_candidate": winner["candidate"] if model_beats_floor else None,
        "selection_rule": "select the best OT or copy_last-anchored residual candidate only when every paired scorer seed improves, mean gain exceeds its seed SD by at least 0.5 points, and no metric group falls by more than 1 point on average; otherwise use official copy_last",
        "selected_model": selected_model,
        "beats_copy_last": model_beats_floor,
        "copy_last_mean_score": float(baseline_values.mean()),
        "copy_last_score_sd": float(baseline_values.std(ddof=1)),
        "selected_mean_improvement_over_copy_last": winner["mean_improvement_over_copy_last"] if model_beats_floor else 0.0,
        "selected_risk_adjusted_improvement_over_copy_last": winner["risk_adjusted_improvement"] if model_beats_floor else 0.0,
        "selected_seed": representative_seed,
        "selected_seed_gain_over_copy_last": improvement_by_seed[representative_seed] if model_beats_floor else 0.0,
        "copy_last_scores_by_seed": {str(seed): baseline_by_seed[seed]["task_score"] for seed in args.seeds},
        "copy_last_group_scores_by_seed": {str(seed): baseline_by_seed[seed]["group_scores"] for seed in args.seeds},
        "selected_candidate_group_means": winner_group_means if model_beats_floor else baseline_group_means,
        "no_material_group_regression": no_material_group_regression if model_beats_floor else True,
        "every_seed_improves": every_seed_improves,
        "mean_gain_exceeds_seed_sd_plus_0_5": exceeds_seed_variation,
        "candidates": summaries,
        "best_prediction": str(best_path),
        "best_prediction_sha256": _sha256(best_path),
        "trajectory_sha256": _sha256(trajectory_path),
        "harness_sha256": harness_hash,
        "note": "Local target scoring is model selection evidence, not hidden-test performance. A positive paired gain is validation-only evidence and is not a leaderboard result.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Selected model: {selected_model}; paired risk-adjusted gain over copy_last: {manifest['selected_risk_adjusted_improvement_over_copy_last']:.3f} points")
    print(f"Saved prediction, trajectory, and manifest under {out.resolve()}")


if __name__ == "__main__":
    main()

