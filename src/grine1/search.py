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
from .solver import SolverConfig, predict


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
    parser.add_argument("--risk-aversion", type=float, default=0.5)
    parser.add_argument("--extrapolate", action="store_true")
    parser.add_argument("--z-spacing", type=float, default=14.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if len(args.geometry_weights) != len(args.entropies) or len(args.geometry_weights) != len(args.dampings):
        raise SystemExit("geometry weights, entropies, and dampings must have matching lengths")
    if len(args.seeds) < 2:
        raise SystemExit("Use at least two seeds to estimate score variability")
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
                "seed": seed,
                "hypothesis": "Tune geometry/expression coupling, entropic smoothing, and extrapolation damping against the supplied local target.",
                "params": {"geometry_weight": weight, "entropy": entropy, "extrapolation_damping": damping, "seed": seed},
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

    summaries = []
    for candidate_id, records in per_candidate.items():
        values = np.asarray([row["task_score"] for row in records], dtype=float)
        groups = {
            name: float(np.mean([row["group_scores"][name] for row in records]))
            for name in GROUPS
        }
        summaries.append({
            "candidate": candidate_id,
            "params": {key: records[0]["params"][key] for key in ("geometry_weight", "entropy", "extrapolation_damping")},
            "mean_score": float(values.mean()),
            "score_sd": float(values.std(ddof=1)),
            "risk_adjusted_score": float(values.mean() - args.risk_aversion * values.std(ddof=1)),
            "group_scores": groups,
            "representative_run": len(records) // 2,
        })
    pareto = _pareto_flags([row["group_scores"] for row in summaries])
    for row, is_pareto in zip(summaries, pareto):
        row["pareto"] = is_pareto
    winner = max(summaries, key=lambda row: row["risk_adjusted_score"])
    winner_run = per_candidate[winner["candidate"]][winner["representative_run"]]
    best_path = out / "best_prediction.h5ad"
    shutil.copy2(winner_run["prediction"], best_path)
    manifest = {
        "model": MODEL_NAME,
        "board": args.board,
        "setting": args.setting,
        "runs": run_counter,
        "seeds": args.seeds,
        "risk_aversion": args.risk_aversion,
        "selected_candidate": winner["candidate"],
        "selection_rule": "max(mean task score - risk_aversion * sample standard deviation)",
        "candidates": summaries,
        "best_prediction": str(best_path),
        "best_prediction_sha256": _sha256(best_path),
        "trajectory_sha256": _sha256(trajectory_path),
        "harness_sha256": harness_hash,
        "note": "Local target scoring is model selection evidence, not hidden-test performance.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Selected candidate {winner['candidate']} with robust score {winner['risk_adjusted_score']:.3f}")
    print(f"Saved prediction, trajectory, and manifest under {out.resolve()}")


if __name__ == "__main__":
    main()

