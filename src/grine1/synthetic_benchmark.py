"""Compare Grine1 with copy-last on generated Task 2-like scenes.

This is a distributional synthetic benchmark, not an official veckit score and
not evidence of performance on embryo validation or hidden test data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from .data import Stage
from .solver import SolverConfig, predict
from .synthetic import _rotation, make_fixture


METRIC_GROUPS = {
    "expression_change": ("delta_mean", "delta_direction"),
    "cell_state_distribution": ("mmd", "css"),
    "tissue_shape_growth": ("sdd", "ods_loss", "tsr"),
    "local_spatial_organization": ("nfs",),
}
METRIC_WEIGHTS = {"delta_mean": 0.5, "delta_direction": 0.5, "mmd": 0.6, "css": 0.4,
                  "sdd": 1 / 3, "ods_loss": 1 / 3, "tsr": 1 / 3, "nfs": 1.0}


def _subsample(x: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) <= limit:
        return x
    return x[np.sort(rng.choice(len(x), limit, replace=False))]


def _mmd(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    x = _subsample(np.asarray(x, dtype=np.float64), 500, rng)
    y = _subsample(np.asarray(y, dtype=np.float64), 500, rng)
    dxx, dyy, dxy = cdist(x, x, "sqeuclidean"), cdist(y, y, "sqeuclidean"), cdist(x, y, "sqeuclidean")
    pool = np.concatenate((dxx[np.triu_indices(len(x), 1)], dyy[np.triu_indices(len(y), 1)]))
    positive = pool[pool > 1e-12]
    bandwidth = float(np.median(positive)) if positive.size else 1.0
    estimates = []
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0):
        gamma = 1.0 / max(2.0 * bandwidth * scale, 1e-12)
        kxx = np.exp(-gamma * dxx)
        kyy = np.exp(-gamma * dyy)
        kxy = np.exp(-gamma * dxy)
        np.fill_diagonal(kxx, 0.0)
        np.fill_diagonal(kyy, 0.0)
        xx = kxx.sum() / max(len(x) * (len(x) - 1), 1)
        yy = kyy.sum() / max(len(y) * (len(y) - 1), 1)
        estimates.append(max(float(xx + yy - 2.0 * kxy.mean()), 0.0))
    return float(np.mean(estimates))


def _canonical(points: np.ndarray) -> tuple[np.ndarray, float]:
    points = np.asarray(points, dtype=np.float64)
    centered = points - points.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    values, vectors = np.linalg.eigh(centered.T @ centered / max(len(points), 1))
    axes = vectors[:, np.argsort(values)[::-1]]
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    return centered @ axes / max(rms, 1e-12), rms


def _occupied(points: np.ndarray, signs: tuple[int, int, int]) -> set[tuple[int, int, int]]:
    z, _ = _canonical(points)
    z = z * np.asarray(signs)[None, :]
    ids = np.floor((z + 3.0) * (16.0 / 6.0)).astype(int)
    ids = np.clip(ids, 0, 15)
    return {tuple(row) for row in ids}


def _ods_loss(x: np.ndarray, y: np.ndarray) -> float:
    a, b = _canonical(x)[0], _canonical(y)[0]
    best = 0.0
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                if sx * sy * sz != 1:
                    continue
                left = _occupied(x, (sx, sy, sz))
                right = _occupied(y, (1, 1, 1))
                dice = 2.0 * len(left & right) / max(len(left) + len(right), 1)
                best = max(best, dice)
    return float(1.0 - best)


def _pair_distances(x: np.ndarray, rng: np.random.Generator, count: int = 20_000) -> np.ndarray:
    if len(x) < 2:
        return np.zeros(count)
    i = rng.integers(0, len(x), count)
    j = rng.integers(0, len(x) - 1, count)
    j += (j >= i)
    return np.linalg.norm(x[i] - x[j], axis=1)


def _css(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    genes = min(x.shape[1], y.shape[1])
    left = rng.integers(0, genes, 4096)
    right = (left + rng.integers(1, genes, 4096)) % genes

    def variogram(z: np.ndarray) -> np.ndarray:
        delta = np.abs(z[:, left] - z[:, right])
        return np.mean(np.sqrt(delta), axis=0)

    return float(np.mean((variogram(x) - variogram(y)) ** 2))


def _neighborhood_profiles(expression: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    k = min(15, max(len(coordinates) - 1, 1))
    neighbors = cKDTree(coordinates).query(coordinates, k=k + 1)[1][:, 1:]
    return np.asarray(expression, dtype=np.float64)[neighbors].mean(axis=1)


def _metric_losses(pred_x: np.ndarray, pred_xyz: np.ndarray, true: Stage, ref: Stage, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    pred_x = np.asarray(pred_x, dtype=np.float64)
    pred_xyz = np.asarray(pred_xyz, dtype=np.float64)
    true_x, true_xyz = np.asarray(true.expression, dtype=np.float64), np.asarray(true.coordinates, dtype=np.float64)
    ref_x = np.asarray(ref.expression, dtype=np.float64)
    pred_delta, true_delta = pred_x.mean(axis=0) - ref_x.mean(axis=0), true_x.mean(axis=0) - ref_x.mean(axis=0)
    direction = np.abs(np.sign(pred_delta) - np.sign(true_delta)) / 2.0
    _, pred_rms = _canonical(pred_xyz)
    _, true_rms = _canonical(true_xyz)
    pred_pairs = _pair_distances(pred_xyz, rng) / max(pred_rms, 1e-12)
    true_pairs = _pair_distances(true_xyz, rng) / max(true_rms, 1e-12)
    return {
        "delta_mean": float(np.mean((pred_delta - true_delta) ** 2)),
        "delta_direction": float(np.mean(direction)),
        "mmd": _mmd(pred_x, true_x, rng),
        "css": _css(pred_x, true_x, rng),
        "sdd": float(wasserstein_distance(pred_pairs, true_pairs)),
        "ods_loss": _ods_loss(pred_xyz, true_xyz),
        "tsr": abs(float(np.log(max(pred_rms, 1e-12) / max(true_rms, 1e-12)))),
        "nfs": _mmd(_neighborhood_profiles(pred_x, pred_xyz), _neighborhood_profiles(true_x, true_xyz), rng),
    }


def _group_ratios(
    candidate: dict[str, float], baseline: dict[str, float], zero_tolerance: float = 1e-8
) -> tuple[dict[str, float | None], list[str]]:
    """Return loss ratios, leaving nonzero-over-zero comparisons undefined."""
    ratios: dict[str, float | None] = {}
    undefined = []
    for metric, loss in candidate.items():
        reference = baseline[metric]
        if reference <= zero_tolerance:
            if loss <= zero_tolerance:
                ratios[metric] = 1.0
            else:
                ratios[metric] = None
                undefined.append(metric)
        else:
            ratios[metric] = float(loss / reference)
    groups = {}
    for group, metrics in METRIC_GROUPS.items():
        values = [ratios[key] for key in metrics]
        if any(value is None for value in values):
            groups[group] = None
            continue
        groups[group] = float(sum(METRIC_WEIGHTS[key] * ratios[key] for key in metrics)
                              / sum(METRIC_WEIGHTS[key] for key in metrics))
    return groups, undefined


def _scene(seed: int, cells: int, genes: int, stationary: bool) -> tuple[Stage, Stage, Stage]:
    early, truth, late, panel = make_fixture(cells, genes, seed)
    if not stationary:
        return early, truth, late
    rng = np.random.default_rng(seed + 100_003)
    held_truth = Stage(truth.time, early.expression.copy(), early.coordinates.copy(), panel, early.cell_types)
    held_late = Stage(late.time, early.expression.copy(), early.coordinates @ _rotation(rng) + np.array([3.0, -2.0, 1.5]), panel, early.cell_types)
    return early, held_truth, held_late


def evaluate(seed: int, cells: int, genes: int, max_cells: int, stationary: bool) -> dict:
    early, truth, late = _scene(seed, cells, genes, stationary)
    pred_x, pred_xyz = predict(
        early,
        late,
        truth.time,
        config=SolverConfig(z_spacing=None, seed=seed),
        max_cells=max_cells,
    )
    current = _metric_losses(pred_x, pred_xyz, truth, early, seed + 17)
    copy_last = _metric_losses(early.expression, early.coordinates, truth, early, seed + 17)
    groups, undefined = _group_ratios(current, copy_last)
    comparable = all(value is not None for value in groups.values())
    overall = float(np.mean(list(groups.values()))) if comparable else None
    return {
        "seed": seed,
        "candidate_metric_losses": current,
        "copy_last_metric_losses": copy_last,
        "group_loss_ratio_vs_copy_last": groups,
        "undefined_ratio_metrics": undefined,
        "overall_loss_ratio_vs_copy_last": overall,
    }


def _bootstrap_ci(values: np.ndarray, rng: np.random.Generator, repetitions: int = 2000) -> tuple[float, float]:
    draws = rng.integers(0, len(values), size=(repetitions, len(values)))
    means = values[draws].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run_suite(seeds: int, cells: int, genes: int, max_cells: int) -> dict:
    output = {}
    rng = np.random.default_rng(20261202)
    for name, stationary in (("stationary_null", True), ("smooth_development", False)):
        records = [evaluate(seed, cells, genes, max_cells, stationary) for seed in range(seeds)]
        finite_overall = [row["overall_loss_ratio_vs_copy_last"] for row in records
                          if row["overall_loss_ratio_vs_copy_last"] is not None]
        overall = np.asarray(finite_overall, dtype=float)
        groups = {
            key: (float(np.mean([row["group_loss_ratio_vs_copy_last"][key] for row in records]))
                  if all(row["group_loss_ratio_vs_copy_last"][key] is not None for row in records) else None)
            for key in METRIC_GROUPS
        }
        comparable = len(finite_overall) == len(records)
        output[name] = {
            "scenes": len(records),
            "group_mean_loss_ratio_vs_copy_last": groups,
            "overall_mean_loss_ratio_vs_copy_last": float(overall.mean()) if comparable else None,
            "overall_ratio_paired_scene_bootstrap_95pct": list(_bootstrap_ci(overall, rng))
            if comparable else None,
            "beats_copy_last_on_synthetic_proxy": bool(overall.mean() < 1.0)
            if comparable else None,
            "non_comparable_scenes": len(records) - len(finite_overall),
            "per_scene": records,
        }
    return {
        "benchmark": "Grine1 synthetic distributional proxy; not veckit and not official Task 2 scoring",
        "baseline": "copy_last (earlier input cloud and expression)",
        "settings": {"seeds": seeds, "cells": cells, "genes": genes, "max_cells": max_cells},
        "results": output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Grine1 with copy-last on synthetic Task 2-like scenes")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--cells", type=int, default=600)
    parser.add_argument("--genes", type=int, default=64)
    parser.add_argument("--max-cells", type=int, default=500)
    parser.add_argument("--output", default="synthetic-benchmark.json")
    args = parser.parse_args()
    if args.seeds < 2 or args.cells < 32 or args.genes < 8 or args.max_cells < 2:
        raise SystemExit("Use at least 2 scenes, 32 cells, 8 genes, and 2 output cells")
    report = run_suite(args.seeds, args.cells, args.genes, args.max_cells)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for scenario, result in report["results"].items():
        interval = result["overall_ratio_paired_scene_bootstrap_95pct"]
        if interval is None:
            print(f"{scenario}: overall comparison is undefined for {result['non_comparable_scenes']} scene(s) because copy_last has near-zero loss")
        else:
            lo, hi = interval
            print(f"{scenario}: loss ratio={result['overall_mean_loss_ratio_vs_copy_last']:.3f} (95% scene bootstrap {lo:.3f}..{hi:.3f})")
        for group, ratio in result["group_mean_loss_ratio_vs_copy_last"].items():
            print(f"  {group}: {'undefined' if ratio is None else f'{ratio:.3f}'}")
    print(f"Saved synthetic-only report to {destination.resolve()}")


if __name__ == "__main__":
    main()
