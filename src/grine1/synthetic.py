"""Create a deterministic, data-free moving-tissue fixture for a fast smoke run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import MODEL_NAME
from .data import Stage, save_prediction
from .solver import SolverConfig, predict


def _rotation(rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1
    return q


def make_fixture(cells: int, genes_count: int, seed: int) -> tuple[Stage, Stage, Stage, tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    genes = tuple(f"Gene{i:03d}" for i in range(genes_count))
    types = rng.integers(0, 5, size=cells)
    latent = rng.gamma(1.6, 1.0, size=(5, genes_count))
    base = latent[types] * rng.lognormal(0, 0.2, size=(cells, 1))
    xyz = rng.normal(size=(cells, 3)) * np.array([1.0, 0.8, 0.45])
    center = np.array([1.0, -0.5, 0.25])

    def stage(time: float, growth: float, drift: np.ndarray, orientation: np.ndarray) -> Stage:
        # Slightly shift cell composition over time while keeping a shared tissue population.
        shifted_types = (types + int(round((time - 7.25) * 2))) % 5
        counts = base.copy()
        counts *= (1.0 + 0.12 * (time - 7.25))
        counts[:, : min(8, genes_count)] *= np.where(shifted_types[:, None] == 0, 1.15, 0.92)
        local = (xyz * growth + drift) @ orientation + center
        log_x = np.log1p(counts * (10000.0 / np.maximum(counts.sum(axis=1, keepdims=True), 1e-9)))
        return Stage(time, log_x.astype(np.float32), local.astype(np.float32), genes, shifted_types.astype(str))

    s0 = stage(7.25, 0.85, np.array([0.0, 0.0, 0.0]), _rotation(rng))
    s1 = stage(7.5, 1.0, np.array([0.3, -0.2, 0.1]), _rotation(rng))
    s2 = stage(8.0, 1.25, np.array([0.55, -0.1, 0.35]), _rotation(rng))
    return s0, s1, s2, genes


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Grine1 on a synthetic, data-free embryo fixture")
    parser.add_argument("--output-dir", default="demo-output")
    parser.add_argument("--cells", type=int, default=600)
    parser.add_argument("--genes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--max-cells", type=int, default=500)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    early, truth, late, genes = make_fixture(args.cells, args.genes, args.seed)
    pred_x, pred_xyz = predict(early, late, truth.time, config=SolverConfig(z_spacing=None, seed=args.seed), max_cells=args.max_cells)
    save_prediction(out / "grine1_prediction.h5ad", pred_x, pred_xyz, genes, model=MODEL_NAME, setting="synthetic_interp", target_time=truth.time)
    save_prediction(out / "synthetic_target.h5ad", truth.expression, truth.coordinates, genes, model="synthetic-reference", setting="synthetic", target_time=truth.time)
    save_prediction(out / "synthetic_reference.h5ad", early.expression, early.coordinates, genes, model="synthetic-reference", setting="synthetic", target_time=early.time)
    print(f"Created synthetic prediction and reference files in {out.resolve()}")


if __name__ == "__main__":
    main()

