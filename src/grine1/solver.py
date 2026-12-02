"""Joint expression/geometry trajectory prediction with rigid OT registration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .data import Stage


@dataclass(frozen=True)
class SolverConfig:
    geometry_weight: float = 0.65
    entropy: float = 0.05
    pca_components: int = 24
    registration_steps: int = 3
    z_spacing: float | None = 14.0
    extrapolation_damping: float = 0.25
    seed: int = 17


def _right_handed_pca(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - center, full_matrices=False)
    axes = vt.T
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    return (points - center) @ axes, center, axes


def _prepare_coordinates(points: np.ndarray, z_spacing: float | None) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).copy()
    if z_spacing is not None and z_spacing > 0:
        planes = np.unique(np.round(points[:, 2], decimals=4))
        gaps = np.diff(planes)
        gaps = gaps[gaps > 1e-4]
        if gaps.size:
            step = float(np.median(gaps))
            if step > 0:
                points[:, 2] *= z_spacing / step
    canonical, _, _ = _right_handed_pca(points)
    return canonical


def _expression_embedding(log_expression: np.ndarray, components: int) -> np.ndarray:
    """Low-rank embedding used only in the matching cost, not the output."""
    counts = np.expm1(np.maximum(log_expression.astype(np.float64), 0.0))
    counts = np.log1p(counts)
    counts -= counts.mean(axis=0, keepdims=True)
    k = max(1, min(components, counts.shape[0] - 1, counts.shape[1]))
    u, s, _ = np.linalg.svd(counts, full_matrices=False)
    embedding = u[:, :k] * s[:k]
    scale = np.sqrt(np.mean(np.sum(embedding * embedding, axis=1))) + 1e-8
    return embedding / scale


def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.sum(a * a, axis=1)[:, None]
    bb = np.sum(b * b, axis=1)[None, :]
    return np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0)


def _normalize_cost(cost: np.ndarray) -> np.ndarray:
    positive = cost[cost > 1e-12]
    scale = float(np.median(positive)) if positive.size else 1.0
    return cost / max(scale, 1e-8)


def _sinkhorn(cost: np.ndarray, entropy: float, iterations: int = 160) -> np.ndarray:
    """Balanced entropic OT in log space with uniform cell masses."""
    n, m = cost.shape
    eps = max(float(entropy), 1e-4)
    log_kernel = -cost / eps
    log_a = np.full(n, -np.log(n), dtype=np.float64)
    log_b = np.full(m, -np.log(m), dtype=np.float64)
    f = np.zeros(n, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64)
    for _ in range(iterations):
        f = log_a - logsumexp(log_kernel + g[None, :], axis=1)
        g = log_b - logsumexp(log_kernel + f[:, None], axis=0)
    plan = np.exp(log_kernel + f[:, None] + g[None, :])
    total = plan.sum()
    if not np.isfinite(total) or total <= 0:
        raise FloatingPointError("OT solver produced an invalid coupling")
    return plan / total


def _kabsch(source: np.ndarray, target: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # ``weights`` is the dense OT plan. Keep it as a matrix rather than
    # expanding every one of its n*m edges into repeated point arrays.
    weights = np.maximum(weights, 0.0)
    weights /= weights.sum() + 1e-12
    source_mean = weights.sum(axis=1) @ source
    target_mean = weights.sum(axis=0) @ target
    covariance = (source - source_mean).T @ weights @ (target - target_mean)
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    translation = target_mean - source_mean @ rotation
    return rotation, translation


def _register(
    source: Stage,
    target: Stage,
    config: SolverConfig,
    rng: np.random.Generator,
    max_match_cells: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return source coordinates transformed into the target's canonical frame and its OT plan."""
    xs = _prepare_coordinates(source.coordinates, config.z_spacing)
    xt = _prepare_coordinates(target.coordinates, config.z_spacing)
    es = _expression_embedding(source.expression, config.pca_components)
    et = _expression_embedding(target.expression, config.pca_components)
    if len(xs) > max_match_cells:
        si = np.sort(rng.choice(len(xs), max_match_cells, replace=False))
    else:
        si = np.arange(len(xs))
    if len(xt) > max_match_cells:
        ti = np.sort(rng.choice(len(xt), max_match_cells, replace=False))
    else:
        ti = np.arange(len(xt))
    src, dst = xs[si], xt[ti]
    exp_src, exp_dst = es[si], et[ti]
    rotation = np.eye(3)
    translation = np.zeros(3)
    plan = None
    gw = float(np.clip(config.geometry_weight, 0.0, 1.0))
    for _ in range(max(1, config.registration_steps)):
        moved = src @ rotation + translation
        spatial_cost = _normalize_cost(_sqdist(moved, dst))
        expression_cost = _normalize_cost(_sqdist(exp_src, exp_dst))
        cost = gw * spatial_cost + (1.0 - gw) * expression_cost
        cost -= cost.min()
        plan = _sinkhorn(cost, config.entropy)
        rot, trans = _kabsch(src, dst, plan)
        rotation, translation = rot, trans
    # Final coupling is recomputed after the final rigid update.
    moved = src @ rotation + translation
    spatial_cost = _normalize_cost(_sqdist(moved, dst))
    expression_cost = _normalize_cost(_sqdist(exp_src, exp_dst))
    cost = gw * spatial_cost + (1.0 - gw) * expression_cost
    cost -= cost.min()
    plan = _sinkhorn(cost, config.entropy)
    return xs @ rotation + translation, plan, si, ti


def _pair_sample(plan: np.ndarray, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    flat = np.maximum(plan.ravel(), 0)
    flat /= flat.sum()
    selected = rng.choice(flat.size, size=count, replace=True, p=flat)
    return np.unravel_index(selected, plan.shape)


def predict(
    earlier: Stage,
    later: Stage,
    target_time: float,
    *,
    config: SolverConfig | None = None,
    max_cells: int = 1500,
    extrapolate: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict a snapshot between two stages or project the later-stage velocity forward."""
    config = config or SolverConfig()
    if earlier.genes != later.genes:
        raise ValueError("Stages must use the same exact ordered gene panel")
    if later.time <= earlier.time:
        raise ValueError("Stages must be supplied in strictly increasing time order")
    if max_cells < 2:
        raise ValueError("max_cells must be at least two")
    rng = np.random.default_rng(config.seed)
    later_in_earlier, coupling, later_sample, earlier_sample = _register(
        later, earlier, config, rng, max_match_cells=min(2000, max_cells)
    )
    n = max_cells
    ii, jj = _pair_sample(coupling, n, rng)
    # The coupling indexes the exact subsamples used while constructing its cost.
    later_ids = later_sample[ii]
    earlier_ids = earlier_sample[jj]
    # Geometry is expressed in a single reflection-free canonical frame.
    early_xyz = _prepare_coordinates(earlier.coordinates, config.z_spacing)[earlier_ids]
    late_xyz = later_in_earlier[later_ids]
    late_log = later.expression[later_ids].astype(np.float64)
    early_log = earlier.expression[earlier_ids].astype(np.float64)

    if extrapolate:
        factor = (target_time - later.time) / (later.time - earlier.time)
        factor = max(0.0, float(factor))
        projection = max(0.0, factor) * max(0.0, config.extrapolation_damping)
        xyz = late_xyz + projection * (late_xyz - early_xyz)
        latest_counts = np.expm1(np.maximum(late_log, 0.0))
        earlier_counts = np.expm1(np.maximum(early_log, 0.0))
        counts = latest_counts + projection * (latest_counts - earlier_counts)
        counts = np.maximum(counts, 0.0)
    else:
        alpha = (target_time - earlier.time) / (later.time - earlier.time)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("Interpolation target must lie between the supplied stages")
        xyz = (1.0 - alpha) * early_xyz + alpha * late_xyz
        early_counts = np.expm1(np.maximum(early_log, 0.0))
        late_counts = np.expm1(np.maximum(late_log, 0.0))
        counts = (1.0 - alpha) * early_counts + alpha * late_counts
    log_expression = np.log1p(np.maximum(counts, 0.0)).astype(np.float32)
    return log_expression, xyz.astype(np.float32)

