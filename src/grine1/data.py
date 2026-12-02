"""Input validation and AnnData I/O for Task 2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class Stage:
    """One MERFISH snapshot. Expression is stored in the source log1p scale."""

    time: float
    expression: np.ndarray
    coordinates: np.ndarray
    genes: tuple[str, ...]
    cell_types: np.ndarray | None = None


def read_gene_panel(path: str | Path) -> list[str]:
    genes = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    genes = [gene for gene in genes if gene]
    if not genes or len(genes) != len(set(genes)):
        raise ValueError(f"Gene panel must contain unique, non-empty names: {path}")
    return genes


def _dense_float32(matrix) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    result = np.asarray(matrix, dtype=np.float32)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Expression must be a finite two-dimensional matrix")
    if np.min(result, initial=0.0) < -1e-6:
        raise ValueError("Task 2 expression must be non-negative log-normalized values")
    return result


def load_stage(path: str | Path, time: float, genes: Sequence[str]) -> Stage:
    """Read an authorized local .h5ad and select genes in the board's exact order."""
    try:
        import anndata as ad
    except ImportError as exc:
        raise RuntimeError("Install project dependencies first: pip install -e .") from exc

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    panel = tuple(genes)
    if len(panel) != len(set(panel)):
        raise ValueError("Requested gene panel has duplicate names")
    data = ad.read_h5ad(path)
    var_names = [str(x) for x in data.var_names]
    if len(var_names) != len(set(var_names)):
        raise ValueError(f"Duplicate var_names in {path}")
    positions = {gene: i for i, gene in enumerate(var_names)}
    missing = [gene for gene in panel if gene not in positions]
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} board genes: {missing[:8]}")
    expression = _dense_float32(data.X[:, [positions[g] for g in panel]])
    if "spatial_3D" not in data.obsm:
        raise ValueError(f'{path} is missing obsm["spatial_3D"]')
    coordinates = np.asarray(data.obsm["spatial_3D"], dtype=np.float32)
    if coordinates.ndim != 2 or coordinates.shape[1] < 3:
        raise ValueError(f'{path} obsm["spatial_3D"] must have at least 3 columns')
    coordinates = coordinates[:, :3]
    if len(expression) != len(coordinates) or not np.isfinite(coordinates).all():
        raise ValueError("Expression and spatial coordinates must have matching finite rows")
    if len(expression) < 2:
        raise ValueError("Each stage must contain at least two cells")
    labels = None
    if "celltype" in data.obs:
        labels = data.obs["celltype"].astype(str).to_numpy()
    return Stage(float(time), expression, coordinates, panel, labels)


def save_prediction(
    path: str | Path,
    expression: np.ndarray,
    coordinates: np.ndarray,
    genes: Sequence[str],
    *,
    model: str,
    setting: str,
    target_time: float,
    max_cells: int | None = None,
    selection_seed: int = 17,
) -> None:
    """Write a scorer-facing .h5ad, uniformly sub-sampling above the requested cap."""
    try:
        import anndata as ad
        import pandas as pd
        from scipy import sparse
    except ImportError as exc:
        raise RuntimeError("Install project dependencies first: pip install -e .") from exc

    expression = np.asarray(expression, dtype=np.float32)
    coordinates = np.asarray(coordinates, dtype=np.float32)
    if expression.ndim != 2 or expression.shape[1] != len(genes):
        raise ValueError("Prediction expression shape does not match the ordered gene panel")
    if coordinates.shape != (expression.shape[0], 3):
        raise ValueError("Prediction coordinates must have shape [n_cells, 3]")
    if not np.isfinite(expression).all() or np.min(expression, initial=0.0) < -1e-6:
        raise ValueError("Prediction expression must be finite and non-negative")
    if not np.isfinite(coordinates).all():
        raise ValueError("Prediction coordinates must be finite")

    source_n_obs = int(expression.shape[0])
    if max_cells is not None:
        if isinstance(max_cells, bool) or not isinstance(max_cells, (int, np.integer)) or max_cells < 2:
            raise ValueError("max_cells must be an integer of at least two")
        if source_n_obs > max_cells:
            rng = np.random.default_rng(selection_seed)
            selected = np.sort(rng.choice(source_n_obs, size=max_cells, replace=False))
            expression = expression[selected]
            coordinates = coordinates[selected]

    obs = {"cell_id": [f"{model}_{i:06d}" for i in range(len(expression))]}
    adata = ad.AnnData(
        X=sparse.csr_matrix(expression),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(list(genes), name="gene")),
    )
    adata.obsm["spatial_3D"] = coordinates
    adata.uns["model"] = model
    adata.uns["setting"] = setting
    adata.uns["target_time"] = float(target_time)
    adata.uns["source_n_obs"] = source_n_obs
    adata.uns["selected_n_obs"] = int(expression.shape[0])
    if source_n_obs > expression.shape[0]:
        adata.uns["cell_selection"] = f"uniform_without_replacement_seed_{int(selection_seed)}"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path, compression="gzip")

