from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from grine1.data import save_prediction
from grine1.solver import (
    SolverConfig,
    _right_handed_pca,
    _row_barycenters,
    predict,
    predict_global_residual,
)
from grine1.synthetic import make_fixture


def test_prediction_writer_caps_cells_deterministically_and_preserves_alignment(tmp_path):
    genes = ("g1", "g2", "g3")
    expression = np.arange(24, dtype=np.float32).reshape(8, 3) / 10.0
    expression[:, 0] = np.arange(8, dtype=np.float32) / 10.0
    coordinates = np.column_stack(
        (np.arange(8), np.arange(8) * 2, np.arange(8) * -1)
    ).astype(np.float32)

    paths = (tmp_path / "first.h5ad", tmp_path / "second.h5ad")
    for path in paths:
        save_prediction(
            path,
            expression,
            coordinates,
            genes,
            model="Grine1",
            setting="test",
            target_time=7.5,
            max_cells=5,
            selection_seed=41,
        )

    first = ad.read_h5ad(paths[0])
    second = ad.read_h5ad(paths[1])
    assert first.n_obs == 5
    assert first.n_vars == 3
    assert first.var_names.tolist() == list(genes)
    assert sparse.isspmatrix_csr(first.X)
    assert first.X.dtype == np.float32
    assert first.obsm["spatial_3D"].dtype == np.float32
    np.testing.assert_array_equal(first.X.toarray(), second.X.toarray())
    np.testing.assert_array_equal(first.obsm["spatial_3D"], second.obsm["spatial_3D"])
    np.testing.assert_allclose(first.X.toarray()[:, 0] * 10.0, first.obsm["spatial_3D"][:, 0])
    assert first.uns["source_n_obs"] == 8
    assert first.uns["selected_n_obs"] == 5
    assert first.uns["cell_selection"] == "uniform_without_replacement_seed_41"


def test_prediction_writer_rejects_invalid_cap_and_negative_values(tmp_path):
    genes = ("g1", "g2")
    expression = np.ones((4, 2), dtype=np.float32)
    coordinates = np.ones((4, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="max_cells"):
        save_prediction(
            tmp_path / "bad-cap.h5ad", expression, coordinates, genes,
            model="Grine1", setting="test", target_time=7.5, max_cells=1,
        )

    expression[0, 0] = -0.1
    with pytest.raises(ValueError, match="non-negative"):
        save_prediction(
            tmp_path / "negative.h5ad", expression, coordinates, genes,
            model="Grine1", setting="test", target_time=7.5,
        )


def test_prediction_writer_leaves_small_inputs_unchanged(tmp_path):
    genes = ("g1", "g2")
    expression = np.ones((4, 2), dtype=np.float32)
    coordinates = np.arange(12, dtype=np.float32).reshape(4, 3)
    path = tmp_path / "unchanged.h5ad"

    save_prediction(
        path, expression, coordinates, genes,
        model="Grine1", setting="test", target_time=7.5, max_cells=10,
    )
    result = ad.read_h5ad(path)
    assert result.n_obs == 4
    assert result.uns["source_n_obs"] == 4
    assert result.uns["selected_n_obs"] == 4
    assert "cell_selection" not in result.uns


def test_pca_frame_is_right_handed():
    rng = np.random.default_rng(4)
    points = rng.normal(size=(80, 3))
    canonical, center, axes = _right_handed_pca(points)

    assert np.linalg.det(axes) > 0.0
    np.testing.assert_allclose(canonical, (points - center) @ axes, atol=1e-6)


def test_soft_coupling_barycenters_are_row_normalized():
    plan = np.array([[0.75, 0.25], [0.2, 0.8]], dtype=np.float64)
    values = np.array([[0.0, 2.0], [4.0, 6.0]], dtype=np.float64)

    result = _row_barycenters(plan, values)
    np.testing.assert_allclose(result, [[1.0, 3.0], [3.2, 5.2]])


def test_soft_ot_prediction_has_finite_contract_and_normalized_rows():
    earlier, _, later, genes = make_fixture(cells=64, genes_count=12, seed=11)
    expression, coordinates = predict(
        earlier,
        later,
        7.5,
        config=SolverConfig(z_spacing=None, seed=11),
        max_cells=32,
    )

    assert expression.shape == (32, len(genes))
    assert coordinates.shape == (32, 3)
    assert np.isfinite(expression).all()
    assert np.isfinite(coordinates).all()
    assert np.min(expression) >= 0.0
    np.testing.assert_allclose(np.expm1(expression).sum(axis=1), 10_000.0, rtol=2e-4)


def test_global_residual_output_can_be_capped_by_prediction_writer(tmp_path):
    early, _, later, genes = make_fixture(cells=64, genes_count=12, seed=12)
    expression, coordinates = predict_global_residual(
        early, later, 7.5, strength=0.5, z_spacing=None,
    )
    path = tmp_path / "residual.h5ad"
    save_prediction(
        path, expression, coordinates, genes,
        model="Grine1", setting="test", target_time=7.5, max_cells=24,
    )

    result = ad.read_h5ad(path)
    assert result.n_obs == 24
    assert result.n_vars == len(genes)
    assert np.isfinite(result.obsm["spatial_3D"]).all()
    assert result.X.data.size == 0 or result.X.data.min() >= 0.0
