"""Counts survive normalization, PCA, clustering and pseudobulk aggregation."""

import json
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import sparse

from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
from lobster.agents.transcriptomics.transcriptomics_expert import transcriptomics_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.services.analysis.clustering_service import ClusteringError, ClusteringService
from lobster.services.quality.preprocessing_service import PreprocessingService
from lobster.testing.provenance_replay import factory_tools, replay_ir
from lobster.utils.deviance import calculate_deviance

CLUSTER_KWARGS = dict(n_features=64, n_pcs=10, n_neighbors=10, batch_correction=False)
FIXTURE = Path(__file__).parent / "fixtures" / "clustering_marker_reference.json"


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _cells(as_sparse=False):
    rng = np.random.default_rng(9)
    matrix = rng.poisson(3, (72, 96)).astype(float)
    for group in range(3):
        matrix[group * 24 : (group + 1) * 24, group * 24 : (group + 1) * 24] += 12
    return ad.AnnData(
        X=sparse.csr_matrix(matrix) if as_sparse else matrix,
        obs=pd.DataFrame(
            {"donor": np.repeat([f"D{i}" for i in range(6)], 12), "batch": ["a", "b"] * 36},
            index=[f"c{i}" for i in range(72)],
        ),
        var=pd.DataFrame(index=[f"G{i}" for i in range(96)]),
    )


def _normalized(as_sparse):
    result = _cells(as_sparse)
    result.raw = result.copy()
    result.layers["counts"] = result.X.copy()
    sc.pp.normalize_total(result, target_sum=10000)
    sc.pp.log1p(result)
    return result


@pytest.mark.parametrize("as_sparse", [False, True])
def test_preprocessing_writes_counts_layer(as_sparse):
    source = _cells(as_sparse)

    result, _, ir = PreprocessingService().filter_and_normalize_cells(
        source, min_genes_per_cell=1, min_cells_per_gene=1
    )

    assert "counts" in result.layers
    np.testing.assert_array_equal(_dense(result.layers["counts"]), _dense(source.X))
    helpers = {}
    exec("\n".join(ir.helper_code), helpers)  # nosec B102 # runs code the test generated itself
    replayed = replay_ir(ir, adata=source.copy(), **helpers)["adata"]
    np.testing.assert_array_equal(_dense(replayed.layers["counts"]), _dense(source.X))


@pytest.mark.parametrize("as_sparse", [False, True])
def test_preprocessing_preserves_existing_raw_genes(as_sparse):
    source = _cells(as_sparse)
    matrix = _dense(source.X).copy()
    matrix[:, 0] = 0
    source.X = sparse.csr_matrix(matrix) if as_sparse else matrix
    source.raw = source.copy()

    result, _, ir = PreprocessingService().filter_and_normalize_cells(
        source, min_genes_per_cell=1, min_cells_per_gene=1
    )

    assert result.n_vars == source.n_vars - 1
    np.testing.assert_array_equal(_dense(result.raw.X), matrix)
    assert result.raw.var_names.tolist() == source.var_names.tolist()
    helpers = {}
    exec("\n".join(ir.helper_code), helpers)  # nosec B102 # runs code the test generated itself
    replayed = replay_ir(ir, adata=source.copy(), **helpers)["adata"]
    np.testing.assert_array_equal(_dense(replayed.raw.X), matrix)


@pytest.mark.parametrize("as_sparse", [False, True])
def test_pca_preserves_existing_raw(as_sparse):
    source = _normalized(as_sparse)

    result, _, ir = ClusteringService().run_pca(source, n_comps=10)

    np.testing.assert_array_equal(_dense(result.raw.X), _dense(source.raw.X))
    np.testing.assert_array_equal(_dense(result.layers["counts"]), _dense(source.raw.X))
    replayed = replay_ir(ir, adata=source.copy())["adata"]
    np.testing.assert_array_equal(_dense(replayed.raw.X), _dense(source.raw.X))


@pytest.mark.parametrize("as_sparse", [False, True])
def test_full_clustering_preserves_existing_raw(as_sparse):
    source = _cells(as_sparse)
    source.raw = source.copy()

    result, _, ir = ClusteringService().cluster_and_visualize(source, **CLUSTER_KWARGS)

    np.testing.assert_array_equal(_dense(result.raw.X), _dense(source.raw.X))
    np.testing.assert_array_equal(_dense(result.layers["counts"]), _dense(source.X))
    assert result.uns["rank_genes_groups"]["params"]["use_raw"] is False
    replayed = replay_ir(ir, adata=source.copy())["adata"]
    np.testing.assert_array_equal(_dense(replayed.raw.X), _dense(source.raw.X))
    np.testing.assert_array_equal(
        replayed.uns["rank_genes_groups"]["names"], result.uns["rank_genes_groups"]["names"]
    )


@pytest.mark.parametrize("as_sparse", [False, True])
@pytest.mark.parametrize("logged_marker", [False, True])
def test_full_clustering_refuses_logged_x(as_sparse, logged_marker, tmp_path):
    source = _normalized(as_sparse)
    if not logged_marker:
        source.uns.pop("log1p")
    with pytest.raises(ClusteringError, match="use_rep='X_pca'"):
        ClusteringService().cluster_and_visualize(source, **CLUSTER_KWARGS)

    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("cells", source)
    tools = factory_tools(
        transcriptomics_expert, "lobster.agents.transcriptomics.transcriptomics_expert", dm
    )
    reply = tools["cluster_cells"].invoke({"modality_name": "cells", "save_result": False})
    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "use_rep='X_pca'" in refusal.why, reply
    assert list(dm.list_modalities()) == ["cells"]
    assert not [a for a in dm.provenance.activities if a["type"] == "cluster_cells"]


def test_batch_path_normalizes_once_and_selects_on_counts():
    source = _cells()
    source.raw = source.copy()
    with patch.object(sc.pp, "log1p", wraps=sc.pp.log1p) as log:
        result, _, ir = ClusteringService().cluster_and_visualize(
            source, n_features=64, n_pcs=10, n_neighbors=10,
            batch_correction=True, skip_steps=["marker_genes"]
        )

    assert log.call_count == 2  # once per batch, never again on their logged output
    np.testing.assert_allclose(result.var["deviance_score"], calculate_deviance(source.X))
    expected = source.copy()
    sc.pp.normalize_total(expected, target_sum=10000)
    sc.pp.log1p(expected)
    expected = expected[result.obs_names].copy()
    np.testing.assert_allclose(result.X, expected.X)
    np.testing.assert_array_equal(result.layers["counts"], source[result.obs_names].X)
    np.testing.assert_array_equal(result.raw.X, result.layers["counts"])
    replayed = replay_ir(ir, adata=source.copy())["adata"]
    np.testing.assert_allclose(replayed.X, result.X)
    np.testing.assert_array_equal(replayed.layers["counts"], result.layers["counts"])
    np.testing.assert_array_equal(replayed.raw.X, result.raw.X)


# The reference markers were recorded with the versions in uv.lock. Other versions
# of these libraries can order tied genes differently, so the comparison runs only
# on the locked versions (a frozen install). When the lock moves one of them, this
# test runs against the new versions and the reference is recorded again.
REFERENCE_LIBRARIES = (
    "anndata",
    "igraph",
    "leidenalg",
    "numba",
    "numpy",
    "pandas",
    "scanpy",
    "scikit-learn",
    "scipy",
)
LOCK = Path(__file__).resolve().parents[4] / "uv.lock"


def _off_lock():
    import tomllib
    from importlib.metadata import PackageNotFoundError, version

    if not LOCK.is_file():
        return ["no uv.lock"]
    locked = {
        p["name"]: p.get("version")
        for p in tomllib.loads(LOCK.read_text())["package"]
        if p["name"] in REFERENCE_LIBRARIES
    }
    off = []
    for name in REFERENCE_LIBRARIES:
        try:
            found = version(name)
        except PackageNotFoundError:
            found = None
        if found != locked.get(name):
            off.append(f"{name} {found} (locked {locked.get(name)})")
    return off


def test_no_prior_raw_marker_names_order_and_lfcs_stay_equal():
    off = _off_lock()
    if off:
        pytest.skip("not the locked versions: " + ", ".join(off))
    source = _cells()
    result, _, _ = ClusteringService().cluster_and_visualize(source, **CLUSTER_KWARGS)
    expected = json.loads(FIXTURE.read_text())
    ranking = result.uns["rank_genes_groups"]
    assert list(ranking["names"].dtype.names) == expected["groups"]
    for group in expected["groups"]:
        assert ranking["names"][group].tolist() == expected["names"][group]
        np.testing.assert_array_equal(ranking["logfoldchanges"][group], expected["lfcs"][group])


def test_standard_tool_chain_keeps_counts_for_pseudobulk(tmp_path):
    source = _cells()
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("cells", source)
    parent = factory_tools(
        transcriptomics_expert, "lobster.agents.transcriptomics.transcriptomics_expert", dm
    )
    reply = parent["filter_and_normalize"].invoke(
        {"modality_name": "cells", "min_genes_per_cell": 1, "min_cells_per_gene": 1, "save_result": False}
    )
    assert parse_tool_error(reply) is None, reply
    normalized = "cells_filtered_normalized"
    reply = parent["run_pca"].invoke({"modality_name": normalized, "n_comps": 10})
    assert parse_tool_error(reply) is None, reply
    pca_name = normalized + "_pca"
    reply = parent["cluster_cells"].invoke(
        {"modality_name": pca_name, "use_rep": "X_pca", "n_pcs": 10, "save_result": False}
    )
    assert parse_tool_error(reply) is None, reply
    clustered_name = pca_name + "_clustered"
    for name in (normalized, pca_name, clustered_name):
        data = dm.get_modality(name)
        np.testing.assert_array_equal(_dense(data.layers["counts"]), source.X)
        np.testing.assert_array_equal(_dense(data.raw.X), source.X)
    de = factory_tools(de_analysis_expert, "lobster.agents.transcriptomics.de_analysis_expert", dm)
    reply = de["create_pseudobulk_matrix"].invoke(
        {"modality_name": clustered_name, "sample_col": "donor", "celltype_col": "leiden", "min_cells": 2, "min_genes": 0, "save_result": False}
    )
    assert parse_tool_error(reply) is None, reply
    aggregated = dm.get_modality(clustered_name + "_pseudobulk")
    clustered = dm.get_modality(clustered_name)
    for i, row in enumerate(aggregated.obs.itertuples()):
        mask = (clustered.obs["donor"] == row.sample_id) & (clustered.obs["leiden"] == row.cell_type)
        np.testing.assert_array_equal(aggregated.X[i], source.X[mask.to_numpy()].sum(axis=0))
