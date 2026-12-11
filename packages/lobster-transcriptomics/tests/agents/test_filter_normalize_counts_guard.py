"""filter_and_normalize refuses values that are already normalized when no raw counts are kept."""

import anndata as ad
import numpy as np
import pytest

import lobster.agents.transcriptomics.transcriptomics_expert as te
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.provenance_replay import factory_tools

ARGS = {"min_genes_per_cell": 1, "min_cells_per_gene": 1, "max_mito_percent": 100}


def _counts():
    return np.random.default_rng(0).poisson(2, (200, 50)).astype(np.float32)


def _session(tmp_path, adata):
    adata.obs_names = [f"c{i}" for i in range(adata.n_obs)]
    adata.var_names = [f"G{i}" for i in range(adata.n_vars)]
    dm = DataManagerV2(workspace_path=tmp_path / "ws", auto_scan=False)
    dm.store_modality("s", adata)
    return dm, factory_tools(te.transcriptomics_expert, te.__name__, dm)


def _logged(marked):
    adata = ad.AnnData(np.log1p(_counts()))
    if marked:
        adata.uns["log1p"] = {"base": None}
    return adata


@pytest.mark.parametrize("marked", [True, False], ids=["log1p_marker", "no_marker"])
def test_logged_values_without_counts_are_refused(tmp_path, marked):
    dm, tools = _session(tmp_path, _logged(marked))
    modalities = list(dm.list_modalities())
    activities = len(dm.provenance.activities)

    reply = tools["filter_and_normalize"].invoke({"modality_name": "s", **ARGS})

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "counts modality" in refusal.next_step
    assert list(dm.list_modalities()) == modalities
    assert len(dm.provenance.activities) == activities


@pytest.mark.parametrize("keep", ["layer", "raw"])
def test_normalized_values_with_kept_counts_start_from_the_counts(tmp_path, keep):
    counts = _counts()
    adata = _logged(marked=True)
    if keep == "layer":
        adata.layers["counts"] = counts.copy()
    else:
        adata.raw = ad.AnnData(counts.copy())
    dm, tools = _session(tmp_path, adata)

    reply = tools["filter_and_normalize"].invoke({"modality_name": "s", **ARGS})

    assert parse_tool_error(reply) is None, reply
    result = dm.get_modality(dm.list_modalities()[-1])
    expected = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    np.testing.assert_allclose(np.asarray(result.X), expected, rtol=1e-5)
