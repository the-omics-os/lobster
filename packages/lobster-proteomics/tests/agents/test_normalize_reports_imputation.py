"""normalize_proteomics_data says which imputation it ran and records it.

When the tool imputes before it normalizes, the reply names the method and the
number of values filled, and provenance holds the imputation step before the
normalization step, so the exported notebook replays both in order.
"""

import anndata as ad
import numpy as np
import pytest

proteomics = pytest.importorskip("lobster.agents.proteomics.proteomics_expert")

from lobster.testing.provenance_replay import (  # noqa: E402
    RecordingDataManager,
    factory_tools,
    replay_ir,
)


def _log_values_with_two_gaps():
    rng = np.random.default_rng(3)
    X = rng.normal(22, 1, size=(8, 30))
    X[0, 5] = np.nan
    X[3, 9] = np.nan
    adata = ad.AnnData(X=X)
    adata.obs_names = [f"s{i}" for i in range(8)]
    adata.var_names = [f"P{j}" for j in range(30)]
    return adata


def _normalize(source, handle_missing):
    dm = RecordingDataManager({"x": source.copy()})
    tools = factory_tools(proteomics.proteomics_expert, proteomics.__name__, dm)
    reply = tools["normalize_proteomics_data"].invoke(
        {
            "modality_name": "x",
            "platform_type": "affinity",
            "normalization_method": "median",
            "log_transform": False,
            "handle_missing": handle_missing,
        }
    )
    return dm, reply


def test_knn_imputation_is_reported_and_replayed_before_normalization():
    source = _log_values_with_two_gaps()
    dm, reply = _normalize(source, "impute_knn")

    assert "No imputation applied" not in reply
    assert "- Imputation applied: knn" in reply
    assert "- Values imputed: 2" in reply

    steps = [c.ir for c in dm.calls_for("normalize_proteomics_data")]
    assert [ir.operation for ir in steps] == [
        "proteomics.preprocessing.impute_missing_values",
        "proteomics.preprocessing.normalize_intensities",
    ]
    imputed = replay_ir(steps[0], adata=source.copy())["adata_imputed"]
    normalized = replay_ir(steps[1], adata=imputed)["adata_norm"]
    np.testing.assert_allclose(
        np.asarray(normalized.X), np.asarray(dm.get_modality("x_normalized").X)
    )
