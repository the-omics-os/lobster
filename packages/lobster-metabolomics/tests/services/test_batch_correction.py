"""Batch correction runs the method it names, or refuses."""

import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.services.quality.metabolomics_preprocessing_service import (
    MetabolomicsPreprocessingService,
)

N_FEATURES = 6


def _run(n_batches=2, per_batch=21, qc_every=3, batch_step=1.74, drift=3.0, seed=0):
    """Injections in run order; QC every ``qc_every``-th; intensity drifts up to
    ``drift``-fold within each batch, and batch b is ``batch_step ** b`` higher."""
    rng = np.random.default_rng(seed)
    base = rng.lognormal(10, 0.5, N_FEATURES)
    rows, obs = [], []
    for b in range(n_batches):
        for i in range(per_batch):
            trend = 1 + (drift - 1) * i / (per_batch - 1)
            noise = rng.lognormal(0, 0.02, N_FEATURES)
            rows.append(base * trend * batch_step**b * noise)
            obs.append(
                {
                    "batch": f"b{b}",
                    "sample_type": "QC" if i % qc_every == 0 else "sample",
                    "group": "a" if i % 2 else "b",
                }
            )
    index = [f"r{i}" for i in range(len(rows))]
    return ad.AnnData(
        X=np.array(rows),
        obs=pd.DataFrame(obs, index=index),
        var=pd.DataFrame(index=[f"f{j}" for j in range(N_FEATURES)]),
    )


def _qc_log_median(adata, batch):
    qc = (adata.obs["sample_type"] == "QC") & (adata.obs["batch"] == batch)
    return np.median(np.log2(np.asarray(adata.X)[qc.values]), axis=0)


def _qc_slope(adata, batch):
    qc = ((adata.obs["sample_type"] == "QC") & (adata.obs["batch"] == batch)).values
    order = np.arange(adata.n_obs)[qc]
    values = np.log2(np.asarray(adata.X)[qc])
    return np.array([np.polyfit(order, values[:, j], 1)[0] for j in range(N_FEATURES)])


def test_a_combat_error_is_a_failure_not_a_fallback(dm, tools, monkeypatch):
    sc = pytest.importorskip("scanpy")

    def broken(*args, **kwargs):
        raise RuntimeError("combat broke")

    monkeypatch.setattr(sc.pp, "combat", broken)
    dm.store_modality("m", _run())
    reply = tools["correct_batch_effects"].invoke(
        {"modality_name": "m", "batch_key": "batch", "method": "combat"}
    )
    assert reply.startswith("Tool error (failed)"), reply
    assert "combat broke" in reply
    assert "m_batch_corrected" not in dm.list_modalities()


def test_combat_without_scanpy_is_refused_naming_it(dm, tools, monkeypatch):
    monkeypatch.setitem(sys.modules, "scanpy", None)
    dm.store_modality("m", _run())
    reply = tools["correct_batch_effects"].invoke(
        {"modality_name": "m", "batch_key": "batch", "method": "combat"}
    )
    assert reply.startswith("Tool error (refused)"), reply
    assert "scanpy" in reply
    assert "m_batch_corrected" not in dm.list_modalities()


def test_qc_rlsc_with_too_few_qc_per_batch_is_refused(dm, tools):
    dm.store_modality("m", _run(per_batch=10, qc_every=5))  # 2 QC per batch
    reply = tools["correct_batch_effects"].invoke(
        {"modality_name": "m", "batch_key": "batch", "method": "qc_rlsc"}
    )
    assert reply.startswith("Tool error (refused)"), reply
    assert "median_centering" in reply
    assert "m_batch_corrected" not in dm.list_modalities()


def test_qc_rlsc_corrects_drift_within_a_single_batch():
    adata = _run(n_batches=1)
    assert _qc_slope(adata, "b0").min() > 0.04
    out, stats, _ = MetabolomicsPreprocessingService().correct_batch_effects(
        adata, batch_key="batch", method="qc_rlsc"
    )
    assert stats["correction_performed"] is True
    assert np.abs(_qc_slope(out, "b0")).max() < 0.01


@pytest.mark.parametrize("method", ["combat", "median_centering"])
def test_between_batch_methods_refuse_one_batch(dm, tools, method):
    dm.store_modality("m", _run(n_batches=1))
    reply = tools["correct_batch_effects"].invoke(
        {"modality_name": "m", "batch_key": "batch", "method": method}
    )
    assert reply.startswith("Tool error (refused)"), reply
    assert "m_batch_corrected" not in dm.list_modalities()


def test_qc_rlsc_aligns_the_batches():
    adata = _run(n_batches=2)
    step = _qc_log_median(adata, "b1") - _qc_log_median(adata, "b0")
    assert step.min() > 0.7
    out, _, _ = MetabolomicsPreprocessingService().correct_batch_effects(
        adata, batch_key="batch", method="qc_rlsc"
    )
    step = _qc_log_median(out, "b1") - _qc_log_median(out, "b0")
    assert np.abs(step).max() < 0.05


def test_a_group_nested_in_batch_is_refused(dm, tools):
    adata = _run(n_batches=2)
    adata.obs["group"] = adata.obs["batch"].map({"b0": "ctrl", "b1": "case"})
    dm.store_modality("m", adata)
    reply = tools["correct_batch_effects"].invoke(
        {
            "modality_name": "m",
            "batch_key": "batch",
            "method": "median_centering",
            "group_column": "group",
        }
    )
    assert reply.startswith("Tool error (refused)"), reply
    assert "confounded" in reply


def test_qc_rlsc_reads_the_injection_order_column():
    adata = _run(n_batches=1)
    adata.obs["injection_order"] = list(range(adata.n_obs - 1, -1, -1))
    shuffled = adata[np.random.default_rng(0).permutation(adata.n_obs)].copy()
    by_row = MetabolomicsPreprocessingService().correct_batch_effects(
        shuffled, batch_key="batch", method="qc_rlsc"
    )[0]
    by_column = MetabolomicsPreprocessingService().correct_batch_effects(
        shuffled,
        batch_key="batch",
        method="qc_rlsc",
        run_order_column="injection_order",
    )[0]

    # Row order is wrong for the shuffled table; the stated order is right.
    def spread(out):
        study = (out.obs["sample_type"] == "sample").to_numpy()
        return np.log2(np.asarray(out.X)[study]).std(axis=0).max()

    assert spread(by_column) < 0.1
    assert spread(by_row) > 0.2


def test_a_missing_or_non_numeric_run_order_column_is_refused(dm, tools):
    dm.store_modality("m", _run(n_batches=1))
    reply = tools["correct_batch_effects"].invoke(
        {
            "modality_name": "m",
            "batch_key": "batch",
            "method": "qc_rlsc",
            "run_order_column": "injection_order",
        }
    )
    assert reply.startswith("Tool error (refused)")
    assert "injection_order" in reply


def test_qc_rlsc_uses_the_row_order_unless_a_column_is_named(dm, tools):
    dm.store_modality("m", _run(n_batches=1))
    reply = tools["correct_batch_effects"].invoke(
        {"modality_name": "m", "batch_key": "batch", "method": "qc_rlsc"}
    )
    assert not reply.startswith("Tool error"), reply
    assert "- Run order: row order" in reply
