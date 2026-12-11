"""prepare_ml_features computes the selection it names, or refuses."""

import sys

import numpy as np

from lobster.core.tool_contract.protocol import REFUSED_PREFIX

AGENT = "machine_learning_expert"


def _counts(make_class):
    adata = make_class(n=60, p=40)
    adata.X = np.abs(np.round(adata.X * 3)).astype(np.float32)
    return adata


def _prepare(run_tool, dm, **args):
    return run_tool(
        AGENT,
        dm,
        "prepare_ml_features",
        modality_name="cls",
        n_features=5,
        save_result=False,
        **args,
    )


def test_hvg_without_scanpy_refused(dm, run_tool, make_class, monkeypatch):
    dm.store_modality("cls", _counts(make_class))
    monkeypatch.setitem(sys.modules, "scanpy", None)
    reply, status = _prepare(run_tool, dm, feature_selection="highly_variable")
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "lobster-ml[singlecell]" in reply
    assert "cls_ml_features" not in dm.list_modalities()


def test_pca_without_scanpy_gives_components(dm, run_tool, make_class, monkeypatch):
    dm.store_modality("cls", _counts(make_class))
    monkeypatch.setitem(sys.modules, "scanpy", None)
    reply, status = _prepare(run_tool, dm, feature_selection="pca")
    assert status == "success", reply
    out = dm.get_modality("cls_ml_features")
    assert list(out.var_names) == [f"PC{i}" for i in range(1, 6)]


def test_unknown_option_refused(dm, run_tool, make_class):
    dm.store_modality("cls", _counts(make_class))
    reply, status = _prepare(run_tool, dm, feature_selection="variance")
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "highly_variable" in reply
    assert "cls_ml_features" not in dm.list_modalities()


def test_marker_genes_without_ranks_refused(dm, run_tool, make_class):
    dm.store_modality("cls", _counts(make_class))
    reply, status = _prepare(run_tool, dm, feature_selection="marker_genes")
    assert status == "error"
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "rank_genes_groups" in reply
    assert "cls_ml_features" not in dm.list_modalities()
