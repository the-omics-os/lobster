"""The scVI tool passes its arguments through, and refuses data it cannot train on."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

AGENT = "machine_learning_expert"


def _counts(make_class):
    adata = make_class(n=64, p=12)
    adata.X = np.abs(np.round(np.asarray(adata.X) * 2 + 10)).astype(np.float32)
    return adata


@pytest.fixture(autouse=True)
def _scvi_available(monkeypatch):
    """The tool asks the service whether scVI is available; the fake modules are what it trains with."""
    from lobster.services.analysis.scvi_embedding_service import (
        ScviEmbeddingService,
    )

    monkeypatch.setattr(
        ScviEmbeddingService,
        "check_availability",
        lambda self: {"ready_for_scvi": True},
    )
    monkeypatch.setattr(
        ScviEmbeddingService, "setup_device", lambda self, force_cpu=False: "cpu"
    )
    # The import check needs real modules; only the training tests fake them.
    real_import = ScviEmbeddingService._import_scvi_dependencies
    monkeypatch.setattr(
        ScviEmbeddingService,
        "_import_scvi_dependencies",
        lambda self: (
            object()
            if "scvi" in sys.modules and sys.modules["scvi"]
            else real_import(self)
        ),
    )


def _fake_scvi(monkeypatch):
    """Stand-in scvi and torch modules that record what the tool passes."""
    setup = MagicMock()
    model = MagicMock()
    model.get_latent_representation.return_value = np.zeros((64, 30))
    model_cls = MagicMock(return_value=model)
    model_cls.setup_anndata = setup
    scvi = SimpleNamespace(
        model=SimpleNamespace(SCVI=model_cls),
        settings=SimpleNamespace(verbosity=0),
    )
    monkeypatch.setitem(sys.modules, "scvi", scvi)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    return SimpleNamespace(setup=setup, model_cls=model_cls, model=model)


def test_args_reach_model(dm, run_tool, make_class, monkeypatch):
    fake = _fake_scvi(monkeypatch)
    dm.store_modality("cls", _counts(make_class))
    reply, status = run_tool(
        AGENT,
        dm,
        "train_scvi_embedding",
        modality_name="cls",
        n_latent=30,
        n_hidden=256,
        dropout_rate=0.3,
        batch_size=64,
        max_epochs=3,
    )
    assert status == "success", reply
    kwargs = fake.model_cls.call_args.kwargs
    assert kwargs["n_latent"] == 30
    assert kwargs["n_hidden"] == 256
    assert kwargs["dropout_rate"] == 0.3
    assert fake.model.train.call_args.kwargs["batch_size"] == 64


def test_log_data_refused(dm, run_tool, make_class, monkeypatch):
    _fake_scvi(monkeypatch)
    adata = _counts(make_class)
    adata.X = np.log1p(adata.X) - 2.0  # negative, non-integer: log-scaled data
    dm.store_modality("cls", adata)
    reply, status = run_tool(
        AGENT, dm, "train_scvi_embedding", modality_name="cls", max_epochs=1
    )
    assert status == "error", reply
    assert "layer='counts'" in reply
    assert "X_scvi" not in dm.get_modality("cls").obsm


def test_counts_layer_used(dm, run_tool, make_class, monkeypatch):
    fake = _fake_scvi(monkeypatch)
    adata = _counts(make_class)
    adata.layers["counts"] = np.asarray(adata.X).copy()
    adata.X = np.log1p(np.asarray(adata.X))  # X is log data, counts are in a layer
    dm.store_modality("cls", adata)
    reply, status = run_tool(
        AGENT,
        dm,
        "train_scvi_embedding",
        modality_name="cls",
        layer="counts",
        max_epochs=1,
    )
    assert status == "success", reply
    assert fake.setup.call_args.kwargs["layer"] == "counts"


def test_install_hint_names_lobster_ml(monkeypatch):
    from lobster.services.analysis.scvi_embedding_service import (
        ScviEmbeddingService,
    )

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "scvi", None)
    service = ScviEmbeddingService.__new__(ScviEmbeddingService)
    service.model = None
    service.availability_info = {
        "ready_for_scvi": False,
        "torch_available": False,
        "scvi_available": False,
        "hardware_recommendation": {"device": "cpu", "info": "cpu", "command": ""},
    }
    with pytest.raises(ImportError, match=r"lobster-ml\[ml\]"):
        service._import_scvi_dependencies()
