"""Harmony without harmonypy: Windows users are told it needs WSL 2.

The batch-integration extra declares harmonypy only off Windows (it has no
Windows build), so on Windows the service runs without it and must say why.
"""

import os
import subprocess  # nosec B404 # runs this interpreter on a fixed import check
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.services.analysis import enhanced_singlecell_service as module
from lobster.services.analysis.enhanced_singlecell_service import (
    EnhancedSingleCellService,
    SingleCellError,
)


@pytest.fixture
def batched():
    rng = np.random.default_rng(0)
    adata = ad.AnnData(
        X=rng.poisson(3, size=(40, 20)).astype(np.float32),
        obs=pd.DataFrame(
            {"batch": ["a"] * 20 + ["b"] * 20}, index=[f"c{i}" for i in range(40)]
        ),
    )
    # PCA is already there, so nothing runs before the Harmony branch.
    adata.obsm["X_pca"] = rng.normal(size=(40, 5))
    return adata


@pytest.fixture
def no_harmonypy(monkeypatch):
    monkeypatch.setattr(module, "HARMONY_AVAILABLE", False)


def test_windows_names_wsl2(no_harmonypy, monkeypatch, batched):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(SingleCellError) as raised:
        EnhancedSingleCellService().integrate_batches(
            batched, "batch", method="harmony", n_pcs=5
        )
    assert "WSL 2" in str(raised.value)
    assert "pip install" not in str(raised.value)


def test_elsewhere_keeps_the_install_hint(no_harmonypy, monkeypatch, batched):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(SingleCellError, match="batch-integration"):
        EnhancedSingleCellService().integrate_batches(
            batched, "batch", method="harmony", n_pcs=5
        )


def test_service_imports_without_harmonypy():
    code = (
        "import sys; sys.modules['harmonypy'] = None\n"
        "from lobster.services.analysis import enhanced_singlecell_service as m\n"
        "assert m.HARMONY_AVAILABLE is False\n"
    )
    done = subprocess.run(  # nosec B603
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
