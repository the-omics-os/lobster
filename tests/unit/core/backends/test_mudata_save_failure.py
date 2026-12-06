"""A failed MuDataBackend.save must not destroy the file it was replacing."""

from unittest.mock import patch

import anndata
import mudata
import numpy as np
import pytest

from lobster.core.backends.mudata_backend import MuDataBackend


def _mdata(n_obs: int) -> mudata.MuData:
    rna = anndata.AnnData(X=np.ones((n_obs, 3), dtype=np.float32))
    rna.obs_names = [f"cell_{i}" for i in range(n_obs)]
    rna.var_names = ["g1", "g2", "g3"]
    return mudata.MuData({"rna": rna})


def _truncate_then_fail(path, mdata, **kwargs):
    # Like a real write that dies part-way: the target is opened and truncated.
    with open(path, "wb") as handle:
        handle.write(b"partial")
    raise OSError("disk full")


def test_failed_save_keeps_existing_file(tmp_path):
    backend = MuDataBackend(base_path=tmp_path)
    backend.save(_mdata(4), "data.h5mu")

    with patch.object(mudata, "write_h5mu", side_effect=_truncate_then_fail):
        with pytest.raises(ValueError, match="disk full"):
            backend.save(_mdata(9), "data.h5mu")

    assert (tmp_path / "data.h5mu").exists()
    assert backend.load("data.h5mu").n_obs == 4


def test_failed_save_leaves_no_partial_file(tmp_path):
    backend = MuDataBackend(base_path=tmp_path)

    with patch.object(mudata, "write_h5mu", side_effect=_truncate_then_fail):
        with pytest.raises(ValueError, match="disk full"):
            backend.save(_mdata(4), "data.h5mu")

    assert list(tmp_path.iterdir()) == []


def test_save_replaces_existing_file(tmp_path):
    backend = MuDataBackend(base_path=tmp_path)
    backend.save(_mdata(4), "data.h5mu")
    backend.save(_mdata(9), "data.h5mu")

    assert backend.load("data.h5mu").n_obs == 9
    assert not [p for p in tmp_path.iterdir() if ".lobster-h5mu-" in p.name]
