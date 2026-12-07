"""save_workspace and load_workspace are a pair: a workspace saved by name loads
back by name. Saves land under data/<name> (the local backend writes there);
load used to read only <name> at the workspace root and restored nothing."""

import json

import anndata as ad
import numpy as np
import pytest

from lobster.core.runtime.data_manager import DataManagerV2


def _counts():
    return ad.AnnData(np.arange(12, dtype=np.float32).reshape(3, 4))


def test_a_saved_workspace_loads_back(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("counts", _counts())

    saved = dm.save_workspace("analysis")

    assert (saved / "counts.h5ad").is_file()
    assert (saved / ".session.json").is_file()
    fresh = DataManagerV2(workspace_path=tmp_path / "ws")
    result = fresh.load_workspace("analysis")
    assert result["loaded"] == ["counts"]
    assert result["errors"] == []
    assert result["session_metadata"]["active_modalities"] == ["counts"]
    np.testing.assert_array_equal(fresh.modalities["counts"].X, _counts().X)


def test_restore_session_by_workspace_name_restores_a_saved_workspace(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("counts", _counts())
    dm.save_workspace("analysis")

    fresh = DataManagerV2(workspace_path=tmp_path / "ws")
    result = fresh.restore_session("all", workspace_name="analysis")

    assert result["restored"] == ["counts"]
    np.testing.assert_array_equal(fresh.modalities["counts"].X, _counts().X)


def test_resaving_a_loaded_modality_warns_and_keeps_its_file(tmp_path):
    """A loaded file is never overwritten; the skipped edit must not be silent."""
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("counts", _counts())
    saved = dm.save_workspace("analysis")
    before = (saved / "counts.h5ad").read_bytes()

    fresh = DataManagerV2(workspace_path=tmp_path / "ws")
    fresh.load_workspace("analysis")
    changed = fresh.modalities["counts"].to_memory()
    changed.X = changed.X * 2
    fresh.modalities["counts"] = changed
    with pytest.warns(UserWarning) as caught:
        fresh.save_workspace("analysis")

    skipped = [str(w.message) for w in caught if "not re-saved" in str(w.message)]
    assert skipped == [
        "Modality 'counts' not re-saved: it was loaded from this workspace; "
        "save it under a new modality name to keep changes"
    ]
    assert (saved / "counts.h5ad").read_bytes() == before


def test_a_workspace_saved_by_an_earlier_version_loads(tmp_path):
    """Earlier saves put the files in data/<name> and the session file in <name>."""
    ws = tmp_path / "ws"
    (ws / "data" / "analysis").mkdir(parents=True)
    _counts().write_h5ad(ws / "data" / "analysis" / "counts.h5ad")
    (ws / "analysis").mkdir()
    (ws / "analysis" / ".session.json").write_text(
        json.dumps({"workspace_name": "analysis", "active_modalities": ["counts"]})
    )

    result = DataManagerV2(workspace_path=ws).load_workspace("analysis")

    assert result["loaded"] == ["counts"]
    assert result["session_metadata"]["active_modalities"] == ["counts"]
