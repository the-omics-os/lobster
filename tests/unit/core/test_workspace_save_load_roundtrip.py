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


def test_resaving_loaded_modalities_warns_once_and_keeps_their_files(tmp_path):
    """A loaded file is never overwritten; one warning per save names every
    modality skipped, so an edit to one of them is not lost silently."""
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("counts", _counts())
    dm.store_modality("other", _counts())
    saved = dm.save_workspace("analysis")
    before = {n: (saved / f"{n}.h5ad").read_bytes() for n in ("counts", "other")}

    fresh = DataManagerV2(workspace_path=tmp_path / "ws")
    fresh.load_workspace("analysis")
    fresh.store_modality("added", _counts())
    with pytest.warns(UserWarning) as caught:
        fresh.save_workspace("analysis")

    skipped = [str(w.message) for w in caught if "re-saved" in str(w.message)]
    assert skipped == [
        "Not re-saved (loaded from this workspace): counts, other. To keep "
        "edits to any of them, save under a new modality name."
    ]
    assert {n: (saved / f"{n}.h5ad").read_bytes() for n in before} == before
    assert (saved / "added.h5ad").is_file()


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
