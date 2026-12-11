"""Auto-save of a modality spilled to disk keeps the save rules of a resident one.

A modality beyond the memory budget is spilled to an h5ad and reloaded on
access. Auto-save copies a spill file to the modality's snapshot. That copy must
never overwrite a file this session loaded, and spilling must not make a changed
modality look saved.
"""

import anndata as ad
import numpy as np
import pytest

from lobster.core.runtime.data_manager import AUTOSAVE_NOT_SAVED_PREFIX, DataManagerV2

pytestmark = pytest.mark.unit


@pytest.fixture
def dm(tmp_path):
    manager = DataManagerV2(workspace_path=tmp_path, enable_provenance=False)
    manager.data_dir.mkdir(parents=True, exist_ok=True)
    return manager


def _spill(dm, name):
    with dm._state_lock:
        assert dm._spill_modality(name) is not None
    assert name in dm._modality_spilled


def _loaded(dm, file_name, as_name, shape):
    """A file this session loaded, as modality ``as_name``."""
    path = dm.data_dir / file_name
    ad.AnnData(X=np.zeros(shape)).write_h5ad(path)
    dm.store_modality(as_name, ad.read_h5ad(path))
    dm._record_input(path, as_name)
    return path


def test_a_spilled_autosave_never_overwrites_a_loaded_file(dm):
    loaded = _loaded(dm, "x_autosave.h5ad", "protected", (3, 2))
    before = loaded.read_bytes()
    dm.store_modality("x", ad.AnnData(X=np.ones((7, 2))))
    _spill(dm, "x")

    result = dm.auto_save_state()

    assert loaded.read_bytes() == before
    assert (
        f"{AUTOSAVE_NOT_SAVED_PREFIX}Modality 'x': its file is a loaded input" in result
    )
    assert "x" in dm._modality_dirty  # not saved, so still unsaved


def test_a_spilled_autosave_still_updates_its_own_loaded_snapshot(dm):
    snapshot = _loaded(dm, "x_autosave.h5ad", "x", (3, 2))
    dm.store_modality("x", ad.AnnData(X=np.ones((7, 2))))
    _spill(dm, "x")

    result = dm.auto_save_state()

    assert ad.read_h5ad(snapshot).shape == (7, 2)
    assert not [r for r in result if r.startswith(AUTOSAVE_NOT_SAVED_PREFIX)]


def test_a_spilled_and_restored_change_is_still_auto_saved(dm):
    dm.store_modality("x", ad.AnnData(X=np.ones((4, 3))))
    dm.auto_save_state()
    snapshot = dm.data_dir / "x_autosave.h5ad"
    assert ad.read_h5ad(snapshot).shape == (4, 3)

    dm.store_modality("x", ad.AnnData(X=np.ones((7, 3))))  # changed since the save
    _spill(dm, "x")
    assert dm.get_modality("x").shape == (7, 3)  # restored from the spill

    dm.auto_save_state()

    assert ad.read_h5ad(snapshot).shape == (7, 3)


def test_a_spill_copied_to_its_snapshot_counts_as_saved(dm):
    dm.store_modality("x", ad.AnnData(X=np.ones((7, 3))))
    _spill(dm, "x")
    dm.auto_save_state()  # copies the spill file to the snapshot
    assert "x" not in dm._modality_dirty
    assert dm.get_modality("x").shape == (7, 3)

    result = dm.auto_save_state()

    assert "Skipped 1 unchanged modalities" in result
    assert ad.read_h5ad(dm.data_dir / "x_autosave.h5ad").shape == (7, 3)
