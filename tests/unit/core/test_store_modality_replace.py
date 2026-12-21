"""store_modality's overwrite rule and the modality errors.

A name that exists (in memory, spilled, or listed by the attached backend) is
replaced only when the caller lets it be: ``replace=False`` refuses before
anything changes, ``True`` replaces, and ``None`` (the default) still replaces
but logs one warning unless the call updates the modality in place.
"""

import copy
import json
import logging
import pickle  # nosec B403 # round-trips an object the test created
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.runtime.data_manager import RecordedInputError as DMRecordedInputError
from lobster.core.runtime.modality_errors import (
    ModalityError,
    ModalityNotFound,
    ModalityStoreRefused,
    RecordedInputError,
    StoredName,
)

pytestmark = pytest.mark.unit

REFUSED = (
    "A modality named 'pbmc' already exists. Store under a new name, "
    "or replace it on purpose."
)


def _adata(seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    return ad.AnnData(X=rng.random((4, 3)))


class _Backend:
    """Lists and accepts modalities; holds no data."""

    def __init__(self, names=()):
        self.names = set(names)
        self.ingested = []

    def exists(self, name):
        return name in self.names

    def list_modalities(self):
        return [SimpleNamespace(name=n) for n in sorted(self.names)]

    def ingest_anndata(self, name, adata):
        self.ingested.append((name, adata))
        self.names.add(name)


@pytest.fixture
def dm(tmp_path):
    return DataManagerV2(workspace_path=tmp_path, enable_provenance=False)


def _warnings(caplog):
    return [r for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize("replace", [None, False, True])
def test_new_name_is_stored_and_not_replaced(dm, caplog, replace):
    stored = dm.store_modality("pbmc", _adata(), replace=replace)

    assert isinstance(stored, StoredName)
    assert stored == "pbmc" and stored.replaced is False
    assert "pbmc" in dm.modalities
    assert _warnings(caplog) == []


@pytest.mark.parametrize("replace", [None, True])
def test_in_place_update_replaces_without_a_warning(dm, caplog, replace):
    dm.store_modality("pbmc", _adata(0))
    update = _adata(1)
    caplog.clear()

    stored = dm.store_modality("pbmc", update, parent_name="pbmc", replace=replace)

    assert stored.replaced is True
    assert dm.modalities["pbmc"] is update
    assert _warnings(caplog) == []


@pytest.mark.parametrize("parent_name", [None, "raw"])
def test_replace_true_replaces_without_a_warning(dm, caplog, parent_name):
    dm.store_modality("raw", _adata(2))
    dm.store_modality("pbmc", _adata(0))
    new = _adata(1)
    caplog.clear()

    stored = dm.store_modality("pbmc", new, parent_name=parent_name, replace=True)

    assert stored.replaced is True
    assert dm.modalities["pbmc"] is new
    assert _warnings(caplog) == []


@pytest.mark.parametrize("parent_name", [None, "raw"])
def test_default_still_replaces_and_warns_once(dm, caplog, parent_name):
    dm.store_modality("raw", _adata(2))
    dm.store_modality("pbmc", _adata(0))
    new = _adata(1)
    caplog.clear()

    stored = dm.store_modality("pbmc", new, parent_name=parent_name)

    assert stored.replaced is True
    assert dm.modalities["pbmc"] is new
    warned = _warnings(caplog)
    assert len(warned) == 1 and "'pbmc'" in warned[0].getMessage()


@pytest.mark.parametrize("parent_name", [None, "pbmc", "raw"])
def test_replace_false_refuses_and_changes_nothing(dm, parent_name):
    dm.store_modality("raw", _adata(2))
    kept = _adata(0)
    dm.store_modality("pbmc", kept)
    kept_uns = copy.deepcopy(dict(kept.uns))
    new = _adata(1)
    dm._modality_dirty.discard("pbmc")  # clean, so marking it dirty would show
    dirty = set(dm._modality_dirty)

    with pytest.raises(ModalityStoreRefused) as refused:
        dm.store_modality("pbmc", new, parent_name=parent_name, replace=False)

    assert str(refused.value) == REFUSED
    assert refused.value.reason == "exists"
    assert refused.value.modality_name == "pbmc"
    assert dm.modalities["pbmc"] is kept
    assert dict(kept.uns) == kept_uns
    assert dict(new.uns) == {}  # no lineage attached to the caller's object
    assert dm._modality_dirty == dirty


class _Pool:
    def __init__(self):
        self.calls = []

    def share(self, name, adata, names):
        self.calls.append(name)
        return 0


def test_a_refusal_leaves_the_store_log_pool_and_files_alone(dm):
    dm.store_modality("pbmc", _adata(0))
    dm._stored_since_log = []
    dm._buffer_pool = pool = _Pool()
    dirty = set(dm._modality_dirty)

    with pytest.raises(ModalityStoreRefused):
        dm.store_modality("pbmc", _adata(1), replace=False, auto_save=True)

    assert dm._stored_since_log == [] and pool.calls == []
    assert dm._modality_dirty == dirty
    assert not (dm.data_dir / "pbmc.h5ad").exists()


def _autosaved_shape(dm, name):
    dm.auto_save_state(force=True)
    return ad.read_h5ad(dm.data_dir / f"{name}_autosave.h5ad").shape


def test_replacing_a_spilled_modality_saves_the_new_data(dm):
    dm.store_modality("pbmc", ad.AnnData(X=np.ones((4, 3))))
    with dm._state_lock:
        assert dm._spill_modality("pbmc") is not None
    assert "pbmc" in dm._modality_spilled

    dm.store_modality("pbmc", ad.AnnData(X=np.ones((7, 3))), replace=True)

    assert _autosaved_shape(dm, "pbmc") == (7, 3)
    assert dm.get_modality("pbmc").shape == (7, 3)


@pytest.mark.parametrize("parent_name", [None, "pbmc"])
def test_a_replaced_modality_never_reuses_the_old_source_file(dm, parent_name):
    source = dm.data_dir / "pbmc_source.h5ad"
    source.parent.mkdir(parents=True, exist_ok=True)
    ad.AnnData(X=np.ones((4, 3))).write_h5ad(source)
    dm.store_modality("pbmc", ad.read_h5ad(source))
    dm._modality_sources["pbmc"] = source  # as if loaded from it, unmodified
    dm._modality_dirty.discard("pbmc")

    dm.store_modality(
        "pbmc", ad.AnnData(X=np.ones((7, 3))), parent_name=parent_name, replace=True
    )
    assert _autosaved_shape(dm, "pbmc") == (7, 3)
    with dm._state_lock:  # clean now, so a spill may reuse a file it knows
        assert dm._spill_modality("pbmc") is not None

    assert dm.get_modality("pbmc").shape == (7, 3)


def test_a_spilled_name_exists(dm):
    dm.store_modality("pbmc", _adata(0))
    with dm._state_lock:
        assert dm._spill_modality("pbmc") is not None
    spilled = dict(dm._modality_spilled)
    spill_bytes = spilled["pbmc"].read_bytes()
    new = _adata()

    with pytest.raises(ModalityStoreRefused):
        dm.store_modality("pbmc", new, replace=False)

    assert "pbmc" not in dm.modalities
    assert dm._modality_spilled == spilled
    assert spilled["pbmc"].read_bytes() == spill_bytes
    assert dict(new.uns) == {}


def test_a_backend_only_name_exists(dm):
    backend = _Backend(["pbmc"])
    dm._modality_backend = backend

    with pytest.raises(ModalityStoreRefused):
        dm.store_modality("pbmc", _adata(), replace=False)
    assert backend.ingested == []

    new = _adata()
    stored = dm.store_modality("pbmc", new, replace=True)
    assert stored.replaced is True
    assert len(backend.ingested) == 1
    assert backend.ingested[0][0] == "pbmc" and backend.ingested[0][1] is new


def test_a_returned_name_passed_back_in_saves_to_h5ad(dm):
    parent = dm.store_modality("sample", _adata(0))
    child = dm.store_modality("sample_filtered", _adata(1), parent_name=parent)
    path = dm.save_modality("sample_filtered", "sample_filtered.h5ad")
    assert ad.read_h5ad(path).uns["lineage"]["parent_modality"] == "sample"

    dm.store_modality(child, ad.AnnData(X=np.ones((7, 3))), replace=True)
    path = dm.save_modality("sample_filtered", "sample_filtered_2.h5ad")
    assert ad.read_h5ad(path).shape == (7, 3)
    assert all(type(n) is str for n in dm.list_modalities())


def test_the_exists_refusal_comes_before_the_recorded_input_refusal(dm):
    source = dm.data_dir / "pbmc.h5ad"
    source.parent.mkdir(parents=True, exist_ok=True)
    _adata(0).write_h5ad(source)
    loaded = ad.read_h5ad(source)
    dm.store_modality("pbmc", loaded)
    dm._record_input(source, "pbmc")  # as if loaded from data/pbmc.h5ad
    before = source.read_bytes()

    with pytest.raises(ModalityStoreRefused):
        dm.store_modality("pbmc", _adata(1), replace=False, auto_save=True)
    with pytest.raises(RecordedInputError):
        dm.store_modality("pbmc", _adata(1), replace=True, auto_save=True)

    assert dm.modalities["pbmc"] is loaded and source.read_bytes() == before


def test_recorded_input_error_is_reparented_and_still_caught():
    assert DMRecordedInputError is RecordedInputError
    error = RecordedInputError("text")  # the old one-argument form still builds
    assert str(error) == "text" and error.reason == "recorded_input"
    for caught in (ValueError, RecordedInputError, ModalityError):
        with pytest.raises(caught):
            raise RecordedInputError("text")


def test_errors_keep_their_fields_through_pickle():
    error = ModalityNotFound(
        "Modality 'x' not found", modality_name="x", loaded=("a", "b")
    )
    copy = pickle.loads(pickle.dumps(error))  # nosec B301 # round-trips an object the test created
    assert str(copy) == "Modality 'x' not found"
    assert (copy.modality_name, copy.reason, copy.loaded) == (
        "x",
        "not_found",
        ("a", "b"),
    )


def test_stored_name_behaves_as_the_plain_name():
    stored = StoredName("pbmc", replaced=True)

    assert stored == "pbmc" and hash(stored) == hash("pbmc")
    assert {stored: 1}["pbmc"] == 1
    assert json.dumps(stored) == json.dumps("pbmc")
    assert f"{stored}" == "pbmc" and repr(stored) == repr("pbmc")
    copy = pickle.loads(pickle.dumps(stored))  # nosec B301 # round-trips an object the test created
    assert copy == "pbmc" and copy.replaced is True


@pytest.mark.parametrize(
    "call",
    [
        lambda dm: dm.get_modality("missing"),
        lambda dm: dm.materialize_modality("missing"),
        lambda dm: dm.ensure_in_memory("missing"),
        lambda dm: dm.remove_modality("missing"),
        lambda dm: dm.get_quality_metrics("missing"),
        lambda dm: dm.set_current_dataset("missing"),
    ],
)
def test_not_found_names_what_is_loaded(dm, tmp_path, call):
    dm.store_modality("pbmc", _adata())
    dm._modality_spilled["old"] = tmp_path / "old.h5ad"

    with pytest.raises(ModalityNotFound) as missing:
        call(dm)

    assert str(missing.value) == "Modality 'missing' not found"
    assert missing.value.reason == "not_found"
    assert missing.value.modality_name == "missing"
    assert missing.value.loaded == ("old", "pbmc")
    assert isinstance(missing.value, ValueError)


def test_not_found_with_a_backend_lists_its_names(dm):
    dm._modality_backend = _Backend(["cold"])

    with pytest.raises(ModalityNotFound) as missing:
        dm.get_modality("missing")

    assert missing.value.loaded == ("cold",)
