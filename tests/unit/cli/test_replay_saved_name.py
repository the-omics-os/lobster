"""A modality saved under a file name that is not its own name.

The export record lists the save under the modality's name, with the file it hashed
next to it; the notebook writes its output under the file's name. The replay matches
the two by that file, with the catalog off and on, and never more than that.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lobster.cli_internal.commands.light import lamin_commands, replay_commands
from lobster.cli_internal.commands.light.replay_commands import (
    _ReplayRecord,
    _workspace_reference,
)
from tests.unit.cli.test_replay_commands import (
    STEP,
    _adata,
    _clean_env,
    _save,
    _sha,
    _verify_real,
    edit_notebook,
    needs_kernel,
)

MODALITY, SAVED_AS = "pbmc_normalized", "pbmc_clustered"


def _session(tmp_path, monkeypatch):
    """A real session: load a raw file, normalize it, save it as ``SAVED_AS``."""
    from lobster.core.provenance.analysis_ir import AnalysisStep
    from lobster.core.runtime.data_manager import DataManagerV2

    _clean_env(monkeypatch, tmp_path)
    workspace = tmp_path / "workspace"
    source = _adata()
    source.X = np.abs(source.X)
    raw = tmp_path / "raw" / "pbmc_raw.h5ad"
    raw.parent.mkdir(parents=True)
    _save(source, raw)
    manager = DataManagerV2(workspace_path=workspace, auto_scan=False)
    manager.load_modality("pbmc", raw, adapter="transcriptomics_single_cell")
    new = manager.get_modality("pbmc").copy()
    new.X = np.log1p(new.X)
    step = AnalysisStep(
        operation="x", tool_name="normalize_log1p", description="d", library="scanpy",
        code_template=STEP, imports=["import numpy as np"], parameters={},
        parameter_schema={}, input_entities=["adata"], output_entities=["adata"],
        exportable=True,
    )  # fmt: skip
    manager.log_tool_usage("normalize_log1p", {}, "d", ir=step)
    manager.modalities[MODALITY] = new
    manager.save_modality(MODALITY, workspace / "data" / f"{SAVED_AS}.h5ad")
    notebook = Path(manager.export_notebook("nb", "S", filter_strategy="replay"))
    return workspace, notebook, raw


class _Engine:
    """A catalog that knows the session and holds its files by their own names.

    test_replay_catalog has a fuller one, but importing it skips this module where
    the LaminDB packages are not installed.
    """

    def __init__(self, files):
        self.files = files
        self.calls = []

    def begin_replay(self, **fields):
        self.calls.append(("begin", fields))
        return SimpleNamespace(uid="ABCDEFGHIJKLMNOP", session_uid="SESSION")

    def replay_reference_state(self, stem):
        self.calls.append(("reference", stem))
        found = self.files.get(stem)
        return (found, "ok") if found else (None, "none")

    def end_replay(self, status, **fields):
        self.calls.append(("end", {"status": status, **fields}))


def _catalog_on(monkeypatch, workspace):
    """The catalog knows the session and holds the saved file under its own path."""
    engine = _Engine({SAVED_AS: workspace / "data" / f"{SAVED_AS}.h5ad"})
    monkeypatch.setattr(lamin_commands, "_open", lambda *a, **k: engine)
    monkeypatch.setattr(
        replay_commands, "_catalog_record", lambda ws: _ReplayRecord(ws, None)
    )
    return engine


def _out(result):
    return json.loads(result.stdout)


@needs_kernel
def test_the_record_lists_the_save_under_the_modality_name(tmp_path, monkeypatch):
    _, notebook, _ = _session(tmp_path, monkeypatch)
    text = notebook.read_text("utf-8")
    assert f"{MODALITY}.h5ad" in text and f"data/{SAVED_AS}.h5ad" in text
    assert f"'{SAVED_AS}'" in text  # the save cell writes out_<SAVED_AS>.h5ad


@needs_kernel
def test_catalog_off_an_identical_session_is_a_match(tmp_path, monkeypatch):
    workspace, notebook, raw = _session(tmp_path, monkeypatch)
    result = _verify_real(workspace, notebook, raw)
    out = _out(result)
    assert result.exit_code == 0 and out["verdict"] == "MATCH", out


@needs_kernel
def test_catalog_on_an_identical_session_is_a_match(tmp_path, monkeypatch):
    workspace, notebook, raw = _session(tmp_path, monkeypatch)
    engine = _catalog_on(monkeypatch, workspace)
    result = _verify_real(workspace, notebook, raw)
    out = _out(result)
    assert result.exit_code == 0 and out["verdict"] == "MATCH", out
    assert ("reference", SAVED_AS) in engine.calls
    assert not any("not produced by the notebook" in n for n in out["notes"]), out


@needs_kernel
@pytest.mark.parametrize("catalog", [False, True])
def test_an_edited_step_is_a_mismatch(tmp_path, monkeypatch, catalog):
    workspace, notebook, raw = _session(tmp_path, monkeypatch)
    if catalog:
        _catalog_on(monkeypatch, workspace)
    edit_notebook(notebook, STEP + " + 1")
    result = _verify_real(workspace, notebook, raw)
    assert (
        result.exit_code == 1 and _out(result)["verdict"] == "MISMATCH"
    ), result.output


@needs_kernel
def test_a_saved_file_edited_after_the_export_is_refused(tmp_path, monkeypatch):
    workspace, notebook, raw = _session(tmp_path, monkeypatch)
    _save(_adata(shift=9.0), workspace / "data" / f"{SAVED_AS}.h5ad")
    result = _verify_real(workspace, notebook, raw)
    assert result.exit_code == 4 and _out(result)["verdict"] == "REFUSED", result.output


@needs_kernel
@pytest.mark.parametrize("catalog", [False, True])
def test_an_output_under_another_file_name_does_not_cover_the_save(
    tmp_path, monkeypatch, catalog
):
    workspace, notebook, raw = _session(tmp_path, monkeypatch)
    if catalog:
        _catalog_on(monkeypatch, workspace)
    text = notebook.read_text("utf-8")
    assert f"'{SAVED_AS}'" in text
    notebook.write_text(text.replace(f"'{SAVED_AS}'", "'pbmc_other'"), "utf-8")
    result = _verify_real(workspace, notebook, raw)
    out = _out(result)
    assert result.exit_code == 3 and out["verdict"] == "NOT_COMPARED", out
    assert any(
        "not produced by the notebook" in n and f"{MODALITY}.h5ad" in n
        for n in out["notes"]
    ), out["notes"]


def test_two_entries_saved_under_the_same_file_name_are_not_matched(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "data").mkdir(parents=True)
    _save(_adata(), workspace / "data" / f"{SAVED_AS}.h5ad")
    _save(_adata(shift=1.0), workspace / f"{SAVED_AS}.h5ad")
    recorded = {
        f"{MODALITY}.h5ad": _sha(workspace / "data" / f"{SAVED_AS}.h5ad"),
        "other.h5ad": _sha(workspace / f"{SAVED_AS}.h5ad"),
    }
    paths = {
        f"{MODALITY}.h5ad": f"data/{SAVED_AS}.h5ad",
        "other.h5ad": f"{SAVED_AS}.h5ad",
    }
    assert _workspace_reference(workspace, SAVED_AS, recorded, paths) == (
        None,
        "unrecorded",
    )
    del recorded["other.h5ad"], paths["other.h5ad"]
    assert _workspace_reference(workspace, SAVED_AS, recorded, paths) == (
        workspace / "data" / f"{SAVED_AS}.h5ad",
        "ok",
    )
