"""Regression tests: an exported notebook never promises more than it does.

One test group per finding:

- parameters the notebook does not read are not offered, and overrides the
  notebook does not define are refused (instead of silently doing nothing);
- a step whose generated code does not parse fails the export;
- the fallback save keeps the in-memory data and records what it could not write;
- failed steps are refused in replay mode and listed in the default mode;
- the export mode and "verification: not run" are stated, and the CLI passes
  the requested mode through.
"""

import ast
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import anndata
import nbformat
import numpy as np
import pandas as pd
import pytest

from lobster.core.data_manager_v2 import DataManagerV2
from lobster.core.notebooks.executor import NotebookExecutor
from lobster.core.notebooks.exporter import NotebookExporter
from lobster.core.provenance.analysis_ir import AnalysisStep, ParameterSpec
from lobster.core.provenance.provenance import ProvenanceTracker


def _adata():
    return anndata.AnnData(
        X=np.ones((4, 3)),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(4)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(3)]),
    )


@pytest.fixture
def data_manager():
    dm = Mock(spec=DataManagerV2)
    dm.modalities = {"m": _adata()}
    workspace = Path(tempfile.mkdtemp())
    dm.workspace_dir = workspace
    dm.workspace_path = workspace
    return dm


def _step(template, parameters=None, injectable=()):
    parameters = parameters or {}
    return AnalysisStep(
        operation="test.step",
        tool_name="test_step",
        description="test step",
        library="scanpy",
        code_template=template,
        imports=[],
        parameters=parameters,
        parameter_schema={
            name: ParameterSpec(
                param_type=type(value).__name__,
                papermill_injectable=name in injectable,
                default_value=value,
                required=False,
                description=name,
            )
            for name, value in parameters.items()
        },
        exportable=True,
    )


def _export(data_manager, *steps, mode="successful", failed=()):
    tracker = ProvenanceTracker()
    for index, step in enumerate(steps):
        tracker.create_activity(activity_type=f"step_{index}", agent="test", ir=step)
    for activity_type in failed:
        tracker.create_activity(activity_type=activity_type, agent="test")
        tracker.activities[-1]["error"] = "boom"
    exporter = NotebookExporter(tracker, data_manager)
    path = exporter.export("nb", filter_strategy=mode)
    with open(path) as handle:
        return path, nbformat.read(handle, as_version=4)


def _parameters_cell(notebook):
    return next(c for c in notebook.cells if "parameters" in c.metadata.get("tags", []))


# --- parameters that do nothing are not offered ----------------------------


def test_baked_in_setting_is_not_offered_as_a_parameter(data_manager):
    """target_sum is written into the step code, so overriding it would do nothing."""
    step = _step(
        "adata.uns['target_sum'] = {{ target_sum }}",
        {"target_sum": 10000.0},
        injectable={"target_sum"},
    )
    _, notebook = _export(data_manager, step)
    source = _parameters_cell(notebook).source

    assert "target_sum =" not in source
    assert "input_data = 'dataset.h5ad'" in source
    assert "random_seed" not in source  # nothing reads it


def test_setting_the_code_reads_is_offered_as_a_python_literal(data_manager):
    step = _step(
        "label = {{ label | repr }}\nadata.uns['label'] = label_override",
        {"label_override": 'it\'s "quoted"'},
        injectable={"label_override"},
    )
    step.parameters["label"] = "x"
    _, notebook = _export(data_manager, step)
    source = _parameters_cell(notebook).source

    assignment = next(
        line for line in source.splitlines() if line.startswith("label_override =")
    )
    value = ast.literal_eval(assignment.split("=", 1)[1].strip())
    assert value == 'it\'s "quoted"'


def _input_file():
    path = Path(tempfile.mkdtemp()) / "in.h5ad"
    _adata().write_h5ad(path)
    return path


@patch("lobster.core.notebooks.executor.papermill")
def test_runner_refuses_override_the_notebook_does_not_define(papermill, data_manager):
    step = _step(
        "adata.uns['target_sum'] = {{ target_sum }}",
        {"target_sum": 10000.0},
        injectable={"target_sum"},
    )
    path, _ = _export(data_manager, step)
    executor = NotebookExecutor(data_manager)

    result = executor.execute(path, _input_file(), parameters={"target_sum": 5000.0})

    assert result["status"] == "validation_failed"
    assert "target_sum" in result["errors"][0]
    papermill.execute_notebook.assert_not_called()


@patch("lobster.core.notebooks.executor.papermill")
def test_runner_passes_defined_override(papermill, data_manager):
    path, _ = _export(data_manager, _step("adata.uns['x'] = 1"))
    executor = NotebookExecutor(data_manager)

    result = executor.execute(path, _input_file(), parameters={"output_prefix": "b"})

    assert result["status"] == "success"
    assert (
        papermill.execute_notebook.call_args.kwargs["parameters"]["output_prefix"]
        == "b"
    )


# --- a cell that does not parse fails the export ----------------------------


def test_syntax_error_fails_the_export_and_writes_no_notebook(data_manager):
    step = _step("adata.uns['x'] = (1,")

    with pytest.raises(ValueError, match="not valid Python"):
        _export(data_manager, step)

    assert not (data_manager.workspace_path / "notebooks" / "nb.ipynb").exists()


@pytest.mark.parametrize("activity_type", ["load_dataset", "save_dataset"])
def test_unrenderable_load_or_save_fails_the_export(data_manager, activity_type):
    """Like an analysis step, a load or save whose code cannot be written stops
    the export instead of being replaced by the stock cell."""
    tracker = ProvenanceTracker()
    bad = _step("adata = read({{ missing.attr }})")
    tracker.create_activity(
        activity_type=activity_type,
        agent="test",
        parameters={"name": "m"},
        ir=bad,
    )
    tracker.create_activity(
        activity_type="step_0", agent="test", ir=_step("adata.uns['x'] = 1")
    )

    with pytest.raises(ValueError, match="Failed to render IR for test.step"):
        NotebookExporter(tracker, data_manager).export("nb")

    assert not (data_manager.workspace_path / "notebooks" / "nb.ipynb").exists()


# --- the fallback save keeps data and records the loss ----------------------


def test_fallback_save_keeps_live_data_and_records_unwritten_keys(
    data_manager, monkeypatch, capsys
):
    # Without the session writer (lobster not importable) the cell's fallback runs.
    monkeypatch.setitem(sys.modules, "lobster.core.backends.h5ad_backend", None)
    _, notebook = _export(data_manager, _step("adata.uns['x'] = 1"))
    save_cell = next(
        c.source for c in notebook.cells if c.source.startswith("# Save processed data")
    )
    adata = _adata()
    adata.uns["fine"] = 1
    adata.uns["bad"] = object()  # h5ad cannot write this
    prefix = str(Path(tempfile.mkdtemp()) / "out")
    namespace = {"adata": adata, "output_prefix": prefix}

    exec(compile(save_cell, "save_cell", "exec"), namespace)  # nosec B102

    written = anndata.read_h5ad(prefix + "_processed.h5ad")
    assert "bad" not in written.uns
    assert written.uns["fine"] == 1
    assert list(written.uns["lobster_unsaved_uns_keys"]) == ["bad"]
    assert "bad" in adata.uns  # in-memory result is untouched
    assert "Written without the session writer" in capsys.readouterr().out


def test_session_save_ir_uses_the_same_guarded_save(data_manager):
    """A recorded save_dataset IR keeps its file name but not a bare write.

    Seen in a manual CLI run: clustering stores uns['clustering_results'] with
    float keys, h5ad raises, and the whole notebook failed on its last cell.
    """
    from lobster.core.provenance.analysis_ir import create_data_saving_ir

    tracker = ProvenanceTracker()
    exporter = NotebookExporter(tracker, data_manager)
    tracker.activities = [
        {
            "type": "save_dataset",
            "parameters": {"name": "pbmc_clustered"},
            "ir": create_data_saving_ir(filename_suffix="pbmc_clustered").to_dict(),
        }
    ]
    save_cell = exporter._create_data_saving_cell().source
    adata = _adata()
    adata.uns["clustering_results"] = {0.4: {"n_clusters": 2}}
    prefix = str(Path(tempfile.mkdtemp()) / "out")
    namespace = {"adata": adata, "output_prefix": prefix}

    exec(compile(save_cell, "save_cell", "exec"), namespace)  # nosec B102

    written = anndata.read_h5ad(prefix + "_pbmc_clustered.h5ad")
    # the session's writer saves float keys; nothing is left out
    assert "lobster_unsaved_uns_keys" not in written.uns
    assert "clustering_results" in written.uns
    assert "write_session_h5ad(adata, output_path, compression='gzip')" in save_cell


# --- failed steps -------------------------------------------------------------


def test_replay_refuses_a_session_with_failed_steps(data_manager):
    with pytest.raises(ValueError, match="failed steps.*broken_step"):
        _export(
            data_manager,
            _step("adata.uns['x'] = 1"),
            mode="replay",
            failed=["broken_step"],
        )


def test_default_mode_lists_failed_steps(data_manager):
    _, notebook = _export(
        data_manager, _step("adata.uns['x'] = 1"), failed=["broken_step"]
    )
    header, footer = notebook.cells[0].source, notebook.cells[-1].source

    assert "`broken_step`" in header
    assert "Failed steps not in this notebook:** `broken_step`" in footer


# --- the header states what the notebook is -----------------------------------


@pytest.mark.parametrize("mode", ["successful", "replay"])
def test_header_states_mode_and_that_verification_did_not_run(data_manager, mode):
    _, notebook = _export(data_manager, _step("adata.uns['x'] = 1"), mode=mode)
    header = notebook.cells[0].source

    assert f"**Export mode:** `{mode}`" in header
    assert "**Verification:** not run." in header
    assert "**Steps included:** 1 of 1 recorded activities" in header


@pytest.mark.parametrize(
    ("command", "mode", "name", "description"),
    [
        ("/pipeline export nb my run", "successful", "nb", "my run"),
        ("/pipeline export --replay nb", "replay", "nb", None),
        ("/pipeline export nb --replay my run", "replay", "nb", "my run"),
    ],
)
def test_cli_passes_requested_mode(command, mode, name, description):
    from lobster.cli_internal.commands.heavy import slash_commands

    client = Mock()
    with patch.object(slash_commands, "pipeline_export") as export:
        slash_commands._execute_command(command, client, output=Mock())

    export.assert_called_once()
    args, kwargs = export.call_args
    assert args[2:] == (name, description)
    assert kwargs["mode"] == mode


def test_cli_export_calls_data_manager_with_mode(tmp_path):
    from lobster.cli_internal.commands.light.pipeline_commands import pipeline_export

    client = Mock()
    client.data_manager.workspace_path = tmp_path
    client.data_manager.export_notebook.return_value = Path("/x/nb.ipynb")
    pipeline_export(client, Mock(), "nb", "", mode="replay")

    client.data_manager.export_notebook.assert_called_once_with(
        "nb", "", filter_strategy="replay"
    )


# --- a step that is not replayed is marked where it ran -------------------------


def _replay_export(data_manager, *activities):
    """Export in replay mode; each activity is (type, ir or None)."""
    tracker = ProvenanceTracker()
    for activity_type, ir in activities:
        tracker.create_activity(activity_type=activity_type, agent="test", ir=ir)
    path = NotebookExporter(tracker, data_manager).export(
        "nb", filter_strategy="replay"
    )
    with open(path) as handle:
        return nbformat.read(handle, as_version=4)


def _not_replayed(step, reason=None):
    step.replayable = False
    if reason is not None:
        step.execution_context = {"replay_excluded": reason}
    return step


def test_replay_marks_each_step_it_does_not_replay_in_place(data_manager):
    notebook = _replay_export(
        data_manager,
        ("first_step", _step("adata.uns['a'] = 1")),
        ("plot_step", _not_replayed(_step("adata.uns['p'] = 1"))),
        ("orchestration", None),
        ("second_step", _step("adata.uns['b'] = 1")),
        ("last_unreplayed", _not_replayed(_step("adata.uns['q'] = 1"))),
    )
    sources = [cell.source for cell in notebook.cells]

    def at(text):
        return next(i for i, s in enumerate(sources) if text in s)

    marked = [
        (i, cell.metadata["lobster"]["skipped_step"])
        for i, cell in enumerate(notebook.cells)
        if "skipped_step" in cell.metadata.get("lobster", {})
    ]
    assert [m for _, m in marked] == [
        {"activity": 2, "type": "plot_step", "reason": "marked_not_replayable"},
        {"activity": 3, "type": "orchestration", "reason": "no_code_recorded"},
        {"activity": 5, "type": "last_unreplayed", "reason": "marked_not_replayable"},
    ]
    first, second = at("adata.uns['a'] = 1"), at("adata.uns['b'] = 1")
    assert first < marked[0][0] < marked[1][0] < second < marked[2][0]
    assert all(notebook.cells[i].cell_type == "markdown" for i, _ in marked)
    assert (
        "Not replayed, for manual review: `plot_step`"
        in notebook.cells[marked[0][0]].source
    )
    # Marked, never run: the code of a step that is not replayed is not in it.
    assert not any("adata.uns['p']" in s or "adata.uns['q']" in s for s in sources)


def test_replay_names_the_known_exclusion_reason_and_no_raw_metadata(data_manager):
    notebook = _replay_export(
        data_manager,
        ("first_step", _step("adata.uns['a'] = 1")),
        (
            "execute_custom_code",
            _not_replayed(_step("x = 1"), reason="uses_attempt_figure_helpers"),
        ),
        ("odd", _not_replayed(_step("y = 1"), reason="<script>raw</script>")),
    )
    marks = [
        cell.metadata["lobster"]["skipped_step"]
        for cell in notebook.cells
        if "skipped_step" in cell.metadata.get("lobster", {})
    ]
    assert [(m["type"], m["reason"]) for m in marks] == [
        ("execute_custom_code", "uses_attempt_figure_helpers"),
        ("custom step", "excluded"),
    ]
    assert not any("<script>" in cell.source for cell in notebook.cells)


def _marks(notebook):
    return [
        (i, cell.metadata["lobster"]["skipped_step"])
        for i, cell in enumerate(notebook.cells)
        if "skipped_step" in cell.metadata.get("lobster", {})
    ]


def test_an_exclusion_reason_that_is_not_text_is_excluded(data_manager):
    notebook = _replay_export(
        data_manager,
        ("first_step", _step("adata.uns['a'] = 1")),
        ("odd", _not_replayed(_step("y = 1"), reason=["a", "list"])),
    )
    assert [m["reason"] for _, m in _marks(notebook)] == ["excluded"]


def test_the_load_the_loading_cell_renders_is_not_marked(data_manager):
    """A step that ran before the load is marked before the loading cell."""
    notebook = _replay_export(
        data_manager,
        ("fetch", None),
        ("load_dataset", _not_replayed(_step("adata.uns['L'] = 1"))),
        ("first_step", _step("adata.uns['a'] = 1")),
    )
    sources = [cell.source for cell in notebook.cells]
    load = next(i for i, s in enumerate(sources) if "adata.uns['L'] = 1" in s)
    marks = _marks(notebook)

    assert [m for _, m in marks] == [
        {"activity": 1, "type": "fetch", "reason": "no_code_recorded"}
    ]
    assert marks[0][0] < load


def test_a_load_the_loading_cell_does_not_render_is_marked(data_manager):
    """The notebook renders one load; a later replayable load is marked where it ran."""
    notebook = _replay_export(
        data_manager,
        ("load_dataset", _step("adata.uns['L1'] = 1")),
        ("first_step", _step("adata.uns['a'] = 1")),
        ("load_dataset", _step("adata.uns['L2'] = 1")),
        ("second_step", _step("adata.uns['b'] = 1")),
    )
    sources = [cell.source for cell in notebook.cells]

    def at(text):
        return next(i for i, s in enumerate(sources) if text in s)

    marks = _marks(notebook)

    assert [m for _, m in marks] == [
        {"activity": 3, "type": "load_dataset", "reason": "not_the_rendered_load"}
    ]
    assert at("adata.uns['L1'] = 1") < at("adata.uns['a'] = 1") < marks[0][0]
    assert marks[0][0] < at("adata.uns['b'] = 1")
    assert "the notebook renders only the load it starts from" in sources[marks[0][0]]
    assert not any("adata.uns['L2']" in s for s in sources)


def test_a_notebook_that_starts_from_a_download_marks_every_load(data_manager):
    download = _step("adata = download()")
    download.operation = "geo_service.download_dataset"
    notebook = _replay_export(
        data_manager,
        ("download_dataset", download),
        ("load_dataset", _step("adata.uns['L1'] = 1")),
        ("first_step", _step("adata.uns['a'] = 1")),
    )
    sources = [cell.source for cell in notebook.cells]
    marks = _marks(notebook)

    assert [m for _, m in marks] == [
        {"activity": 2, "type": "load_dataset", "reason": "not_the_rendered_load"}
    ]
    step = next(i for i, s in enumerate(sources) if "adata.uns['a'] = 1" in s)
    assert marks[0][0] < step
    assert not any("adata.uns['L1']" in s for s in sources)


def test_a_record_that_cannot_be_read_is_named_so(data_manager):
    tracker = ProvenanceTracker()
    tracker.create_activity(
        activity_type="first_step", agent="test", ir=_step("adata.uns['a'] = 1")
    )
    tracker.create_activity(activity_type="broken", agent="test", ir=None)
    tracker.activities[-1]["ir"] = {"replayable": True, "not": "an analysis step"}
    path = NotebookExporter(tracker, data_manager).export(
        "nb", filter_strategy="replay"
    )
    notebook = nbformat.read(path, as_version=4)
    ((index, mark),) = _marks(notebook)

    assert mark["reason"] == "unreadable_record"
    assert "its record could not be read" in notebook.cells[index].source


def test_curated_export_adds_no_not_replayed_cells(data_manager):
    _, notebook = _export(data_manager, _step("adata.uns['a'] = 1"))
    assert not any(
        "skipped_step" in cell.metadata.get("lobster", {}) for cell in notebook.cells
    )


# --- the notebook checks its input before the first step ----------------------------


def _loaded_session(data_manager, loaded_bytes=b"session input bytes"):
    """A session that loaded one file, as the data manager records it."""
    import hashlib

    tracker = ProvenanceTracker()
    tracker.create_activity(
        activity_type="step_0", agent="test", ir=_step("adata.uns['x'] = 1")
    )
    data_manager.provenance = tracker
    tracker.entities["loaded"] = {
        "metadata": {
            "modality_name": "m",
            "loaded_file": {
                "name": "input.h5ad",
                "sha256": hashlib.sha256(loaded_bytes).hexdigest(),
                "size": len(loaded_bytes),
            },
        }
    }
    return tracker


def _check_cell(notebook):
    return next(
        (c for c in notebook.cells if c.metadata.get("lobster", {}).get("input_check")),
        None,
    )


def _run_check(notebook, input_path, check_input=True):
    """Run the parameters cell, the injected values, then the check cell."""
    params = _parameters_cell(notebook).source
    scope = {}
    exec(params, scope)  # nosec B102
    scope.update(input_data=str(input_path), lobster_check_input=check_input)
    exec(_check_cell(notebook).source, scope)  # nosec B102


def test_the_first_cell_after_the_parameters_checks_the_input(data_manager, tmp_path):
    tracker = _loaded_session(data_manager)
    path = NotebookExporter(tracker, data_manager).export("nb")
    notebook = nbformat.read(path, as_version=4)
    cells = notebook.cells
    index = cells.index(_parameters_cell(notebook))

    assert cells[index + 1] is _check_cell(notebook)
    assert "lobster_check_input = True" in _parameters_cell(notebook).source

    good = tmp_path / "input.h5ad"
    good.write_bytes(b"session input bytes")
    _run_check(notebook, good)  # the file the session loaded: runs on

    bad = tmp_path / "other.h5ad"
    bad.write_bytes(b"other bytes")
    with pytest.raises(RuntimeError, match="not a file the session loaded"):
        _run_check(notebook, bad)
    _run_check(notebook, bad, check_input=False)  # turned off: runs on


def test_no_check_cell_when_the_session_recorded_no_loaded_file(data_manager):
    _, notebook = _export(data_manager, _step("adata.uns['x'] = 1"))

    assert _check_cell(notebook) is None
    assert "lobster_check_input" not in _parameters_cell(notebook).source


def test_the_record_cell_says_when_the_notebook_checks_its_input(data_manager):
    tracker = _loaded_session(data_manager)
    path = NotebookExporter(tracker, data_manager).export("nb")
    record = next(
        c.source
        for c in nbformat.read(path, as_version=4).cells
        if "data_integrity_manifest" in c.source
    )

    assert "Nothing in this notebook checks these hashes" not in record
    assert "`lobster_check_input`" in record


@patch("lobster.core.notebooks.executor.papermill")
def test_lobster_runs_a_notebook_with_its_input_check_off(
    papermill, data_manager, tmp_path
):
    """Lobster's runners choose the input: replay checks it after the run, and
    /pipeline run is for new data. A caller can still turn the check on."""
    tracker = _loaded_session(data_manager)
    path = NotebookExporter(tracker, data_manager).export("nb")
    executor = NotebookExecutor(data_manager)

    executor.execute(path, _input_file())
    passed = papermill.execute_notebook.call_args.kwargs["parameters"]
    assert passed["lobster_check_input"] is False

    executor.execute(path, _input_file(), parameters={"lobster_check_input": True})
    passed = papermill.execute_notebook.call_args.kwargs["parameters"]
    assert passed["lobster_check_input"] is True


@patch("lobster.core.notebooks.executor.papermill")
def test_a_notebook_without_the_check_runs_as_before(papermill, data_manager):
    path, _ = _export(data_manager, _step("adata.uns['x'] = 1"))

    NotebookExecutor(data_manager).execute(path, _input_file())

    passed = papermill.execute_notebook.call_args.kwargs["parameters"]
    assert "lobster_check_input" not in passed
