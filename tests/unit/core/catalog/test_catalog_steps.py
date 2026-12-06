"""One catalog step per tool call: which tool a save belongs to, and its start and end.

The LaminDB side (child Runs) is in ``test_lamin_engine.py``; here the tool's
identity, the callback and ``ThreadedCatalog``'s handling of steps, with a recording
engine and real LangChain tools.
"""

import asyncio
import math
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import tool

from lobster.core.catalog.null import NullCatalog
from lobster.core.catalog.port import SessionInfo, StepInfo
from lobster.core.catalog.steps import (
    PARAM_STRING_MAX,
    PARAMS_MAX_BYTES,
    CatalogStepCallback,
    current_step_id,
    step_params,
)
from lobster.core.catalog.thread import ThreadedCatalog

pytestmark = pytest.mark.unit


class StepRecorder:
    """A catalog that records begin_step / end_step."""

    def __init__(self):
        self.begun = []
        self.ended = []

    def begin_step(self, step):
        self.begun.append(step)

    def end_step(self, step_id, status, reason=None):
        self.ended.append((step_id, status, reason))


def _session(tmp_path, sid="session_20261108_100000"):
    return SessionInfo(
        session_id=sid,
        workspace_path=tmp_path,
        lobster_version="0.0.0",
        session_dir=tmp_path / ".lobster" / "sessions" / sid,
    )


@pytest.fixture
def engine(recording_catalog_cls):
    return recording_catalog_cls()


@pytest.fixture
def catalog(tmp_path, engine):
    made = ThreadedCatalog(
        lambda: engine,
        lock_path=tmp_path / ".lobster" / "catalog.lock",
        engine="fake",
        mode="workspace",
        timeout=5.0,
    )
    made.begin_run(_session(tmp_path))
    yield made
    made.close()


@contextmanager
def _inside_tool_call(run_id):
    """What LangChain sets around a tool body: its child config, parented by the call."""
    token = var_child_runnable_config.set(
        {"callbacks": SimpleNamespace(parent_run_id=run_id)}
    )
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


def _register(catalog, tmp_path, name="x"):
    return catalog.register_artifact(
        tmp_path / f"data/{name}.h5ad",
        key=f"data/{name}.h5ad",
        kind="dataset",
        otype="AnnData",
        description="",
        meta={},
    )


# -- which tool a call belongs to ------------------------------------------------


def test_no_step_outside_a_tool():
    assert current_step_id() is None


def test_the_step_is_the_tool_call_in_sync_async_and_threaded_tool_bodies():
    recorder = StepRecorder()
    callback = CatalogStepCallback(lambda: recorder)

    @tool
    def sync_tool(x: int) -> str:
        """A sync tool."""
        return str(current_step_id())

    @tool
    async def async_tool(x: int) -> str:
        """An async tool that also hands work to a thread."""
        inner = await asyncio.to_thread(current_step_id)
        assert inner == current_step_id()
        return str(current_step_id())

    seen = [
        sync_tool.invoke({"x": 1}, config={"callbacks": [callback]}),
        asyncio.run(async_tool.ainvoke({"x": 2}, config={"callbacks": [callback]})),
        asyncio.run(sync_tool.ainvoke({"x": 3}, config={"callbacks": [callback]})),
    ]
    assert seen == [step.step_id for step in recorder.begun]
    assert len(set(seen)) == 3


def test_a_tool_called_inside_a_tool_is_its_own_step():
    recorder = StepRecorder()
    callback = CatalogStepCallback(lambda: recorder)

    @tool
    def inner(x: int) -> str:
        """Inner."""
        return str(current_step_id())

    @tool
    def outer(x: int) -> str:
        """Outer: calls inner, then reads its own step again."""
        seen_inner = inner.invoke({"x": x})
        return f"{seen_inner} {current_step_id()}"

    seen_inner, seen_outer = outer.invoke(
        {"x": 1}, config={"callbacks": [callback]}
    ).split()
    by_tool = {step.tool: step.step_id for step in recorder.begun}
    assert seen_inner == by_tool["inner"]
    assert seen_outer == by_tool["outer"]


# -- the callback ----------------------------------------------------------------


def test_the_callback_begins_and_ends_a_step_with_the_tool_and_its_arguments():
    recorder = StepRecorder()
    callback = CatalogStepCallback(lambda: recorder)

    @tool
    def filter_cells(modality_name: str, min_genes: int = 200) -> str:
        """Filter cells.

        More text that is not the description's first line.
        """
        return "ok"

    filter_cells.invoke(
        {"modality_name": "pbmc", "min_genes": 300},
        config={"callbacks": [callback], "metadata": {"agent_name": "qc_expert"}},
    )
    (step,) = recorder.begun
    assert step.tool == "filter_cells"
    assert step.description == "Filter cells."
    assert step.params == {"modality_name": "pbmc", "min_genes": 300}
    assert step.agent == "qc_expert"
    assert isinstance(step.started_at, datetime) and step.started_at.tzinfo
    assert recorder.ended == [(step.step_id, "completed", None)]


def test_a_tool_that_raises_ends_errored_with_the_error_class_only():
    recorder = StepRecorder()

    @tool
    def broken(x: int) -> str:
        """Broken."""
        raise ValueError("secret detail sk-ant-not-for-the-catalog")

    with pytest.raises(ValueError):
        broken.invoke(
            {"x": 1}, config={"callbacks": [CatalogStepCallback(lambda: recorder)]}
        )
    ((_, status, reason),) = recorder.ended
    assert (status, reason) == ("errored", "ValueError")


def test_a_tool_message_with_error_status_ends_errored():
    recorder = StepRecorder()
    callback = CatalogStepCallback(lambda: recorder)
    run_id = "01a24a70-a387-7483-b560-b86a9209ad4d"
    callback.on_tool_start({"name": "t"}, "", run_id=run_id, inputs={})
    callback.on_tool_end(
        ToolMessage(content="failed", tool_call_id="c1", status="error"), run_id=run_id
    )
    assert recorder.ended == [(run_id, "errored", None)]


def test_an_interrupt_or_cancellation_ends_aborted():
    from langgraph.errors import GraphInterrupt

    recorder = StepRecorder()
    callback = CatalogStepCallback(lambda: recorder)
    for i, error in enumerate((GraphInterrupt(), asyncio.CancelledError())):
        callback.on_tool_start({"name": "t"}, "", run_id=f"r{i}", inputs={})
        callback.on_tool_error(error, run_id=f"r{i}")
    assert [status for _, status, _ in recorder.ended] == ["aborted", "aborted"]


def test_the_callback_never_raises():
    class Broken:
        def begin_step(self, step):
            raise RuntimeError("catalog trouble")

        end_step = begin_step

    for provider in (lambda: Broken(), lambda: NullCatalog(), lambda: 1 / 0):
        callback = CatalogStepCallback(provider)
        callback.on_tool_start({"name": "t"}, "", run_id="r", inputs={"a": 1})
        callback.on_tool_end("ok", run_id="r")
        callback.on_tool_error(ValueError(), run_id="r")


# -- what is kept of the arguments -------------------------------------------------


def test_params_with_a_secret_are_withheld_before_they_are_cut():
    long_prefix = "x" * (PARAM_STRING_MAX + 10)
    params = step_params({"code": long_prefix + " key=sk-ant-abcdefghijklmnop"})
    assert params == {"withheld": "Anthropic key"}


def test_params_are_cut_and_made_json_safe():
    params = step_params(
        {
            "text": "y" * (PARAM_STRING_MAX + 5),
            "nan": math.nan,
            "path": Path("/data/x.h5ad"),
            "nested": {"values": [1, 2.5, None, True]},
        }
    )
    assert len(params["text"]) <= PARAM_STRING_MAX + 20
    assert params["nan"] == "nan"
    assert params["path"] == "/data/x.h5ad"
    assert params["nested"] == {"values": [1, 2.5, None, True]}


def test_params_too_large_keep_only_their_names():
    params = step_params({f"k{i}": "z" * 900 for i in range(40)})
    assert params["truncated"] is True
    assert params["keys"][:2] == ["k0", "k1"]
    import json

    assert len(json.dumps(params)) <= PARAMS_MAX_BYTES


def test_params_that_are_not_a_dict_are_kept_under_input():
    assert step_params("a b c") == {"input": "a b c"}
    assert step_params(None) == {}


# -- ThreadedCatalog ---------------------------------------------------------------


def _tool_saving(catalog, tmp_path, *, save=True, load=False):
    callback = CatalogStepCallback(lambda: catalog)

    @tool
    def save_x(name: str) -> str:
        """Save x."""
        if save:
            _register(catalog, tmp_path, name)
        if load:
            catalog.link_input(tmp_path / "data" / "in.h5ad")
        return "ok"

    return save_x, callback


def test_a_save_inside_a_tool_carries_its_step_and_the_step_ends(
    catalog, engine, tmp_path
):
    save_x, callback = _tool_saving(catalog, tmp_path, load=True)
    save_x.invoke({"name": "x"}, config={"callbacks": [callback]})
    _register(catalog, tmp_path, "outside")
    catalog.status()  # drains the worker
    step, outside = engine.artifact_steps
    assert step.tool == "save_x" and step.session_id == "session_20261108_100000"
    assert outside is None
    assert engine.input_steps == [step]
    assert ("end_step", (step.step_id, "completed", None)) in engine.calls


def test_a_tool_that_touches_no_data_reaches_the_engine_not_at_all(
    catalog, engine, tmp_path
):
    save_x, callback = _tool_saving(catalog, tmp_path, save=False)
    save_x.invoke({"name": "x"}, config={"callbacks": [callback]})
    catalog.status()
    assert "end_step" not in engine.ops()
    assert catalog._steps == {}


def test_a_recorded_save_section_carries_its_step(catalog, engine, tmp_path):
    callback = CatalogStepCallback(lambda: catalog)
    path = tmp_path / "data" / "s.h5ad"
    path.parent.mkdir(parents=True, exist_ok=True)

    @tool
    def save_s(name: str) -> str:
        """Save s."""
        with catalog.save_section(path) as save:
            path.write_bytes(b"new bytes")
            save.register(
                key="data/s.h5ad", kind="dataset", otype=None, description="", meta={}
            )
        return "ok"

    save_s.invoke({"name": "s"}, config={"callbacks": [callback]})
    catalog.status()
    (step,) = engine.artifact_steps
    assert step is not None and step.tool == "save_s"


def test_a_step_begun_in_an_earlier_session_gets_no_child(catalog, engine, tmp_path):
    catalog.begin_step(
        StepInfo(step_id="old", tool="t", started_at=datetime.now().astimezone())
    )
    catalog.set_end_status("completed")
    catalog.begin_run(_session(tmp_path, "session_20261108_110000"))
    with _inside_tool_call("old"):
        _register(catalog, tmp_path)
    catalog.status()
    assert engine.artifact_steps == [None]


def test_an_open_child_is_aborted_at_exit_when_the_run_status_is_unknown(
    tmp_path, engine
):
    catalog = ThreadedCatalog(
        lambda: engine,
        lock_path=tmp_path / ".lobster" / "catalog.lock",
        engine="fake",
        mode="workspace",
        timeout=5.0,
    )
    catalog.begin_run(_session(tmp_path))
    catalog.set_end_status(None)  # a turn started and never ended
    catalog.begin_step(
        StepInfo(step_id="s1", tool="t", started_at=datetime.now().astimezone())
    )
    with _inside_tool_call("s1"):
        _register(catalog, tmp_path)
    catalog.end_at_exit()
    assert "end_run" not in engine.ops()
    assert engine.ops()[-1] == "abort_open_steps"


def test_no_open_child_no_abort_at_exit(tmp_path, engine):
    catalog = ThreadedCatalog(
        lambda: engine,
        lock_path=tmp_path / ".lobster" / "catalog.lock",
        engine="fake",
        mode="workspace",
        timeout=5.0,
    )
    catalog.begin_run(_session(tmp_path))
    catalog.set_end_status(None)
    catalog.end_at_exit()
    assert "abort_open_steps" not in engine.ops()


# -- the client ----------------------------------------------------------------------


def _client_stub(tmp_path):
    return SimpleNamespace(
        data_manager=SimpleNamespace(catalog=NullCatalog()),
        workspace_path=tmp_path,
        session_id="session_20261108_100000",
        callbacks=[],
    )


def test_a_session_without_a_catalog_gets_no_step_callback(tmp_path, monkeypatch):
    from lobster.core import client as client_module
    from lobster.core.catalog import factory

    monkeypatch.setattr(factory, "begin_session_run", lambda *a, **k: NullCatalog())
    stub = _client_stub(tmp_path)
    client_module.AgentClient._begin_catalog_run(stub)
    assert stub.callbacks == []


def test_a_session_with_a_catalog_gets_one_step_callback(tmp_path, monkeypatch):
    from lobster.core import client as client_module
    from lobster.core.catalog import factory

    stub = _client_stub(tmp_path)
    active = StepRecorder()

    def begin(data_manager, *args, **kwargs):
        data_manager.catalog = active
        return active

    monkeypatch.setattr(factory, "begin_session_run", begin)
    client_module.AgentClient._begin_catalog_run(stub)
    client_module.AgentClient._begin_catalog_run(stub)  # a session restore
    (callback,) = stub.callbacks
    assert isinstance(callback, CatalogStepCallback)
    callback.on_tool_start({"name": "t"}, "", run_id="r", inputs={})
    assert [s.tool for s in active.begun] == ["t"]
