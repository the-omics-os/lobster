"""Graph tool failures, code execution records and shared inspection provenance."""

import asyncio
import json
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphInterrupt
from langgraph.prebuilt import create_react_agent

from lobster.agents.graph import _one_tool_at_a_time, open_plan
from lobster.config.providers.retired import RetiredModelError
from lobster.core.exceptions import InferenceRefused
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.errors import ToolRefusal
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.tools import knowledgebase_tools
from lobster.tools.code_tool_switch import attach_code_tool
from lobster.tools.custom_code_tool import (
    _format_response,
    create_execute_custom_code_tool,
)


def _call(t, args=None):
    return {
        "type": "tool_call",
        "name": t.name,
        "id": "contract_call",
        "args": args or {},
    }


def _agent(t):
    return SimpleNamespace(
        nodes={
            "tools": SimpleNamespace(bound=SimpleNamespace(tools_by_name={t.name: t}))
        }
    )


@pytest.fixture(autouse=True)
def _reset_plan():
    open_plan()
    yield
    open_plan()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("kind", ["failed", "refused"])
def test_graph_attaches_the_common_error_reply(asynchronous, kind):
    error = (
        RuntimeError("source broke")
        if kind == "failed"
        else ToolRefusal("cannot inspect", "bad input", "Load input.")
    )

    @tool
    def sync_example() -> str:
        """Raise an ordinary error or an explicit refusal."""
        raise error

    @tool
    async def async_example() -> str:
        """Raise an ordinary error or an explicit refusal."""
        raise error

    t = async_example if asynchronous else sync_example
    _one_tool_at_a_time(_agent(t))
    _one_tool_at_a_time(_agent(t))
    message = asyncio.run(t.ainvoke(_call(t))) if asynchronous else t.invoke(_call(t))
    reply = parse_tool_error(message.content)
    assert message.status == "error" and reply.kind == kind
    assert ("source broke" if kind == "failed" else "bad input") in reply.why


@pytest.mark.parametrize(
    "error",
    [GraphInterrupt(()), InferenceRefused("budget"), RetiredModelError("retired")],
)
def test_graph_does_not_convert_turn_control_exceptions(error):
    @tool
    def controlled_example() -> str:
        """Raise a turn-control exception."""
        raise error

    _one_tool_at_a_time(_agent(controlled_example))
    with pytest.raises(type(error)):
        controlled_example.invoke(_call(controlled_example))


def test_agent_can_finish_after_receiving_a_tool_error():
    class Model(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    @tool
    def failed_lookup() -> str:
        """Report a backend failure without aborting the agent's turn."""
        raise RuntimeError("lookup failed")

    model = Model(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "failed_lookup", "args": {}, "id": "lookup"}],
            ),
            AIMessage(content="The lookup failed; use another source."),
        ]
    )
    agent = create_react_agent(model, [failed_lookup], name="example_expert")
    _one_tool_at_a_time(agent)
    result = asyncio.run(
        agent.ainvoke(
            {"messages": [{"role": "user", "content": "Inspect the record."}]}
        )
    )
    message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    reply = parse_tool_error(message.content)
    assert message.status == "error" and reply.kind == "failed"
    assert "lookup failed" in reply.why
    assert result["messages"][-1].content == "The lookup failed; use another source."


def _code_tool(tmp_path, monkeypatch):
    dm = DataManagerV2(workspace_path=tmp_path)
    monkeypatch.setenv("LOBSTER_CODE_TOOL", "all")
    return dm, attach_code_tool([], dm, "genomics_expert", default=True)[0]


def test_successful_code_records_real_activity(tmp_path, monkeypatch):
    dm, t = _code_tool(tmp_path, monkeypatch)
    message = asyncio.run(
        t.ainvoke(
            _call(t, {"python_code": "result = 7", "load_workspace_files": False})
        )
    )
    assert json.loads(message.content)["success"] is True
    assert t.metadata["provenance"] is True
    activity = dm.provenance.activities[-1]
    assert activity["type"] == "execute_custom_code"
    assert activity["agent"] == "genomics_expert"
    assert activity["parameters"]["success"] == "True"
    assert activity["ir"]["execution_context"]["success"] is True


def test_failed_code_records_failed_ir_without_outputs(tmp_path, monkeypatch):
    dm, t = _code_tool(tmp_path, monkeypatch)
    dm.load_modality(
        "input",
        ad.AnnData(np.ones((2, 3))),
        "transcriptomics_single_cell",
        validate=False,
    )
    message = asyncio.run(
        t.ainvoke(
            _call(
                t,
                {
                    "python_code": "adata.X[:] = 99\nraise RuntimeError('attempt failed')",
                    "modality_name": "input",
                    "load_workspace_files": False,
                },
            )
        )
    )
    reply = parse_tool_error(message.content)
    assert message.status == "error" and reply.kind == "failed"
    assert "attempt failed" in reply.why
    assert t.metadata["provenance"] is True
    activity = dm.provenance.activities[-1]
    assert activity["type"] == "execute_custom_code"
    assert activity["agent"] == "genomics_expert"
    assert activity["parameters"]["success"] == "False"
    assert "attempt failed" in activity["parameters"]["error"]
    assert activity["ir"]["execution_context"]["success"] is False
    assert "unavailable" in activity["ir"]["execution_context"]["warnings"][0]
    assert "input" in activity["ir"]["input_entities"]
    assert activity["ir"]["output_entities"] == []
    assert not activity["ir"]["exportable"] and not activity["ir"]["replayable"]
    assert activity["outputs"] == []
    assert not activity.get("stored_modalities")
    assert dm.list_modalities() == ["input"]
    np.testing.assert_array_equal(dm.get_modality("input").X, np.ones((2, 3)))


def test_code_tool_refuses_conflicting_data_sources_without_execution(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path)
    service = SimpleNamespace(execute=lambda **kwargs: pytest.fail("must not execute"))
    t = create_execute_custom_code_tool(dm, service)
    message = asyncio.run(
        t.ainvoke(
            _call(
                t,
                {
                    "python_code": "result = 1",
                    "modality_name": "input",
                    "workspace_key": "metadata",
                },
            )
        )
    )
    reply = parse_tool_error(message.content)
    assert message.status == "error" and reply.kind == "refused"
    assert "Cannot specify both" in reply.what
    assert "Choose ONE" in reply.why
    assert not dm.provenance.activities


def test_validation_refuses_without_recording_an_execution(tmp_path, monkeypatch):
    dm, t = _code_tool(tmp_path, monkeypatch)
    message = asyncio.run(
        t.ainvoke(
            _call(t, {"python_code": "result = (", "load_workspace_files": False})
        )
    )
    reply = parse_tool_error(message.content)
    assert message.status == "error" and reply.kind == "refused"
    assert "syntax" in reply.why.lower() or "closed" in reply.why.lower()
    assert not dm.provenance.activities


def test_recording_failure_does_not_claim_the_code_failed(tmp_path, monkeypatch):
    dm, t = _code_tool(tmp_path, monkeypatch)

    def broken_log(*args, **kwargs):
        raise RuntimeError("record backend failed")

    monkeypatch.setattr(dm, "log_tool_usage", broken_log)
    message = asyncio.run(
        t.ainvoke(
            _call(
                t,
                {
                    "python_code": "(OUTPUT_DIR / 'ran_marker.txt').write_text('done')\nresult = 1",
                    "load_workspace_files": False,
                },
            )
        )
    )
    assert list(tmp_path.rglob("ran_marker.txt"))
    reply = parse_tool_error(message.content)
    assert message.status == "error" and reply.kind == "failed"
    assert "code completed" in reply.what.lower()
    assert "record backend failed" in reply.why
    assert "Do not repeat" in reply.next_step


def test_a_recording_failure_does_not_hide_the_original_failed_attempt(
    tmp_path, monkeypatch
):
    dm, t = _code_tool(tmp_path, monkeypatch)

    def broken_log(*args, **kwargs):
        raise RuntimeError("record backend failed")

    monkeypatch.setattr(dm, "log_tool_usage", broken_log)
    message = asyncio.run(
        t.ainvoke(
            _call(
                t,
                {
                    "python_code": "raise RuntimeError('original failure')",
                    "load_workspace_files": False,
                },
            )
        )
    )
    reply = parse_tool_error(message.content)
    assert message.status == "error" and reply.kind == "failed"
    assert "original failure" in reply.why
    assert "could not be recorded" in reply.what
    assert not dm.provenance.activities


@pytest.mark.parametrize(
    "error",
    [GraphInterrupt(()), InferenceRefused("budget"), RetiredModelError("retired")],
)
def test_code_tool_preserves_turn_control_exceptions(tmp_path, error):
    def broken(**kwargs):
        raise error

    dm = DataManagerV2(workspace_path=tmp_path)
    t = create_execute_custom_code_tool(dm, SimpleNamespace(execute=broken))
    with pytest.raises(type(error)):
        asyncio.run(t.ainvoke(_call(t, {"python_code": "result = 1"})))


@pytest.mark.parametrize("success", [True, False])
def test_response_formatter_uses_the_execution_status(success):
    assert (
        json.loads(_format_response(None, {"success": success}, False))["success"]
        is success
    )


@pytest.mark.parametrize("modality", [None, "input"])
def test_shared_summary_records_executable_ir(tmp_path, modality):
    dm = DataManagerV2(workspace_path=tmp_path)
    dm.store_modality("input", ad.AnnData(np.ones((2, 3))))
    t = knowledgebase_tools.create_summarize_modality_tool(dm)
    message = t.invoke(_call(t, {"modality_name": modality}))
    assert message.status == "success"
    activity = dm.provenance.activities[-1]
    ir = AnalysisStep.from_dict(activity["ir"])
    namespace = {"data_manager": dm, "adata": dm.get_modality("input")}
    exec("\n".join(ir.imports) + "\n" + ir.render(), namespace)  # nosec B102 # runs code the test generated itself
    assert namespace["summary"] == message.content
    assert ir.input_entities == ["input"] and ir.output_entities == []
    assert not ir.exportable and not ir.replayable


@pytest.mark.parametrize(
    "factory,args",
    [
        (knowledgebase_tools.create_variant_consequence_tool, {"notation": "rs1"}),
        (knowledgebase_tools.create_sequence_retrieval_tool, {"ensembl_id": "ENST1"}),
    ],
)
def test_knowledgebase_failures_use_the_shared_reply(
    tmp_path, monkeypatch, factory, args
):
    def broken(**kwargs):
        raise RuntimeError("lookup backend failed")

    monkeypatch.setattr(
        knowledgebase_tools,
        "_new_ensembl",
        lambda: SimpleNamespace(
            get_variant_consequences=broken,
            get_sequence=broken,
        ),
    )
    dm = DataManagerV2(workspace_path=tmp_path)
    t = factory(dm)
    message = asyncio.run(t.ainvoke(_call(t, args)))
    reply = parse_tool_error(message.content)
    assert message.status == "error" and reply.kind == "failed"
    assert "lookup backend failed" in reply.why
    assert not dm.provenance.activities


def test_shared_summary_does_not_hide_an_unreadable_modality(tmp_path, monkeypatch):
    dm = DataManagerV2(workspace_path=tmp_path)
    dm.store_modality("input", ad.AnnData(np.ones((2, 3))))

    def unreadable(_name):
        raise RuntimeError("cannot read input")

    monkeypatch.setattr(dm, "get_modality", unreadable)
    t = knowledgebase_tools.create_summarize_modality_tool(dm)
    message = t.invoke(_call(t))
    reply = parse_tool_error(message.content)
    assert message.status == "error" and reply.kind == "failed"
    assert "cannot read input" in reply.why
    assert not dm.provenance.activities


def test_shared_summary_refuses_unknown_modality(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path)
    t = knowledgebase_tools.create_summarize_modality_tool(dm)
    message = t.invoke(_call(t, {"modality_name": "missing"}))
    reply = parse_tool_error(message.content)
    assert message.status == "error" and reply.kind == "refused"
    assert "missing" in reply.why
    assert not dm.provenance.activities
