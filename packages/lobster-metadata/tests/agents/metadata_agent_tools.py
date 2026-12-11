"""Build the metadata assistant's tools from its real factory, without a model or network.

The model is replaced by an inert stand-in where the expert builder looks it up;
the socket guard and recorded HTTP of ``lobster.testing.contract_doubles`` are
installed on the monkeypatch.
"""

from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from lobster.testing import contract_doubles as doubles


@contextmanager
def agent_tools(data_manager, factory_name="metadata_assistant", **extra):
    """Yield ``{tool_name: tool}`` bound by the real factory, behind the doubles."""
    import importlib

    from lobster.core.tool_contract.apply import apply_tool_contract

    module_name, _, name = {
        "metadata_assistant": "lobster.agents.metadata_assistant.metadata_assistant.metadata_assistant",
    }[factory_name].rpartition(".")
    module = importlib.import_module(module_name)
    factory = getattr(module, name)
    builder = importlib.import_module("lobster.agents.expert_builder")
    inert = MagicMock()
    inert.bind_tools.return_value = inert
    inert.with_config.return_value = inert
    captured = {}
    settings = MagicMock()
    settings.get_agent_llm_params.return_value = {}

    def recording_create(**kwargs):
        captured["tools"] = kwargs["tools"]
        return MagicMock()

    with pytest.MonkeyPatch.context() as mp, doubles.isolate(mp):
        from lobster.testing.contract_doubles import fake_vector_service

        fake = fake_vector_service(
            {"uberon": [("liver", "UBERON:0002107"), ("heart", "UBERON:0000948")]}
        )
        mp.setattr("lobster.vector.service.VectorSearchService", fake)
        mp.setattr(builder, "create_llm", lambda *a, **k: inert)
        mp.setattr(builder, "get_settings", lambda: settings)
        mp.setattr(builder, "create_react_agent", recording_create)
        factory(
            data_manager=data_manager,
            callback_handler=MagicMock(),
            agent_name=factory_name,
            delegation_tools=[],
            workspace_path=data_manager.workspace_path,
            **extra,
        )
        yield {t.name: apply_tool_contract(t) for t in captured["tools"]}


def call(tool, **args):
    """Call ``tool`` as the graph does; return ``(text, status)``."""
    out = tool.invoke(
        {"type": "tool_call", "id": "call_1", "name": tool.name, "args": args}
    )
    return getattr(out, "content", out), getattr(out, "status", "success")
