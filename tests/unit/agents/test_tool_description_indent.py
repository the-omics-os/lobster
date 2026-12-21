"""A tool description reads the same on Python 3.12 and 3.13.

Python 3.13 removes docstring indentation when it compiles a module; 3.12 keeps
it, and LangChain's dedent leaves it in when the docstring starts on its
opening line. Both agent builds (every expert and the supervisor) tidy the
descriptions before the model sees them.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.tools import tool

from lobster.agents import expert_builder
from lobster.agents.expert_builder import build_expert

pytestmark = pytest.mark.unit

# __doc__ as Python 3.12 keeps it, and as Python 3.13 compiles it.
DOC_312 = (
    "Count the cells. Use when asked.\n\n"
    "        Args:\n"
    "            modality_name: the modality\n"
    "        "
)
DOC_313 = "Count the cells. Use when asked.\n\nArgs:\n    modality_name: the modality\n"
EXPECTED = "Count the cells. Use when asked.\n\nArgs:\n    modality_name: the modality"


def _tool(name, doc):
    def count_cells(modality_name: str) -> str:
        return "0"

    count_cells.__name__ = name
    count_cells.__doc__ = doc
    return tool(count_cells)


def test_an_expert_sees_the_same_description_on_312_and_313(monkeypatch):
    calls = []
    monkeypatch.setattr(
        expert_builder, "create_react_agent", lambda **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(expert_builder, "create_llm", lambda *args, **kwargs: object())

    class Settings:
        def get_agent_llm_params(self, name):
            return {}

    monkeypatch.setattr(expert_builder, "get_settings", Settings)

    tools = [_tool("count_312", DOC_312), _tool("count_313", DOC_313)]
    build_expert("example_expert", None, tools, "Example", code_tool=False)

    assert [t.description for t in calls[0]["tools"]] == [EXPECTED, EXPECTED]


def test_the_supervisor_sees_the_same_description_on_312_and_313(tmp_path):
    import lobster.agents.graph as graph_module

    seen = []

    def react(**kwargs):
        seen.append(kwargs)
        agent = MagicMock()
        agent.with_config.return_value = agent
        return agent

    data_manager = MagicMock()
    data_manager.workspace_path = tmp_path
    data_manager.get_modality_ids.return_value = []
    data_manager.list_modalities.return_value = []
    tools = [_tool("count_312", DOC_312), _tool("count_313", DOC_313)]
    with (
        patch.object(graph_module, "create_llm", return_value=MagicMock()),
        patch.object(graph_module, "create_react_agent", side_effect=react),
        patch.object(
            graph_module, "_build_supervisor_tools", return_value=(tools, set())
        ),
    ):
        graph_module.create_bioinformatics_graph(
            data_manager=data_manager,
            subscription_tier="free",
            agent_filter=lambda name, cfg: False,
        )

    supervisor = seen[-1]
    assert [t.description for t in supervisor["tools"]] == [EXPECTED, EXPECTED]
