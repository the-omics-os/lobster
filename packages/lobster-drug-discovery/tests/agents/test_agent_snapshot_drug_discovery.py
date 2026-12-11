"""Pin the model-facing tool schemas, prompt, state, model name and graph.

The original four-agent baseline is preserved in ``drug_discovery_original.json``.
Intentional schema and topology changes refresh ``drug_discovery_current.json``
in snapshot-only commits; builder adoption must leave that fixture unchanged.
Optional scientific libraries are imported only when their tools execute.
"""

import importlib
import inspect
import json
import tempfile
from pathlib import Path

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from lobster.testing.agent_snapshot import snapshot_like_cloud

FIXTURES = Path(__file__).parent / "fixtures"
PINNED = json.loads((FIXTURES / "drug_discovery_current.json").read_text())

#: Headroom on the recorded fixed-token cost, for a reword that stays the same size.
TOKEN_SLACK = 0.02


def fixed_request_tokens(factory, agent_name, workspace):
    """Estimate fixed request tokens as (prompt + OpenAI tool JSON chars) // 4."""
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.testing.agent_snapshot import _recording, _resolve

    data_manager = DataManagerV2(workspace_path=Path(workspace))
    resolved = _resolve(factory)
    with _recording(resolved) as record:
        resolved(
            data_manager=data_manager,
            delegation_tools=None,
            workspace_path=data_manager.workspace_path,
            agent_name=agent_name,
        )
    built = record["kwargs"]
    prompt = built.get("prompt") or ""
    prompt = prompt if isinstance(prompt, str) else str(prompt)
    schemas = "".join(
        json.dumps(convert_to_openai_tool(tool), sort_keys=True)
        for tool in built["tools"]
    )
    return (len(prompt) + len(schemas)) // 4


@pytest.mark.parametrize("agent_name", sorted(PINNED))
def test_fixed_request_tokens_do_not_grow(agent_name, tmp_path):
    expected = PINNED[agent_name]
    measured = fixed_request_tokens(
        expected["factory"], expected["graph_name"], tempfile.mkdtemp(dir=tmp_path)
    )
    tokens = expected["fixed_request_tokens"]
    assert measured <= tokens * (1 + TOKEN_SLACK), (
        f"{agent_name} now costs {measured} fixed tokens per request, against the "
        f"recorded {tokens}. Shorten the prompt or the tool descriptions, or "
        "record the new number with the reason it is worth paying."
    )


@pytest.mark.parametrize("agent_name", sorted(PINNED))
def test_agent_matches_the_recorded_snapshot(agent_name, tmp_path):
    expected = PINNED[agent_name]
    snapshot = snapshot_like_cloud(
        expected["factory"], expected["graph_name"], tmp_path
    )
    assert snapshot == {
        key: value
        for key, value in expected.items()
        if key not in {"factory", "fixed_request_tokens"}
    }


@pytest.mark.parametrize(
    "retired_name,state_name,tools_module,tools_factory,prompt_factory",
    [
        (
            "clinical_dev_expert",
            "ClinicalDevExpertState",
            "clinical_tools",
            "create_clinical_tools",
            "create_clinical_dev_expert_prompt",
        ),
        (
            "pharmacogenomics_expert",
            "PharmacogenomicsExpertState",
            "pharmacogenomics_tools",
            "create_pharmacogenomics_tools",
            "create_pharmacogenomics_expert_prompt",
        ),
    ],
)
def test_retired_factories_keep_explicit_parent_aliases(
    retired_name, state_name, tools_module, tools_factory, prompt_factory, tmp_path
):
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.testing.agent_snapshot import snapshot_agent

    package = "lobster.agents.drug_discovery"
    parent = importlib.import_module(f"{package}.drug_discovery_expert")
    retired = importlib.import_module(f"{package}.{retired_name}")
    factory = getattr(retired, retired_name)

    assert factory is parent.drug_discovery_expert
    assert retired.AGENT_CONFIG is parent.AGENT_CONFIG
    assert retired.config is parent.AGENT_CONFIG
    assert parent.AGENT_CONFIG.child_agents == ["cheminformatics_expert"]
    assert (
        inspect.signature(factory).parameters["agent_name"].default
        == parent.AGENT_CONFIG.name
    )
    assert getattr(retired, state_name) is getattr(
        importlib.import_module(f"{package}.state"), state_name
    )
    assert getattr(retired, tools_factory) is getattr(
        importlib.import_module(f"{package}.{tools_module}"), tools_factory
    )
    assert getattr(retired, prompt_factory) is getattr(
        importlib.import_module(f"{package}.prompts"), prompt_factory
    )

    snapshot = snapshot_agent(
        factory,
        data_manager=DataManagerV2(workspace_path=tmp_path),
        workspace_path=tmp_path,
    )
    assert snapshot["graph_name"] == "drug_discovery_expert"
    assert snapshot["create_llm_names"] == ["drug_discovery_expert"]
    assert snapshot["state_class"] == f"{package}.state.DrugDiscoveryExpertState"
