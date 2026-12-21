"""Agent loading: retired names, the package map and the reason an agent is missing."""

import logging
from importlib.metadata import entry_points
from types import SimpleNamespace

import pytest

from lobster.agents import graph
from lobster.config import agent_registry
from lobster.config.agent_registry import (
    RETIRED_AGENT_NAMES,
    AgentRegistryConfig,
    canonical_agent_name,
    get_all_agent_names,
)
from lobster.core.component_registry import AGENT_TO_PACKAGE


@pytest.fixture
def fresh_retired_warnings(monkeypatch):
    monkeypatch.setattr(agent_registry, "_retired_told", set())


@pytest.mark.parametrize("retired", sorted(RETIRED_AGENT_NAMES))
def test_retired_name_resolves_to_its_owner_with_one_warning(
    retired, fresh_retired_warnings, caplog
):
    owner = RETIRED_AGENT_NAMES[retired]
    with caplog.at_level(logging.WARNING, logger=agent_registry.__name__):
        assert canonical_agent_name(retired) == owner
        assert canonical_agent_name(retired) == owner
    warnings = [r for r in caplog.records if retired in r.getMessage()]
    assert len(warnings) == 1


def test_get_all_agent_names_lists_canonical_names_only():
    names = get_all_agent_names()
    assert not set(RETIRED_AGENT_NAMES) & set(names)
    assert {"machine_learning_expert", "drug_discovery_expert"} <= set(names)


def test_agent_to_package_matches_the_agent_entry_points():
    installed = {e.name for e in entry_points(group="lobster.agents")}
    assert set(AGENT_TO_PACKAGE) == installed - set(RETIRED_AGENT_NAMES)


def test_peptide_expert_is_mapped_to_its_package():
    assert AGENT_TO_PACKAGE["peptide_expert"] == "lobster-proteomics"


def test_import_failure_is_recorded_with_its_reason():
    broken = agent_registry.AgentRegistryConfig(
        name="broken_expert",
        display_name="Broken",
        description="",
        factory_function="lobster.agents.no_such_module.create_broken",
    )
    failures = {}
    graph._create_agents_single_pass(
        {"broken_expert": broken},
        {},
        None,
        None,
        None,
        "free",
        None,
        None,
        None,
        failures=failures,
    )
    assert failures == {"broken_expert": graph.REASON_IMPORT_FAILED}


def test_missing_agents_get_one_reason_each():
    installed = {name: SimpleNamespace() for name in ("kept", "tier", "other")}
    reasons = graph._missing_agent_reasons(
        requested=["gone", "kept", "tier"],
        all_agents=installed,
        worker_agents={"kept": None},
        filtered_out_agents=["tier"],
    )
    assert reasons == {
        "gone": graph.REASON_NOT_INSTALLED,
        "tier": graph.REASON_TIER,
        "other": graph.REASON_NOT_IN_CONFIG,
    }


# -- end to end: the graph built from real and broken agent configs ----------


def raising_factory(**kwargs):
    raise RuntimeError("factory went wrong")


@pytest.fixture
def graph_agents(monkeypatch):
    """research_agent (real) plus fakes: one raises, one fails to import, one is tier-gated."""
    from lobster.core.component_registry import component_registry

    real = component_registry.list_agents()
    agents = {
        "research_agent": real["research_agent"],
        "machine_learning_expert": AgentRegistryConfig(
            name="machine_learning_expert",
            display_name="ML",
            description="",
            factory_function=f"{__name__}.raising_factory",
        ),
        "drug_discovery_expert": AgentRegistryConfig(
            name="drug_discovery_expert",
            display_name="Drug Discovery",
            description="",
            factory_function=f"{__name__}.raising_factory",
        ),
        "raising_expert": AgentRegistryConfig(
            name="raising_expert",
            display_name="Raising",
            description="",
            factory_function=f"{__name__}.raising_factory",
        ),
        "import_broken_expert": AgentRegistryConfig(
            name="import_broken_expert",
            display_name="Broken",
            description="",
            factory_function="lobster.agents.no_such_module.create_broken",
        ),
        "tier_expert": AgentRegistryConfig(
            name="tier_expert",
            display_name="Tier",
            description="",
            factory_function=f"{__name__}.raising_factory",
            tier_requirement="enterprise",
        ),
    }
    monkeypatch.setattr(component_registry, "list_agents", lambda: dict(agents))
    return agents


def _build(tmp_path, tier="enterprise", **kwargs):
    from lobster.agents.graph import create_bioinformatics_graph
    from lobster.core.runtime.data_manager import DataManagerV2

    manager = DataManagerV2(workspace_path=tmp_path)
    _, metadata = create_bioinformatics_graph(
        manager, subscription_tier=tier, interactive=False, **kwargs
    )
    return metadata


def test_a_factory_that_raises_is_reported_in_the_graph_metadata(
    graph_agents, tmp_path
):
    metadata = _build(tmp_path, enabled_agents=["research_agent", "raising_expert"])
    assert metadata.failed_agents["raising_expert"] == graph.REASON_FACTORY_RAISED
    assert "raising_expert" not in [a.name for a in metadata.available_agents]
    assert "research_agent" in [a.name for a in metadata.available_agents]


def test_an_import_failure_is_reported_in_the_graph_metadata(graph_agents, tmp_path):
    metadata = _build(
        tmp_path, enabled_agents=["research_agent", "import_broken_expert"]
    )
    assert metadata.failed_agents["import_broken_expert"] == graph.REASON_IMPORT_FAILED


@pytest.mark.parametrize("retired", sorted(RETIRED_AGENT_NAMES))
def test_a_retired_name_in_the_enabled_list_builds_its_owner(
    retired, graph_agents, tmp_path
):
    """A stored session's agent list reaches the graph through enabled_agents."""
    metadata = _build(tmp_path, enabled_agents=["research_agent", retired])
    # The owner runs in place of the retired name; its factory raises here,
    # so the owner shows as failed and the retired name does not appear.
    assert metadata.failed_agents[RETIRED_AGENT_NAMES[retired]] == (
        graph.REASON_FACTORY_RAISED
    )
    assert retired not in metadata.failed_agents


def test_tier_and_config_omissions_carry_distinct_labels(graph_agents, tmp_path):
    metadata = _build(
        tmp_path, tier="free", enabled_agents=["research_agent", "tier_expert"]
    )
    assert metadata.failed_agents["tier_expert"] == graph.REASON_TIER
    assert metadata.failed_agents["raising_expert"] == graph.REASON_NOT_IN_CONFIG
    assert graph.REASON_TIER != graph.REASON_NOT_IN_CONFIG
