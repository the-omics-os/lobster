"""Agent loading: retired names, the package map and the reason an agent is missing."""

import logging
from importlib.metadata import entry_points
from types import SimpleNamespace

import pytest

from lobster.agents import graph
from lobster.config import agent_registry
from lobster.config.agent_registry import (
    RETIRED_AGENT_NAMES,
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
