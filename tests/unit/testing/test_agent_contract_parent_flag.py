"""AgentContractTestMixin takes parent status from AGENT_CONFIG.child_agents, so a
parent cannot skip the minimum check by setting is_parent_agent = False."""

import sys
import types
from types import SimpleNamespace

import pytest

from lobster.config.agent_registry import AgentRegistryConfig
from lobster.testing.contract_mixins import AgentContractTestMixin


def _module(monkeypatch, name, children):
    module = types.ModuleType(name)
    module.AGENT_CONFIG = AgentRegistryConfig(
        name=name,
        display_name=name,
        description="toy agent",
        factory_function=f"{name}.toy_expert",
        child_agents=children,
    )
    monkeypatch.setitem(sys.modules, name, module)


def _contract(name, flag, categories, waiver=""):
    contract = AgentContractTestMixin()
    contract.agent_module = name
    contract.factory_name = "toy_expert"
    contract.is_parent_agent = flag
    contract.parent_minimum_waiver = waiver
    contract._require_tools = lambda: [
        SimpleNamespace(metadata={"categories": list(categories)})
    ]
    return contract


def test_a_parent_flagged_as_standalone_fails(monkeypatch):
    _module(monkeypatch, "lobster_toy_parent", ["toy_child"])
    contract = _contract("lobster_toy_parent", False, ["UTILITY"])
    with pytest.raises(AssertionError, match="is_parent_agent=False but"):
        contract.test_minimum_viable_parent()


def test_a_standalone_agent_flagged_as_parent_fails(monkeypatch):
    _module(monkeypatch, "lobster_toy_alone", None)
    contract = _contract("lobster_toy_alone", True, ["IMPORT", "QUALITY", "ANALYZE"])
    with pytest.raises(AssertionError, match="is_parent_agent=True but"):
        contract.test_minimum_viable_parent()


def test_a_parent_missing_the_minimum_fails_without_a_waiver(monkeypatch):
    _module(monkeypatch, "lobster_toy_parent", ["toy_child"])
    contract = _contract("lobster_toy_parent", True, ["DELEGATE", "UTILITY"])
    with pytest.raises(AssertionError, match="missing minimum viable categories"):
        contract.test_minimum_viable_parent()


def test_a_waiver_with_a_reason_lets_a_parent_miss_the_minimum(monkeypatch):
    _module(monkeypatch, "lobster_toy_parent", ["toy_child"])
    contract = _contract(
        "lobster_toy_parent",
        True,
        ["DELEGATE", "UTILITY"],
        waiver="works on data another agent loaded",
    )
    contract.test_minimum_viable_parent()


def test_a_stale_waiver_fails(monkeypatch):
    _module(monkeypatch, "lobster_toy_parent", ["toy_child"])
    contract = _contract(
        "lobster_toy_parent",
        True,
        ["IMPORT", "QUALITY", "ANALYZE"],
        waiver="no longer true",
    )
    with pytest.raises(AssertionError, match="stale parent_minimum_waiver"):
        contract.test_minimum_viable_parent()
