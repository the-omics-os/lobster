"""fast_dataset_search refuses a repository name no provider can search instead of
falling back to GEO, lists the searchable names, and keeps its activity."""

import sys
from pathlib import Path

import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.services.data_access.content_access_service import (
    searchable_dataset_types,
)
from lobster.tools.providers.base_provider import DatasetType, ProviderCapability

sys.path.insert(0, str(Path(__file__).parent))
from research_agent_tools import agent_tools, call  # noqa: E402


def _registry():
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.services.data_access.content_access_service import ContentAccessService

    dm = DataManagerV2(workspace_path=Path("/tmp/does-not-exist-r"))  # nosec B108 # fixed test path, not a shared temp file
    return ContentAccessService(dm).registry


def test_searchable_types_are_the_ones_a_discovery_provider_supports():
    types = searchable_dataset_types(_registry())

    assert {
        DatasetType.GEO,
        DatasetType.SRA,
        DatasetType.PRIDE,
        DatasetType.MASSIVE,
    } <= types
    # declared by providers that cannot discover datasets
    assert not {DatasetType.BIOPROJECT, DatasetType.ARRAYEXPRESS} & types


def test_searchable_types_come_from_the_registry(monkeypatch):
    from lobster.services.data_access import content_access_service as module

    class Provider:
        supported_dataset_types = [DatasetType.ENA]

        def get_capabilities(self):
            return {ProviderCapability.DISCOVER_DATASETS: True}

    registry = type("Registry", (), {})()
    registry.get_providers_for_capability = lambda capability: [Provider()]

    assert module.searchable_dataset_types(registry) == {DatasetType.ENA}


@pytest.mark.parametrize(
    "name", ["arrayexpress", "ena", "bioproject", "biosample", "dbgap", "proteomics"]
)
def test_unknown_name_refuses_and_lists_the_searchable_names(tmp_path, name):
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as tools:
        text, status = call(
            tools["fast_dataset_search"], query="lung cancer", data_type=name
        )

    assert status == "error"
    reply = parse_tool_error(text)
    assert reply is not None and reply.refused
    assert name in reply.what
    assert {"geo", "sra", "pride", "massive"} <= set(reply.valid_values)
    assert "omics types are not repository names" in reply.why + reply.next_step
    assert dm.provenance.activities == []


def test_geo_search_keeps_its_activity_with_entity_ids(tmp_path, monkeypatch):
    from lobster.services.data_access import content_access_service as module

    def search(self, query, dataset_type, max_results, filters=None):
        return (
            "## GEO Dataset Results\n**Total Results**: 2\n- **GSE1**: a\n- **GSE2**: b",
            {},
            None,
        )

    monkeypatch.setattr(module.ContentAccessService, "discover_datasets", search)
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as tools:
        text, status = call(
            tools["fast_dataset_search"], query="lung cancer", data_type="geo"
        )

    assert status == "success" and "GSE1" in text
    [activity] = dm.provenance.activities
    assert activity["type"] == "fast_dataset_search"
    assert activity["agent"] == "research_agent"
    assert activity["parameters"]["query"] == "lung cancer"
    assert isinstance(activity["timestamp"], str) and activity["timestamp"]
    assert len(activity["outputs"]) == 2
    for entity_id in activity["outputs"]:
        entity = dm.provenance.entities[entity_id]
        assert entity["metadata"]["accession"] in {"GSE1", "GSE2"}
        assert entity["metadata"]["repository"] == "geo"
