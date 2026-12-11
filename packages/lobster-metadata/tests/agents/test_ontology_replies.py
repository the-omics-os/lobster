"""standardize_disease_term and standardize_tissue_term: the reply names what
matched, prints the ontology id, and a missing optional backend refuses."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from lobster.services.metadata.disease_ontology_service import DiseaseOntologyService  # noqa: E402


@pytest.fixture
def service():
    DiseaseOntologyService.reset_instance()
    service = DiseaseOntologyService()
    yield service
    DiseaseOntologyService.reset_instance()


def test_json_backend_reply_names_the_matcher_and_the_ontology_id(service):
    matches = service.match_disease("colorectal cancer")

    assert [m.match_type for m in matches] == ["exact_keyword"]
    assert matches[0].metadata["mondo_id"]
    assert service.matcher_name == "keyword"


def test_embeddings_backend_falling_back_names_keyword(service, monkeypatch):
    config = service._config.model_copy(update={"backend": "embeddings"})
    monkeypatch.setattr(
        DiseaseOntologyService, "_load_from_json", lambda self, p: config
    )
    monkeypatch.setitem(
        __import__("sys").modules, "lobster.vector.service", None
    )  # import fails -> keyword backend
    DiseaseOntologyService.reset_instance()
    service = DiseaseOntologyService()

    assert service.backend_unavailable is not None
    assert service.matcher_name == "keyword (embeddings backend unavailable)"


def test_match_disease_names_the_matcher_it_used(service):
    assert service.match_disease("crc")[0].match_type == "exact_keyword"


# --- the tool replies -------------------------------------------------------


@pytest.fixture
def tools(monkeypatch, tmp_path):
    """metadata_assistant's bound tools behind the kit doubles; a spy on the
    provenance log is exposed as ``tools.log``."""
    from lobster.core.runtime.data_manager import DataManagerV2

    dm = DataManagerV2(workspace_path=tmp_path)
    log = []
    monkeypatch.setattr(
        DataManagerV2,
        "log_tool_usage",
        lambda self, *a, **k: log.append((a, k)),
        raising=False,
    )
    from metadata_agent_tools import agent_tools

    with agent_tools(dm) as bound:
        yield bound | {"log": log, "_dm": dm}


def _call(tool, **args):
    out = tool.invoke({"type": "tool_call", "id": "c", "name": tool.name, "args": args})
    return getattr(out, "content", out), getattr(out, "status", "success")


def test_disease_reply_prints_the_mondo_id_the_matcher_and_the_list_size(tools):
    text, status = _call(tools["standardize_disease_term"], term="crc")

    assert status == "success"
    assert "Colorectal Cancer" in text
    assert "MONDO:" in text  # the config's disease carries a mondo id
    assert "matcher: keyword" in text
    assert "list covers 4 diseases" in text
    [(args, kwargs)] = tools["log"]
    assert kwargs["agent"] == "metadata_assistant"
    assert isinstance(kwargs["description"], str)


def test_tissue_term_without_the_vector_backend_refuses(tools, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "lobster.vector.service", None)
    text, status = _call(tools["standardize_tissue_term"], term="liver tissue")

    assert status == "error"
    assert "lobster-metadata[vector-search]" in text


def test_tissue_term_matches_with_a_working_vector_service(tools):
    text, status = _call(tools["standardize_tissue_term"], term="liver")

    assert status == "success" and "UBERON" in text
