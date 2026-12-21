"""Provenance rule for the research and data expert tools.

A tool that changes state (a queue entry, a workspace file) or whose activity
Cloud's run record reads logs one real step: an AnalysisStep, and outputs that
are a list of entity ids (or empty). A read-only lookup logs nothing. A
publication read caches the text, so a read that worked logs one step that is
not replayed (the kit cases in test_tool_contract.py) and a failed read logs
nothing. No tool passes ir=None.
"""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import lobster.agents.research.research_agent as research
from lobster.services.data_access.content_access_service import ContentAccessService
from lobster.services.data_access.ensembl_service import EnsemblService
from lobster.services.data_access.geo_service import GEOService
from lobster.services.data_access.uniprot_service import UniProtService
from lobster.services.metadata.metadata_validation_service import (
    MetadataValidationService,
)
from lobster.tools.providers.massive_provider import MassIVEProvider
from lobster.tools.providers.pride_provider import PRIDEProvider

sys.path.insert(0, str(Path(__file__).parent))
from research_agent_tools import agent_tools, call  # noqa: E402

SOURCES = [
    Path(research.__file__),
    Path(research.__file__).parents[1] / "data_expert" / "data_expert.py",
]
# lookup tools: no step at all
LOOKUPS = [
    "find_related_entries",
    "fast_abstract_search",
]
PUBLICATION_READS = ["extract_methods", "read_full_publication"]
# state-changing tools: one real step, outputs are entity ids
STEP_TOOLS = [
    "get_dataset_metadata",
    "validate_dataset_metadata",
    "prepare_dataset_download",
]
PUBLICATION = SimpleNamespace(
    title="T",
    uid="1",
    journal="J",
    published="2020",
    doi="10.1/x",
    pmid="1",
    authors=["A"],
    keywords=[],
    abstract="abs",
)


def test_no_tool_passes_ir_none():
    problems = []
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", "") == "log_tool_usage"
            ):
                continue
            for keyword in node.keywords:
                if (
                    keyword.arg == "ir"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is None
                ):
                    problems.append(f"{path.name}:{node.lineno}")
    assert problems == []


def test_state_changing_research_tools_declare_provenance(tmp_path):
    from lobster.core.runtime.data_manager import DataManagerV2

    expected = set(STEP_TOOLS) | {
        "process_publication_entry",
        "process_publication_queue",
    }
    with agent_tools(DataManagerV2(workspace_path=tmp_path)) as tools:
        assert {
            name for name in expected if tools[name].metadata["provenance"]
        } == expected


class _Accepted:
    recommendation = "proceed"
    confidence_score = 1.0
    missing_fields = []
    issues = []
    summary = "ok"


def _canned():
    return (
        patch.object(
            GEOService,
            "fetch_metadata_only",
            lambda self, gid: ({"title": "t", "summary": "s"}, {}),
        ),
        patch.object(
            UniProtService, "get_protein", lambda self, acc: {"primaryAccession": acc}
        ),
        patch.object(
            EnsemblService, "lookup_gene", lambda self, i, expand=False: {"id": i}
        ),
        patch.object(
            PRIDEProvider, "get_project_metadata", lambda self, a: {"title": "t"}
        ),
        patch.object(
            MassIVEProvider, "get_dataset_metadata", lambda self, a: {"title": "t"}
        ),
        patch.object(
            ContentAccessService,
            "extract_metadata",
            lambda self, identifier, source=None: PUBLICATION,
        ),
        patch.object(
            MetadataValidationService,
            "validate",
            lambda self, *a, **k: _Accepted(),
            create=True,
        ),
    )


def _run(tmp_path, name, **args):
    from lobster.core.runtime.data_manager import DataManagerV2

    dm = DataManagerV2(workspace_path=tmp_path)
    patches = _canned()
    for p in patches:
        p.start()
    try:
        with agent_tools(dm) as tools:
            status = call(tools[name], **args)[1]
            return dm, status
    finally:
        for p in reversed(patches):
            p.stop()


@pytest.mark.parametrize("name", LOOKUPS)
def test_lookups_log_nothing(tmp_path, name):
    dm, _ = _run(tmp_path, name, identifier="PMID:12345678")
    assert [a["type"] for a in dm.provenance.activities if a["type"] == name] == []


@pytest.mark.parametrize("name", PUBLICATION_READS)
def test_a_failed_publication_read_logs_nothing(tmp_path, name):
    with patch.object(
        ContentAccessService,
        "get_full_content",
        lambda self, **kwargs: {"error": "no text came back"},
    ):
        dm, status = _run(tmp_path, name, identifier="PMID:12345678")
    assert status == "error"
    assert [a["type"] for a in dm.provenance.activities if a["type"] == name] == []


@pytest.mark.parametrize("name", STEP_TOOLS)
def test_state_changers_log_one_real_step_with_entity_id_outputs(tmp_path, name):
    dm, status = _run(
        tmp_path,
        name,
        identifier="GSE30720",
        accession="GSE30720",
        required_fields="title",
        add_to_queue=False,
    )
    steps = [a for a in dm.provenance.activities if a["type"] == name]
    assert len(steps) == 1, [a["type"] for a in dm.provenance.activities]
    step = steps[0]
    assert step["ir"] is not None and step["agent"] == "research_agent"
    assert isinstance(step["outputs"], list)
    assert all(isinstance(o, str) and o for o in step["outputs"])
    assert not step["ir"].get("exportable", True) or name != "get_dataset_metadata"
