"""Publication cache files are entities, not analysis steps or modality consumers."""

import copy
import hashlib
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.schemas.publication_queue import PublicationQueueEntry
from lobster.testing import RecordedResponse
from lobster.testing import contract_doubles as doubles

sys.path.insert(0, str(Path(__file__).parent))
from research_agent_tools import agent_tools, call  # noqa: E402

CONTENT = {
    "source": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8765432/",
    "parser": "pmc_xml",
    "methods_text": "Use scanpy.",
    "software_detected": ["scanpy"],
}


@pytest.mark.parametrize("format", ["markdown", "json"])
@pytest.mark.parametrize("provenance", [False, True])
def test_cache_file_entity_does_not_change_steps_or_pending_modalities(
    tmp_path, format, provenance
):
    dm = DataManagerV2(workspace_path=tmp_path, enable_provenance=provenance)
    dm.store_modality("cells", ad.AnnData(np.ones((2, 2))))
    pending = dm._stored_since_log
    pending_before = copy.deepcopy(pending)
    assert pending_before
    activities = copy.deepcopy(dm.provenance.activities) if provenance else None
    entities = set(dm.provenance.entities) if provenance else set()

    saved = dm.cache_publication_content("PMID:35042229", CONTENT, format=format)

    filename = (
        "PMID_35042229.md"
        if format == "markdown"
        else hashlib.md5(CONTENT["source"].encode(), usedforsecurity=False).hexdigest()
        + ".json"
    )
    assert saved == dm.literature_cache_dir / "publications" / filename
    assert saved.is_file()
    if format == "json":
        assert saved.read_text() == json.dumps(CONTENT, indent=2)
    else:
        assert "## Methods Section\n\nUse scanpy." in saved.read_text()
    assert dm._stored_since_log is pending and pending == pending_before
    if provenance:
        assert dm.provenance.activities == activities
        added = set(dm.provenance.entities) - entities
        assert len(added) == 1
        entity = dm.provenance.entities[added.pop()]
        assert entity["uri"] == str(saved)
        assert entity["metadata"] == {"identifier": "PMID:35042229", "format": format}
        assert entity["format"] == format
    else:
        assert dm.provenance is None


def test_publication_tool_records_only_its_real_step_when_content_is_cached(
    tmp_path, monkeypatch
):
    from lobster.tools import rate_limiter

    monkeypatch.setattr(rate_limiter, "_POOL_INITIALIZED", True)
    monkeypatch.setattr(rate_limiter, "_REDIS_POOL", None)
    dm = DataManagerV2(workspace_path=tmp_path)
    dm.publication_queue.add_entry(
        PublicationQueueEntry(
            entry_id="pub_queue_35042229",
            pmid="35042229",
            pmc_id="PMC8765432",
            title="Single-cell atlas of the lung",
            status="pending",
        )
    )
    body = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "recorded"
        / "pmc_article.xml"
    )
    served = doubles.serve(
        [
            RecordedResponse(
                r"https://pmc\.ncbi\.nlm\.nih\.gov/api/oai/v1/mh/",
                body,
                content_type="text/xml",
            ),
            RecordedResponse(r"efetch\.fcgi\?db=pmc&", body, content_type="text/xml"),
        ],
        "recorded",
    )
    with agent_tools(dm) as tools, pytest.MonkeyPatch.context() as mp:
        http = doubles.RecordedHTTP(doubles.SocketGuard(), served)
        http.install(mp)
        text, status = call(
            tools["process_publication_entry"],
            entry_id="pub_queue_35042229",
            extraction_tasks="methods",
        )
        assert http.guard.attempts == []
    assert status == "success", text
    assert [activity["type"] for activity in dm.provenance.activities] == [
        "process_publication_entry"
    ]
    assert dm.provenance.activities[0]["ir"] is not None
    assert any(
        entity["metadata"].get("identifier") == "PMC8765432"
        for entity in dm.provenance.entities.values()
    )
