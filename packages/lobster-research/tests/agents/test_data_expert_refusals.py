"""Unknown modalities refuse; broken inspection fails without changing data."""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.schemas.download_queue import DownloadQueueEntry
from lobster.core.tool_contract.errors import ToolRefusal
from lobster.core.tool_contract.protocol import parse_tool_error

sys.path.insert(0, str(Path(__file__).parent))
from research_agent_tools import agent_tools, call  # noqa: E402


@pytest.mark.parametrize(
    "name,args",
    [
        ("get_modality_details", {"modality_name": "missing"}),
        ("remove_modality", {"modality_name": "missing"}),
        (
            "concatenate_samples",
            {
                "sample_modalities": ["missing", "cells"],
                "output_modality_name": "joined",
            },
        ),
    ],
)
def test_unknown_modality_refuses_with_loaded_names(tmp_path, name, args):
    dm = DataManagerV2(workspace_path=tmp_path)
    dm.store_modality("cells", ad.AnnData(np.ones((2, 3))))
    with agent_tools(dm, factory_name="data_expert_agent") as tools:
        text, status = call(tools[name], **args)
    assert status == "error", text
    error = parse_tool_error(text)
    assert error is not None and error.kind == "refused"
    assert "missing" in text and "cells" in text
    assert dm.list_modalities() == ["cells"]
    assert dm.provenance.activities == []


def test_broken_inspection_fails_instead_of_returning_success_text(
    tmp_path, monkeypatch
):
    from lobster.services.data_management.modality_management_service import (
        ModalityManagementService,
    )

    def broken(self, modality_name):
        raise RuntimeError("inspection broke")

    monkeypatch.setattr(ModalityManagementService, "get_modality_info", broken)
    dm = DataManagerV2(workspace_path=tmp_path)
    dm.store_modality("cells", ad.AnnData(np.ones((2, 3))))
    with agent_tools(dm, factory_name="data_expert_agent") as tools:
        text, status = call(tools["get_modality_details"], modality_name="cells")
    assert status == "error", text
    error = parse_tool_error(text)
    assert error is not None and error.kind == "failed"
    assert "inspection broke" in error.why
    assert dm.list_modalities() == ["cells"]
    assert dm.provenance.activities == []


@pytest.fixture
def queued_dm(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path)
    dm.download_queue.add_entry(
        DownloadQueueEntry(
            entry_id="contract_download",
            dataset_id="GSE30720",
            database="geo",
        )
    )
    return dm


def test_unknown_download_entry_refuses_with_available_entries(queued_dm):
    with agent_tools(queued_dm, factory_name="data_expert_agent") as tools:
        text, status = call(tools["execute_download_from_queue"], entry_id="missing")
    error = parse_tool_error(text)
    assert status == "error" and error is not None and error.kind == "refused"
    assert "missing" in text and "contract_download" in error.valid_values
    assert queued_dm.download_queue.get_entry("contract_download").status == "pending"
    assert queued_dm.provenance.activities == []


@pytest.mark.parametrize(
    "requirement,database", [("normalized", "geo"), ("gene_counts", "pride")]
)
def test_unsupported_download_requirement_refuses(queued_dm, requirement, database):
    queued_dm.download_queue.add_entry(
        DownloadQueueEntry(
            entry_id="unsupported_download",
            dataset_id="PXD084218" if database == "pride" else "GSE30720",
            database=database,
        )
    )
    with agent_tools(queued_dm, factory_name="data_expert_agent") as tools:
        text, status = call(
            tools["execute_download_from_queue"],
            entry_id="unsupported_download",
            data_requirement=requirement,
        )
    error = parse_tool_error(text)
    assert status == "error" and error is not None and error.kind == "refused"
    assert "gene_counts" in text
    assert queued_dm.provenance.activities == []


def test_unreadable_download_queue_fails(queued_dm, monkeypatch):
    def broken():
        raise RuntimeError("cannot read queue")

    monkeypatch.setattr(queued_dm.download_queue, "list_entries", broken)
    with agent_tools(queued_dm, factory_name="data_expert_agent") as tools:
        text, status = call(
            tools["execute_download_from_queue"], entry_id="contract_download"
        )
    error = parse_tool_error(text)
    assert status == "error" and error is not None and error.kind == "failed"
    assert "cannot read queue" in error.why
    assert queued_dm.provenance.activities == []


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("download offline"),
        ToolRefusal("import refused", "unusable source", "choose another source"),
    ],
)
def test_download_exception_uses_error_protocol_and_preserves_refusal(
    queued_dm, monkeypatch, failure
):
    from lobster.tools.download_orchestrator import DownloadOrchestrator

    def broken(self, *args, **kwargs):
        raise failure

    monkeypatch.setattr(DownloadOrchestrator, "execute_download", broken)
    with agent_tools(queued_dm, factory_name="data_expert_agent") as tools:
        text, status = call(
            tools["execute_download_from_queue"], entry_id="contract_download"
        )
    error = parse_tool_error(text)
    assert status == "error" and error is not None
    if isinstance(failure, ToolRefusal):
        assert error == failure.reply
    else:
        assert error.kind == "failed" and "download offline" in error.why
    assert queued_dm.download_queue.get_entry("contract_download").status == "pending"
    assert queued_dm.provenance.activities == []
