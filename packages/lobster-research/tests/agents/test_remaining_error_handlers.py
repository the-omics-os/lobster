"""Remaining compound exception handlers must not disguise failures as replies."""

import ast
import importlib
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error

sys.path.insert(0, str(Path(__file__).parent))
from research_agent_tools import agent_tools, call  # noqa: E402


@pytest.mark.parametrize(
    "agent_file",
    [
        "research/research_agent.py",
        "data_expert/data_expert.py",
    ],
)
def test_no_tool_blanket_handler_returns_failure_text(agent_file):
    source = Path(__file__).resolve().parents[2] / "lobster" / "agents" / agent_file
    for fn in ast.walk(ast.parse(source.read_text())):
        if not isinstance(fn, ast.FunctionDef):
            continue
        if not any(
            isinstance(d, ast.Name) and d.id == "tool" for d in fn.decorator_list
        ):
            continue
        for statement in fn.body:
            if not isinstance(statement, ast.Try):
                continue
            for handler in statement.handlers:
                if (
                    isinstance(handler.type, ast.Name)
                    and handler.type.id == "Exception"
                ):
                    assert not any(
                        isinstance(node, ast.Return) for node in ast.walk(handler)
                    ), fn.name


@pytest.mark.parametrize(
    "name,module,method,args",
    [
        (
            "load_modality",
            "lobster.services.data_management.modality_management_service",
            "ModalityManagementService.load_modality",
            {
                "modality_name": "loaded",
                "file_path": "source.h5ad",
                "adapter": "transcriptomics_single_cell",
            },
        ),
        (
            "concatenate_samples",
            "lobster.services.data_management.concatenation_service",
            "ConcatenationService.concatenate_from_modalities",
            {"sample_modalities": ["cells", "other"], "output_modality_name": "joined"},
        ),
    ],
)
def test_compound_data_handler_raises_failure(
    tmp_path, monkeypatch, name, module, method, args
):
    def broken(self, *args, **kwargs):
        raise RuntimeError("compound handler probe")

    owner, attr = method.split(".")
    monkeypatch.setattr(getattr(importlib.import_module(module), owner), attr, broken)
    dm = DataManagerV2(workspace_path=tmp_path)
    table = ad.AnnData(np.ones((2, 3)))
    dm.store_modality("cells", table)
    dm.store_modality("other", table.copy())
    table.write_h5ad(dm.workspace_path / "source.h5ad")
    with agent_tools(dm, factory_name="data_expert_agent") as tools:
        text, status = call(tools[name], **args)
    error = parse_tool_error(text)
    assert status == "error" and error is not None and error.kind == "failed", text
    assert "compound handler probe" in error.why
    assert dm.list_modalities() == ["cells", "other"]
    assert dm.provenance.activities == []


@pytest.mark.parametrize("cached", [False, True])
def test_metadata_validation_fetch_and_cache_errors_are_failures(
    tmp_path, monkeypatch, cached
):
    from lobster.services.data_access.geo_service import GEOService

    def broken(*args, **kwargs):
        raise RuntimeError("metadata handler probe")

    dm = DataManagerV2(workspace_path=tmp_path)
    if cached:
        dm.metadata_store["GSE30720"] = {"metadata": {"title": "Synthetic cache"}}
        monkeypatch.setattr(dm.download_queue, "list_entries", broken)
    else:
        monkeypatch.setattr(GEOService, "fetch_metadata_only", broken)
    with agent_tools(dm) as tools:
        text, status = call(
            tools["validate_dataset_metadata"],
            identifier="GSE30720",
            required_fields="condition",
            add_to_queue=False,
        )
    error = parse_tool_error(text)
    assert status == "error" and error is not None and error.kind == "failed", text
    assert "metadata handler probe" in error.why
    assert dm.provenance.activities == []


def test_invalid_required_values_json_refuses_before_metadata_fetch(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as tools:
        text, status = call(
            tools["validate_dataset_metadata"],
            identifier="GSE30720",
            required_fields="condition",
            required_values="{",
            add_to_queue=False,
        )
    error = parse_tool_error(text)
    assert status == "error" and error is not None and error.kind == "refused", text
    assert "required_values" in error.what and "JSON" in error.next_step
    assert dm.provenance.activities == []
