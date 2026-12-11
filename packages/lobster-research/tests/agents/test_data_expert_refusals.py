"""Unknown modalities refuse; broken inspection fails without changing data."""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error

sys.path.insert(0, str(Path(__file__).parent))
from research_agent_tools import agent_tools, call  # noqa: E402


@pytest.mark.parametrize("name", ["get_modality_details", "remove_modality"])
def test_unknown_modality_refuses_with_loaded_names(tmp_path, name):
    dm = DataManagerV2(workspace_path=tmp_path)
    dm.store_modality("cells", ad.AnnData(np.ones((2, 3))))
    with agent_tools(dm, factory_name="data_expert_agent") as tools:
        text, status = call(tools[name], modality_name="missing")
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
