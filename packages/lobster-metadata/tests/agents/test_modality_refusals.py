"""Unknown metadata modalities and nested refusals use the error contract."""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.errors import ToolRefusal
from lobster.core.tool_contract.protocol import parse_tool_error

sys.path.insert(0, str(Path(__file__).parent))
from metadata_agent_tools import agent_tools, call  # noqa: E402


@pytest.fixture
def manager(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path)
    dm.store_modality(
        "cells",
        ad.AnnData(
            np.ones((2, 2)),
            obs=pd.DataFrame(index=["s1", "s2"]),
            var=pd.DataFrame(index=["g1", "g2"]),
        ),
    )
    return dm


@pytest.mark.parametrize(
    "name,extra",
    [
        ("map_samples_by_id", {"target": "cells", "target_type": "modality"}),
        ("read_sample_metadata", {}),
        ("standardize_sample_metadata", {"target_schema": "transcriptomics"}),
        ("validate_dataset_content", {}),
    ],
)
def test_unknown_modality_refuses_without_side_effects(manager, name, extra):
    with agent_tools(manager) as tools:
        text, status = call(
            tools[name], source="missing", source_type="modality", **extra
        )
    reply = parse_tool_error(text)
    assert status == "error" and reply.refused, text
    assert reply.valid_values == ("cells",)
    assert manager.list_modalities() == ["cells"]
    np.testing.assert_array_equal(manager.get_modality("cells").X, np.ones((2, 2)))
    assert manager.provenance.activities == []


def test_mapping_preserves_a_nested_tool_refusal(manager, monkeypatch):
    from lobster.services.metadata.sample_mapping_service import SampleMappingService

    def refuse(*args, **kwargs):
        raise ToolRefusal(
            "Cannot map these samples",
            "Mapping needs confirmation.",
            "Confirm the sample pairs.",
        )

    monkeypatch.setattr(SampleMappingService, "map_samples_by_id", refuse)
    with agent_tools(manager) as tools:
        text, status = call(
            tools["map_samples_by_id"],
            source="cells",
            target="cells",
            source_type="modality",
            target_type="modality",
        )
    reply = parse_tool_error(text)
    assert status == "error" and reply.refused, text
    assert reply.next_step == "Confirm the sample pairs."
    assert manager.provenance.activities == []
