"""``uns["provenance"]`` has one type, a dict, for every writer and reader."""

import anndata
import numpy as np
import pandas as pd
import pytest

from lobster.core.adapters.metabolomics_adapter import create_lc_ms_adapter
from lobster.core.adapters.proteomics_adapter import ProteomicsAdapter
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.provenance.provenance import ProvenanceTracker
from lobster.core.runtime.data_manager import DataManagerV2


@pytest.mark.parametrize(
    "entities",
    [None, [], [{"name": "explicit", "resolved": False}]],
    ids=["derive", "empty", "explicit"],
)
def test_activity_uses_ir_entities_only_when_unspecified(entities):
    ir = AnalysisStep(
        operation="example",
        tool_name="example",
        description="Example edges",
        library="python",
        code_template="pass",
        imports=[],
        parameters={},
        parameter_schema={},
        input_entities=["ir_input"],
        output_entities=["ir_output"],
    )
    tracker = ProvenanceTracker()
    tracker.create_activity(
        "example", "example_expert", inputs=entities, outputs=entities, ir=ir
    )
    activity = tracker.activities[-1]
    assert activity["inputs"] == (
        [{"name": "ir_input", "resolved": True}] if entities is None else entities
    )
    assert activity["outputs"] == (
        [{"name": "ir_output", "resolved": True}] if entities is None else entities
    )


def _table(tmp_path):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        rng.lognormal(10, 1, (6, 8)),
        index=[f"S{i}" for i in range(6)],
        columns=[f"F{i}" for i in range(8)],
    )
    path = tmp_path / "table.csv"
    frame.to_csv(path)
    return path


@pytest.mark.parametrize(
    "adapter", ["proteomics_ms", "proteomics_affinity", "metabolomics_lc_ms"]
)
def test_load_with_provenance_keeps_one_dict(tmp_path, adapter):
    dm = DataManagerV2(workspace_path=tmp_path / "ws", enable_provenance=True)
    dm.register_adapter("metabolomics_lc_ms", create_lc_ms_adapter(), overwrite=True)

    adata = dm.load_modality(name="m", source=_table(tmp_path), adapter=adapter)

    provenance = adata.uns["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["adapter"]["modality"] == dm.adapters[adapter].get_modality_name()
    assert {"activities", "entities", "agents", "tracker_namespace"} <= set(provenance)


def test_adapter_record_joins_the_tracker_record():
    adata = anndata.AnnData(np.ones((2, 2)))
    adata.uns["provenance"] = {"activities": [{"id": "a1"}]}

    ProteomicsAdapter().add_provenance(adata, {"path": "t.csv"})

    assert adata.uns["provenance"]["activities"] == [{"id": "a1"}]
    assert adata.uns["provenance"]["adapter"]["source"] == {"path": "t.csv"}


def test_an_old_list_is_kept_not_dropped():
    old = [{"adapter": "ProteomicsAdapter", "source": {"path": "old.csv"}}]
    adata = anndata.AnnData(np.ones((2, 2)))
    adata.uns["provenance"] = list(old)

    ProvenanceTracker().add_to_anndata(adata)
    ProteomicsAdapter().add_provenance(adata, {"path": "new.csv"})

    provenance = adata.uns["provenance"]
    assert provenance["adapter_records"] == old
    assert provenance["adapter"]["source"] == {"path": "new.csv"}
    assert "activities" in provenance


def test_extract_reads_nothing_from_an_old_list():
    adata = anndata.AnnData(np.ones((2, 2)))
    adata.uns["provenance"] = [{"adapter": "ProteomicsAdapter"}]

    tracker = ProvenanceTracker()

    assert tracker.extract_from_anndata(adata) is False
    assert tracker.activities == []
