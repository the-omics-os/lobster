"""The real enrichment bridge IR must serialize for log_tool_usage and render for export."""

import ast
import json

from lobster.services.analysis.pathway_enrichment_bridge_service import (
    PathwayEnrichmentBridgeService,
)


def test_enrichment_ir_renders_and_serializes():
    ir = PathwayEnrichmentBridgeService()._create_ir(
        modality_name="sel",
        selection_column="stability_selected",
        gene_list=["ISG15", "MX1"],
        sources=["go", "reactome"],
        fdr_threshold=0.05,
    )
    serialized = json.loads(json.dumps(ir.to_dict()))
    assert set(serialized["parameter_schema"]) == {
        "gene_list",
        "sources",
        "fdr_threshold",
    }
    assert serialized["parameters"]["gene_list"] == ["ISG15", "MX1"]
    assert ir.parameter_schema["sources"].default_value == ["go", "reactome"]
    assert ir.parameter_schema["fdr_threshold"].default_value == 0.05
    ast.parse(ir.render())
