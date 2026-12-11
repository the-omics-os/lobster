"""Prompt and tool descriptions must describe tools and count sources that exist."""

from lobster.agents.transcriptomics.annotation_expert import annotation_expert
from lobster.agents.transcriptomics.prompts import (
    create_annotation_expert_prompt,
    create_de_analysis_expert_prompt,
    create_transcriptomics_expert_prompt,
)
from lobster.testing.provenance_replay import RecordingDataManager, factory_tools

from .contract_cases import setup_semantic_source


def test_prompt_names_only_bound_tools():
    assert "check_data_status" not in create_annotation_expert_prompt()


def test_annotation_descriptions_do_not_require_parent_tool(tmp_path, monkeypatch):
    dm = RecordingDataManager(workspace_path=tmp_path)
    setup_semantic_source(dm, monkeypatch)
    tools = factory_tools(
        annotation_expert, "lobster.agents.transcriptomics.annotation_expert", dm
    )
    names = {
        "annotate_cell_types_auto",
        "manually_annotate_clusters",
        "collapse_clusters_to_celltype",
        "mark_clusters_as_debris",
        "suggest_debris_clusters",
        "apply_annotation_template",
        "annotate_cell_types_semantic",
    }
    assert names <= tools.keys()
    for name in names:
        assert "check_data_status" not in tools[name].description


def test_prompt_guidance_matches_supported_methods_and_counts():
    assert 'algorithm="louvain"' not in create_transcriptomics_expert_prompt()
    prompt = create_de_analysis_expert_prompt()
    assert "Always use adata.raw.X" not in prompt
    assert "Use adata.raw.X for count matrices" not in prompt
    assert "layers['counts']" in prompt
