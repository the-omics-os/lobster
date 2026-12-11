"""Tool contract of the visualization expert, run by the kit."""

import re

import pytest
from viz_cases import make_cells

from lobster.testing.contract_kit import (
    ParamEffectCase,
    ToolCase,
    ToolContractTestMixin,
    stores,
)

MOD = "cells"


def text(reply) -> str:
    return str(getattr(reply, "content", reply))


def saved(reply, dm):
    check = text(reply)
    assert check.startswith("STATUS: SUCCESS") and "figure_ref=" in check, check
    assert dm.figure_store.list().items, "no figure revision in the store"


def preview(*markers):
    def check(reply, dm):
        check = text(reply)
        assert check.startswith("STATUS: DRY_RUN"), check
        for marker in markers:
            assert marker in check, check

    return check


def ready(reply, dm):
    check = text(reply)
    assert "cluster_columns=leiden_res0_5" in check
    assert "create_umap_plot(basis=X_pca)" in check, check


def reported(reply, dm):
    assert "figure_ref=f_kit@r_kit" in text(reply)


def history(reply, dm):
    assert "LEGACY" in text(reply)


def with_saved_ref(dm, mp) -> None:
    """A figure store that holds one revision ref (the tool only formats it)."""
    mp.setattr(dm.figure_store, "read_record", lambda ref: {"figure_id": ref})


@pytest.mark.contract
class TestVisualizationToolContract(ToolContractTestMixin):
    agent_module = "lobster.agents.visualization_expert"
    factory_name = "visualization_expert"
    expected_tools = {
        "check_visualization_readiness",
        "create_umap_plot",
        "create_qc_plots",
        "create_violin_plot",
        "create_feature_plot",
        "create_dot_plot",
        "create_heatmap",
        "create_elbow_plot",
        "create_cluster_composition_plot",
        "get_visualization_history",
        "report_visualization_complete",
    }
    prompt_allowed_names = {
        "assess_data_quality": "a transcriptomics tool the prompt names as a prerequisite",
        "plot_type": "a reply field, not a tool",
    }

    def tool_cases(self):
        cells = stores(MOD, make_cells())
        return [
            ToolCase(
                "check_visualization_readiness", {"modality_name": MOD}, cells, ready
            ),
            # one saving case per producer, then previews that check the drawn data
            ToolCase("create_umap_plot", {"modality_name": MOD, "color_by": "sample"}, cells, saved),
            ToolCase("create_qc_plots", {"modality_name": MOD}, cells, saved),
            ToolCase(
                "create_violin_plot",
                {"modality_name": MOD, "genes": ["gene_0"], "groupby": "leiden_res0_5"},
                cells,
                saved,
            ),
            ToolCase(
                "create_feature_plot", {"modality_name": MOD, "genes": ["gene_0"]}, cells, saved
            ),
            ToolCase(
                "create_dot_plot",
                {"modality_name": MOD, "genes": ["gene_0"], "groupby": "leiden_res0_5"},
                cells,
                saved,
            ),
            ToolCase(
                "create_heatmap",
                {"modality_name": MOD, "genes": ["gene_0"], "groupby": "leiden_res0_5"},
                cells,
                saved,
            ),
            ToolCase("create_elbow_plot", {"modality_name": MOD}, cells, saved),
            ToolCase(
                "create_cluster_composition_plot",
                {"modality_name": MOD, "cluster_col": "leiden_res0_5"},
                cells,
                saved,
            ),
            ToolCase(
                "create_umap_plot",
                {"modality_name": MOD, "color_by": "sample", "basis": "X_pca", "save_plot": False},
                cells,
                preview("basis=X_pca"),
                label="pca basis",
            ),
            ToolCase(
                "create_umap_plot",
                {"modality_name": MOD, "color_by": "leiden_res0_5", "save_plot": False},
                cells,
                preview("color_by=leiden_res0_5"),
                label="cluster key",
            ),
            ToolCase(
                "create_qc_plots",
                {"modality_name": MOD, "metrics": ["percent_mito"], "save_plot": False},
                cells,
                preview("metrics=percent_mito"),
                label="one metric",
            ),
            ToolCase(
                "create_heatmap",
                {
                    "modality_name": MOD,
                    "groupby": "leiden_res0_5",
                    "genes": ["gene_0", "MISSING_X"],
                    "save_plot": False,
                },
                cells,
                preview("matrix=raw", "genes_missing=MISSING_X"),
                label="missing gene named",
            ),
            ToolCase(
                "get_visualization_history", {}, cells, history
            ),
            ToolCase(
                "report_visualization_complete",
                {"requesting_agent": "supervisor", "figure_ref": "f_kit@r_kit"},
                with_saved_ref,
                reported,
            ),
        ]

    def param_effect_cases(self):
        cells = stores(MOD, make_cells())

        def basis(dm, reply):
            return re.search(r"basis=(\S+)", text(reply)).group(1)

        return [
            ParamEffectCase(
                "create_umap_plot",
                {"modality_name": MOD, "color_by": "sample", "save_plot": False},
                "basis",
                ("X_umap", "X_pca"),
                cells,
                basis,
                reply_numbers=lambda dm: (),
            ),
            ParamEffectCase(
                "create_dot_plot",
                {
                    "modality_name": MOD,
                    "genes": ["gene_0"],
                    "groupby": "leiden_res0_5",
                    "save_plot": False,
                },
                "use_raw",
                (True, False),
                cells,
                lambda dm, reply: re.search(r"matrix=(\w+)", text(reply)).group(1),
                reply_numbers=lambda dm: (),
            ),
        ]
