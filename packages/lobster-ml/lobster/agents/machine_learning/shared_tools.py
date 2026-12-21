"""
Shared tool factories for ML agents.

Provides common tool creation functions used across
feature_selection_expert and survival_analysis_expert.
"""

from contextlib import contextmanager
from typing import List, Optional

from langchain_core.tools import tool

from lobster.core.export_scope import WORKSPACE_EXPORT_MESSAGE, WorkspaceExportError
from lobster.core.figures.errors import ManagedPathError
from lobster.core.figures.export_guard import MANAGED_EXPORT_MESSAGE
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.errors import (
    ToolFailure,
    ToolRefusal,
    require_modality,
)
from lobster.services.analysis.pathway_enrichment_bridge_service import (
    PathwayEnrichmentBridgeService,
    PathwayEnrichmentError,
)
from lobster.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "create_feature_selection_tools",
    "create_survival_analysis_tools",
    "with_tool_contract",
]


def with_tool_contract(tools: List) -> List:
    """Every tool answers with the one error reply (refused or failed)."""
    from lobster.core.tool_contract.apply import apply_tool_contract

    return [apply_tool_contract(tool) for tool in tools]


def create_feature_selection_tools(
    data_manager: DataManagerV2,
    agent_name: str = "feature_selection_expert",
) -> List:
    """
    Create tools for the feature selection expert agent.

    Args:
        data_manager: DataManagerV2 instance for data access

    Returns:
        List of tools for feature selection
    """
    from lobster.services.ml.feature_selection_service import (
        FeatureSelectionService,
        _fit_rows,
        _fit_rows_line,
    )

    fs_service = FeatureSelectionService()
    pathway_bridge_service = PathwayEnrichmentBridgeService()

    @tool
    def run_stability_selection(
        modality_name: str,
        target_column: str,
        n_features: int = 100,
        n_rounds: int = 10,
        method: str = "random_forest",
        task: str = "auto",
    ) -> str:
        """
        Run stability-based feature selection using subsampling.

        Trains models on subsamples and ranks features by how often a round
        put them among the top ``n_features``. A feature is selected when at
        least 60% of the rounds did.

        Args:
            modality_name: Name of the modality to analyze
            target_column: Column in obs containing target variable
            n_features: Number of top features to select
            n_rounds: Number of bootstrap rounds
            method: Selection method ("xgboost", "random_forest", "lasso");
                xgboost needs the lobster-ml[xgboost] extra
            task: "classification", "regression" or "auto" (a numeric target
                with 3 to 20 levels must be named)

        Returns:
            Summary of feature selection results
        """
        if modality_name not in data_manager.list_modalities():
            return f"Modality '{modality_name}' not found. Available: {data_manager.list_modalities()}"

        adata = data_manager.get_modality(modality_name)

        with _selection_refusals("stability selection"):
            adata_result, stats, ir = fs_service.stability_selection(
                adata=adata,
                target_column=target_column,
                n_features=n_features,
                n_rounds=n_rounds,
                method=method,
                task=task,
            )

        # Store result
        result_name = f"{modality_name}_feature_selected"
        data_manager.store_modality(
            name=result_name,
            adata=adata_result,
            parent_name=modality_name,
            step_summary=f"Stability selection: {n_features} features",
        )

        data_manager.log_tool_usage(
            tool_name="run_stability_selection",
            parameters={
                "modality_name": modality_name,
                "n_features": n_features,
                "n_rounds": n_rounds,
                "method": method,
                "task": task,
            },
            description=stats,
            ir=ir,
            agent=agent_name,
        )

        # Format response
        response = f"""Stability-based feature selection complete!

**Method**: {stats["method"]} ({stats["task"]}) with {n_rounds} subsampling rounds

**Results**:
- Total features: {stats["n_total_features"]}
- Selected features: {stats["n_selected_features"]} (top {n_features} per round, probability >= 0.6)
- Average selection probability: {stats["avg_selection_probability"]:.2f}

**Top 10 Features**:
"""
        for f in stats["top_features"][:10]:
            response += f"  {f['rank']}. {f['feature']} (importance={f['mean_importance']:.4f}, prob={f['selection_probability']:.2f})\n"

        response += f"\n**Result stored as**: '{result_name}'"

        response += "\n\n" + _fit_rows_line(modality_name, _fit_rows(adata))
        return response

    run_stability_selection.metadata = {"categories": ["ANALYZE"], "provenance": True}
    run_stability_selection.tags = ["ANALYZE"]

    @tool
    def run_lasso_selection(
        modality_name: str,
        target_column: str,
        alpha: float = 0.1,
        task: str = "auto",
    ) -> str:
        """
        Run LASSO (L1) feature selection.

        Uses L1 regularization to automatically select features
        by driving coefficients to zero.

        Args:
            modality_name: Name of the modality to analyze
            target_column: Column in obs containing target variable
            alpha: Regularization strength (higher = more sparsity)
            task: "classification", "regression" or "auto" (a numeric target
                with 3 to 20 levels must be named)

        Returns:
            Summary of LASSO selection results
        """
        if modality_name not in data_manager.list_modalities():
            return f"Modality '{modality_name}' not found."

        adata = data_manager.get_modality(modality_name)

        with _selection_refusals("LASSO selection"):
            adata_result, stats, ir = fs_service.lasso_selection(
                adata=adata,
                target_column=target_column,
                alpha=alpha,
                task=task,
            )

        result_name = f"{modality_name}_lasso_selected"
        data_manager.store_modality(
            name=result_name,
            adata=adata_result,
            parent_name=modality_name,
            step_summary=f"LASSO selection: {stats['n_selected_features']} features",
        )

        data_manager.log_tool_usage(
            tool_name="run_lasso_selection",
            parameters={
                "modality_name": modality_name,
                "alpha": alpha,
                "task": task,
            },
            description=stats,
            ir=ir,
            agent=agent_name,
        )

        response = f"""LASSO feature selection complete ({stats["task"]})!

**Parameters**: alpha={alpha}

**Results**:
- Total features: {stats["n_total_features"]}
- Selected features: {stats["n_selected_features"]} ({stats["selection_rate"]:.1%})

**Top Features by Coefficient**:
"""
        for f in stats["top_features"][:10]:
            response += f"  - {f['feature']}: {f['coefficient']:.4f}\n"

        response += f"\n**Result stored as**: '{result_name}'"

        response += "\n\n" + _fit_rows_line(modality_name, _fit_rows(adata))
        return response

    run_lasso_selection.metadata = {"categories": ["ANALYZE"], "provenance": True}
    run_lasso_selection.tags = ["ANALYZE"]

    @tool
    def run_variance_filter(
        modality_name: str,
        percentile: float = 10.0,
    ) -> str:
        """
        Filter low-variance features.

        Removes features below the specified variance percentile. The result
        modality holds only the kept features.

        Args:
            modality_name: Name of the modality to filter
            percentile: Remove features below this variance percentile

        Returns:
            Summary of variance filtering
        """
        if modality_name not in data_manager.list_modalities():
            return f"Modality '{modality_name}' not found."

        adata = data_manager.get_modality(modality_name)

        with _selection_refusals("the variance filter"):
            adata_result, stats, ir = fs_service.variance_filter(
                adata=adata,
                percentile=percentile,
            )

        result_name = f"{modality_name}_variance_filtered"
        data_manager.store_modality(
            name=result_name,
            adata=adata_result,
            parent_name=modality_name,
            step_summary=f"Variance filter: kept {stats['n_selected_features']} features",
        )

        data_manager.log_tool_usage(
            tool_name="run_variance_filter",
            parameters={"modality_name": modality_name, "percentile": percentile},
            description=stats,
            ir=ir,
            agent=agent_name,
        )

        return (
            f"""Variance filtering complete!

**Threshold**: {stats["variance_threshold"]:.6f} (percentile {percentile})

**Results**:
- Original features: {stats["n_total_features"]}
- Kept features: {stats["n_selected_features"]}
- Removed features: {stats["n_removed_features"]} ({stats["removal_rate"]:.1%})

**Result stored as**: '{result_name}'"""
            + "\n\n"
            + _fit_rows_line(modality_name, _fit_rows(adata))
        )

    run_variance_filter.metadata = {"categories": ["FILTER"], "provenance": True}
    run_variance_filter.tags = ["FILTER"]

    @tool
    def enrich_pathways_for_selected_features(
        modality_name: str,
        selection_method: Optional[str] = None,
        sources: Optional[List[str]] = None,
        fdr_threshold: float = 0.05,
    ) -> str:
        """
        Perform pathway enrichment on features selected by feature selection.

        IMPORTANT: Call this AFTER stability_selection, lasso_selection, or variance_filter.
        The service reads *_selected columns from adata.var to identify selected features.

        Uses INDRA Discovery API (hosted REST) for pathway enrichment.
        NO local setup required - just HTTP requests to discovery.indra.bio.

        Args:
            modality_name: AnnData modality containing selected features
            selection_method: Which selection to use if multiple exist
                ("stability", "lasso", "variance"). Auto-detects if only one exists.
            sources: Pathway databases (default: ["go", "reactome"])
                Options: "go", "reactome", "wikipathways", "indra-upstream", "indra-downstream"
            fdr_threshold: FDR significance threshold (default: 0.05)

        Returns:
            Summary with pathway counts, top pathways, and storage locations.
            Full results stored in adata.uns['pathway_enrichment'] and workspace CSV.

        Example:
            # After running stability_selection:
            enrich_pathways_for_selected_features(
                modality_name="geo_gse12345_filtered",
            )
        """
        try:
            adata = require_modality(data_manager, modality_name)

            result, stats, ir = pathway_bridge_service.enrich_selected_features(
                adata=adata,
                modality_name=modality_name,
                selection_method=selection_method,
                sources=sources,
                fdr_threshold=fdr_threshold,
                workspace_path=data_manager.workspace_path,
            )

            # Store updated AnnData (same modality, enrichment added to uns)
            data_manager.modalities[modality_name] = result

            # Log with IR (CRITICAL: ir=ir parameter for provenance)
            data_manager.log_tool_usage(
                tool_name="enrich_pathways_for_selected_features",
                parameters={
                    "modality_name": modality_name,
                    "selection_method": selection_method,
                    "sources": sources,
                    "fdr_threshold": fdr_threshold,
                },
                description=stats,
                ir=ir,
                agent=agent_name,
            )

            # Format summary response
            response = f"""Pathway enrichment complete!

**Selection**: {stats["selection_method"]}
**Genes selected**: {stats["n_genes_selected"]}

**Enrichment Results** (via INDRA Discovery API):
- Sources queried: {", ".join(stats["sources"])}
- Pathways found: {stats["n_pathways_tested"]}
- Significant (FDR < {stats["fdr_threshold"]}): {stats["n_pathways_significant"]}

**Top Pathways** (by FDR):
"""
            for i, pathway in enumerate(stats.get("top_pathways", [])[:5], 1):
                genes = (
                    pathway["gene_overlap"][:50] + "..."
                    if len(pathway["gene_overlap"]) > 50
                    else pathway["gene_overlap"]
                )
                response += f"  {i}. {pathway['pathway_name']}\n"
                response += f"     FDR: {pathway['fdr']:.2e}, Overlap: {pathway['overlap_count']} genes\n"
                response += f"     Genes: {genes}\n"

            response += f"""
**Results stored in**:
- adata.uns['pathway_enrichment'] (summary)
- Workspace CSV: {modality_name}_pathway_enrichment.csv (full details)
"""
            return response

        except ManagedPathError:
            # The CSV target is inside the managed figure folder: nothing was written.
            return MANAGED_EXPORT_MESSAGE
        except WorkspaceExportError:
            # The CSV target leads out of the session workspace: nothing was written.
            return WORKSPACE_EXPORT_MESSAGE
        except ValueError as e:
            # No selection, or several without choosing one
            raise ToolRefusal(
                "cannot run the pathway enrichment",
                str(e),
                "Select features first, or pass selection_method.",
            ) from e
        except PathwayEnrichmentError as e:
            # The INDRA Discovery service did not answer (timeout, unavailable)
            raise ToolFailure(
                "cannot run the pathway enrichment",
                f"INDRA Discovery did not answer: {str(e)}",
            ) from e

    enrich_pathways_for_selected_features.metadata = {
        "categories": ["ANALYZE"],
        "provenance": True,
    }
    enrich_pathways_for_selected_features.tags = ["ANALYZE"]

    return [
        run_stability_selection,
        run_lasso_selection,
        run_variance_filter,
        enrich_pathways_for_selected_features,
    ]


@contextmanager
def _selection_refusals(tool_name: str):
    """Turn a selection service's input errors and missing libraries into tool refusals."""
    try:
        yield
    except ValueError as error:
        raise ToolRefusal(
            f"cannot run {tool_name}",
            str(error),
            "Fix the input, then call the tool again.",
        ) from error
    except ImportError as error:
        raise ToolRefusal(
            f"cannot run {tool_name}",
            str(error),
            "Install the named library, or call the tool again with an installed method.",
        ) from error


@contextmanager
def _survival_refusals():
    """Turn the survival service's input errors into tool refusals."""
    from lobster.services.analysis.survival_analysis_service import (
        SurvivalInputError,
    )

    try:
        yield
    except SurvivalInputError as error:
        raise ToolRefusal(
            error.what, error.why, error.next_step, error.valid_values
        ) from error
    except ImportError as error:
        raise ToolRefusal(
            "cannot run survival analysis",
            str(error),
            "Install scikit-survival>=0.22, then call the tool again.",
        ) from error


def create_survival_analysis_tools(data_manager: DataManagerV2) -> List:
    """
    Create tools for the survival analysis expert agent.

    Args:
        data_manager: DataManagerV2 instance for data access

    Returns:
        List of tools for survival analysis
    """
    from lobster.services.analysis.survival_analysis_service import (
        SurvivalAnalysisService,
    )

    survival_service = SurvivalAnalysisService()

    @tool
    def train_cox_model(
        modality_name: str,
        time_column: str,
        event_column: str,
        l1_ratio: Optional[float] = None,
    ) -> str:
        """
        Train a Cox proportional hazards model on the features of a modality.

        Without ``l1_ratio`` the model is unpenalized (few features, many events);
        its C-index is computed on the training data and is optimistically
        biased, which the reply says. With ``l1_ratio`` the model is penalized
        (0 = ridge, 1 = lasso): features are standardized, the penalty strength is
        chosen by cross-validation, and the reply gives the cross-validated C-index.

        Args:
            modality_name: Name of the modality to analyze
            time_column: Column in obs containing time-to-event
            event_column: Column in obs containing event indicator (0/1)
            l1_ratio: Elastic net mixing (0 = ridge, 1 = lasso). None: unpenalized

        Returns:
            Summary of Cox model training: the C-index with the data it was computed
            on, sample and event counts, number of features used, and any warnings
        """
        adata = require_modality(data_manager, modality_name)

        with _survival_refusals():
            adata_result, stats, ir = survival_service.train_cox_model(
                adata=adata,
                time_column=time_column,
                event_column=event_column,
                l1_ratio=l1_ratio,
            )

        # The service returns the C-index under the key for the data it was computed on
        c_index_key, c_index_label = {
            "test_set": ("c_index_test", "held-out test set"),
            "cross_validation": ("c_index_cv", "cross-validation"),
            "training_set": (
                "c_index_train",
                "training set, optimistically biased",
            ),
        }[stats["c_index_source"]]
        c_index = f"{stats[c_index_key]:.3f} ({c_index_label})"

        result_name = f"{modality_name}_cox_model"
        data_manager.store_modality(
            name=result_name,
            adata=adata_result,
            parent_name=modality_name,
            step_summary=f"Cox model: C-index={c_index}",
        )

        data_manager.log_tool_usage(
            tool_name="train_cox_model",
            parameters={
                "modality_name": modality_name,
                "time_column": time_column,
                "l1_ratio": l1_ratio,
            },
            description=stats,
            ir=ir,
        )

        # Pair counts come back for the test and training sets, not for cross-validation
        pairs = ""
        if "concordant_pairs" in stats:
            pairs = (
                f"\n- Concordant pairs: {stats['concordant_pairs']}"
                f"\n- Discordant pairs: {stats['discordant_pairs']}"
            )
        warnings_text = "".join(f"\n\nWarning: {w}" for w in stats["warnings"])

        return f"""Cox proportional hazards model trained!

**Model Performance**:
- C-index: {c_index}{pairs}

**Data Summary**:
- Samples: {stats["n_samples"]}
- Events: {stats["n_events"]} ({stats["event_rate"]:.1%})
- Features selected: {stats["n_features_selected"]} (coefficients {stats.get("coefficient_scale", "per unit")})
- Model: {"penalized (l1_ratio=" + str(stats["l1_ratio"]) + ")" if stats["regularized"] else "unpenalized"}

**Risk scores stored in**: '{result_name}' (obs['cox_risk_score']){warnings_text}"""

    train_cox_model.metadata = {"categories": ["ANALYZE"], "provenance": True}
    train_cox_model.tags = ["ANALYZE"]

    @tool
    def optimize_risk_threshold(
        modality_name: str,
        time_column: str,
        event_column: str,
        time_horizon: Optional[float] = None,
        n_bootstrap: int = 100,
        exclude_early_censored: bool = False,
        random_state: int = 42,
    ) -> str:
        """
        Find optimal threshold for risk classification using MCC optimization.

        The metrics are apparent: the cut is chosen and scored on the same rows.
        When obs['ml_split'] holds train and test rows, the reply adds the metrics
        of a cut chosen on the train rows and scored on the test rows.

        Args:
            modality_name: Name of modality with Cox risk scores
            time_column: Column with time-to-event
            event_column: Column with event indicator
            time_horizon: Time cutoff for binary outcome (default: median event time)
            n_bootstrap: Number of subsampling iterations
            exclude_early_censored: Leave out rows censored before the horizon
                (their outcome is unknown); False counts them as "no event"
            random_state: Seed of the subsampling; the same call gives the same cut

        Returns:
            Summary of threshold optimization
        """
        adata = require_modality(data_manager, modality_name)

        with _survival_refusals():
            adata_result, stats, ir = survival_service.optimize_threshold(
                adata=adata,
                time_column=time_column,
                event_column=event_column,
                time_horizon=time_horizon,
                n_iterations=n_bootstrap,
                exclude_early_censored=exclude_early_censored,
                random_state=random_state,
            )

        data_manager.modalities[modality_name] = adata_result

        data_manager.log_tool_usage(
            tool_name="optimize_risk_threshold",
            parameters={
                "modality_name": modality_name,
                "exclude_early_censored": exclude_early_censored,
                "random_state": random_state,
            },
            description=stats,
            ir=ir,
        )

        cm = stats["confusion_matrix"]
        held = stats["held_out"]
        if held is None:
            held_text = (
                "\n\nNo held-out estimate: obs['ml_split'] has no train and test rows. "
                "Run create_ml_splits and train the Cox model on the train rows for one."
            )
        else:
            held_text = f"""

**Held-out (cut chosen on {held["n_train"]} train rows, scored on {held["n_test"]} test rows)**:
- MCC: {held["mcc"]:.3f}
- Sensitivity: {held["sensitivity"]:.3f}
- Specificity: {held["specificity"]:.3f}
- Accuracy: {held["accuracy"]:.3f}
This is held out only if the risk scores come from a model fitted on the train rows."""
        warnings_text = "".join(f"\n\nWarning: {w}" for w in stats["warnings"])

        return f"""Risk threshold optimization complete!

**Optimal Threshold**: {stats["best_threshold"]:.4f}
**Time Horizon**: {stats["time_horizon"]:.1f}
**Rows used**: {stats["n_samples_used"]}

**Performance Metrics** (apparent: cut chosen and scored on the same rows):
- MCC: {stats["mcc"]:.3f} (+/- {stats["mcc_std"]:.3f})
- Sensitivity: {stats["sensitivity"]:.3f}
- Specificity: {stats["specificity"]:.3f}
- PPV: {stats["ppv"]:.3f}
- NPV: {stats["npv"]:.3f}
- Accuracy: {stats["accuracy"]:.3f}

**Risk Groups**:
- High risk: {stats["n_high_risk"]}
- Low risk: {stats["n_low_risk"]}

**Confusion Matrix**:
            Predicted
          Neg    Pos
Actual Neg   {cm["tn"]:4d}   {cm["fp"]:4d}
   Pos   {cm["fn"]:4d}   {cm["tp"]:4d}

Risk categories stored in obs['risk_category']{held_text}{warnings_text}"""

    optimize_risk_threshold.metadata = {"categories": ["ANALYZE"], "provenance": True}
    optimize_risk_threshold.tags = ["ANALYZE"]

    @tool
    def run_kaplan_meier(
        modality_name: str,
        time_column: str,
        event_column: str,
        group_column: Optional[str] = None,
    ) -> str:
        """
        Perform Kaplan-Meier survival analysis.

        Args:
            modality_name: Name of the modality to analyze
            time_column: Column with time-to-event
            event_column: Column with event indicator
            group_column: Optional column for stratification

        Returns:
            Summary of Kaplan-Meier analysis
        """
        adata = require_modality(data_manager, modality_name)

        with _survival_refusals():
            adata_result, stats, ir = survival_service.kaplan_meier_analysis(
                adata=adata,
                time_column=time_column,
                event_column=event_column,
                group_column=group_column,
            )

        data_manager.modalities[modality_name] = adata_result

        data_manager.log_tool_usage(
            tool_name="run_kaplan_meier",
            parameters={
                "modality_name": modality_name,
                "group_column": group_column,
            },
            description=stats,
            ir=ir,
        )

        if group_column:
            response = f"""Kaplan-Meier analysis complete (stratified by {group_column})!

**Groups**: {stats["n_groups"]}
"""
            for group, group_stats in stats["groups"].items():
                if isinstance(group_stats, dict):
                    response += f"\n**{group}**:\n"
                    response += f"  - Samples: {group_stats['n_samples']}\n"
                    response += f"  - Events: {group_stats['n_events']}\n"
                    if group_stats["median_survival"] is not None:
                        ci = group_stats.get("median_ci")
                        ci_text = f" (95% CI {ci[0]:.1f} to {ci[1]:.1f})" if ci else ""
                        response += f"  - Median survival: {group_stats['median_survival']:.1f}{ci_text}\n"

            if "log_rank_p_value" in stats["groups"]:
                response += (
                    f"\n**Log-rank test** ({stats['groups']['log_rank_groups']} groups): "
                    f"chi2={stats['groups']['log_rank_chi2']:.2f}, p={stats['groups']['log_rank_p_value']:.4f}"
                )
        else:
            median = (
                "Not reached"
                if stats["median_survival"] is None
                else f"{stats['median_survival']:.1f}"
            )
            ci = stats.get("median_ci")
            if ci:
                median += f" (95% CI {ci[0]:.1f} to {ci[1]:.1f})"
            response = f"""Kaplan-Meier analysis complete!

**Summary**:
- Samples: {stats["n_samples"]}
- Events: {stats["n_events"]}
- Median survival: {median}
- Max follow-up: {stats["max_time"]:.1f}"""

        response += "\n\nSurvival curves stored in adata.uns['kaplan_meier']"

        return response

    run_kaplan_meier.metadata = {"categories": ["ANALYZE"], "provenance": True}
    run_kaplan_meier.tags = ["ANALYZE"]

    return [
        train_cox_model,
        optimize_risk_threshold,
        run_kaplan_meier,
    ]
