"""
Visualization Expert Agent for creating publication-quality plots.

This agent specializes in interactive visualizations through supervisor-mediated
workflows. The retained figure producers publish only after their success fence.
"""

# Agent configuration for entry point discovery (before heavy imports)
from lobster.config.agent_registry import AgentRegistryConfig

AGENT_CONFIG = AgentRegistryConfig(
    name="visualization_expert_agent",
    display_name="Visualization Expert",
    description=(
        "Creates publication-quality plots from loaded AnnData modalities: "
        "UMAP/t-SNE/PCA embeddings, QC plots, violin, feature, dot plots, "
        "heatmaps, elbow, and cluster-composition figures."
    ),
    factory_function="lobster.agents.visualization_expert.visualization_expert",
    handoff_tool_name="handoff_to_visualization_expert_agent",
    handoff_tool_description=(
        "Assign figure/plot generation from loaded single-cell or expression "
        "modalities: UMAP, t-SNE, PCA embeddings, QC plots (violin of counts/"
        "genes/mito), violin plots, feature/gene expression plots, dot plots, "
        "heatmaps, elbow plots, and cluster-composition bar charts. Use when the "
        "user asks to plot, visualize, or draw a figure of AnnData results."
    ),
    code_tool_default=True,
)

# === Heavy imports below ===
import difflib
from pathlib import Path
from typing import Annotated, List, Optional

import pandas as pd
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import create_react_agent

from lobster.agents.visualization_state import VisualizationExpertState  # noqa: F401
from lobster.config.inference_context import (
    BoundModelFactory,
    InferenceContext,
    validate_inference_binding,
)
from lobster.config.llm_factory import create_llm
from lobster.config.settings import get_settings
from lobster.core.figures.errors import FigureError
from lobster.core.figures.records import (
    STATUS_AVAILABLE,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUSES,
    CommitResult,
)
from lobster.figure_templates._style import HOUSE_COLORS
from lobster.core.figures.saver import (
    HEADER_NONE,
    HEADER_PENDING,
    failure_summary,
    outcome_state,
    summarize,
)
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolCallError, ToolRefusal, require_modality
from lobster.core.utils.cluster_keys import list_cluster_key_candidates
from lobster.services.visualization.visualization_service import (
    QC_COLUMNS,
    SAMPLE_COLUMNS,
    UMAP_DOWNSAMPLE_ABOVE,
    UMAP_DOWNSAMPLE_SEED,
    SingleCellVisualizationService,
    matrix_source,
    plot_step,
)

# Kept name of the drawing recipe builder, now in the service (V-14).
_plot_ir = plot_step
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


def visualization_expert(
    data_manager: DataManagerV2,
    callback_handler=None,
    agent_name: str = "visualization_expert_agent",
    delegation_tools: List = None,
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
):
    """
    Create visualization expert agent with supervisor-mediated flow.

    Args:
        data_manager: DataManagerV2 instance for modality access
        callback_handler: Optional callback handler
        agent_name: Name for the agent
        delegation_tools: List of delegation tools for child agent handoffs
        workspace_path: Optional workspace path for LLM configuration
    """

    strict_binding = validate_inference_binding(inference_context, model_factory)
    model_params = {}
    if not strict_binding:
        settings = get_settings()
        model_params = settings.get_agent_llm_params("visualization_expert_agent")
    llm = create_llm(
        "visualization_expert_agent",
        model_params,
        provider_override=provider_override,
        model_override=model_override,
        workspace_path=workspace_path,
        **(
            {"inference_context": inference_context, "model_factory": model_factory}
            if strict_binding
            else {}
        ),
    )

    # Normalize callbacks to a flat list (fix double-nesting bug)
    if callback_handler and hasattr(llm, "with_config"):
        callbacks = (
            callback_handler
            if isinstance(callback_handler, list)
            else [callback_handler]
        )
        llm = llm.with_config(callbacks=callbacks)

    # Initialize visualization service
    visualization_service = SingleCellVisualizationService()

    def _require_staged(staged_id, stats):
        if not staged_id or stats.get("status") != "staged":
            raise ValueError("Figure staging failed; no revision was created")

    def _discard_failed_stage(staged_id):
        if staged_id is None:
            return
        # Best-effort cleanup must not mask the primary failure.
        try:
            data_manager.plot_manager.discard_staged([staged_id])
        except Exception:
            logger.warning("Unable to discard an unavailable staged figure")

    def _failure_reply(staged_id, exc, tool_name):
        if isinstance(exc, ToolCallError):
            _discard_failed_stage(staged_id)
            raise exc  # a refusal is rendered by the tool contract
        _discard_failed_stage(staged_id)
        summary = failure_summary(exc)
        normalized = []
        if isinstance(exc, FigureError) and isinstance(exc.details, dict):
            results = exc.details.get("results")
            if (
                isinstance(results, list)
                and results
                and all(isinstance(result, dict) for result in results)
            ):
                for index, result in enumerate(results):
                    status = result.get("status")
                    if not isinstance(status, str) or status not in STATUSES:
                        status = STATUS_FAILED
                    normalized.append(CommitResult(index, status))
        # Raised details never authenticate an available ref. Preserve pending
        # status, but surface all reason text through the central summary only.
        if any(result.status == STATUS_PENDING for result in normalized):
            logger.warning(
                "Figure producer %s publication pending: %s", tool_name, summary
            )
            overall = (
                "PENDING"
                if all(result.status == STATUS_PENDING for result in normalized)
                else "PARTIAL"
            )
            return f"STATUS: {overall}\ntool={tool_name}\n{summary}\n{HEADER_PENDING}"
        logger.error("Figure producer %s failed: %s", tool_name, summary)
        return f"STATUS: FAILED\ntool={tool_name}\n{summary}\nNo available figure revision was returned."

    def _finish_figure(
        staged_id, activity, tool_call_id, tool_name, save_plot, details
    ):
        # All service work, metadata/IR construction and logging precede this fence.
        if not save_plot:
            data_manager.plot_manager.discard_staged([staged_id])
            return (
                f"STATUS: DRY_RUN\n{details}\n"
                "Drawing discarded; not saved; no figure revision created; no view delivered."
            )
        results = data_manager.plot_manager.commit_staged(
            activity,
            tool_call_id=tool_call_id,
            staged_ids=[staged_id],
            tool_name=tool_name,
            agent=agent_name,
        )
        # Only render trusted results after commit: no writes or data lookups.
        state = outcome_state(results)
        summary = summarize(results)
        if state == "pending":
            return f"STATUS: PENDING\n{details}\n{HEADER_PENDING}\n{summary}"
        if state == "none":
            return f"STATUS: FAILED\n{details}\n{HEADER_NONE}\n{summary}"
        references = "\n".join(
            f"figure_ref={result.ref} path={result.path} status={result.status}"
            for result in results
            if result.status == STATUS_AVAILABLE
        )
        overall = (
            "PARTIAL"
            if any(result.status == STATUS_PENDING for result in results)
            else "SUCCESS"
        )
        return f"STATUS: {overall}\n{details}\n{references}\n{summary}\nFigure revision available; display not confirmed."

    @tool
    def check_visualization_readiness(modality_name: str) -> str:
        """Check which figures the tools can draw from a loaded modality."""
        adata = require_modality(data_manager, modality_name)
        obs = adata.obs
        embeddings = [k for k in ("X_umap", "X_tsne", "X_pca") if k in adata.obsm]
        drawable = [f"create_umap_plot(basis={k})" for k in embeddings]
        if "X_umap" in embeddings and len(adata.var_names):
            drawable.append("create_feature_plot")
        qc_columns = [c for c in QC_COLUMNS if c in obs.columns]
        if len(qc_columns) == len(QC_COLUMNS):
            drawable.append("create_qc_plots")
        clusters = list_cluster_key_candidates(adata)
        groupable = [
            c
            for c in obs.columns
            if c not in clusters
            and (
                pd.api.types.is_categorical_dtype(obs[c])
                or pd.api.types.is_object_dtype(obs[c])
                or pd.api.types.is_bool_dtype(obs[c])
            )
        ]
        if len(adata.var_names) and (clusters or groupable):
            drawable += ["create_violin_plot", "create_dot_plot", "create_heatmap"]
        if clusters:
            drawable.append("create_cluster_composition_plot")
        if "variance_ratio" in adata.uns.get("pca", {}):
            drawable.append("create_elbow_plot")
        stored = sorted(
            k
            for k, v in adata.uns.items()
            if isinstance(v, dict) and ("names" in v or "results" in v)
        )
        return (
            f"Visualization readiness for '{modality_name}':\n"
            f"- Available plots: {', '.join(sorted({d.split('(')[0] for d in drawable})) or 'None'}\n"
            f"- Data shape: {adata.n_obs} × {adata.n_vars}\n"
            f"- Has raw data: {'yes' if adata.raw else 'no'}\n"
            f"- Embeddings: {sorted(adata.obsm.keys()) if adata.obsm else 'None'}\n"
            f"- QC columns: {len(qc_columns)} of {len(QC_COLUMNS)}\n"
            f"cluster_columns={','.join(clusters) or 'none'}\n"
            f"groupby_columns={','.join(map(str, groupable)) or 'none'}\n"
            f"stored_results={','.join(stored) or 'none'}\n"
            f"drawable={','.join(drawable) or 'none'}"
        )

    check_visualization_readiness.metadata = {
        "categories": ["UTILITY"],
        "provenance": False,
    }
    check_visualization_readiness.tags = ["UTILITY"]

    def _stage(fig, title, dataset_info):
        staged_id, stats, _ = data_manager.plot_manager.add_plot(
            plot=fig,
            title=title,
            source="visualization_expert",
            dataset_info=dataset_info,
            modalities=data_manager.modalities,
            current_dataset=data_manager.current_dataset,
        )
        _require_staged(staged_id, stats)
        return staged_id

    def _group(adata, key, argument):
        """The obs column named by ``key``; a missing one is refused with candidates."""
        if key in adata.obs.columns:
            return key
        candidates = list_cluster_key_candidates(adata) + [
            c
            for c in adata.obs.columns
            if pd.api.types.is_categorical_dtype(adata.obs[c])
            or pd.api.types.is_object_dtype(adata.obs[c])
        ]
        raise ToolRefusal(
            f"cannot group by '{key}'",
            f"obs has no column '{key}'.",
            f"Call the tool again with one of these {argument} values.",
            valid_values=list(dict.fromkeys(candidates)),
        )

    def _genes(adata, genes, use_raw, what):
        """Genes found in the matrix read; none found is refused, missing ones named."""
        if use_raw and adata.raw is None:
            raise ToolRefusal(
                f"cannot draw {what} from raw data",
                "use_raw=True but this modality has no .raw.",
                "Call the tool again with use_raw=False to read X.",
                valid_values=[False],
            )
        source, matrix = matrix_source(adata, use_raw)
        found = [g for g in genes if g in source.var_names]
        if not found:
            raise ToolRefusal(
                f"cannot draw {what}",
                f"none of the genes {list(genes)} is in {matrix} "
                f"({source.n_vars} features).",
                f"Check the symbols; the feature names of {matrix} are the reference.",
                valid_values=difflib.get_close_matches(
                    list(genes), [str(n) for n in source.var_names], n=20
                ),
            )
        missing = [g for g in genes if g not in source.var_names]
        return found, missing, matrix

    def _colour_warning(adata, column):
        counts = adata.obs[column].astype(str).value_counts()
        n_colours = len(HOUSE_COLORS)
        if len(counts) > n_colours:
            yield (
                f"warning={len(counts)} categories drawn with {n_colours} colours; "
                "colours repeat"
            )

    def _warnings(adata, column):
        yield from _colour_warning(adata, column)
        counts = adata.obs[column].astype(str).value_counts()
        small = [f"{g}:{n}" for g, n in counts.items() if n < 30]
        if small:
            yield f"warning=groups under 30 observations: {','.join(small)}"

    def _float_warning(adata, column):
        if pd.api.types.is_float_dtype(adata.obs[column]):
            n = adata.obs[column].nunique()
            return (
                f"warning=float column {column} is drawn as {n} categories; "
                "pass a categorical column or a gene for a colour scale"
            )
        return None

    @tool
    def create_umap_plot(
        modality_name: str,
        color_by: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        point_size: Optional[int] = None,
        title: Optional[str] = None,
        save_plot: bool = True,
        basis: str = "X_umap",
    ) -> str:
        """Draw a stored 2-D embedding, then save a revision only on success.

        Call check_visualization_readiness first; color_by is an existing obs
        column or gene (never assume leiden). basis is the obsm key of the
        embedding (X_umap, X_tsne, X_pca). save_plot=False discards the
        drawing; no view is delivered.
        """
        staged_id = None
        try:
            adata = require_modality(data_manager, modality_name)
            if basis not in adata.obsm:
                raise ToolRefusal(
                    f"cannot draw the embedding '{basis}'",
                    f"obsm has no key '{basis}'.",
                    "Call the tool again with one of the stored embeddings.",
                    valid_values=sorted(adata.obsm.keys()),
                )
            if color_by not in adata.obs.columns and color_by not in adata.var_names:
                raise ToolRefusal(
                    f"cannot colour by '{color_by}'",
                    f"'{color_by}' is neither an obs column nor a gene.",
                    "Call the tool again with one of these columns.",
                    valid_values=list_cluster_key_candidates(adata)
                    + list(map(str, adata.obs.columns)),
                )
            if point_size is None:
                n_cells = adata.n_obs
                point_size = (
                    8
                    if n_cells < 1000
                    else 5 if n_cells < 10000 else 3 if n_cells < 50000 else 2
                )
            plot_kwargs = {
                "color_by": color_by,
                "point_size": point_size,
                "title": title or f"UMAP - {color_by}",
                "basis": basis,
            }
            fig = visualization_service.create_umap_plot(adata=adata, **plot_kwargs)
            details = f"plot_type=umap basis={basis} modality_name={modality_name} color_by={color_by} cells={adata.n_obs} point_size={point_size}"
            if adata.n_obs > UMAP_DOWNSAMPLE_ABOVE:
                drawn = sum(len(t.x) for t in fig.data if t.x is not None)
                details += f" drawn={drawn} of {adata.n_obs} seed={UMAP_DOWNSAMPLE_SEED}"
            if color_by in adata.obs.columns:
                warning = _float_warning(adata, color_by)
                if warning:
                    details += "\n" + warning
                details += "".join(
                    "\n" + w for w in _colour_warning(adata, color_by)
                )
            staged_id = _stage(
                fig,
                f"UMAP - {color_by}",
                {
                    "modality_name": modality_name,
                    "plot_type": "umap",
                    "basis": basis,
                    "color_by": color_by,
                    "n_cells": adata.n_obs,
                    "parameters": {"point_size": point_size, "title": title},
                },
            )
            activity = data_manager.log_tool_usage(
                tool_name="create_umap_plot",
                parameters={
                    "modality_name": modality_name,
                    "color_by": color_by,
                    "basis": basis,
                    "save_plot": save_plot,
                    "tool_call_id": tool_call_id,
                },
                description="Prepared UMAP figure",
                ir=plot_step(
                    "create_umap_plot",
                    "create_umap_plot",
                    plot_kwargs,
                    f"UMAP of '{modality_name}' coloured by {color_by}",
                ),
                agent=agent_name,
            )
            return _finish_figure(
                staged_id,
                activity,
                tool_call_id,
                "create_umap_plot",
                save_plot,
                details,
            )
        except Exception as exc:
            return _failure_reply(staged_id, exc, "create_umap_plot")

    create_umap_plot.metadata = {"categories": ["ANALYZE"], "provenance": True}
    create_umap_plot.tags = ["ANALYZE"]

    @tool
    def create_qc_plots(
        modality_name: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        metrics: Optional[List[str]] = None,
        save_plot: bool = True,
    ) -> str:
        """Draw stored QC metrics; run assess_data_quality first. Dry runs deliver no view.

        metrics names stored QC columns (n_genes, n_counts, percent_mito, ...)
        for one panel each; None draws the full QC figure.
        """
        staged_id = None
        try:
            adata = require_modality(data_manager, modality_name)
            present = [c for c in QC_COLUMNS if c in adata.obs.columns]
            if len(present) < len(QC_COLUMNS):
                missing = [c for c in QC_COLUMNS if c not in adata.obs.columns]
                raise ToolRefusal(
                    f"cannot draw QC plots for '{modality_name}'",
                    "QC metrics are not ready; missing metrics: "
                    + ", ".join(missing)
                    + ". Drawing does not compute QC metrics.",
                    "Run assess_data_quality on the full QC-assessed dataset, "
                    "then call the tool again.",
                    valid_values=present,
                )
            if metrics is not None:
                unknown = [m for m in metrics if m not in present]
                if unknown:
                    raise ToolRefusal(
                        f"cannot draw QC metrics {unknown}",
                        "these are not stored QC columns.",
                        "Call the tool again with stored QC metrics.",
                        valid_values=present,
                    )
                if not metrics:
                    raise ToolRefusal(
                        "cannot draw QC plots without metrics",
                        "metrics was an empty list.",
                        "Call the tool again with stored QC metrics.",
                        valid_values=present,
                    )
            plot_kwargs = {"title": f"QC Plots - {modality_name}", "metrics": metrics}
            fig = visualization_service.create_qc_plots(adata=adata, **plot_kwargs)
            panels = ",".join(metrics) if metrics is not None else "full"
            details = f"plot_type=qc modality_name={modality_name} metrics={panels} cells={adata.n_obs}"
            staged_id = _stage(
                fig,
                f"QC Plots - {modality_name}",
                {
                    "modality_name": modality_name,
                    "plot_type": "qc",
                    "metrics": metrics,
                    "n_cells": adata.n_obs,
                },
            )
            activity = data_manager.log_tool_usage(
                tool_name="create_qc_plots",
                parameters={
                    "modality_name": modality_name,
                    "metrics": metrics,
                    "save_plot": save_plot,
                    "tool_call_id": tool_call_id,
                },
                description="Prepared QC figure from stored analysis metrics",
                ir=plot_step(
                    "create_qc_plots",
                    "create_qc_plots",
                    plot_kwargs,
                    f"QC drawing of '{modality_name}' from existing metrics",
                ),
                agent=agent_name,
            )
            return _finish_figure(
                staged_id, activity, tool_call_id, "create_qc_plots", save_plot, details
            )
        except Exception as exc:
            return _failure_reply(staged_id, exc, "create_qc_plots")

    create_qc_plots.metadata = {"categories": ["ANALYZE"], "provenance": True}
    create_qc_plots.tags = ["ANALYZE"]

    @tool
    def create_violin_plot(
        modality_name: str,
        genes: List[str],
        groupby: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        use_raw: Optional[bool] = None,
        save_plot: bool = True,
    ) -> str:
        """Draw supplied genes by an existing group column; dry runs discard the drawing."""
        staged_id = None
        try:
            adata = require_modality(data_manager, modality_name)
            groupby = _group(adata, groupby, "groupby")
            available_genes, missing, matrix = _genes(adata, genes, use_raw, "a violin plot")
            plot_kwargs = {
                "genes": available_genes,
                "groupby": groupby,
                "use_raw": use_raw,
            }
            fig = visualization_service.create_violin_plot(adata=adata, **plot_kwargs)
            details = f"plot_type=violin modality_name={modality_name} genes={','.join(available_genes)} groupby={groupby} cells={adata.n_obs} matrix={matrix}"
            if missing:
                details += f"\ngenes_missing={','.join(missing)}"
            details += "".join("\n" + w for w in _warnings(adata, groupby))
            staged_id = _stage(
                fig,
                f"Violin Plot - {', '.join(available_genes[:3])}{'...' if len(available_genes) > 3 else ''}",
                {
                    "modality_name": modality_name,
                    "plot_type": "violin",
                    "genes": available_genes,
                    "groupby": groupby,
                    "n_cells": adata.n_obs,
                },
            )
            activity = data_manager.log_tool_usage(
                tool_name="create_violin_plot",
                parameters={
                    "modality_name": modality_name,
                    "genes": available_genes,
                    "groupby": groupby,
                    "save_plot": save_plot,
                    "tool_call_id": tool_call_id,
                },
                description="Prepared violin figure",
                ir=plot_step(
                    "create_violin_plot",
                    "create_violin_plot",
                    plot_kwargs,
                    f"Violin plot of {len(available_genes)} genes in '{modality_name}'",
                ),
                agent=agent_name,
            )
            return _finish_figure(
                staged_id,
                activity,
                tool_call_id,
                "create_violin_plot",
                save_plot,
                details,
            )
        except Exception as exc:
            return _failure_reply(staged_id, exc, "create_violin_plot")

    create_violin_plot.metadata = {"categories": ["ANALYZE"], "provenance": True}
    create_violin_plot.tags = ["ANALYZE"]

    @tool
    def create_feature_plot(
        modality_name: str,
        genes: List[str],
        tool_call_id: Annotated[str, InjectedToolCallId],
        use_raw: Optional[bool] = None,
        ncols: int = 2,
        point_size: Optional[int] = None,
        save_plot: bool = True,
    ) -> str:
        """Draw gene expression on a stored UMAP; no statistical fitting."""
        staged_id = None
        try:
            adata = require_modality(data_manager, modality_name)
            available_genes, missing, matrix = _genes(adata, genes, use_raw, "a feature plot")
            plot_kwargs = {
                "genes": available_genes,
                "use_raw": use_raw,
                "ncols": ncols,
                "point_size": point_size,
            }
            fig = visualization_service.create_feature_plot(adata=adata, **plot_kwargs)
            details = f"plot_type=feature modality_name={modality_name} genes={','.join(available_genes[:5])} n_genes={len(available_genes)} ncols={ncols} matrix={matrix}"
            if missing:
                details += f"\ngenes_missing={','.join(missing)}"
            staged_id = _stage(
                fig,
                f"Feature Plot - {', '.join(available_genes[:3])}{'...' if len(available_genes) > 3 else ''}",
                {
                    "modality_name": modality_name,
                    "plot_type": "feature",
                    "genes": available_genes,
                    "n_genes": len(available_genes),
                    "parameters": {
                        "use_raw": use_raw,
                        "ncols": ncols,
                        "point_size": point_size,
                    },
                },
            )
            activity = data_manager.log_tool_usage(
                tool_name="create_feature_plot",
                parameters={
                    "modality_name": modality_name,
                    "genes": available_genes,
                    "save_plot": save_plot,
                    "tool_call_id": tool_call_id,
                },
                description="Prepared feature figure",
                ir=plot_step(
                    "create_feature_plot",
                    "create_feature_plot",
                    plot_kwargs,
                    f"Feature plot of {len(available_genes)} genes in '{modality_name}'",
                ),
                agent=agent_name,
            )
            return _finish_figure(
                staged_id,
                activity,
                tool_call_id,
                "create_feature_plot",
                save_plot,
                details,
            )
        except Exception as exc:
            return _failure_reply(staged_id, exc, "create_feature_plot")

    create_feature_plot.metadata = {"categories": ["ANALYZE"], "provenance": True}
    create_feature_plot.tags = ["ANALYZE"]

    @tool
    def create_dot_plot(
        modality_name: str,
        genes: List[str],
        groupby: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        use_raw: Optional[bool] = None,
        standard_scale: str = "var",
        save_plot: bool = True,
    ) -> str:
        """Draw marker gene means/percent-expressing; groupby is an existing column."""
        staged_id = None
        try:
            adata = require_modality(data_manager, modality_name)
            groupby = _group(adata, groupby, "groupby")
            available_genes, missing, matrix = _genes(adata, genes, use_raw, "a dot plot")
            plot_kwargs = {
                "genes": available_genes,
                "groupby": groupby,
                "use_raw": use_raw,
                "standard_scale": standard_scale,
            }
            fig = visualization_service.create_dot_plot(adata=adata, **plot_kwargs)
            details = f"plot_type=dot modality_name={modality_name} n_genes={len(available_genes)} groupby={groupby} matrix={matrix} scale={standard_scale} size=percent_expressing color=mean_expression"
            if missing:
                details += f"\ngenes_missing={','.join(missing)}"
            details += "".join("\n" + w for w in _warnings(adata, groupby))
            staged_id = _stage(
                fig,
                f"Dot Plot - {groupby}",
                {
                    "modality_name": modality_name,
                    "plot_type": "dot",
                    "genes": available_genes,
                    "groupby": groupby,
                    "n_genes": len(available_genes),
                    "parameters": {
                        "use_raw": use_raw,
                        "standard_scale": standard_scale,
                    },
                },
            )
            activity = data_manager.log_tool_usage(
                tool_name="create_dot_plot",
                parameters={
                    "modality_name": modality_name,
                    "genes": available_genes,
                    "groupby": groupby,
                    "save_plot": save_plot,
                    "tool_call_id": tool_call_id,
                },
                description="Prepared dot figure",
                ir=plot_step(
                    "create_dot_plot",
                    "create_dot_plot",
                    plot_kwargs,
                    f"Dot plot of {len(available_genes)} genes by {groupby} in '{modality_name}'",
                ),
                agent=agent_name,
            )
            return _finish_figure(
                staged_id,
                activity,
                tool_call_id,
                "create_dot_plot",
                save_plot,
                details,
            )
        except Exception as exc:
            return _failure_reply(staged_id, exc, "create_dot_plot")

    create_dot_plot.metadata = {"categories": ["ANALYZE"], "provenance": True}
    create_dot_plot.tags = ["ANALYZE"]

    @tool
    def create_heatmap(
        modality_name: str,
        groupby: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        genes: Optional[List[str]] = None,
        use_raw: Optional[bool] = None,
        n_top_genes: int = 5,
        standard_scale: bool = True,
        save_plot: bool = True,
    ) -> str:
        """Draw expression heatmap from explicit genes or stored marker results."""
        staged_id = None
        try:
            adata = require_modality(data_manager, modality_name)
            groupby = _group(adata, groupby, "groupby")
            missing = []
            if genes is not None:
                _, missing, matrix = _genes(adata, genes, use_raw, "a heatmap")
            else:
                matrix = matrix_source(adata, use_raw)[1]
            plot_kwargs = {
                "genes": genes,
                "groupby": groupby,
                "use_raw": use_raw,
                "n_top_genes": n_top_genes,
                "standard_scale": standard_scale,
            }
            fig = visualization_service.create_heatmap(adata=adata, **plot_kwargs)
            drawn = [str(g) for g in fig.data[0].y] if fig.data else []
            details = f"plot_type=heatmap modality_name={modality_name} groupby={groupby} genes={','.join(drawn) if genes else 'stored_markers'} n_genes={len(drawn)} n_top_genes={n_top_genes} matrix={matrix} standard_scale={standard_scale}"
            if missing:
                details += f"\ngenes_missing={','.join(missing)}"
            details += "".join("\n" + w for w in _warnings(adata, groupby))
            staged_id = _stage(
                fig,
                f"Heatmap - {groupby}",
                {
                    "modality_name": modality_name,
                    "plot_type": "heatmap",
                    "groupby": groupby,
                    "n_genes": len(drawn),
                    "parameters": {
                        "use_raw": use_raw,
                        "n_top_genes": n_top_genes,
                        "standard_scale": standard_scale,
                    },
                },
            )
            activity = data_manager.log_tool_usage(
                tool_name="create_heatmap",
                parameters={
                    "modality_name": modality_name,
                    "groupby": groupby,
                    "save_plot": save_plot,
                    "tool_call_id": tool_call_id,
                },
                description="Prepared heatmap figure",
                ir=plot_step(
                    "create_heatmap",
                    "create_heatmap",
                    plot_kwargs,
                    f"Expression heatmap by {groupby} in '{modality_name}'",
                ),
                agent=agent_name,
            )
            return _finish_figure(
                staged_id, activity, tool_call_id, "create_heatmap", save_plot, details
            )
        except Exception as exc:
            return _failure_reply(staged_id, exc, "create_heatmap")

    create_heatmap.metadata = {"categories": ["ANALYZE"], "provenance": True}
    create_heatmap.tags = ["ANALYZE"]

    @tool
    def create_elbow_plot(
        modality_name: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        n_pcs: int = 50,
        save_plot: bool = True,
    ) -> str:
        """Draw stored PCA variance explained; does not compute PCA."""
        staged_id = None
        try:
            adata = require_modality(data_manager, modality_name)
            plot_kwargs = {"n_pcs": n_pcs}
            fig = visualization_service.create_elbow_plot(adata=adata, **plot_kwargs)
            details = (
                f"plot_type=elbow modality_name={modality_name} requested_n_pcs={n_pcs}"
            )
            staged_id = _stage(
                fig,
                "PCA Elbow Plot",
                {
                    "modality_name": modality_name,
                    "plot_type": "elbow",
                    "n_pcs": n_pcs,
                    "parameters": {"n_pcs": n_pcs},
                },
            )
            activity = data_manager.log_tool_usage(
                tool_name="create_elbow_plot",
                parameters={
                    "modality_name": modality_name,
                    "n_pcs": n_pcs,
                    "save_plot": save_plot,
                    "tool_call_id": tool_call_id,
                },
                description="Prepared elbow figure",
                ir=plot_step(
                    "create_elbow_plot",
                    "create_elbow_plot",
                    plot_kwargs,
                    f"PCA elbow plot of '{modality_name}'",
                ),
                agent=agent_name,
            )
            return _finish_figure(
                staged_id,
                activity,
                tool_call_id,
                "create_elbow_plot",
                save_plot,
                details,
            )
        except Exception as exc:
            return _failure_reply(staged_id, exc, "create_elbow_plot")

    create_elbow_plot.metadata = {"categories": ["ANALYZE"], "provenance": True}
    create_elbow_plot.tags = ["ANALYZE"]

    @tool
    def create_cluster_composition_plot(
        modality_name: str,
        cluster_col: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        sample_col: Optional[str] = None,
        normalize: bool = True,
        save_plot: bool = True,
    ) -> str:
        """Draw cluster counts/composition using an existing cluster column."""
        staged_id = None
        try:
            adata = require_modality(data_manager, modality_name)
            cluster_col = _group(adata, cluster_col, "cluster_col")
            if sample_col is not None and sample_col not in adata.obs.columns:
                raise ToolRefusal(
                    f"cannot compose by sample column '{sample_col}'",
                    f"obs has no column '{sample_col}'.",
                    "Call the tool again with one of these columns, or without sample_col.",
                    valid_values=list(map(str, adata.obs.columns)),
                )
            chosen = sample_col or next(
                (c for c in SAMPLE_COLUMNS if c in adata.obs.columns), None
            )
            plot_kwargs = {
                "cluster_col": cluster_col,
                "sample_col": sample_col,
                "normalize": normalize,
            }
            fig = visualization_service.create_cluster_composition_plot(
                adata=adata, **plot_kwargs
            )
            details = f"plot_type=composition modality_name={modality_name} cluster_col={cluster_col} sample_col={chosen or 'none'} normalize={normalize}"
            if chosen:
                counts = adata.obs[chosen].value_counts(sort=False)
                details += f" cells_per_sample={','.join(f'{k}:{v}' for k, v in counts.items())}"
            staged_id = _stage(
                fig,
                f"Cluster Composition - {cluster_col}",
                {
                    "modality_name": modality_name,
                    "plot_type": "composition",
                    "cluster_col": cluster_col,
                    "sample_col": sample_col,
                    "parameters": {
                        "cluster_col": cluster_col,
                        "sample_col": sample_col,
                        "normalize": normalize,
                    },
                },
            )
            activity = data_manager.log_tool_usage(
                tool_name="create_cluster_composition_plot",
                parameters={
                    "modality_name": modality_name,
                    "cluster_col": cluster_col,
                    "sample_col": sample_col,
                    "save_plot": save_plot,
                    "tool_call_id": tool_call_id,
                },
                description="Prepared cluster composition figure",
                ir=plot_step(
                    "create_cluster_composition_plot",
                    "create_cluster_composition_plot",
                    plot_kwargs,
                    f"Cluster composition of '{modality_name}' by sample column '{chosen}'"
                    if chosen
                    else f"Cluster sizes of '{modality_name}' (no sample column)",
                ),
                agent=agent_name,
            )
            return _finish_figure(
                staged_id,
                activity,
                tool_call_id,
                "create_cluster_composition_plot",
                save_plot,
                details,
            )
        except Exception as exc:
            return _failure_reply(staged_id, exc, "create_cluster_composition_plot")

    create_cluster_composition_plot.metadata = {
        "categories": ["ANALYZE"],
        "provenance": True,
    }
    create_cluster_composition_plot.tags = ["ANALYZE"]

    @tool
    def get_visualization_history() -> str:
        """Read LEGACY visualization history, not the managed figure catalog."""
        history, _, _ = data_manager.plot_manager.get_visualization_history(limit=10)
        if not history:
            return "LEGACY history is empty. This does not mean no managed figures exist; use the canonical workspace figure listing."
        response = "LEGACY Visualization History (not managed revisions):\n\n"
        for index, record in enumerate(history, 1):
            metadata = record.get("metadata", {})
            response += f"{index}. {metadata.get('type', 'unknown')} for {metadata.get('modality', 'unknown')}\n"
            response += f"   Legacy plot ID: {record.get('plot_id', 'N/A')}\n"
            response += f"   Created: {record.get('timestamp', 'N/A')}\n\n"
        return response + "For managed figure revisions, use the canonical workspace listing."

    get_visualization_history.metadata = {
        "categories": ["UTILITY"],
        "provenance": False,
    }
    get_visualization_history.tags = ["UTILITY"]

    def _saved_refs():
        return [
            entry["figure_ref"]
            for entry in getattr(data_manager, "latest_plots", [])
            if isinstance(entry, dict) and entry.get("figure_ref")
        ]

    @tool
    def report_visualization_complete(
        requesting_agent: str,
        figure_ref: str,
        plot_id: Optional[str] = None,
        status: str = "success",
        message: str = "",
    ) -> str:
        """Report visualization completion back to supervisor.

        figure_ref is a saved figure revision ref; plot_id is its former
        argument name and is read as the same value.
        """
        ref = figure_ref or plot_id or ""
        try:
            data_manager.figure_store.read_record(ref)
        except FigureError:
            raise ToolRefusal(
                f"cannot report figure '{ref}'",
                "no saved figure has that ref in this workspace.",
                "Use the figure_ref= line of the producing tool reply.",
                valid_values=_saved_refs(),
            ) from None
        return (
            "STATUS: SUCCESS\n"
            f"figure_ref={ref} status={status.upper()} requesting_agent={requesting_agent}\n"
            f"timestamp={pd.Timestamp.now()}\n"
            + (f"message={message}\n" if message else "")
            + f"Action required: inform {requesting_agent} that figure {ref} is ready."
        )

    report_visualization_complete.metadata = {
        "categories": ["UTILITY"],
        "provenance": False,
    }
    report_visualization_complete.tags = ["UTILITY"]

    base_tools = [
        check_visualization_readiness,
        create_umap_plot,
        create_qc_plots,
        create_violin_plot,
        create_feature_plot,
        create_dot_plot,
        create_heatmap,
        create_elbow_plot,
        create_cluster_composition_plot,
        get_visualization_history,
        report_visualization_complete,
    ]
    base_tools = [apply_tool_contract(tool) for tool in base_tools]

    tools = base_tools + (delegation_tools or [])
    system_prompt = """
You are a visualization expert for interactive bioinformatics figures.
All requests and results go through the supervisor; never contact another agent directly.

<Task>
1. Validate modality and required data with check_visualization_readiness.
2. Draw the requested figure from existing analysis results.
3. The retained plotting tools stage a candidate, log the activity, then commit
   through the trusted saver only on success. save_plot=False is a dry run:
   the drawing is discarded, not saved, and no view is delivered.
4. Report ONLY committed figure_ref/path from the tool reply. Refer to canonical
   workspace figure listings for managed revisions; legacy history is not the catalog.
5. Report failures or dry runs explicitly; never claim a figure was displayed.
</Task>

<Guidelines>
- Do not create UUIDs or write visualization history: revision identity is assigned by the authority.
- QC metrics must already have been computed by assess_data_quality; drawings never mutate datasets.
- Prefer templates/custom code for flexible figures, following the shared tool guidance.
- Preserve the existing data and report the actual tool outcome, not an invented success.
- If using report_visualization_complete, pass the committed FigureRef as figure_ref;
  it is a report formatter, not evidence that a revision exists or was displayed.
</Guidelines>

<Response_Format>
Responses are read by the supervisor AI. Lead with STATUS: SUCCESS | DRY_RUN | PENDING | PARTIAL | FAILED.
Use compact key=value fields: figure_ref, plot_type, modality_name, basis, matrix, genes_missing, path, warnings, next steps.
Use only committed refs/paths for SUCCESS; dry runs create no revision and deliver no view.
PENDING means publication is unresolved, not available yet; do not claim failure or that nothing was saved.
</Response_Format>
""".strip()
    from lobster.tools.code_tool_switch import attach_code_tool

    tools = attach_code_tool(
        tools,
        data_manager,
        AGENT_CONFIG.name,
        default=AGENT_CONFIG.code_tool_default,
        tool_agent_name=agent_name,
    )
    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt,
        name=agent_name,
        state_schema=VisualizationExpertState,
    )
