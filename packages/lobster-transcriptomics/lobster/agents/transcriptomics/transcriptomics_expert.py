"""
Transcriptomics Expert Parent Agent for orchestrating single-cell and bulk RNA-seq analysis.

This agent serves as the main orchestrator for transcriptomics analysis, with:
- Shared QC tools (from shared_tools.py) available directly
- Clustering tools (SC-specific) available directly
- Delegation to annotation_expert for cell type annotation
- Delegation to de_analysis_expert for differential expression analysis

The agent auto-detects single-cell vs bulk data and adapts its behavior accordingly.
"""

# Agent configuration for entry point discovery (must be at top, before heavy imports)
from lobster.config.agent_registry import AgentRegistryConfig

AGENT_CONFIG = AgentRegistryConfig(
    name="transcriptomics_expert",
    display_name="Transcriptomics Expert",
    description=(
        "Domain expert for single-cell AND bulk expression analysis. "
        "Handles QC, clustering, and orchestrates annotation and DE via sub-agents. "
        "Primary expert for all single-cell assays including RNA-seq, DNA variants, "
        "CITE-seq/protein, and multi-modal data when specialized experts (genomics, proteomics) "
        "are not available."
    ),
    factory_function="lobster.agents.transcriptomics.transcriptomics_expert.transcriptomics_expert",
    handoff_tool_name="handoff_to_transcriptomics_expert",
    handoff_tool_description=(
        "Assign ALL single-cell and bulk expression analysis tasks: QC (cell/gene filtering, "
        "quality metrics, call rates), normalization, clustering, cell type annotation, "
        "differential expression, pseudobulk, trajectory, pathway enrichment/functional analysis. "
        "Covers RNA-seq, single-cell DNA variant QC, CITE-seq/ADT protein data, and multi-modal "
        "single-cell assays. Use this agent — not data_expert — for ANY task that requires "
        "computing biological metrics or interpreting single-cell data. "
        "Import or prepare new data and repair count-source or QC problems here. "
        "DE-only follow-ups on an already prepared modality can go directly to de_analysis_expert."
    ),
    child_agents=["annotation_expert", "de_analysis_expert"],
)

# === Heavy imports below ===
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from langchain_core.tools import tool

from lobster.agents.transcriptomics.prompts import create_transcriptomics_expert_prompt
from lobster.agents.transcriptomics.shared_tools import create_shared_tools
from lobster.agents.transcriptomics.state import TranscriptomicsExpertState
from lobster.agents.expert_builder import build_expert
from lobster.config.inference_context import (
    BoundModelFactory,
    InferenceContext,
)
from lobster.core import session_inputs
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.services.analysis.bulk_import import (
    add_sample_columns,
    read_bulk_count_table,
    read_sample_sheet,
)
from lobster.services.analysis.bulk_preprocessing_service import (
    BulkPreprocessingService,
)
from lobster.services.analysis.bulk_rnaseq_service import BulkRNASeqError, BulkRNASeqService
from lobster.services.analysis.clustering_service import (
    ClusteringError,
    ClusteringService,
)
from lobster.services.analysis.enhanced_singlecell_service import (
    EnhancedSingleCellService,
)
from lobster.services.analysis.enhanced_singlecell_service import (
    SingleCellError as ServiceSingleCellError,
)
from lobster.services.quality.preprocessing_service import PreprocessingService
from lobster.services.quality.quality_service import QualityService
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolRefusal, require_modality
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


class TranscriptomicsAgentError(Exception):
    """Base exception for transcriptomics agent operations."""

    pass


class ModalityNotFoundError(TranscriptomicsAgentError):
    """Raised when requested modality doesn't exist."""

    pass


#: Keys that ``format_subcluster_response`` reads out of
#: ``ClusteringService.subcluster_cells``' stats dict.  This IS the contract
#: between the two files, and it is asserted by
#: tests/unit/core/test_subcluster_stats_contract.py.
SUBCLUSTER_STATS_KEYS = (
    "n_cells_subclustered",
    "parent_clusters",
    "resolutions_tested",
    "subclustering_results",
    "primary_subcluster_key",
    "execution_time_seconds",
    "cluster_sizes",
)


def _bulk_count_table_ir(
    path: Path,
    source: str,
    gene_id_column: str,
    genes_axis: str,
    genes_axis_used: Optional[str],
    sep: Optional[str],
) -> AnalysisStep:
    """IR for a count file import: read ``input_data`` as the tool read the file.

    The exporter renders ``read_from`` (the recorded ``file_path``) when this
    import is not the notebook's input, so a later import reads its own file.
    """
    return AnalysisStep(
        operation="transcriptomics.import_bulk_counts",
        tool_name="import_bulk_counts",
        description=f"Import bulk RNA-seq counts ({source})",
        library="lobster",
        code_template=(
            "adata = read_bulk_count_table(\n"
            "    {{ (read_from | string | repr) if read_from else 'input_data' }},\n"
            "    source={{ source | repr }},\n"
            "    gene_id_column={{ gene_id_column | repr }},\n"
            "    genes_axis={{ genes_axis_used | repr }},\n"
            "    sep={{ sep | repr }},\n"
            ")[0]"
        ),
        imports=[
            "from lobster.services.analysis.bulk_import import read_bulk_count_table"
        ],
        parameters={
            "file_path": str(path.resolve()),
            "source": source,
            "gene_id_column": gene_id_column,
            "genes_axis": genes_axis,
            "genes_axis_used": genes_axis_used,
            "sep": sep,
        },
        parameter_schema={},
        input_entities=[],
        output_entities=["adata"],
    )


def _format_subcluster_sizes(sizes: Dict[str, int], indent: str = "  ") -> str:
    """Render at most ten sub-cluster sizes, then a count of the remainder."""
    text = ""
    for cluster_id, size in list(sizes.items())[:10]:
        text += f"\n{indent}- {cluster_id}: {size} cells"
    if len(sizes) > 10:
        text += f"\n{indent}... and {len(sizes) - 10} more sub-clusters"
    return text


def format_subcluster_response(
    new_name: str,
    cluster_key: str,
    resolution: float,
    stats: Dict[str, Any],
) -> str:
    """Render the sub-clustering summary using the service's stats contract.

    The response formatter and service must agree on the keys they exchange. Keeping this
    conversion in a standalone function makes the contract directly testable.
    """
    resolutions_tested = stats.get("resolutions_tested") or [resolution]
    subclustering_results = stats.get("subclustering_results") or {}
    primary_column = stats.get("primary_subcluster_key") or cluster_key
    execution_time = stats.get("execution_time_seconds") or 0.0
    # cluster_sizes maps column name -> {sub-cluster id: n_cells}
    subcluster_sizes = (stats.get("cluster_sizes") or {}).get(primary_column, {})
    # column name -> number of sub-clusters, one entry per resolution tested
    resolution_summary = {
        res_data.get("key_name", str(res_key)): res_data.get("n_total_subclusters", 0)
        for res_key, res_data in subclustering_results.items()
    }
    n_cells = stats.get("n_cells_subclustered", 0)
    parent_clusters = stats.get("parent_clusters") or []
    n_subclusters = resolution_summary.get(primary_column, len(subcluster_sizes))

    header = (
        f"Sub-clustering complete! Created '{new_name}' modality.\n\n"
        f"**Results:**\n"
        f"- Processed {n_cells:,} cells from {len(parent_clusters)} "
        f"parent cluster(s): {parent_clusters}"
    )

    if len(resolutions_tested) > 1:
        response = (
            f"{header}\n"
            f"- Tested {len(resolutions_tested)} resolutions: {resolutions_tested}\n"
            f"- New columns in adata.obs:"
        )
        for res_key, n_clusters in resolution_summary.items():
            primary_marker = " (primary)" if res_key == primary_column else ""
            response += f"\n  * {res_key}: {n_clusters} sub-clusters{primary_marker}"
        response += f"\n- Execution time: {execution_time:.2f} seconds\n"
        response += f"\n**Primary sub-clustering ({primary_column}):**"
        response += _format_subcluster_sizes(subcluster_sizes)
        response += """

**Interpretation:**
- Lower resolutions (0.25) = broader populations
- Higher resolutions (1.0) = finer-grained clusters
- Compare results across resolutions to determine optimal granularity"""
        return response

    resolution_used = stats.get("resolution_used") or resolution
    response = (
        f"{header}\n"
        f"- Generated {n_subclusters} sub-clusters at resolution {resolution_used}\n"
        f"- New column: '{primary_column}' in adata.obs\n"
        f"- Execution time: {execution_time:.2f} seconds\n\n"
        f"**Sub-cluster sizes:**"
    )
    response += _format_subcluster_sizes(subcluster_sizes)
    response += """

**Next steps:**
- Use visualization to display sub-clusters on UMAP
- Use find_marker_genes() to characterize each sub-cluster
- INVOKE handoff_to_annotation_expert immediately if annotation requested (do NOT just suggest it)"""
    return response


def transcriptomics_expert(
    data_manager: DataManagerV2,
    callback_handler=None,
    agent_name: str = "transcriptomics_expert",
    delegation_tools: list = None,
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
):
    """
    Factory function for transcriptomics expert parent agent.

    This agent orchestrates single-cell and bulk RNA-seq analysis.
    It has QC and clustering tools directly, and delegates annotation
    and DE analysis to specialized sub-agents.

    Args:
        data_manager: DataManagerV2 instance for modality management
        callback_handler: Optional callback handler for LLM interactions
        agent_name: Name identifier for the agent instance
        delegation_tools: List of delegation tools for sub-agents (annotation_expert, de_analysis_expert)

    Returns:
        Configured ReAct agent with transcriptomics analysis capabilities
    """
    # Initialize services
    quality_service = QualityService()
    preprocessing_service = PreprocessingService()
    clustering_service = ClusteringService()
    enhanced_service = EnhancedSingleCellService()
    bulk_service = BulkRNASeqService(data_manager=data_manager)
    bulk_preprocessing_service = BulkPreprocessingService()

    # Get shared tools (QC, preprocessing, feature selection, PCA, embedding, analysis summary)
    shared_tools = create_shared_tools(
        data_manager,
        quality_service,
        preprocessing_service,
        clustering_service=clustering_service,
        # Thread the agent's identity so its tools can name themselves in provenance
        # (). `agent_name` is already a mandatory factory parameter; it simply was
        # never passed down, so every activity recorded agent="data_manager".
        agent_name=agent_name,
    )

    # Analysis results storage (for clustering tools)
    analysis_results = {"summary": "", "details": {}}

    # =========================================================================
    # CLUSTERING TOOLS
    # =========================================================================

    @tool
    def cluster_cells(
        modality_name: str,
        resolution: float = None,
        resolutions: Optional[List[float]] = None,
        use_rep: Optional[str] = None,
        batch_correction: Optional[bool] = None,
        batch_key: str = None,
        demo_mode: bool = False,
        save_result: bool = True,
        feature_selection_method: str = "deviance",
        n_features: Optional[int] = None,
        algorithm: str = "leiden",
        n_neighbors: Optional[int] = None,
        n_pcs: Optional[int] = None,
        flavor: Optional[str] = None,
    ) -> str:
        """
        Perform single-cell clustering and UMAP visualization.

        Full pipeline starts from raw counts, then normalizes and constructs features/embeddings.
        For prepared data, name an actual obsm representation with use_rep to avoid repeating upstream steps.
        Supports multi-resolution testing via 'resolutions' parameter.

        Args:
            modality_name: Name of the single-cell modality to cluster
            resolution: Single resolution (0.1-2.0). Default 1.0 if neither resolution nor resolutions set.
            resolutions: List for multi-resolution testing (e.g., [0.25, 0.5, 1.0]). Overrides resolution.
            use_rep: Embedding to use (e.g., 'X_scvi'). None = standard PCA workflow.
            batch_correction: Unset keeps standard default True, but skips correction
                when a prepared representation is named. Explicit True with use_rep refuses.
            batch_key: Batch column (auto-detected if None)
            demo_mode: Faster processing for >50k cells; explicit dimensions are never capped
            save_result: Whether to save the clustered modality
            feature_selection_method: 'deviance' (default, raw counts) or 'hvg' (normalized data)
            n_features: Unset keeps deviance limit 4000. Exact full-pipeline HVG counts
                are unsupported; select features, run_pca, then name use_rep='X_pca'.
            algorithm: 'leiden' only (default); Louvain and unknown methods refuse.
            n_neighbors: Unset defaults to 15 with disclosed size adjustment; explicit is strict
            n_pcs: Unset defaults to 30 with disclosed size adjustment; explicit is strict
            flavor: Exact full-pipeline HVG flavor requests are unsupported. Prepare
                features separately and name the representation to reuse them.
        """
        try:
            algorithm_lower = algorithm.lower()
            if algorithm_lower != "leiden":
                raise ToolRefusal(
                    f"cannot cluster with algorithm '{algorithm}'",
                    "the algorithm is not supported.",
                    "Call the tool again with algorithm='leiden'.",
                    valid_values=["leiden"],
                )
            ClusteringService._validate_feature_request(
                use_rep, feature_selection_method, n_features, flavor, resolutions
            )
            if use_rep is not None and batch_correction is True:
                raise ToolRefusal(
                    "cannot combine a prepared representation with batch correction",
                    f"use_rep='{use_rep}' names a representation that is already prepared, "
                    "and batch_correction=True would correct the counts again.",
                    "Call the tool again without batch_correction, or without use_rep.",
                )
            effective_batch_request = (
                use_rep is None if batch_correction is None else batch_correction
            )
            adata = require_modality(data_manager, modality_name)
            logger.info(
                f"Clustering single-cell modality '{modality_name}': {adata.shape[0]} cells x {adata.shape[1]} genes"
            )

            # Use clustering service
            adata_clustered, clustering_stats, ir = (
                clustering_service.cluster_and_visualize(
                    adata=adata,
                    resolution=resolution,
                    resolutions=resolutions,
                    use_rep=use_rep,
                    batch_correction=effective_batch_request,
                    batch_key=batch_key,
                    demo_mode=demo_mode,
                    feature_selection_method=feature_selection_method,
                    n_features=n_features,
                    algorithm=algorithm_lower,
                    n_neighbors=n_neighbors,
                    n_pcs=n_pcs,
                    flavor=flavor,
                )
            )
            # The tool's omitted batch request is distinct from its resolved
            # SDK argument; applied values still come from actual service output.
            clustering_stats["requested_parameters"][
                "batch_correction"
            ] = batch_correction
            applied = clustering_stats["applied_parameters"]

            # Save as new modality
            clustered_modality_name = data_manager.unloaded_name(
                f"{modality_name}_clustered"
            )
            data_manager.store_modality(
                name=clustered_modality_name,
                adata=adata_clustered,
                parent_name=modality_name,
                step_summary=f"Clustered into {clustering_stats['n_clusters']} clusters",
            )

            # Save to file if requested
            if save_result:
                save_path = f"{clustered_modality_name}.h5ad"
                data_manager.save_modality(clustered_modality_name, save_path)

            # Log the operation
            data_manager.log_tool_usage(
                tool_name="cluster_cells",
                parameters={
                    "modality_name": modality_name,
                    "result_modality_name": clustered_modality_name,
                    "resolution": applied["resolution"],
                    "resolutions": applied["resolutions"],
                    "batch_correction": applied["batch_correction"],
                    "demo_mode": clustering_stats["demo_mode"],
                    "feature_selection_method": applied["feature_selection_method"],
                    "n_features": applied["n_features_selected"],
                    "n_neighbors": applied["n_neighbors"],
                    "n_pcs": applied["n_pcs"],
                    "use_rep": applied["use_rep"],
                    "flavor": applied["flavor"],
                    "requested_parameters": clustering_stats["requested_parameters"],
                    "applied_parameters": applied,
                    "parameter_adjustments": clustering_stats["parameter_adjustments"],
                    "skipped_steps": clustering_stats["skipped_steps"],
                    "features_marked": clustering_stats["features_marked"],
                    "features_used": clustering_stats["features_used"],
                    "batch_correction_status": clustering_stats[
                        "batch_correction_status"
                    ],
                    "subsample_status": clustering_stats["subsample_status"],
                    "algorithm": algorithm_lower,
                },
                description=f"Single-cell clustered {modality_name} into {clustering_stats['n_clusters']} clusters using {algorithm_lower}; representation {applied['use_rep']}",
                ir=ir,
                agent=agent_name,
            )

            # Format professional response
            response = f"""Successfully clustered single-cell modality '{modality_name}'!

**Single-cell Clustering Results:**"""

            # Check if multi-resolution testing was performed
            algo_name = clustering_stats.get("algorithm", algorithm_lower)
            if clustering_stats.get("n_resolutions", 1) > 1:
                response += (
                    f"\n- Resolutions tested: {clustering_stats['resolutions_tested']}"
                )
                response += (
                    "\n- Cluster columns (use these exact names for visualization):"
                )
                for res, n_clusters in clustering_stats.get(
                    "multi_resolution_summary", {}
                ).items():
                    key_name = f"{algo_name}_res{res}".replace(".", "_")
                    response += (
                        f"\n  - `{key_name}` (resolution={res}): {n_clusters} clusters"
                    )
            else:
                # Single resolution mode (existing behavior)
                response += f"\n- Number of clusters: {clustering_stats['n_clusters']}"
                response += f"\n- {algo_name.capitalize()} resolution: {clustering_stats.get('resolution', 'N/A')}"
                response += f"\n- Cluster column name: `{algo_name}` (use this exact name for visualization)"

            # Continue with common details
            response += f"\n- UMAP coordinates: {'Yes' if clustering_stats['has_umap'] else 'No'}"
            response += f"\n- Marker genes: {'Yes' if clustering_stats['has_marker_genes'] else 'No'}"

            response += f"""

**Processing Details:**
- Original shape: {clustering_stats["original_shape"][0]} x {clustering_stats["original_shape"][1]}
- Final shape: {clustering_stats["final_shape"][0]} x {clustering_stats["final_shape"][1]}
- Feature selection: {applied['feature_selection_method'] or 'skipped (using prepared representation)'}
- Features marked / actually used for PCA: {clustering_stats['features_marked'] if clustering_stats['features_marked'] is not None else 'NOT COMPUTED'} / {clustering_stats['features_used'] if clustering_stats['features_used'] is not None else 'NOT COMPUTED (using prepared representation)'}
- Neighbors / PCs used: {applied['n_neighbors']} / {applied['n_pcs']}
- Representation: {applied['use_rep']}
- Batch correction: {"Yes" if clustering_stats["batch_correction"] else "No"} ({clustering_stats['batch_correction_status']['reason']})
- Subsampling performed: {clustering_stats['subsample_status']['performed']} (target {clustering_stats['subsample_status']['target']}; configured seed {clustering_stats['subsample_status']['seed']})
- Demo mode: {"Yes" if clustering_stats["demo_mode"] else "No"}

**Cluster Distribution:**"""

            # Add cluster size information
            for cluster_id, size in list(clustering_stats["cluster_sizes"].items())[:8]:
                percentage = (size / clustering_stats["final_shape"][0]) * 100
                response += (
                    f"\n- Cluster {cluster_id}: {size} cells ({percentage:.1f}%)"
                )

            if len(clustering_stats["cluster_sizes"]) > 8:
                response += f"\n... and {len(clustering_stats['cluster_sizes']) - 8} more clusters"

            response += f"\n\n**New modality created**: '{clustered_modality_name}'"

            if save_result:
                response += f"\n**Saved to**: {data_manager.shown_path(save_path)}"

            # Add multi-resolution guidance if applicable
            if clustering_stats.get("n_resolutions", 1) > 1:
                response += "\n\n**Multi-Resolution Analysis:**"
                response += "\n- Compare clustering results across resolutions using visualization"
                response += (
                    "\n- Lower resolutions (0.25-0.5) identify major cell populations"
                )
                response += "\n- Higher resolutions (1.0-2.0) reveal finer cell states"
                response += "\n- Choose resolution based on biological expectations and marker gene validation"

            if clustering_stats.get("batch_correction_reason"):
                response += f"\n\n{clustering_stats['batch_correction_reason']}"
            payload = {
                "input_modality_name": modality_name,
                "result_modality_name": clustered_modality_name,
                "requested_parameters": clustering_stats["requested_parameters"],
                "applied_parameters": applied,
                "parameter_adjustments": clustering_stats["parameter_adjustments"],
                "skipped_steps": clustering_stats["skipped_steps"],
                "features_marked": clustering_stats["features_marked"],
                "features_used": clustering_stats["features_used"],
                "batch_correction_status": clustering_stats["batch_correction_status"],
                "subsample_status": clustering_stats["subsample_status"],
                "input_shape": list(clustering_stats["original_shape"]),
                "result_shape": list(clustering_stats["final_shape"]),
            }
            response += (
                "\n\n**Applied parameters (JSON):**\n```json\n"
                + json.dumps(payload, allow_nan=False)
                + "\n```"
            )
            response += "\n\n**Next steps**: find_marker_genes(), then INVOKE handoff_to_annotation_expert if annotation requested."

            analysis_results["details"]["clustering"] = response
            return response

        except ClusteringError as e:
            raise ToolRefusal(
                "cannot run cluster_cells",
                str(e),
                "Change the input named in the reason, then call the tool again.",
            ) from e

    # AQUADIF metadata
    cluster_cells.metadata = {"categories": ["ANALYZE"], "provenance": True}
    cluster_cells.tags = ["ANALYZE"]

    @tool
    def subcluster_cells(
        modality_name: str,
        cluster_key: str,
        clusters_to_refine: Optional[List[str]] = None,
        resolution: float = 0.5,
        resolutions: Optional[List[float]] = None,
        n_pcs: int = 20,
        n_neighbors: int = 15,
        demo_mode: bool = False,
        algorithm: str = "leiden",
    ) -> str:
        """
        Re-cluster specific cell subsets for finer-grained population identification.

        Args:
            modality_name: Name of the modality to sub-cluster
            cluster_key: Cluster column in adata.obs (REQUIRED). Use check_data_status() to find it.
            clusters_to_refine: Cluster IDs to re-cluster (e.g., ["0", "3"]). None = all cells.
            resolution: Single resolution (default: 0.5, range 0.1-2.0)
            resolutions: List for multi-resolution testing. Overrides resolution.
            n_pcs: PCs for sub-clustering (default: 20)
            n_neighbors: KNN neighbors (default: 15)
            demo_mode: Faster parameters for testing
            algorithm: 'leiden' only (default); Louvain and unknown methods refuse.
        """
        try:
            algorithm_lower = algorithm.lower()
            if algorithm_lower != "leiden":
                raise ToolRefusal(
                    f"cannot subcluster with algorithm '{algorithm}'",
                    "the algorithm is not supported.",
                    "Call the tool again with algorithm='leiden'.",
                    valid_values=["leiden"],
                )
            adata = require_modality(data_manager, modality_name)
            logger.info(
                f"Sub-clustering modality '{modality_name}': {adata.shape[0]} cells x {adata.shape[1]} genes"
            )

            # Perform sub-clustering using service
            result, stats, ir = clustering_service.subcluster_cells(
                adata,
                cluster_key=cluster_key,
                clusters_to_refine=clusters_to_refine,
                resolution=resolution,
                resolutions=resolutions,
                n_pcs=n_pcs,
                n_neighbors=n_neighbors,
                demo_mode=demo_mode,
                algorithm=algorithm_lower,
            )

            # Safely handle an omitted clusters_to_refine argument.
            n_refined = len(clusters_to_refine) if clusters_to_refine else "all"

            # Store result with descriptive suffix
            new_name = f"{modality_name}_subclustered"
            data_manager.store_modality(
                name=new_name,
                adata=result,
                parent_name=modality_name,
                step_summary=f"Subclustered {n_refined} clusters from {cluster_key}",
            )

            # Log with IR (mandatory for reproducibility)
            data_manager.log_tool_usage(
                "subcluster_cells",
                {
                    "cluster_key": cluster_key,
                    "clusters_to_refine": clusters_to_refine,
                    "resolution": resolution,
                    "resolutions": resolutions,
                    "n_pcs": n_pcs,
                    "n_neighbors": n_neighbors,
                    "demo_mode": demo_mode,
                    "algorithm": algorithm_lower,
                },
                description=f"Subclustered {n_refined} clusters from {cluster_key} using {algorithm_lower}",
                ir=ir,
                agent=agent_name,
            )

            response = format_subcluster_response(
                new_name=new_name,
                cluster_key=cluster_key,
                resolution=resolution,
                stats=stats,
            )

            analysis_results["details"]["sub_clustering"] = response
            return response

        except ValueError as e:
            raise ToolRefusal(
                "cannot run subcluster_cells",
                str(e),
                "Change the input named in the reason, then call the tool again.",
            ) from e
        except ClusteringError as e:
            raise ToolRefusal(
                "cannot run subcluster_cells",
                str(e),
                "Change the input named in the reason, then call the tool again.",
            ) from e

    # AQUADIF metadata
    subcluster_cells.metadata = {"categories": ["ANALYZE"], "provenance": True}
    subcluster_cells.tags = ["ANALYZE"]

    @tool
    def evaluate_clustering_quality(
        modality_name: str,
        cluster_key: str,
        use_rep: str = "X_pca",
        n_pcs: Optional[int] = None,
        metrics: Optional[List[str]] = None,
    ) -> str:
        """
        Evaluate clustering quality with silhouette, Davies-Bouldin, and Calinski-Harabasz metrics.

        Args:
            modality_name: Name of the modality to evaluate
            cluster_key: Cluster column in adata.obs (REQUIRED). Use check_data_status() to find it.
            use_rep: Representation for distances (default: "X_pca")
            n_pcs: Number of PCs (default: None = all). Recommended: 30 full, 20 sub-clustering.
            metrics: Specific metrics to compute (default: all 3). Options: silhouette, davies_bouldin, calinski_harabasz.
        """
        adata = require_modality(data_manager, modality_name)

        if cluster_key not in adata.obs.columns:
            raise ToolRefusal(
                f"cannot evaluate clusters in '{modality_name}'",
                f"obs has no column '{cluster_key}'.",
                "Call the tool again with one of the obs columns.",
                valid_values=list(adata.obs.columns),
            )

        # Call service
        try:
            result, stats, ir = clustering_service.compute_clustering_quality(
                adata,
                cluster_key=cluster_key,
                use_rep=use_rep,
                n_pcs=n_pcs,
                metrics=metrics,
            )
        except ValueError as e:
            raise ToolRefusal(
                f"cannot evaluate clusters in '{modality_name}'",
                str(e),
                f"Check that '{use_rep}' is in obsm (run PCA first for X_pca) and that "
                f"'{cluster_key}' holds at least 2 clusters, then call the tool again.",
                valid_values=list(adata.obsm.keys()),
            ) from e

        # Store result with quality evaluation suffix
        new_name = f"{modality_name}_quality_evaluated"
        data_manager.store_modality(
            name=new_name,
            adata=result,
            parent_name=modality_name,
            step_summary=f"Evaluated clustering quality with {len(stats['metrics'])} metrics",
        )

        # Log with IR (mandatory for reproducibility)
        data_manager.log_tool_usage(
            "evaluate_clustering_quality",
            {
                "cluster_key": cluster_key,
                "use_rep": use_rep,
                "n_pcs": n_pcs,
                "metrics": (
                    metrics
                    if metrics
                    else ["silhouette", "davies_bouldin", "calinski_harabasz"]
                ),
            },
            description=f"Evaluated clustering quality with {len(stats['metrics'])} metrics",
            ir=ir,
            agent=agent_name,
        )

        # Build response
        response_lines = []

        # Header
        response_lines.append("=" * 70)
        response_lines.append(f"CLUSTERING QUALITY EVALUATION: {cluster_key}")
        response_lines.append("=" * 70)
        response_lines.append("")

        # Basic info
        response_lines.append(f"**Modality**: {modality_name} -> {new_name}")
        response_lines.append(f"**Cells**: {stats['n_cells']:,}")
        response_lines.append(f"**Clusters**: {stats['n_clusters']}")
        response_lines.append(
            f"**Representation**: {stats['use_rep']} ({stats['n_pcs_used']} components)"
        )
        response_lines.append("")

        # Quality metrics section
        response_lines.append("**Quality Metrics:**")
        response_lines.append("-" * 70)

        # Silhouette score
        if "silhouette_score" in stats:
            score = stats["silhouette_score"]
            emoji = "[GOOD]" if score > 0.5 else "[OK]" if score > 0.25 else "[LOW]"
            response_lines.append(
                f"{emoji} **Silhouette Score**: {score:.4f} "
                f"(range: -1 to 1, higher = better separation)"
            )

        # Davies-Bouldin index
        if "davies_bouldin_index" in stats:
            score = stats["davies_bouldin_index"]
            emoji = "[GOOD]" if score < 1.0 else "[OK]" if score < 2.0 else "[HIGH]"
            response_lines.append(
                f"{emoji} **Davies-Bouldin Index**: {score:.4f} "
                f"(range: 0 to inf, lower = better compactness)"
            )

        # Calinski-Harabasz score
        if "calinski_harabasz_score" in stats:
            score = stats["calinski_harabasz_score"]
            emoji = "[GOOD]" if score > 1000 else "[OK]" if score > 100 else "[LOW]"
            response_lines.append(
                f"{emoji} **Calinski-Harabasz Score**: {score:.1f} "
                f"(range: 0 to inf, higher = better variance ratio)"
            )

        response_lines.append("")

        # Per-cluster silhouette scores (if available)
        if "per_cluster_silhouette" in stats:
            response_lines.append("**Per-Cluster Silhouette Scores:**")
            per_cluster = stats["per_cluster_silhouette"]

            # Sort by score (lowest first to highlight problems)
            sorted_clusters = sorted(per_cluster.items(), key=lambda x: x[1])

            for cluster_id, score in sorted_clusters[:10]:
                size = stats["cluster_sizes"].get(cluster_id, 0)
                emoji = (
                    "[GOOD]" if score > 0.5 else "[OK]" if score > 0.25 else "[LOW]"
                )
                response_lines.append(
                    f"  {emoji} Cluster {cluster_id}: {score:.4f} ({size} cells)"
                )

            if len(sorted_clusters) > 10:
                response_lines.append(
                    f"  ... and {len(sorted_clusters) - 10} more clusters"
                )
            response_lines.append("")

        # Interpretation section
        response_lines.append("**Interpretation:**")
        response_lines.append("-" * 70)
        interpretation = stats.get("interpretation", "")
        for line in interpretation.split("\n"):
            if line.strip():
                response_lines.append(f"* {line}")
        response_lines.append("")

        # Recommendations section
        recommendations = stats.get("recommendations", [])
        if recommendations:
            response_lines.append("**Recommendations:**")
            response_lines.append("-" * 70)
            for rec in recommendations:
                response_lines.append(f"* {rec}")
            response_lines.append("")

        # Next steps
        response_lines.append("**Next Steps:**")
        response_lines.append("-" * 70)
        response_lines.append(
            "* If comparing resolutions: Run this on each resolution key (leiden_res0_25, leiden_res0_5, etc.)"
        )
        response_lines.append(
            "* If silhouette < 0.25: Try lower resolution or different preprocessing"
        )
        response_lines.append(
            "* If clusters look good: Proceed with find_marker_genes()"
        )
        response_lines.append(
            "* To visualize: Request visualization through supervisor"
        )
        response_lines.append("")

        # Footer
        response_lines.append("=" * 70)
        response_lines.append(
            f"Evaluation completed in {stats['execution_time_seconds']:.2f}s"
        )
        response_lines.append("=" * 70)

        return "\n".join(response_lines)


    # AQUADIF metadata
    evaluate_clustering_quality.metadata = {
        "categories": ["QUALITY"],
        "provenance": True,
    }
    evaluate_clustering_quality.tags = ["QUALITY"]

    @tool
    def find_marker_genes(
        modality_name: str,
        groupby: str,
        groups: List[str] = None,
        method: str = "wilcoxon",
        n_genes: int = 25,
        min_fold_change: float = 1.5,
        min_pct: float = 0.25,
        max_out_pct: float = 0.5,
        save_result: bool = True,
    ) -> str:
        """
        Find marker genes per cluster using differential expression.

        Args:
            modality_name: Single-cell modality to analyze
            groupby: Cluster column (REQUIRED). Use check_data_status() to find it.
            groups: Specific clusters (None = all)
            method: 'wilcoxon' (default), 't-test', or 'logreg'
            n_genes: Top markers per cluster (default: 25)
            min_fold_change: Positive log2FC > threshold (default: 1.5; not linear fold-change)
            min_pct: In-group expression fraction > threshold (default: 0.25)
            max_out_pct: Out-group expression fraction < threshold (default: 0.5)
            save_result: Whether to save results
        """
        try:
            # Validate modality exists
            require_modality(data_manager, modality_name)

            # Get the modality
            adata = data_manager.get_modality(modality_name)
            logger.info(
                f"Finding marker genes in single-cell modality '{modality_name}': {adata.shape[0]} cells x {adata.shape[1]} genes"
            )

            # Validate groupby column exists
            if groupby not in adata.obs.columns:
                raise ToolRefusal(
                    f"cannot find markers in '{modality_name}'",
                    f"obs has no column '{groupby}'.",
                    "Call the tool again with one of the obs columns.",
                    valid_values=list(adata.obs.columns),
                )

            # Use singlecell service for marker gene detection
            adata_markers, marker_stats, ir = enhanced_service.find_marker_genes(
                adata=adata,
                groupby=groupby,
                groups=groups,
                method=method,
                n_genes=n_genes,
                min_fold_change=min_fold_change,
                min_pct=min_pct,
                max_out_pct=max_out_pct,
            )

            # Save as new modality
            marker_modality_name = data_manager.unloaded_name(
                f"{modality_name}_markers"
            )
            data_manager.store_modality(
                name=marker_modality_name,
                adata=adata_markers,
                parent_name=modality_name,
                step_summary=f"Found marker genes for {marker_stats.get('n_groups', 'all')} groups",
            )

            # Save to file if requested
            if save_result:
                save_path = f"{marker_modality_name}.h5ad"
                data_manager.save_modality(marker_modality_name, save_path)

            # Log the operation
            data_manager.log_tool_usage(
                tool_name="find_marker_genes",
                parameters={
                    "modality_name": modality_name,
                    "result_modality_name": marker_modality_name,
                    "groupby": groupby,
                    "groups": list(groups) if groups is not None else None,
                    "groups_analyzed": marker_stats["groups_analyzed"],
                    "result_keys": marker_stats["result_keys"],
                    "filter_semantics": marker_stats["filter_semantics"],
                    "statistic_warnings": marker_stats["statistic_warnings"],
                    "extreme_log2fc_threshold": ir.parameters[
                        "extreme_log2fc_threshold"
                    ],
                    "extreme_log2fc_threshold_status": ir.parameters[
                        "extreme_log2fc_threshold_status"
                    ],
                    "method": method,
                    "n_genes": n_genes,
                    "min_fold_change": min_fold_change,
                    "min_pct": min_pct,
                    "max_out_pct": max_out_pct,
                },
                description=f"Found marker genes for {marker_stats['n_groups']} clusters (method: {marker_stats['method']}, pre-filter: {sum(marker_stats['pre_filter_counts'].values())}, post-filter: {sum(marker_stats['post_filter_counts'].values())}, filtered: {marker_stats['total_genes_filtered']})",
                ir=ir,
                agent=agent_name,
            )

            # Format professional response with filtering statistics
            response_parts = [
                f"Successfully found marker genes for single-cell clusters in '{modality_name}'!",
                "\n**Single-cell Marker Gene Analysis:**",
                f"- Grouping by: {marker_stats['groupby']}",
                f"- Number of clusters: {marker_stats['n_groups']}",
                f"- Method: {marker_stats['method']}",
                f"- Requested top-rank limit per cluster: {marker_stats['n_genes']}",
                f"- Executed groups (ranked fields): {', '.join(marker_stats['groups_analyzed'])}",
                f"- Original rankings: adata.uns['{marker_stats['result_keys']['original']}']",
                f"- Specificity-filtered/display selection: adata.uns['{marker_stats['result_keys']['displayed']}']",
                "\n**Actual Scanpy Specificity Criteria (strict comparisons):**",
                f"  - Positive log2FC > {marker_stats['filtering_params']['min_fold_change']} (compare_abs=False; not linear fold-change)",
                f"  - In-group expression fraction > {marker_stats['filtering_params']['min_pct']}",
                f"  - Out-group expression fraction < {marker_stats['filtering_params']['max_out_pct']}",
                "  - No adjusted-p/FDR criterion was applied by this specificity filter.",
            ]

            # Add filtering summary
            if "filtered_counts" in marker_stats:
                response_parts.append(
                    f"\n**Specificity Summary:** {marker_stats['total_genes_filtered']} returned ranking slots removed (not the full tested gene universe)"
                )
                response_parts.append(
                    "\n**Ranked vs specificity-filtered candidates per executed group:**"
                )
                for group in marker_stats["groups_analyzed"][:10]:
                    if group in marker_stats["post_filter_counts"]:
                        post = marker_stats["post_filter_counts"][group]
                        filtered = marker_stats["filtered_counts"][group]
                        pre = marker_stats["pre_filter_counts"][group]
                        response_parts.append(
                            f"  - Cluster {group}: {post} genes (filtered {filtered}/{pre})"
                        )

                if len(marker_stats["groups_analyzed"]) > 10:
                    remaining = len(marker_stats["groups_analyzed"]) - 10
                    response_parts.append(f"  ... and {remaining} more clusters")

            response_parts.append(
                "\n**Top Specificity-filtered Candidates by Cluster (not automatically FDR-significant):**"
            )

            # Show top marker genes for each cluster (first 5 clusters)
            if "top_markers_per_group" in marker_stats:
                for cluster_id in list(marker_stats["top_markers_per_group"].keys())[
                    :5
                ]:
                    top_genes = marker_stats["top_markers_per_group"][cluster_id][:5]
                    gene_names = [gene["gene"] for gene in top_genes]
                    response_parts.append(
                        f"  - **Cluster {cluster_id}**: {', '.join(gene_names)}"
                    )

                if len(marker_stats["top_markers_per_group"]) > 5:
                    remaining = len(marker_stats["top_markers_per_group"]) - 5
                    response_parts.append(f"  ... and {remaining} more clusters")

            response_parts.append(
                f"\n**New modality created**: '{marker_modality_name}'"
            )

            if save_result:
                response_parts.append(
                    f"**Saved to**: {data_manager.shown_path(save_path)}"
                )

            warnings = marker_stats["statistic_warnings"]
            response_parts.append(
                f"\n**Statistic Diagnostics:** finite abs(log2FC) >= {warnings['extreme_log2fc_threshold']} is flagged as an extreme effect (diagnostic only; no clipping or reranking)."
            )
            for group in marker_stats["groups_analyzed"][:10]:
                original = warnings["original"][group]
                selected = warnings["filtered"][group]
                response_parts.append(
                    f"  - Cluster {group}: extreme log2FC original={original['extreme_log2fc']}, specificity-filtered={selected['extreme_log2fc']}; nonfinite original={original['non_finite']}, specificity-filtered={selected['non_finite']}"
                )
                if selected["absent_statistics"]:
                    response_parts.append(
                        f"    NOT COMPUTED: {', '.join(selected['absent_statistics'])}; unavailable statistics are not zero discoveries."
                    )
            response_parts.append(
                "Ranked, specificity-filtered and FDR-significant are different sets. Inspect supported adjusted p-values with an explicitly stated criterion before claiming significance; an extreme log2FC is not proof of significance or an error. Near-zero reference expression can amplify Scanpy's approximate log2FC."
            )
            response_parts.append(
                "These are cell-level cluster-versus-rest exploratory rankings, not independent donor inference. Do not infer patient/condition effects from single-donor cells; require independent biological replicates and an appropriate design."
            )
            response_parts.append(
                f"**Access displayed candidates**: adata.uns['{marker_stats['result_keys']['displayed']}']; supported scores/pvals/pvals_adj/logfoldchanges retain the same rank positions, and missing filtered names mean not selected."
            )
            response_parts.append(
                "\n**CRITICAL**: If annotation requested, INVOKE handoff_to_annotation_expert immediately (do NOT just suggest it)."
            )

            response = "\n".join(response_parts)

            analysis_results["details"]["marker_genes"] = response
            return response

        except ServiceSingleCellError as e:
            raise ToolRefusal(
                "cannot run find_marker_genes",
                str(e),
                "Change the input named in the reason, then call the tool again.",
            ) from e

    # AQUADIF metadata
    find_marker_genes.metadata = {"categories": ["ANALYZE"], "provenance": True}
    find_marker_genes.tags = ["ANALYZE"]

    # =========================================================================
    # SC ANALYSIS TOOLS
    # =========================================================================

    @tool
    def detect_doublets(
        modality_name: str,
        expected_doublet_rate: float = 0.025,
        threshold: Optional[float] = None,
    ) -> str:
        """
        Detect doublets using Scrublet on raw counts. Run BEFORE filtering/normalization.

        Args:
            modality_name: Modality with raw counts
            expected_doublet_rate: Expected doublet fraction (default: 0.025). Range: 0.01-0.08.
            threshold: Custom doublet threshold. None = Scrublet auto-selects.
        """
        try:
            # Validate modality exists
            require_modality(data_manager, modality_name)

            adata = data_manager.get_modality(modality_name)
            logger.info(
                f"Detecting doublets in '{modality_name}': "
                f"{adata.shape[0]} cells x {adata.shape[1]} genes"
            )

            # Call service
            result, stats, ir = enhanced_service.detect_doublets(
                adata,
                expected_doublet_rate=expected_doublet_rate,
                threshold=threshold,
            )

            # Store result
            new_name = f"{modality_name}_doublets_detected"
            data_manager.store_modality(
                name=new_name,
                adata=result,
                parent_name=modality_name,
                step_summary=f"Doublet detection: {stats['n_doublets_detected']} doublets found ({stats['actual_doublet_rate']*100:.1f}%)",
            )

            # Log with IR
            data_manager.log_tool_usage(
                tool_name="detect_doublets",
                parameters={
                    "modality_name": modality_name,
                    "expected_doublet_rate": expected_doublet_rate,
                    "threshold": threshold,
                },
                description=f"Detected {stats['n_doublets_detected']} doublets in {modality_name}",
                ir=ir,
                agent=agent_name,
            )

            # Format response
            n_doublets = stats["n_doublets_detected"]
            doublet_rate = stats["actual_doublet_rate"]
            method = stats["detection_method"]
            # a threshold of None means the method chose it itself
            threshold_used = (
                "auto" if stats["threshold"] is None else stats["threshold"]
            )

            response = f"""Doublet detection complete for '{modality_name}'!

**Method**: {method}
**Doublets detected**: {n_doublets} / {adata.shape[0]} cells ({doublet_rate*100:.1f}%)
**Threshold**: {threshold_used}
**Expected rate**: {expected_doublet_rate*100:.1f}%

**New modality created**: '{new_name}'"""

            if doublet_rate > 0.10:
                response += "\n\n**WARNING**: Doublet rate >10% is unusually high. Check loading density or consider adjusting threshold."
            elif doublet_rate > 0.05:
                response += "\n\n**Note**: Doublet rate is moderate. This is within normal range for high-density loading."

            response += "\n\n**Recommendation**: Filter doublets before downstream analysis using filter_and_normalize()."

            analysis_results["details"]["doublet_detection"] = response
            return response

        except ServiceSingleCellError as e:
            raise ToolRefusal(
                "cannot run detect_doublets",
                str(e),
                "Change the input named in the reason, then call the tool again.",
            ) from e

    # AQUADIF metadata
    detect_doublets.metadata = {"categories": ["QUALITY"], "provenance": True}
    detect_doublets.tags = ["QUALITY"]

    @tool
    def integrate_batches(
        modality_name: str,
        batch_key: str,
        method: str = "harmony",
        n_pcs: int = 30,
    ) -> str:
        """
        Integrate multi-sample batches using Harmony or ComBat. Returns quality
        metrics (LISI, silhouette) for iterative refinement -- re-invoke with
        different parameters if metrics are poor.

        Args:
            modality_name: Name of the modality to integrate
            batch_key: Column in adata.obs containing batch labels (e.g., 'batch', 'sample')
            method: Integration method ('harmony' or 'combat', default: 'harmony').
                   Harmony: Fast, works in PCA space, good for most cases.
                   ComBat: Statistical, works on expression matrix, better for small batches.
            n_pcs: Number of principal components for PCA (default: 30)

        Returns:
            Report with method, batch count, silhouette score, LISI, and quality guidance
        """
        try:
            # Validate modality exists
            require_modality(data_manager, modality_name)

            adata = data_manager.get_modality(modality_name)
            logger.info(
                f"Integrating batches in '{modality_name}' using {method}: "
                f"{adata.shape[0]} cells x {adata.shape[1]} genes"
            )

            # Call service
            result, stats, ir = enhanced_service.integrate_batches(
                adata,
                batch_key=batch_key,
                method=method,
                n_pcs=n_pcs,
            )

            # Store result
            new_name = f"{modality_name}_integrated"
            data_manager.store_modality(
                name=new_name,
                adata=result,
                parent_name=modality_name,
                step_summary=f"Batch integration ({method}): {stats.get('n_batches', 0)} batches, silhouette={stats.get('batch_silhouette', 0):.3f}",
            )

            # Log with IR
            data_manager.log_tool_usage(
                tool_name="integrate_batches",
                parameters={
                    "modality_name": modality_name,
                    "batch_key": batch_key,
                    "method": method,
                    "n_pcs": n_pcs,
                },
                description=f"Integrated {stats.get('n_batches', 0)} batches in {modality_name} using {method}",
                ir=ir,
                agent=agent_name,
            )

            # Format response with quality metrics
            n_batches = stats.get("n_batches", 0)
            batch_silhouette = stats.get("batch_silhouette", 0)
            median_lisi = stats.get("median_lisi", 0)
            integrated_key = stats.get("integrated_key", "X_pca_harmony")
            n_pcs_used = stats.get("n_pcs_used", n_pcs)
            pcs_line = (
                f"**PCs used**: {n_pcs_used} (requested {stats['n_pcs_requested']}; "
                f"the data has too few cells or genes for more)\n"
                if n_pcs_used < stats.get("n_pcs_requested", n_pcs_used)
                else ""
            )

            response = f"""Batch integration complete for '{modality_name}'!

**Method**: {method}
**Batches integrated**: {n_batches}
**Integrated representation**: '{integrated_key}' (use for downstream clustering)
{pcs_line}
**Quality Metrics:**
- **Batch silhouette score**: {batch_silhouette:.3f} (closer to 0 = better batch mixing; >0.3 suggests residual batch effects)
- **Median LISI**: {median_lisi:.2f} (closer to {n_batches} = better mixing; <1.5 suggests poor integration)

**New modality created**: '{new_name}'"""

            # Add quality guidance for iterative refinement
            if batch_silhouette > 0.3 or median_lisi < 1.5:
                response += f"""

**Quality concerns detected:**
- {"Batch silhouette > 0.3: significant batch effects remain." if batch_silhouette > 0.3 else ""}
- {"Median LISI < 1.5: batches are not well mixed." if median_lisi < 1.5 else ""}

**Suggestions**: Re-run with different parameters:
- Try method='{"combat" if method == "harmony" else "harmony"}'
- Increase n_pcs (e.g., 50) for more information
- Check if batch_key is the correct batch variable"""
            else:
                response += "\n\n**Integration quality**: Good. Proceed with clustering using the integrated representation."

            analysis_results["details"]["batch_integration"] = response
            return response

        except ServiceSingleCellError as e:
            raise ToolRefusal(
                "cannot run integrate_batches",
                str(e),
                "Change the input named in the reason, then call the tool again.",
            ) from e

    # AQUADIF metadata
    integrate_batches.metadata = {"categories": ["PREPROCESS"], "provenance": True}
    integrate_batches.tags = ["PREPROCESS"]

    @tool
    def compute_trajectory(
        modality_name: str,
        root_cell: Optional[int] = None,
        root_group: Optional[str] = None,
        cluster_key: str = "leiden",
        n_dcs: int = 15,
    ) -> str:
        """
        Compute DPT pseudotime and PAGA trajectory. Requires neighbors computed.

        Args:
            modality_name: Modality with neighbors graph
            root_cell: Root cell index (None = auto-select via diffusion component minimum)
            root_group: Root cluster name (e.g., 'stem_cells'). Used when root_cell is None.
            cluster_key: Cluster column (default: 'leiden')
            n_dcs: Diffusion components (default: 15)
        """
        try:
            # Validate modality exists
            require_modality(data_manager, modality_name)

            adata = data_manager.get_modality(modality_name)
            logger.info(
                f"Computing trajectory for '{modality_name}': "
                f"{adata.shape[0]} cells x {adata.shape[1]} genes"
            )

            # Call service
            result, stats, ir = enhanced_service.compute_trajectory(
                adata,
                root_cell=root_cell,
                root_group=root_group,
                cluster_key=cluster_key,
                n_dcs=n_dcs,
            )

            # Store result
            new_name = f"{modality_name}_trajectory"
            data_manager.store_modality(
                name=new_name,
                adata=result,
                parent_name=modality_name,
                step_summary=f"Trajectory: pseudotime [{stats['pseudotime_range'][0]:.2f}, {stats['pseudotime_range'][1]:.2f}]",
            )

            # Log with IR
            data_manager.log_tool_usage(
                tool_name="compute_trajectory",
                parameters={
                    "modality_name": modality_name,
                    "root_cell": root_cell,
                    "root_group": root_group,
                    "cluster_key": cluster_key,
                    "n_dcs": n_dcs,
                },
                description=f"Computed DPT trajectory for {modality_name}",
                ir=ir,
                agent=agent_name,
            )

            # Format response
            root_idx = stats["root_cell_index"]
            pt_min, pt_max = stats["pseudotime_range"]
            has_paga = stats["has_paga"]
            # How the root was chosen follows from the arguments the service was given
            if root_cell is not None:
                root_method = "explicit root cell"
            elif root_group is not None:
                root_method = f"root group '{root_group}'"
            else:
                root_method = "automatic (lowest first diffusion component)"

            response = f"""Trajectory inference complete for '{modality_name}'!

**Root cell**: index {root_idx} (selected via: {root_method})
**Pseudotime range**: [{pt_min:.3f}, {pt_max:.3f}]
**PAGA computed**: {'Yes' if has_paga else 'No'}
**Diffusion components**: {n_dcs}

**New modality created**: '{new_name}'

**Interpreting pseudotime:**
- Values closer to 0 = earlier in trajectory (near root)
- Values closer to {pt_max:.3f} = later in trajectory (terminal states)
- Pseudotime is stored in adata.obs['dpt_pseudotime']
- PAGA connectivity is stored in adata.uns['paga']

**Next steps**: Visualize trajectory on UMAP colored by dpt_pseudotime, or identify genes that change along the trajectory."""

            analysis_results["details"]["trajectory"] = response
            return response

        except ServiceSingleCellError as e:
            raise ToolRefusal(
                "cannot run compute_trajectory",
                str(e),
                "Change the input named in the reason, then call the tool again.",
            ) from e

    # AQUADIF metadata
    compute_trajectory.metadata = {"categories": ["ANALYZE"], "provenance": True}
    compute_trajectory.tags = ["ANALYZE"]

    # =========================================================================
    # BULK RNA-SEQ TOOLS
    # =========================================================================

    @tool
    def import_bulk_counts(
        modality_name: str,
        file_path: str,
        source: str = "auto",
        gene_id_column: str = "auto",
        genes_axis: str = "auto",
        tx2gene: Optional[str] = None,
    ) -> str:
        """
        Import bulk RNA-seq count data from Salmon, kallisto, featureCounts, or CSV/TSV files.

        Supports multiple input formats:
        - Salmon/kallisto: Sum estimated transcript counts to genes through tx2gene; keep fractions unrounded
        - featureCounts: Tab-delimited output (auto-detects # comment header)
        - CSV/TSV: Generic count matrix, either layout (genes found by gene IDs or shape)

        Args:
            modality_name: Name for the imported modality
            file_path: Path to file or directory containing count data
            source: Data source format ('salmon', 'kallisto', 'featurecounts', 'csv', 'auto')
            gene_id_column: Column containing gene IDs ('auto' for auto-detection)
            genes_axis: CSV/TSV only: 'rows' or 'columns' if the genes are on that
                axis of the file; 'auto' detects it and refuses when unsure
            tx2gene: Required for Salmon/kallisto directories: headered two-column
                TSV/CSV with transcript IDs, then gene IDs, from the index annotation.

        Returns:
            Summary of imported data (samples, genes, source detected)
        """
        import anndata

        if genes_axis not in ("auto", "rows", "columns"):
            raise ToolRefusal(
                f"cannot read genes_axis='{genes_axis}'",
                "genes_axis names the axis of the file that holds the genes.",
                "Call the tool again with one of the valid values.",
                valid_values=["auto", "rows", "columns"],
            )
        axis_used = axis_reason = None

        file_path = session_inputs.resolve(data_manager, file_path)
        tx2gene = session_inputs.resolve(data_manager, tx2gene)
        path = Path(file_path)
        if not path.exists():
            raise ToolRefusal(
                f"cannot import '{file_path}'",
                "the path does not exist.",
                "Check the path with the user, then call the tool again.",
            )

        adata = None
        detected_source = source

        # Salmon/kallisto: directory-based import
        if path.is_dir() and source in ("salmon", "kallisto", "auto"):
            if tx2gene is None:
                raise ToolRefusal(
                    "cannot import quantification as gene counts",
                    "Salmon/kallisto transcript estimates require a tx2gene table.",
                    "Pass tx2gene=<headered two-column transcript-to-gene TSV/CSV "
                    "from the index annotation>.",
                )
            try:
                df, metadata = bulk_service.load_from_quantification_files(
                    path, tool=source, tx2gene=Path(tx2gene)
                )
                detected_source = metadata["quantification_tool"].lower()
                adata = anndata.AnnData(
                    X=df.T.to_numpy(dtype=np.float64),
                    obs=pd.DataFrame(index=df.columns),
                    var=pd.DataFrame(index=df.index),
                )
                adata.layers["counts"] = adata.X.copy()
                adata.uns["count_type"] = "estimated"
            except (ValueError, OSError) as e:
                raise ToolRefusal(
                    f"cannot read {source} gene counts in '{file_path}'",
                    str(e),
                    "Check the quantification files and pass a valid tx2gene table "
                    "from the index annotation, then retry.",
                ) from e

        # featureCounts, or a generic CSV/TSV table with either layout
        sep = None
        if adata is None and path.is_file():
            adata, detected_source, axis_used, axis_reason, df = (
                read_bulk_count_table(
                    path,
                    source=source,
                    gene_id_column=gene_id_column,
                    genes_axis=genes_axis,
                )
            )
            if detected_source in ("csv", "tsv"):
                sep = "," if detected_source == "csv" else "\t"
            if adata is None and df is not None:
                rows = ", ".join(map(str, df.index[:3]))
                columns = ", ".join(map(str, df.columns[:3]))
                raise ToolRefusal(
                    f"cannot tell which axis of {path.name} holds the genes",
                    f"{df.shape[0]} rows x {df.shape[1]} columns, and Ensembl/RefSeq "
                    "gene IDs do not mark one axis (a targeted panel with more "
                    f"samples than genes looks the same). Rows start: {rows}; "
                    f"Columns start: {columns}.",
                    "Pick the axis whose labels are genes, or ask the user, then call "
                    "the tool again with genes_axis='rows' or 'columns'.",
                    valid_values=["rows", "columns"],
                )

        if adata is None:
            raise ToolRefusal(
                f"cannot import '{file_path}'",
                "no reader recognised the file or directory.",
                "Check the file format, then call the tool again with the source "
                "that wrote it.",
                valid_values=["salmon", "kallisto", "featurecounts", "csv", "auto"],
            )

        # A count table must hold counts: TPM/CPM, log values or negatives in
        # layers['counts'] would reach DESeq2 and pseudobulk as if they were.
        if path.is_file():
            values = np.asarray(adata.X, dtype=float)
            not_counts = None
            if (values < 0).any():
                not_counts = "it has negative values"
            elif not np.equal(values, np.round(values)).all():
                totals = values.sum(axis=1)
                if np.all(np.abs(totals - 1e6) <= 0.01 * 1e6):
                    not_counts = "every sample sums to about one million (TPM/CPM-like)"
                elif values.max() < 50:
                    not_counts = "its values are fractional and all below 50 (log-like)"
            if not_counts:
                raise ToolRefusal(
                    f"cannot import '{path.name}' as counts",
                    f"the table does not hold counts: {not_counts}.",
                    "Load the raw count matrix or the quantifier's estimated counts.",
                    valid_values=["raw", "estimated"],
                )

        # Store modality
        data_manager.store_modality(
            name=modality_name,
            adata=adata,
            parent_name=None,
            step_summary=f"Imported bulk counts from {detected_source}: {adata.shape[0]} samples x {adata.shape[1]} genes",
        )

        # Build IR
        loaded_file = None
        if path.is_file():
            # The step reads the notebook's input file the way the tool read
            # this one; the export lists this file as the one loaded.
            ir = _bulk_count_table_ir(
                path, detected_source, gene_id_column, genes_axis, axis_used, sep
            )
            loaded_file = data_manager.note_file_import(modality_name, path)
        else:
            ir = AnalysisStep(
                operation="import_bulk_counts",
                tool_name="import_bulk_counts",
                description=f"Imported bulk RNA-seq counts from {detected_source}",
                library="pandas",
                code_template=(
                    "df, metadata = BulkRNASeqService(results_dir=Path.cwd()).load_from_quantification_files(\n"
                    "    Path({{ file_path | string | repr }}), tool={{ source | repr }},\n"
                    "    tx2gene=Path({{ tx2gene | string | repr }}),\n"
                    ")\n"
                    "adata = anndata.AnnData(\n"
                    "    X=df.T.to_numpy(dtype=np.float64),\n"
                    "    obs=pd.DataFrame(index=df.columns), var=pd.DataFrame(index=df.index),\n"
                    ")\n"
                    "adata.layers['counts'] = adata.X.copy()\n"
                    "adata.uns['count_type'] = 'estimated'\n"
                ),
                imports=[
                    "from pathlib import Path",
                    "import anndata",
                    "import numpy as np",
                    "import pandas as pd",
                    "from lobster.services.analysis.bulk_rnaseq_service import BulkRNASeqService",
                ],
                parameters={
                    "file_path": file_path,
                    "source": detected_source,
                    "tx2gene": tx2gene,
                    "gene_id_column": gene_id_column,
                    "genes_axis": genes_axis,
                    "genes_axis_used": axis_used,
                },
                parameter_schema={},
            )

        # An export never overwrites the file this read.
        read_files = session_inputs.note_import(data_manager, path)
        if adata.uns.get("count_type") == "estimated":
            read_files.update(session_inputs.note_import(data_manager, Path(tx2gene)))
        data_manager.log_tool_usage(
            tool_name="import_bulk_counts",
            parameters={
                "modality_name": modality_name,
                "file_path": file_path,
                "source": source,
                "detected_source": detected_source,
                "tx2gene": tx2gene,
                "genes_axis": genes_axis,
                "genes_axis_used": axis_used,
                "read_files": read_files,
                # kept on the step: a later process restores steps, not entities
                **({"loaded_file": loaded_file} if loaded_file else {}),
            },
            description=f"Imported bulk counts ({detected_source}): {adata.shape[0]} samples x {adata.shape[1]} genes",
            ir=ir,
            agent=agent_name,
        )

        axis_line = (
            f"- Genes axis: {axis_used} ({axis_reason})\n" if axis_reason else ""
        )
        counts_line = (
            "- Estimated gene counts stored in: adata.layers['counts']; no rounding applied.\n"
            "- The current DESeq2 path requires whole-number counts.\n\n"
            if adata.uns.get("count_type") == "estimated"
            else "- Raw counts stored in: adata.layers['counts']\n\n"
        )
        return (
            f"Successfully imported bulk RNA-seq counts as '{modality_name}'!\n\n"
            f"**Import Details:**\n"
            f"- Source format: {detected_source}\n"
            f"- Samples (obs): {adata.shape[0]}\n"
            f"- Genes (var): {adata.shape[1]}\n"
            f"{axis_line}"
            f"{counts_line}"
            f"**Next steps**: merge_sample_metadata() if metadata available, "
            f"then assess_bulk_sample_quality()."
        )


    # AQUADIF metadata
    import_bulk_counts.metadata = {"categories": ["IMPORT"], "provenance": True}
    import_bulk_counts.tags = ["IMPORT"]

    @tool
    def merge_sample_metadata(
        modality_name: str,
        metadata_file: str,
        sample_id_column: str = "auto",
    ) -> str:
        """
        Join external sample metadata (CSV/TSV/Excel) with count matrix obs.

        Auto-detects the sample ID column by finding overlap between metadata
        column values and adata.obs_names.

        Args:
            modality_name: Name of the bulk modality to update
            metadata_file: Path to metadata file (CSV, TSV, or Excel)
            sample_id_column: Column containing sample IDs ('auto' for auto-detection)

        Returns:
            Summary of merged metadata (columns added, samples matched/unmatched)
        """
        adata = require_modality(data_manager, modality_name)
        meta_path = Path(metadata_file)

        if not meta_path.exists():
            raise ToolRefusal(
                f"cannot read the sample sheet '{metadata_file}'",
                "the path does not exist.",
                "Check the path with the user, then call the tool again.",
            )

        # Read metadata (detect format from extension)
        meta_df = read_sample_sheet(meta_path)

        # Auto-detect sample ID column
        if sample_id_column == "auto":
            obs_names = set(adata.obs_names)
            best_col = None
            best_overlap = 0
            for col in meta_df.columns:
                col_values = set(meta_df[col].astype(str))
                overlap = len(obs_names & col_values)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_col = col
            if best_col is None or best_overlap == 0:
                raise ToolRefusal(
                    f"cannot match the sample sheet to '{modality_name}'",
                    "no column of the sheet holds the modality's sample names "
                    f"(first: {', '.join(map(str, adata.obs_names[:3]))}).",
                    "Call the tool again with the sample ID column named.",
                    valid_values=list(map(str, meta_df.columns)),
                )
            sample_id_column = best_col
            logger.info(
                f"Auto-detected sample ID column: '{sample_id_column}' "
                f"({best_overlap} matches)"
            )

        # Many unmatched samples, or a whole group of the sheet unmatched, means
        # the wrong ID column or ID spelling: refuse before obs changes.
        sheet_columns = list(map(str, meta_df.columns))
        if sample_id_column not in meta_df.columns:
            raise ToolRefusal(
                f"cannot match the sample sheet to '{modality_name}'",
                f"the sheet has no column '{sample_id_column}'.",
                "Check the sample ID column, then call the tool again.",
                valid_values=sheet_columns,
            )
        sheet_ids = meta_df[sample_id_column]
        missing = set(adata.obs_names) - set(sheet_ids)
        whole_groups = []
        if missing:
            row_unmatched = ~sheet_ids.isin(adata.obs_names)
            for col in meta_df.columns:
                if col == sample_id_column or meta_df[col].nunique() > len(meta_df) / 2:
                    continue
                by_level = row_unmatched.groupby(meta_df[col]).all()
                whole_groups += [f"{col}={level}" for level in by_level[by_level].index]
        if len(missing) > 0.2 * adata.n_obs or whole_groups:
            why = (
                f"{len(missing)} of {adata.n_obs} samples have no row in the sheet "
                f"(first: {', '.join(sorted(map(str, missing))[:3])})"
            )
            if whole_groups:
                why += f", and no sheet row of {', '.join(whole_groups[:3])} matches a sample"
            raise ToolRefusal(
                f"cannot match the sample sheet to '{modality_name}'",
                why + ".",
                "Check the sample ID column: its values must equal the modality's "
                f"sample names (first: {', '.join(map(str, adata.obs_names[:3]))}).",
                valid_values=sheet_columns,
            )

        # Left-join on sample IDs: the sheet's columns obs lacks
        cols_added, matched, unmatched = add_sample_columns(
            adata, meta_df, sample_id_column
        )

        # Store updated modality
        data_manager.store_modality(
            name=modality_name,
            adata=adata,
            parent_name=None,
            step_summary=f"Merged {len(cols_added)} metadata columns, {len(matched)}/{len(matched)+len(unmatched)} samples matched",
        )

        # Build IR
        ir = AnalysisStep(
            operation="merge_sample_metadata",
            tool_name="merge_sample_metadata",
            description=f"Merged external metadata from {metadata_file}",
            library="lobster",
            code_template=(
                "add_sample_columns(\n"
                "    adata,\n"
                "    read_sample_sheet({{ metadata_file | string | repr }}),\n"
                "    {{ sample_id_column | repr }},\n"
                ")"
            ),
            imports=[
                "from lobster.services.analysis.bulk_import import "
                "add_sample_columns, read_sample_sheet"
            ],
            parameters={
                # the path, never the sheet's content: it may hold clinical data
                "metadata_file": str(meta_path.resolve()),
                "sample_id_column": sample_id_column,
            },
            parameter_schema={},
            input_entities=["adata"],
            output_entities=["adata"],
        )

        # An export never overwrites the file this read.
        read_files = session_inputs.note_import(data_manager, meta_path)
        data_manager.log_tool_usage(
            tool_name="merge_sample_metadata",
            parameters={
                "modality_name": modality_name,
                "metadata_file": metadata_file,
                "sample_id_column": sample_id_column,
                "read_files": read_files,
            },
            description=f"Merged {len(cols_added)} metadata columns into {modality_name}",
            ir=ir,
            agent=agent_name,
        )

        response = (
            f"Successfully merged sample metadata into '{modality_name}'!\n\n"
            f"**Merge Details:**\n"
            f"- Sample ID column: {sample_id_column}\n"
            f"- Metadata columns added: {len(cols_added)}\n"
            f"- Samples matched: {len(matched)}\n"
            f"- Samples unmatched: {len(unmatched)}\n"
        )

        if cols_added:
            response += f"- New columns: {', '.join(sorted(cols_added))}\n"

        if unmatched:
            unmatched_list = sorted(unmatched)[:5]
            response += (
                f"\n**Unmatched samples** (first 5): {', '.join(unmatched_list)}\n"
            )

        response += (
            "\n**Next steps**: assess_bulk_sample_quality() to check for outliers."
        )
        return response


    # AQUADIF metadata
    merge_sample_metadata.metadata = {"categories": ["ANNOTATE"], "provenance": True}
    merge_sample_metadata.tags = ["ANNOTATE"]

    @tool
    def assess_bulk_sample_quality(
        modality_name: str,
        batch_key: Optional[str] = None,
    ) -> str:
        """
        Assess bulk sample quality via PCA outlier detection, sample correlation,
        and optional batch effect estimation.

        Args:
            modality_name: Name of the bulk modality to assess
            batch_key: Optional column in adata.obs for batch grouping (e.g., 'batch', 'plate')

        Returns:
            Quality report with outliers, correlation, batch R-squared, and recommendations
        """
        # Validate modality exists
        require_modality(data_manager, modality_name)

        adata = data_manager.get_modality(modality_name)

        # Call service
        result, stats, ir = bulk_preprocessing_service.assess_sample_quality(
            adata, batch_key=batch_key
        )

        # Store as quality-assessed modality
        new_name = f"{modality_name}_quality_assessed"
        data_manager.store_modality(
            name=new_name,
            adata=result,
            parent_name=modality_name,
            step_summary=f"Quality assessed: {stats['n_outliers']} outliers found",
        )

        # Log with IR
        data_manager.log_tool_usage(
            tool_name="assess_bulk_sample_quality",
            parameters={
                "modality_name": modality_name,
                "batch_key": batch_key,
            },
            description=f"Assessed bulk sample quality for {modality_name}",
            ir=ir,
            agent=agent_name,
        )

        # Format response
        n_outliers = stats["n_outliers"]
        outlier_names = stats["outlier_names"]
        median_corr = stats["median_correlation"]

        response = (
            f"Bulk sample quality assessment complete for '{modality_name}'!\n\n"
            f"**Quality Metrics:**\n"
            f"- Samples assessed: {stats['n_samples']}\n"
            f"- Outlier samples: {n_outliers}\n"
            f"- Median pairwise correlation: {median_corr:.3f}\n"
        )

        if outlier_names:
            response += (
                f"- Outlier names: {', '.join(str(o) for o in outlier_names)}\n"
            )

        if batch_key and "batch_r_squared" in stats:
            r_squared = ", ".join(
                f"{pc} {value:.3f}" for pc, value in stats["batch_r_squared"].items()
            )
            response += f"- Batch R-squared (PC1-3): {r_squared}\n"

        response += f"\n**New modality created**: '{new_name}'\n"

        # Recommendations
        if n_outliers > 0:
            response += (
                f"\n**Recommendation**: Consider removing {n_outliers} outlier sample(s) "
                "before downstream analysis."
            )
        if median_corr < 0.8:
            response += (
                "\n**Warning**: Low median correlation (<0.8) may indicate "
                "sample quality issues or strong biological variation."
            )

        response += "\n\n**Next steps**: filter_bulk_genes() to remove lowly-expressed genes."
        return response


    # AQUADIF metadata
    assess_bulk_sample_quality.metadata = {
        "categories": ["QUALITY"],
        "provenance": True,
    }
    assess_bulk_sample_quality.tags = ["QUALITY"]

    @tool
    def filter_bulk_genes(
        modality_name: str,
        min_counts: int = 10,
        min_samples: int = 3,
    ) -> str:
        """
        Filter lowly-expressed genes from bulk RNA-seq data.

        Removes genes that do not meet minimum expression thresholds across samples.
        Standard practice before normalization and differential expression.

        Args:
            modality_name: Name of the bulk modality to filter
            min_counts: Minimum total counts across all samples (default: 10)
            min_samples: Minimum number of samples with non-zero expression (default: 3)

        Returns:
            Summary of genes before/after filtering
        """
        # Validate modality exists
        require_modality(data_manager, modality_name)

        adata = data_manager.get_modality(modality_name)

        # Call service
        result, stats, ir = bulk_preprocessing_service.filter_genes(
            adata, min_counts=min_counts, min_samples=min_samples
        )

        # Store as filtered modality
        new_name = f"{modality_name}_filtered"
        data_manager.store_modality(
            name=new_name,
            adata=result,
            parent_name=modality_name,
            step_summary=f"Filtered genes: {stats['n_genes_before']} -> {stats['n_genes_after']}",
        )

        # Log with IR
        data_manager.log_tool_usage(
            tool_name="filter_bulk_genes",
            parameters={
                "modality_name": modality_name,
                "min_counts": min_counts,
                "min_samples": min_samples,
            },
            description=f"Filtered bulk genes: {stats['n_filtered']} removed",
            ir=ir,
            agent=agent_name,
        )

        genes_before = stats["n_genes_before"]
        genes_after = stats["n_genes_after"]
        genes_removed = stats["n_filtered"]

        return (
            f"Gene filtering complete for '{modality_name}'!\n\n"
            f"**Filtering Results:**\n"
            f"- Genes before: {genes_before:,}\n"
            f"- Genes after: {genes_after:,}\n"
            f"- Genes removed: {genes_removed:,} ({genes_removed/max(genes_before,1)*100:.1f}%)\n"
            f"- Filter criteria: min_counts={min_counts}, min_samples={min_samples}\n\n"
            f"**New modality created**: '{new_name}'\n\n"
            f"**Next steps**: normalize_bulk_counts() to normalize the filtered data."
        )


    # AQUADIF metadata
    filter_bulk_genes.metadata = {"categories": ["FILTER"], "provenance": True}
    filter_bulk_genes.tags = ["FILTER"]

    @tool
    def normalize_bulk_counts(
        modality_name: str,
        method: str = "deseq2",
    ) -> str:
        """
        Normalize bulk RNA-seq counts using DESeq2 size factors, VST, or CPM.

        Requires an unnormalized counts modality. The derived expression keeps counts in layers['counts'].
        Run integer-count DE on the pre-normalization counts modality, not this normalized result.

        Args:
            modality_name: Name of the bulk modality to normalize
            method: Normalization method ('deseq2', 'vst', or 'cpm').
                   - 'deseq2' (default): DESeq2 median-of-ratios size factors for derived expression.
                   - 'vst': Variance-stabilizing transformation. Best for visualization/clustering.
                   - 'cpm': Counts per million. Simple, good for comparisons.

        Returns:
            Summary of normalization (method used, key statistics)
        """
        # Validate modality exists
        require_modality(data_manager, modality_name)

        adata = data_manager.get_modality(modality_name)

        # Bulk normalization materializes dense arrays; compare those same values
        # rather than asking numpy to coerce a scipy sparse object.
        already_normalized = "normalization" in adata.uns
        if "counts" in adata.layers:
            values = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
            counts = adata.layers["counts"]
            counts = counts.toarray() if hasattr(counts, "toarray") else np.asarray(counts)
            already_normalized |= not np.equal(values, np.round(values)).all()
            already_normalized |= not np.allclose(values, counts)
        if already_normalized:
            raise ToolRefusal(
                f"cannot normalize '{modality_name}'",
                "normalization metadata is present, or X is fractional or differs "
                "from the saved raw counts in layers['counts'].",
                "normalise from layers['counts'] in a new call on the raw modality",
            )

        # Call service
        result, stats, ir = bulk_preprocessing_service.normalize_counts(
            adata, method=method
        )

        # Store as normalized modality
        new_name = f"{modality_name}_normalized"
        data_manager.store_modality(
            name=new_name,
            adata=result,
            parent_name=modality_name,
            step_summary=f"Normalized with {method}",
        )

        # Log with IR
        data_manager.log_tool_usage(
            tool_name="normalize_bulk_counts",
            parameters={
                "modality_name": modality_name,
                "method": method,
            },
            description=f"Normalized {modality_name} using {method}",
            ir=ir,
            agent=agent_name,
        )

        response = (
            f"Normalization complete for '{modality_name}'!\n\n"
            f"**Normalization Details:**\n"
            f"- Method: {method}\n"
        )

        if method == "deseq2" and "mean_size_factor" in stats:
            response += f"- Mean size factor: {stats['mean_size_factor']:.3f}\n"
            size_min, size_max = stats["size_factor_range"]
            response += f"- Size factor range: [{size_min:.3f}, {size_max:.3f}]\n"
        elif method == "vst":
            response += "- Variance-stabilized values stored in adata.X\n"
        elif method == "cpm":
            response += "- CPM values stored in adata.X\n"

        response += (
            f"\n**New modality created**: '{new_name}'\n\n"
            f"**Next steps**: detect_batch_effects() if multiple batches, "
            f"or prepare_bulk_for_de() to validate DE readiness."
        )
        return response


    # AQUADIF metadata
    normalize_bulk_counts.metadata = {"categories": ["PREPROCESS"], "provenance": True}
    normalize_bulk_counts.tags = ["PREPROCESS"]

    @tool
    def detect_batch_effects(
        modality_name: str,
        batch_key: str,
        condition_key: Optional[str] = None,
    ) -> str:
        """
        Detect batch effects by decomposing variance between batch and condition.

        Uses PCA + R-squared to quantify how much variance is explained by batch
        vs biological condition. Helps decide whether batch correction is needed.

        Args:
            modality_name: Name of the bulk modality to assess
            batch_key: Column in adata.obs containing batch labels (e.g., 'batch', 'plate')
            condition_key: Optional column for biological condition (e.g., 'treatment', 'group')

        Returns:
            Variance decomposition report and batch correction recommendation
        """
        # Validate modality exists
        require_modality(data_manager, modality_name)

        adata = data_manager.get_modality(modality_name)

        # Call service
        result, stats, ir = bulk_preprocessing_service.detect_batch_effects(
            adata, batch_key=batch_key, condition_key=condition_key
        )

        # Store as batch-assessed modality
        new_name = f"{modality_name}_batch_assessed"
        data_manager.store_modality(
            name=new_name,
            adata=result,
            parent_name=modality_name,
            step_summary=f"Batch effects assessed: {stats['recommendation']}",
        )

        # Log with IR
        data_manager.log_tool_usage(
            tool_name="detect_batch_effects",
            parameters={
                "modality_name": modality_name,
                "batch_key": batch_key,
                "condition_key": condition_key,
            },
            description=f"Detected batch effects in {modality_name}",
            ir=ir,
            agent=agent_name,
        )

        def per_pc(variance_by_pc):
            return ", ".join(
                f"{pc} {value:.3f}" for pc, value in variance_by_pc.items()
            )

        response = (
            f"Batch effect assessment complete for '{modality_name}'!\n\n"
            f"**Variance Decomposition (R-squared per principal component):**\n"
            f"- Batch variable: {batch_key}\n"
            f"- Batch: {per_pc(stats['batch_variance_pcs'])}\n"
        )

        if condition_key and "condition_variance_pcs" in stats:
            response += f"- Condition variable: {condition_key}\n"
            response += f"- Condition: {per_pc(stats['condition_variance_pcs'])}\n"

        response += f"\n**New modality created**: '{new_name}'\n"

        response += f"\n**Recommendation**: {stats['recommendation']}"

        return response


    # AQUADIF metadata
    detect_batch_effects.metadata = {"categories": ["QUALITY"], "provenance": True}
    detect_batch_effects.tags = ["QUALITY"]

    @tool
    def convert_gene_identifiers(
        modality_name: str,
        source_type: str = "auto",
        target_type: str = "symbol",
        species: str = "human",
    ) -> str:
        """
        Convert gene identifiers between Ensembl, Symbol, and Entrez formats using mygene.

        Auto-detects the source ID type from patterns:
        - ENSG*: Ensembl gene IDs
        - Numeric: Entrez gene IDs
        - Other: Gene symbols

        Creates a distinct converted modality and leaves the source unchanged.
        Duplicate targets sum validated count-valued X, named layers and aligned raw;
        logged/non-count collapse refuses. One-to-one mapping preserves numerical values.

        Args:
            modality_name: Name of the modality to convert
            source_type: Source ID type ('ensembl', 'entrez', 'symbol', 'auto')
            target_type: Target ID type ('symbol', 'ensembl', 'entrez')
            species: MyGene.info species name or taxonomy ID (default: 'human')

        Returns:
            Conversion summary and exact new modality name to use for downstream calls
        """
        if source_type not in ("auto", "ensembl", "entrez", "symbol"):
            raise ToolRefusal(
                f"cannot convert from source_type {source_type!r}",
                f"Unknown source_type {source_type!r}: use 'auto', 'ensembl', "
                "'entrez' or 'symbol'.",
                "Call the tool again with a supported source_type.",
                valid_values=["auto", "ensembl", "entrez", "symbol"],
            )
        if target_type not in ("symbol", "ensembl", "entrez"):
            raise ToolRefusal(
                f"cannot convert to target_type {target_type!r}",
                f"Unknown target_type {target_type!r}: use 'symbol', 'ensembl' or "
                "'entrez'.",
                "Call the tool again with a supported target_type.",
                valid_values=["symbol", "ensembl", "entrez"],
            )
        adata = require_modality(data_manager, modality_name)
        gene_ids = adata.var_names.tolist()

        # Auto-detect source type
        if source_type == "auto":
            sample = gene_ids[:20]
            ensembl_count = sum(1 for g in sample if str(g).startswith("ENSG"))
            numeric_count = sum(1 for g in sample if str(g).isdigit())
            if ensembl_count > len(sample) * 0.5:
                source_type = "ensembl"
            elif numeric_count > len(sample) * 0.5:
                source_type = "entrez"
            else:
                source_type = "symbol"
            logger.info(f"Auto-detected gene ID type: {source_type}")

        # Map types to mygene fields
        type_to_scope = {
            "ensembl": "ensembl.gene",
            "symbol": "symbol",
            "entrez": "entrezgene",
        }
        type_to_field = {
            "ensembl": "ensembl.gene",
            "symbol": "symbol",
            "entrez": "entrezgene",
        }

        scope = type_to_scope[source_type]
        field = type_to_field[target_type]

        # Lazy import mygene
        try:
            import mygene
        except ImportError as e:
            raise ToolRefusal(
                "cannot convert gene identifiers",
                "mygene, a required dependency of lobster-transcriptomics, is missing from this environment.",
                "Reinstall lobster-transcriptomics, or run pip install mygene, then call the tool again.",
            ) from e

        # Strip Ensembl version suffixes
        query_ids = gene_ids
        if source_type == "ensembl":
            query_ids = [g.split(".")[0] for g in gene_ids]

        # Query mygene
        mg = mygene.MyGeneInfo()
        results = mg.querymany(
            query_ids,
            scopes=scope,
            fields=field,
            species=species,
            returnall=True,
        )

        # Build mapping
        mapping = {}
        for hit in results.get("out", []):
            query = hit.get("query", "")
            if "notfound" in hit and hit["notfound"]:
                continue
            # Extract target field (handle nested fields like ensembl.gene)
            value = hit
            for part in field.split("."):
                if isinstance(value, dict):
                    value = value.get(part, None)
                elif isinstance(value, list) and value:
                    value = value[0]
                    if isinstance(value, dict):
                        value = value.get(part, None)
                else:
                    value = None
                    break
            if value:
                mapping[query] = str(value)

        frozen_mapping = {
            gene: mapping.get(query_ids[i] if source_type == "ensembl" else gene, gene)
            for i, gene in enumerate(gene_ids)
        }
        try:
            adata, conversion_stats = bulk_service._convert_gene_identifiers(
                adata, frozen_mapping, scopes=scope, fields=field, species=species
            )
        except BulkRNASeqError as e:
            raise ToolRefusal(
                "cannot convert gene identifiers",
                str(e),
                "Check source_type (ensembl, symbol or entrez). For a count-input error, use the original counts modality with aligned raw counts and no varm/varp annotations.",
                valid_values=["ensembl", "symbol", "entrez"],
            ) from e

        n_converted = sum(
            1
            for q, g in zip(query_ids, gene_ids)
            if mapping.get(q if source_type == "ensembl" else g)
        )
        n_unmapped = len(gene_ids) - n_converted
        unmapped_genes = [
            g
            for i, g in enumerate(gene_ids)
            if (query_ids[i] if source_type == "ensembl" else g) not in mapping
        ][:10]

        # Keep the input available for comparisons and downstream count analyses.
        base_name = f"{modality_name}_converted"
        result_name = data_manager.unloaded_name(base_name)
        suffix = 1
        # unloaded_name protects recorded files; also preserve unsaved loaded results.
        while result_name in data_manager.list_modalities():
            suffix += 1
            result_name = data_manager.unloaded_name(f"{base_name}_{suffix}")
        data_manager.store_modality(
            name=result_name,
            adata=adata,
            parent_name=modality_name,
            step_summary=f"Converted gene IDs: {source_type} -> {target_type}, {n_converted}/{len(gene_ids)} mapped",
        )

        # Build IR
        ir = AnalysisStep(
            operation="convert_gene_identifiers",
            tool_name="convert_gene_identifiers",
            description=f"Converted gene IDs from {source_type} to {target_type}",
            library="scipy",
            code_template=(
                "if adata.n_vars != {{ n_rows_before | repr }}:\n"
                "    raise ValueError('Gene-ID conversion needs the recorded input feature count.')\n"
                "adata, conversion_stats = BulkRNASeqService(results_dir=Path.cwd())._convert_gene_identifiers(\n"
                "    adata, {{ mapping | repr }}, scopes={{ scope | repr }}, "
                "fields={{ field | repr }}, species={{ species | repr }})"
            ),
            imports=[
                "from pathlib import Path",
                "from lobster.services.analysis.bulk_rnaseq_service import BulkRNASeqService",
            ],
            parameters={
                "source_type": source_type,
                "target_type": target_type,
                "mapping": frozen_mapping,
                **conversion_stats,
            },
            parameter_schema={},
            input_entities=["adata"],
            output_entities=["adata"],
        )

        data_manager.log_tool_usage(
            tool_name="convert_gene_identifiers",
            parameters={
                "modality_name": modality_name,
                "result_modality_name": result_name,
                "source_type": source_type,
                "target_type": target_type,
                **conversion_stats,
            },
            description=f"Converted gene IDs: {source_type} -> {target_type}",
            ir=ir,
            agent=agent_name,
        )

        response = (
            f"Gene ID conversion complete for '{modality_name}'!\n\n"
            f"**Conversion Details:**\n"
            f"- Source type: {source_type}\n"
            f"- Target type: {target_type}\n"
            f"- Species: {species}\n"
            f"- Genes converted: {n_converted:,}\n"
            f"- Genes unmapped: {n_unmapped:,}\n"
            f"- Original IDs saved in: adata.var['original_id']\n"
        )

        if conversion_stats["n_groups_collapsed"]:
            response += (
                f"- Collapsed groups: {conversion_stats['n_groups_collapsed']:,}; "
                f"features {conversion_stats['n_rows_before']:,} -> {conversion_stats['n_rows_after']:,}\n"
            )
        for key, label in (("dropped_var_columns", "var"), ("dropped_raw_var_columns", "raw.var")):
            if conversion_stats[key]:
                response += f"- Dropped conflicting {label} columns: {', '.join(conversion_stats[key])}\n"
        if unmapped_genes:
            response += (
                f"\n**Unmapped genes** (first 10): {', '.join(unmapped_genes)}\n"
            )

        response += f"\n**New modality created**: '{result_name}'\n"
        return response


    # AQUADIF metadata
    convert_gene_identifiers.metadata = {"categories": ["PREPROCESS"], "provenance": True}
    convert_gene_identifiers.tags = ["PREPROCESS"]

    @tool
    def prepare_bulk_for_de(
        modality_name: str,
        group_key: str,
        design_factors: Optional[List[str]] = None,
    ) -> str:
        """
        Validate that bulk data is ready for differential expression analysis before handoff.

        Performs readiness checks without modifying data:
        1. Raw counts exist (adata.layers['counts'] or integer-like X)
        2. Group key exists with at least 2 groups
        3. Minimum 2 samples per group (warns if <3)
        4. Design factors exist in obs (if specified)

        Args:
            modality_name: Name of the bulk modality to validate
            group_key: Column in adata.obs for group comparison (e.g., 'condition', 'treatment')
            design_factors: Optional list of additional design factor columns (e.g., ['batch', 'sex'])

        Returns:
            Validation report with pass/fail for each check and overall readiness
        """
        # Validate modality exists
        require_modality(data_manager, modality_name)

        adata = data_manager.get_modality(modality_name)
        checks = []
        all_pass = True
        warnings = []

        # Check 1: Raw counts exist
        has_counts_layer = "counts" in adata.layers
        if has_counts_layer:
            checks.append(("Raw counts (layers['counts'])", "PASS"))
        else:
            # Check if X has integer-like values
            X = adata.X
            if hasattr(X, "toarray"):
                X = X.toarray()
            sample = X.flatten()[:1000]
            is_integer_like = np.allclose(sample, np.round(sample), atol=0.01)
            if is_integer_like:
                checks.append(("Raw counts (integer-like X)", "PASS"))
            else:
                checks.append(("Raw counts", "FAIL - no raw counts found"))
                all_pass = False

        # Check 2: Group key exists with >= 2 groups
        if group_key in adata.obs.columns:
            groups = adata.obs[group_key].dropna().unique()
            n_groups = len(groups)
            if n_groups >= 2:
                checks.append(
                    (f"Group key '{group_key}' ({n_groups} groups)", "PASS")
                )
            else:
                checks.append(
                    (f"Group key '{group_key}'", f"FAIL - only {n_groups} group(s)")
                )
                all_pass = False
        else:
            checks.append(
                (f"Group key '{group_key}'", "FAIL - column not found in obs")
            )
            all_pass = False
            groups = []

        # Check 3: Minimum samples per group
        if group_key in adata.obs.columns and len(groups) >= 2:
            group_sizes = adata.obs[group_key].value_counts()
            min_size = group_sizes.min()
            if min_size >= 3:
                checks.append((f"Sample count per group (min={min_size})", "PASS"))
            elif min_size >= 2:
                checks.append((f"Sample count per group (min={min_size})", "WARN"))
                warnings.append(
                    f"Group '{group_sizes.idxmin()}' has only {min_size} samples. "
                    "DESeq2 recommends >= 3 for stable variance estimation."
                )
            else:
                checks.append(
                    (f"Sample count per group (min={min_size})", "FAIL - need >= 2")
                )
                all_pass = False

        # Check 4: Design factors exist
        if design_factors:
            missing_factors = [
                f for f in design_factors if f not in adata.obs.columns
            ]
            if not missing_factors:
                checks.append(
                    (f"Design factors ({', '.join(design_factors)})", "PASS")
                )
            else:
                checks.append(
                    (
                        "Design factors",
                        f"FAIL - missing: {', '.join(missing_factors)}",
                    )
                )
                all_pass = False

        if all_pass:
            formula = "~" + " + ".join(
                dict.fromkeys([group_key, *(design_factors or [])])
            )
            design_check = bulk_service.validate_experimental_design(adata.obs, formula)
            warnings.extend(design_check["warnings"])
            if not design_check["valid"]:
                checks.append(
                    ("Design matrix", "FAIL - " + "; ".join(design_check["errors"]))
                )
                all_pass = False
            else:
                checks.append(("Design matrix", "PASS"))

        # Build IR (validation only, no data modification)
        ir = AnalysisStep(
            operation="prepare_bulk_for_de",
            tool_name="prepare_bulk_for_de",
            description=f"Validated DE readiness: {'READY' if all_pass else 'NOT READY'}",
            library="lobster",
            code_template="# Validation step - no code generated",
            imports=[],
            parameters={
                "group_key": group_key,
                "design_factors": design_factors,
            },
            parameter_schema={},
        )

        data_manager.log_tool_usage(
            tool_name="prepare_bulk_for_de",
            parameters={
                "modality_name": modality_name,
                "group_key": group_key,
                "design_factors": design_factors,
            },
            description=f"DE readiness validation: {'READY' if all_pass else 'NOT READY'}",
            ir=ir,
            agent=agent_name,
        )

        # Format response
        status = "READY" if all_pass else "NOT READY"
        response = (
            f"DE Readiness Validation for '{modality_name}': **{status}**\n\n"
            f"**Validation Checks:**\n"
        )
        for check_name, result in checks:
            marker = (
                "[PASS]"
                if result == "PASS"
                else "[WARN]" if result == "WARN" else "[FAIL]"
            )
            response += f"  {marker} {check_name}: {result}\n"

        if warnings:
            response += "\n**Warnings:**\n"
            for w in warnings:
                response += f"  - {w}\n"

        if all_pass:
            response += (
                "\n**Data is ready for DE analysis.** "
                "INVOKE handoff_to_de_analysis_expert to proceed."
            )
        else:
            response += (
                "\n**Data is NOT ready for DE analysis.** "
                "Please fix the failing checks above before proceeding."
            )

        return response


    # AQUADIF metadata
    prepare_bulk_for_de.metadata = {"categories": ["QUALITY"], "provenance": True}
    prepare_bulk_for_de.tags = ["QUALITY"]

    # =========================================================================
    # COLLECT ALL TOOLS
    # =========================================================================

    # SC analysis tools
    sc_analysis_tools = [
        detect_doublets,
        integrate_batches,
        compute_trajectory,
    ]

    # Clustering tools (single-cell specific)
    clustering_tools = [
        cluster_cells,
        subcluster_cells,
        evaluate_clustering_quality,
        find_marker_genes,
    ]

    # Bulk RNA-seq tools
    bulk_tools = [
        import_bulk_counts,
        merge_sample_metadata,
        assess_bulk_sample_quality,
        filter_bulk_genes,
        normalize_bulk_counts,
        detect_batch_effects,
        convert_gene_identifiers,
        prepare_bulk_for_de,
    ]

    # Combine all direct tools
    direct_tools = shared_tools + clustering_tools + sc_analysis_tools + bulk_tools

    # The tool contract turns a refusal or a failure into the one error reply.
    tools = [apply_tool_contract(tool) for tool in direct_tools]

    # Create system prompt
    system_prompt = create_transcriptomics_expert_prompt()

    return build_expert(
        AGENT_CONFIG.name,
        data_manager,
        tools,
        system_prompt,
        agent_name=agent_name,
        delegation_tools=delegation_tools,
        state_schema=TranscriptomicsExpertState,
        callback_handler=callback_handler,
        workspace_path=workspace_path,
        provider_override=provider_override,
        model_override=model_override,
        inference_context=inference_context,
        model_factory=model_factory,
        code_tool_default=AGENT_CONFIG.code_tool_default,
    )
