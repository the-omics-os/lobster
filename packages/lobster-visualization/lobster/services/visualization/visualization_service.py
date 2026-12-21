"""
Visualization service for single-cell RNA-seq data.

This service provides comprehensive visualization methods for single-cell data analysis,
generating interactive and publication-quality plots using Plotly.
"""

from typing import Dict, List, Optional, Tuple, Union

from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.utils.cluster_keys import ClusterKeyError, resolve_cluster_key

import anndata
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from scipy.sparse import issparse

from lobster.figure_templates._style import (
    DIVERGING,
    GRID,
    HOUSE_COLORS,
    INK,
    KEY,
    NO_CALL,
    SEQUENTIAL,
    SEQUENTIAL_EXPRESSION,
    TICK,
    value_scale,
)
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


class VisualizationError(Exception):
    """Base exception for visualization operations."""

    pass


def _add_centroid_labels(fig: go.Figure) -> None:
    """Label each category of an embedding with 3 to 30 categories in place.

    One trace per category; the label sits at the median, not the mean, so a
    split cluster still gets its label inside its own points. Above 30, labels
    would cover the points.
    """
    traces = [trace for trace in fig.data if trace.x is not None and len(trace.x)]
    if not 3 <= len(traces) <= 30:
        return
    for trace in traces:
        xs = np.asarray(trace.x, dtype=float)
        ys = np.asarray(trace.y, dtype=float)
        finite = np.isfinite(xs) & np.isfinite(ys)
        if not finite.any():
            continue  # no finite position to put the label at
        fig.add_annotation(
            x=float(np.median(xs[finite])),
            y=float(np.median(ys[finite])),
            text=str(trace.name),
            showarrow=False,
            font=dict(color=INK, size=12),
            bgcolor="rgba(255,255,255,0.7)",
        )


#: Obs columns assess_data_quality writes; create_qc_plots draws these per metric.
QC_COLUMNS = (
    "n_genes",
    "n_counts",
    "gene_detection_rate",
    "log10_counts",
    "log10_genes",
    "percent_mito",
    "percent_ribo",
    "percent_hb",
)
#: A drawing above UMAP_DOWNSAMPLE_ABOVE cells keeps UMAP_DOWNSAMPLE_TARGET points.
UMAP_DOWNSAMPLE_ABOVE = 50000
UMAP_DOWNSAMPLE_TARGET = 20000
UMAP_DOWNSAMPLE_SEED = 0
#: Obs columns create_cluster_composition_plot reads as the sample when none is given.
SAMPLE_COLUMNS = ("batch", "sample", "patient", "Patient_ID")


def plot_step(
    tool_name: str,
    service_method: str,
    plot_kwargs: dict,
    description: str,
    replayable: bool = False,
) -> AnalysisStep:
    """Notebook drawing recipe; QC computations belong to their analysis step."""
    kwargs_template = "".join(
        f"    {name}={{{{ plot_kwargs[{name!r}] | repr }}}},\n" for name in plot_kwargs
    )
    return AnalysisStep(
        operation=f"lobster.visualization.{service_method}",
        tool_name=tool_name,
        description=description,
        library="plotly",
        code_template=(
            "from lobster.services.visualization.visualization_service import (\n"
            "    SingleCellVisualizationService,\n"
            ")\n\n"
            f"fig = SingleCellVisualizationService().{service_method}(\n"
            "    adata=adata,\n"
            f"{kwargs_template}"
            ")\n"
            "fig.show()"
        ),
        imports=[],
        parameters={"plot_kwargs": dict(plot_kwargs)},
        parameter_schema={},
        input_entities=["adata"],
        output_entities=["adata", "fig"] if replayable else ["fig"],
        replayable=replayable,
    )


def group_column(adata: anndata.AnnData, key: Optional[str], argument: str = "groupby") -> str:
    """The obs column to group or colour by.

    ``None`` resolves the cluster column (``leiden``/``louvain`` or a unique
    resolution-suffixed column). A column that is not in ``obs`` raises.
    """
    if key is None:
        try:
            return resolve_cluster_key(adata)
        except ClusterKeyError as e:
            raise VisualizationError(f"{argument}: {e}") from e
    if key in adata.obs.columns:
        return key
    raise VisualizationError(f"{argument}: '{key}' not found in obs columns")


def matrix_source(adata: anndata.AnnData, use_raw: Optional[bool]) -> Tuple[anndata.AnnData, str]:
    """The matrix expression is read from and its name (``raw`` or ``X``).

    ``None`` and ``True`` read ``.raw`` when the data has it; ``None`` falls back
    to ``X`` and says so, while an explicit ``True`` without ``.raw`` is an error.
    """
    if adata.raw is not None and (use_raw or use_raw is None):
        return adata.raw, "raw"
    if use_raw:
        raise VisualizationError(
            "use_raw=True but this data has no .raw; pass use_raw=False to read X"
        )
    return adata, "X"


def embedding_axes(adata: anndata.AnnData, basis: str) -> Tuple[str, str, str]:
    """Axis titles of a 2-D embedding; PCA axes carry the variance explained."""
    names = {"X_umap": "UMAP", "X_tsne": "t-SNE", "X_pca": "PC"}
    label = names.get(basis, basis)
    if basis == "X_pca" and "pca" in adata.uns:
        ratio = adata.uns["pca"].get("variance_ratio")
        if ratio is not None and len(ratio) >= 2:
            return (
                f"PC1 ({ratio[0] * 100:.1f}%)",
                f"PC2 ({ratio[1] * 100:.1f}%)",
                "PCA",
            )
    return f"{label} 1", f"{label} 2", label


def _is_categorical(color_data: "pd.Series") -> bool:
    return (
        pd.api.types.is_categorical_dtype(color_data)
        or pd.api.types.is_object_dtype(color_data)
        or pd.api.types.is_bool_dtype(color_data)
        or color_data.nunique() < 50
    )


class SingleCellVisualizationService:
    """
    Professional visualization service for single-cell RNA-seq data.

    This class provides comprehensive visualization methods including
    UMAP, PCA, violin plots, feature plots, dot plots, heatmaps, and QC plots.
    All plots are interactive using Plotly for publication-quality figures.
    """

    def __init__(self, config=None, **kwargs):
        """
        Initialize the visualization service.

        Args:
            config: Optional configuration dict (ignored, for backward compatibility)
            **kwargs: Additional arguments (ignored, for backward compatibility)
        """
        logger.debug("Initializing SingleCellVisualizationService")

        # Categories take the house colours in order (Plotly cycles above 14).
        # Other colour scales and backgrounds come from the omics_os template.
        self.cluster_colors = HOUSE_COLORS

        # Default plot settings
        self.default_width = 800
        self.default_height = 600
        self.default_marker_size = 3
        self.default_opacity = 0.8

        # Gene expression: grey at zero, then the house sequential scale
        self.expression_colorscale = SEQUENTIAL_EXPRESSION

        logger.debug("SingleCellVisualizationService initialized successfully")

    def create_umap_plot(
        self,
        adata: anndata.AnnData,
        color_by: str = "leiden",
        point_size: Optional[int] = None,
        title: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        show_legend: bool = True,
        alpha: float = 0.8,
        basis: str = "X_umap",
    ) -> go.Figure:
        """
        Create an interactive plot of a 2-D embedding (UMAP by default).

        Args:
            adata: AnnData object with the embedding in obsm
            color_by: Column in adata.obs to color by (default: 'leiden')
            basis: obsm key of a 2-D embedding: X_umap, X_tsne or X_pca
            point_size: Size of points (default: auto-scaled)
            title: Plot title
            width: Plot width
            height: Plot height
            show_legend: Whether to show legend
            alpha: Point transparency (0-1)

        Returns:
            go.Figure: Interactive UMAP plot

        Raises:
            VisualizationError: If UMAP coordinates not found
        """
        try:
            if basis not in adata.obsm:
                raise VisualizationError(
                    f"UMAP coordinates not found: basis '{basis}' is not in "
                    f"obsm. Stored embeddings: {sorted(adata.obsm.keys())}"
                )
            x_label, y_label, label = embedding_axes(adata, basis)
            umap_coords = adata.obsm[basis]

            # Auto-scale point size based on number of cells
            if point_size is None:
                n_cells = adata.n_obs
                if n_cells < 1000:
                    point_size = 8
                elif n_cells < 10000:
                    point_size = 5
                elif n_cells < 50000:
                    point_size = 3
                else:
                    point_size = 2

            # Prepare color data
            if color_by in adata.obs.columns:
                color_data = adata.obs[color_by]
                # Check if categorical or continuous
                is_categorical = _is_categorical(color_data)
            elif color_by in adata.var_names:
                # Color by gene expression
                gene_idx = adata.var_names.get_loc(color_by)
                if issparse(adata.X):
                    color_data = adata.X[:, gene_idx].toarray().flatten()
                else:
                    color_data = adata.X[:, gene_idx]
                is_categorical = False
                title = title or f"{label} - {color_by} Expression"
            else:
                raise VisualizationError(
                    f"color_by '{color_by}' not found in obs columns or gene names"
                )

            # Track mapping from visualization indices to original adata indices
            # (identity if no downsampling, remapped if downsampled)
            idx_map = np.arange(adata.n_obs)

            # PERFORMANCE FIX: Downsample for visualization if dataset is very large
            # Reduces file sizes (257 MB → ~25 MB) and improves browser rendering
            # Uses stratified sampling to preserve cluster proportions (scientifically valid)
            original_n_obs = adata.n_obs
            downsample_threshold = UMAP_DOWNSAMPLE_ABOVE
            target_n_points = UMAP_DOWNSAMPLE_TARGET

            if adata.n_obs > downsample_threshold:
                logger.debug(
                    f"Downsampling {adata.n_obs:,} cells to {target_n_points:,} for visualization "
                    f"(improves performance, preserves structure)"
                )

                # Seeded so the same data always yields the same figure (an
                # exported notebook must redraw what the tool showed).
                rng = np.random.default_rng(UMAP_DOWNSAMPLE_SEED)

                # Stratified sampling by color_by variable (preserves cluster proportions)
                if is_categorical and isinstance(color_data, pd.Series):
                    # Calculate cells per category
                    category_counts = color_data.value_counts()
                    n_categories = len(category_counts)
                    cells_per_category = target_n_points // n_categories

                    # Sample from each category proportionally
                    sampled_indices = []
                    for category in category_counts.index:
                        category_mask = color_data == category
                        category_indices = np.where(category_mask)[0]

                        # Sample proportionally (min 100 cells per category if available)
                        n_to_sample = min(
                            cells_per_category,
                            len(category_indices),
                            max(
                                100,
                                int(
                                    len(category_indices)
                                    * target_n_points
                                    / adata.n_obs
                                ),
                            ),
                        )
                        if len(category_indices) > n_to_sample:
                            sampled_cat = rng.choice(
                                category_indices, size=n_to_sample, replace=False
                            )
                        else:
                            sampled_cat = category_indices
                        sampled_indices.extend(sampled_cat.tolist())

                    sampled_indices = np.array(sampled_indices)
                else:
                    # Random sampling for continuous variables
                    sampled_indices = rng.choice(
                        adata.n_obs, size=target_n_points, replace=False
                    )

                # Create downsampled view (important: use indices to maintain alignment)
                adata = adata[sampled_indices, :].copy()
                umap_coords = adata.obsm[basis]
                color_data = (
                    adata.obs[color_by]
                    if color_by in adata.obs
                    else color_data[sampled_indices]
                )

                logger.debug(
                    f"Downsampled from {original_n_obs:,} to {adata.n_obs:,} cells "
                    f"({adata.n_obs / original_n_obs * 100:.1f}% of original)"
                )
                # Update index mapping: local vis index → original adata index
                idx_map = sampled_indices

            # Create the plot
            if is_categorical:
                # Categorical coloring. Colour and symbol map the same column, so
                # px cycles the template's symbols in step with the colours and
                # keeps one legend entry per category.
                fig = px.scatter(
                    pd.DataFrame(
                        {
                            "x": umap_coords[:, 0],
                            "y": umap_coords[:, 1],
                            "color": np.asarray(color_data.astype(str)),
                        }
                    ),
                    x="x",
                    y="y",
                    color="color",
                    symbol="color",
                    title=title or f"{label} colored by {color_by}",
                    labels={"x": x_label, "y": y_label, "color": color_by},
                    width=width or self.default_width,
                    height=height or self.default_height,
                    color_discrete_sequence=self.cluster_colors,
                )
            else:
                # Continuous coloring: grey-start scale (visible on white), or
                # diverging around 0 when the values are signed.
                scale, limit = value_scale(
                    color_data, unsigned=self.expression_colorscale
                )
                signed = (
                    dict(range_color=[-limit, limit], color_continuous_midpoint=0)
                    if limit
                    else {}
                )
                fig = px.scatter(
                    x=umap_coords[:, 0],
                    y=umap_coords[:, 1],
                    color=color_data,
                    title=title or f"{label} colored by {color_by}",
                    labels={"x": x_label, "y": y_label, "color": color_by},
                    width=width or self.default_width,
                    height=height or self.default_height,
                    color_continuous_scale=scale,
                    **signed,
                )

            # Update traces
            fig.update_traces(
                marker=dict(size=point_size, opacity=alpha),
                hovertemplate=f"{label}1: %{{x:.2f}}<br>{label}2: %{{y:.2f}}<br>Cell: %{{customdata[1]}}<extra></extra>",
            )

            # Embed global AnnData indices as customdata for accurate selection mapping.
            # customdata[i] = [global_obs_index, cell_barcode]
            # For multi-trace categorical plots, px.scatter groups points by trace;
            # we must assign the correct global indices per trace.
            if is_categorical:
                color_str = color_data.astype(str)
                for trace in fig.data:
                    trace_name = trace.name
                    mask = color_str == trace_name
                    if hasattr(mask, "values"):
                        mask = mask.values
                    local_indices = np.where(mask)[0]
                    # Validate that matched count equals trace point count
                    trace_len = len(trace.x) if trace.x is not None else 0
                    if len(local_indices) != trace_len:
                        logger.warning(
                            f"Trace '{trace_name}' has {trace_len} points but mask matched "
                            f"{len(local_indices)} — customdata may be misaligned"
                        )
                    global_indices = idx_map[local_indices]
                    trace.customdata = list(
                        zip(
                            global_indices.tolist(),
                            adata.obs_names[local_indices].tolist(),
                        )
                    )
            else:
                fig.data[0].customdata = list(
                    zip(
                        idx_map.tolist(),
                        adata.obs_names.tolist(),
                    )
                )

            # Update layout
            fig.update_layout(
                showlegend=show_legend,
                legend=(
                    dict(
                        orientation="v",
                        yanchor="top",
                        y=0.99,
                        xanchor="left",
                        x=1.01,
                        itemsizing="constant",  # FIX ISSUE 1: Ensure legend markers are readable size
                    )
                    if show_legend
                    else None
                ),
                hovermode="closest",
            )
            if is_categorical:
                _add_centroid_labels(fig)

            # FIX ISSUE 1: Increase legend marker size for categorical plots (e.g., sample_id)
            if show_legend and is_categorical:
                fig.update_traces(
                    marker=dict(size=point_size, opacity=alpha),
                    selector=dict(mode="markers"),
                )
                # Override legend marker size to make it more visible
                for trace in fig.data:
                    if hasattr(trace, "marker"):
                        trace.marker.size = point_size  # Keep data point size
                fig.update_layout(
                    legend=dict(
                        orientation="v",
                        yanchor="top",
                        y=0.99,
                        xanchor="left",
                        x=1.01,
                        itemsizing="constant",
                        tracegroupgap=5,
                        itemwidth=30,
                    )
                )

            return fig

        except Exception as e:
            logger.error(f"Error creating UMAP plot: {e}")
            raise VisualizationError(f"Failed to create UMAP plot: {str(e)}")

    def create_pca_plot(
        self,
        adata: anndata.AnnData,
        color_by: str = "leiden",
        components: Tuple[int, int] = (0, 1),
        point_size: Optional[int] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Create an interactive PCA plot.

        Args:
            adata: AnnData object with PCA results
            color_by: Column in adata.obs to color by
            components: Which PC components to plot (0-indexed)
            point_size: Size of points
            title: Plot title

        Returns:
            go.Figure: Interactive PCA plot
        """
        try:
            if "X_pca" not in adata.obsm:
                raise VisualizationError("PCA coordinates not found. Run PCA first.")

            pca_coords = adata.obsm["X_pca"]
            pc1, pc2 = components

            # Get variance explained if available
            var_explained = ""
            if "pca" in adata.uns and "variance_ratio" in adata.uns["pca"]:
                var_ratio = adata.uns["pca"]["variance_ratio"]
                var_explained = (
                    f" ({var_ratio[pc1] * 100:.1f}% / {var_ratio[pc2] * 100:.1f}% var)"
                )

            # Prepare color data
            if color_by in adata.obs.columns:
                color_data = adata.obs[color_by].astype(str)
            else:
                color_data = pd.Series(["All"] * adata.n_obs, index=adata.obs_names)

            # Create plot (colour and symbol map the same column: see UMAP)
            fig = px.scatter(
                pd.DataFrame(
                    {
                        "x": pca_coords[:, pc1],
                        "y": pca_coords[:, pc2],
                        "color": color_data.to_numpy(),
                    }
                ),
                x="x",
                y="y",
                color="color",
                symbol="color",
                title=title or f"PCA Plot - PC{pc1 + 1} vs PC{pc2 + 1}{var_explained}",
                labels={
                    "x": f"PC{pc1 + 1}{var_explained.split('/')[0] if var_explained else ''}",
                    "y": f"PC{pc2 + 1}{var_explained.split('/')[1] if var_explained else ''}",
                    "color": color_by,
                },
                width=self.default_width,
                height=self.default_height,
                color_discrete_sequence=self.cluster_colors,
            )

            # Update marker size
            if point_size is None:
                point_size = 5 if adata.n_obs < 5000 else 3

            fig.update_traces(marker=dict(size=point_size, opacity=0.8))

            # Embed global AnnData indices as customdata for selection mapping
            if len(fig.data) > 1:
                # Multi-trace (categorical): assign correct indices per trace
                for trace in fig.data:
                    trace_name = trace.name
                    mask = color_data == trace_name
                    if hasattr(mask, "values"):
                        mask = mask.values
                    local_indices = np.where(mask)[0]
                    trace_len = len(trace.x) if trace.x is not None else 0
                    if len(local_indices) != trace_len:
                        logger.warning(
                            f"PCA trace '{trace_name}' has {trace_len} points but mask "
                            f"matched {len(local_indices)} — customdata may be misaligned"
                        )
                    trace.customdata = list(
                        zip(
                            local_indices.tolist(),
                            adata.obs_names[local_indices].tolist(),
                        )
                    )
            else:
                # Single trace: indices are sequential
                fig.data[0].customdata = list(
                    zip(
                        np.arange(adata.n_obs).tolist(),
                        adata.obs_names.tolist(),
                    )
                )
            _add_centroid_labels(fig)

            return fig

        except Exception as e:
            logger.error(f"Error creating PCA plot: {e}")
            raise VisualizationError(f"Failed to create PCA plot: {str(e)}")

    def create_elbow_plot(
        self, adata: anndata.AnnData, n_pcs: int = 50, title: Optional[str] = None
    ) -> go.Figure:
        """
        Create an elbow plot for PCA variance explained.

        Args:
            adata: AnnData object with PCA results
            n_pcs: Number of PCs to show
            title: Plot title

        Returns:
            go.Figure: Elbow plot
        """
        try:
            if "pca" not in adata.uns or "variance_ratio" not in adata.uns["pca"]:
                raise VisualizationError("PCA variance information not found")

            var_ratio = adata.uns["pca"]["variance_ratio"][:n_pcs]
            cumsum_var = np.cumsum(var_ratio)

            # Create figure with secondary y-axis
            fig = make_subplots(specs=[[{"secondary_y": True}]])

            # Add variance explained per PC
            fig.add_trace(
                go.Scatter(
                    x=list(range(1, len(var_ratio) + 1)),
                    y=var_ratio * 100,
                    mode="lines+markers",
                    name="Individual variance",
                    marker=dict(size=6),
                    line=dict(width=2),
                ),
                secondary_y=False,
            )

            # Add cumulative variance
            fig.add_trace(
                go.Scatter(
                    x=list(range(1, len(cumsum_var) + 1)),
                    y=cumsum_var * 100,
                    mode="lines+markers",
                    name="Cumulative variance",
                    marker=dict(size=6),
                    line=dict(width=2),  # the cycle gives it dot; dash is for green
                ),
                secondary_y=True,
            )

            # Update layout
            fig.update_xaxes(title_text="Principal Component")
            fig.update_yaxes(title_text="Variance Explained (%)", secondary_y=False)
            fig.update_yaxes(title_text="Cumulative Variance (%)", secondary_y=True)

            fig.update_layout(
                title=title or "PCA Elbow Plot - Variance Explained",
                width=self.default_width,
                height=self.default_height,
                hovermode="x unified",
            )

            return fig

        except Exception as e:
            logger.error(f"Error creating elbow plot: {e}")
            raise VisualizationError(f"Failed to create elbow plot: {str(e)}")

    def create_violin_plot(
        self,
        adata: anndata.AnnData,
        genes: Union[str, List[str]],
        groupby: str = "leiden",
        use_raw: Optional[bool] = None,
        log_scale: bool = False,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Create violin plots for gene expression across groups.

        Args:
            adata: AnnData object
            genes: Gene or list of genes to plot
            groupby: Column in adata.obs to group by
            use_raw: Whether to use raw data
            log_scale: Whether to use log scale
            title: Plot title

        Returns:
            go.Figure: Violin plot
        """
        try:
            # Ensure genes is a list
            if isinstance(genes, str):
                genes = [genes]

            # Validate genes exist
            data_source, _ = matrix_source(adata, use_raw)
            missing_genes = [g for g in genes if g not in data_source.var_names]
            if missing_genes:
                raise VisualizationError(f"Genes not found: {missing_genes}")

            groupby = group_column(adata, groupby)

            # Create subplots for multiple genes
            n_genes = len(genes)
            fig = make_subplots(
                rows=1, cols=n_genes, subplot_titles=genes, horizontal_spacing=0.1
            )

            # Get groups
            groups = adata.obs[groupby].astype(str).unique()
            groups = sorted(groups, key=lambda x: int(x) if x.isdigit() else x)

            # Process each gene
            for gene_idx, gene in enumerate(genes):
                # Extract expression data
                gene_loc = data_source.var_names.get_loc(gene)
                if issparse(data_source.X):
                    expr_data = data_source.X[:, gene_loc].toarray().flatten()
                else:
                    expr_data = data_source.X[:, gene_loc]

                # Create violin for each group; a group keeps its colour in
                # every gene panel, matching the legend
                for group_idx, group in enumerate(groups):
                    mask = adata.obs[groupby].astype(str) == group
                    group_expr = expr_data[mask]

                    # Apply log transformation if requested
                    if log_scale:
                        group_expr = np.log1p(group_expr)

                    fig.add_trace(
                        go.Violin(
                            y=group_expr,
                            name=f"{groupby} {group}",
                            x=[group] * len(group_expr),
                            marker_color=self.cluster_colors[
                                group_idx % len(self.cluster_colors)
                            ],
                            box_visible=True,
                            meanline_visible=True,
                            showlegend=(gene_idx == 0),
                            scalemode="width",
                            width=0.7,
                        ),
                        row=1,
                        col=gene_idx + 1,
                    )

            # Update layout
            y_title = "Expression (log)" if log_scale else "Expression"
            fig.update_yaxes(title_text=y_title, row=1, col=1)
            fig.update_xaxes(title_text=groupby)

            fig.update_layout(
                title=title or f"Violin Plot - {', '.join(genes)}",
                width=max(800, 400 * n_genes),
                height=600,
                violinmode="group",
            )

            return fig

        except Exception as e:
            logger.error(f"Error creating violin plot: {e}")
            raise VisualizationError(f"Failed to create violin plot: {str(e)}")

    def create_feature_plot(
        self,
        adata: anndata.AnnData,
        genes: Union[str, List[str]],
        use_raw: Optional[bool] = None,
        ncols: int = 2,
        point_size: Optional[int] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> go.Figure:
        """
        Create feature plots showing gene expression on UMAP.

        Args:
            adata: AnnData object with UMAP coordinates
            genes: Gene or list of genes to plot
            use_raw: Whether to use raw data
            ncols: Number of columns in subplot grid
            point_size: Size of points
            vmin: Minimum value for color scale
            vmax: Maximum value for color scale

        Returns:
            go.Figure: Feature plot
        """
        try:
            if "X_umap" not in adata.obsm:
                raise VisualizationError("UMAP coordinates not found")

            # Ensure genes is a list
            if isinstance(genes, str):
                genes = [genes]

            # Validate genes
            data_source, _ = matrix_source(adata, use_raw)
            missing_genes = [g for g in genes if g not in data_source.var_names]
            if missing_genes:
                raise VisualizationError(f"Genes not found: {missing_genes}")

            # Calculate subplot layout
            n_genes = len(genes)
            nrows = (n_genes + ncols - 1) // ncols

            # Create subplots
            fig = make_subplots(
                rows=nrows,
                cols=ncols,
                subplot_titles=genes,
                horizontal_spacing=0.08,
                vertical_spacing=0.12,
            )

            # Auto-scale point size
            if point_size is None:
                point_size = 3 if adata.n_obs < 10000 else 2

            umap_coords = adata.obsm["X_umap"]

            # Process each gene
            for idx, gene in enumerate(genes):
                row = idx // ncols + 1
                col = idx % ncols + 1

                # Extract expression data
                gene_loc = data_source.var_names.get_loc(gene)
                if issparse(data_source.X):
                    expr_data = data_source.X[:, gene_loc].toarray().flatten()
                else:
                    expr_data = data_source.X[:, gene_loc]

                # Apply vmin/vmax if specified
                if vmin is not None:
                    expr_data = np.maximum(expr_data, vmin)
                if vmax is not None:
                    expr_data = np.minimum(expr_data, vmax)

                # Scaled expression is signed: diverging around 0
                scale, limit = value_scale(
                    expr_data, unsigned=self.expression_colorscale
                )
                given = [abs(v) for v in (vmin, vmax) if v is not None]
                if limit:  # white stays at 0, also with a user range
                    # Data is clipped to vmin/vmax first; a free side keeps its extent
                    high = max([limit, *given])
                    low = -high
                else:
                    low = vmin if vmin is not None else expr_data.min()
                    high = vmax if vmax is not None else expr_data.max()

                # Create scatter plot
                scatter = go.Scatter(
                    x=umap_coords[:, 0],
                    y=umap_coords[:, 1],
                    mode="markers",
                    marker=dict(
                        size=point_size,
                        # Panels are one gene each, not series: no symbol cycle
                        symbol="circle",
                        color=expr_data,
                        colorscale=scale,
                        showscale=(idx == 0),  # Show colorbar only for first plot
                        colorbar=dict(
                            title="Expression",
                            x=1.15 if ncols == 1 else 1.05,
                            outlinewidth=0,
                        ),
                        cmin=low,
                        cmax=high,
                    ),
                    customdata=list(
                        zip(
                            np.arange(adata.n_obs).tolist(),
                            adata.obs_names.tolist(),
                        )
                    ),
                    text=[
                        f"Cell: {cell}<br>Expression: {expr:.2f}"
                        for cell, expr in zip(adata.obs_names, expr_data)
                    ],
                    hovertemplate="%{text}<extra></extra>",
                    showlegend=False,
                )

                fig.add_trace(scatter, row=row, col=col)

            # Update axes
            for i in range(1, n_genes + 1):
                row = (i - 1) // ncols + 1
                col = (i - 1) % ncols + 1
                fig.update_xaxes(title_text="UMAP 1", row=row, col=col)
                fig.update_yaxes(title_text="UMAP 2", row=row, col=col)

            # Update layout
            fig.update_layout(
                title="Feature Plot - Gene Expression",
                width=400 * min(ncols, n_genes),
                height=400 * nrows,
                showlegend=False,
            )

            return fig

        except Exception as e:
            logger.error(f"Error creating feature plot: {e}")
            raise VisualizationError(f"Failed to create feature plot: {str(e)}")

    def create_dot_plot(
        self,
        adata: anndata.AnnData,
        genes: List[str],
        groupby: str = "leiden",
        use_raw: Optional[bool] = None,
        standard_scale: str = "var",
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Create a dot plot for marker gene expression.

        Args:
            adata: AnnData object
            genes: List of genes to plot
            groupby: Column in adata.obs to group by
            use_raw: Whether to use raw data
            standard_scale: How to scale ('var', 'group', or None)
            title: Plot title

        Returns:
            go.Figure: Dot plot
        """
        try:
            # Validate inputs
            data_source, _ = matrix_source(adata, use_raw)
            missing_genes = [g for g in genes if g not in data_source.var_names]
            if missing_genes:
                raise VisualizationError(f"Genes not found: {missing_genes}")

            groupby = group_column(adata, groupby)

            # Get groups
            groups = adata.obs[groupby].astype(str).unique()
            groups = sorted(groups, key=lambda x: int(x) if x.isdigit() else x)

            # Calculate statistics for each gene-group combination
            mean_expr = []
            pct_expr = []

            for gene in genes:
                gene_means = []
                gene_pcts = []

                # Get gene expression
                gene_loc = data_source.var_names.get_loc(gene)
                if issparse(data_source.X):
                    expr_data = data_source.X[:, gene_loc].toarray().flatten()
                else:
                    expr_data = data_source.X[:, gene_loc]

                for group in groups:
                    mask = adata.obs[groupby].astype(str) == group
                    group_expr = expr_data[mask]

                    # Calculate mean expression
                    gene_means.append(np.mean(group_expr))

                    # Calculate percentage of cells expressing
                    gene_pcts.append(np.sum(group_expr > 0) / len(group_expr) * 100)

                mean_expr.append(gene_means)
                pct_expr.append(gene_pcts)

            mean_expr = np.array(mean_expr)
            pct_expr = np.array(pct_expr)

            # Standard scaling if requested
            if standard_scale == "var":
                # Scale across all groups for each gene
                for i in range(len(genes)):
                    mean_expr[i] = (mean_expr[i] - mean_expr[i].mean()) / (
                        mean_expr[i].std() + 1e-8
                    )
            elif standard_scale == "group":
                # Scale across all genes for each group
                for j in range(len(groups)):
                    mean_expr[:, j] = (mean_expr[:, j] - mean_expr[:, j].mean()) / (
                        mean_expr[:, j].std() + 1e-8
                    )

            # Create dot plot
            fig = go.Figure()

            # BUGFIX (2024-12): Collect all dots into arrays for single trace (enables continuous color gradient)
            # OLD: Created 1 trace per dot (1600+) → categorical colors
            # NEW: 1 trace with arrays → continuous gradient
            x_coords = []
            y_coords = []
            sizes = []
            colors = []
            hover_texts = []

            # Collect data for all gene-group combinations
            for i, gene in enumerate(genes):
                for j, group in enumerate(groups):
                    x_coords.append(j)
                    y_coords.append(i)
                    # Size based on percentage expressing
                    sizes.append(pct_expr[i, j] / 100 * 30)  # Scale to max size of 30
                    # Color based on mean expression
                    colors.append(mean_expr[i, j])
                    hover_texts.append(
                        f"Gene: {gene}<br>Group: {group}<br>"
                        f"Mean Expr: {mean_expr[i, j]:.2f}<br>"
                        f"% Expressing: {pct_expr[i, j]:.1f}%"
                    )

            # Scaled means are signed z-scores: diverging around 0, symmetric range
            scale, limit = value_scale(colors, unsigned=self.expression_colorscale)
            if limit:
                color_range = dict(colorscale=scale, cmid=0, cmin=-limit, cmax=limit)
            else:
                color_range = dict(
                    colorscale=scale,
                    cmin=np.min(colors) if len(colors) > 0 else 0,
                    cmax=np.max(colors) if len(colors) > 0 else 1,
                )

            # Add single trace with all dots (enables continuous color mapping)
            fig.add_trace(
                go.Scatter(
                    x=x_coords,
                    y=y_coords,
                    mode="markers",
                    marker=dict(
                        size=sizes,  # Array of sizes
                        symbol="circle",
                        color=colors,  # Array of colors → continuous gradient!
                        showscale=True,
                        colorbar=dict(
                            title="Mean<br>Expression", x=1.15, outlinewidth=0
                        ),
                        line=dict(width=0.5, color=INK),
                        **color_range,
                    ),
                    text=hover_texts,
                    hovertemplate="%{text}<extra></extra>",
                    showlegend=False,
                )
            )

            # Add size legend
            for size_pct in [25, 50, 75, 100]:
                fig.add_trace(
                    go.Scatter(
                        x=[len(groups) + 0.5],
                        y=[len(genes) - 4 + size_pct / 25],
                        mode="markers",
                        marker=dict(
                            size=size_pct / 100 * 30,
                            symbol="circle",
                            color=NO_CALL,
                            line=dict(width=0.5, color=INK),
                        ),
                        text=f"{size_pct}%",
                        showlegend=False,
                    )
                )

            # Update layout
            fig.update_layout(
                title=title or f"Dot Plot - {groupby}",
                xaxis=dict(
                    tickmode="array",
                    tickvals=list(range(len(groups))),
                    ticktext=groups,
                    title=groupby,
                ),
                yaxis=dict(
                    tickmode="array",
                    tickvals=list(range(len(genes))),
                    ticktext=genes,
                    title="Genes",
                ),
                width=max(600, 50 * len(groups)),
                height=max(400, 30 * len(genes)),
                hovermode="closest",
            )

            return fig

        except Exception as e:
            logger.error(f"Error creating dot plot: {e}")
            raise VisualizationError(f"Failed to create dot plot: {str(e)}")

    def create_heatmap(
        self,
        adata: anndata.AnnData,
        genes: Optional[List[str]] = None,
        groupby: str = "leiden",
        use_raw: Optional[bool] = None,
        n_top_genes: int = 5,
        standard_scale: bool = True,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Create a heatmap of gene expression.

        Args:
            adata: AnnData object
            genes: List of genes (if None, use top marker genes)
            groupby: Column to group by
            use_raw: Whether to use raw data
            n_top_genes: Number of top genes per group if genes not specified
            standard_scale: Whether to z-score normalize
            title: Plot title

        Returns:
            go.Figure: Heatmap
        """
        try:
            # Get genes if not specified
            if genes is None:
                if "rank_genes_groups" not in adata.uns:
                    raise VisualizationError(
                        "No marker genes found. Run rank_genes_groups first or specify genes."
                    )

                # Get top genes from each group
                genes = []
                for group in adata.obs[group_column(adata, groupby)].astype(str).unique():
                    group_genes = adata.uns["rank_genes_groups"]["names"][group][
                        :n_top_genes
                    ]
                    genes.extend(group_genes)
                genes = list(
                    dict.fromkeys(genes)
                )  # Remove duplicates while preserving order

            groupby = group_column(adata, groupby)

            # Validate genes
            data_source, _ = matrix_source(adata, use_raw)
            missing_genes = [g for g in genes if g not in data_source.var_names]
            if missing_genes:
                logger.warning(f"Genes not found: {missing_genes}")
                genes = [g for g in genes if g in data_source.var_names]

            if not genes:
                raise VisualizationError("No valid genes to plot")

            # Extract expression matrix
            gene_indices = [data_source.var_names.get_loc(g) for g in genes]
            if issparse(data_source.X):
                expr_matrix = data_source.X[:, gene_indices].toarray()
            else:
                expr_matrix = data_source.X[:, gene_indices]

            # Group by clusters
            groups = adata.obs[groupby].astype(str).unique()
            groups = sorted(groups, key=lambda x: int(x) if x.isdigit() else x)

            # Calculate mean expression per group
            group_means = []
            for group in groups:
                mask = adata.obs[groupby].astype(str) == group
                group_expr = expr_matrix[mask, :].mean(axis=0)
                group_means.append(group_expr)

            group_means = np.array(group_means).T  # Genes x Groups

            # Standard scale if requested
            if standard_scale:
                # Z-score normalize each gene across groups
                for i in range(group_means.shape[0]):
                    mean_val = group_means[i].mean()
                    std_val = group_means[i].std()
                    if std_val > 0:
                        group_means[i] = (group_means[i] - mean_val) / std_val

            # z-scores are signed: diverging around 0 with a symmetric range
            scale, limit = value_scale(group_means, unsigned=self.expression_colorscale)
            color_range = dict(colorscale=scale)
            if limit:
                color_range.update(zmid=0, zmin=-limit, zmax=limit)

            # Create heatmap
            fig = go.Figure(
                data=go.Heatmap(
                    z=group_means,
                    x=groups,
                    y=genes,
                    **color_range,
                    colorbar=dict(
                        title=(
                            "Expression<br>(z-score)"
                            if standard_scale
                            else "Expression"
                        ),
                        outlinewidth=0,
                    ),
                    hovertemplate="Gene: %{y}<br>Group: %{x}<br>Expression: %{z:.2f}<extra></extra>",
                )
            )

            # Update layout
            fig.update_layout(
                title=title or f"Gene Expression Heatmap - {groupby}",
                xaxis=dict(title=groupby, tickmode="linear"),
                yaxis=dict(title="Genes", tickmode="linear"),
                width=max(600, 40 * len(groups)),
                height=max(400, 20 * len(genes)),
            )

            return fig

        except Exception as e:
            logger.error(f"Error creating heatmap: {e}")
            raise VisualizationError(f"Failed to create heatmap: {str(e)}")

    def create_qc_plots(
        self,
        adata: anndata.AnnData,
        title: Optional[str] = None,
        metrics: Optional[List[str]] = None,
    ) -> go.Figure:
        """
        Create comprehensive, publication-quality QC plots for single-cell transcriptomics data.

        With ``metrics``, draw one distribution panel per named metric instead of
        the full 16-panel figure; a metric is one of ``QC_COLUMNS``.

        This method generates a sophisticated multi-panel figure with all essential QC metrics
        for single-cell RNA-seq analysis, including advanced visualizations and statistical summaries.

        Args:
            adata: AnnData object with single-cell data
            title: Optional overall title for the QC plots

        Returns:
            go.Figure: Professional multi-panel QC figure
        """
        try:
            # QC is computed by assess_data_quality, not by drawing a figure.
            required = {
                "n_genes",
                "n_counts",
                "gene_detection_rate",
                "log10_counts",
                "log10_genes",
                "percent_mito",
                "percent_ribo",
                "percent_hb",
            }
            missing = sorted(required.difference(adata.obs.columns))
            if missing:
                raise VisualizationError(
                    "Run assess_data_quality before drawing QC; missing metrics: "
                    + ", ".join(missing)
                )

            if metrics is not None:
                unknown = [m for m in metrics if m not in required]
                if unknown:
                    raise VisualizationError(
                        f"Unknown QC metrics: {unknown}. Known metrics: "
                        f"{[c for c in QC_COLUMNS if c in adata.obs.columns]}"
                    )
                if not metrics:
                    raise VisualizationError("No QC metrics given")
                return self._qc_metric_panels(adata, metrics, title)

            # Calculate doublet scores if available
            has_doublet = "doublet_score" in adata.obs.columns

            # Detect batch column
            batch_cols = [
                "batch",
                "sample",
                "patient",
                "Patient_ID",
                "donor",
                "replicate",
            ]
            batch_col = None
            for col in batch_cols:
                if col in adata.obs.columns:
                    batch_col = col
                    break

            # Create sophisticated subplot layout
            # Using a 4x4 grid for comprehensive visualization
            fig = make_subplots(
                rows=4,
                cols=4,
                subplot_titles=[
                    "A. Transcriptional Complexity",  # Main scatter
                    "B. Mitochondrial QC",  # Mito vs counts
                    "C. Ribosomal Content",  # Ribo vs counts
                    "D. nUMI Distribution",  # Violin + box
                    "E. nGene Distribution",  # Violin + box
                    "F. MT% Distribution",  # Violin + box
                    "G. Library Saturation",  # Complexity curve
                    "H. Cell Quality Categories",  # Pie chart
                    "I. Gene Detection Rate",  # Histogram
                    "J. Sample Composition" if batch_col else "J. Top Genes",
                    "K. Correlation Matrix",  # QC metrics correlation
                    "L. Statistical Summary",  # Table
                    "M. Doublet Detection" if has_doublet else "M. Ribo% Distribution",
                    "N. QC Thresholds",  # Threshold visualization
                    "O. Cell Filtering Impact",  # Before/after
                    (
                        "P. Batch Effects" if batch_col else ""
                    ),  # FIX ISSUE 4: Remove subtitle for gauge (it has its own title)
                ],
                specs=[
                    [
                        {"type": "scatter"},
                        {"type": "scatter"},
                        {"type": "scatter"},
                        {"type": "violin"},
                    ],
                    [
                        {"type": "violin"},
                        {"type": "violin"},
                        {"type": "scatter"},
                        {"type": "pie"},
                    ],
                    [
                        {"type": "histogram"},
                        {"type": "bar"},
                        {"type": "heatmap"},
                        {"type": "table"},
                    ],
                    [
                        {"type": "scatter" if has_doublet else "histogram"},
                        {"type": "scatter"},
                        {"type": "bar"},
                        {"type": "scatter" if batch_col else "indicator"},
                    ],
                ],
                horizontal_spacing=0.12,
                vertical_spacing=0.12,
                column_widths=[0.25, 0.25, 0.25, 0.25],
                row_heights=[0.25, 0.25, 0.25, 0.25],
            )

            # House colour roles; threshold lines take dashed Ink from the template.
            # Markers use the grey-start scale so the lowest values stay visible.
            color_quality = SEQUENTIAL_EXPRESSION
            color_mito = SEQUENTIAL_EXPRESSION
            color_discrete = HOUSE_COLORS
            kept_color = HOUSE_COLORS[2]

            # Calculate QC thresholds using MAD-based approach
            def calculate_outlier_thresholds(values, nmads=3):
                median = np.median(values)
                mad = np.median(np.abs(values - median))
                lower = median - nmads * mad
                upper = median + nmads * mad
                return lower, upper

            genes_lower, genes_upper = calculate_outlier_thresholds(
                adata.obs["n_genes"]
            )
            mito_lower, mito_upper = calculate_outlier_thresholds(
                adata.obs["percent_mito"]
            )

            # A. Main complexity scatter (row 1, col 1)
            fig.add_trace(
                go.Scattergl(
                    x=adata.obs["n_counts"],
                    y=adata.obs["n_genes"],
                    mode="markers",
                    marker=dict(
                        size=3,
                        color=adata.obs["percent_mito"],
                        colorscale=color_mito,
                        showscale=False,
                        cmin=0,
                        cmax=np.percentile(adata.obs["percent_mito"], 95),
                        opacity=0.6,
                    ),
                    text=[
                        f"Cell: {cell}<br>UMIs: {umi:,}<br>Genes: {gene:,}<br>MT%: {mito:.1f}%"
                        for cell, umi, gene, mito in zip(
                            (
                                adata.obs_names[:1000]
                                if len(adata.obs_names) > 1000
                                else adata.obs_names
                            ),
                            (
                                adata.obs["n_counts"][:1000]
                                if len(adata.obs["n_counts"]) > 1000
                                else adata.obs["n_counts"]
                            ),
                            (
                                adata.obs["n_genes"][:1000]
                                if len(adata.obs["n_genes"]) > 1000
                                else adata.obs["n_genes"]
                            ),
                            (
                                adata.obs["percent_mito"][:1000]
                                if len(adata.obs["percent_mito"]) > 1000
                                else adata.obs["percent_mito"]
                            ),
                        )
                    ],
                    hovertemplate="%{text}<extra></extra>",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

            # Add threshold lines
            fig.add_hline(
                y=genes_lower,
                line_dash="dash",
                opacity=0.5,
                row=1,
                col=1,
            )
            fig.add_hline(
                y=genes_upper,
                line_dash="dash",
                opacity=0.5,
                row=1,
                col=1,
            )

            # B. Mitochondrial QC (row 1, col 2)
            fig.add_trace(
                go.Scattergl(
                    x=adata.obs["n_counts"],
                    y=adata.obs["percent_mito"],
                    mode="markers",
                    marker=dict(
                        size=3,
                        color=adata.obs["n_genes"],
                        colorscale=color_quality,
                        showscale=False,
                        opacity=0.6,
                    ),
                    showlegend=False,
                ),
                row=1,
                col=2,
            )

            # Add threshold line
            fig.add_hline(
                y=mito_upper,
                line_dash="dash",
                opacity=0.5,
                row=1,
                col=2,
            )

            # C. Ribosomal content (row 1, col 3)
            fig.add_trace(
                go.Scattergl(
                    x=adata.obs["n_counts"],
                    y=adata.obs["percent_ribo"],
                    mode="markers",
                    marker=dict(
                        size=3,
                        color=adata.obs["percent_mito"],
                        colorscale=color_mito,
                        showscale=False,
                        opacity=0.6,
                    ),
                    showlegend=False,
                ),
                row=1,
                col=3,
            )

            # D-F. Distribution plots with violin + box (rows 1-2, col 4 and row 2, cols 1-2)
            for idx, (metric, metric_name, row_pos, col_pos, color) in enumerate(
                [
                    ("n_counts", "nUMIs", 1, 4, color_discrete[0]),
                    ("n_genes", "nGenes", 2, 1, color_discrete[1]),
                    ("percent_mito", "MT%", 2, 2, color_discrete[2]),
                ]
            ):
                # Add violin plot
                fig.add_trace(
                    go.Violin(
                        y=adata.obs[metric],
                        name=metric_name,
                        box_visible=True,
                        meanline_visible=True,
                        fillcolor=color,
                        opacity=0.6,
                        showlegend=False,
                        side="positive",
                        points="outliers",
                    ),
                    row=row_pos,
                    col=col_pos,
                )

            # G. Library saturation curve (row 2, col 3)
            # Sample cells for performance
            n_sample = min(1000, adata.n_obs)
            # Seeded so the figure is reproducible from the same data.
            sample_idx = np.random.default_rng(0).choice(
                adata.n_obs, n_sample, replace=False
            )

            saturation_x = adata.obs["n_counts"].iloc[sample_idx]
            saturation_y = adata.obs["gene_detection_rate"].iloc[sample_idx]

            fig.add_trace(
                go.Scattergl(
                    x=saturation_x,
                    y=saturation_y,
                    mode="markers",
                    marker=dict(size=2, color=color_discrete[0], opacity=0.5),
                    showlegend=False,
                ),
                row=2,
                col=3,
            )

            # H. Cell quality categories pie chart (row 2, col 4)
            n_high_quality = np.sum(
                (adata.obs["n_genes"] >= genes_lower)
                & (adata.obs["n_genes"] <= genes_upper)
                & (adata.obs["percent_mito"] <= mito_upper)
            )
            n_low_genes = np.sum(adata.obs["n_genes"] < genes_lower)
            n_high_mito = np.sum(adata.obs["percent_mito"] > mito_upper)
            n_other = adata.n_obs - n_high_quality - n_low_genes - n_high_mito

            fig.add_trace(
                go.Pie(
                    labels=["High Quality", "Low Genes", "High MT%", "Other"],
                    values=[n_high_quality, n_low_genes, n_high_mito, n_other],
                    hole=0.3,
                    marker=dict(colors=[kept_color, KEY, HOUSE_COLORS[3], NO_CALL]),
                    textinfo="label+percent",
                    showlegend=False,
                ),
                row=2,
                col=4,
            )

            # I. Gene detection rate histogram (row 3, col 1)
            fig.add_trace(
                go.Histogram(
                    x=adata.obs["gene_detection_rate"],
                    nbinsx=50,
                    marker_color=color_discrete[0],
                    opacity=0.7,
                    showlegend=False,
                ),
                row=3,
                col=1,
            )

            # J. Sample composition or top genes (row 3, col 2)
            if batch_col:
                sample_counts = adata.obs[batch_col].value_counts().head(10)
                fig.add_trace(
                    go.Bar(
                        x=sample_counts.index.astype(str),
                        y=sample_counts.values,
                        marker_color=color_discrete[0],
                        showlegend=False,
                        text=sample_counts.values,
                        textposition="outside",
                    ),
                    row=3,
                    col=2,
                )
            else:
                # Show top expressed genes
                if issparse(adata.X):
                    gene_counts = np.array(adata.X.sum(axis=0)).flatten()
                else:
                    gene_counts = adata.X.sum(axis=0)
                top_genes_idx = np.argsort(gene_counts)[-10:][::-1]
                top_genes = adata.var_names[top_genes_idx]
                top_counts = gene_counts[top_genes_idx]

                fig.add_trace(
                    go.Bar(
                        x=top_genes[:10],
                        y=top_counts[:10],
                        marker_color=color_discrete[0],
                        showlegend=False,
                    ),
                    row=3,
                    col=2,
                )

            # K. Correlation heatmap of QC metrics (row 3, col 3)
            qc_metrics = [
                "n_counts",
                "n_genes",
                "percent_mito",
                "percent_ribo",
                "gene_detection_rate",
            ]
            corr_data = adata.obs[qc_metrics].corr()

            fig.add_trace(
                go.Heatmap(
                    z=corr_data.values,
                    x=[m.replace("_", " ").replace("percent", "%") for m in qc_metrics],
                    y=[m.replace("_", " ").replace("percent", "%") for m in qc_metrics],
                    colorscale=DIVERGING,
                    zmid=0,
                    zmin=-1,
                    zmax=1,
                    showscale=False,
                    text=np.round(corr_data.values, 2),
                    texttemplate="%{text}",
                    textfont={"size": 10},
                    showlegend=False,
                ),
                row=3,
                col=3,
            )

            # L. Statistical summary table (row 3, col 4)
            summary_stats = pd.DataFrame(
                {
                    "Metric": [
                        "Cells",
                        "Genes",
                        "Mean UMIs",
                        "Mean Genes",
                        "Mean MT%",
                        "Mean Ribo%",
                    ],
                    "Value": [
                        f"{adata.n_obs:,}",
                        f"{adata.n_vars:,}",
                        f"{adata.obs['n_counts'].mean():.0f}",
                        f"{adata.obs['n_genes'].mean():.0f}",
                        f"{adata.obs['percent_mito'].mean():.1f}%",
                        f"{adata.obs['percent_ribo'].mean():.1f}%",
                    ],
                }
            )

            fig.add_trace(
                go.Table(
                    cells=dict(
                        values=[summary_stats["Metric"], summary_stats["Value"]],
                        align="left",
                        font=dict(size=11),
                        height=25,
                        fill_color=[GRID, "#FFFFFF"],
                    )
                ),
                row=3,
                col=4,
            )

            # M. Doublet detection or Ribo distribution (row 4, col 1)
            if has_doublet:
                fig.add_trace(
                    go.Scattergl(
                        x=adata.obs["n_counts"],
                        y=adata.obs["doublet_score"],
                        mode="markers",
                        marker=dict(
                            size=3,
                            color=adata.obs["doublet_score"],
                            colorscale=SEQUENTIAL_EXPRESSION,
                            showscale=False,
                            opacity=0.6,
                        ),
                        showlegend=False,
                    ),
                    row=4,
                    col=1,
                )
            else:
                fig.add_trace(
                    go.Histogram(
                        x=adata.obs["percent_ribo"],
                        nbinsx=50,
                        marker_color=color_discrete[0],
                        opacity=0.7,
                        showlegend=False,
                    ),
                    row=4,
                    col=1,
                )

            # N. QC thresholds visualization (row 4, col 2)
            # Create a 2D density plot showing QC thresholds
            fig.add_trace(
                go.Histogram2d(
                    x=adata.obs["n_genes"],
                    y=adata.obs["percent_mito"],
                    colorscale=SEQUENTIAL,
                    showscale=False,
                    opacity=0.8,
                ),
                row=4,
                col=2,
            )

            # Add threshold rectangles
            fig.add_shape(
                type="rect",
                x0=genes_lower,
                x1=genes_upper,
                y0=0,
                y1=mito_upper,
                line=dict(color=kept_color, width=2, dash="solid"),
                fillcolor=kept_color,
                opacity=0.1,
                row=4,
                col=2,
            )

            # O. Cell filtering impact (row 4, col 3)
            filtering_data = pd.DataFrame(
                {"Stage": ["Raw", "After QC"], "Cells": [adata.n_obs, n_high_quality]}
            )

            fig.add_trace(
                go.Bar(
                    x=filtering_data["Stage"],
                    y=filtering_data["Cells"],
                    marker_color=[NO_CALL, kept_color],
                    text=filtering_data["Cells"],
                    textposition="outside",
                    showlegend=False,
                ),
                row=4,
                col=3,
            )

            # P. Batch effects or overall quality indicator (row 4, col 4)
            if batch_col:
                # Show batch variation in key metrics
                batch_data = (
                    adata.obs.groupby(batch_col)
                    .agg(
                        {"n_counts": "mean", "n_genes": "mean", "percent_mito": "mean"}
                    )
                    .reset_index()
                )

                # Normalize for visualization
                for col in ["n_counts", "n_genes", "percent_mito"]:
                    batch_data[col] = (
                        batch_data[col] - batch_data[col].mean()
                    ) / batch_data[col].std()

                fig.add_trace(
                    go.Scattergl(
                        x=batch_data[batch_col].astype(str),
                        y=batch_data["n_counts"],
                        mode="lines+markers",
                        name="nUMIs",
                        marker=dict(size=8, color=color_discrete[0]),
                        line=dict(color=color_discrete[0]),
                        showlegend=False,
                    ),
                    row=4,
                    col=4,
                )
            else:
                # Overall quality indicator
                quality_score = (n_high_quality / adata.n_obs) * 100
                fig.add_trace(
                    go.Indicator(
                        mode="gauge+number+delta",
                        value=quality_score,
                        title={"text": "Overall Quality"},
                        delta={"reference": 80},
                        gauge={
                            "axis": {"range": [None, 100]},
                            "bar": {
                                "color": kept_color
                                if quality_score > 70
                                else HOUSE_COLORS[3]
                            },
                            "steps": [
                                {"range": [0, 50], "color": NO_CALL},
                                {"range": [50, 80], "color": HOUSE_COLORS[13]},
                            ],
                            "threshold": {
                                "line": {"color": KEY, "width": 4},
                                "thickness": 0.75,
                                "value": 90,
                            },
                        },
                    ),
                    row=4,
                    col=4,
                )

            # Calculate data-driven axis ranges
            counts_min, counts_max = (
                adata.obs["n_counts"].min(),
                adata.obs["n_counts"].max(),
            )
            genes_min, genes_max = (
                adata.obs["n_genes"].min(),
                adata.obs["n_genes"].max(),
            )
            mito_min, mito_max = (
                adata.obs["percent_mito"].min(),
                adata.obs["percent_mito"].max(),
            )
            ribo_min, ribo_max = (
                adata.obs["percent_ribo"].min(),
                adata.obs["percent_ribo"].max(),
            )

            # Add small padding to ranges
            counts_padding = (counts_max - counts_min) * 0.05
            genes_padding = (genes_max - genes_min) * 0.05
            mito_padding = max((mito_max - mito_min) * 0.05, 1)
            ribo_padding = max((ribo_max - ribo_min) * 0.05, 1)

            # Update all axes labels with data-driven ranges
            # Row 1
            fig.update_xaxes(
                title_text="nUMIs",
                row=1,
                col=1,
                type="log",
                range=[
                    np.log10(max(1, counts_min - counts_padding)),
                    np.log10(counts_max + counts_padding),
                ],
            )
            fig.update_yaxes(
                title_text="nGenes",
                row=1,
                col=1,
                type="log",
                range=[
                    np.log10(max(1, genes_min - genes_padding)),
                    np.log10(genes_max + genes_padding),
                ],
            )
            fig.update_xaxes(
                title_text="nUMIs",
                row=1,
                col=2,
                type="log",
                range=[
                    np.log10(max(1, counts_min - counts_padding)),
                    np.log10(counts_max + counts_padding),
                ],
            )
            fig.update_yaxes(
                title_text="MT%",
                row=1,
                col=2,
                range=[max(0, mito_min - mito_padding), mito_max + mito_padding],
            )
            fig.update_xaxes(
                title_text="nUMIs",
                row=1,
                col=3,
                type="log",
                range=[
                    np.log10(max(1, counts_min - counts_padding)),
                    np.log10(counts_max + counts_padding),
                ],
            )
            fig.update_yaxes(
                title_text="Ribo%",
                row=1,
                col=3,
                range=[max(0, ribo_min - ribo_padding), ribo_max + ribo_padding],
            )
            fig.update_yaxes(
                title_text="nUMIs",
                row=1,
                col=4,
                range=[counts_min - counts_padding, counts_max + counts_padding],
            )

            # Row 2
            fig.update_yaxes(
                title_text="nGenes",
                row=2,
                col=1,
                range=[genes_min - genes_padding, genes_max + genes_padding],
            )
            fig.update_yaxes(
                title_text="MT%",
                row=2,
                col=2,
                range=[max(0, mito_min - mito_padding), mito_max + mito_padding],
            )
            fig.update_xaxes(
                title_text="nUMIs",
                row=2,
                col=3,
                type="log",
                range=[
                    np.log10(max(1, counts_min - counts_padding)),
                    np.log10(counts_max + counts_padding),
                ],
            )
            fig.update_yaxes(
                title_text="Gene Detection %", row=2, col=3, range=[0, 100]
            )

            # Row 3
            fig.update_xaxes(title_text="Gene Detection %", row=3, col=1)
            fig.update_yaxes(title_text="Frequency", row=3, col=1)
            if batch_col:
                fig.update_xaxes(title_text=batch_col, row=3, col=2, tickangle=45)
                fig.update_yaxes(title_text="Cell Count", row=3, col=2)
            else:
                fig.update_xaxes(title_text="Gene", row=3, col=2, tickangle=45)
                fig.update_yaxes(title_text="Total UMIs", row=3, col=2, type="log")

            # Row 4
            if has_doublet:
                doublet_min, doublet_max = (
                    adata.obs["doublet_score"].min(),
                    adata.obs["doublet_score"].max(),
                )
                doublet_padding = (doublet_max - doublet_min) * 0.05
                fig.update_xaxes(
                    title_text="nUMIs",
                    row=4,
                    col=1,
                    type="log",
                    range=[
                        np.log10(max(1, counts_min - counts_padding)),
                        np.log10(counts_max + counts_padding),
                    ],
                )
                fig.update_yaxes(
                    title_text="Doublet Score",
                    row=4,
                    col=1,
                    range=[
                        max(0, doublet_min - doublet_padding),
                        doublet_max + doublet_padding,
                    ],
                )
            else:
                fig.update_xaxes(
                    title_text="Ribo%",
                    row=4,
                    col=1,
                    range=[max(0, ribo_min - ribo_padding), ribo_max + ribo_padding],
                )
                fig.update_yaxes(title_text="Frequency", row=4, col=1)
            fig.update_xaxes(
                title_text="nGenes",
                row=4,
                col=2,
                range=[genes_min - genes_padding, genes_max + genes_padding],
            )
            fig.update_yaxes(
                title_text="MT%",
                row=4,
                col=2,
                range=[max(0, mito_min - mito_padding), mito_max + mito_padding],
            )
            fig.update_xaxes(title_text="Stage", row=4, col=3)
            fig.update_yaxes(
                title_text="Cell Count",
                row=4,
                col=3,
                range=[0, max(adata.n_obs, n_high_quality) * 1.1],
            )
            if batch_col:
                fig.update_xaxes(title_text=batch_col, row=4, col=4, tickangle=45)
                fig.update_yaxes(title_text="Normalized Metrics", row=4, col=4)

            # Update overall layout with better dimensions for web display
            fig.update_layout(
                title={
                    "text": title
                    or "Comprehensive Single-Cell RNA-seq Quality Control Report",
                    "font": {"size": 24},  # FIX ISSUE 3: Increased from 18 to 24
                    "x": 0.5,
                    "xanchor": "center",
                },
                width=1400,
                height=1200,
                showlegend=False,
                font=dict(size=9),
                margin=dict(
                    l=50, r=50, t=80, b=100
                ),  # FIX ISSUE 2: Increased bottom margin from 60 to 100
            )

            # Add annotation with dataset info
            dataset_info = (
                f"Dataset: {adata.n_obs:,} cells × {adata.n_vars:,} genes | "
                f"High Quality Cells: {n_high_quality:,} ({n_high_quality / adata.n_obs * 100:.1f}%) | "
                f"Mean MT%: {adata.obs['percent_mito'].mean():.1f}% | "
                f"Mean UMIs/cell: {adata.obs['n_counts'].mean():.0f}"
            )

            fig.add_annotation(
                text=dataset_info,
                xref="paper",
                yref="paper",
                x=0.5,
                y=-0.02,
                xanchor="center",
                showarrow=False,
                font=dict(size=11, color=TICK),
            )

            # Each panel is one series: no symbol or dash cycle across panels
            fig.update_traces(
                marker_symbol="circle",
                line_dash="solid",
                selector=dict(type="scattergl"),
            )

            logger.debug(f"Created comprehensive QC plot with {adata.n_obs:,} cells")
            return fig

        except Exception as e:
            logger.error(f"Error creating QC plots: {e}")
            raise VisualizationError(f"Failed to create QC plots: {str(e)}")

    def _qc_metric_panels(
        self, adata: anndata.AnnData, metrics: List[str], title: Optional[str]
    ) -> go.Figure:
        """One violin panel per stored QC metric."""
        fig = make_subplots(
            rows=1,
            cols=len(metrics),
            subplot_titles=list(metrics),
            horizontal_spacing=0.1,
        )
        for index, metric in enumerate(metrics):
            values = np.asarray(adata.obs[metric], dtype=float)
            fig.add_trace(
                go.Violin(y=values, name=metric, box_visible=True, meanline_visible=True),
                row=1,
                col=index + 1,
            )
            fig.update_yaxes(title_text=metric, row=1, col=index + 1)
        fig.update_layout(
            title=title or "QC Plots",
            width=max(400, 400 * len(metrics)),
            height=500,
            showlegend=False,
        )
        return fig

    def create_cluster_composition_plot(
        self,
        adata: anndata.AnnData,
        cluster_col: str = "leiden",
        sample_col: Optional[str] = None,
        normalize: bool = True,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Create a stacked bar plot showing cluster composition.

        Args:
            adata: AnnData object
            cluster_col: Column with cluster assignments
            sample_col: Column with sample/batch info (auto-detect if None)
            normalize: Whether to normalize to percentages
            title: Plot title

        Returns:
            go.Figure: Stacked bar plot
        """
        try:
            cluster_col = group_column(adata, cluster_col, "cluster_col")

            # Auto-detect sample column if not specified
            if sample_col is None:
                for col in SAMPLE_COLUMNS:
                    if col in adata.obs.columns:
                        sample_col = col
                        break

            if sample_col is None:
                # If no sample column, just show cluster sizes
                cluster_counts = adata.obs[cluster_col].value_counts()

                fig = go.Figure(
                    data=[
                        go.Bar(
                            x=cluster_counts.index.astype(str),
                            y=cluster_counts.values,
                            marker_color=HOUSE_COLORS[0],
                            text=cluster_counts.values,
                            textposition="outside",
                        )
                    ]
                )

                fig.update_layout(
                    title=title or f"Cluster Sizes - {cluster_col}",
                    xaxis_title=cluster_col,
                    yaxis_title="Number of Cells",
                    width=800,
                    height=500,
                )

            else:
                # Create composition matrix
                composition = pd.crosstab(
                    adata.obs[sample_col],
                    adata.obs[cluster_col],
                    normalize="index" if normalize else False,
                )

                if normalize:
                    composition = composition * 100

                # Create stacked bar plot: house colours in order, cycled above 14,
                # and each segment labelled directly with its value.
                fig = go.Figure()

                for idx, cluster in enumerate(composition.columns):
                    fig.add_trace(
                        go.Bar(
                            name=f"Cluster {cluster}",
                            x=composition.index,
                            y=composition[cluster],
                            marker_color=HOUSE_COLORS[idx % len(HOUSE_COLORS)],
                            texttemplate="%{y:.0f}%" if normalize else "%{y}",
                            textposition="inside",
                            insidetextanchor="middle",
                        )
                    )

                fig.update_layout(
                    title=title or f"Cluster Composition by {sample_col}",
                    xaxis_title=sample_col,
                    yaxis_title="Percentage" if normalize else "Number of Cells",
                    barmode="stack",
                    # Segments too thin for their label hide it instead of overflowing
                    uniformtext=dict(minsize=9, mode="hide"),
                    width=max(800, 50 * len(composition.index)),
                    height=600,
                    legend=dict(
                        orientation="v", yanchor="top", y=0.99, xanchor="left", x=1.01
                    ),
                )

            return fig

        except Exception as e:
            logger.error(f"Error creating cluster composition plot: {e}")
            raise VisualizationError(
                f"Failed to create cluster composition plot: {str(e)}"
            )

    def save_all_plots(
        self, plots: Dict[str, go.Figure], output_dir: str, format: str = "both"
    ) -> List[str]:
        """
        Save multiple plots to files.

        Args:
            plots: Dictionary of plot_name: figure pairs
            output_dir: Directory to save plots
            format: 'html', 'png', or 'both'

        Returns:
            List[str]: Paths to saved files
        """
        from pathlib import Path

        saved_files = []
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        for name, fig in plots.items():
            try:
                if format in ["html", "both"]:
                    html_path = output_path / f"{name}.html"
                    pio.write_html(fig, html_path)
                    saved_files.append(str(html_path))
                    logger.debug(f"Saved HTML: {html_path}")

                if format in ["png", "both"]:
                    png_path = output_path / f"{name}.png"
                    pio.write_image(fig, png_path, width=3200, height=2400, scale=2)
                    saved_files.append(str(png_path))
                    logger.debug(f"Saved PNG: {png_path}")

            except Exception as e:
                logger.error(f"Failed to save plot '{name}': {e}")

        return saved_files

    def extract_plotly_color_palette(self, fig: go.Figure) -> Dict[str, str]:
        """
        Extract cluster colors from Plotly figure for Rich terminal sync.

        Args:
            fig: Plotly figure with colored clusters

        Returns:
            Dict mapping cluster IDs to hex color codes
        """
        try:
            color_palette = {}

            # Extract colors from scatter plot traces
            for trace in fig.data:
                if hasattr(trace, "marker") and hasattr(trace.marker, "color"):
                    # Handle discrete colors (categorical data)
                    if hasattr(trace, "name") and trace.name:
                        # Get color from marker
                        if hasattr(trace.marker, "color") and isinstance(
                            trace.marker.color, str
                        ):
                            color_palette[trace.name] = trace.marker.color
                        elif hasattr(trace.marker, "colorscale"):
                            # For continuous color scales, use a representative color
                            color_palette[trace.name] = HOUSE_COLORS[0]

                # Handle text annotations or hover data that might contain cluster IDs
                if hasattr(trace, "customdata") and trace.customdata:
                    # Extract cluster information from custom data
                    # This would need to be customized based on how the plot was created
                    pass

            # If no colors found, generate default colors
            if not color_palette:
                color_palette = {
                    f"cluster_{i}": HOUSE_COLORS[i % len(HOUSE_COLORS)]
                    for i in range(10)
                }

            return color_palette

        except Exception as e:
            logger.error(f"Error extracting color palette: {e}")
            return {}

    def create_annotation_umap_with_palette(
        self, adata: anndata.AnnData, cluster_col: str = "leiden"
    ) -> Tuple[go.Figure, Dict[str, str]]:
        """
        Generate UMAP plot and extract color palette for Rich terminal sync.

        Args:
            adata: AnnData object with UMAP coordinates
            cluster_col: Column name for clustering

        Returns:
            Tuple of (plotly figure, color palette dict)
        """
        try:
            # Create standard UMAP plot
            fig = self.create_umap_plot(
                adata=adata,
                color_by=cluster_col,
                title=f"UMAP - {cluster_col} (Color Synchronized)",
            )

            # Extract color mapping from the plot
            color_palette = {}
            unique_clusters = adata.obs[cluster_col].unique()

            # Get colors from plot traces
            for i, trace in enumerate(fig.data):
                if hasattr(trace, "marker") and hasattr(trace.marker, "color"):
                    if isinstance(trace.marker.color, str):
                        # Single color for this trace
                        cluster_id = (
                            str(unique_clusters[i])
                            if i < len(unique_clusters)
                            else f"cluster_{i}"
                        )
                        color_palette[cluster_id] = trace.marker.color
                    elif hasattr(trace.marker, "colorscale"):
                        # Continuous color scale - extract discrete colors
                        colors = self._extract_discrete_colors_from_continuous(
                            trace.marker.color, len(unique_clusters)
                        )
                        for j, cluster_id in enumerate(unique_clusters):
                            if j < len(colors):
                                color_palette[str(cluster_id)] = colors[j]

            # Fallback: generate colors if extraction failed
            if not color_palette:
                color_palette = self._generate_cluster_colors(unique_clusters)

            # Add color information to figure metadata (keeps the centroid labels)
            fig.add_annotation(
                text="Colors synchronized with Rich terminal interface",
                showarrow=False,
                xref="paper",
                yref="paper",
                x=0.02,
                y=0.98,
                xanchor="left",
                yanchor="top",
                font=dict(size=10, color=TICK),
            )

            return fig, color_palette

        except Exception as e:
            logger.error(f"Error creating annotation UMAP with palette: {e}")
            # Return basic plot without color sync
            fig = self.create_umap_plot(adata, color_by=cluster_col)
            fallback_colors = self._generate_cluster_colors(
                adata.obs[cluster_col].unique()
            )
            return fig, fallback_colors

    def _extract_discrete_colors_from_continuous(
        self, color_data: List, n_colors: int
    ) -> List[str]:
        """
        Pick discrete colors for clusters drawn on a continuous scale.

        Categories never sample a value scale: they take the house colours in
        order, cycled above 14.

        Args:
            color_data: Continuous color data from plotly trace (unused)
            n_colors: Number of discrete colors needed

        Returns:
            List of hex color codes
        """
        return [HOUSE_COLORS[i % len(HOUSE_COLORS)] for i in range(n_colors)]

    def _generate_cluster_colors(self, cluster_ids: List) -> Dict[str, str]:
        """
        Generate colors for clusters from the house palette.

        Args:
            cluster_ids: List of cluster identifiers

        Returns:
            Dict mapping cluster IDs to hex colors (cycled above 14 clusters)
        """
        return {
            str(cluster_id): HOUSE_COLORS[i % len(HOUSE_COLORS)]
            for i, cluster_id in enumerate(cluster_ids)
        }

    def rich_color_from_hex(self, hex_color: str) -> str:
        """
        Convert hex color to Rich terminal color format.

        Args:
            hex_color: Hex color code (e.g., "#CC2C18")

        Returns:
            Rich-compatible color string
        """
        try:
            # Remove # if present
            hex_color = hex_color.lstrip("#")

            # Rich supports hex colors directly
            return f"#{hex_color}"

        except Exception as e:
            logger.error(f"Error converting hex color {hex_color}: {e}")
            return "white"  # Fallback color

    def update_plot_with_annotations(
        self,
        fig: go.Figure,
        adata: anndata.AnnData,
        annotation_col: str = "cell_type_manual",
    ) -> go.Figure:
        """
        Update existing plot with new annotation colors.

        Args:
            fig: Existing plotly figure
            adata: AnnData object with annotations
            annotation_col: Column containing cell type annotations

        Returns:
            Updated plotly figure
        """
        try:
            if annotation_col not in adata.obs.columns:
                logger.warning(f"Annotation column {annotation_col} not found")
                return fig

            # Create new UMAP plot with annotations
            updated_fig = self.create_umap_plot(
                adata=adata,
                color_by=annotation_col,
                title=f"UMAP - Manual Annotations ({annotation_col})",
            )

            # Preserve original layout settings
            updated_fig.update_layout(
                width=fig.layout.width, height=fig.layout.height, showlegend=True
            )

            return updated_fig

        except Exception as e:
            logger.error(f"Error updating plot with annotations: {e}")
            return fig
