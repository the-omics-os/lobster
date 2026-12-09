"""
Enhanced single-cell RNA-seq service with advanced analysis capabilities.

This service extends the basic clustering functionality with doublet detection,
cell type annotation, and advanced visualization capabilities.
"""

import sys
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import anndata
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scanpy as sc
from scipy import sparse
from scipy.stats import pearsonr

from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.buffer_sharing import (
    has_no_stored_zeros,
    is_read_only,
    skip_noop_eliminate_zeros,
)
from lobster.core.utils.cluster_keys import ClusterKeyError, resolve_cluster_key
from lobster.core.utils.h5ad_utils import repair_marker_names

# Pathway enrichment is a PREMIUM feature - lazy import to avoid breaking FREE tier
# The service is imported inside run_pathway_enrichment() method
PATHWAY_ENRICHMENT_AVAILABLE = False
PathwayEnrichmentService = None
PathwayEnrichmentError = None

try:
    from lobster.services.analysis.pathway_enrichment_service import (
        PathwayEnrichmentError as _PathwayEnrichmentError,
    )
    from lobster.services.analysis.pathway_enrichment_service import (
        PathwayEnrichmentService as _PathwayEnrichmentService,
    )

    PathwayEnrichmentService = _PathwayEnrichmentService
    PathwayEnrichmentError = _PathwayEnrichmentError
    PATHWAY_ENRICHMENT_AVAILABLE = True
except ImportError:
    pass  # Premium feature not available in FREE tier

try:
    import scrublet as scr

    SCRUBLET_AVAILABLE = True
except ImportError:
    SCRUBLET_AVAILABLE = False
    scr = None

try:
    import harmonypy

    HARMONY_AVAILABLE = True
except ImportError:
    HARMONY_AVAILABLE = False

# Future CellTypist integration (scheduled Q2 2025)
# import celltypist
# from celltypist import models

from lobster.utils.logger import get_logger

logger = get_logger(__name__)

# Diagnostic threshold for flagging extreme effects (flag only).
# Flag finite effects only; never clip, remove, rerank or infer significance.
EXTREME_LOG2FC_THRESHOLD = 10


class SingleCellError(Exception):
    """Base exception for single-cell analysis operations."""

    pass


def _can_defer_x_copy(adata: anndata.AnnData) -> bool:
    """Ranking reads ``.raw`` only when it exists, so ``.X`` can be copied last."""
    return (
        not adata.is_view
        and not adata.isbacked
        and adata.raw is not None
        and adata.X is not None
        and adata.X.dtype in (np.float32, np.float64)
    )


def _copy_without_x(adata: anndata.AnnData) -> anndata.AnnData:
    """``adata.copy()`` minus ``.X``, which the caller sets once ranking is done."""
    result = anndata.AnnData(
        obs=adata.obs.copy(),
        var=adata.var.copy(),
        uns=deepcopy(adata.uns),
        obsm=adata.obsm.copy(),
        varm=adata.varm.copy(),
        obsp=adata.obsp.copy(),
        varp=adata.varp.copy(),
        # anndata >= 0.13 exposes .X as layers[None]; .X is set separately.
        layers={k: v.copy() for k, v in adata.layers.items() if k is not None},
    )
    result.raw = anndata.AnnData(
        X=_ranking_raw_matrix(adata.raw.X),
        var=adata.raw.var.copy(),
        varm=adata.raw.varm.copy(),
    )
    return result


def _ranking_raw_matrix(raw_x: Any) -> Any:
    """Wrap a frozen, log-normalized ``.raw.X`` with no stored zeros; else copy."""
    if (
        isinstance(raw_x, sparse.csr_matrix)
        and raw_x.dtype in (np.float32, np.float64)
        and is_read_only(raw_x)
        and has_no_stored_zeros(raw_x)
        and not _looks_like_raw_counts(raw_x)
    ):
        return sparse.csr_matrix(
            (raw_x.data, raw_x.indices, raw_x.indptr), shape=raw_x.shape, copy=False
        )
    return raw_x.copy()


def _frozen_alias(matrix: Any) -> Any:
    """A new object over the same frozen buffers, so no two versions share one."""
    if sparse.issparse(matrix) and matrix.format in ("csr", "csc"):
        return type(matrix)(
            (matrix.data, matrix.indices, matrix.indptr),
            shape=matrix.shape,
            copy=False,
        )
    if isinstance(matrix, np.ndarray):
        return matrix.view()
    return matrix


def _marker_matrix_view(matrix):
    if isinstance(matrix, sparse.csr_array):
        return sparse.csr_matrix(matrix, copy=False)
    if isinstance(matrix, sparse.csc_array):
        return sparse.csc_matrix(matrix, copy=False)
    return matrix


def _rank_marker_genes(adata: anndata.AnnData, **kwargs) -> None:
    use_raw = kwargs.get("use_raw", adata.raw is not None)
    expression = adata.raw if use_raw else adata
    matrix = expression.X
    # Native filtering counts stored entries, including duplicates. The fractions
    # from ranking count nonzero coordinates instead.
    kwargs["pts"] = not sparse.issparse(matrix) or matrix.has_canonical_format
    matrix_view = _marker_matrix_view(matrix)
    if matrix_view is matrix:
        sc.tl.rank_genes_groups(adata, **kwargs)
        return

    # Older Scanpy versions require sparse matrices during ranking. After they
    # remove explicit zeros, rebuild the array from the resulting buffers.
    if use_raw:
        raw_view = anndata.AnnData(
            X=matrix_view, var=expression.var, varm=expression.varm
        )
        adata.raw = raw_view
    else:
        adata.X = matrix_view
    try:
        sc.tl.rank_genes_groups(adata, **kwargs)
    finally:
        if use_raw:
            raw_view.X = type(matrix)(adata.raw.X, copy=False)
            adata.raw = raw_view
        else:
            adata.X = type(matrix)(adata.X, copy=False)


def _filter_marker_rankings(
    adata: anndata.AnnData,
    *,
    key: str,
    key_added: str,
    min_fold_change: float,
    min_in_group_fraction: float,
    max_out_group_fraction: float,
) -> None:
    ranking = adata.uns[key]
    params = ranking["params"]
    expression = adata.raw if params["use_raw"] else adata
    matrix = expression.X
    filter_input = adata

    has_filter_stats = "pts_rest" in ranking and "logfoldchanges" in ranking
    is_sparse_array = isinstance(matrix, (sparse.csr_array, sparse.csc_array))
    if not has_filter_stats and (params["use_raw"] or is_sparse_array):
        # Expose the expression as X so Scanpy can slice genes without copying .raw.
        # Sparse matrix wrappers also supply getnnz() for the legacy filter.
        filter_input = anndata.AnnData(
            X=_marker_matrix_view(matrix), obs=adata.obs, var=expression.var
        )
        filter_input.uns[key] = {**ranking, "params": {**params, "use_raw": False}}
        if "log1p" in adata.uns:
            filter_input.uns["log1p"] = adata.uns["log1p"]

    sc.tl.filter_rank_genes_groups(
        filter_input,
        key=key,
        key_added=key_added,
        min_fold_change=min_fold_change,
        min_in_group_fraction=min_in_group_fraction,
        max_out_group_fraction=max_out_group_fraction,
    )
    if filter_input is not adata:
        adata.uns[key_added] = filter_input.uns[key_added]
        adata.uns[key_added]["params"] = params

    for result_key in (key, key_added):
        adata.uns[result_key].pop("pts", None)
        adata.uns[result_key].pop("pts_rest", None)


def _looks_like_raw_counts(matrix: Any) -> bool:
    """Heuristic: does this matrix hold un-normalized integer counts?

    Used to decide whether to logarithmize before
    ``rank_genes_groups``.  Mirrors scanpy's own check (non-negative integers)
    but is implemented here rather than importing ``scanpy._utils`` — that is
    private API and has moved between releases.

    Two conditions must both hold, which keeps the false-positive rate low:
    the values are non-negative integers, AND the maximum exceeds a threshold
    no log1p-transformed expression matrix reaches.  log1p of even a 10,000-count
    gene is ~9.2, so a maximum above 50 with integral values is counts.
    """
    if matrix is None:
        return False
    try:
        data = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
        if data.size == 0:
            return False
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            return False
        if float(finite.min()) < 0:
            return False
        if float(finite.max()) <= 50:
            return False
        # Integral within floating-point tolerance.
        sample = finite if finite.size <= 100_000 else finite[:100_000]
        return bool(np.allclose(sample, np.round(sample)))
    except Exception:  # pragma: no cover - never block ranking on the check
        logger.debug("Raw-count detection failed; assuming data is transformed")
        return False


class EnhancedSingleCellService:
    """
    Stateless enhanced service for single-cell RNA-seq analysis.

    This class provides advanced single-cell analysis capabilities including
    doublet detection, cell type annotation, and pathway analysis.
    """

    def __init__(self):
        """
        Initialize the enhanced single-cell service.

        This service is stateless and doesn't require a data manager instance.
        """
        logger.debug("Initializing stateless EnhancedSingleCellService")

        # Cell type markers database (simplified version)
        self.cell_type_markers = {
            "T cells": ["CD3D", "CD3E", "CD8A", "CD4"],
            "B cells": ["CD19", "MS4A1", "CD79A", "IGHM"],
            "NK cells": ["GNLY", "NKG7", "KLRD1", "NCAM1"],
            "Monocytes": ["CD14", "FCGR3A", "LYZ", "CSF1R"],
            "Dendritic cells": ["FCER1A", "CST3", "CLEC4C"],
            "Neutrophils": ["FCGR3B", "CEACAM3", "CSF3R"],
            "Platelets": ["PPBP", "PF4", "TUBB1"],
            "Endothelial": ["PECAM1", "VWF", "ENG", "CDH5"],
            "Fibroblasts": ["COL1A1", "COL3A1", "DCN", "LUM"],
            "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19"],
        }

        logger.debug(f"Loaded {len(self.cell_type_markers)} cell type marker sets")
        logger.debug(f"Available cell types: {list(self.cell_type_markers.keys())}")
        logger.debug("EnhancedSingleCellService initialized successfully")

    def detect_doublets(
        self,
        adata: anndata.AnnData,
        expected_doublet_rate: float = 0.025,
        threshold: Optional[float] = None,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Detect doublets using Scrublet or fallback method.

        Args:
            adata: AnnData object for doublet detection
            expected_doublet_rate: Expected doublet rate
            threshold: Custom threshold for doublet calling

        Returns:
            Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]: AnnData with doublet scores, detection stats, and IR

        Raises:
            SingleCellError: If doublet detection fails
        """
        try:
            logger.info(
                f"Starting doublet detection with expected rate: {expected_doublet_rate}"
            )

            # Create working copy
            adata_doublets = adata.copy()

            # Get count matrix for doublet detection
            if adata_doublets.raw is not None:
                logger.info("Using raw counts for doublet detection")
                counts_matrix = adata_doublets.raw.X
            else:
                logger.info("Using current matrix for doublet detection")
                counts_matrix = adata_doublets.X

            # Convert to dense array if sparse
            if hasattr(counts_matrix, "toarray"):
                counts_matrix = counts_matrix.toarray()

            logger.info(f"Doublet detection matrix shape: {counts_matrix.shape}")

            # Check if we have enough features
            if counts_matrix.shape[1] == 0:
                raise SingleCellError("Expression matrix has no gene features")

            # Run doublet detection
            if SCRUBLET_AVAILABLE:
                try:
                    logger.info("Running Scrublet doublet detection")
                    scrub = scr.Scrublet(
                        counts_matrix, expected_doublet_rate=expected_doublet_rate
                    )

                    doublet_scores, predicted_doublets = scrub.scrub_doublets(
                        min_counts=2,
                        min_cells=3,
                        min_gene_variability_pctl=85,
                        n_prin_comps=30,
                        verbose=False,
                    )

                    # Apply custom threshold if provided
                    if threshold is not None:
                        logger.info(f"Using custom doublet threshold: {threshold}")
                        predicted_doublets = scrub.call_doublets(threshold=threshold)

                    detection_method = "scrublet"

                except Exception as e:
                    logger.warning(f"Scrublet failed: {e}. Using fallback method.")
                    doublet_scores, predicted_doublets, detection_method = (
                        self._fallback_doublet_detection(
                            counts_matrix, expected_doublet_rate
                        )
                    )
            else:
                logger.info("Scrublet not available, using fallback doublet detection")
                doublet_scores, predicted_doublets, detection_method = (
                    self._fallback_doublet_detection(
                        counts_matrix, expected_doublet_rate
                    )
                )

            # Add doublet information to AnnData
            adata_doublets.obs["doublet_score"] = doublet_scores
            adata_doublets.obs["predicted_doublet"] = predicted_doublets

            # Calculate detection statistics
            n_doublets = np.sum(predicted_doublets)
            doublet_rate = n_doublets / len(predicted_doublets)

            detection_stats = {
                "analysis_type": "doublet_detection",
                "expected_doublet_rate": expected_doublet_rate,
                "threshold": threshold,
                "detection_method": detection_method,
                "n_cells_analyzed": len(predicted_doublets),
                "n_doublets_detected": int(n_doublets),
                "actual_doublet_rate": float(doublet_rate),
                "doublet_score_stats": {
                    "min": float(doublet_scores.min()),
                    "max": float(doublet_scores.max()),
                    "mean": float(doublet_scores.mean()),
                    "std": float(doublet_scores.std()),
                },
            }

            logger.info(
                f"Doublet detection completed: {n_doublets} doublets detected ({doublet_rate:.1%})"
            )

            # Create IR for provenance tracking
            ir = self._create_doublet_detection_ir(
                expected_doublet_rate=expected_doublet_rate,
                threshold=threshold,
                detection_method=detection_method,
            )

            return adata_doublets, detection_stats, ir

        except Exception as e:
            logger.exception(f"Error in doublet detection: {e}")
            raise SingleCellError(f"Doublet detection failed: {str(e)}")

    def _fallback_doublet_detection(
        self, counts_matrix: np.ndarray, expected_doublet_rate: float
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Fallback doublet detection method when Scrublet is not available.

        Args:
            counts_matrix: Count matrix (cells x genes)
            expected_doublet_rate: Expected doublet rate

        Returns:
            Tuple of (doublet_scores, predicted_doublets, method_name)
        """
        logger.info("Using fallback doublet detection method")

        counts_matrix.shape[0]

        # Calculate per-cell metrics that indicate doublets
        total_counts = np.sum(counts_matrix, axis=1)
        n_genes = np.sum(counts_matrix > 0, axis=1)

        # Normalize metrics to z-scores
        total_counts_z = np.abs(
            (total_counts - np.mean(total_counts)) / np.std(total_counts)
        )
        n_genes_z = np.abs((n_genes - np.mean(n_genes)) / np.std(n_genes))

        # Combined doublet score (higher = more likely doublet)
        doublet_scores = (total_counts_z + n_genes_z) / 2

        # Apply threshold based on expected doublet rate
        doublet_threshold = np.percentile(
            doublet_scores, (1 - expected_doublet_rate) * 100
        )
        predicted_doublets = doublet_scores > doublet_threshold

        logger.info(
            f"Fallback method detected {np.sum(predicted_doublets)} potential doublets"
        )

        return doublet_scores, predicted_doublets, "fallback_outlier_detection"

    def _create_doublet_detection_ir(
        self,
        expected_doublet_rate: float,
        threshold: Optional[float],
        detection_method: str,
    ) -> AnalysisStep:
        """Create AnalysisStep IR for doublet detection."""

        code_template = """
# Doublet detection using Scrublet (or fallback)
import scrublet as scr
import numpy as np

# Get count matrix (use raw if available)
counts_matrix = adata.raw.X if adata.raw is not None else adata.X
if hasattr(counts_matrix, 'toarray'):
    counts_matrix = counts_matrix.toarray()

# Run Scrublet
scrub = scr.Scrublet(counts_matrix, expected_doublet_rate={{ expected_doublet_rate }})
doublet_scores, predicted_doublets = scrub.scrub_doublets(
    min_counts=2,
    min_cells=3,
    min_gene_variability_pctl=85,
    n_prin_comps=30,
)
{% if threshold %}
# Apply custom threshold
predicted_doublets = scrub.call_doublets(threshold={{ threshold }})
{% endif %}

# Add results to AnnData
adata.obs['doublet_score'] = doublet_scores
adata.obs['predicted_doublet'] = predicted_doublets

# Results stored in:
# - adata.obs['doublet_score']: Continuous doublet likelihood (0-1)
# - adata.obs['predicted_doublet']: Boolean classification
"""

        return AnalysisStep(
            operation="detect_doublets",
            tool_name="EnhancedSingleCellService.detect_doublets",
            description=f"Doublet detection using {detection_method}",
            library="scrublet" if detection_method == "scrublet" else "numpy",
            code_template=code_template,
            imports=[
                "import scrublet as scr",
                "import numpy as np",
            ],
            parameters={
                "expected_doublet_rate": expected_doublet_rate,
                "threshold": threshold,
                "detection_method": detection_method,
            },
            parameter_schema={
                "expected_doublet_rate": {
                    "type": "number",
                    "description": "Expected doublet rate (typically 0.025-0.1)",
                    "default": 0.025,
                },
                "threshold": {
                    "type": "number",
                    "description": "Custom threshold for doublet calling (None for automatic)",
                    "required": False,
                },
            },
            input_entities=["adata"],
            output_entities=["adata_doublets"],
        )

    # =========================================================================
    # Batch Integration (SCT-02)
    # =========================================================================

    def integrate_batches(
        self,
        adata: anndata.AnnData,
        batch_key: str,
        method: str = "harmony",
        n_pcs: int = 30,
        max_iter: int = 20,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Integrate batches using Harmony or ComBat with quality metrics.

        Args:
            adata: AnnData object with batch information in .obs
            batch_key: Column in .obs containing batch labels
            method: Integration method - "harmony" or "combat"
            n_pcs: Number of principal components for PCA
            max_iter: Maximum iterations for Harmony convergence

        Returns:
            Tuple of (integrated AnnData, stats dict, AnalysisStep IR)

        Raises:
            SingleCellError: If integration fails or harmony not available
        """
        from sklearn.metrics import silhouette_score

        try:
            logger.info(
                f"Starting batch integration with method={method}, batch_key={batch_key}"
            )

            # Validate batch_key exists
            if batch_key not in adata.obs.columns:
                raise SingleCellError(
                    f"Batch column '{batch_key}' not found in adata.obs. "
                    f"Available columns: {list(adata.obs.columns)}"
                )

            adata = adata.copy()

            # Ensure PCA is computed
            if "X_pca" not in adata.obsm:
                logger.info(f"Computing PCA with n_comps={n_pcs}")
                sc.tl.pca(adata, n_comps=n_pcs)

            batch_labels = adata.obs[batch_key].values
            n_batches = len(np.unique(batch_labels))

            if method == "harmony":
                if not HARMONY_AVAILABLE and sys.platform == "win32":
                    raise SingleCellError(
                        "Harmony batch integration needs WSL 2 on Windows: the "
                        "harmonypy package it uses does not install on Windows."
                    )
                if not HARMONY_AVAILABLE:
                    raise SingleCellError(
                        "Harmony batch integration requires the harmonypy package.\n"
                        "Install with: pip install 'lobster-transcriptomics[batch-integration]'\n"
                        "Or directly: pip install harmonypy"
                    )
                # Scanpy's wrapper always transposes Z_corr, but harmonypy can
                # return either cells x PCs or (legacy) PCs x cells.
                pca = adata.obsm["X_pca"].astype(np.float64)
                harmony_out = harmonypy.run_harmony(
                    pca, adata.obs, batch_key, max_iter_harmony=max_iter
                )
                corrected = np.asarray(harmony_out.Z_corr)
                if corrected.shape == pca.shape:
                    pass
                elif corrected.shape == pca.T.shape:
                    corrected = corrected.T
                else:
                    raise SingleCellError(
                        f"Unexpected Harmony embedding shape {corrected.shape}; "
                        f"expected {pca.shape} or {pca.T.shape}"
                    )
                adata.obsm["X_pca_harmony"] = corrected
                integrated_key = "X_pca_harmony"
            elif method == "combat":
                sc.pp.combat(adata, key=batch_key)
                sc.tl.pca(adata, n_comps=n_pcs)
                integrated_key = "X_pca"
            else:
                raise SingleCellError(
                    f"Unknown integration method '{method}'. Use 'harmony' or 'combat'."
                )

            # Compute integration quality metrics
            X_integrated = adata.obsm[integrated_key][:, :n_pcs]

            # 1. Batch silhouette score (lower = better mixing, ~0 = well-mixed)
            if n_batches > 1:
                batch_sil = float(silhouette_score(X_integrated, batch_labels))
            else:
                batch_sil = 0.0

            # 2. LISI (Local Inverse Simpson Index)
            lisi_scores = self._compute_lisi(X_integrated, batch_labels, k=30)
            median_lisi = float(np.median(lisi_scores))

            stats = {
                "analysis_type": "batch_integration",
                "method": method,
                "batch_key": batch_key,
                "n_batches": n_batches,
                "batch_silhouette": batch_sil,
                "median_lisi": median_lisi,
                "integrated_key": integrated_key,
            }

            logger.info(
                f"Batch integration complete: method={method}, "
                f"n_batches={n_batches}, silhouette={batch_sil:.3f}, "
                f"median_lisi={median_lisi:.3f}"
            )

            ir = self._create_integrate_batches_ir(
                batch_key=batch_key,
                method=method,
                n_pcs=n_pcs,
                max_iter=max_iter,
            )

            return adata, stats, ir

        except SingleCellError:
            raise
        except Exception as e:
            logger.exception(f"Error in batch integration: {e}")
            raise SingleCellError(f"Batch integration failed: {str(e)}")

    def _compute_lisi(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        k: int = 30,
    ) -> np.ndarray:
        """
        Compute LISI (Local Inverse Simpson Index) for integration quality.

        Higher LISI (approaching n_batches) means better batch mixing.
        LISI = 1 means no mixing at all.

        Args:
            X: Embedding matrix (n_cells x n_dims)
            labels: Batch labels array
            k: Number of nearest neighbors

        Returns:
            Array of per-cell LISI scores
        """
        from sklearn.neighbors import NearestNeighbors

        # Validate smallest batch has enough cells
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        min_batch_size = int(np.min(label_counts))
        if min_batch_size < k + 1:
            k = max(1, min_batch_size - 1)
            logger.warning(
                f"Smallest batch has {min_batch_size} cells, reducing LISI k to {k}"
            )

        nn = NearestNeighbors(n_neighbors=k, algorithm="ball_tree")
        nn.fit(X)
        _, indices = nn.kneighbors(X)

        lisi_scores = np.zeros(len(labels))
        for i in range(len(labels)):
            neighbor_labels = labels[indices[i]]
            unique, counts = np.unique(neighbor_labels, return_counts=True)
            freqs = counts / k
            simpson = np.sum(freqs**2)
            lisi_scores[i] = 1.0 / simpson  # Inverse Simpson

        return lisi_scores

    def _create_integrate_batches_ir(
        self,
        batch_key: str,
        method: str,
        n_pcs: int,
        max_iter: int,
    ) -> AnalysisStep:
        """Create AnalysisStep IR for batch integration."""

        code_template = """
# Batch integration with quality metrics
import scanpy as sc
import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

# Ensure PCA is computed
if "X_pca" not in adata.obsm:
    sc.tl.pca(adata, n_comps={{ n_pcs }})

{% if method == "harmony" %}
# Harmony integration (supports current and legacy output layouts)
import harmonypy
pca = adata.obsm['X_pca'].astype(np.float64)
harmony_out = harmonypy.run_harmony(
    pca, adata.obs, {{ batch_key | repr }}, max_iter_harmony={{ max_iter }},
)
corrected = np.asarray(harmony_out.Z_corr)
if corrected.shape == pca.shape:
    pass
elif corrected.shape == pca.T.shape:
    corrected = corrected.T
else:
    raise ValueError(
        f"Unexpected Harmony embedding shape {corrected.shape}; "
        f"expected {pca.shape} or {pca.T.shape}"
    )
adata.obsm['X_pca_harmony'] = corrected
integrated_key = 'X_pca_harmony'
{% else %}
# ComBat batch correction
sc.pp.combat(adata, key={{ batch_key | string | repr }})
sc.tl.pca(adata, n_comps={{ n_pcs }})
integrated_key = 'X_pca'
{% endif %}

# Compute batch silhouette score (lower = better mixing)
X_int = adata.obsm[integrated_key][:, :{{ n_pcs }}]
batch_labels = adata.obs[{{ batch_key | string | repr }}].values
sil = silhouette_score(X_int, batch_labels)
print(f"Batch silhouette: {sil:.3f}")

# Results stored in:
# - adata.obsm[integrated_key]: Integrated embedding
# - Batch silhouette: ~0 = well-mixed, 1 = separated
"""

        return AnalysisStep(
            operation="integrate_batches",
            tool_name="EnhancedSingleCellService.integrate_batches",
            description=f"Batch integration using {method} with quality metrics",
            library="scanpy" if method == "harmony" else "scanpy",
            code_template=code_template,
            imports=[
                "import scanpy as sc",
                "import numpy as np",
                "from sklearn.metrics import silhouette_score",
            ],
            parameters={
                "batch_key": batch_key,
                "method": method,
                "n_pcs": n_pcs,
                "max_iter": max_iter,
            },
            parameter_schema={
                "batch_key": {
                    "type": "string",
                    "description": "Column in .obs containing batch labels",
                },
                "method": {
                    "type": "string",
                    "description": "Integration method",
                    "default": "harmony",
                    "enum": ["harmony", "combat"],
                },
                "n_pcs": {
                    "type": "integer",
                    "description": "Number of principal components",
                    "default": 30,
                },
                "max_iter": {
                    "type": "integer",
                    "description": "Maximum iterations for Harmony",
                    "default": 20,
                },
            },
            input_entities=["adata"],
            output_entities=["adata_integrated"],
        )

    # =========================================================================
    # Trajectory Inference (SCT-03)
    # =========================================================================

    def compute_trajectory(
        self,
        adata: anndata.AnnData,
        root_cell: Optional[int] = None,
        root_group: Optional[str] = None,
        # Cluster keys are resolved from adata.obs when omitted, rather than defaulting to a
        # literal 'leiden' the clustering writer does not guarantee.
        cluster_key: Optional[str] = None,
        n_dcs: int = 15,
        method: str = "dpt",
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Compute trajectory inference using DPT pseudotime and PAGA graph.

        Args:
            adata: AnnData object with neighbors computed
            root_cell: Explicit root cell index (highest priority)
            root_group: Cluster name to use as root (selects cell at DC1 extreme)
            cluster_key: Column in .obs with cluster labels (for PAGA and root_group)
            n_dcs: Number of diffusion components
            method: Trajectory method - "dpt" (always computes PAGA too)

        Returns:
            Tuple of (AnnData with pseudotime, stats dict, AnalysisStep IR)

        Raises:
            SingleCellError: If trajectory computation fails
        """
        try:
            logger.info(
                f"Starting trajectory inference: method={method}, n_dcs={n_dcs}"
            )

            adata = adata.copy()

            # Resolve the real cluster column. Trajectory inference does
            # not require clusters — PAGA and root_group are optional — so an
            # unresolvable key is tolerated here and only the cluster-dependent
            # steps are skipped. root_group below still errors explicitly.
            if root_group is not None:
                cluster_key = resolve_cluster_key(adata, cluster_key)
            else:
                try:
                    cluster_key = resolve_cluster_key(adata, cluster_key)
                except ClusterKeyError as e:
                    logger.info(
                        f"No cluster column resolved; PAGA will be skipped: {e}"
                    )
                    cluster_key = None

            # Ensure neighbors are computed
            if "neighbors" not in adata.uns:
                logger.info("Computing neighbors graph")
                sc.pp.neighbors(adata)

            # Compute diffusion map
            sc.tl.diffmap(adata, n_comps=n_dcs)

            # Set root cell
            if root_cell is not None:
                adata.uns["iroot"] = root_cell
                logger.info(f"Using explicit root cell: {root_cell}")
            elif root_group is not None:
                # Find cell in specified group closest to DC1 extreme
                if cluster_key not in adata.obs.columns:
                    raise SingleCellError(
                        f"Cluster column '{cluster_key}' not found in adata.obs"
                    )
                group_mask = adata.obs[cluster_key].astype(str) == str(root_group)
                if not group_mask.any():
                    raise SingleCellError(
                        f"Root group '{root_group}' not found in '{cluster_key}'"
                    )
                group_indices = np.where(group_mask)[0]
                dc1_values = adata.obsm["X_diffmap"][group_indices, 0]
                adata.uns["iroot"] = int(group_indices[np.argmin(dc1_values)])
                logger.info(
                    f"Selected root cell {adata.uns['iroot']} from group '{root_group}'"
                )
            else:
                # Auto-select: cell at minimum of first diffusion component
                adata.uns["iroot"] = int(np.argmin(adata.obsm["X_diffmap"][:, 0]))
                logger.info(
                    f"Auto-selected root cell: {adata.uns['iroot']} (DC1 minimum)"
                )

            # Compute DPT pseudotime
            sc.tl.dpt(adata)

            # Always compute PAGA for connectivity information
            if cluster_key in adata.obs.columns:
                sc.tl.paga(adata, groups=cluster_key)
                has_paga = True
            else:
                has_paga = False
                logger.warning(
                    f"Skipping PAGA: cluster_key '{cluster_key}' not in adata.obs"
                )

            pseudotime = adata.obs["dpt_pseudotime"]
            stats = {
                "analysis_type": "trajectory_inference",
                "method": method,
                "n_dcs": n_dcs,
                "root_cell_index": int(adata.uns["iroot"]),
                "pseudotime_range": [
                    float(pseudotime.min()),
                    float(pseudotime.max()),
                ],
                "has_paga": has_paga,
            }

            logger.info(
                f"Trajectory inference complete: root={adata.uns['iroot']}, "
                f"pseudotime range=[{pseudotime.min():.3f}, {pseudotime.max():.3f}]"
            )

            ir = self._create_trajectory_ir(
                root_cell=root_cell,
                root_group=root_group,
                cluster_key=cluster_key,
                n_dcs=n_dcs,
                method=method,
            )

            return adata, stats, ir

        except SingleCellError:
            raise
        except Exception as e:
            logger.exception(f"Error in trajectory inference: {e}")
            raise SingleCellError(f"Trajectory inference failed: {str(e)}")

    def _create_trajectory_ir(
        self,
        root_cell: Optional[int],
        root_group: Optional[str],
        cluster_key: str,
        n_dcs: int,
        method: str,
    ) -> AnalysisStep:
        """Create AnalysisStep IR for trajectory inference."""

        code_template = """
# Trajectory inference with DPT pseudotime and PAGA
import scanpy as sc
import numpy as np

# Ensure neighbors are computed
if "neighbors" not in adata.uns:
    sc.pp.neighbors(adata)

# Compute diffusion map
sc.tl.diffmap(adata, n_comps={{ n_dcs }})

# Set root cell
{% if root_cell is not none %}
adata.uns['iroot'] = {{ root_cell }}
{% elif root_group is not none %}
group_mask = adata.obs[{{ cluster_key | string | repr }}].astype(str) == {{ root_group | string | repr }}
group_indices = np.where(group_mask)[0]
dc1_values = adata.obsm['X_diffmap'][group_indices, 0]
adata.uns['iroot'] = int(group_indices[np.argmin(dc1_values)])
{% else %}
adata.uns['iroot'] = int(np.argmin(adata.obsm['X_diffmap'][:, 0]))
{% endif %}

# Compute DPT pseudotime
sc.tl.dpt(adata)

# Compute PAGA graph
sc.tl.paga(adata, groups={{ cluster_key | string | repr }})

# Results stored in:
# - adata.obs['dpt_pseudotime']: Pseudotime values
# - adata.uns['paga']: PAGA connectivity graph
# - adata.obsm['X_diffmap']: Diffusion map embedding
"""

        return AnalysisStep(
            operation="compute_trajectory",
            tool_name="EnhancedSingleCellService.compute_trajectory",
            description=f"Trajectory inference using {method} with PAGA connectivity",
            library="scanpy",
            code_template=code_template,
            imports=[
                "import scanpy as sc",
                "import numpy as np",
            ],
            parameters={
                "root_cell": root_cell,
                "root_group": root_group,
                "cluster_key": cluster_key,
                "n_dcs": n_dcs,
                "method": method,
            },
            parameter_schema={
                "root_cell": {
                    "type": "integer",
                    "description": "Explicit root cell index",
                    "required": False,
                },
                "root_group": {
                    "type": "string",
                    "description": "Cluster name to use as root",
                    "required": False,
                },
                "cluster_key": {
                    "type": "string",
                    "description": "Column in .obs with cluster labels",
                    "default": "leiden",
                },
                "n_dcs": {
                    "type": "integer",
                    "description": "Number of diffusion components",
                    "default": 15,
                },
                "method": {
                    "type": "string",
                    "description": "Trajectory method",
                    "default": "dpt",
                },
            },
            input_entities=["adata"],
            output_entities=["adata_trajectory"],
        )

    # =========================================================================
    # Cell Type Annotation
    # =========================================================================

    def annotate_cell_types(
        self,
        adata: anndata.AnnData,
        cluster_key: Optional[str] = None,
        reference_markers: Optional[Dict[str, List[str]]] = None,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Annotate cell types based on marker genes with per-cell confidence scoring.

        Args:
            adata: AnnData object with clustering results
            cluster_key: Column name in adata.obs containing cluster assignments
                (e.g., 'leiden', 'louvain', 'seurat_clusters', 'RNA_snn_res.1').
                When omitted it is resolved from adata.obs — see
                ``resolve_cluster_key``. This used to default to the
                literal 'leiden', which the clustering writer does not
                guarantee, so annotation failed after clustering succeeded.
                Use check_data_status() to inspect available obs columns.
            reference_markers: Optional custom marker genes dictionary

        Returns:
            Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]: AnnData with cell type annotations, stats, and IR

        Raises:
            SingleCellError: If annotation fails
        """
        try:
            logger.info("Starting cell type annotation using marker genes")

            # Validate input — resolve before use so the IR records the column
            # that was actually read, not a default that may not exist.
            try:
                cluster_key = resolve_cluster_key(adata, cluster_key)
            except ClusterKeyError as e:
                raise SingleCellError(f"No clustering results found. {e}") from e

            # Create working copy
            adata_annotated = adata.copy()

            # Use provided markers or default ones
            markers = reference_markers or self.cell_type_markers
            logger.info(f"Using {len(markers)} marker sets for annotation")

            # Calculate marker gene scores for each cluster
            cluster_annotations = self._calculate_marker_scores_from_adata(
                adata_annotated, markers, cluster_key=cluster_key
            )

            # Determine best cell type for each cluster
            cluster_to_celltype = {}
            for cluster_id in adata_annotated.obs[cluster_key].unique():
                cluster_str = str(cluster_id)
                if cluster_str in cluster_annotations:
                    best_match = max(
                        cluster_annotations[cluster_str].items(), key=lambda x: x[1]
                    )
                    cluster_to_celltype[cluster_id] = best_match[0]
                else:
                    cluster_to_celltype[cluster_id] = "Unknown"

            # Map cluster annotations to cells
            cell_types = adata_annotated.obs[cluster_key].map(cluster_to_celltype)
            adata_annotated.obs["cell_type"] = cell_types

            # Calculate per-cell confidence scores
            if markers:
                logger.info("Calculating per-cell confidence scores...")
                confidence, top3, entropy = self._calculate_per_cell_confidence(
                    adata_annotated, markers, cell_type_col="cell_type"
                )

                adata_annotated.obs["cell_type_confidence"] = confidence
                adata_annotated.obs["cell_type_top3"] = top3
                adata_annotated.obs["annotation_entropy"] = entropy

                # Quality flag: high confidence if score > 0.5 and entropy < 0.8
                adata_annotated.obs["annotation_quality"] = [
                    (
                        "high"
                        if (c > 0.5 and e < 0.8)
                        else "medium" if (c > 0.3 and e < 1.0) else "low"
                    )
                    for c, e in zip(confidence, entropy)
                ]

                logger.info(
                    f"Confidence scores: mean={float(np.mean(confidence)):.3f}, "
                    f"median={float(np.median(confidence)):.3f}"
                )
            else:
                logger.warning(
                    "No reference markers provided - skipping confidence scoring"
                )

            # Calculate annotation statistics
            cell_type_counts = cell_types.value_counts().to_dict()
            n_cell_types = len(set(cell_types))

            annotation_stats = {
                "analysis_type": "cell_type_annotation",
                # Report the column actually read. Its absence from the
                # stats is part of why the writer/reader mismatch was hard to
                # see: a successful annotation never said what it clustered on.
                "cluster_key": cluster_key,
                "markers_used": list(markers.keys()),
                "n_marker_sets": len(markers),
                "n_clusters": len(adata_annotated.obs[cluster_key].unique()),
                "n_cell_types_identified": n_cell_types,
                "cluster_to_celltype": {
                    str(k): v for k, v in cluster_to_celltype.items()
                },
                "cell_type_counts": {
                    str(k): int(v) for k, v in cell_type_counts.items()
                },
                "marker_scores": cluster_annotations,
            }

            # Update stats with confidence distribution if available
            if markers:
                annotation_stats["confidence_mean"] = float(np.mean(confidence))
                annotation_stats["confidence_median"] = float(np.median(confidence))
                annotation_stats["confidence_std"] = float(np.std(confidence))
                annotation_stats["quality_distribution"] = {
                    "high": int(
                        np.sum(adata_annotated.obs["annotation_quality"] == "high")
                    ),
                    "medium": int(
                        np.sum(adata_annotated.obs["annotation_quality"] == "medium")
                    ),
                    "low": int(
                        np.sum(adata_annotated.obs["annotation_quality"] == "low")
                    ),
                }

            logger.info(
                f"Cell type annotation completed: {n_cell_types} cell types identified"
            )

            # Create IR for provenance tracking
            ir = self._create_annotation_ir(
                reference_markers=markers, cluster_key=cluster_key
            )

            return adata_annotated, annotation_stats, ir

        except Exception as e:
            logger.exception(f"Error in cell type annotation: {e}")
            raise SingleCellError(f"Cell type annotation failed: {str(e)}")

    def _calculate_per_cell_confidence(
        self,
        adata: anndata.AnnData,
        reference_markers: Dict[str, List[str]],
        cell_type_col: str = "cell_type",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate per-cell confidence scores for cell type annotations.

        Uses Pearson correlation between cell expression profiles and marker gene
        signatures, plus Shannon entropy for top-3 predictions.

        Args:
            adata: AnnData with cell type annotations
            reference_markers: Marker genes per cell type
            cell_type_col: Column in .obs with cell type assignments

        Returns:
            Tuple of:
            - confidence_scores: Array of max correlation scores (0-1)
            - top3_predictions: Array of top-3 cell type predictions (str)
            - entropy_scores: Array of Shannon entropy values (lower = more confident)
        """
        n_cells = adata.n_obs
        confidence_scores = np.zeros(n_cells)
        top3_predictions = np.empty(n_cells, dtype=object)
        entropy_scores = np.zeros(n_cells)

        # Build mean expression signatures for each cell type
        signatures = {}

        for ct, markers in reference_markers.items():
            # Filter markers present in dataset
            valid_markers = [m for m in markers if m in adata.var_names]
            if len(valid_markers) > 0:
                # Mean expression per marker gene across all cells (reference profile)
                marker_expr = adata[:, valid_markers].X
                if hasattr(marker_expr, "toarray"):
                    marker_expr = marker_expr.toarray()
                signatures[ct] = np.mean(
                    marker_expr, axis=0
                )  # shape: (n_valid_markers,)
            else:
                signatures[ct] = np.zeros(0)

        if not signatures:
            # No cell types at all: every cell scores 0 with maximum entropy, matching
            # the per-cell path's behaviour when `correlations` ends up empty.
            top3_predictions[:] = ""
            entropy_scores[:] = np.log(3)
            return confidence_scores, top3_predictions, entropy_scores

        # ------------------------------------------------------------------ vectorised
        # Resolve marker column positions once per cell type, rather than
        # rebuilding and scanning the gene-name list for every cell.
        #
        # Everything the inner loop did except the correlation itself was
        # loop-invariant: the marker set and its column positions depend only on the
        # cell type, never on `i`. So resolve columns once, slice each cell type's
        # marker columns once for ALL cells, and compute Pearson as a centred dot
        # product -- which is exactly what Pearson against a shared signature is.
        ct_names = list(signatures.keys())
        corr_matrix = np.zeros((n_cells, len(ct_names)), dtype=float)

        # Gene name -> column index, resolved ONCE.
        #
        # Built to return the FIRST occurrence of a duplicated name, because the loop it
        # replaces used `list(adata.var_names).index(m)`, which returns the first match.
        # A plain `{g: i for i, g in enumerate(...)}` keeps the LAST occurrence, so on any
        # object with duplicate var_names it would silently read a different gene's column
        # and produce a plausible-looking wrong correlation. `var_names_make_unique()` is
        # not guaranteed to have been called on data reaching this service.
        gene_pos: Dict[str, int] = {}
        for pos, gene in enumerate(adata.var_names):
            if gene not in gene_pos:
                gene_pos[gene] = pos

        for col, ct in enumerate(ct_names):
            sig = signatures[ct]

            # Same guard as the per-cell path: a constant signature has no correlation
            # defined (this is what raised scipy's ConstantInputWarning).
            if sig.size == 0 or np.std(sig) == 0:
                continue

            marker_cols = np.array(
                [gene_pos[m] for m in reference_markers[ct] if m in gene_pos],
                dtype=int,
            )
            if marker_cols.size == 0:
                continue

            # ONE slice for every cell, instead of one AnnData view per cell.
            marker_block = adata[:, marker_cols].X
            if hasattr(marker_block, "toarray"):
                marker_block = marker_block.toarray()
            marker_block = np.asarray(marker_block, dtype=float)

            # Pearson r = centred dot product / product of centred norms. Centring is
            # along axis=1 (per cell, across that cell's markers) to match correlating
            # one cell's marker vector against the signature. Centring along axis=0
            # would compute a different statistic and still return plausible numbers.
            centred = marker_block - marker_block.mean(axis=1, keepdims=True)
            sig_centred = sig - sig.mean()

            denom = np.linalg.norm(centred, axis=1) * np.linalg.norm(sig_centred)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = (centred @ sig_centred) / denom

            # denom == 0 means the cell's marker expression was constant, which the
            # per-cell path caught with `np.std(cell_marker_expr) > 0` and scored 0.0.
            r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)

            r = np.clip(r, -1.0, 1.0)  # r is a correlation; bound it as scipy does
            corr_matrix[:, col] = np.clip(r, 0.0, None)  # was max(0, corr)

        # Quantise for RANKING ONLY -- never for the returned scores.
        #
        # A centred dot product and scipy's pearsonr need not agree bit-for-bit:
        # they use different arithmetic, including different edge-case handling.
        # Tiny score differences can still reorder analytically tied labels.
        # Round to 6 decimals for ranking while leaving returned scores exact.
        #
        # Rounding `corr_matrix` itself would be the wrong fix: `cell_type_confidence`
        # goes into .obs and feeds the quality thresholds (c > 0.5, c > 0.3), so
        # quantising the output would trade a cosmetic tie-order difference for a real
        # change in the data. 6 dp sits four orders of magnitude above the ~1e-16 noise
        # being suppressed and five below those thresholds, so it cannot merge genuinely
        # distinct scores.
        ranking_matrix = np.round(corr_matrix, 6)

        # `kind="stable"` on the NEGATED scores reproduces Python's
        # `sorted(..., reverse=True)`, which is stable and therefore leaves tied cell
        # types in insertion order. Sorting ascending and reversing would INVERT tie
        # order -- and ties are the common case here, since every cell type that fails a
        # guard scores exactly 0.0.
        order = np.argsort(-ranking_matrix, axis=1, kind="stable")
        top_k = min(3, len(ct_names))
        top_idx = order[:, :top_k]
        top_scores = np.take_along_axis(corr_matrix, top_idx, axis=1)

        confidence_scores = corr_matrix[np.arange(n_cells), order[:, 0]]

        ct_array = np.array(ct_names, dtype=object)
        top3_predictions = np.array(
            [",".join(row) for row in ct_array[top_idx]], dtype=object
        )

        # Shannon entropy of the normalised top-3 scores, computed directly rather than
        # via scipy so it stays vectorised. scipy.stats.entropy normalises internally and
        # uses the natural log; both are reproduced here.
        totals = top_scores.sum(axis=1)
        positive = totals > 0
        entropy_scores = np.full(n_cells, np.log(3))  # max entropy, as before
        if np.any(positive):
            probs = top_scores[positive] / totals[positive, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                terms = np.where(probs > 0, probs * np.log(probs), 0.0)
            entropy_scores[positive] = -terms.sum(axis=1)

        return confidence_scores, top3_predictions, entropy_scores

    def _create_annotation_ir(
        self,
        reference_markers: Optional[Dict[str, List[str]]] = None,
        # Required in practice: the caller resolves the real cluster column so the
        # exported notebook does not assume a column the writer may not create.
        cluster_key: Optional[str] = None,
    ) -> AnalysisStep:
        """Create AnalysisStep IR for cell type annotation."""

        # Use the service implementation in the template rather than maintaining
        # a second copy of its confidence-scoring algorithm. This keeps replayed
        # notebooks aligned with the code that produced the annotations.
        code_template = """
# Cell type annotation with confidence scoring
from lobster.services.analysis.enhanced_singlecell_service import (
    EnhancedSingleCellService,
)

# Define marker genes (user-provided or default)
reference_markers = {{ reference_markers }}

adata, _annotation_stats, _annotation_ir = EnhancedSingleCellService().annotate_cell_types(
    adata,
    cluster_key={{ cluster_key | repr }},
    reference_markers=reference_markers,
)

# `cluster_key` is interpolated on the call above; annotate_cell_types does NOT
# return it in its stats dict, which holds analysis_type, markers_used,
# n_marker_sets, n_clusters, n_cell_types_identified, cluster_to_celltype,
# cell_type_counts, marker_scores and a quality breakdown. Reading it from there
# raised KeyError and aborted the replay at this stage.
print(f"Annotated {adata.obs['cell_type'].nunique()} cell types "
      + "on '" + str({{ cluster_key | repr }}) + "'")

# Results stored in:
# - adata.obs['cell_type']: Assigned cell type
# - adata.obs['cell_type_confidence']: Correlation score (0-1)
# - adata.obs['cell_type_top3']: Top 3 predictions
# - adata.obs['annotation_entropy']: Shannon entropy
# - adata.obs['annotation_quality']: 'high', 'medium', 'low'
"""

        return AnalysisStep(
            operation="annotate_cell_types_with_confidence",
            tool_name="EnhancedSingleCellService.annotate_cell_types",
            description="Manual cell type annotation using marker genes with per-cell confidence scoring",
            library="scanpy + scipy",
            code_template=code_template,
            imports=[
                "import scanpy as sc",
                "import numpy as np",
                "from scipy.stats import pearsonr, entropy",
            ],
            parameters={
                "reference_markers": reference_markers,
                "cluster_key": cluster_key,
            },
            parameter_schema={
                "reference_markers": {
                    "type": "dict",
                    "description": "Marker genes per cell type",
                    "required": False,
                },
                "cluster_key": {
                    "type": "string",
                    "description": "Column in .obs containing cluster assignments",
                },
            },
            input_entities=["adata"],
            output_entities=["adata_annotated"],
        )

    # =========================================================================
    # TODO: CellTypist Integration (Scheduled Q2 2025)
    # =========================================================================
    #
    # CellTypist is an industry-standard automated cell type annotation tool
    # offering 45+ pretrained models across tissues, species, and disease states.
    #
    # INSTALLATION:
    #   pip install celltypist
    #
    # MODEL MANAGEMENT:
    #   import celltypist
    #   celltypist.models.download_models()  # Download all models (~2GB)
    #   celltypist.models.models_description()  # List available models
    #
    # CLASSIFICATION WORKFLOW:
    #   1. Preprocess: Log-normalize counts (scanpy.pp.normalize_total + log1p)
    #   2. Run: celltypist.annotate(adata, model='Immune_All_Low.pkl')
    #   3. Post-process: Majority voting and over-clustering refinement
    #
    # INTEGRATION POINTS:
    #   - Add automated annotation as alternative to marker-based approach
    #   - Support custom model training from user-provided references
    #   - Merge CellTypist predictions with manual annotations
    #   - Compare confidence: manual marker scores vs CellTypist probabilities
    #   - Enable ensemble strategies (marker + classifier consensus)
    #
    # PERFORMANCE CONSIDERATIONS:
    #   - CellTypist requires log-normalized data (not raw counts)
    #   - Models are tissue/dataset-specific (validate applicability)
    #   - Majority voting requires over-clustering parameter tuning
    #   - Large datasets (>100K cells) may need batch processing
    #
    # RECOMMENDED MODELS BY TISSUE:
    #   - PBMC/Immune: Immune_All_Low.pkl, Immune_All_High.pkl
    #   - Pancreas: Pancreas.pkl
    #   - Lung: Healthy_COVID19_PBMC.pkl (if immune cells present)
    #   - Custom: Train with celltypist.train(...)
    #
    # REFERENCES:
    #   - Paper: Domínguez Conde et al., Science 2022
    #   - Docs: https://www.celltypist.org/
    #   - GitHub: https://github.com/Teichlab/celltypist
    #
    # SCHEDULED TIMELINE: Q2 2025
    # =========================================================================

    def annotate_with_celltypist(
        self,
        adata: anndata.AnnData,
        model: str = "Immune_All_Low.pkl",
        majority_voting: bool = False,
        over_clustering: bool = False,
        confidence_threshold: float = 0.5,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], Any]:
        """
        Annotate cell types using CellTypist automated classification.

        **Status: Not Yet Implemented - Scheduled for Q2 2025**

        CellTypist uses pretrained logistic regression models to classify cells
        based on their transcriptomic profiles. This method will provide automated
        annotation as an alternative or complement to marker-based approaches.

        Args:
            adata: AnnData object with log-normalized expression data
            model: Name of pretrained CellTypist model or path to custom model
            majority_voting: Apply majority voting to refine predictions
            over_clustering: Perform over-clustering before majority voting
            confidence_threshold: Minimum confidence score for high-quality predictions

        Returns:
            Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
                - AnnData with CellTypist predictions in .obs['celltypist_cell_type']
                - Statistics dictionary with prediction confidence and quality metrics
                - AnalysisStep for provenance tracking and notebook export

        Raises:
            NotImplementedError: This feature is scheduled for Q2 2025

        Future Implementation Notes:
            - Will add .obs['celltypist_cell_type'] (predicted cell types)
            - Will add .obs['celltypist_conf_score'] (per-cell confidence)
            - Will add .obs['celltypist_over_clustering'] (if enabled)
            - Will support both pretrained and custom models
            - Will integrate with existing marker-based annotation workflow
            - Will provide comparison metrics vs manual annotations

        Example Usage (Post-Implementation):
            >>> service = EnhancedSingleCellService()
            >>> adata_ann, stats, ir = service.annotate_with_celltypist(
            ...     adata,
            ...     model="Immune_All_Low.pkl",
            ...     majority_voting=True,
            ...     confidence_threshold=0.7
            ... )
            >>> print(stats['n_high_confidence'])  # cells above threshold
        """
        raise NotImplementedError(
            "CellTypist integration is scheduled for Q2 2025. "
            "This feature will enable automated cell type annotation using "
            "pretrained classifier models. Use annotate_cell_types() for "
            "marker-based annotation in the meantime.\n\n"
            "Required dependencies (not yet installed):\n"
            "  - celltypist>=1.6.0\n"
            "  - Compatible pretrained models\n\n"
            "For more information, see: https://www.celltypist.org/"
        )

    def find_marker_genes(
        self,
        adata: anndata.AnnData,
        groupby: str = "leiden",
        groups: Optional[List[str]] = None,
        method: str = "wilcoxon",
        n_genes: int = 25,
        min_fold_change: float = 1.5,
        min_pct: float = 0.25,
        max_out_pct: float = 0.5,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Find marker genes for clusters or cell types with specificity filtering.

        Args:
            adata: AnnData object with clustering/annotation results
            groupby: Column name to group by ('leiden', 'cell_type', etc.)
            groups: Specific groups to analyze (None for all)
            method: Statistical method ('wilcoxon', 't-test', 'logreg')
            n_genes: Number of top marker genes per group
            min_fold_change: Minimum positive log2 fold-change (strict >; default: 1.5).
            min_pct: Minimum in-group expression fraction (strict >; default: 0.25).
            max_out_pct: Maximum out-group expression fraction (strict <; default: 0.5).

        Returns:
            Tuple containing:
            - AnnData: Original rankings and separately specificity-filtered names
            - Dict: Aligned counts, supported statistics and diagnostic flags
            - AnalysisStep: Analysis metadata and executable template (not verified)

        Raises:
            SingleCellError: If marker gene detection fails
        """
        try:
            logger.info(f"Finding marker genes grouped by: {groupby}")

            # Validate input
            if groupby not in adata.obs.columns:
                raise SingleCellError(
                    f"Group column '{groupby}' not found in observations"
                )

            # Create working copy; with .raw present, .X is attached after ranking.
            defer_x_copy = _can_defer_x_copy(adata)
            adata_markers = _copy_without_x(adata) if defer_x_copy else adata.copy()

            # Ensure X and raw.X are float for log fold-change computation.
            # Integer sparse matrices cause ufunc 'log' errors in scanpy's
            # rank_genes_groups. Cast the sparse .data array in-place to
            # avoid duplicating the full matrix structure.
            import scipy.sparse as sp

            if defer_x_copy:
                pass  # .X is float already (checked by _can_defer_x_copy)
            elif sp.issparse(adata_markers.X):
                if adata_markers.X.dtype not in (np.float32, np.float64):
                    adata_markers.X.data = adata_markers.X.data.astype(
                        np.float32, copy=False
                    )
            elif adata_markers.X.dtype not in (np.float32, np.float64):
                adata_markers.X = adata_markers.X.astype(np.float32)

            if adata_markers.raw is not None:
                raw_X = adata_markers.raw.X
                if sp.issparse(raw_X):
                    if raw_X.dtype not in (np.float32, np.float64):
                        raw_X.data = raw_X.data.astype(np.float32, copy=False)
                elif raw_X.dtype not in (np.float32, np.float64):
                    raw_adata = adata_markers.raw.to_adata()
                    raw_adata.X = raw_adata.X.astype(np.float32)
                    adata_markers.raw = raw_adata

            # rank_genes_groups must run on log-normalized values.
            # Wilcoxon/t-test log fold-changes are computed as a difference of
            # means on whatever matrix is passed, so on raw counts the ranking is
            # dominated by sequencing depth and highly expressed genes, and the
            # reported logFC is not a log fold-change at all. Scanpy only warns
            # ("It seems you use rank_genes_groups on the raw count data"), and
            # the warning went to the child log where it was not acted on.
            #
            # use_raw was also hardcoded True, which fails outright when .raw is
            # unset; it now follows whether .raw actually exists.
            use_raw = adata_markers.raw is not None
            matrix_used = adata_markers.raw.X if use_raw else adata_markers.X

            if _looks_like_raw_counts(matrix_used):
                target = ".raw.X" if use_raw else ".X"
                logger.warning(
                    f"Marker gene ranking received raw counts in {target}; "
                    f"normalizing and log1p-transforming before ranking. "
                    f"Ranking raw counts produces depth-driven marker sets."
                )
                if use_raw:
                    # Log-normalize .raw in place of itself so the full gene
                    # universe is preserved — that is the point of .raw.
                    raw_adata = adata_markers.raw.to_adata()
                    sc.pp.normalize_total(raw_adata, target_sum=1e4)
                    sc.pp.log1p(raw_adata)
                    adata_markers.raw = raw_adata
                else:
                    sc.pp.normalize_total(adata_markers, target_sum=1e4)
                    sc.pp.log1p(adata_markers)

            # Run differential expression analysis
            # Note: Only pass 'groups' parameter if explicitly set (not None)
            # Scanpy distinguishes between "parameter not provided" vs "parameter=None"
            # When groups=None is explicitly passed, scanpy's legacy_api_wrap fails
            result_keys = {
                "original": "rank_genes_groups",
                "filtered": "rank_genes_groups_filtered",
                "displayed": "rank_genes_groups_filtered",
            }
            scanpy_kwargs = {
                "groupby": groupby,
                "method": method,
                "n_genes": n_genes,
                "use_raw": use_raw,
                "key_added": result_keys["original"],
            }

            if groups is not None:
                scanpy_kwargs["groups"] = groups

            # A shared (read-only) .raw.X passes Scanpy's no-op eliminate_zeros().
            shared_raw = (
                adata_markers.raw.X
                if adata_markers.raw is not None and is_read_only(adata_markers.raw.X)
                else None
            )
            with skip_noop_eliminate_zeros(shared_raw):
                _rank_marker_genes(adata_markers, **scanpy_kwargs)

            # Apply post-hoc filtering for marker specificity
            logger.info(
                f"Applying DEG filtering: min_fold_change={min_fold_change}, "
                f"min_pct={min_pct}, max_out_pct={max_out_pct}"
            )

            # Count only usable returned ranking slots, not the tested gene universe.
            original_report = self._marker_result_report(
                adata_markers, result_keys["original"]
            )
            pre_filter_counts = original_report["counts"]

            # Bind the already-established native keys; scientific defaults unchanged.
            with skip_noop_eliminate_zeros(shared_raw):
                _filter_marker_rankings(
                    adata_markers,
                    key=result_keys["original"],
                    key_added=result_keys["filtered"],
                    min_fold_change=min_fold_change,
                    min_in_group_fraction=min_pct,
                    max_out_group_fraction=max_out_pct,
                )
            filtered_report = self._marker_result_report(
                adata_markers, result_keys["filtered"]
            )
            if filtered_report["groups"] != original_report["groups"]:
                raise SingleCellError(
                    "Original and filtered marker groups do not align"
                )
            post_filter_counts = filtered_report["counts"]
            filtered_counts = {
                group: pre_filter_counts[group] - post_filter_counts[group]
                for group in original_report["groups"]
            }
            logger.info(
                f"Filtering complete: "
                f"{sum(filtered_counts.values())} ranked slots removed across executed groups"
            )

            # Scientific missing-name masks are used BEFORE write-safe name repair.
            marker_genes_df = self._extract_marker_genes(adata_markers, groupby)
            executed_groups = original_report["groups"]
            n_groups = len(executed_groups)
            filter_semantics = {
                "log2fc": {"operator": ">", "threshold": min_fold_change},
                "in_group_fraction": {"operator": ">", "threshold": min_pct},
                "out_group_fraction": {"operator": "<", "threshold": max_out_pct},
                "compare_abs": False,
                "fdr_filter_applied": False,
            }
            marker_stats = {
                "analysis_type": "marker_gene_analysis",
                "groupby": groupby,
                "method": method,
                "n_genes": n_genes,
                "result_keys": result_keys,
                "groups_requested": list(groups) if groups is not None else None,
                "filtering_params": {
                    "min_fold_change": min_fold_change,
                    "min_pct": min_pct,
                    "max_out_pct": max_out_pct,
                },
                "filter_semantics": filter_semantics,
                "statistic_warnings": {
                    "extreme_log2fc_threshold": EXTREME_LOG2FC_THRESHOLD,
                    "extreme_log2fc_operator": ">=",
                    "threshold_status": "provisional_threshold",
                    "original": original_report["diagnostics"],
                    "filtered": filtered_report["diagnostics"],
                },
                "pre_filter_counts": pre_filter_counts,
                "post_filter_counts": post_filter_counts,
                "filtered_counts": filtered_counts,
                "total_genes_filtered": sum(filtered_counts.values()),
                "n_groups": n_groups,
                "groups_analyzed": executed_groups,
                "has_marker_results": result_keys["displayed"] in adata_markers.uns,
                "marker_genes_df_shape": marker_genes_df.shape,
                "top_markers_per_group": {
                    group: marker_genes_df.loc[marker_genes_df["group"] == group]
                    .drop(columns="group")
                    .to_dict("records")
                    for group in executed_groups
                },
            }

            logger.info(
                f"Marker gene analysis completed for {n_groups} groups using {method} method"
            )

            # Representation only, after existing count/extraction decisions.
            # Missing filtered-name slots must be native-write-safe; ranking
            # selection, thresholds, numeric results and source state stay as is.
            repair_marker_names(adata_markers)

            # Create IR for provenance tracking
            ir = self._create_marker_genes_ir(
                groupby=groupby,
                groups=groups,
                method=method,
                n_genes=n_genes,
                min_fold_change=min_fold_change,
                min_pct=min_pct,
                max_out_pct=max_out_pct,
                groups_analyzed=executed_groups,
            )

            if defer_x_copy:
                # A frozen (shared, read-only) .X is reused, not copied.
                adata_markers.X = (
                    _frozen_alias(adata.X) if is_read_only(adata.X) else adata.X.copy()
                )

            return adata_markers, marker_stats, ir

        except Exception as e:
            logger.exception(f"Error finding marker genes: {e}")
            raise SingleCellError(f"Marker gene analysis failed: {str(e)}")

    def _create_marker_genes_ir(
        self,
        groupby: str,
        method: str,
        n_genes: int,
        min_fold_change: float,
        min_pct: float,
        max_out_pct: float,
        groups: Optional[List[str]] = None,
        groups_analyzed: Optional[List[str]] = None,
    ) -> AnalysisStep:
        """Create AnalysisStep IR for marker gene detection with filtering.

        ``groups`` restricts which groups are compared (and their order); it is
        passed only when the session passed it, as the service does.
        """

        code_template = """
# Marker gene detection with specificity filtering
import anndata
import scanpy as sc
from scipy import sparse

# Rank on .raw when it exists (Scanpy's use_raw default).
marker_use_raw = adata.raw is not None
marker_matrix = adata.raw.X if marker_use_raw else adata.X
# Scanpy's filter counts detections with getnnz(), which scipy sparse arrays lack:
# run both steps on a sparse-matrix view of the same buffers.
marker_sparse_array = isinstance(marker_matrix, (sparse.csr_array, sparse.csc_array))
if marker_sparse_array:
    marker_view = (
        sparse.csr_matrix(marker_matrix, copy=False)
        if marker_matrix.format == "csr"
        else sparse.csc_matrix(marker_matrix, copy=False)
    )
    if marker_use_raw:
        adata.raw = anndata.AnnData(
            X=marker_view, var=adata.raw.var, varm=adata.raw.varm
        )
    else:
        adata.X = marker_view

# Step 1: Rank genes by differential expression. Detection fractions come from the
# ranking only where they equal the filter's own count (no duplicate sparse entries).
sc.tl.rank_genes_groups(
    adata,
    groupby={{ groupby | string | repr }},
    method={{ method | string | repr }},
    n_genes={{ n_genes }},
    key_added={{ result_keys.original | repr }},
{%- if groups is not none %}
    groups={{ groups | repr }},
{%- endif %}
    pts=not sparse.issparse(marker_matrix) or marker_matrix.has_canonical_format,
)

# Step 2: Filter for marker specificity
sc.tl.filter_rank_genes_groups(
    adata,
    key={{ result_keys.original | repr }},
    key_added={{ result_keys.filtered | repr }},
    min_fold_change={{ min_fold_change }},     # Strict positive log2FC > threshold
    min_in_group_fraction={{ min_pct }},       # Strict in-group fraction > threshold
    max_out_group_fraction={{ max_out_pct }},  # Strict out-group fraction < threshold
)
for marker_key in ({{ result_keys.original | repr }}, {{ result_keys.filtered | repr }}):
    adata.uns[marker_key].pop("pts", None)
    adata.uns[marker_key].pop("pts_rest", None)
if marker_sparse_array:  # back to the original sparse-array type
    if marker_use_raw:
        adata.raw = anndata.AnnData(
            X=type(marker_matrix)(adata.raw.X, copy=False),
            var=adata.raw.var,
            varm=adata.raw.varm,
        )
    else:
        adata.X = type(marker_matrix)(adata.X, copy=False)

# Step 3: Write-safe missing-name representation (numeric NaNs unchanged)
repair_marker_names(adata)

# Original rankings: adata.uns['rank_genes_groups']
# Specificity-filtered names/display selection: adata.uns['rank_genes_groups_filtered']
# Select nonempty names first; scores/pvals/pvals_adj/logfoldchanges retain rank positions.
# Absent statistics are NOT COMPUTED, not zero discoveries (e.g. logreg p-values).
# Specificity filtering applies no FDR criterion; these are not automatically significant.
# Finite abs(log2FC) >= {{ extreme_log2fc_threshold }} is flagged as a diagnostic only.
# Nonfinite statistics are flagged separately; no clipping or reranking.
# Cell-level rankings do not establish patient/condition effects from single-donor cells.
# Missing name slots are empty text for H5AD writing; numeric NaNs remain unchanged.
"""

        return AnalysisStep(
            operation="find_marker_genes_with_filtering",
            tool_name="EnhancedSingleCellService.find_marker_genes",
            description=f"Differential expression analysis with post-hoc filtering (method: {method})",
            library="scanpy",
            code_template=code_template,
            imports=[
                "import anndata",
                "import scanpy as sc",
                "from scipy import sparse",
                "from lobster.core.utils.h5ad_utils import repair_marker_names",
            ],
            parameters={
                "groupby": groupby,
                "groups": list(groups) if groups is not None else None,
                "groups_analyzed": (
                    list(groups_analyzed) if groups_analyzed is not None else None
                ),
                "result_keys": {
                    "original": "rank_genes_groups",
                    "filtered": "rank_genes_groups_filtered",
                    "displayed": "rank_genes_groups_filtered",
                },
                "extreme_log2fc_threshold": EXTREME_LOG2FC_THRESHOLD,
                "extreme_log2fc_operator": ">=",
                "extreme_log2fc_threshold_status": "provisional_threshold",
                "method": method,
                "n_genes": n_genes,
                "min_fold_change": min_fold_change,
                "min_pct": min_pct,
                "max_out_pct": max_out_pct,
            },
            parameter_schema={
                "groupby": {
                    "type": "string",
                    "description": "Column in .obs for grouping",
                    "default": "leiden",
                },
                "method": {
                    "type": "string",
                    "description": "DE test method",
                    "default": "wilcoxon",
                    "enum": ["wilcoxon", "t-test", "logreg"],
                },
                "n_genes": {
                    "type": "integer",
                    "description": "Number of top genes to rank",
                    "default": 25,
                },
                "min_fold_change": {
                    "type": "number",
                    "description": "Minimum positive log2 fold-change (strict >; not linear fold-change)",
                    "default": 1.5,
                },
                "min_pct": {
                    "type": "number",
                    "description": "Minimum in-group expression fraction",
                    "default": 0.25,
                },
                "max_out_pct": {
                    "type": "number",
                    "description": "Maximum out-group expression fraction",
                    "default": 0.5,
                },
            },
            input_entities=["adata"],
            output_entities=["adata_with_markers"],
        )

    def _calculate_marker_scores_from_adata(
        self,
        adata: anndata.AnnData,
        markers: Dict[str, List[str]],
        # Resolved by the caller — no 'leiden' default to fall back to.
        cluster_key: Optional[str] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate marker gene scores for each cluster from AnnData object.

        Args:
            adata: AnnData object with clustering results
            markers: Dictionary of cell type markers
            cluster_key: Column in .obs containing cluster assignments

        Returns:
            Dict[str, Dict[str, float]]: Cluster scores for each cell type
        """
        logger.info("Calculating marker scores from AnnData")

        cluster_key = resolve_cluster_key(adata, cluster_key)

        # Ensure unique names to prevent reindexing errors
        if not adata.obs_names.is_unique:
            logger.warning("Non-unique observation indices detected. Making unique.")
            adata.obs_names_make_unique()

        if not adata.var_names.is_unique:
            logger.warning("Non-unique variable names detected. Making unique.")
            adata.var_names_make_unique()

        cluster_scores = {}

        # Get unique clusters
        unique_clusters = adata.obs[cluster_key].astype(str).unique()

        for cluster in unique_clusters:
            cluster_scores[cluster] = {}
            cluster_cells = adata.obs[cluster_key].astype(str) == cluster

            for cell_type, marker_genes in markers.items():
                # Find available markers in the dataset
                available_markers = [
                    gene for gene in marker_genes if gene in adata.var_names
                ]

                if available_markers:
                    try:
                        # Calculate mean expression of markers in this cluster
                        subset = adata[cluster_cells, available_markers]

                        if subset.shape[0] > 0:  # Check if any cells match
                            if hasattr(subset.X, "toarray"):
                                marker_expression = subset.X.toarray().mean(axis=0)
                            else:
                                marker_expression = subset.X.mean(axis=0)

                            # Calculate score as mean of available markers
                            score = float(np.mean(marker_expression))
                            cluster_scores[cluster][cell_type] = score
                        else:
                            cluster_scores[cluster][cell_type] = 0.0
                    except Exception as e:
                        logger.warning(
                            f"Error calculating marker score for cluster {cluster}, cell type {cell_type}: {e}"
                        )
                        cluster_scores[cluster][cell_type] = 0.0
                else:
                    cluster_scores[cluster][cell_type] = 0.0

        logger.info(f"Calculated marker scores for {len(unique_clusters)} clusters")
        return cluster_scores

    def _create_doublet_plot(
        self, doublet_scores: np.ndarray, predicted_doublets: np.ndarray
    ) -> go.Figure:
        """Create doublet score distribution plot."""
        fig = go.Figure()

        # Histogram of doublet scores
        fig.add_trace(
            go.Histogram(x=doublet_scores, nbinsx=50, name="All cells", opacity=0.7)
        )

        # Highlight predicted doublets
        doublet_scores_filtered = doublet_scores[predicted_doublets]
        if len(doublet_scores_filtered) > 0:
            fig.add_trace(
                go.Histogram(
                    x=doublet_scores_filtered,
                    nbinsx=50,
                    name="Predicted doublets",
                    opacity=0.7,
                )
            )

        fig.update_layout(
            title="Doublet Score Distribution",
            xaxis_title="Doublet Score",
            yaxis_title="Number of Cells",
            barmode="overlay",
            height=400,
        )

        return fig

    def _create_annotation_plot(
        self, cluster_annotations: Dict[str, Dict[str, float]]
    ) -> go.Figure:
        """Create cluster annotation heatmap."""
        clusters = list(cluster_annotations.keys())
        cell_types = list(list(cluster_annotations.values())[0].keys())

        # Create score matrix
        score_matrix = []
        for cell_type in cell_types:
            scores = [cluster_annotations[cluster][cell_type] for cluster in clusters]
            score_matrix.append(scores)

        fig = go.Figure(
            data=go.Heatmap(
                z=score_matrix,
                x=[f"Cluster {c}" for c in clusters],
                y=cell_types,
                colorscale="Viridis",
                colorbar=dict(title="Marker Score"),
            )
        )

        fig.update_layout(
            title="Cell Type Marker Scores by Cluster",
            xaxis_title="Clusters",
            yaxis_title="Cell Types",
            height=500,
        )

        return fig

    def _marker_result_report(self, adata, results_key: str) -> Dict[str, Any]:
        """Describe existing result slots only; never mutate or recompute statistics."""
        result = adata.uns.get(results_key)
        if not isinstance(result, dict) or "names" not in result:
            raise SingleCellError(f"Marker result '{results_key}' is unavailable")
        names = result["names"]
        groups = list(names.dtype.names or ())
        if not groups:
            raise SingleCellError(f"Marker result '{results_key}' has no group fields")
        fields = {
            "score": "scores",
            "pval": "pvals",
            "padj": "pvals_adj",
            "log2fc": "logfoldchanges",
        }
        counts, diagnostics, rows = {}, {}, []
        for group in groups:
            values = {}
            for label, field in fields.items():
                array = result.get(field)
                if array is None or group not in (array.dtype.names or ()):
                    values[label] = None
                else:
                    if len(array[group]) != len(names[group]):
                        raise SingleCellError(
                            "Marker name and statistic slots do not align"
                        )
                    values[label] = array[group]
            diagnostic = {
                "extreme_log2fc": 0,
                "non_finite": {label: 0 for label in fields},
                "absent_statistics": [
                    label for label in fields if values[label] is None
                ],
            }
            counts[group] = 0
            for position, name in enumerate(names[group]):
                if pd.isna(name) or name == "":
                    continue
                counts[group] += 1
                row = {"gene": name, "group": group, "flags": []}
                for label, array in values.items():
                    if array is None:
                        row[label] = None
                        row["flags"].append(f"{label}_absent")
                        continue
                    value = float(array[position])
                    row[label] = value
                    if not np.isfinite(value):
                        diagnostic["non_finite"][label] += 1
                        row["flags"].append(f"{label}_non_finite")
                    elif label == "log2fc" and abs(value) >= EXTREME_LOG2FC_THRESHOLD:
                        diagnostic["extreme_log2fc"] += 1
                        row["flags"].append("extreme_log2fc")
                rows.append(row)
            diagnostics[group] = diagnostic
        return {
            "groups": groups,
            "counts": counts,
            "diagnostics": diagnostics,
            "rows": rows,
        }

    def _extract_marker_genes(self, adata, group_name: str) -> pd.DataFrame:
        """Mask filtered names first, then display top10 aligned rows per group."""
        report = self._marker_result_report(adata, "rank_genes_groups_filtered")
        records = []
        for group in report["groups"]:
            records.extend(
                [row for row in report["rows"] if row["group"] == group][:10]
            )
        columns = ["gene", "score", "pval", "group", "padj", "log2fc", "flags"]
        frame = pd.DataFrame(records, columns=columns)
        # Keep genuinely absent statistics None; do not convert them into numeric NaN.
        # Nonfinite supported values remain nonfinite in the derived table and source.
        for label in ("score", "pval", "padj", "log2fc"):
            if any(row[label] is None for row in records):
                frame[label] = pd.Series([row[label] for row in records], dtype=object)
        return frame

    def _create_marker_gene_plot(self, marker_genes_df: pd.DataFrame) -> go.Figure:
        """Create marker gene expression plot."""
        if marker_genes_df.empty:
            return go.Figure().add_annotation(text="No marker genes to display")

        # Take top genes from each group
        top_genes = marker_genes_df.groupby("group").head(5)

        fig = px.bar(
            top_genes,
            x="score",
            y="gene",
            color="group",
            title="Top Marker Genes by Group",
            labels={"score": "Expression Score", "gene": "Gene"},
            height=500,
            orientation="h",
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"}, margin=dict(l=100)
        )

        return fig

    def run_pathway_enrichment(
        self,
        adata: anndata.AnnData,
        marker_genes: Optional[List[str]] = None,
        # Resolve the cluster key from the available observations when omitted.
        cluster_key: Optional[str] = None,
        databases: Optional[List[str]] = None,
        p_value_threshold: float = 0.05,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Run pathway enrichment on marker genes or DE results using gseapy.

        Uses real GO, KEGG, and Reactome databases via PathwayEnrichmentService.

        Args:
            adata: AnnData object with single-cell data
            marker_genes: List of marker genes (auto-extracts from adata if None)
            cluster_key: Cluster label key in adata.obs (for auto-extraction)
            databases: List of databases to query (defaults to GO + KEGG)
            p_value_threshold: Significance threshold for adjusted p-value

        Returns:
            Tuple of (adata_with_results, stats_dict, analysis_ir)

        Raises:
            SingleCellError: If pathway enrichment fails or feature not available

        Note:
            Pathway enrichment is a PREMIUM feature requiring the full Lobster package.
            In the FREE tier (lobster-local), this method will raise an error with upgrade instructions.
        """
        # Check if pathway enrichment is available (PREMIUM feature)
        if not PATHWAY_ENRICHMENT_AVAILABLE:
            raise SingleCellError(
                "Pathway enrichment is a PREMIUM feature.\n\n"
                "This feature requires the full Lobster package with pathway analysis support.\n"
                "To use pathway enrichment:\n"
                "  1. Upgrade to Lobster Premium: pip install lobster-ai[premium]\n"
                "  2. Or contact sales@omics-os.com for enterprise options\n\n"
                "Alternative: Use external tools like gseapy directly on your marker genes."
            )

        try:
            logger.info("Running pathway enrichment on marker genes")

            # Auto-extract marker genes if not provided
            if marker_genes is None:
                cluster_key = resolve_cluster_key(adata, cluster_key)
                marker_genes = self._extract_marker_gene_list(adata, cluster_key)
                logger.info(f"Auto-extracted {len(marker_genes)} marker genes")

            # Delegate to PathwayEnrichmentService
            pathway_service = PathwayEnrichmentService()

            # Default to GO + KEGG if no databases specified
            if databases is None:
                databases = ["GO_Biological_Process_2023", "KEGG_2021_Human"]

            # Perform enrichment
            adata_enriched, enrichment_stats, ir = (
                pathway_service.over_representation_analysis(
                    adata=adata,
                    gene_list=marker_genes,
                    databases=databases,
                    organism="human",
                    p_value_threshold=p_value_threshold,
                    store_in_uns=True,
                )
            )

            logger.info(
                f"Pathway enrichment completed: {enrichment_stats['n_significant_pathways']} significant pathways"
            )

            return adata_enriched, enrichment_stats, ir

        except Exception as e:
            # Handle PathwayEnrichmentError specifically if available
            if PathwayEnrichmentError is not None and isinstance(
                e, PathwayEnrichmentError
            ):
                logger.exception(f"Pathway enrichment error: {e}")
                raise SingleCellError(f"Pathway enrichment failed: {str(e)}")
            logger.exception(f"Unexpected error in pathway enrichment: {e}")
            raise SingleCellError(f"Pathway enrichment failed: {str(e)}")

    def _extract_marker_gene_list(
        self, adata: anndata.AnnData, cluster_key: str, top_n: int = 50
    ) -> List[str]:
        """
        Extract top marker genes from Scanpy's rank_genes_groups results as a list.

        Args:
            adata: AnnData with rank_genes_groups results
            cluster_key: Cluster label key
            top_n: Number of top genes per cluster

        Returns:
            List of unique marker gene symbols
        """
        marker_genes = []

        # Check if rank_genes_groups was run
        if "rank_genes_groups" in adata.uns:
            # Extract top genes per cluster
            result = adata.uns["rank_genes_groups"]
            groups = result["names"].dtype.names  # Cluster names

            for group in groups:
                # Get top N genes for this cluster
                genes = result["names"][group][:top_n]
                marker_genes.extend(genes)

            # Deduplicate
            marker_genes = list(set(marker_genes))
            logger.info(
                f"Extracted {len(marker_genes)} unique markers from {len(groups)} clusters"
            )

        else:
            # Fallback: use highly variable genes
            logger.warning(
                "No rank_genes_groups found. Using highly_variable_genes as fallback."
            )
            if "highly_variable" in adata.var.columns:
                marker_genes = adata.var_names[adata.var["highly_variable"]].tolist()[
                    :500
                ]
            else:
                # Last resort: use all genes (not recommended)
                logger.warning(
                    "No highly variable genes found. Using all genes (not optimal)."
                )
                marker_genes = adata.var_names.tolist()[:500]

        return marker_genes

    def _create_pathway_plot(self, pathway_results: List[Dict[str, Any]]) -> go.Figure:
        """Create pathway enrichment plot."""
        pathways = [p["pathway"] for p in pathway_results]
        p_values = [-np.log10(p["p_value"]) for p in pathway_results]

        fig = go.Figure(
            data=go.Bar(
                x=p_values,
                y=pathways,
                orientation="h",
                marker=dict(
                    color=p_values,
                    colorscale="Viridis",
                    colorbar=dict(title="-Log10 P-value"),
                ),
            )
        )

        fig.update_layout(
            title="Pathway Enrichment Analysis",
            xaxis_title="-Log10 P-value",
            yaxis_title="Pathways",
            height=400,
            margin=dict(l=200),
        )

        return fig

    def _format_cell_type_counts(self, cell_type_counts: Dict[str, int]) -> str:
        """Format cell type counts for display."""
        formatted = []
        for cell_type, count in sorted(
            cell_type_counts.items(), key=lambda x: x[1], reverse=True
        ):
            formatted.append(f"- {cell_type}: {count} cells")
        return "\n".join(formatted)

    def _format_cluster_annotations(self, cluster_annotations: Dict[str, str]) -> str:
        """Format cluster annotations for display."""
        formatted = []
        for cluster, cell_type in sorted(cluster_annotations.items()):
            formatted.append(f"- Cluster {cluster}: {cell_type}")
        return "\n".join(formatted)

    def _format_marker_genes(self, marker_genes_df: pd.DataFrame, n: int = 10) -> str:
        """Format marker genes for display."""
        if marker_genes_df.empty:
            return "No marker genes found"

        formatted = []
        for group in marker_genes_df["group"].unique():
            group_genes = marker_genes_df[marker_genes_df["group"] == group].head(5)
            formatted.append(f"\n**{group}:**")
            for _, row in group_genes.iterrows():
                formatted.append(f"- {row['gene']}: score={row['score']:.2f}")

        return "\n".join(formatted)

    def _format_pathway_results(
        self, pathway_results: List[Dict[str, Any]], n: int = 5
    ) -> str:
        """Format pathway results for display."""
        formatted = []
        for pathway in pathway_results[:n]:
            formatted.append(
                f"- {pathway['pathway']}: p={pathway['p_value']:.2e}, genes={pathway['genes']}"
            )
        return "\n".join(formatted)
