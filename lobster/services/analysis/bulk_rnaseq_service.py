"""
Bulk RNA-seq analysis service.

This service provides methods for analyzing bulk RNA-seq data including
quality control, quantification, and differential expression analysis.

Cross-package dependency:
    This service imports DifferentialFormulaService from lobster-transcriptomics.
    The import uses PEP 420 namespace merging - differential_formula_service is
    located in the lobster-transcriptomics package but importable via the unified
    lobster.services.analysis namespace.

    Required package: lobster-transcriptomics
    Install with: pip install lobster-transcriptomics
"""

import os
import subprocess  # nosec B404 - subprocess used with fixed argument lists
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import anndata
import numpy as np
import pandas as pd
from scipy import sparse

from lobster.core import FormulaError
from lobster.core.exceptions import reraise_inference_refusal
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.sparse_utils import safe_toarray
from lobster.services.analysis.pathway_enrichment_service import (
    accepted_enrichr_results,
)
from lobster.services.analysis.differential_formula_service import (
    DifferentialFormulaService,
)
from lobster.services.analysis.mann_whitney import approximate_with_ties, mann_whitney
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


class BulkRNASeqError(Exception):
    """Base exception for bulk RNA-seq operations."""

    pass


class EnrichmentUnavailableError(BulkRNASeqError):
    """Every enrichment library failed, so no result exists (a service outage)."""


class PyDESeq2Error(BulkRNASeqError):
    """Exception for pyDESeq2-related operations."""

    pass


def _shrinkage_coefficient(ds) -> Tuple[Optional[str], str]:
    """The LFC column a DeseqStats contrast tests, or None and why it cannot be shrunk.

    apeGLM shrinks one model coefficient. The contrast is that coefficient only
    when its second level is the reference level; pyDESeq2 names it after the
    design (``condition[T.treat]`` since 0.6). Shrinking it for any other contrast
    would replace the contrast's fold changes with another coefficient's.
    """
    vector = np.asarray(ds.contrast_vector, dtype=float)
    hits = np.flatnonzero(vector)
    if len(hits) == 1 and vector[hits[0]] == 1:
        return str(ds.LFC.columns[hits[0]]), ""
    factor, level1, level2 = ds.contrast
    return None, (
        f"the contrast {level1} vs {level2} is not one model coefficient "
        f"({level2} is not the reference level of {factor})"
    )


def _bh_over_finite(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values over the finite p-values only, NaN
    elsewhere. One NaN in the list made every adjusted value NaN, and statsmodels
    0.14 divides by zero on an empty list."""
    from statsmodels.stats.multitest import multipletests

    p_values = np.asarray(p_values, dtype=float)
    p_adjusted = np.full(p_values.shape, np.nan)
    finite = np.isfinite(p_values)
    if finite.any():
        p_adjusted[finite] = multipletests(p_values[finite], method="fdr_bh")[1]
    return p_adjusted


class BulkRNASeqService:
    """
    Stateless service for bulk RNA-seq analysis workflows.

    This class provides methods for quality control, quantification,
    and differential expression analysis of bulk RNA-seq data.
    """

    def __init__(self, data_manager=None, results_dir: Optional[Path] = None):
        """
        Initialize the bulk RNA-seq service with workspace-aware results storage.

        Args:
            data_manager: Optional DataManagerV2 instance for workspace context (REQUIRED if results_dir not provided)
            results_dir: Optional directory for storing analysis results

        Raises:
            ValueError: If neither results_dir nor data_manager is provided
        """
        logger.debug("Initializing stateless BulkRNASeqService")

        # Set up results directory from workspace
        if results_dir is None:
            if data_manager is None:
                raise ValueError(
                    "Either results_dir or data_manager is required. "
                    "Example: BulkRNASeqService(data_manager=data_manager)"
                )
            self.results_dir = data_manager.workspace_path / "bulk_results"
        else:
            self.results_dir = Path(results_dir)

        self.results_dir.mkdir(exist_ok=True, parents=True)

        # Initialize formula service
        self.formula_service = DifferentialFormulaService()

        logger.debug(
            f"BulkRNASeqService initialized with results_dir: {self.results_dir}"
        )

    def _convert_gene_identifiers(
        self, adata, mapping, *, scopes, fields, species
    ):
        """Apply a frozen mapping, summing only count-valued feature groups."""
        original_ids = adata.var_names.tolist()
        if set(mapping) != set(original_ids) or any(
            not isinstance(value, str) or not value for value in mapping.values()
        ):
            raise BulkRNASeqError("The frozen gene-ID mapping does not match the input features.")
        names = pd.Index([mapping[gene] for gene in original_ids])
        excess = int(names.duplicated(keep="first").sum())
        if excess > len(names) * 0.01 or excess > 50:
            raise BulkRNASeqError(
                f"Too many duplicate targets: {excess} excess rows among {len(names)} features. "
                "Check source_type before converting gene identifiers."
            )
        codes, unique_names = pd.factorize(names, sort=False)
        sizes = np.bincount(codes)
        stats = {
            "n_groups_collapsed": int(np.count_nonzero(sizes > 1)),
            "n_rows_before": len(names),
            "n_rows_after": len(unique_names),
            "dropped_var_columns": [],
            "dropped_raw_var_columns": [],
            "scope": scopes,
            "field": fields,
            "species": species,
        }
        if not excess:
            result = adata.copy()
            result.var["original_id"] = original_ids
            result.var_names = names
            return result, stats

        normalization_keys = (
            "log1p", "normalization", "normalisation", "normalization_method",
            "bulk_normalization", "pearson_residuals_normalization",
        )
        if any(key in adata.uns for key in normalization_keys):
            raise BulkRNASeqError(
                "Cannot collapse logged or normalized X. Use the original counts modality."
            )
        if len(adata.varm) or len(adata.varp):
            raise BulkRNASeqError(
                "Cannot collapse features with varm or varp annotations; their aggregation is undefined."
            )
        if adata.raw is not None:
            if not adata.raw.var_names.equals(adata.var_names):
                raise BulkRNASeqError("Cannot collapse raw: its features are not aligned with X.")
            if len(adata.raw.varm):
                raise BulkRNASeqError("Cannot collapse raw.varm annotations; their aggregation is undefined.")
        counts = adata.layers.get("counts")
        estimated = adata.uns.get("count_type") == "estimated"

        def same_values(left, right):
            if sparse.issparse(left) or sparse.issparse(right):
                return (sparse.csr_matrix(left) != sparse.csr_matrix(right)).nnz == 0
            return np.array_equal(left, right)

        if counts is not None and not same_values(adata.X, counts):
            raise BulkRNASeqError(
                "X differs from the saved counts layer. Use the original counts modality."
            )

        def require_counts(matrix, source):
            values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
            if (
                values.dtype.kind not in "biuf"
                or not np.isfinite(values).all()
                or np.any(values < 0)
            ):
                raise BulkRNASeqError(f"{source} must contain finite non-negative counts.")
            whole = values.dtype.kind in "biu" or np.equal(values, np.floor(values)).all()
            if not whole and not (
                estimated and (counts is None or same_values(matrix, counts))
            ):
                raise BulkRNASeqError(
                    f"{source} is not count-valued. Use the original counts modality, not logged or normalized values."
                )

        matrices = [("X", adata.X)] + [
            (f"layers[{name!r}]", matrix)
            for name, matrix in adata.layers.items() if name is not None
        ]
        if adata.raw is not None:
            matrices.append(("raw.X", adata.raw.X))
        for source, matrix in matrices:
            require_counts(matrix, source)

        membership = sparse.csr_matrix(
            (np.ones(len(names), dtype=np.int64), (np.arange(len(names)), codes)),
            shape=(len(names), len(unique_names)),
        )

        def aggregate(matrix):
            values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
            dtype = np.result_type(matrix.dtype, np.int64)
            if values.dtype.kind in "iu" and values.size:
                limit = (
                    np.iinfo(dtype).max if dtype.kind in "iu"
                    else 2 ** (np.finfo(dtype).nmant + 1)
                )
                # shortcut: reject a conservative integer overflow bound; use exact per-group checks if near-limit counts are needed.
                if int(values.max()) * int(sizes.max()) > limit:
                    raise BulkRNASeqError("Counts exceed the numeric range for safe feature aggregation.")
            with np.errstate(over="ignore", invalid="ignore"):
                summed = (
                    (matrix @ membership).tocsr() if sparse.issparse(matrix)
                    else np.asarray((membership.T @ np.asarray(matrix).T).T)
                )
            totals = summed.data if sparse.issparse(summed) else summed
            if not np.isfinite(totals).all() or np.any(totals < 0):
                raise BulkRNASeqError("Aggregated counts must remain finite and non-negative.")
            return summed

        first = np.unique(codes, return_index=True)[1]
        collapsed = [np.flatnonzero(codes == group) for group in np.flatnonzero(sizes > 1)]
        joined_ids = [str(original_ids[index]) for index in first]
        for group in collapsed:
            joined_ids[codes[group[0]]] = ";".join(str(original_ids[index]) for index in group)

        def converted_var(frame):
            dropped = []
            for column in frame.columns:
                if column == "original_id":
                    continue
                series = frame[column]
                if any(
                    not series.iloc[[group[0]]].reset_index(drop=True).equals(
                        series.iloc[[index]].reset_index(drop=True)
                    )
                    for group in collapsed for index in group[1:]
                ):
                    dropped.append(column)
            result = frame.iloc[first].drop(columns=dropped).copy()
            result.index = unique_names
            result["original_id"] = joined_ids
            return result, dropped

        result = adata[:, first].copy()
        result.X = aggregate(adata.X)
        # AnnData exposes X as layers[None]; only reconstruct named layers.
        for name, matrix in adata.layers.items():
            if name is not None:
                result.layers[name] = aggregate(matrix)
        result.var, stats["dropped_var_columns"] = converted_var(adata.var)
        if adata.raw is not None:
            raw = adata.raw.to_adata()[:, first].copy()
            raw.X = aggregate(adata.raw.X)
            raw.var, stats["dropped_raw_var_columns"] = converted_var(adata.raw.var)
            result.raw = raw
        return result, stats

    def run_fastqc(self, fastq_files: List[str]) -> str:
        """
        Run FastQC quality control on FASTQ files.

        Args:
            fastq_files: List of FASTQ file paths

        Returns:
            str: Analysis results summary
        """
        logger.info(f"Starting FastQC analysis on {len(fastq_files)} FASTQ files")
        logger.debug(f"Input FASTQ files: {fastq_files}")

        try:
            # Validate input files
            valid_files = []
            for file_path in fastq_files:
                if os.path.exists(file_path):
                    file_size = os.path.getsize(file_path)
                    logger.debug(f"File {file_path}: exists, size={file_size} bytes")
                    valid_files.append(file_path)
                else:
                    logger.warning(f"FASTQ file not found: {file_path}")

            if not valid_files:
                logger.error("No valid FASTQ files found for FastQC analysis")
                return "No valid FASTQ files found for analysis"

            logger.info(f"Processing {len(valid_files)} valid FASTQ files")

            # Create output directory
            qc_dir = self.results_dir / "fastqc"
            logger.debug(f"Creating FastQC output directory: {qc_dir}")
            qc_dir.mkdir(exist_ok=True)

            # Build FastQC command
            cmd = ["fastqc", "-o", str(qc_dir)] + valid_files
            logger.info(
                f"Running FastQC command: {' '.join(cmd[:3])} ... ({len(valid_files)} files)"
            )

            # Run FastQC
            result = subprocess.run(  # nosec B603 - argument list, no shell
                cmd, capture_output=True, text=True, timeout=300
            )  # 5 minute timeout

            if result.returncode != 0:
                logger.error(f"FastQC failed with return code {result.returncode}")
                logger.error(f"FastQC stderr: {result.stderr}")
                logger.debug(f"FastQC stdout: {result.stdout}")
                raise RuntimeError(f"FastQC failed: {result.stderr}")

            logger.info("FastQC completed successfully")
            logger.debug(f"FastQC stdout: {result.stdout}")

            # Parse results and create summary
            summary = self._parse_fastqc_results(qc_dir)
            logger.info(f"Generated FastQC summary: {summary}")

            return f"""FastQC Analysis Complete!

**Files Analyzed:** {len(valid_files)}
**Output Directory:** {qc_dir}

**Quality Summary:**
{summary}

Next suggested step: Run MultiQC to aggregate results or proceed with quantification using Salmon/Kallisto."""

        except subprocess.TimeoutExpired:
            logger.error("FastQC analysis timed out after 5 minutes")
            return "FastQC analysis timed out. Large files may require more time."
        except Exception as e:
            logger.exception(f"Error in FastQC analysis: {e}")
            return f"Error running FastQC: {str(e)}"

    def run_multiqc(self, input_dir: Optional[str] = None) -> str:
        """
        Run MultiQC to aggregate quality control results.

        Args:
            input_dir: Directory containing QC results

        Returns:
            str: MultiQC results summary
        """
        logger.info("Starting MultiQC analysis to aggregate QC results")

        try:
            if input_dir is None:
                input_dir = str(self.results_dir)
                logger.debug(f"Using default input directory: {input_dir}")
            else:
                logger.debug(f"Using provided input directory: {input_dir}")

            # Validate input directory
            if not os.path.exists(input_dir):
                logger.error(f"Input directory does not exist: {input_dir}")
                return f"Input directory not found: {input_dir}"

            # Check for QC files
            qc_files = []
            for ext in ["*.html", "*.txt", "*.log", "*.json"]:
                qc_files.extend(Path(input_dir).rglob(ext))
            logger.info(f"Found {len(qc_files)} potential QC files in {input_dir}")

            # Create output directory
            multiqc_dir = self.results_dir / "multiqc"
            logger.debug(f"Creating MultiQC output directory: {multiqc_dir}")
            multiqc_dir.mkdir(exist_ok=True)

            # Build MultiQC command
            cmd = ["multiqc", input_dir, "-o", str(multiqc_dir), "--force"]
            logger.info(f"Running MultiQC command: {' '.join(cmd)}")

            # Run MultiQC
            result = subprocess.run(  # nosec B603 - argument list, no shell
                cmd, capture_output=True, text=True, timeout=180
            )  # 3 minute timeout

            if result.returncode != 0:
                logger.error(f"MultiQC failed with return code {result.returncode}")
                logger.error(f"MultiQC stderr: {result.stderr}")
                logger.debug(f"MultiQC stdout: {result.stdout}")
                raise RuntimeError(f"MultiQC failed: {result.stderr}")

            logger.info("MultiQC completed successfully")
            logger.debug(f"MultiQC stdout: {result.stdout}")

            # Check if report was generated
            report_path = multiqc_dir / "multiqc_report.html"
            if report_path.exists():
                report_size = os.path.getsize(report_path)
                logger.info(
                    f"MultiQC report generated: {report_path} (size: {report_size} bytes)"
                )
            else:
                logger.warning("MultiQC report file not found after execution")

            return f"""MultiQC Analysis Complete!

**Report Generated:** {multiqc_dir}/multiqc_report.html
**Data Directory:** {multiqc_dir}/multiqc_data/

The MultiQC report aggregates all quality control metrics in an interactive HTML report.

Next suggested step: Proceed with quantification if quality looks good, or investigate problematic samples."""

        except subprocess.TimeoutExpired:
            logger.error("MultiQC analysis timed out after 3 minutes")
            return "MultiQC analysis timed out. Try with a smaller input directory."
        except Exception as e:
            logger.exception(f"Error in MultiQC analysis: {e}")
            return f"Error running MultiQC: {str(e)}"

    def run_salmon_quantification(
        self,
        fastq_files: List[str],
        index_path: Optional[str] = None,
        sample_names: Optional[List[str]] = None,
        transcriptome_index: Optional[str] = None,
    ) -> str:
        """
        Run Salmon quantification on FASTQ files.

        Args:
            fastq_files: List of FASTQ file paths
            index_path: Path to Salmon index (deprecated, use transcriptome_index)
            sample_names: Optional list of sample names
            transcriptome_index: Path to Salmon transcriptome index

        Returns:
            str: Quantification results summary
        """
        logger.info(f"Starting Salmon quantification on {len(fastq_files)} FASTQ files")

        # Handle both parameter names for backward compatibility
        if transcriptome_index is not None:
            actual_index_path = transcriptome_index
        elif index_path is not None:
            actual_index_path = index_path
        else:
            raise BulkRNASeqError(
                "Either index_path or transcriptome_index must be provided"
            )

        logger.debug(f"Index path: {actual_index_path}")
        logger.debug(f"Input files: {fastq_files}")

        try:
            # Validate index path
            if not os.path.exists(actual_index_path):
                logger.error(f"Salmon index not found: {actual_index_path}")
                return f"Salmon index not found: {actual_index_path}"

            # Validate FASTQ files
            valid_files = []
            for file_path in fastq_files:
                if os.path.exists(file_path):
                    file_size = os.path.getsize(file_path)
                    logger.debug(
                        f"FASTQ file {file_path}: exists, size={file_size} bytes"
                    )
                    valid_files.append(file_path)
                else:
                    logger.warning(f"FASTQ file not found: {file_path}")

            if not valid_files:
                logger.error("No valid FASTQ files found for Salmon quantification")
                return "No valid FASTQ files found for quantification"

            # Generate sample names if not provided
            if sample_names is None:
                sample_names = [f"sample_{i + 1}" for i in range(len(valid_files))]
                logger.debug(f"Generated sample names: {sample_names}")

            logger.info(f"Processing {len(valid_files)} samples with Salmon")

            # Create output directory
            salmon_dir = self.results_dir / "salmon"
            logger.debug(f"Creating Salmon output directory: {salmon_dir}")
            salmon_dir.mkdir(exist_ok=True)

            results = []
            failed_samples = []

            for i, (fastq_file, sample_name) in enumerate(
                zip(valid_files, sample_names)
            ):
                logger.info(
                    f"Processing sample {i + 1}/{len(valid_files)}: {sample_name}"
                )
                sample_dir = salmon_dir / sample_name

                # Build Salmon command
                cmd = [
                    "salmon",
                    "quant",
                    "-i",
                    actual_index_path,
                    "-l",
                    "A",  # Auto-detect library type
                    "-r",
                    fastq_file,
                    "-o",
                    str(sample_dir),
                    "--validateMappings",
                    "--threads",
                    "1",  # Use single thread for better logging
                ]

                logger.debug(
                    f"Running Salmon command: {' '.join(cmd[:6])} ... (full command logged)"
                )

                # Run Salmon with timeout
                result = subprocess.run(  # nosec B603 - argument list, no shell
                    cmd, capture_output=True, text=True, timeout=600
                )  # 10 minute timeout

                if result.returncode != 0:
                    logger.error(
                        f"Salmon failed for {sample_name} with return code {result.returncode}"
                    )
                    logger.error(f"Salmon stderr: {result.stderr}")
                    logger.debug(f"Salmon stdout: {result.stdout}")
                    failed_samples.append(sample_name)
                    continue

                logger.info(f"Salmon completed successfully for {sample_name}")
                logger.debug(f"Salmon stdout: {result.stdout}")

                # Verify output files
                quant_file = sample_dir / "quant.sf"
                if quant_file.exists():
                    quant_size = os.path.getsize(quant_file)
                    logger.debug(
                        f"Quantification file created: {quant_file} (size: {quant_size} bytes)"
                    )
                    results.append(sample_name)
                else:
                    logger.error(
                        f"Quantification file not found for {sample_name}: {quant_file}"
                    )
                    failed_samples.append(sample_name)

            # Load and combine quantification results
            if results:
                logger.info(
                    f"Combining quantification results from {len(results)} successful samples"
                )
                combined_data = self._combine_salmon_results(salmon_dir, results)
                logger.info(f"Combined expression matrix shape: {combined_data.shape}")

            if failed_samples:
                logger.warning(
                    f"Failed to process {len(failed_samples)} samples: {failed_samples}"
                )

            return f"""Salmon Quantification Complete!

**Samples Processed:** {len(results)}/{len(valid_files)}
**Failed Samples:** {len(failed_samples)} ({failed_samples if failed_samples else "None"})
**Output Directory:** {salmon_dir}
**Combined Expression Matrix:** {combined_data.shape if results else "N/A"}

Next suggested step: Import quantification data with tximport for differential expression analysis."""

        except subprocess.TimeoutExpired:
            logger.error("Salmon quantification timed out after 10 minutes")
            return "Salmon quantification timed out. Consider using smaller files or increasing timeout."
        except Exception as e:
            logger.exception(f"Error in Salmon quantification: {e}")
            return f"Error running Salmon: {str(e)}"

    def run_differential_expression_analysis(
        self,
        adata: anndata.AnnData,
        groupby: str,
        group1: str,
        group2: str,
        method: str = "deseq2_like",
        min_expression_threshold: float = 1.0,
        min_fold_change: float = 1.5,
        min_pct_expressed: float = 0.1,
        max_out_pct_expressed: float = 0.5,
        alpha: float = 0.05,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Run differential expression analysis on bulk RNA-seq data.

        Args:
            adata: AnnData object with bulk RNA-seq data
            groupby: Column name for grouping (e.g., 'condition', 'treatment')
            group1: First group for comparison (e.g., 'control')
            group2: Second group for comparison (e.g., 'treatment')
            method: Analysis method ('deseq2_like', 'wilcoxon', 't_test')
            min_expression_threshold: Minimum expression threshold for filtering
            min_fold_change: Minimum fold-change threshold for biological significance (default: 1.5)
            min_pct_expressed: Minimum fraction expressing in group1 (default: 0.1)
            max_out_pct_expressed: Maximum fraction expressing in group2 (default: 0.5)
            alpha: Adjusted p-value below which a gene is counted significant

        Returns:
            Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
                AnnData with results, DE stats, and provenance IR

        Raises:
            BulkRNASeqError: If differential expression analysis fails
        """
        try:
            # Validate required parameters
            if adata is None:
                raise BulkRNASeqError("AnnData object is required")
            if groupby is None:
                raise BulkRNASeqError("groupby parameter is required")
            if group1 is None or group2 is None:
                raise BulkRNASeqError("group1 and group2 parameters are required")

            logger.info(
                f"Running differential expression analysis: {group1} vs {group2}"
            )

            # Create working copy
            adata_de = adata.copy()

            # Validate groupby column and groups exist
            if groupby not in adata_de.obs.columns:
                raise BulkRNASeqError(
                    f"Group column '{groupby}' not found in observations"
                )

            available_groups = adata_de.obs[groupby].unique()
            if group1 not in available_groups:
                raise BulkRNASeqError(
                    f"Group '{group1}' not found in {groupby}. Available: {available_groups}"
                )
            if group2 not in available_groups:
                raise BulkRNASeqError(
                    f"Group '{group2}' not found in {groupby}. Available: {available_groups}"
                )

            # Filter genes by expression threshold
            if min_expression_threshold > 0:
                gene_filter = (adata_de.X > min_expression_threshold).sum(axis=0) >= 2
                if hasattr(gene_filter, "A1"):
                    gene_filter = gene_filter.A1
                adata_de = adata_de[:, gene_filter].copy()
                logger.info(
                    f"Filtered to {adata_de.n_vars} genes above expression threshold"
                )

            # Create comparison matrix
            group1_mask = adata_de.obs[groupby] == group1
            group2_mask = adata_de.obs[groupby] == group2

            group1_data = adata_de[group1_mask]
            group2_data = adata_de[group2_mask]

            if group1_data.n_obs == 0 or group2_data.n_obs == 0:
                raise BulkRNASeqError(
                    f"One or both groups have no samples: {group1}={group1_data.n_obs}, {group2}={group2_data.n_obs}"
                )

            # Run differential expression based on method
            if method == "deseq2_like":
                results_df = self._run_deseq2_like_analysis(
                    group1_data, group2_data, group1, group2
                )
            elif method == "wilcoxon":
                results_df = self._run_wilcoxon_test(
                    group1_data, group2_data, group1, group2
                )
            elif method == "t_test":
                results_df = self._run_ttest_analysis(
                    group1_data, group2_data, group1, group2
                )
            else:
                raise BulkRNASeqError(
                    f"Unknown differential expression method: {method}"
                )

            # A gene whose fold change is not a number, or with no p-value (a
            # t-test gives none for a gene with the same value in every sample),
            # is not reported; the second are counted apart. A t-test gene with
            # no variance within either group is reported, flagged, without one.
            flagged = results_df.get(
                "zero_within_group_variance", pd.Series(False, index=results_df.index)
            )
            n_genes_without_pvalue = int(
                (
                    results_df["pvalue"].isna()
                    & results_df["log2FoldChange"].notna()
                    & ~flagged
                ).sum()
            )
            # A missing value makes a gene's fold change not a number; counted
            # apart from a group mean below -1, the other cause
            n_genes_with_missing_value = int(
                np.isnan(
                    np.vstack(
                        [safe_toarray(group1_data.X), safe_toarray(group2_data.X)]
                    )
                )
                .any(axis=0)
                .sum()
            )
            # lfcSE is not estimated by these tests: its NaN drops no gene
            estimated = results_df.drop(columns=["lfcSE"], errors="ignore")
            complete = (
                estimated.drop(columns=["stat", "pvalue", "padj"], errors="ignore")
                .notna()
                .all(axis=1)
            )
            results_df = results_df[
                estimated.notna().all(axis=1) | (flagged & complete)
            ]

            # Add results to AnnData
            # the shape every DE result reader expects, as the DESeq2 path stores
            adata_de.uns[f"de_results_{group1}_vs_{group2}"] = {
                "results_df": results_df
            }

            # Add results columns to adata_de.var for filtering
            for col in results_df.columns:
                adata_de.var[col] = results_df[col]

            # Store pre-filter count
            pre_filter_gene_count = len(adata_de.var)

            # Apply post-hoc filtering for biological significance
            logger.info("Applying DEG filtering for biological significance...")

            # Get expression data (convert sparse to dense if needed)
            X_normalized = safe_toarray(adata_de.X)

            # Get group indices
            group1_mask = adata_de.obs[groupby] == group1
            group2_mask = adata_de.obs[groupby] == group2

            group1_data_expr = X_normalized[group1_mask, :]
            group2_data_expr = X_normalized[group2_mask, :]

            # Calculate fractions expressing (expression > 1 in normalized counts)
            group1_expressing = (group1_data_expr > 1).mean(axis=0)
            group2_expressing = (group2_data_expr > 1).mean(axis=0)

            # Get fold-change values
            if "log2FoldChange" in adata_de.var.columns:
                fold_changes = np.abs(adata_de.var["log2FoldChange"].values)
            else:
                # Calculate from mean expression
                group1_mean = group1_data_expr.mean(axis=0)
                group2_mean = group2_data_expr.mean(axis=0)
                fold_changes = np.abs(np.log2((group1_mean + 1) / (group2_mean + 1)))

            # Create filter mask
            filter_mask = (
                (fold_changes >= np.log2(min_fold_change))  # Fold-change threshold
                & (group1_expressing >= min_pct_expressed)  # Min expression in target
                & (
                    group2_expressing <= max_out_pct_expressed
                )  # Max expression in comparison
            )

            # Apply filter
            adata_de = adata_de[:, filter_mask].copy()
            post_filter_gene_count = len(adata_de.var)
            filtered_gene_count = pre_filter_gene_count - post_filter_gene_count

            logger.info(
                f"Filtered {filtered_gene_count} genes: {pre_filter_gene_count} -> {post_filter_gene_count} genes"
            )

            # Update results_df to match filtered genes
            results_df = results_df.loc[adata_de.var_names]
            # of the genes reported, as n_genes_tested is
            n_zero_within_group_variance = (
                int(results_df["zero_within_group_variance"].sum())
                if "zero_within_group_variance" in results_df
                else 0
            )

            rough = results_df.get(
                "approximate_with_ties", pd.Series(False, index=results_df.index)
            ).astype(bool)
            n_approximate_with_ties = int(rough.sum())
            n_approximate_with_ties_significant = int(
                (rough & (results_df["padj"] < 0.05)).sum()
            )

            # Calculate gene confidence scores
            logger.info("Calculating gene confidence scores...")
            confidence_scores, quality_categories = self._calculate_gene_confidence(
                adata_de, method
            )

            # Handle empty confidence arrays (when all genes filtered out)
            if len(confidence_scores) == 0:
                logger.warning(
                    "No genes passed filtering criteria. Cannot calculate confidence scores."
                )
                quality_dist = {"high": 0, "medium": 0, "low": 0}
                mean_conf = 0.0
                median_conf = 0.0
                std_conf = 0.0
            else:
                # Add confidence columns to adata_de.var
                adata_de.var["gene_confidence"] = confidence_scores
                adata_de.var["gene_quality"] = quality_categories

                # Calculate confidence distribution
                quality_dist = {
                    "high": int((quality_categories == "high").sum()),
                    "medium": int((quality_categories == "medium").sum()),
                    "low": int((quality_categories == "low").sum()),
                }

                mean_conf = float(np.mean(confidence_scores))
                median_conf = float(np.median(confidence_scores))
                std_conf = float(np.std(confidence_scores))

                logger.info(
                    f"Confidence scores calculated: mean={mean_conf:.3f}, "
                    f"quality distribution: {quality_dist}"
                )

            # Count significant genes
            significant_genes = results_df[results_df["padj"] < alpha]
            upregulated = significant_genes[significant_genes["log2FoldChange"] > 0]
            downregulated = significant_genes[significant_genes["log2FoldChange"] < 0]

            # Compile analysis statistics
            de_stats = {
                "analysis_type": "differential_expression",
                "method": method,
                "groupby": groupby,
                "group1": group1,
                "group2": group2,
                "n_samples_group1": group1_data.n_obs,
                "n_samples_group2": group2_data.n_obs,
                "n_genes_tested": len(results_df),
                "n_genes_without_pvalue": n_genes_without_pvalue,
                "n_zero_within_group_variance": n_zero_within_group_variance,
                "n_approximate_with_ties": n_approximate_with_ties,
                "n_approximate_with_ties_significant": (
                    n_approximate_with_ties_significant
                ),
                "n_genes_with_missing_value": n_genes_with_missing_value,
                "n_significant_genes": len(significant_genes),
                "n_upregulated": len(upregulated),
                "n_downregulated": len(downregulated),
                "significant_genes_list": significant_genes.index.tolist()[
                    :100
                ],  # Top 100
                "top_upregulated": upregulated.nlargest(
                    10, "log2FoldChange"
                ).index.tolist(),
                "top_downregulated": downregulated.nsmallest(
                    10, "log2FoldChange"
                ).index.tolist(),
                "de_results_key": f"de_results_{group1}_vs_{group2}",
                # Filtering statistics
                "filtering_applied": True,
                "filtering_params": {
                    "min_fold_change": min_fold_change,
                    "min_pct_expressed": min_pct_expressed,
                    "max_out_pct_expressed": max_out_pct_expressed,
                },
                "pre_filter_gene_count": pre_filter_gene_count,
                "post_filter_gene_count": post_filter_gene_count,
                "filtered_gene_count": filtered_gene_count,
                # Confidence statistics
                "confidence_scoring": True,
                "mean_confidence": mean_conf,
                "median_confidence": median_conf,
                "std_confidence": std_conf,
                "quality_distribution": quality_dist,
            }

            logger.info(
                f"Differential expression completed: {len(significant_genes)} significant genes found"
            )

            # Create provenance IR
            ir = self._create_de_ir(
                method=method,
                groupby=groupby,
                group1=group1,
                group2=group2,
                min_expression_threshold=min_expression_threshold,
                min_fold_change=min_fold_change,
                min_pct_expressed=min_pct_expressed,
                max_out_pct_expressed=max_out_pct_expressed,
            )

            return adata_de, de_stats, ir

        except Exception as e:
            logger.exception(f"Error in differential expression analysis: {e}")
            raise BulkRNASeqError(f"Differential expression analysis failed: {str(e)}")

    def run_pathway_enrichment(
        self,
        gene_list: List[str],
        analysis_type: str = "GO",
        background_genes: Optional[List[str]] = None,
        organism: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any], AnalysisStep]:
        """
        Run pathway enrichment analysis on a gene list using GSEApy.

        Supports multiple enrichment databases:
        - GO: Gene Ontology (Biological Process, Molecular Function, Cellular Component)
        - KEGG: KEGG pathway database
        - Reactome: Reactome pathway database
        - WikiPathways: WikiPathways database

        Args:
            gene_list: List of genes for enrichment analysis (gene symbols)
            analysis_type: Type of analysis ("GO", "KEGG", "Reactome", "WikiPathways")
            background_genes: Background gene set (None for default - all detected genes)
            organism: Organism name (default: "human", supports "mouse", "rat", etc.)

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any], AnalysisStep]:
                Enrichment results DataFrame, summary stats, and provenance IR
                - DataFrame contains: Term, Overlap, P-value, Adjusted P-value, Genes
                - Dict contains summary statistics
                - AnalysisStep contains provenance tracking

        Raises:
            BulkRNASeqError: If enrichment analysis fails
        """
        try:
            # Validate inputs
            if not gene_list or len(gene_list) == 0:
                raise BulkRNASeqError(
                    "Empty gene list provided for enrichment analysis"
                )

            # Set default organism
            if organism is None:
                organism = "human"

            logger.info(
                f"Running {analysis_type} pathway enrichment on {len(gene_list)} genes for {organism}"
            )

            # Try to import GSEApy
            try:
                import gseapy as gp
            except ImportError:
                from lobster.core.component_registry import get_install_command

                cmd = get_install_command("gseapy")
                logger.error("GSEApy not installed")
                raise BulkRNASeqError(f"GSEApy not installed. Install with: {cmd}")

            # Map analysis type to Enrichr gene set libraries
            library_map = {
                "GO": [
                    "GO_Biological_Process_2023",
                    "GO_Molecular_Function_2023",
                    "GO_Cellular_Component_2023",
                ],
                "KEGG": ["KEGG_2021_Human"],
                "Reactome": ["Reactome_2022"],
                "WikiPathways": ["WikiPathway_2023_Human"],
            }

            # Get organism-specific libraries
            if organism.lower() == "mouse":
                library_map["KEGG"] = ["KEGG_2021_Mouse"]
            elif organism.lower() == "rat":
                library_map["KEGG"] = ["KEGG_2021_Rat"]

            if analysis_type not in library_map:
                raise BulkRNASeqError(
                    f"Unknown analysis type '{analysis_type}'. "
                    f"Supported types: {list(library_map.keys())}"
                )

            gene_sets = library_map[analysis_type]
            logger.info(f"Using gene set libraries: {gene_sets}")

            # Run enrichment analysis. A library that answered (even with no
            # terms) is a completed query; one that raised is named in the stats.
            all_results = []
            completed = []
            failed: Dict[str, str] = {}
            for gene_set in gene_sets:
                try:
                    logger.info(f"Running enrichment for {gene_set}")
                    enr_result = gp.enrichr(
                        gene_list=gene_list,
                        gene_sets=[gene_set],
                        organism=organism,
                        background=background_genes,
                        cutoff=0.05,  # Adjusted p-value cutoff
                    )
                    results = accepted_enrichr_results(enr_result)
                    if not results.empty:
                        results_df = results.copy()
                        results_df["gene_set_library"] = gene_set
                        all_results.append(results_df)
                        logger.info(
                            f"Found {len(results_df)} enriched terms in {gene_set}"
                        )
                    completed.append(gene_set)
                except Exception as e:
                    reraise_inference_refusal(e)
                    logger.warning(f"Failed to run enrichment for {gene_set}: {e}")
                    failed[gene_set] = (
                        str(e).strip().splitlines()[0]
                        if str(e).strip()
                        else type(e).__name__
                    )
                    continue

            if failed and not completed:
                raise EnrichmentUnavailableError(
                    "Every enrichment library failed, so there is no result: "
                    + "; ".join(f"{name}: {reason}" for name, reason in failed.items())
                )
            if failed:
                logger.warning(
                    f"Enrichment is incomplete; failed libraries: {sorted(failed)}"
                )

            if not all_results:
                logger.warning(
                    f"No significant enrichment found for {analysis_type} analysis"
                )
                # Return empty results
                enrichment_df = pd.DataFrame(
                    columns=[
                        "Term",
                        "Overlap",
                        "P-value",
                        "Adjusted P-value",
                        "Genes",
                        "gene_set_library",
                    ]
                )
            else:
                # Combine results from all gene sets
                enrichment_df = pd.concat(all_results, ignore_index=True)

                # Sort by adjusted p-value
                enrichment_df = enrichment_df.sort_values("Adjusted P-value")

            # Generate analysis statistics
            significant_terms = enrichment_df[enrichment_df["Adjusted P-value"] < 0.05]

            enrichment_stats = {
                "analysis_type": "pathway_enrichment",
                "enrichment_database": analysis_type,
                "n_genes_input": len(gene_list),
                "n_terms_total": len(enrichment_df),
                "n_significant_terms": len(significant_terms),
                "organism": organism,
                "gene_set_libraries": gene_sets,
                "failed_gene_set_libraries": sorted(failed),
                "top_terms": (
                    significant_terms["Term"].head(10).tolist()
                    if len(significant_terms) > 0
                    else []
                ),
            }

            logger.info(
                f"Pathway enrichment completed: {len(significant_terms)} significant terms found"
            )

            # Create provenance IR
            ir = self._create_enrichment_ir(
                databases=gene_sets,
                gene_list=gene_list,
                organism=organism,
                analysis_type=analysis_type,
                background_genes=background_genes,
            )

            return enrichment_df, enrichment_stats, ir

        except Exception as e:
            reraise_inference_refusal(e)
            if isinstance(e, BulkRNASeqError):
                raise
            else:
                logger.exception(f"Error in pathway enrichment analysis: {e}")
                raise BulkRNASeqError(f"Pathway enrichment analysis failed: {e}")

    def _run_deseq2_like_analysis(
        self,
        group1_data: anndata.AnnData,
        group2_data: anndata.AnnData,
        group1_name: str,
        group2_name: str,
    ) -> pd.DataFrame:
        """Run DESeq2-like differential expression analysis."""

        if group1_data is None or group2_data is None:
            raise BulkRNASeqError("group1_data and group2_data are required")

        logger.info(f"Running DESeq2-like analysis: {group1_name} vs {group2_name}")

        # Extract expression matrices
        group1_expr = safe_toarray(group1_data.X)
        group2_expr = safe_toarray(group2_data.X)

        n_genes = group1_data.n_vars
        gene_names = group1_data.var_names

        # Calculate basic statistics
        group1_mean = np.mean(group1_expr, axis=0)
        group2_mean = np.mean(group2_expr, axis=0)

        # Calculate fold changes (add pseudocount to avoid log(0))
        log2_fold_change = np.log2((group2_mean + 1) / (group1_mean + 1))

        # Simple statistical test (t-test) for p-values
        from scipy import stats

        p_values = []
        t_stats = []
        for i in range(n_genes):
            if group1_expr.shape[0] > 1 and group2_expr.shape[0] > 1:
                t_stat, p_val = stats.ttest_ind(group2_expr[:, i], group1_expr[:, i])
                t_stats.append(t_stat)
                p_values.append(p_val)
            else:
                t_stats.append(0.0)
                p_values.append(1.0)  # No test possible with single sample

        p_values = np.array(p_values)

        # Multiple testing correction (Benjamini-Hochberg)
        p_adjusted = _bh_over_finite(p_values)

        # Create results DataFrame
        results_df = pd.DataFrame(
            {
                "baseMean": (group1_mean + group2_mean) / 2,
                "log2FoldChange": log2_fold_change,
                "lfcSE": np.full(n_genes, np.nan),  # not estimated
                "stat": np.array(t_stats),
                "pvalue": p_values,
                "padj": p_adjusted,
            },
            index=gene_names,
        )

        return results_df

    def _run_wilcoxon_test(
        self,
        group1_data: anndata.AnnData,
        group2_data: anndata.AnnData,
        group1_name: str,
        group2_name: str,
    ) -> pd.DataFrame:
        """Run Wilcoxon rank-sum test for differential expression."""

        if group1_data is None or group2_data is None:
            raise BulkRNASeqError("group1_data and group2_data are required")

        logger.info(f"Running Wilcoxon test: {group1_name} vs {group2_name}")

        # Extract expression matrices
        group1_expr = safe_toarray(group1_data.X)
        group2_expr = safe_toarray(group2_data.X)

        n_genes = group1_data.n_vars
        gene_names = group1_data.var_names

        # Calculate statistics
        group1_mean = np.mean(group1_expr, axis=0)
        group2_mean = np.mean(group2_expr, axis=0)
        log2_fold_change = np.log2((group2_mean + 1) / (group1_mean + 1))

        # Wilcoxon rank-sum (Mann-Whitney) test, group2 against group1
        if group1_expr.shape[0] > 1 and group2_expr.shape[0] > 1:
            z_stats, p_values = mann_whitney(
                group2_expr.astype(np.float64), group1_expr.astype(np.float64)
            )
            rough = approximate_with_ties(
                group2_expr.astype(np.float64), group1_expr.astype(np.float64)
            )
        else:
            z_stats = np.zeros(n_genes)
            p_values = np.ones(n_genes)
            rough = np.zeros(n_genes, dtype=bool)

        # With one value in every sample all ranks tie: the rank sum has no
        # variance, so z is 0 / 0, not 0 with p = 1. No p-value, as the t-test.
        one_value = np.ptp(np.vstack([group1_expr, group2_expr]), axis=0) == 0
        p_values[one_value] = np.nan  # so the gene is not reported

        # Multiple testing correction
        p_adjusted = _bh_over_finite(p_values)

        results_df = pd.DataFrame(
            {
                "baseMean": (group1_mean + group2_mean) / 2,
                "log2FoldChange": log2_fold_change,
                "lfcSE": np.full(n_genes, np.nan),  # not estimated
                "stat": z_stats,
                "pvalue": p_values,
                "padj": p_adjusted,
                # p-value of the normal approximation with many ties: can be far
                # below the exact one
                "approximate_with_ties": rough,
            },
            index=gene_names,
        )

        return results_df

    def _run_ttest_analysis(
        self,
        group1_data: anndata.AnnData,
        group2_data: anndata.AnnData,
        group1_name: str,
        group2_name: str,
    ) -> pd.DataFrame:
        """Run t-test for differential expression."""

        if group1_data is None or group2_data is None:
            raise BulkRNASeqError("group1_data and group2_data are required")

        logger.info(f"Running t-test: {group1_name} vs {group2_name}")

        from scipy import stats

        # Extract expression matrices
        group1_expr = safe_toarray(group1_data.X)
        group2_expr = safe_toarray(group2_data.X)

        n_genes = group1_data.n_vars
        gene_names = group1_data.var_names

        # Calculate statistics
        group1_mean = np.mean(group1_expr, axis=0)
        group2_mean = np.mean(group2_expr, axis=0)
        log2_fold_change = np.log2((group2_mean + 1) / (group1_mean + 1))

        # T-test for each gene
        p_values = []
        t_stats = []
        for i in range(n_genes):
            if group1_expr.shape[0] > 1 and group2_expr.shape[0] > 1:
                t_stat, p_val = stats.ttest_ind(group2_expr[:, i], group1_expr[:, i])
                t_stats.append(t_stat)
                p_values.append(p_val)
            else:
                t_stats.append(0.0)
                p_values.append(1.0)

        p_values = np.array(p_values)
        t_stats = np.array(t_stats)

        # A gene with the same value within each group has no variance to test
        # against: with a different value between them t is inf and p is 0 (it
        # is flagged); with one value everywhere t is 0 / 0, or rounding noise
        # for a value like 1.1. It gets no p-value, so it stays out of the
        # correction.
        one_value_per_group = (
            (min(group1_expr.shape[0], group2_expr.shape[0]) > 1)
            & (np.ptp(group1_expr, axis=0) == 0)
            & (np.ptp(group2_expr, axis=0) == 0)
        )
        no_variance = one_value_per_group & (
            group1_expr[0] != group2_expr[0]  # exact: each group is one value
        )
        p_values[one_value_per_group] = np.nan
        t_stats[no_variance] = np.nan  # not +-inf: it would top a table sorted by it

        # Multiple testing correction
        p_adjusted = _bh_over_finite(p_values)

        results_df = pd.DataFrame(
            {
                "baseMean": (group1_mean + group2_mean) / 2,
                "log2FoldChange": log2_fold_change,
                "lfcSE": np.full(n_genes, np.nan),  # not estimated
                "stat": t_stats,
                "pvalue": p_values,
                "padj": p_adjusted,
                "zero_within_group_variance": no_variance,
            },
            index=gene_names,
        )

        return results_df

    def _parse_fastqc_results(self, qc_dir: Path) -> str:
        """Parse FastQC results and create summary."""
        html_files = list(qc_dir.glob("*.html"))
        return f"Generated {len(html_files)} FastQC reports. Check individual HTML files for detailed quality metrics."

    def _combine_salmon_results(
        self, salmon_dir: Path, sample_names: List[str]
    ) -> pd.DataFrame:
        """
        Combine Salmon quantification results into a single matrix.

        DEPRECATED: Use merge_salmon_results() for enhanced functionality.
        This method is kept for backward compatibility.
        """
        dfs = []
        for sample in sample_names:
            quant_file = salmon_dir / sample / "quant.sf"
            if quant_file.exists():
                df = pd.read_csv(quant_file, sep="\t")
                df = df.set_index("Name")["TPM"]
                df.name = sample
                dfs.append(df)

        if dfs:
            combined = pd.concat(dfs, axis=1)
            return combined.fillna(0)
        else:
            raise ValueError("No valid Salmon results found")

    def merge_salmon_results(
        self,
        salmon_dir: Path,
        sample_names: Optional[List[str]] = None,
        value_column: str = "TPM",
        gene_id_column: str = "Name",
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Merge per-sample Salmon quantification files into unified expression matrix.

        Args:
            salmon_dir: Directory containing per-sample subdirectories with quant.sf files
            sample_names: Optional list of sample names; auto-detected if None
            value_column: Column to extract (TPM, NumReads, etc.)
            gene_id_column: Column containing gene/transcript IDs

        Returns:
            Tuple of (merged_dataframe, metadata_dict)
            - merged_dataframe: Samples as columns, genes as rows
            - metadata_dict: Detection statistics and file info

        Raises:
            FileNotFoundError: If no valid quant.sf files found
            ValueError: If data format is invalid
        """
        # FIX BUG-BULK-006: Check for single-sample in root
        single_sample_mode = False
        if (salmon_dir / "quant.sf").exists() or (
            salmon_dir / "quant.genes.sf"
        ).exists():
            single_sample_mode = True
            if sample_names is None:
                # Use directory name as sample name for single sample
                sample_names = [salmon_dir.name]
                logger.info(
                    f"Auto-detected single Salmon sample in root: {sample_names[0]}"
                )

        # Auto-detect sample names if not provided (subdirectories) - only if not single sample
        if not single_sample_mode and sample_names is None:
            sample_names = [
                d.name
                for d in salmon_dir.iterdir()
                if d.is_dir() and (d / "quant.sf").exists()
            ]
            logger.info(f"Auto-detected {len(sample_names)} Salmon samples")

        if not sample_names:
            raise FileNotFoundError(
                f"No Salmon quantification directories or files found in {salmon_dir}"
            )

        # Merge per-sample files
        dfs = []
        successful_samples = []
        failed_samples = []

        for sample in sample_names:
            # FIX BUG-BULK-006: Handle path for single sample mode
            if single_sample_mode:
                quant_file = salmon_dir / "quant.sf"
            else:
                quant_file = salmon_dir / sample / "quant.sf"

            if not quant_file.exists():
                logger.warning(f"Missing quant.sf for sample {sample}")
                failed_samples.append(sample)
                continue

            try:
                df = pd.read_csv(quant_file, sep="\t")

                # Validate required columns
                if gene_id_column not in df.columns:
                    raise ValueError(f"Missing gene ID column '{gene_id_column}'")
                if value_column not in df.columns:
                    raise ValueError(f"Missing value column '{value_column}'")

                # Extract values
                df = df.set_index(gene_id_column)[value_column]
                df.name = sample
                dfs.append(df)
                successful_samples.append(sample)

            except Exception as e:
                logger.error(f"Failed to read {sample}: {e}")
                failed_samples.append(sample)

        if not dfs:
            raise ValueError("No valid Salmon quantification files could be loaded")

        # Combine into matrix
        combined = pd.concat(dfs, axis=1)
        combined = combined.fillna(0)  # Missing genes set to 0

        # Generate metadata
        metadata = {
            "quantification_tool": "Salmon",
            "n_samples": len(successful_samples),
            "n_genes": len(combined),
            "value_type": value_column,
            "successful_samples": successful_samples,
            "failed_samples": failed_samples,
            "source_directory": str(salmon_dir),
        }

        logger.info(
            f"Merged Salmon results: {len(successful_samples)} samples × {len(combined)} genes"
        )

        return combined, metadata

    def merge_kallisto_results(
        self,
        kallisto_dir: Path,
        sample_names: Optional[List[str]] = None,
        value_column: str = "tpm",
        gene_id_column: str = "target_id",
        use_h5: bool = False,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Merge per-sample Kallisto quantification files into unified expression matrix.

        Kallisto produces three output formats:
        - abundance.tsv: Text format (default)
        - abundance.h5: HDF5 format (faster, requires h5py)
        - abundance.txt: Alternative text format

        Args:
            kallisto_dir: Directory containing per-sample subdirectories
            sample_names: Optional list of sample names; auto-detected if None
            value_column: Column to extract (tpm, est_counts, etc.)
            gene_id_column: Column containing gene/transcript IDs
            use_h5: If True, prefer HDF5 format over TSV

        Returns:
            Tuple of (merged_dataframe, metadata_dict)

        Raises:
            FileNotFoundError: If no valid abundance files found
            ImportError: If use_h5=True but h5py not available
        """
        # Check H5 support
        if use_h5:
            try:
                import h5py  # noqa: F401
            except ImportError:
                logger.debug("h5py not available, falling back to TSV format")
                use_h5 = False

        # FIX BUG-BULK-006: Check for single-sample in root
        single_sample_mode = False
        if (
            (kallisto_dir / "abundance.tsv").exists()
            or (kallisto_dir / "abundance.h5").exists()
            or (kallisto_dir / "abundance.txt").exists()
        ):
            single_sample_mode = True
            if sample_names is None:
                # Use directory name as sample name for single sample
                sample_names = [kallisto_dir.name]
                logger.info(
                    f"Auto-detected single Kallisto sample in root: {sample_names[0]}"
                )

        # Auto-detect sample names (subdirectories) - only if not single sample
        if not single_sample_mode and sample_names is None:
            sample_names = []
            for d in kallisto_dir.iterdir():
                if not d.is_dir():
                    continue

                # Check for any Kallisto output format
                if (
                    (d / "abundance.tsv").exists()
                    or (d / "abundance.h5").exists()
                    or (d / "abundance.txt").exists()
                ):
                    sample_names.append(d.name)

            logger.info(f"Auto-detected {len(sample_names)} Kallisto samples")

        if not sample_names:
            raise FileNotFoundError(
                f"No Kallisto quantification directories or files found in {kallisto_dir}"
            )

        # Merge per-sample files
        dfs = []
        successful_samples = []
        failed_samples = []
        formats_used = {"h5": 0, "tsv": 0, "txt": 0}

        for sample in sample_names:
            # FIX BUG-BULK-006: Handle path for single sample mode
            if single_sample_mode:
                sample_dir = kallisto_dir
            else:
                sample_dir = kallisto_dir / sample

            # Try formats in priority order
            df = None
            format_used = None

            if use_h5 and (sample_dir / "abundance.h5").exists():
                try:
                    df = self._read_kallisto_h5(
                        sample_dir / "abundance.h5", value_column, gene_id_column
                    )
                    format_used = "h5"
                except Exception as e:
                    logger.warning(f"Failed to read H5 for {sample}: {e}, trying TSV")

            if df is None and (sample_dir / "abundance.tsv").exists():
                try:
                    df = self._read_kallisto_tsv(
                        sample_dir / "abundance.tsv", value_column, gene_id_column
                    )
                    format_used = "tsv"
                except Exception as e:
                    logger.warning(f"Failed to read TSV for {sample}: {e}")

            if df is None and (sample_dir / "abundance.txt").exists():
                try:
                    df = self._read_kallisto_tsv(
                        sample_dir / "abundance.txt", value_column, gene_id_column
                    )
                    format_used = "txt"
                except Exception as e:
                    logger.error(f"Failed to read TXT for {sample}: {e}")

            if df is not None:
                df.name = sample
                dfs.append(df)
                successful_samples.append(sample)
                formats_used[format_used] += 1
            else:
                failed_samples.append(sample)

        if not dfs:
            raise ValueError("No valid Kallisto quantification files could be loaded")

        # Combine into matrix
        combined = pd.concat(dfs, axis=1)
        combined = combined.fillna(0)

        # Generate metadata
        metadata = {
            "quantification_tool": "Kallisto",
            "n_samples": len(successful_samples),
            "n_genes": len(combined),
            "value_type": value_column,
            "successful_samples": successful_samples,
            "failed_samples": failed_samples,
            "formats_used": formats_used,
            "source_directory": str(kallisto_dir),
        }

        logger.info(
            f"Merged Kallisto results: {len(successful_samples)} samples × {len(combined)} genes"
        )

        return combined, metadata

    def _read_kallisto_h5(
        self,
        h5_file: Path,
        value_column: str,
        gene_id_column: str,
    ) -> pd.Series:
        """Read Kallisto HDF5 abundance file."""
        import h5py

        with h5py.File(h5_file, "r") as f:
            # Kallisto H5 structure: /aux/ids, /est_counts, /tpm, etc.
            gene_ids = f["aux"]["ids"][:]
            if isinstance(gene_ids[0], bytes):
                gene_ids = [gid.decode("utf-8") for gid in gene_ids]

            # Map column name to H5 dataset
            h5_column_map = {
                "tpm": "tpm",
                "est_counts": "est_counts",
                "eff_length": "eff_length",
            }

            if value_column not in h5_column_map:
                raise ValueError(f"Invalid value column '{value_column}' for H5 format")

            values = f[h5_column_map[value_column]][:]

        return pd.Series(values, index=gene_ids, name=h5_file.parent.name)

    def _read_kallisto_tsv(
        self,
        tsv_file: Path,
        value_column: str,
        gene_id_column: str,
    ) -> pd.Series:
        """Read Kallisto TSV abundance file."""
        df = pd.read_csv(tsv_file, sep="\t")

        # Validate columns
        if gene_id_column not in df.columns:
            raise ValueError(f"Missing gene ID column '{gene_id_column}'")
        if value_column not in df.columns:
            raise ValueError(f"Missing value column '{value_column}'")

        return df.set_index(gene_id_column)[value_column]

    def load_from_quantification_files(
        self,
        quantification_dir: Path,
        tool: str = "auto",
        sample_names: Optional[List[str]] = None,
        tx2gene: Optional[Path] = None,
        **kwargs,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Load bulk RNA-seq quantification files (Kallisto or Salmon) into expression matrix.

        Args:
            quantification_dir: Directory containing per-sample quantification files
            tool: Quantification tool ("kallisto", "salmon", or "auto" for detection)
            sample_names: Optional list of sample names
            tx2gene: Headered two-column transcript-to-gene TSV/CSV. When given,
                aggregate transcripts to genes and default to NumReads/est_counts.
                Without it, preserve the generic expression-loader defaults.
            **kwargs: Additional arguments passed to tool-specific loaders

        Returns:
            Tuple of (expression_dataframe, metadata_dict)

        Example:
            >>> df, metadata = service.load_from_quantification_files(
            ...     Path("GSE130036_RAW/"),
            ...     tool="auto"
            ... )
            >>> print(df.shape)  # (60000 genes, 4 samples)
        """
        # Auto-detect tool if needed
        if tool == "auto":
            tool = self._detect_quantification_tool(quantification_dir)
            logger.info(f"Auto-detected quantification tool: {tool}")

        if tool not in ("kallisto", "salmon"):
            raise ValueError(f"Unsupported quantification tool: {tool}")
        count_column = "NumReads" if tool == "salmon" else "est_counts"
        if tx2gene is not None:
            kwargs.setdefault("value_column", count_column)
        if tool == "kallisto":
            frame, metadata = self.merge_kallisto_results(
                quantification_dir, sample_names, **kwargs
            )
        else:
            frame, metadata = self.merge_salmon_results(
                quantification_dir, sample_names, **kwargs
            )
        if tx2gene is None:
            return frame, metadata

        mapping = pd.read_csv(tx2gene, sep=None, engine="python", dtype=str)
        if mapping.shape[1] != 2 or mapping.empty:
            raise ValueError("tx2gene must be a headered two-column transcript-to-gene table.")
        if mapping.isna().any().any() or mapping.apply(lambda col: col.str.strip().eq("")).any().any():
            raise ValueError("tx2gene contains missing or blank transcript/gene IDs.")
        mapping = mapping.drop_duplicates()
        if mapping.iloc[:, 0].duplicated().any():
            raise ValueError("tx2gene assigns a transcript to more than one gene.")
        if not frame.index.is_unique:
            raise ValueError("Quantification contains duplicate transcript IDs.")
        gene_ids = pd.Index(frame.index.astype(str)).map(
            mapping.set_index(mapping.columns[0]).iloc[:, 0]
        )
        if gene_ids.isna().any():
            raise ValueError(
                f"tx2gene is missing assignments for {int(gene_ids.isna().sum())} transcripts. "
                "Use the exact transcript IDs from the index annotation."
            )
        values = frame.to_numpy()
        if (
            not np.issubdtype(values.dtype, np.number)
            or np.iscomplexobj(values)
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError("Quantification values must be finite non-negative numbers.")
        gene_counts = frame.astype(np.float64).groupby(gene_ids, sort=False).sum()
        if not np.isfinite(gene_counts.to_numpy()).all():
            raise ValueError("Aggregated quantification values must be finite.")
        metadata.update(n_genes=len(gene_counts), n_transcripts=len(frame), tx2gene=str(tx2gene))
        if metadata["value_type"] == count_column:
            metadata["count_type"] = "estimated"
        return gene_counts, metadata

    def _detect_quantification_tool(self, directory: Path) -> str:
        """Auto-detect whether directory contains Kallisto or Salmon files."""
        kallisto_count = 0
        salmon_count = 0

        # FIX BUG-BULK-006: Check root directory first for single-sample case
        if (
            (directory / "abundance.tsv").exists()
            or (directory / "abundance.h5").exists()
            or (directory / "abundance.txt").exists()
        ):
            kallisto_count += 1
            logger.info(
                f"Detected single Kallisto sample in root directory: {directory}"
            )

        if (directory / "quant.sf").exists() or (directory / "quant.genes.sf").exists():
            salmon_count += 1
            logger.info(f"Detected single Salmon sample in root directory: {directory}")

        # Check subdirectories (multi-sample case)
        for subdir in directory.iterdir():
            if not subdir.is_dir():
                continue

            # Check for Kallisto signatures
            if (
                (subdir / "abundance.tsv").exists()
                or (subdir / "abundance.h5").exists()
                or (subdir / "abundance.txt").exists()
            ):
                kallisto_count += 1

            # Check for Salmon signatures
            if (subdir / "quant.sf").exists() or (subdir / "quant.genes.sf").exists():
                salmon_count += 1

        if kallisto_count > salmon_count:
            return "kallisto"
        elif salmon_count > 0:
            return "salmon"
        else:
            raise ValueError(
                f"No Kallisto or Salmon quantification files detected in {directory}"
            )

    def run_pydeseq2_analysis(
        self,
        count_matrix: Optional[pd.DataFrame] = None,
        metadata: Optional[pd.DataFrame] = None,
        formula: Optional[str] = None,
        contrast: Optional[List[str]] = None,
        alpha: float = 0.05,
        shrink_lfc: bool = True,
        n_cpus: int = 1,
    ) -> Tuple[pd.DataFrame, Dict[str, Any], AnalysisStep]:
        """
        Run pyDESeq2 differential expression analysis.

        Args:
            count_matrix: Count matrix (genes x samples)
            metadata: Sample metadata DataFrame
            formula: R-style formula string (e.g., "~condition + batch")
            contrast: Contrast specification [factor, level1, level2]
            alpha: Significance threshold for multiple testing
            shrink_lfc: Whether to apply log fold change shrinkage
            n_cpus: Number of CPUs for parallel processing

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any], AnalysisStep]:
                - Differential expression results DataFrame
                - Analysis statistics dictionary
                - Provenance tracking AnalysisStep

        Raises:
            PyDESeq2Error: If pyDESeq2 analysis fails
        """
        try:
            logger.info(f"Running pyDESeq2 analysis with formula: {formula}")

            # Validate pyDESeq2 installation
            installation_status = self.validate_pydeseq2_setup()
            if not all(installation_status.values()):
                missing_deps = [k for k, v in installation_status.items() if not v]
                raise PyDESeq2Error(f"Missing pyDESeq2 dependencies: {missing_deps}")

            # Import pyDESeq2 components
            from pydeseq2.dds import DeseqDataSet
            from pydeseq2.default_inference import DefaultInference
            from pydeseq2.ds import DeseqStats

            # Validate inputs
            self._validate_deseq2_inputs(count_matrix, metadata, formula, contrast)

            # A level with no sample (an unused category) would be a design
            # column of zeros: a singular fit. Drop it, on a copy.
            metadata = metadata.copy()
            for column in metadata.select_dtypes("category"):
                metadata[column] = metadata[column].cat.remove_unused_categories()

            # Parse formula and validate design
            design_info = self.formula_service.parse_formula(formula, metadata)
            self.formula_service.construct_design_matrix(
                design_info, metadata, contrast
            )

            # Ensure count matrix is integer and properly oriented (samples x genes for pyDESeq2)
            count_matrix_int = count_matrix.T.astype(
                int
            )  # Transpose to samples x genes

            # Align metadata with count matrix
            aligned_metadata = metadata.loc[count_matrix_int.index].copy()

            # Create inference object with parallel processing
            inference = DefaultInference(n_cpus=n_cpus)

            # Initialize DESeq2 dataset
            logger.info("Initializing DESeq2 dataset...")
            # quiet: pyDESeq2 prints results tables to stdout, which
            # `lobster query --json` keeps for its JSON document
            dds = DeseqDataSet(
                counts=count_matrix_int,
                metadata=aligned_metadata,
                design=formula,
                inference=inference,
                quiet=True,
            )

            # Fit dispersion and log fold changes
            logger.info("Fitting DESeq2 model...")
            dds.deseq2()

            # Perform statistical testing
            logger.info(f"Running statistical tests for contrast: {contrast}")
            ds = DeseqStats(
                dds, contrast=contrast, alpha=alpha, inference=inference, quiet=True
            )
            ds.summary()

            # Optional LFC shrinkage for better estimates
            shrinkage_applied, shrinkage_note = False, ""
            if shrink_lfc:
                logger.info("Applying log fold change shrinkage...")
                try:
                    coeff_name, reason = _shrinkage_coefficient(ds)
                    if coeff_name is None:
                        shrinkage_note = f"not applied: {reason}"
                    else:
                        ds.lfc_shrink(coeff=coeff_name)
                        shrinkage_applied = True
                except Exception as e:
                    shrinkage_note = f"not applied: {e}"
                if shrinkage_note:
                    logger.warning(f"LFC shrinkage {shrinkage_note}")

            # Extract results
            results_df = ds.results_df.copy()

            # Add additional statistics
            results_df = self._enhance_deseq2_results(results_df, dds, contrast)

            logger.info(f"pyDESeq2 analysis completed: {len(results_df)} genes tested")

            # Extract statistics from results
            n_significant = len(results_df[results_df["padj"] < alpha])
            n_up = len(
                results_df[
                    (results_df["padj"] < alpha) & (results_df["log2FoldChange"] > 0)
                ]
            )
            n_down = len(
                results_df[
                    (results_df["padj"] < alpha) & (results_df["log2FoldChange"] < 0)
                ]
            )

            pydeseq2_stats = {
                "method": "pydeseq2",
                "formula": formula,
                "contrast": contrast,
                "alpha": alpha,
                "shrink_lfc": shrink_lfc,
                "total_genes_tested": len(results_df),
                "n_significant_genes": n_significant,
                "up_regulated": n_up,
                "down_regulated": n_down,
                "lfc_shrinkage_applied": shrinkage_applied,
                "lfc_shrinkage_note": shrinkage_note,
            }

            # Create provenance IR
            ir = self._create_pydeseq2_ir(
                formula=formula,
                contrast=contrast,
                alpha=alpha,
                shrink_lfc=shrink_lfc,
                n_cpus=n_cpus,
            )

            return results_df, pydeseq2_stats, ir

        except Exception as e:
            if isinstance(e, PyDESeq2Error):
                raise
            else:
                logger.exception(f"Error in pyDESeq2 analysis: {e}")
                raise PyDESeq2Error(f"pyDESeq2 analysis failed: {e}")

    def run_pydeseq2_from_pseudobulk(
        self,
        pseudobulk_adata: anndata.AnnData,
        formula: str,
        contrast: List[str],
        count_layer: str = None,
        **kwargs,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Run pyDESeq2 analysis on pseudobulk data.

        Args:
            pseudobulk_adata: Pseudobulk AnnData object
            formula: R-style formula string
            contrast: Contrast specification [factor, level1, level2]
            count_layer: Layer containing count data (default: X)
            **kwargs: Additional arguments for run_pydeseq2_analysis

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: Results DataFrame and analysis stats

        Raises:
            PyDESeq2Error: If analysis fails
        """
        try:
            logger.info("Running pyDESeq2 analysis on pseudobulk data")

            # Extract the selected counts without changing their dtype or labels.
            if count_layer and count_layer in pseudobulk_adata.layers:
                counts = pseudobulk_adata.layers[count_layer]
            else:
                counts = pseudobulk_adata.X
            count_matrix = pd.DataFrame(
                safe_toarray(counts.T) if sparse.issparse(counts) else counts.T,
                index=pseudobulk_adata.var_names,
                columns=pseudobulk_adata.obs_names,
            )

            # Extract metadata
            metadata = pseudobulk_adata.obs.copy()

            # Run pyDESeq2 analysis
            results_df, pydeseq2_stats, ir = self.run_pydeseq2_analysis(
                count_matrix, metadata, formula, contrast, **kwargs
            )

            # Create analysis statistics
            significant_genes = results_df[
                results_df["padj"] < kwargs.get("alpha", 0.05)
            ]
            upregulated = significant_genes[significant_genes["log2FoldChange"] > 0]
            downregulated = significant_genes[significant_genes["log2FoldChange"] < 0]

            analysis_stats = {
                "analysis_type": "pydeseq2_pseudobulk",
                "formula": formula,
                "contrast": contrast,
                "n_pseudobulk_samples": pseudobulk_adata.n_obs,
                "n_genes_tested": len(results_df),
                "n_significant_genes": len(significant_genes),
                "n_upregulated": len(upregulated),
                "n_downregulated": len(downregulated),
                "significance_threshold": kwargs.get("alpha", 0.05),
                "lfc_shrinkage_applied": pydeseq2_stats.get(
                    "lfc_shrinkage_applied", False
                ),
                "lfc_shrinkage_note": pydeseq2_stats.get("lfc_shrinkage_note", ""),
                "top_upregulated": upregulated.nlargest(
                    10, "log2FoldChange"
                ).index.tolist(),
                "top_downregulated": downregulated.nsmallest(
                    10, "log2FoldChange"
                ).index.tolist(),
            }

            logger.info(
                f"pyDESeq2 pseudobulk analysis completed: {len(significant_genes)} significant genes"
            )

            return results_df, analysis_stats

        except Exception as e:
            logger.exception(f"Error in pyDESeq2 pseudobulk analysis: {e}")
            raise PyDESeq2Error(f"pyDESeq2 pseudobulk analysis failed: {e}")

    def validate_pydeseq2_setup(self) -> Dict[str, bool]:
        """
        Validate pyDESeq2 installation and dependencies.

        Returns:
            Dict[str, bool]: Installation status for each component
        """
        status = {}

        try:
            from pydeseq2.dds import DeseqDataSet  # noqa: F401
            from pydeseq2.ds import DeseqStats  # noqa: F401

            status["pydeseq2"] = True
            status["pydeseq2_available"] = True  # Add expected key for tests
            logger.debug("pyDESeq2 core components available")
        except ImportError as e:
            logger.debug(f"pyDESeq2 not available: {e}")
            status["pydeseq2"] = False
            status["pydeseq2_available"] = False

        try:
            from pydeseq2.default_inference import DefaultInference  # noqa: F401

            status["pydeseq2_inference"] = True
            logger.debug("pyDESeq2 inference components available")
        except ImportError as e:
            logger.debug(f"pyDESeq2 inference not available: {e}")
            status["pydeseq2_inference"] = False

        try:
            import numba

            status["numba"] = True
            logger.debug(f"numba version {numba.__version__} available")
        except ImportError:
            logger.debug("numba not available - pyDESeq2 performance may be reduced")
            status["numba"] = False

        try:
            import statsmodels

            status["statsmodels"] = True
            logger.debug(f"statsmodels version {statsmodels.__version__} available")
        except ImportError:
            logger.debug("statsmodels not available")
            status["statsmodels"] = False

        return status

    def create_formula_design(
        self,
        metadata: pd.DataFrame,
        condition_col: Optional[str] = None,
        batch_col: Optional[str] = None,
        reference_condition: Optional[str] = None,
        condition_column: Optional[str] = None,
        batch_column: Optional[str] = None,
        formula: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create design matrix for common experimental designs.

        Args:
            metadata: Sample metadata DataFrame
            condition_col: Main condition column name
            batch_col: Optional batch effect column name
            reference_condition: Reference level for condition
            condition_column: Condition column (alternative name)
            batch_column: Batch column (alternative name)
            formula: Complete formula, when provided, instead of a condition-only design

        Returns:
            Dict[str, Any]: Design matrix information

        Raises:
            FormulaError: If design construction fails
        """
        try:
            if metadata is None:
                raise FormulaError("metadata is required")

            # Handle parameter name variations
            actual_condition_col = condition_column or condition_col
            actual_batch_col = batch_column or batch_col

            if actual_condition_col is None:
                raise FormulaError("condition column must be specified")

            if formula is not None:
                references = (
                    {actual_condition_col: reference_condition}
                    if reference_condition is not None
                    else None
                )
                components = self.formula_service.parse_formula(
                    formula, metadata, references
                )
                result = self.formula_service.construct_design_matrix(
                    components, metadata
                )
                if result["rank"] < result["n_coefficients"]:
                    raise FormulaError(
                        "Design matrix is rank deficient. Drop the confounded term "
                        "or collect samples that break the confounding."
                    )
                result["formula"] = formula
                result["reference_condition"] = reference_condition
                return result

            return self.formula_service.create_simple_design(
                metadata, actual_condition_col, actual_batch_col, reference_condition
            )
        except Exception as e:
            raise FormulaError(f"Failed to create design matrix: {e}")

    def validate_experimental_design(
        self, metadata: pd.DataFrame, formula: str, min_replicates: int = 2
    ) -> Dict[str, Any]:
        """
        Validate experimental design for statistical analysis.

        Args:
            metadata: Sample metadata DataFrame
            formula: R-style formula string
            min_replicates: Minimum replicates per group

        Returns:
            Dict[str, Any]: Validation results
        """
        try:
            if metadata is None or formula is None:
                return {
                    "valid": False,
                    "errors": ["metadata and formula are required"],
                    "warnings": [],
                    "design_summary": {},
                }

            return self.formula_service.validate_experimental_design(
                metadata, formula, min_replicates
            )
        except Exception as e:
            return {
                "valid": False,
                "errors": [str(e)],
                "warnings": [],
                "design_summary": {},
            }

    def _validate_deseq2_inputs(
        self,
        count_matrix: pd.DataFrame,
        metadata: pd.DataFrame,
        formula: str,
        contrast: List[str],
    ) -> None:
        """Validate inputs for pyDESeq2 analysis."""

        if count_matrix is None:
            raise PyDESeq2Error("Count matrix is required")

        # Check count matrix
        if count_matrix.empty:
            raise PyDESeq2Error("Count matrix is empty")

        if not count_matrix.dtypes.apply(lambda x: np.issubdtype(x, np.number)).all():
            raise PyDESeq2Error("Count matrix contains non-numeric data")

        if (count_matrix < 0).any().any():
            raise PyDESeq2Error("Count matrix contains negative values")

        # Check metadata
        if metadata.empty:
            raise PyDESeq2Error("Metadata is empty")

        # Check sample alignment
        count_samples = set(count_matrix.columns)
        metadata_samples = set(metadata.index)

        if not count_samples.issubset(metadata_samples):
            missing = count_samples - metadata_samples
            raise PyDESeq2Error(
                f"Samples in count matrix missing from metadata: {missing}"
            )

        # Validate contrast
        if len(contrast) != 3:
            raise PyDESeq2Error("Contrast must be [factor, level1, level2]")

        factor, level1, level2 = contrast

        if factor not in metadata.columns:
            raise PyDESeq2Error(f"Contrast factor '{factor}' not found in metadata")

        factor_levels = metadata[factor].unique()
        if level1 not in factor_levels:
            raise PyDESeq2Error(
                f"Contrast level '{level1}' not found in factor '{factor}'"
            )

        if level2 not in factor_levels:
            raise PyDESeq2Error(
                f"Contrast level '{level2}' not found in factor '{factor}'"
            )

    def _enhance_deseq2_results(
        self, results_df: pd.DataFrame, dds, contrast: List[str]
    ) -> pd.DataFrame:
        """Enhance pyDESeq2 results with additional statistics."""

        if results_df is None or contrast is None:
            raise PyDESeq2Error("results_df and contrast are required")

        # Add contrast information
        results_df["contrast"] = f"{contrast[0]}_{contrast[1]}_vs_{contrast[2]}"

        # Add significance categories
        alpha = 0.05  # Default significance threshold
        results_df["significant"] = (results_df["padj"] < alpha) & (
            ~results_df["padj"].isna()
        )

        # Add regulation direction
        results_df["regulation"] = "unchanged"
        results_df.loc[
            (results_df["significant"]) & (results_df["log2FoldChange"] > 0),
            "regulation",
        ] = "upregulated"
        results_df.loc[
            (results_df["significant"]) & (results_df["log2FoldChange"] < 0),
            "regulation",
        ] = "downregulated"

        # Add rank based on adjusted p-value
        results_df["rank"] = results_df["padj"].rank(method="min", na_option="bottom")

        return results_df

    def _calculate_gene_confidence(
        self, adata_de: anndata.AnnData, method: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate per-gene confidence scores for differential expression results.

        Confidence is based on:
        1. FDR (adjusted p-value) - statistical significance
        2. Log2 fold-change - biological significance
        3. Expression level - data quality

        Args:
            adata_de: AnnData with DE results
            method: DE method used

        Returns:
            Tuple of (confidence_scores, quality_categories)
            - confidence_scores: Array of scores 0-1 (higher = more confident)
            - quality_categories: Array of 'high', 'medium', 'low' categories
        """
        n_genes = adata_de.n_vars

        # Handle empty case (all genes filtered out)
        if n_genes == 0:
            return np.array([]), np.array([])

        confidence_scores = np.zeros(n_genes)
        quality_categories = np.array(["low"] * n_genes, dtype=object)

        # Get FDR values
        if "padj" in adata_de.var.columns:
            fdr_values = adata_de.var["padj"].values
        elif "FDR" in adata_de.var.columns:
            fdr_values = adata_de.var["FDR"].values
        else:
            # No FDR column, return low confidence for all
            return confidence_scores, quality_categories

        # Get fold-changes
        if "log2FoldChange" in adata_de.var.columns:
            log2fc_values = np.abs(adata_de.var["log2FoldChange"].values)
        elif "logFC" in adata_de.var.columns:
            log2fc_values = np.abs(adata_de.var["logFC"].values)
        else:
            # No FC column, use default
            log2fc_values = np.ones(n_genes)

        # Get mean expression (proxy for data quality)
        if "baseMean" in adata_de.var.columns:
            mean_expr = adata_de.var["baseMean"].values
        else:
            # Calculate from data
            mean_expr = np.array(adata_de.X.mean(axis=0)).flatten()

        # Normalize mean expression to 0-1 scale
        mean_expr_normalized = (mean_expr - mean_expr.min()) / (
            mean_expr.max() - mean_expr.min() + 1e-10
        )

        # Calculate confidence score (0-1 scale)
        for i in range(n_genes):
            fdr = fdr_values[i]
            log2fc = log2fc_values[i]
            expr = mean_expr_normalized[i]

            # Handle NaN values
            if np.isnan(fdr) or np.isnan(log2fc):
                confidence_scores[i] = 0.0
                quality_categories[i] = "low"
                continue

            # Confidence formula (0-1 scale):
            # - FDR component: 1 - min(fdr, 1)
            # - FC component: min(log2fc / 3, 1) (normalized to 0-1)
            # - Expression component: expr (already 0-1)
            fdr_score = 1.0 - min(fdr, 1.0)
            fc_score = min(log2fc / 3.0, 1.0)  # log2FC of 3 = max score
            expr_score = expr

            # Weighted average (FDR most important)
            confidence = (0.5 * fdr_score) + (0.3 * fc_score) + (0.2 * expr_score)
            confidence_scores[i] = confidence

            # Categorize quality
            if fdr < 0.01 and log2fc > 1.5 and expr > 0.3:
                quality_categories[i] = "high"
            elif fdr < 0.05 and log2fc > 1.0 and expr > 0.1:
                quality_categories[i] = "medium"
            else:
                quality_categories[i] = "low"

        return confidence_scores, quality_categories

    def _create_de_ir(
        self,
        method: str,
        groupby: str,
        group1: str,
        group2: str,
        min_expression_threshold: float = 1.0,
        min_fold_change: float = 1.5,
        min_pct_expressed: float = 0.1,
        max_out_pct_expressed: float = 0.5,
    ) -> AnalysisStep:
        """Create AnalysisStep IR for differential expression analysis."""
        # Ensure string types for Jinja2 template rendering
        group1 = str(group1)
        group2 = str(group2)

        # Build code template based on method
        if method == "deseq2_like":
            code_template = """
# DESeq2-like differential expression analysis
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

# Filter genes by expression threshold
if {{ min_expression_threshold }} > 0:
    gene_filter = (adata.X > {{ min_expression_threshold }}).sum(axis=0) >= 2
    if hasattr(gene_filter, "A1"):
        gene_filter = gene_filter.A1
    adata_de = adata[:, gene_filter].copy()
else:
    adata_de = adata.copy()

# Subset groups
group1_data = adata_de[adata_de.obs[{{ groupby | string | repr }}] == {{ group1 | string | repr }}]
group2_data = adata_de[adata_de.obs[{{ groupby | string | repr }}] == {{ group2 | string | repr }}]

# Extract expression matrices
group1_expr = group1_data.X.toarray() if hasattr(group1_data.X, 'toarray') else group1_data.X
group2_expr = group2_data.X.toarray() if hasattr(group2_data.X, 'toarray') else group2_data.X

# Calculate statistics
group1_mean = np.mean(group1_expr, axis=0)
group2_mean = np.mean(group2_expr, axis=0)

# Log2 fold change (with pseudocount)
log2_fold_change = np.log2((group2_mean + 1) / (group1_mean + 1))

# Statistical test (t-test)
p_values = []
for i in range(adata_de.n_vars):
    _, p_val = stats.ttest_ind(group1_expr[:, i], group2_expr[:, i])
    p_values.append(p_val)

# Multiple testing correction (Benjamini-Hochberg FDR)
p_values = np.asarray(p_values, dtype=float)
p_adjusted = np.full(p_values.shape, np.nan)
finite = np.isfinite(p_values)  # a t-test gives no p-value for a constant gene
if finite.any():
    p_adjusted[finite] = multipletests(p_values[finite], method='fdr_bh')[1]

# Create results DataFrame
results_df = pd.DataFrame({
    'baseMean': (group1_mean + group2_mean) / 2,
    'log2FoldChange': log2_fold_change,
    'pvalue': p_values,
    'padj': p_adjusted
}, index=adata_de.var_names)

# Store results in AnnData
adata_de.uns[{{ ('de_results_' ~ group1 ~ '_vs_' ~ group2) | repr }}] = {'results_df': results_df}
"""
            library = "scipy"
            imports = [
                "import numpy as np",
                "import pandas as pd",
                "from scipy import stats",
                "from statsmodels.stats.multitest import multipletests",
            ]
        else:  # wilcoxon, t_test: the analysis itself, so the filters and the
            # correction are the ones the analysis ran
            code_template = """
from lobster.services.analysis.bulk_rnaseq_service import BulkRNASeqService

bulk_service = BulkRNASeqService(results_dir='bulk_results')
adata_de, de_stats, _ = bulk_service.run_differential_expression_analysis(
    adata=adata,
    groupby={{ groupby | string | repr }},
    group1={{ group1 | string | repr }},
    group2={{ group2 | string | repr }},
    method={{ method | repr }},
    min_expression_threshold={{ min_expression_threshold | repr }},
    min_fold_change={{ min_fold_change | repr }},
    min_pct_expressed={{ min_pct_expressed | repr }},
    max_out_pct_expressed={{ max_out_pct_expressed | repr }},
)
"""
            library = "lobster"
            imports = [
                "from lobster.services.analysis.bulk_rnaseq_service import BulkRNASeqService"
            ]

        return AnalysisStep(
            operation="differential_expression",
            tool_name="BulkRNASeqService.run_differential_expression_analysis",
            description=f"Differential expression analysis comparing {group1} vs {group2} using {method}",
            library=library,
            code_template=code_template,
            imports=imports,
            parameters={
                "method": method,
                "groupby": groupby,
                "group1": group1,
                "group2": group2,
                "min_expression_threshold": min_expression_threshold,
                "min_fold_change": min_fold_change,
                "min_pct_expressed": min_pct_expressed,
                "max_out_pct_expressed": max_out_pct_expressed,
            },
            parameter_schema={
                "method": {
                    "type": "string",
                    "description": "Statistical test method for DE analysis",
                    "default": "deseq2_like",
                    "enum": ["deseq2_like", "wilcoxon", "t_test"],
                },
                "groupby": {
                    "type": "string",
                    "description": "Column in .obs for grouping samples",
                },
                "group1": {
                    "type": "string",
                    "description": "First group for comparison (e.g., control)",
                },
                "group2": {
                    "type": "string",
                    "description": "Second group for comparison (e.g., treatment)",
                },
                "min_expression_threshold": {
                    "type": "number",
                    "description": "Minimum expression threshold for gene filtering",
                    "default": 1.0,
                },
                "min_fold_change": {
                    "type": "number",
                    "description": "Minimum fold-change threshold for biological significance",
                    "default": 1.5,
                },
                "min_pct_expressed": {
                    "type": "number",
                    "description": "Minimum fraction expressing in group1",
                    "default": 0.1,
                },
                "max_out_pct_expressed": {
                    "type": "number",
                    "description": "Maximum fraction expressing in group2",
                    "default": 0.5,
                },
            },
            input_entities=["adata"],
            output_entities=["adata_de"],
        )

    def _create_enrichment_ir(
        self,
        databases: List[str],
        gene_list: List[str],
        organism: str = "human",
        analysis_type: str = "GO",
        background_genes: Optional[List[str]] = None,
    ) -> AnalysisStep:
        """Create AnalysisStep IR for pathway enrichment analysis."""

        code_template = """
# Over-representation analysis (ORA) using GSEApy
import gseapy as gp

# Define gene set libraries
gene_sets = {{ databases }}

# Run enrichment analysis
enr_result = gp.enrichr(
    gene_list={{ gene_list }},
    gene_sets=gene_sets,
    organism={{ organism | string | repr }},
    background={{ background_genes }},
    cutoff=0.05  # Adjusted p-value cutoff
)

# Extract results
enrichment_df = enr_result.results

# Results contain:
# - Term: Pathway/GO term name
# - Overlap: Genes overlapping with term
# - P-value: Unadjusted p-value
# - Adjusted P-value: FDR-corrected p-value
# - Genes: List of overlapping gene symbols

# Filter significant terms
significant_terms = enrichment_df[enrichment_df['Adjusted P-value'] < 0.05]
"""

        return AnalysisStep(
            operation="pathway_enrichment",
            tool_name="BulkRNASeqService.run_pathway_enrichment",
            description=f"Over-representation analysis (ORA) using {analysis_type} database for {len(gene_list)} genes",
            library="gseapy",
            code_template=code_template,
            imports=["import gseapy as gp", "import pandas as pd"],
            parameters={
                "databases": databases,
                "gene_list": gene_list,
                "organism": organism,
                "analysis_type": analysis_type,
                "background_genes": background_genes,
            },
            parameter_schema={
                "databases": {
                    "type": "array",
                    "description": "List of gene set libraries to query",
                    "items": {"type": "string"},
                },
                "gene_list": {
                    "type": "array",
                    "description": "List of gene symbols for enrichment analysis",
                    "items": {"type": "string"},
                },
                "organism": {
                    "type": "string",
                    "description": "Organism name",
                    "default": "human",
                    "enum": ["human", "mouse", "rat"],
                },
                "analysis_type": {
                    "type": "string",
                    "description": "Type of enrichment database",
                    "default": "GO",
                    "enum": ["GO", "KEGG", "Reactome", "WikiPathways"],
                },
                "background_genes": {
                    "type": "array",
                    "description": "Background gene set (null for all detected genes)",
                    "items": {"type": "string"},
                    "nullable": True,
                },
            },
            input_entities=["gene_list"],
            output_entities=["enrichment_results"],
        )

    def _create_pydeseq2_ir(
        self,
        formula: str,
        contrast: List[str],
        alpha: float = 0.05,
        shrink_lfc: bool = True,
        n_cpus: int = 1,
    ) -> AnalysisStep:
        """Create AnalysisStep IR for pyDESeq2 analysis (for future use)."""

        code_template = """
# pyDESeq2 differential expression analysis
import numpy as np
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from pydeseq2.default_inference import DefaultInference

# Prepare count matrix (samples x genes) and metadata
# count_matrix and metadata must be aligned by sample IDs

# Initialize inference
inference = DefaultInference(n_cpus={{ n_cpus }})

# Create DESeq2 dataset
dds = DeseqDataSet(
    counts=count_matrix,  # samples x genes
    metadata=metadata,
    design={{ formula | string | repr }},
    inference=inference
)

# Fit dispersion and log fold changes
dds.deseq2()

# Run statistical tests
contrast = {{ contrast }}  # [factor, level1, level2]
ds = DeseqStats(dds, contrast=contrast, alpha={{ alpha }}, inference=inference)
ds.summary()

# Optional: LFC shrinkage for more accurate estimates
{% if shrink_lfc %}
# Shrink only when the contrast is one model coefficient (its second level is
# the reference level); pyDESeq2 names it after the design, e.g. 'condition[T.b]'
vector = np.asarray(ds.contrast_vector, dtype=float)
hits = np.flatnonzero(vector)
if len(hits) == 1 and vector[hits[0]] == 1:
    ds.lfc_shrink(coeff=ds.LFC.columns[hits[0]])
{% endif %}

# Extract results
results_df = ds.results_df

# Results contain:
# - baseMean: Mean normalized counts
# - log2FoldChange: Log2 fold change
# - lfcSE: Standard error of log2FC
# - stat: Wald statistic
# - pvalue: Unadjusted p-value
# - padj: FDR-adjusted p-value
"""

        return AnalysisStep(
            operation="pydeseq2_analysis",
            tool_name="BulkRNASeqService.run_pydeseq2_analysis",
            description=f"DESeq2-style analysis using negative binomial GLM with formula: {formula}",
            library="pydeseq2",
            code_template=code_template,
            imports=[
                "from pydeseq2.dds import DeseqDataSet",
                "from pydeseq2.ds import DeseqStats",
                "from pydeseq2.default_inference import DefaultInference",
            ],
            parameters={
                "formula": formula,
                "contrast": contrast,
                "alpha": alpha,
                "shrink_lfc": shrink_lfc,
                "n_cpus": n_cpus,
            },
            parameter_schema={
                "formula": {
                    "type": "string",
                    "description": "R-style design formula (e.g., '~condition + batch')",
                },
                "contrast": {
                    "type": "array",
                    "description": "Contrast specification [factor, level1, level2]",
                    "items": {"type": "string"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "alpha": {
                    "type": "number",
                    "description": "Significance threshold for multiple testing",
                    "default": 0.05,
                },
                "shrink_lfc": {
                    "type": "boolean",
                    "description": "Apply log fold change shrinkage",
                    "default": True,
                },
                "n_cpus": {
                    "type": "integer",
                    "description": "Number of CPUs for parallel processing",
                    "default": 1,
                },
            },
            input_entities=["count_matrix", "metadata"],
            output_entities=["results_df"],
        )
