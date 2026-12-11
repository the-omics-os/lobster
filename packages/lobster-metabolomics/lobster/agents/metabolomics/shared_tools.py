"""
Shared tools for metabolomics analysis (LC-MS, GC-MS, NMR platforms).

This module provides the analysis tools of the metabolomics expert agent,
each wrapping a stateless service method, with the one error reply of
``lobster.core.tool_contract``. Tools auto-detect platform type and use
appropriate defaults.

Following the same factory pattern as proteomics shared_tools.py.
"""

from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
from langchain_core.tools import tool

from lobster.agents.metabolomics.config import (
    MetabPlatformConfig,
    detect_platform_type,
    get_platform_config,
)
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolRefusal, require_modality
from lobster.services.analysis.metabolomics_analysis_service import (
    MetabolomicsAnalysisError,
    MetabolomicsAnalysisService,
    check_fold_change_threshold,
)
from lobster.services.annotation.metabolomics_annotation_service import (
    MetabolomicsAnnotationService,
)
from lobster.services.quality.metabolomics_preprocessing_service import (
    MetabolomicsPreprocessingService,
)
from lobster.services.quality.metabolomics_quality_service import (
    MetabolomicsQualityService,
)
from lobster.services.data_management.modality_management_service import (
    ModalityManagementService,
)
from lobster.utils.logger import get_logger

logger = get_logger(__name__)

#: Registered adapter of each platform
PLATFORM_ADAPTERS = {
    "lc_ms": "metabolomics_lc_ms",
    "gc_ms": "metabolomics_gc_ms",
    "nmr": "metabolomics_nmr",
}

#: Table formats the adapters read
TABLE_SUFFIXES = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".h5ad")

#: Raw and exchange formats without a reader; what to export instead
UNREAD_FORMATS = {
    ".mzml": "an mzML file",
    ".raw": "a vendor raw file",
    ".d": "a vendor raw folder",
    ".wiff": "a vendor raw file",
    ".mztab": "an mzTab file",
    ".mztabm": "an mzTab-M file",
}
EXPORT_HINT = (
    "Export a feature table (MS-DIAL, XCMS, MZmine) as CSV, TSV or "
    "XLSX and import that."
)
ORIENTATIONS = ("auto", "samples_by_features", "features_by_samples")


def _platform_from_table(path: Path) -> str:
    """Platform a feature table belongs to, read from its header row."""
    import pandas as pd

    if path.suffix.lower() in (".xlsx", ".xls"):
        header = pd.read_excel(path, nrows=0).columns
    else:
        header = pd.read_csv(path, nrows=0, sep=None, engine="python").columns
    names = {str(c).strip().lower() for c in header}
    if names & {"ppm", "chemical_shift", "chemical shift (ppm)", "fwhm"}:
        return "nmr"
    if names & {"retention_index", "ri", "retention index"}:
        return "gc_ms"
    return "lc_ms"


def _with_fold_changes(stats_ir: AnalysisStep, fc_ir: AnalysisStep) -> AnalysisStep:
    """One step for both calls: the session stores the fold changes computed on
    the statistics result, so the notebook computes them there too."""
    fc_code = fc_ir.code_template.replace("    adata,\n", "    adata_stats,\n", 1)
    stats_ir.code_template += "\n\n" + fc_code
    stats_ir.description = (
        "Run univariate statistics with FDR correction and fold changes"
    )
    stats_ir.parameters.update(fc_ir.parameters)
    stats_ir.parameter_schema.update(fc_ir.parameter_schema)
    stats_ir.output_entities = list(fc_ir.output_entities)
    return stats_ir


def _check_ion_mode(adata, ion_mode: str) -> None:
    """Refuse when the data states one ionization mode and the call names another."""
    modes = ("positive", "negative")
    if ion_mode not in modes:
        raise ToolRefusal(
            f"cannot annotate in ion mode '{ion_mode}'",
            "the ion mode is not one this tool knows.",
            "Call the tool again with a valid ion_mode.",
            valid_values=modes,
        )
    if "ionization_mode" not in adata.obs.columns:
        return
    stated = adata.obs["ionization_mode"].astype(str).str.strip().str.lower()

    def mode_of(value: str) -> str:
        if value.startswith("pos") or value.endswith("+"):
            return "positive"
        if value.startswith("neg") or value.endswith("-"):
            return "negative"
        return "unknown"

    found = sorted({mode_of(v) for v in stated})
    if "unknown" in found:
        raise ToolRefusal(
            "cannot check the ion mode against the data",
            "obs['ionization_mode'] holds values other than positive/negative "
            f"(for example {next(v for v in stated if mode_of(v) == 'unknown')!r}).",
            "Correct obs['ionization_mode'], or remove the column.",
        )
    if len(found) == 2:
        raise ToolRefusal(
            "cannot annotate in one ion mode",
            "obs['ionization_mode'] holds both positive and negative rows.",
            "Split the data by ion mode and annotate each part, or pass "
            "ion_mode matching one part after filtering.",
        )
    if found[0] != ion_mode:
        raise ToolRefusal(
            f"cannot annotate in ion mode '{ion_mode}'",
            f"the data was measured in {found[0]} mode (obs['ionization_mode']).",
            f"Call the tool again with ion_mode='{found[0]}'.",
            valid_values=found,
        )


# =============================================================================
# SHARED TOOL FACTORY
# =============================================================================


def create_shared_tools(
    data_manager: DataManagerV2,
    quality_service: MetabolomicsQualityService,
    preprocessing_service: MetabolomicsPreprocessingService,
    analysis_service: MetabolomicsAnalysisService,
    annotation_service: MetabolomicsAnnotationService,
    force_platform_type: Optional[str] = None,
    agent_name: str = "metabolomics_expert",
) -> List[Callable]:
    """
    Create shared metabolomics tools with platform auto-detection.

    These tools are used by the metabolomics expert agent. Each tool auto-detects
    the platform type (LC-MS, GC-MS, NMR) and applies appropriate defaults.

    Args:
        data_manager: DataManagerV2 instance for modality management
        quality_service: MetabolomicsQualityService for QC operations
        preprocessing_service: MetabolomicsPreprocessingService for filtering/imputation/normalization
        analysis_service: MetabolomicsAnalysisService for statistics and multivariate analysis
        annotation_service: MetabolomicsAnnotationService for m/z annotation and lipid classification
        force_platform_type: Override auto-detection ("lc_ms", "gc_ms", or "nmr").
            Kept for direct callers; the graph does not pass it

    Returns:
        List of the analysis tool functions to be added to agent tools
    """
    _forced_platform_type = force_platform_type

    def _get_platform_for_modality(modality_name: str) -> MetabPlatformConfig:
        """Get platform config for a modality, using detection or forced type."""
        if _forced_platform_type:
            return get_platform_config(_forced_platform_type)

        try:
            adata = data_manager.get_modality(modality_name)
            detected_type = detect_platform_type(adata)
            return get_platform_config(detected_type)
        except ValueError:
            # Default to lc_ms if modality not found
            return get_platform_config("lc_ms")

    # =========================================================================
    # Tool 1: Import
    # =========================================================================

    @tool
    def import_metabolomics_data(
        file_path: str,
        modality_name: str = "",
        platform: str = "auto",
        orientation: str = "auto",
        sample_metadata_path: str = "",
    ) -> str:
        """
        Import a metabolomics feature table as a new modality.

        Reads CSV, TSV, TXT and Excel tables whose rows are samples or features,
        and h5ad files. A column named like m/z, retention time or metabolite
        name marks feature metadata; text columns named like group, batch or
        sample_type mark sample metadata.

        Args:
            file_path: Path to the feature table (relative to the workspace or
                absolute)
            modality_name: Name for the new modality; the file name without its
                suffix when empty
            platform: "lc_ms" (default), "gc_ms" or "nmr"; "auto" reads the
                table header (ppm columns mean NMR, retention_index GC-MS)
            orientation: "auto", "samples_by_features" or "features_by_samples"
            sample_metadata_path: Optional CSV/TSV sheet keyed by sample name in
                its first column, joined onto the sample metadata

        Returns:
            str: Shape of the new modality, the adapter and how the table's
            orientation was decided
        """
        if orientation not in ORIENTATIONS:
            raise ToolRefusal(
                f"cannot use orientation '{orientation}'",
                "the orientation is not one this tool knows.",
                "Call the tool again with a valid orientation.",
                valid_values=ORIENTATIONS,
            )
        path = Path(file_path)
        if not path.is_absolute() and data_manager.workspace_path:
            path = Path(data_manager.workspace_path) / path
        suffix = path.suffix.lower()
        if suffix in UNREAD_FORMATS:
            raise ToolRefusal(
                f"cannot import {UNREAD_FORMATS[suffix]}",
                "no reader for this format is installed.",
                EXPORT_HINT,
            )
        if suffix not in TABLE_SUFFIXES and not path.is_dir():
            raise ToolRefusal(
                f"cannot import a '{suffix}' file",
                "the format is not one this tool reads.",
                EXPORT_HINT,
                valid_values=TABLE_SUFFIXES,
            )
        if not path.exists():
            raise ToolRefusal(
                f"cannot import '{file_path}'",
                "the file does not exist.",
                "Check the path with the workspace file tools, then import it.",
            )

        if platform == "auto":
            detected = (
                _platform_from_table(path)
                if suffix not in (".h5ad",) and not path.is_dir()
                else "lc_ms"
            )
        elif platform in PLATFORM_ADAPTERS:
            detected = platform
        else:
            raise ToolRefusal(
                f"cannot import for platform '{platform}'",
                "the platform is not one this tool knows.",
                "Call the tool again with a valid platform.",
                valid_values=("auto",) + tuple(PLATFORM_ADAPTERS),
            )
        adapter = PLATFORM_ADAPTERS[detected]

        name = modality_name.strip() or path.name.split(".")[0]
        kwargs = {"orientation": orientation}
        sheet = sample_metadata_path.strip()
        if sheet:
            sheet_path = Path(sheet)
            if not sheet_path.is_absolute() and data_manager.workspace_path:
                sheet_path = Path(data_manager.workspace_path) / sheet_path
            kwargs["sample_metadata_path"] = str(sheet_path)

        # The service raises a ValueError when the name is taken or the file
        # is not where it was said to be; both are refusals.
        if name in data_manager.list_modalities():
            raise ToolRefusal(
                f"cannot import as '{name}'",
                "a modality with this name is already loaded.",
                "Pass a new modality_name, or remove the loaded modality first.",
                valid_values=data_manager.list_modalities(),
            )
        try:
            adata, stats, ir = ModalityManagementService(data_manager).load_modality(
                modality_name=name,
                file_path=str(path),
                adapter=adapter,
                **kwargs,
            )
        except ValueError as error:
            # The adapter's table guards name what is wrong with the table.
            if str(error).startswith(
                ("cannot decide the table's orientation", "sample names are not unique")
            ):
                raise ToolRefusal(
                    "cannot import this table",
                    str(error),
                    "Pass orientation='samples_by_features' or "
                    "'features_by_samples', or make the first column hold one "
                    "unique sample name per row.",
                ) from error
            raise

        load_info = adata.uns.get("load_orientation", {})
        sample_columns = [
            c
            for c in adata.obs.columns
            if c not in ("n_counts", "n_genes") and adata.obs[c].dtype.kind in "OUSb"
        ]
        data_manager.log_tool_usage(
            tool_name="import_metabolomics_data",
            parameters={
                "file_path": str(path),
                "modality_name": name,
                "platform": detected,
                "orientation": orientation,
                "sample_metadata_path": sheet,
            },
            description=(
                f"Imported {adata.n_obs} samples x {adata.n_vars} features "
                f"from {path.name} ({detected})"
            ),
            ir=ir,
            agent=agent_name,
        )

        response = f"Import complete: '{name}'.\n\n"
        response += "**Imported Data:**\n"
        response += f"- Samples: {adata.n_obs}\n"
        response += f"- Features: {adata.n_vars}\n"
        response += f"- Platform: {detected} (adapter {adapter})\n"
        response += f"- Table orientation: {load_info.get('orientation', 'unknown')}"
        if load_info.get("decided_by"):
            response += f", decided by {load_info['decided_by']}"
        response += "\n"
        if sample_columns:
            response += f"- Sample metadata columns: {', '.join(sample_columns)}\n"
        else:
            response += (
                "- Sample metadata columns: none; pass sample_metadata_path to "
                "join a sample sheet (group, batch, sample_type)\n"
            )
        sheet_info = adata.uns.get("sample_metadata")
        if sheet_info:
            response += (
                f"- Sample sheet: {sheet_info['matched']} of {adata.n_obs} "
                "samples matched"
            )
            if sheet_info.get("unmatched"):
                response += f"; not matched: {', '.join(sheet_info['unmatched'][:5])}"
            response += "\n"
        response += f"\n**New modality created**: '{name}'"
        return response

    import_metabolomics_data.metadata = {"categories": ["IMPORT"], "provenance": True}
    import_metabolomics_data.tags = ["IMPORT"]

    # =========================================================================
    # Tool 2: Quality Assessment
    # =========================================================================

    @tool
    def assess_metabolomics_quality(
        modality_name: str,
        qc_label: str = "QC",
        rsd_threshold: float = 30.0,
    ) -> str:
        """
        Run comprehensive quality assessment on metabolomics data.

        Computes per-feature RSD, TIC distribution, QC sample reproducibility,
        and missing value profiling. Flags high-variability features.

        Args:
            modality_name: Name of the metabolomics modality to assess
            qc_label: Label for QC/pooled samples in sample_type column
            rsd_threshold: RSD threshold (%) for flagging high-variability features

        Returns:
            str: Quality assessment report
        """
        adata = require_modality(data_manager, modality_name)
        adata_qc, stats, ir = quality_service.assess_quality(
            adata, qc_label=qc_label, rsd_threshold=rsd_threshold
        )

        result_name = f"{modality_name}_quality_assessed"
        data_manager.store_modality(
            name=result_name,
            adata=adata_qc,
            parent_name=modality_name,
            step_summary=f"Quality assessed: median RSD={stats['median_rsd']:.1f}%, missing={stats['missing_pct']:.1f}%",
        )

        data_manager.log_tool_usage(
            tool_name="assess_metabolomics_quality",
            parameters={
                "modality_name": modality_name,
                "qc_label": qc_label,
                "rsd_threshold": rsd_threshold,
            },
            description="Assessed metabolomics data quality",
            ir=ir,
            agent=agent_name,
        )

        response = f"Quality assessment complete for '{modality_name}'.\n\n"
        response += "**Quality Metrics:**\n"
        response += f"- Samples: {stats['n_samples']}\n"
        response += f"- Features: {stats['n_features']}\n"
        response += f"- Median RSD: {stats['median_rsd']:.1f}%\n"
        response += (
            f"- High RSD features (>{rsd_threshold}%): {stats['high_rsd_features']}\n"
        )
        response += f"- Missing values: {stats['missing_pct']:.1f}%\n"
        response += f"- TIC CV: {stats['tic_cv']:.1f}%\n"

        if stats.get("qc_stats"):
            qc = stats["qc_stats"]
            response += "\n**QC Sample Evaluation:**\n"
            response += f"- QC samples: {qc.get('n_qc_samples', 0)}\n"
            response += f"- Median QC RSD: {qc.get('median_qc_rsd', 0):.1f}%\n"
            response += (
                f"- Features below threshold: {qc.get('features_below_threshold', 0)}\n"
            )

        response += f"\n**New modality created**: '{result_name}'"
        return response

    assess_metabolomics_quality.metadata = {
        "categories": ["QUALITY"],
        "provenance": True,
    }
    assess_metabolomics_quality.tags = ["QUALITY"]

    # =========================================================================
    # Tool 2: Feature Filtering
    # =========================================================================

    @tool
    def filter_metabolomics_features(
        modality_name: str,
        min_prevalence: float = 0.5,
        max_rsd: float = None,
        blank_ratio_threshold: float = None,
        blank_label: str = "blank",
    ) -> str:
        """
        Filter metabolomics features by prevalence, RSD, and blank ratio.

        Removes features with too many missing values, excessive variability,
        or high blank-to-sample ratios (blank subtraction).

        Args:
            modality_name: Name of the metabolomics modality to filter
            min_prevalence: Minimum fraction of samples with non-NaN values (0-1)
            max_rsd: Maximum QC RSD (%); requires quality assessment with QC rows
            blank_ratio_threshold: Maximum blank/sample intensity ratio; requires
                rows labelled blank_label in obs['sample_type']
            blank_label: Label of blank (solvent-only) rows in obs['sample_type']

        Returns:
            str: Filtering results with counts per criterion
        """
        adata = require_modality(data_manager, modality_name)
        adata_filtered, stats, ir = preprocessing_service.filter_features(
            adata,
            min_prevalence=min_prevalence,
            max_rsd=max_rsd,
            blank_ratio_threshold=blank_ratio_threshold,
            blank_label=blank_label,
        )

        result_name = f"{modality_name}_filtered"
        data_manager.store_modality(
            name=result_name,
            adata=adata_filtered,
            parent_name=modality_name,
            step_summary=f"Filtered: {stats['n_before']} -> {stats['n_after']} features",
        )

        data_manager.log_tool_usage(
            tool_name="filter_metabolomics_features",
            parameters={
                "modality_name": modality_name,
                "min_prevalence": min_prevalence,
                "max_rsd": max_rsd,
                "blank_ratio_threshold": blank_ratio_threshold,
                "blank_label": blank_label,
            },
            description="Filtered metabolomics features",
            ir=ir,
            agent=agent_name,
        )

        response = f"Feature filtering complete for '{modality_name}'.\n\n"
        response += "**Filtering Results:**\n"
        response += f"- Features before: {stats['n_before']}\n"
        response += f"- Features after: {stats['n_after']}\n"
        response += f"- Removed (prevalence < {min_prevalence}): {stats['n_removed_prevalence']}\n"
        response += f"- Removed (high RSD): {stats['n_removed_rsd']}\n"
        response += f"- Removed (blank ratio): {stats['n_removed_blank']}\n"
        response += f"- Total removed: {stats['n_removed_total']}\n"
        response += f"\n**New modality created**: '{result_name}'"
        return response

    filter_metabolomics_features.metadata = {
        "categories": ["FILTER"],
        "provenance": True,
    }
    filter_metabolomics_features.tags = ["FILTER"]

    # =========================================================================
    # Tool 3: Missing Value Imputation
    # =========================================================================

    @tool
    def handle_missing_values(
        modality_name: str,
        method: str = "knn",
        knn_neighbors: int = 5,
    ) -> str:
        """
        Impute missing values in metabolomics data.

        Supports KNN, minimum/2, LOD/2, median, and MICE imputation methods.
        Stores pre-imputation data in a layer for comparison.

        Args:
            modality_name: Name of the metabolomics modality
            method: Imputation method: "knn", "min", "lod_half", "median", or "mice"
            knn_neighbors: Number of neighbors for KNN imputation

        Returns:
            str: Imputation results
        """
        valid_methods = ["knn", "min", "lod_half", "median", "mice"]
        if method not in valid_methods:
            raise ToolRefusal(
                f"cannot impute with method '{method}'",
                "the method is not one this tool runs.",
                "Call the tool again with one of the valid methods.",
                valid_values=valid_methods,
            )

        adata = require_modality(data_manager, modality_name)
        adata_imputed, stats, ir = preprocessing_service.impute_missing_values(
            adata, method=method, knn_neighbors=knn_neighbors
        )

        result_name = f"{modality_name}_imputed"
        data_manager.store_modality(
            name=result_name,
            adata=adata_imputed,
            parent_name=modality_name,
            step_summary=f"Imputed {stats['n_values_imputed']} values using {method}",
        )

        data_manager.log_tool_usage(
            tool_name="handle_missing_values",
            parameters={
                "modality_name": modality_name,
                "method": method,
                "knn_neighbors": knn_neighbors,
            },
            description=f"Imputed missing values using {method}",
            ir=ir,
            agent=agent_name,
        )

        response = f"Missing value imputation complete for '{modality_name}'.\n\n"
        response += "**Imputation Results:**\n"
        response += f"- Method: {stats['method_used']}\n"
        response += f"- Values imputed: {stats['n_values_imputed']}\n"
        response += f"- Percentage imputed: {stats['pct_imputed']:.1f}%\n"
        response += f"\n**New modality created**: '{result_name}'"
        return response

    handle_missing_values.metadata = {"categories": ["PREPROCESS"], "provenance": True}
    handle_missing_values.tags = ["PREPROCESS"]

    # =========================================================================
    # Tool 4: Normalization
    # =========================================================================

    @tool
    def normalize_metabolomics(
        modality_name: str,
        method: str = "pqn",
        log_transform: bool = True,
        reference_sample: str = None,
    ) -> str:
        """
        Normalize metabolomics data using standard methods.

        Supports PQN (gold standard), TIC, Internal Standard, median, and quantile
        normalization. Optionally applies log2 transformation.

        Args:
            modality_name: Name of the metabolomics modality
            method: Normalization method: "pqn", "tic", "is", "median", or "quantile"
            log_transform: Apply log2 transformation after normalization
            reference_sample: For IS normalization: comma-separated IS feature names

        Returns:
            str: Normalization results
        """
        adata = require_modality(data_manager, modality_name)

        adata_norm, stats, ir = preprocessing_service.normalize(
            adata,
            method=method,
            log_transform=log_transform,
            reference_sample=reference_sample,
        )

        result_name = f"{modality_name}_normalized"
        data_manager.store_modality(
            name=result_name,
            adata=adata_norm,
            parent_name=modality_name,
            step_summary=f"Normalized using {method}, log2={log_transform}",
        )

        data_manager.log_tool_usage(
            tool_name="normalize_metabolomics",
            parameters={
                "modality_name": modality_name,
                "method": method,
                "log_transform": log_transform,
                "reference_sample": reference_sample,
            },
            description=f"Normalized metabolomics data using {method}",
            ir=ir,
            agent=agent_name,
        )

        response = f"Normalization complete for '{modality_name}'.\n\n"
        response += "**Normalization Results:**\n"
        response += f"- Method: {stats['method']}\n"
        response += f"- Log2 transformed: {stats['log_transformed']}\n"
        response += f"- Normalization factor range: [{stats['normalization_range'][0]:.3f}, {stats['normalization_range'][1]:.3f}]\n"
        if stats.get("input_looks_log"):
            response += (
                "- Warning: the input values were all below 50, which looks "
                "like an already log-scaled table; log2 was applied again. "
                "Use log_transform=False on such data.\n"
            )
        response += f"\n**New modality created**: '{result_name}'"
        return response

    normalize_metabolomics.metadata = {"categories": ["PREPROCESS"], "provenance": True}
    normalize_metabolomics.tags = ["PREPROCESS"]

    # =========================================================================
    # Tool 5: Batch Effect Correction
    # =========================================================================

    @tool
    def correct_batch_effects(
        modality_name: str,
        batch_key: str,
        method: str = "combat",
        qc_label: str = "QC",
        run_order_column: str = "",
        group_column: str = "",
    ) -> str:
        """
        Correct batch effects in metabolomics data.

        Supports ComBat (parametric empirical Bayes), median centering,
        and QC-RLSC (QC-based signal correction using LOWESS smoothing).

        Args:
            modality_name: Name of the metabolomics modality
            batch_key: Column in obs containing batch labels
            method: Correction method: "combat", "median_centering", or "qc_rlsc"
            qc_label: Label for QC samples in obs['sample_type'] (required for
                qc_rlsc)
            run_order_column: Column in obs with the injection order (qc_rlsc);
                empty uses the row order
            group_column: Column in obs with study groups; the call is refused
                when each group sits in a single batch

        Returns:
            str: Batch correction results
        """
        adata = require_modality(data_manager, modality_name)
        adata_corrected, stats, ir = preprocessing_service.correct_batch_effects(
            adata,
            batch_key=batch_key,
            method=method,
            qc_label=qc_label,
            run_order_column=run_order_column,
            group_column=group_column,
        )

        result_name = f"{modality_name}_batch_corrected"
        data_manager.store_modality(
            name=result_name,
            adata=adata_corrected,
            parent_name=modality_name,
            step_summary=f"Batch corrected using {method}, {stats['n_batches']} batches",
        )

        data_manager.log_tool_usage(
            tool_name="correct_batch_effects",
            parameters={
                "modality_name": modality_name,
                "batch_key": batch_key,
                "method": method,
                "qc_label": qc_label,
                "run_order_column": run_order_column,
                "group_column": group_column,
            },
            description=f"Corrected batch effects using {method}",
            ir=ir,
            agent=agent_name,
        )

        response = f"Batch correction complete for '{modality_name}'.\n\n"
        response += "**Batch Correction Results:**\n"
        response += f"- Method: {stats['method']}\n"
        response += f"- Number of batches: {stats['n_batches']}\n"
        if stats.get("batch_sizes"):
            response += f"- Batch sizes: {stats['batch_sizes']}\n"
        if stats.get("correction_summary"):
            response += f"- Summary: {stats['correction_summary']}\n"
        if stats.get("run_order"):
            response += f"- Run order: {stats['run_order']}\n"
        if stats.get("qc_per_batch"):
            response += f"- QC rows per batch: {stats['qc_per_batch']}\n"
        response += f"\n**New modality created**: '{result_name}'"
        return response

    correct_batch_effects.metadata = {"categories": ["PREPROCESS"], "provenance": True}
    correct_batch_effects.tags = ["PREPROCESS"]

    # =========================================================================
    # Tool 6: Univariate Statistics + Fold Changes
    # =========================================================================

    @tool
    def run_metabolomics_statistics(
        modality_name: str,
        group_column: str,
        method: str = "auto",
        fdr_method: str = "fdr_bh",
        fold_change_threshold: float = 1.5,
        reference_group: str = None,
        data_scale: str = "log",
    ) -> str:
        """
        Run univariate statistics with FDR correction and fold change analysis.

        Performs statistical testing (t-test/Wilcoxon/ANOVA/Kruskal-Wallis) with
        multiple testing correction, then computes log2 fold changes.

        Args:
            modality_name: Name of the metabolomics modality
            group_column: Column in obs containing group labels (e.g., "condition")
            method: Statistical test: "auto", "ttest", "wilcoxon", "anova", or "kruskal"
            fdr_method: FDR correction method (default: Benjamini-Hochberg)
            fold_change_threshold: Fold change (> 1) for up/down: |log2FC| > log2(threshold)
            reference_group: Group every other group is compared with; the first
                group by name when not given
            data_scale: "log" (default: X holds log values) or "raw" (X holds raw
                intensities; fold changes are ratios)

        Returns:
            str: Statistical analysis results with significant features and fold changes
        """
        try:
            check_fold_change_threshold(fold_change_threshold)
        except MetabolomicsAnalysisError as e:
            raise ToolRefusal(
                "cannot use this fold_change_threshold",
                str(e),
                "Pass a fold change above 1, for example 1.5 or 2.",
            ) from None
        adata = require_modality(data_manager, modality_name)
        # Step 1: Run univariate statistics
        adata_stats, stats, stats_ir = analysis_service.run_univariate_statistics(
            adata, group_column=group_column, method=method, fdr_method=fdr_method
        )

        # Step 2: Calculate fold changes on the same data
        adata_fc, fc_stats, fc_ir = analysis_service.calculate_fold_changes(
            adata_stats,
            group_column=group_column,
            reference_group=reference_group,
            log_space=None if data_scale == "log" else False,
            fold_change_threshold=fold_change_threshold,
        )

        result_name = f"{modality_name}_statistics"
        data_manager.store_modality(
            name=result_name,
            adata=adata_fc,
            parent_name=modality_name,
            step_summary=(
                f"Statistics: {stats['n_significant_fdr']} significant (FDR), "
                f"FC: {fc_stats['n_upregulated']} up / {fc_stats['n_downregulated']} down"
            ),
        )

        data_manager.log_tool_usage(
            tool_name="run_metabolomics_statistics",
            parameters={
                "modality_name": modality_name,
                "group_column": group_column,
                "method": method,
                "fdr_method": fdr_method,
                "fold_change_threshold": fold_change_threshold,
                "reference_group": reference_group,
                "data_scale": data_scale,
            },
            description="Ran univariate statistics with fold change analysis",
            ir=_with_fold_changes(stats_ir, fc_ir),
            agent=agent_name,
        )

        response = f"Statistical analysis complete for '{modality_name}'.\n\n"
        response += "**Univariate Statistics:**\n"
        response += f"- Method: {stats['method_used']}\n"
        response += f"- Features tested: {stats['n_tested']}\n"
        response += f"- Significant (raw p < 0.05): {stats['n_significant_raw']}\n"
        response += f"- Significant (FDR < 0.05): {stats['n_significant_fdr']}\n"
        response += f"- Groups: {stats['groups']}\n"

        if stats.get("n_without_group"):
            response += (
                f"- Rows without a group (left out): {stats['n_without_group']}\n"
            )
        if stats.get("min_possible_p") is not None and stats["min_possible_p"] >= 0.05:
            response += (
                f"- Warning: with {stats['group_sizes']} the smallest possible "
                f"p-value of the rank test is {stats['min_possible_p']:.2g}; it "
                "cannot reach 0.05. Pass method='ttest' for a Welch t-test on "
                "log data.\n"
            )
        response += (
            f"\n**Fold Change Summary (every group vs {fc_stats['reference']}):**\n"
        )
        cut = np.log2(fold_change_threshold)
        response += f"- Upregulated (log2FC > {cut:.3g}): {fc_stats['n_upregulated']}\n"
        response += (
            f"- Downregulated (log2FC < -{cut:.3g}): {fc_stats['n_downregulated']}\n"
        )
        response += f"- Comparisons: {', '.join(fc_stats['comparisons'])}\n"
        response += f"- Data scale: {data_scale}\n"

        response += f"\n**New modality created**: '{result_name}'"
        return response

    run_metabolomics_statistics.metadata = {
        "categories": ["ANALYZE"],
        "provenance": True,
    }
    run_metabolomics_statistics.tags = ["ANALYZE"]

    # =========================================================================
    # Tool 7: Multivariate Analysis (PCA / PLS-DA / OPLS-DA)
    # =========================================================================

    @tool
    def run_multivariate_analysis(
        modality_name: str,
        method: str = "pca",
        n_components: int = 2,
        group_column: str = None,
        permutation_test: bool = True,
        random_state: int = 0,
    ) -> str:
        """
        Run multivariate analysis: PCA, PLS-DA, or OPLS-DA.

        PCA for unsupervised overview, PLS-DA for supervised classification with
        VIP scores, OPLS-DA for separating predictive from orthogonal variation.

        Args:
            modality_name: Name of the metabolomics modality
            method: Analysis method: "pca", "plsda", or "oplsda"
            n_components: Number of components to compute
            group_column: Column in obs with group labels (required for plsda/oplsda)
            permutation_test: Run permutation test of the cross-validated Q2
                (plsda/oplsda)
            random_state: Seed of the cross-validation folds and the permutations

        Returns:
            str: Method-specific results
        """
        valid_methods = ["pca", "plsda", "oplsda"]
        if method not in valid_methods:
            raise ToolRefusal(
                f"cannot run method '{method}'",
                "the method is not one this tool runs.",
                "Call the tool again with one of the valid methods.",
                valid_values=valid_methods,
            )

        if method in ("plsda", "oplsda") and not group_column:
            raise ToolRefusal(
                f"cannot run {method.upper()} without groups",
                f"{method.upper()} compares groups, and no obs column names them.",
                "Call the tool again with group_column set to the obs column "
                "that holds the group labels.",
            )

        adata = require_modality(data_manager, modality_name)
        if method == "pca":
            adata_result, stats, ir = analysis_service.run_pca(
                adata, n_components=n_components
            )
        elif method == "plsda":
            adata_result, stats, ir = analysis_service.run_pls_da(
                adata,
                group_column=group_column,
                n_components=n_components,
                permutation_test=permutation_test,
                random_state=random_state,
            )
        elif method == "oplsda":
            adata_result, stats, ir = analysis_service.run_opls_da(
                adata,
                group_column=group_column,
                n_orthogonal=1,
                n_predictive=n_components,
                permutation_test=permutation_test,
                random_state=random_state,
            )

        result_name = f"{modality_name}_{method}"
        data_manager.store_modality(
            name=result_name,
            adata=adata_result,
            parent_name=modality_name,
            step_summary=f"Multivariate analysis: {method.upper()}",
        )

        data_manager.log_tool_usage(
            tool_name="run_multivariate_analysis",
            parameters={
                "modality_name": modality_name,
                "method": method,
                "n_components": n_components,
                "group_column": group_column,
                "permutation_test": permutation_test,
                "random_state": random_state,
            },
            description=f"Ran {method.upper()} multivariate analysis",
            ir=ir,
            agent=agent_name,
        )

        # Build method-specific response
        response = f"Multivariate analysis ({method.upper()}) complete for '{modality_name}'.\n\n"

        if method == "pca":
            response += "**PCA Results:**\n"
            response += f"- Components: {stats['n_components']}\n"
            response += f"- Total variance explained: {stats['total_variance_explained']:.1f}%\n"
            var_explained = stats.get("variance_explained", [])
            for i, var in enumerate(var_explained[:5]):
                response += f"  - PC{i + 1}: {var:.1f}%\n"

        elif method == "plsda":
            response += "**PLS-DA Results:**\n"
            response += f"- Components: {stats['n_components']}\n"
            response += f"- R2: {stats['r2']:.3f}\n"
            response += f"- Q2: {stats['q2']:.3f}\n"
            response += f"- VIP > 1 features: {stats['vip_gt_1_count']}\n"
            if stats.get("permutation_p_value") is not None:
                response += (
                    f"- Permutation p-value: {stats['permutation_p_value']:.4f} "
                    f"({stats['permutation_statistic']} of the permuted labels, "
                    f"{stats['cv_folds']} {stats['cv_scheme']} folds, seed "
                    f"{stats['random_state']})\n"
                )
            # Overfitting warning
            if stats["r2"] - stats["q2"] > 0.3:
                response += "\n**WARNING**: R2-Q2 gap > 0.3, potential overfitting.\n"

        elif method == "oplsda":
            response += "**OPLS-DA Results:**\n"
            response += f"- R2: {stats['r2']:.3f}\n"
            response += f"- Q2: {stats['q2']:.3f}\n"
            response += f"- Orthogonal components: {stats['n_orthogonal']}\n"
            response += f"- Predictive components: {stats['n_predictive']}\n"
            if stats.get("permutation_p_value") is not None:
                response += (
                    f"- Permutation p-value: {stats['permutation_p_value']:.4f} "
                    f"({stats['permutation_statistic']} of the permuted labels, "
                    f"{stats['cv_folds']} {stats['cv_scheme']} folds, seed "
                    f"{stats['random_state']})\n"
                )
            if stats["r2"] - stats["q2"] > 0.3:
                response += "\n**WARNING**: R2-Q2 gap > 0.3, potential overfitting.\n"

        if method in ("plsda", "oplsda") and stats.get("n_without_group"):
            response += (
                f"- Rows without a group (left out): {stats['n_without_group']}\n"
            )
        response += f"\n**New modality created**: '{result_name}'"
        return response

    run_multivariate_analysis.metadata = {"categories": ["ANALYZE"], "provenance": True}
    run_multivariate_analysis.tags = ["ANALYZE"]

    # =========================================================================
    # Tool 8: Metabolite Annotation
    # =========================================================================

    @tool
    def annotate_metabolites(
        modality_name: str,
        ppm_tolerance: float = 10.0,
        adducts: str = None,
        ion_mode: str = "positive",
    ) -> str:
        """
        Annotate metabolites by m/z matching against reference database.

        Matches observed m/z values against a bundled database of ~80 common
        metabolites with adduct correction and ppm tolerance matching.
        Assigns MSI level 2 (putative annotation) for m/z-only matches.

        Args:
            modality_name: Name of the metabolomics modality
            ppm_tolerance: Mass accuracy tolerance in ppm (default: 10)
            adducts: Comma-separated adduct list (default: mode-appropriate set)
            ion_mode: Ionization mode: "positive" or "negative"; the call is
                refused when obs['ionization_mode'] says otherwise

        Returns:
            str: Annotation results with annotation rate and MSI levels
        """
        adata = require_modality(data_manager, modality_name)
        _check_ion_mode(adata, ion_mode)
        # Parse adducts string if provided
        adduct_list = None
        if adducts:
            adduct_list = [a.strip() for a in adducts.split(",")]

        adata_ann, stats, ir = annotation_service.annotate_by_mz(
            adata,
            ppm_tolerance=ppm_tolerance,
            adducts=adduct_list,
            ion_mode=ion_mode,
        )

        result_name = f"{modality_name}_annotated"
        data_manager.store_modality(
            name=result_name,
            adata=adata_ann,
            parent_name=modality_name,
            step_summary=f"Annotated: {stats['n_annotated']} features ({stats['annotation_rate_pct']:.1f}%)",
        )

        data_manager.log_tool_usage(
            tool_name="annotate_metabolites",
            parameters={
                "modality_name": modality_name,
                "ppm_tolerance": ppm_tolerance,
                "adducts": adducts,
                "ion_mode": ion_mode,
            },
            description="Annotated metabolites by m/z matching",
            ir=ir,
            agent=agent_name,
        )

        response = f"Metabolite annotation complete for '{modality_name}'.\n\n"
        response += "**Annotation Results:**\n"
        response += f"- Annotated: {stats['n_annotated']}\n"
        response += f"- Unannotated: {stats['n_unannotated']}\n"
        response += f"- Annotation rate: {stats['annotation_rate_pct']:.1f}%\n"
        response += f"- Reference DB size: {stats['reference_db_size']} metabolites\n"
        response += "\n**MSI Level Distribution:**\n"
        for level, count in sorted(stats.get("msi_level_distribution", {}).items()):
            response += f"- {level}: {count}\n"
        if stats.get("n_ambiguous"):
            response += (
                f"- Features with several candidates: {stats['n_ambiguous']} "
                "(names, adducts and errors in var['annotation_candidates']); "
                "an accurate mass alone is not an identification.\n"
            )
        response += f"\n**New modality created**: '{result_name}'"
        return response

    annotate_metabolites.metadata = {"categories": ["ANNOTATE"], "provenance": True}
    annotate_metabolites.tags = ["ANNOTATE"]

    # =========================================================================
    # Tool 9: Lipid Class Analysis
    # =========================================================================

    @tool
    def analyze_lipid_classes(
        modality_name: str,
    ) -> str:
        """
        Classify annotated features by lipid class.

        A feature whose annotation class is a lipid class gets that class. An
        annotated feature of another compound class is reported as not a lipid;
        an unannotated feature stays unclassified.

        Args:
            modality_name: Name of the metabolomics modality (ideally after annotation)

        Returns:
            str: Lipid class distribution with feature counts
        """
        adata = require_modality(data_manager, modality_name)
        adata_lipid, stats, ir = annotation_service.classify_lipids(adata)

        result_name = f"{modality_name}_lipid_classified"
        data_manager.store_modality(
            name=result_name,
            adata=adata_lipid,
            parent_name=modality_name,
            step_summary=f"Lipid classification: {stats['n_classes']} classes identified",
        )

        data_manager.log_tool_usage(
            tool_name="analyze_lipid_classes",
            parameters={"modality_name": modality_name},
            description="Classified features by lipid class",
            ir=ir,
            agent=agent_name,
        )

        response = f"Lipid class analysis complete for '{modality_name}'.\n\n"
        response += "**Lipid Classes Found:**\n"
        response += f"- Number of classes: {stats['n_classes']}\n"
        response += f"- MSI level: {stats['msi_level']}\n"
        response += (
            f"- Annotated, not a lipid: {stats.get('n_not_lipid', 0)} features\n"
        )
        response += (
            f"- Without annotation (unclassified): "
            f"{stats.get('n_unclassified', 0)} features\n"
        )

        response += "\n**Class Distribution:**\n"
        for cls, count in sorted(
            stats.get("class_counts", {}).items(), key=lambda x: -x[1]
        ):
            response += f"- {cls}: {count} features\n"

        response += f"\n**New modality created**: '{result_name}'"
        return response

    analyze_lipid_classes.metadata = {"categories": ["ANNOTATE"], "provenance": True}
    analyze_lipid_classes.tags = ["ANNOTATE"]

    # =========================================================================
    # Return the analysis tools
    # =========================================================================

    return [
        apply_tool_contract(import_metabolomics_data),
        apply_tool_contract(assess_metabolomics_quality),
        apply_tool_contract(filter_metabolomics_features),
        apply_tool_contract(handle_missing_values),
        apply_tool_contract(normalize_metabolomics),
        apply_tool_contract(correct_batch_effects),
        apply_tool_contract(run_metabolomics_statistics),
        apply_tool_contract(run_multivariate_analysis),
        apply_tool_contract(annotate_metabolites),
        apply_tool_contract(analyze_lipid_classes),
    ]
