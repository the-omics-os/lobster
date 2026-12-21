"""
Proteomics preprocessing service for missing value imputation, normalization, batch correction,
PTM site import, peptide-to-protein summarization, and PTM-to-protein normalization.

This service implements professional-grade preprocessing methods specifically designed for
proteomics data including MNAR imputation, proteomics-specific normalization methods,
batch correction techniques suitable for mass spectrometry data, and PTM analysis workflows.

All methods return 3-tuples (AnnData, Dict, AnalysisStep) for provenance tracking and
reproducible notebook export via /pipeline export.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import anndata
import numpy as np
import pandas as pd
from scipy.stats import linregress, rankdata
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer, SimpleImputer

from lobster.core.provenance.analysis_ir import AnalysisStep, ParameterSpec
from lobster.core.sparse_utils import safe_toarray
from lobster.services.quality.intensity_space import intensity_space, space_stats
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


class ProteomicsPreprocessingError(Exception):
    """Base exception for proteomics preprocessing operations."""

    pass


def _shift_to(values, median, target, log):
    """Move per-protein `median` onto `target`: added on log values, multiplied
    on linear values (1 where either median is zero or missing)."""
    if log:
        return values + np.nan_to_num(target - median)
    factor = np.divide(
        target, median, out=np.ones_like(median, dtype=float), where=median != 0
    )
    return values * np.where(np.isfinite(factor), factor, 1.0)


class ProteomicsPreprocessingService:
    """
    Advanced preprocessing service for proteomics data.

    This stateless service provides methods for missing value imputation, normalization,
    and batch correction following best practices from proteomics analysis pipelines.
    Handles the unique challenges of proteomics data including high missing value rates,
    intensity-dependent noise, and batch effects.
    """

    def __init__(self):
        """
        Initialize the proteomics preprocessing service.

        This service is stateless and doesn't require a data manager instance.
        """
        logger.debug("Initializing stateless ProteomicsPreprocessingService")
        logger.debug("ProteomicsPreprocessingService initialized successfully")

    def _create_ir_impute_missing_values(
        self,
        method: str,
        knn_neighbors: int,
        min_prob_percentile: float,
        mnar_width: float,
        mnar_downshift: float,
        random_state: int,
    ) -> AnalysisStep:
        """Create IR for missing value imputation."""
        return AnalysisStep(
            operation="proteomics.preprocessing.impute_missing_values",
            tool_name="impute_missing_values",
            description="Impute missing values in proteomics data using method-specific approaches (KNN, min_prob, MNAR, mixed)",
            library="lobster.services.quality.proteomics_preprocessing_service",
            code_template="""# Missing value imputation
from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService

service = ProteomicsPreprocessingService()
adata_imputed, stats, _ = service.impute_missing_values(
    adata,
    method={{ method | tojson }},
    knn_neighbors={{ knn_neighbors }},
    min_prob_percentile={{ min_prob_percentile }},
    mnar_width={{ mnar_width }},
    mnar_downshift={{ mnar_downshift }},
    random_state={{ random_state }},
)
print(f"Imputed {stats['original_missing_count']} values using", {{ method | repr }})""",
            imports=[
                "from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService"
            ],
            parameters={
                "method": method,
                "knn_neighbors": knn_neighbors,
                "min_prob_percentile": min_prob_percentile,
                "mnar_width": mnar_width,
                "mnar_downshift": mnar_downshift,
                "random_state": random_state,
            },
            parameter_schema={
                "method": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="mixed",
                    required=False,
                    validation_rule="method in ['knn', 'min_prob', 'mnar', 'mixed']",
                    description="Imputation method: knn, min_prob, mnar, or mixed",
                ),
                "random_state": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=0,
                    required=False,
                    description="Seed of the random draws of mnar and mixed",
                ),
                "knn_neighbors": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=5,
                    required=False,
                    validation_rule="knn_neighbors > 0",
                    description="Number of neighbors for KNN imputation",
                ),
                "min_prob_percentile": ParameterSpec(
                    param_type="float",
                    papermill_injectable=True,
                    default_value=2.5,
                    required=False,
                    validation_rule="0 < min_prob_percentile < 100",
                    description="Percentile for minimum probability imputation",
                ),
                "mnar_width": ParameterSpec(
                    param_type="float",
                    papermill_injectable=True,
                    default_value=0.3,
                    required=False,
                    validation_rule="mnar_width > 0",
                    description="Width parameter for MNAR distribution",
                ),
                "mnar_downshift": ParameterSpec(
                    param_type="float",
                    papermill_injectable=True,
                    default_value=1.8,
                    required=False,
                    validation_rule="mnar_downshift > 0",
                    description="Downshift parameter for MNAR distribution",
                ),
            },
            input_entities=["adata"],
            output_entities=["adata_imputed"],
        )

    def _create_ir_normalize_intensities(
        self,
        method: str,
        log_transform: bool,
        pseudocount_strategy: str,
        reference_sample: Optional[str],
        space: str,
    ) -> AnalysisStep:
        """Create IR for intensity normalization."""
        return AnalysisStep(
            operation="proteomics.preprocessing.normalize_intensities",
            tool_name="normalize_intensities",
            description="Normalize proteomics intensity data using method-specific approaches (median, quantile, VSN, total_sum)",
            library="lobster.services.quality.proteomics_preprocessing_service",
            code_template="""# Intensity normalization
from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService

service = ProteomicsPreprocessingService()
adata_norm, stats, _ = service.normalize_intensities(
    adata,
    method={{ method | tojson }},
    log_transform={{ log_transform | tojson }},
    pseudocount_strategy={{ pseudocount_strategy | tojson }},
    reference_sample={{ reference_sample | tojson }},
    space={{ space | tojson }}
)
print("Normalized using", {{ method | repr }}, "log_transform:", {{ log_transform | repr }})""",
            imports=[
                "from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService"
            ],
            parameters={
                "method": method,
                "log_transform": log_transform,
                "pseudocount_strategy": pseudocount_strategy,
                "reference_sample": reference_sample,
                "space": space,
            },
            parameter_schema={
                "method": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="median",
                    required=False,
                    validation_rule="method in ['median', 'quantile', 'vsn', 'total_sum']",
                    description="Normalization method: median, quantile, vsn, or total_sum",
                ),
                "log_transform": ParameterSpec(
                    param_type="bool",
                    papermill_injectable=True,
                    default_value=True,
                    required=False,
                    description="Whether to apply log2 transformation",
                ),
                "pseudocount_strategy": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="adaptive",
                    required=False,
                    validation_rule="pseudocount_strategy in ['adaptive', 'fixed', 'min_observed']",
                    description="Strategy for pseudocount in log transformation",
                ),
                "reference_sample": ParameterSpec(
                    param_type="Optional[str]",
                    papermill_injectable=True,
                    default_value=None,
                    required=False,
                    description="Reference sample for normalization (if applicable)",
                ),
                "space": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="auto",
                    required=False,
                    validation_rule="space in ['auto', 'log', 'linear']",
                    description="Space of the input values; the export records the space the run used",
                ),
            },
            input_entities=["adata"],
            output_entities=["adata_norm"],
        )

    def _create_ir_correct_batch_effects(
        self,
        batch_key: str,
        method: str,
        n_pcs: int,
        reference_batch: Optional[str],
        space: str,
    ) -> AnalysisStep:
        """Create IR for batch effect correction."""
        return AnalysisStep(
            operation="proteomics.preprocessing.correct_batch_effects",
            tool_name="correct_batch_effects",
            description="Correct for batch effects in proteomics data using method-specific approaches (combat, median_centering, reference_based)",
            library="lobster.services.quality.proteomics_preprocessing_service",
            code_template="""# Batch effect correction
from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService

service = ProteomicsPreprocessingService()
adata_corrected, stats, _ = service.correct_batch_effects(
    adata,
    batch_key={{ batch_key | tojson }},
    method={{ method | tojson }},
    n_pcs={{ n_pcs }},
    reference_batch={{ reference_batch | tojson }},
    space={{ space | tojson }}
)
print("Batch correction applied:", {{ method | repr }}, f"batches: {stats['n_batches']}")""",
            imports=[
                "from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService"
            ],
            parameters={
                "batch_key": batch_key,
                "method": method,
                "n_pcs": n_pcs,
                "reference_batch": reference_batch,
                "space": space,
            },
            parameter_schema={
                "batch_key": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="batch",
                    required=True,
                    description="Column in obs containing batch information",
                ),
                "method": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="combat",
                    required=False,
                    validation_rule="method in ['combat', 'median_centering', 'reference_based']",
                    description="Batch correction method: combat, median_centering, or reference_based",
                ),
                "n_pcs": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=50,
                    required=False,
                    validation_rule="n_pcs > 0",
                    description="Number of principal components for analysis",
                ),
                "reference_batch": ParameterSpec(
                    param_type="Optional[str]",
                    papermill_injectable=True,
                    default_value=None,
                    required=False,
                    description="Reference batch for correction (if applicable)",
                ),
                "space": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="auto",
                    required=False,
                    validation_rule="space in ['auto', 'log', 'linear']",
                    description="Space of the input values; the export records the space the run used",
                ),
            },
            input_entities=["adata"],
            output_entities=["adata_corrected"],
        )

    def _create_ir_import_ptm_site_data(
        self,
        file_path: str,
        ptm_type: str,
        localization_threshold: float,
        filter_contaminants: bool,
        filter_reverse: bool,
        intensity_type: str,
    ) -> AnalysisStep:
        """Create IR for PTM site data import."""
        return AnalysisStep(
            operation="proteomics.preprocessing.import_ptm_site_data",
            tool_name="import_ptm_site_data",
            description="Import PTM site-level quantification from MaxQuant-style output files, filter by localization probability, and construct site-level AnnData",
            library="lobster.services.quality.proteomics_preprocessing_service",
            code_template="""# Import PTM site-level data
from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService

service = ProteomicsPreprocessingService()
adata_ptm, stats, _ = service.import_ptm_site_data(
    file_path={{ file_path | tojson }},
    ptm_type={{ ptm_type | tojson }},
    localization_threshold={{ localization_threshold }},
    filter_contaminants={{ filter_contaminants | tojson }},
    filter_reverse={{ filter_reverse | tojson }},
    intensity_type={{ intensity_type | tojson }}
)
print(f"Imported {stats['n_sites_after_filter']} {ptm_type} sites from {stats['n_samples']} samples")""",
            imports=[
                "from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService"
            ],
            parameters={
                "file_path": file_path,
                "ptm_type": ptm_type,
                "localization_threshold": localization_threshold,
                "filter_contaminants": filter_contaminants,
                "filter_reverse": filter_reverse,
                "intensity_type": intensity_type,
            },
            parameter_schema={
                "file_path": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value=None,
                    required=True,
                    description="Path to PTM site file (tab-delimited MaxQuant output)",
                ),
                "ptm_type": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="phospho",
                    required=False,
                    validation_rule="ptm_type in ['phospho', 'acetyl', 'ubiquitin']",
                    description="Type of PTM: phospho, acetyl, or ubiquitin",
                ),
                "localization_threshold": ParameterSpec(
                    param_type="float",
                    papermill_injectable=True,
                    default_value=0.75,
                    required=False,
                    validation_rule="0 <= localization_threshold <= 1",
                    description="Minimum localization probability for class I sites",
                ),
                "filter_contaminants": ParameterSpec(
                    param_type="bool",
                    papermill_injectable=True,
                    default_value=True,
                    required=False,
                    description="Remove contaminant proteins",
                ),
                "filter_reverse": ParameterSpec(
                    param_type="bool",
                    papermill_injectable=True,
                    default_value=True,
                    required=False,
                    description="Remove reverse database hits",
                ),
                "intensity_type": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="auto",
                    required=False,
                    validation_rule="intensity_type in ['auto', 'lfq', 'intensity']",
                    description="Intensity column type: auto, lfq, or intensity",
                ),
            },
            input_entities=["file_path"],
            output_entities=["adata_ptm"],
        )

    def import_ptm_site_data(
        self,
        file_path: str,
        ptm_type: str = "phospho",
        localization_threshold: float = 0.75,
        filter_contaminants: bool = True,
        filter_reverse: bool = True,
        intensity_type: str = "auto",
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Parse PTM site-level quantification data into AnnData.

        Reads tab-delimited MaxQuant site-level output files and constructs
        site-level AnnData where var_names are site IDs (gene_residuePosition format).

        Args:
            file_path: Path to PTM site file (tab-delimited)
            ptm_type: Type of PTM ("phospho", "acetyl", "ubiquitin")
            localization_threshold: Minimum localization probability for class I sites (default 0.75)
            filter_contaminants: Remove contaminant proteins
            filter_reverse: Remove reverse database hits
            intensity_type: "auto" detects LFQ/Intensity columns, or specify "lfq", "intensity"

        Returns:
            Tuple of (AnnData, stats_dict, AnalysisStep)

        Raises:
            ProteomicsPreprocessingError: If PTM site import fails
        """
        try:
            logger.info(
                f"Starting PTM site data import from {file_path} (type: {ptm_type})"
            )

            # 1. Read the file
            df = pd.read_csv(file_path, sep="\t", low_memory=False)
            n_sites_total = len(df)
            logger.info(f"Read {n_sites_total} rows from {Path(file_path).name}")

            # 2. Identify key columns (case-insensitive matching)
            col_map = self._identify_ptm_columns(df)

            # 3. Filter by localization probability
            n_before_loc = len(df)
            if col_map["localization_prob"] is not None:
                df = df[
                    df[col_map["localization_prob"]] >= localization_threshold
                ].copy()
                logger.info(
                    f"Localization filter ({localization_threshold}): "
                    f"{n_before_loc} -> {len(df)} sites"
                )
            else:
                logger.warning(
                    "No localization probability column found, skipping filter"
                )

            # 4. Filter contaminants
            n_contaminants_removed = 0
            if filter_contaminants and col_map["contaminant"] is not None:
                contaminant_mask = (
                    df[col_map["contaminant"]].fillna("").astype(str).str.strip() == "+"
                )
                n_contaminants_removed = contaminant_mask.sum()
                df = df[~contaminant_mask].copy()
                logger.info(f"Removed {n_contaminants_removed} contaminant sites")

            # 5. Filter reverse hits
            n_reverse_removed = 0
            if filter_reverse and col_map["reverse"] is not None:
                reverse_mask = (
                    df[col_map["reverse"]].fillna("").astype(str).str.strip() == "+"
                )
                n_reverse_removed = reverse_mask.sum()
                df = df[~reverse_mask].copy()
                logger.info(f"Removed {n_reverse_removed} reverse hits")

            # 6. Auto-detect intensity columns
            intensity_cols, sample_names = self._detect_intensity_columns(
                df, intensity_type
            )
            if not intensity_cols:
                raise ProteomicsPreprocessingError(
                    "No intensity columns found. Expected columns matching "
                    "'Intensity <sample>' or 'LFQ intensity <sample>'"
                )
            logger.info(
                f"Found {len(intensity_cols)} intensity columns "
                f"(type: {'LFQ' if 'LFQ' in intensity_cols[0] else 'raw'})"
            )

            # 7. Construct site IDs
            site_ids = self._construct_site_ids(df, col_map)

            # Handle duplicate site IDs by appending a suffix
            seen = {}
            unique_site_ids: List[str] = []
            for sid in site_ids:
                if sid in seen:
                    seen[sid] += 1
                    unique_site_ids.append(f"{sid}_dup{seen[sid]}")
                else:
                    seen[sid] = 0
                    unique_site_ids.append(sid)
            site_ids = unique_site_ids

            # 8. Build intensity matrix (sites as rows in MaxQuant -> transpose to samples x sites).
            # MaxQuant splits each site by multiplicity into "<sample>___1/2/3"
            # columns; those are features of the site, not extra samples.
            sample_names, blocks = self._split_multiplicity(
                intensity_cols, sample_names
            )
            site_rows = df.reset_index(drop=True)
            if len(blocks) > 1:
                X = np.hstack(
                    [
                        site_rows.reindex(columns=cols).values.astype(np.float64).T
                        for cols in blocks.values()
                    ]
                )
            else:
                X = site_rows[next(iter(blocks.values()))].values.astype(np.float64).T

            # 9. Replace 0 values with NaN (MaxQuant convention: 0 = undetected)
            X[X == 0] = np.nan

            # 10. Build var metadata
            var_data = {"site_id": site_ids, "ptm_type": ptm_type}
            if col_map["gene_names"] is not None:
                var_data["gene"] = df[col_map["gene_names"]].fillna("unknown").values
            if col_map["position"] is not None:
                var_data["position"] = df[col_map["position"]].values
            if col_map["amino_acid"] is not None:
                var_data["amino_acid"] = df[col_map["amino_acid"]].values
            if col_map["localization_prob"] is not None:
                var_data["localization_prob"] = df[col_map["localization_prob"]].values
            if col_map["multiplicity"] is not None:
                var_data["multiplicity"] = df[col_map["multiplicity"]].values

            var_df = pd.DataFrame(var_data, index=site_ids)
            multiplicities = [m for m in blocks if m is not None]
            if multiplicities:
                var_df = pd.concat(
                    [var_df.assign(multiplicity=m) for m in multiplicities]
                )
                var_df.index = [
                    f"{sid}___{m}" for m in multiplicities for sid in site_ids
                ]
                var_df["site_id"] = var_df.index

            # 11. Build obs metadata
            obs_df = pd.DataFrame(index=sample_names)
            obs_df.index.name = "sample"

            # 12. Build AnnData
            adata = anndata.AnnData(
                X=X,
                obs=obs_df,
                var=var_df,
            )
            adata.uns["ptm_type"] = ptm_type
            adata.uns["localization_threshold"] = localization_threshold
            adata.uns["source_file"] = Path(file_path).name

            # 13. Calculate stats
            total_values = X.size
            missing_count = np.isnan(X).sum()
            missing_percentage = (
                (missing_count / total_values) * 100 if total_values > 0 else 0
            )

            stats = {
                "n_sites_total": n_sites_total,
                "n_sites_after_filter": adata.n_vars,
                "n_samples": adata.n_obs,
                "n_contaminants_removed": n_contaminants_removed,
                "n_reverse_removed": n_reverse_removed,
                "missing_percentage": float(missing_percentage),
                "ptm_type": ptm_type,
                "intensity_type": "lfq" if "LFQ" in intensity_cols[0] else "intensity",
                "multiplicities": multiplicities,
                "analysis_type": "ptm_site_import",
            }

            logger.info(
                f"PTM site import complete: {adata.n_obs} samples x {adata.n_vars} sites "
                f"({missing_percentage:.1f}% missing)"
            )

            # 14. Create IR
            ir = self._create_ir_import_ptm_site_data(
                file_path,
                ptm_type,
                localization_threshold,
                filter_contaminants,
                filter_reverse,
                intensity_type,
            )
            return adata, stats, ir

        except Exception as e:
            logger.exception(f"Error in PTM site data import: {e}")
            raise ProteomicsPreprocessingError(f"PTM site data import failed: {str(e)}")

    @staticmethod
    def _split_multiplicity(
        intensity_cols: List[str], sample_names: List[str]
    ) -> Tuple[List[str], Dict[Optional[int], List[Optional[str]]]]:
        """Samples and their intensity columns per site multiplicity.

        MaxQuant site tables hold ``Intensity <s>`` (summed over multiplicity)
        and ``Intensity <s>___1/2/3``. When the ``___n`` columns exist they are
        used and the summed column is dropped; the result maps each
        multiplicity to one column per sample (None where a column is absent).
        Without them the only key is None.
        """
        split = {}
        for col, name in zip(intensity_cols, sample_names):
            m = re.match(r"^(.*)___(\d+)$", name)
            if m:
                split.setdefault(int(m.group(2)), {})[m.group(1)] = col
        if not split:
            return sample_names, {None: intensity_cols}
        samples = [n for n in sample_names if not re.match(r"^.*___\d+$", n)]
        for cols in split.values():
            samples += [n for n in cols if n not in samples]
        return samples, {
            m: [split[m].get(n) for n in samples] for m in sorted(split)
        }

    def _identify_ptm_columns(self, df: pd.DataFrame) -> Dict[str, Optional[str]]:
        """Identify key PTM columns in a MaxQuant-style site file."""
        columns = df.columns.tolist()
        col_lower = {c.lower(): c for c in columns}

        def find_col(*candidates: str) -> Optional[str]:
            for candidate in candidates:
                candidate_lower = candidate.lower()
                if candidate_lower in col_lower:
                    return col_lower[candidate_lower]
                # Partial match
                for cl, orig in col_lower.items():
                    if candidate_lower in cl:
                        return orig
            return None

        return {
            "localization_prob": find_col(
                "Localization prob",
                "localization_probability",
                "Localization probability",
            ),
            "gene_names": find_col(
                "Gene names", "Gene.names", "Proteins", "Leading proteins"
            ),
            "position": find_col("Position", "Positions within proteins"),
            "amino_acid": find_col("Amino acid", "Amino.acid"),
            "contaminant": find_col("Potential contaminant", "Contaminant"),
            "reverse": find_col("Reverse"),
            "multiplicity": find_col("Multiplicity"),
        }

    def _detect_intensity_columns(
        self, df: pd.DataFrame, intensity_type: str
    ) -> Tuple[List[str], List[str]]:
        """Detect intensity columns and extract sample names."""
        columns = df.columns.tolist()

        # Find LFQ intensity columns
        lfq_pattern = re.compile(r"^LFQ [Ii]ntensity\s+(.+)$")
        lfq_cols = []
        lfq_samples = []
        for col in columns:
            m = lfq_pattern.match(col)
            if m:
                lfq_cols.append(col)
                lfq_samples.append(m.group(1).strip())

        # Find raw intensity columns (exclude "Intensity" alone and columns with
        # internal qualifiers like "Intensity __", and exclude LFQ intensity columns)
        raw_pattern = re.compile(r"^Intensity\s+(.+)$")
        raw_cols = []
        raw_samples = []
        for col in columns:
            if col.lower().startswith("lfq"):
                continue
            m = raw_pattern.match(col)
            if m:
                sample = m.group(1).strip()
                # Skip internal MaxQuant columns like "Intensity L", "Intensity H" in SILAC
                # unless they look like actual sample names (more than 1 character)
                raw_cols.append(col)
                raw_samples.append(sample)

        if intensity_type == "lfq":
            return lfq_cols, lfq_samples
        elif intensity_type == "intensity":
            return raw_cols, raw_samples
        else:  # auto: prefer LFQ if available
            if lfq_cols:
                return lfq_cols, lfq_samples
            return raw_cols, raw_samples

    def _construct_site_ids(
        self, df: pd.DataFrame, col_map: Dict[str, Optional[str]]
    ) -> List[str]:
        """Construct unique site identifiers in gene_residuePosition format."""
        site_ids = []
        for _, row in df.iterrows():
            # Get gene name
            gene = "unknown"
            if col_map["gene_names"] is not None:
                gene_val = row[col_map["gene_names"]]
                if pd.notna(gene_val) and str(gene_val).strip():
                    # Take first gene if multiple separated by ;
                    gene = str(gene_val).split(";")[0].strip()

            # Get amino acid and position
            aa = ""
            if col_map["amino_acid"] is not None:
                aa_val = row[col_map["amino_acid"]]
                if pd.notna(aa_val):
                    aa = str(aa_val).strip()

            pos = ""
            if col_map["position"] is not None:
                pos_val = row[col_map["position"]]
                if pd.notna(pos_val):
                    # Take first position if multiple separated by ;
                    pos = str(int(float(str(pos_val).split(";")[0].strip())))

            # Construct site ID
            site_id = f"{gene}_{aa}{pos}"

            # Handle multiplicity for multiply modified sites
            if col_map["multiplicity"] is not None:
                mult_val = row[col_map["multiplicity"]]
                if pd.notna(mult_val) and int(float(mult_val)) > 1:
                    site_id = f"{site_id}_m{int(float(mult_val))}"

            site_ids.append(site_id)
        return site_ids

    def impute_missing_values(
        self,
        adata: anndata.AnnData,
        method: str = "mixed",
        knn_neighbors: int = 5,
        min_prob_percentile: float = 2.5,
        mnar_width: float = 0.3,
        mnar_downshift: float = 1.8,
        random_state: Optional[int] = None,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Impute missing values using proteomics-appropriate methods.

        ``random_state`` seeds the random draws of 'mnar' and 'mixed'; when it is
        None a seed is drawn, used and recorded in the stats and the IR, so the
        result can be reproduced.

        Args:
            adata: AnnData object with proteomics data
            method: Method ('knn', 'min_prob', 'mnar', 'mixed')
            knn_neighbors: Number of neighbors for KNN imputation
            min_prob_percentile: Percentile for minimum probability imputation
            mnar_width: Width parameter for MNAR distribution
            mnar_downshift: Downshift parameter for MNAR distribution

        Returns:
            Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]: Imputed AnnData,
                processing stats, and IR for notebook export

        Raises:
            ProteomicsPreprocessingError: If imputation fails
        """
        try:
            logger.info(f"Starting missing value imputation with method: {method}")
            if method not in self.IMPUTATION_METHODS:
                raise ProteomicsPreprocessingError(
                    f"Unknown imputation method: {method}"
                )
            if random_state is None:
                random_state = int(np.random.randint(0, 2**31 - 1))
            rng = np.random.default_rng(random_state)
            if method not in ("mnar", "mixed"):
                # knn and min_prob draw nothing, so no seed is reported for them
                random_state = None

            # Create working copy
            adata_imputed = adata.copy()
            original_shape = adata_imputed.shape
            logger.info(
                f"Input data shape: {original_shape[0]} samples × {original_shape[1]} proteins"
            )

            # Store original data for comparison
            if adata_imputed.raw is None:
                adata_imputed.raw = adata_imputed.copy()

            # Check for missing values
            X = adata_imputed.X.copy()
            if not np.isnan(X).any():
                logger.info("No missing values detected, skipping imputation")
                ir = self._create_ir_impute_missing_values(
                    method,
                    knn_neighbors,
                    min_prob_percentile,
                    mnar_width,
                    mnar_downshift,
                    random_state,
                )
                return (
                    adata_imputed,
                    {
                        "method": method,
                        "missing_values_found": False,
                        "imputation_performed": False,
                        "analysis_type": "missing_value_imputation",
                    },
                    ir,
                )

            # Calculate missing value statistics
            total_missing = np.isnan(X).sum()
            total_values = X.size
            missing_percentage = (total_missing / total_values) * 100

            logger.info(
                f"Missing values: {total_missing:,} ({missing_percentage:.1f}%)"
            )

            # Apply imputation method
            if method == "knn":
                X_imputed = self._knn_imputation(X, knn_neighbors)
            elif method == "min_prob":
                X_imputed = self._min_prob_imputation(X, min_prob_percentile)
            elif method == "mnar":
                X_imputed = self._mnar_imputation(X, mnar_width, mnar_downshift, rng)
            else:
                X_imputed = self._mixed_imputation(
                    X,
                    knn_neighbors,
                    min_prob_percentile,
                    mnar_width,
                    mnar_downshift,
                    rng,
                )

            # Update the data
            adata_imputed.X = X_imputed

            # Calculate imputation statistics
            imputation_stats = {
                "method": method,
                "missing_values_found": True,
                "imputation_performed": True,
                "original_missing_count": int(total_missing),
                "original_missing_percentage": float(missing_percentage),
                "remaining_missing_count": int(np.isnan(X_imputed).sum()),
                "proteins_processed": adata_imputed.n_vars,
                "samples_processed": adata_imputed.n_obs,
                "knn_neighbors": knn_neighbors if method in ["knn", "mixed"] else None,
                "min_prob_percentile": (
                    min_prob_percentile if method in ["min_prob", "mixed"] else None
                ),
                "random_state": random_state,
                "analysis_type": "missing_value_imputation",
            }

            logger.info(
                f"Imputation completed: {total_missing:,} → {np.isnan(X_imputed).sum():,} missing values"
            )

            # Create IR for provenance tracking
            ir = self._create_ir_impute_missing_values(
                method,
                knn_neighbors,
                min_prob_percentile,
                mnar_width,
                mnar_downshift,
                random_state,
            )
            return adata_imputed, imputation_stats, ir

        except Exception as e:
            logger.exception(f"Error in missing value imputation: {e}")
            raise ProteomicsPreprocessingError(
                f"Missing value imputation failed: {str(e)}"
            )

    def normalize_intensities(
        self,
        adata: anndata.AnnData,
        method: str = "median",
        log_transform: bool = True,
        pseudocount_strategy: str = "adaptive",
        reference_sample: Optional[str] = None,
        space: Optional[str] = None,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Normalize proteomics intensity data using appropriate methods.

        Args:
            adata: AnnData object with proteomics data
            method: Normalization method ('median', 'quantile', 'vsn', 'total_sum')
            log_transform: Whether to apply log2 transformation
            pseudocount_strategy: Strategy for pseudocount ('adaptive', 'fixed', 'min_observed')
            reference_sample: Reference sample for normalization (if applicable)
            space: "log" or "linear" to state the space of the input; None or
                "auto" detects it. Median normalization divides linear values and
                subtracts on log values; an unknown space is taken as linear.

        Returns:
            Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]: Normalized AnnData,
                processing stats, and IR for notebook export

        Raises:
            ProteomicsPreprocessingError: If normalization fails
        """
        try:
            logger.info(f"Starting intensity normalization with method: {method}")

            # Create working copy
            adata_norm = adata.copy()
            original_shape = adata_norm.shape
            logger.info(
                f"Input data shape: {original_shape[0]} samples × {original_shape[1]} proteins"
            )

            # Store raw data if not already stored
            if adata_norm.raw is None:
                adata_norm.raw = adata_norm.copy()

            X = adata_norm.X.copy()

            verdict = intensity_space(adata, space)
            if verdict.space == "log" and log_transform:
                raise ProteomicsPreprocessingError(
                    f"The values are already log2 ({verdict.reason}). Run it again "
                    "with log_transform=False, or pass space='linear' if they are "
                    "linear intensities."
                )
            if verdict.space == "log" and method in ("vsn", "total_sum"):
                raise ProteomicsPreprocessingError(
                    f"{method} works on linear intensities, but the values are log2 "
                    f"({verdict.reason}). Use method='median' or 'quantile', or pass "
                    "space='linear' if they are linear intensities."
                )
            used = "log" if verdict.space == "log" else "linear"

            # Apply normalization
            form = "none"
            if method == "median":
                X_norm = self._median_normalization(X, log=used == "log")
                form = "difference" if used == "log" else "ratio"
            elif method == "quantile":
                X_norm = self._quantile_normalization(X)
                form = "ranks"
            elif method == "vsn":
                X_norm = self._vsn_normalization(X)
            elif method == "total_sum":
                X_norm = self._total_sum_normalization(X)
            else:
                raise ProteomicsPreprocessingError(
                    f"Unknown normalization method: {method}"
                )

            # Apply log transformation if requested
            log_stats = {}
            if log_transform:
                X_norm, log_stats = self._apply_log_transformation(
                    X_norm, pseudocount_strategy
                )

            # Update the data
            adata_norm.X = X_norm

            # Store in layers
            adata_norm.layers["normalized"] = X_norm
            if log_transform:
                adata_norm.layers["log2_normalized"] = X_norm

            # Calculate normalization statistics
            normalization_stats = {
                "method": method,
                "log_transform": log_transform,
                "pseudocount_strategy": pseudocount_strategy if log_transform else None,
                "samples_processed": adata_norm.n_obs,
                "proteins_processed": adata_norm.n_vars,
                "median_intensity_before": float(np.nanmedian(adata_norm.raw.X)),
                "median_intensity_after": float(np.nanmedian(X_norm)),
                "analysis_type": "intensity_normalization",
                **log_stats,
                **space_stats(verdict, used, form),
            }

            logger.info(f"Normalization completed: {method} method applied")

            # Create IR for provenance tracking
            ir = self._create_ir_normalize_intensities(
                method, log_transform, pseudocount_strategy, reference_sample, used
            )
            return adata_norm, normalization_stats, ir

        except Exception as e:
            logger.exception(f"Error in intensity normalization: {e}")
            raise ProteomicsPreprocessingError(
                f"Intensity normalization failed: {str(e)}"
            )

    def correct_batch_effects(
        self,
        adata: anndata.AnnData,
        batch_key: str,
        method: str = "combat",
        n_pcs: int = 50,
        reference_batch: Optional[str] = None,
        space: Optional[str] = None,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Correct for batch effects in proteomics data.

        Args:
            adata: AnnData object with proteomics data
            batch_key: Column in obs containing batch information
            method: Batch correction method ('combat', 'median_centering', 'reference_based')
            n_pcs: Number of principal components for analysis
            reference_batch: Reference batch for correction (if applicable)
            space: "log" or "linear" to state the space of the input; None or
                "auto" detects it. Median centering and the reference correction
                subtract on log values and divide linear values; an unknown space
                is taken as log.

        Returns:
            Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]: Batch-corrected AnnData,
                processing stats, and IR for notebook export

        Raises:
            ProteomicsPreprocessingError: If batch correction fails
        """
        try:
            logger.info(f"Starting batch correction with method: {method}")

            # Create working copy
            adata_corrected = adata.copy()
            original_shape = adata_corrected.shape
            logger.info(
                f"Input data shape: {original_shape[0]} samples × {original_shape[1]} proteins"
            )

            # Check batch information
            if batch_key not in adata_corrected.obs.columns:
                raise ProteomicsPreprocessingError(
                    f"Batch key '{batch_key}' not found in obs"
                )

            verdict = intensity_space(adata, space)
            used = "linear" if verdict.space == "linear" else "log"

            batch_counts = adata_corrected.obs[batch_key].value_counts().to_dict()
            n_batches = len(batch_counts)
            logger.info(f"Found {n_batches} batches: {batch_counts}")

            if n_batches < 2:
                logger.warning("Less than 2 batches found, skipping batch correction")
                ir = self._create_ir_correct_batch_effects(
                    batch_key, method, n_pcs, reference_batch, used
                )
                return (
                    adata_corrected,
                    {
                        "method": method,
                        "batch_correction_performed": False,
                        "n_batches": n_batches,
                        "analysis_type": "batch_correction",
                        **space_stats(verdict, used, "none"),
                    },
                    ir,
                )

            # Store original data
            if adata_corrected.raw is None:
                adata_corrected.raw = adata_corrected.copy()

            X = adata_corrected.X.copy()

            # Apply batch correction method
            form = "difference" if used == "log" else "ratio"
            if method == "combat":
                X_corrected = self._combat_correction(X, adata_corrected.obs[batch_key])
                form = "standardized"
            elif method == "median_centering":
                X_corrected = self._median_centering_correction(
                    X, adata_corrected.obs[batch_key], log=used == "log"
                )
            elif method == "reference_based":
                X_corrected = self._reference_based_correction(
                    X,
                    adata_corrected.obs[batch_key],
                    reference_batch,
                    log=used == "log",
                )
            else:
                raise ProteomicsPreprocessingError(
                    f"Unknown batch correction method: {method}"
                )

            # Update the data
            adata_corrected.X = X_corrected
            adata_corrected.layers["batch_corrected"] = X_corrected

            # Calculate batch correction statistics
            batch_stats = self._calculate_batch_correction_stats(
                adata_corrected.raw.X,
                X_corrected,
                adata_corrected.obs[batch_key],
                n_pcs,
            )

            correction_stats = {
                "method": method,
                "batch_correction_performed": True,
                "batch_key": batch_key,
                "n_batches": n_batches,
                "batch_counts": batch_counts,
                "reference_batch": reference_batch,
                "samples_processed": adata_corrected.n_obs,
                "proteins_processed": adata_corrected.n_vars,
                "analysis_type": "batch_correction",
                **batch_stats,
                **space_stats(verdict, used, form),
            }

            logger.info(f"Batch correction completed: {method} method applied")

            # Create IR for provenance tracking
            ir = self._create_ir_correct_batch_effects(
                batch_key, method, n_pcs, reference_batch, used
            )
            return adata_corrected, correction_stats, ir

        except Exception as e:
            logger.exception(f"Error in batch correction: {e}")
            raise ProteomicsPreprocessingError(f"Batch correction failed: {str(e)}")

    def _create_ir_summarize_peptide_to_protein(
        self,
        method: str,
        protein_column: str,
    ) -> AnalysisStep:
        """Create IR for peptide-to-protein summarization."""
        return AnalysisStep(
            operation="proteomics.preprocessing.summarize_peptide_to_protein",
            tool_name="summarize_peptide_to_protein",
            description="Roll up peptide/PSM-level quantification to protein-level using median or sum aggregation",
            library="lobster.services.quality.proteomics_preprocessing_service",
            code_template="""# Peptide-to-protein summarization
from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService

service = ProteomicsPreprocessingService()
adata_protein, stats, _ = service.summarize_peptide_to_protein(
    adata_peptide,
    method={{ method | tojson }},
    protein_column={{ protein_column | tojson }}
)
print(f"Summarized {stats['n_peptides_input']} peptides to {stats['n_proteins_output']} proteins using", {{ method | repr }})""",
            imports=[
                "from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService"
            ],
            parameters={
                "method": method,
                "protein_column": protein_column,
            },
            parameter_schema={
                "method": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="median",
                    required=False,
                    validation_rule="method in ['median', 'sum']",
                    description="Aggregation method: median or sum",
                ),
                "protein_column": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="protein_id",
                    required=False,
                    description="Column in var containing protein identifiers",
                ),
            },
            input_entities=["adata_peptide"],
            output_entities=["adata_protein"],
        )

    def _create_ir_normalize_ptm_to_protein(
        self,
        method: str,
        space: str,
    ) -> AnalysisStep:
        """Create IR for PTM-to-protein normalization."""
        return AnalysisStep(
            operation="proteomics.preprocessing.normalize_ptm_to_protein",
            tool_name="normalize_ptm_to_protein",
            description="Normalize PTM site abundances against total protein levels to separate PTM regulation from protein abundance changes",
            library="lobster.services.quality.proteomics_preprocessing_service",
            code_template="""# PTM-to-protein normalization
from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService

service = ProteomicsPreprocessingService()
adata_norm, stats, _ = service.normalize_ptm_to_protein(
    ptm_adata,
    protein_adata,
    method={{ method | tojson }},
    space={{ space | tojson }}
)
print(f"Normalized {stats['n_sites_matched']} sites (matching rate: {stats['matching_rate']:.1%})")""",
            imports=[
                "from lobster.services.quality.proteomics_preprocessing_service import ProteomicsPreprocessingService"
            ],
            parameters={
                "method": method,
                "space": space,
            },
            parameter_schema={
                "method": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="ratio",
                    required=False,
                    validation_rule="method in ['ratio', 'regression']",
                    description="Normalization method: ratio (a division on linear values, a subtraction on log values) or regression (residuals)",
                ),
                "space": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="auto",
                    required=False,
                    validation_rule="space in ['auto', 'log', 'linear']",
                    description="Space of the input values; the export records the space the run used",
                ),
            },
            input_entities=["ptm_adata", "protein_adata"],
            output_entities=["adata_norm"],
        )

    def summarize_peptide_to_protein(
        self,
        adata: anndata.AnnData,
        method: str = "median",
        protein_column: str = "protein_id",
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Roll up peptide/PSM-level quantification to protein-level.

        Required for TMT workflows where reporter ion intensities are at PSM level.
        Groups peptides by protein and aggregates using specified method.

        Args:
            adata: Peptide-level AnnData (obs=samples, var=peptides)
            method: Aggregation method ("median", "sum")
            protein_column: Column in var containing protein identifiers

        Returns:
            Tuple of (protein-level AnnData, stats_dict, AnalysisStep)

        Raises:
            ProteomicsPreprocessingError: If summarization fails
        """
        try:
            logger.info(
                f"Starting peptide-to-protein summarization with method: {method}"
            )

            # 1. Validate protein_column exists
            if protein_column not in adata.var.columns:
                raise ProteomicsPreprocessingError(
                    f"Protein column '{protein_column}' not found in var. "
                    f"Available columns: {list(adata.var.columns)}"
                )

            # 2. Get intensity matrix (handle sparse -> dense)
            X = safe_toarray(adata.X)
            X = np.array(X, dtype=np.float64)

            n_peptides = X.shape[1]
            protein_ids = adata.var[protein_column].values

            # 3. Group peptides by protein
            unique_proteins = []
            protein_indices: Dict[str, List[int]] = {}
            for idx, pid in enumerate(protein_ids):
                pid_str = str(pid).strip()
                # Handle multi-protein groups: take first
                if ";" in pid_str:
                    pid_str = pid_str.split(";")[0].strip()
                if pid_str not in protein_indices:
                    protein_indices[pid_str] = []
                    unique_proteins.append(pid_str)
                protein_indices[pid_str].append(idx)

            # 4. Aggregate by protein
            n_proteins = len(unique_proteins)
            X_protein = np.full((adata.n_obs, n_proteins), np.nan, dtype=np.float64)

            peptides_per_protein = []
            for j, protein in enumerate(unique_proteins):
                indices = protein_indices[protein]
                peptide_data = X[
                    :, indices
                ]  # shape: (n_samples, n_peptides_for_protein)
                peptides_per_protein.append(len(indices))

                if method == "median":
                    X_protein[:, j] = np.nanmedian(peptide_data, axis=1)
                elif method == "sum":
                    X_protein[:, j] = np.nansum(peptide_data, axis=1)
                    # If all values were NaN for a sample, nansum returns 0; set back to NaN
                    all_nan_mask = np.all(np.isnan(peptide_data), axis=1)
                    X_protein[all_nan_mask, j] = np.nan
                else:
                    raise ProteomicsPreprocessingError(
                        f"Unknown summarization method: {method}. Use 'median' or 'sum'."
                    )

            # 5. Build new AnnData: obs stays identical, var is protein-level
            var_df = pd.DataFrame(
                {
                    "protein_id": unique_proteins,
                    "n_peptides": peptides_per_protein,
                },
                index=unique_proteins,
            )

            adata_protein = anndata.AnnData(
                X=X_protein,
                obs=adata.obs.copy(),  # Preserve obs metadata exactly
                var=var_df,
            )
            if "platform_type" in adata.uns:
                adata_protein.uns["platform_type"] = adata.uns["platform_type"]

            # 6. Compute stats
            stats = {
                "n_peptides_input": n_peptides,
                "n_proteins_output": n_proteins,
                "median_peptides_per_protein": float(np.median(peptides_per_protein)),
                "method_used": method,
                "samples_processed": adata.n_obs,
                "analysis_type": "peptide_to_protein_summarization",
            }

            logger.info(
                f"Summarization complete: {n_peptides} peptides -> {n_proteins} proteins "
                f"(median {stats['median_peptides_per_protein']:.0f} peptides/protein)"
            )

            # 7. Create IR
            ir = self._create_ir_summarize_peptide_to_protein(method, protein_column)
            return adata_protein, stats, ir

        except Exception as e:
            logger.exception(f"Error in peptide-to-protein summarization: {e}")
            raise ProteomicsPreprocessingError(
                f"Peptide-to-protein summarization failed: {str(e)}"
            )

    def normalize_ptm_to_protein(
        self,
        ptm_adata: anndata.AnnData,
        protein_adata: anndata.AnnData,
        method: str = "ratio",
        space: Optional[str] = None,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Normalize PTM site abundances against total protein levels.

        Separates true PTM regulation from protein abundance changes.
        Sites without a matching protein are kept with NaN normalization.

        Args:
            ptm_adata: PTM site-level AnnData (var_names are site IDs like EGFR_Y1068)
            protein_adata: Protein-level AnnData (var_names are protein/gene IDs)
            method: "ratio" (a subtraction on log values, a division on linear
                values) or "regression" (residuals)
            space: "log" or "linear" to state the space of both inputs; None or
                "auto" detects each. An unknown space is taken as log; inputs in
                different spaces are refused.

        Returns:
            Tuple of (normalized PTM AnnData, stats_dict, AnalysisStep)

        Raises:
            ProteomicsPreprocessingError: If normalization fails
        """
        try:
            logger.info(f"Starting PTM-to-protein normalization with method: {method}")

            ptm_space = intensity_space(ptm_adata, space)
            protein_space = intensity_space(protein_adata, space)
            ptm_used = "linear" if ptm_space.space == "linear" else "log"
            protein_used = "linear" if protein_space.space == "linear" else "log"
            if ptm_used != protein_used:
                raise ProteomicsPreprocessingError(
                    f"The PTM values are {ptm_used} ({ptm_space.reason}) but the "
                    f"protein values are {protein_used} ({protein_space.reason}). "
                    "Bring both to the same space first, or pass space='log' or "
                    "space='linear' if one of them is read wrong."
                )
            used = ptm_used
            if ptm_space.reason == protein_space.reason:
                verdict = ptm_space
            else:
                verdict = ptm_space._replace(
                    space=(
                        ptm_space.space
                        if ptm_space.space == protein_space.space
                        else "unknown"
                    ),
                    reason=f"PTM values: {ptm_space.reason}; protein values: "
                    f"{protein_space.reason}",
                )

            # Pair samples by name: the protein table may list them in another
            # order, or hold more of them.
            for label, names in (
                ("PTM", ptm_adata.obs_names),
                ("protein", protein_adata.obs_names),
            ):
                repeated = names[names.duplicated()].unique().tolist()
                if repeated:
                    raise ProteomicsPreprocessingError(
                        f"The {label} table repeats the sample names "
                        f"{', '.join(map(str, repeated[:10]))}; samples are "
                        "paired by name."
                    )
            missing = ptm_adata.obs_names.difference(protein_adata.obs_names)
            if len(missing):
                raise ProteomicsPreprocessingError(
                    f"{len(missing)} PTM sample(s) are not in the protein table: "
                    f"{', '.join(map(str, missing[:10]))}. Samples are paired by name."
                )
            samples_reordered = not protein_adata.obs_names.equals(ptm_adata.obs_names)
            if samples_reordered:
                protein_adata = protein_adata[ptm_adata.obs_names]

            # Get matrices
            ptm_X = safe_toarray(ptm_adata.X)
            ptm_X = np.array(ptm_X, dtype=np.float64)

            prot_X = safe_toarray(protein_adata.X)
            prot_X = np.array(prot_X, dtype=np.float64)

            # Build protein lookup: var_name -> column index in protein_adata
            protein_names = protein_adata.var_names.tolist()
            protein_lookup: Dict[str, int] = {
                name: idx for idx, name in enumerate(protein_names)
            }
            # Also index by lowercase for case-insensitive matching
            protein_lookup_lower: Dict[str, int] = {
                name.lower(): idx for idx, name in enumerate(protein_names)
            }

            # 1. Extract gene symbols from PTM site IDs and find matching proteins
            n_sites = ptm_adata.n_vars
            matched_protein_names: List[Optional[str]] = []
            matched_protein_indices: List[Optional[int]] = []

            for site_id in ptm_adata.var_names:
                # Extract gene symbol: split on "_", take first part
                gene = str(site_id).split("_")[0]

                # Try exact match first, then case-insensitive
                if gene in protein_lookup:
                    matched_protein_names.append(gene)
                    matched_protein_indices.append(protein_lookup[gene])
                elif gene.lower() in protein_lookup_lower:
                    idx = protein_lookup_lower[gene.lower()]
                    matched_protein_names.append(protein_names[idx])
                    matched_protein_indices.append(idx)
                else:
                    matched_protein_names.append(None)
                    matched_protein_indices.append(None)

            n_matched = sum(1 for m in matched_protein_indices if m is not None)
            n_unmatched = n_sites - n_matched
            matching_rate = n_matched / n_sites if n_sites > 0 else 0

            logger.info(
                f"Matched {n_matched}/{n_sites} PTM sites to proteins "
                f"({matching_rate:.1%})"
            )

            # 2. Normalize
            X_normalized = np.full_like(ptm_X, np.nan)

            if method == "ratio":
                # A subtraction on log values, a division on linear values
                for j in range(n_sites):
                    prot_idx = matched_protein_indices[j]
                    if prot_idx is not None and used == "log":
                        X_normalized[:, j] = ptm_X[:, j] - prot_X[:, prot_idx]
                    elif prot_idx is not None:
                        protein = prot_X[:, prot_idx]
                        X_normalized[:, j] = np.divide(
                            ptm_X[:, j],
                            protein,
                            out=np.full(len(protein), np.nan),
                            where=protein != 0,
                        )
                    else:
                        # Unmatched sites: keep PTM values as-is (no normalization)
                        X_normalized[:, j] = ptm_X[:, j]

            elif method == "regression":
                # Regression residuals: for each site, fit ptm ~ protein
                for j in range(n_sites):
                    prot_idx = matched_protein_indices[j]
                    if prot_idx is not None:
                        ptm_vals = ptm_X[:, j]
                        prot_vals = prot_X[:, prot_idx]

                        # Only use samples where both PTM and protein are observed
                        valid_mask = ~(np.isnan(ptm_vals) | np.isnan(prot_vals))
                        if (
                            valid_mask.sum() >= 3
                        ):  # Need at least 3 points for regression
                            result = linregress(
                                prot_vals[valid_mask], ptm_vals[valid_mask]
                            )
                            # Residuals for all samples
                            predicted = result.slope * prot_vals + result.intercept
                            X_normalized[:, j] = ptm_vals - predicted
                        else:
                            # Too few points for regression, keep raw
                            X_normalized[:, j] = ptm_vals
                    else:
                        X_normalized[:, j] = ptm_X[:, j]
            else:
                raise ProteomicsPreprocessingError(
                    f"Unknown normalization method: {method}. Use 'ratio' or 'regression'."
                )

            # 3. Build output AnnData
            adata_norm = anndata.AnnData(
                X=X_normalized,
                obs=ptm_adata.obs.copy(),
                var=ptm_adata.var.copy(),
            )

            # 4. Add normalization metadata to var
            adata_norm.var["matched_protein"] = [
                m if m is not None else "" for m in matched_protein_names
            ]
            adata_norm.var["normalization_applied"] = [
                m is not None for m in matched_protein_indices
            ]

            # 5. Store method in uns
            adata_norm.uns["ptm_normalization_method"] = method

            # Copy over PTM-specific uns from input
            for key in [
                "ptm_type",
                "localization_threshold",
                "source_file",
                "platform_type",
            ]:
                if key in ptm_adata.uns:
                    adata_norm.uns[key] = ptm_adata.uns[key]

            # 6. Compute stats
            stats = {
                "n_sites_matched": n_matched,
                "n_sites_unmatched": n_unmatched,
                "matching_rate": float(matching_rate),
                "method": method,
                "n_sites_total": n_sites,
                "n_proteins_available": protein_adata.n_vars,
                "samples_reordered": samples_reordered,
                "analysis_type": "ptm_to_protein_normalization",
                **space_stats(
                    verdict,
                    used,
                    (
                        "residuals"
                        if method == "regression"
                        else ("difference" if used == "log" else "ratio")
                    ),
                ),
            }

            logger.info(
                f"PTM-to-protein normalization complete: {n_matched} matched, "
                f"{n_unmatched} unmatched ({method} method)"
            )

            # 7. Create IR
            ir = self._create_ir_normalize_ptm_to_protein(method, used)
            return adata_norm, stats, ir

        except Exception as e:
            logger.exception(f"Error in PTM-to-protein normalization: {e}")
            raise ProteomicsPreprocessingError(
                f"PTM-to-protein normalization failed: {str(e)}"
            )

    # Methods impute_missing_values runs; the tool lists the same names.
    IMPUTATION_METHODS = ("knn", "min_prob", "mnar", "mixed")

    # Helper methods for missing value imputation
    def _knn_imputation(self, X: np.ndarray, n_neighbors: int) -> np.ndarray:
        """Apply KNN imputation."""
        logger.info(f"Applying KNN imputation with {n_neighbors} neighbors")
        imputer = KNNImputer(n_neighbors=n_neighbors)
        return imputer.fit_transform(X)

    def _min_prob_imputation(self, X: np.ndarray, percentile: float) -> np.ndarray:
        """Fill each protein's gaps with one constant: its observed percentile."""
        logger.info(
            f"Filling missing values with a per-protein constant at the {percentile}th percentile"
        )
        X_imputed = X.copy()

        for i in range(X.shape[1]):  # For each protein
            protein_values = X[:, i]
            observed_values = protein_values[~np.isnan(protein_values)]

            if len(observed_values) > 0:
                # Use percentile of observed values as imputation value
                impute_value = np.percentile(observed_values, percentile)
                X_imputed[np.isnan(protein_values), i] = impute_value

        return X_imputed

    def _mnar_imputation(
        self,
        X: np.ndarray,
        width: float,
        downshift: float,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        rng = rng if rng is not None else np.random.default_rng()
        """Apply MNAR (Missing Not At Random) imputation."""
        logger.info(f"Applying MNAR imputation (width={width}, downshift={downshift})")
        X_imputed = X.copy()

        for i in range(X.shape[1]):  # For each protein
            protein_values = X[:, i]
            observed_values = protein_values[~np.isnan(protein_values)]

            if len(observed_values) > 0:
                # Create left-truncated normal distribution
                mean_obs = np.mean(observed_values)
                std_obs = np.std(observed_values)

                # Parameters for MNAR distribution
                mnar_mean = mean_obs - downshift * std_obs
                mnar_std = width * std_obs

                # Generate random values from truncated normal
                n_missing = np.isnan(protein_values).sum()
                if n_missing > 0:
                    impute_values = rng.normal(mnar_mean, mnar_std, n_missing)
                    # Ensure values are below the minimum observed value
                    min_obs = np.min(observed_values)
                    impute_values = np.minimum(impute_values, min_obs - 0.1 * std_obs)
                    impute_values = self._preserve_observed_value_domain(
                        impute_values, observed_values
                    )
                    X_imputed[np.isnan(protein_values), i] = impute_values

        return X_imputed

    def _mixed_imputation(
        self,
        X: np.ndarray,
        knn_neighbors: int,
        min_prob_percentile: float,
        mnar_width: float,
        mnar_downshift: float,
        rng: Optional[np.random.Generator] = None,
        mcar_threshold: float = 0.4,
    ) -> np.ndarray:
        """Apply mixed imputation strategy based on missing value patterns."""
        rng = rng if rng is not None else np.random.default_rng()
        logger.info("Applying mixed imputation strategy")
        X_imputed = X.copy()

        # Calculate missing percentages per protein
        missing_per_protein = np.isnan(X).sum(axis=0) / X.shape[0]

        for i in range(X.shape[1]):
            protein_values = X[:, i]
            missing_pct = missing_per_protein[i]

            if np.isnan(protein_values).any():
                if missing_pct < mcar_threshold:
                    # Low missing rate: use KNN (assume MCAR)
                    protein_data = X[:, [i]]
                    imputer = KNNImputer(n_neighbors=min(knn_neighbors, X.shape[0] - 1))
                    X_imputed[:, [i]] = imputer.fit_transform(protein_data)
                else:
                    # High missing rate: use MNAR approach
                    observed_values = protein_values[~np.isnan(protein_values)]
                    if len(observed_values) > 0:
                        mean_obs = np.mean(observed_values)
                        std_obs = np.std(observed_values)
                        mnar_mean = mean_obs - mnar_downshift * std_obs
                        mnar_std = mnar_width * std_obs

                        n_missing = np.isnan(protein_values).sum()
                        impute_values = rng.normal(mnar_mean, mnar_std, n_missing)
                        impute_values = self._preserve_observed_value_domain(
                            impute_values, observed_values
                        )
                        X_imputed[np.isnan(protein_values), i] = impute_values

        return X_imputed

    def _preserve_observed_value_domain(
        self, impute_values: np.ndarray, observed_values: np.ndarray
    ) -> np.ndarray:
        """Keep MNAR draws valid for strictly positive raw intensity data."""
        if len(observed_values) == 0:
            return impute_values

        min_observed = np.nanmin(observed_values)
        if min_observed > 0:
            positive_floor = max(min_observed * 0.1, np.finfo(float).tiny)
            return np.maximum(impute_values, positive_floor)

        return impute_values

    # Helper methods for normalization
    def _median_normalization(self, X: np.ndarray, log: bool = False) -> np.ndarray:
        """Bring every sample's median to the global median: a shift on log
        values, a factor on linear values."""
        logger.info("Applying median normalization")
        sample_medians = np.nanmedian(X, axis=1)
        global_median = np.nanmedian(sample_medians)
        if log:
            return X - (sample_medians - global_median)[:, np.newaxis]

        # Avoid division by zero
        sample_medians[sample_medians == 0] = 1
        normalization_factors = global_median / sample_medians

        return X * normalization_factors[:, np.newaxis]

    def _quantile_normalization(self, X: np.ndarray) -> np.ndarray:
        """Apply quantile normalization."""
        logger.info("Applying quantile normalization")

        # Handle missing values by working with ranks
        X_norm = X.copy()

        # Get ranks for each sample (handling NaN)
        ranks = np.zeros_like(X)
        for i in range(X.shape[0]):
            sample_data = X[i, :]
            valid_mask = ~np.isnan(sample_data)
            if valid_mask.sum() > 0:
                ranks[i, valid_mask] = rankdata(sample_data[valid_mask])

        # Calculate mean values at each rank
        max_rank = int(np.nanmax(ranks))
        mean_values = np.zeros(max_rank + 1)

        for rank in range(1, max_rank + 1):
            rank_values = []
            for i in range(X.shape[0]):
                rank_positions = ranks[i, :] == rank
                if rank_positions.any():
                    rank_values.extend(X[i, rank_positions])
            if rank_values:
                mean_values[rank] = np.mean(rank_values)

        # Apply quantile normalization
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                if not np.isnan(X[i, j]):
                    rank = int(ranks[i, j])
                    X_norm[i, j] = mean_values[rank]

        return X_norm

    def _vsn_normalization(self, X: np.ndarray) -> np.ndarray:
        """Apply variance stabilizing normalization (VSN-like).

        WARNING: Simplified VSN approximation using arcsinh(x/2) transform.
        This does NOT perform true VSN with maximum likelihood parameter estimation.
        For publication-grade analysis requiring true VSN, use R's vsn package:
            BiocManager::install("vsn")
            vsn::justvsn(data_matrix)

        The arcsinh transform provides similar variance stabilization properties
        but without the sample-specific calibration that true VSN provides.
        """
        logger.info("Applying VSN-like normalization")

        # Simple VSN approximation: asinh transformation with scaling
        X_positive = np.maximum(X, 1e-8)  # Avoid log of zero
        return np.arcsinh(X_positive / 2)

    def _total_sum_normalization(self, X: np.ndarray) -> np.ndarray:
        """Apply total sum normalization."""
        logger.info("Applying total sum normalization")
        sample_sums = np.nansum(X, axis=1)
        sample_sums[sample_sums == 0] = 1  # Avoid division by zero
        return (X / sample_sums[:, np.newaxis]) * 1e6  # Scale to 1M

    def _apply_log_transformation(
        self, X: np.ndarray, strategy: str
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Apply log2 transformation with appropriate pseudocount."""
        if strategy == "adaptive":
            # Use fraction of minimum positive value
            min_positive = np.nanmin(X[X > 0]) if np.any(X > 0) else 1.0
            pseudocount = min_positive * 0.1
        elif strategy == "fixed":
            pseudocount = 1.0
        elif strategy == "min_observed":
            pseudocount = np.nanmin(X[X > 0]) if np.any(X > 0) else 1.0
        else:
            pseudocount = 1.0

        X_log = np.log2(X + pseudocount)

        log_stats = {
            "pseudocount": float(pseudocount),
            "pseudocount_strategy": strategy,
            "median_after_log": float(np.nanmedian(X_log)),
        }

        return X_log, log_stats

    # Helper methods for batch correction
    def _combat_correction(self, X: np.ndarray, batch_labels: pd.Series) -> np.ndarray:
        """Apply ComBat-like batch correction."""
        logger.info("Applying ComBat-like batch correction")

        X_corrected = X.copy()
        unique_batches = batch_labels.unique()

        # Calculate overall mean for each protein
        overall_means = np.nanmean(X, axis=0)

        for batch in unique_batches:
            batch_mask = batch_labels == batch
            batch_data = X[batch_mask, :]

            # Calculate batch-specific means and standard deviations
            batch_means = np.nanmean(batch_data, axis=0)
            batch_stds = np.nanstd(batch_data, axis=0)
            batch_stds[batch_stds == 0] = 1  # Avoid division by zero

            # Apply correction: standardize within batch, then scale to overall distribution
            for i in np.where(batch_mask)[0]:
                X_corrected[i, :] = ((X[i, :] - batch_means) / batch_stds) * np.nanstd(
                    X, axis=0
                ) + overall_means

        return X_corrected

    def _median_centering_correction(
        self, X: np.ndarray, batch_labels: pd.Series, log: bool = True
    ) -> np.ndarray:
        """Bring every batch's per-protein median to the overall median: a shift
        on log values, a factor on linear values."""
        logger.info("Applying median centering batch correction")

        X_corrected = X.copy()
        unique_batches = batch_labels.unique()
        overall_median = np.nanmedian(X, axis=0)

        for batch in unique_batches:
            batch_mask = batch_labels == batch
            batch_data = X[batch_mask, :]
            batch_median = np.nanmedian(batch_data, axis=0)
            X_corrected[batch_mask, :] = _shift_to(
                batch_data, batch_median, overall_median, log
            )

        return X_corrected

    def _reference_based_correction(
        self,
        X: np.ndarray,
        batch_labels: pd.Series,
        reference_batch: Optional[str],
        log: bool = True,
    ) -> np.ndarray:
        """Bring every batch's per-protein median to the reference batch's: a
        shift on log values, a factor on linear values."""
        logger.info(
            f"Applying reference-based batch correction (reference: {reference_batch})"
        )

        X_corrected = X.copy()
        unique_batches = batch_labels.unique()

        # Determine reference batch
        if reference_batch is None or reference_batch not in unique_batches:
            # Use batch with most samples as reference
            batch_counts = batch_labels.value_counts()
            reference_batch = batch_counts.index[0]
            logger.info(
                f"Using batch with most samples as reference: {reference_batch}"
            )

        # Get reference batch statistics
        ref_mask = batch_labels == reference_batch
        ref_data = X[ref_mask, :]
        ref_median = np.nanmedian(ref_data, axis=0)

        # Correct other batches to match reference
        for batch in unique_batches:
            if batch != reference_batch:
                batch_mask = batch_labels == batch
                batch_data = X[batch_mask, :]
                batch_median = np.nanmedian(batch_data, axis=0)
                X_corrected[batch_mask, :] = _shift_to(
                    batch_data, batch_median, ref_median, log
                )

        return X_corrected

    def _calculate_batch_correction_stats(
        self,
        X_before: np.ndarray,
        X_after: np.ndarray,
        batch_labels: pd.Series,
        n_pcs: int,
    ) -> Dict[str, Any]:
        """Calculate statistics to assess batch correction effectiveness."""

        # PCA before and after correction
        try:
            # Handle missing values for PCA
            imputer = SimpleImputer(strategy="mean")
            X_before_pca = imputer.fit_transform(X_before)
            X_after_pca = imputer.fit_transform(X_after)

            pca = PCA(n_components=min(n_pcs, X_before_pca.shape[1]))

            # PCA before correction
            pca.fit_transform(X_before_pca)
            var_explained_before = pca.explained_variance_ratio_[:3].sum()

            # PCA after correction
            pca.fit_transform(X_after_pca)
            var_explained_after = pca.explained_variance_ratio_[:3].sum()

            stats = {
                "pca_variance_before": float(var_explained_before),
                "pca_variance_after": float(var_explained_after),
                "correction_effectiveness": (
                    "improved"
                    if var_explained_after > var_explained_before
                    else "mixed"
                ),
            }

        except Exception as e:
            logger.warning(f"Could not calculate PCA statistics: {e}")
            stats = {
                "pca_variance_before": None,
                "pca_variance_after": None,
                "correction_effectiveness": "unknown",
            }

        return stats
