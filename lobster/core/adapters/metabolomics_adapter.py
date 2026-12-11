"""
Metabolomics data adapter with schema enforcement and multi-platform support.

This module provides the MetabolomicsAdapter that handles loading,
validation, and preprocessing of metabolomics data including LC-MS,
GC-MS, and NMR platforms with appropriate schema enforcement.
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import anndata
import numpy as np
import pandas as pd

from lobster.core.adapters.feature_table import _FeatureTableAdapter
from lobster.core.interfaces.validator import ValidationResult
from lobster.core.schemas.metabolomics import MetabolomicsSchema
from lobster.core.utils.dtype_guards import is_text_dtype

logger = logging.getLogger(__name__)


class MetabolomicsAdapter(_FeatureTableAdapter):
    """
    Adapter for metabolomics data with schema enforcement.

    This adapter handles loading and validation of metabolomics data across
    LC-MS, GC-MS, and NMR platforms with appropriate schema validation,
    metabolite metadata standardization, and quality metric computation.
    """

    _missing_feature_label = "metabolites"

    # A column is feature metadata when its whole name is one of these, or when
    # one of the words in its name is in _METADATA_TOKENS. Substrings are not
    # enough: "rt" is inside "Aspartate" and "Cortisol".
    _METADATA_NAMES = frozenset(
        {
            "m/z",
            "id",
            "feature",
            "feature_id",
            "ri",
            "ppm",
            "chemical_shift",
            "mw",
            "exact_mass",
            "monoisotopic_mass",
            "molecular_weight",
            "ion_mode",
            "msi_level",
            "is_identified",
            "is_internal_standard",
            "is_qc_compound",
        }
    )
    _METADATA_TOKENS = frozenset(
        {
            "metabolite",
            "compound",
            "mz",
            "rt",
            "retention",
            "adduct",
            "formula",
            "hmdb",
            "kegg",
            "chebi",
            "inchi",
            "inchikey",
            "smiles",
            "pathway",
            "pathways",
            "name",
            "class",
            "subclass",
            "pubchem",
            "identification",
            "annotation",
        }
    )

    # Column names that mark the sample axis of a samples x features table.
    _SAMPLE_COLUMNS = frozenset(
        {
            "group",
            "condition",
            "treatment",
            "class_label",
            "sample_type",
            "sampletype",
            "batch",
            "injection_order",
            "run_order",
            "order",
            "subject",
            "sex",
            "age",
            "timepoint",
        }
    )

    ORIENTATIONS = ("auto", "samples_by_features", "features_by_samples")

    def __init__(
        self,
        data_type: str = "lc_ms",
        strict_validation: bool = False,
        handle_missing_values: str = "keep",
    ):
        """
        Initialize the metabolomics adapter.

        Args:
            data_type: Type of data ('lc_ms', 'gc_ms', or 'nmr')
            strict_validation: Whether to use strict validation
            handle_missing_values: How to handle missing values ('keep', 'fill_zero', 'drop')
        """
        super().__init__(name="MetabolomicsAdapter")

        if data_type not in ["lc_ms", "gc_ms", "nmr"]:
            raise ValueError(
                f"Unknown data_type: {data_type}. Must be 'lc_ms', 'gc_ms', or 'nmr'"
            )

        self.data_type = data_type
        self.strict_validation = strict_validation
        self.handle_missing_values = handle_missing_values

        # Create validator for metabolomics data
        self.validator = MetabolomicsSchema.create_validator(strict=strict_validation)

        # Get QC thresholds
        self.qc_thresholds = MetabolomicsSchema.get_recommended_qc_thresholds()

    def from_source(
        self, source: Union[str, Path, pd.DataFrame], **kwargs
    ) -> anndata.AnnData:
        """
        Convert source data to AnnData with metabolomics schema.

        Args:
            source: Data source (file path, DataFrame, or AnnData)
            **kwargs: Additional parameters:
                - transpose: Whether to transpose matrix (default: False)
                - metabolite_id_col: Column name for metabolite identifiers
                - sample_metadata: Additional sample metadata DataFrame
                - metabolite_metadata: Additional metabolite metadata DataFrame
                - intensity_columns: List of columns containing intensity data
                - missing_value_indicators: List of values to treat as missing

        Returns:
            anndata.AnnData: Loaded and validated data

        Raises:
            ValueError: If source data is invalid
            FileNotFoundError: If source file doesn't exist
        """
        self._log_operation("loading", source=str(source), data_type=self.data_type)

        try:
            # Handle different source types
            if isinstance(source, anndata.AnnData):
                adata = source.copy()
            elif isinstance(source, pd.DataFrame):
                adata = self._table_to_anndata(source, **kwargs)
            elif isinstance(source, (str, Path)):
                adata = self._load_from_file(source, **kwargs)
            else:
                raise TypeError(f"Unsupported source type: {type(source)}")

            # Handle missing values according to strategy
            adata = self._handle_missing_values(adata)

            # Add basic metadata
            adata = self._add_basic_metadata(
                adata, source if isinstance(source, (str, Path)) else None
            )

            # Apply metabolomics-specific preprocessing
            adata = self.preprocess_data(adata, **kwargs)

            # Add provenance information
            adata = self.add_provenance(
                adata,
                source_info={
                    "source": str(source),
                    "data_type": self.data_type,
                    "source_type": type(source).__name__,
                },
                processing_params=kwargs,
            )

            self.logger.info(
                f"Loaded metabolomics data: {adata.n_obs} obs x {adata.n_vars} vars"
            )
            return adata

        except Exception as e:
            self.logger.error(f"Failed to load metabolomics data from {source}: {e}")
            raise

    def _load_from_file(self, path: Union[str, Path], **kwargs) -> anndata.AnnData:
        """Load data from file with format detection."""
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        format_type = self.detect_format(path)

        if format_type == "h5ad":
            return self._load_h5ad_data(path)
        elif format_type in ["csv", "tsv", "txt"]:
            return self._load_csv_metabolomics_data(path, **kwargs)
        elif format_type in ["xlsx", "xls", "excel"]:
            df = self._load_excel_data(
                path, sheet_name=kwargs.get("sheet_name", 0), index_col=0
            )
            return self._table_to_anndata(df, **kwargs)
        else:
            raise ValueError(f"Unsupported file format for metabolomics: {format_type}")

    def _load_csv_metabolomics_data(
        self, path: Union[str, Path], **kwargs
    ) -> anndata.AnnData:
        """Load metabolomics data from CSV/TSV with proper handling."""
        metabolite_id_col = kwargs.get("metabolite_id_col", None)
        missing_value_indicators = kwargs.get(
            "missing_value_indicators", ["", "NA", "NaN", "NULL"]
        )
        _excluded = self._LOBSTER_INTERNAL_KWARGS | {
            "transpose",
            "metabolite_id_col",
            "intensity_columns",
            "missing_value_indicators",
            "sample_metadata_path",
        }
        df = self._load_csv_data(
            path,
            index_col=metabolite_id_col,
            na_values=missing_value_indicators,
            **{k: v for k, v in kwargs.items() if k not in _excluded},
        )
        return self._table_to_anndata(df, **kwargs)

    #: Names of a first column that holds the sample names
    _ROW_NAME_COLUMNS = frozenset(
        {"sample", "sample_id", "sampleid", "sample_name", "filename", "file"}
    )

    def _take_row_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Move an unnamed or sample-named first column into the index.

        A named column such as ``mz`` stays a column: taking it as the index
        would drop one column from the table.
        """
        first = str(df.columns[0]).strip().lower()
        if first in ("", "unnamed: 0") or first in self._ROW_NAME_COLUMNS:
            df = df.set_index(df.columns[0])
        return df

    def _is_metadata_name(self, column: Any) -> bool:
        """Whether a column name marks feature metadata (whole name or one word)."""
        name = str(column).strip().lower()
        if name in self._METADATA_NAMES:
            return True
        return any(t in self._METADATA_TOKENS for t in re.split(r"[^a-z0-9]+", name))

    def _separate_intensity_metadata_columns(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """Split intensity from metadata columns.

        A column is metadata when its name marks feature metadata
        (:meth:`_is_metadata_name`) or when it is text that is not fully
        numeric; every other column is intensity.
        """
        metadata_cols = [
            col
            for col in df.columns
            if self._is_metadata_name(col)
            or (is_text_dtype(df[col]) and not self._is_numeric_string_column(df[col]))
        ]
        intensity_cols = [col for col in df.columns if col not in metadata_cols]
        if not intensity_cols:
            raise ValueError("No intensity columns detected in the data")

        intensity_df = df[intensity_cols].copy()
        for col in intensity_cols:
            intensity_df[col] = pd.to_numeric(intensity_df[col], errors="coerce")
        metadata_df = df[metadata_cols].copy() if metadata_cols else None
        return intensity_df, metadata_df

    def _decide_orientation(
        self, df: pd.DataFrame, metadata_cols: List[Any], requested: str
    ) -> Tuple[str, str]:
        """Return the table's orientation and what decided it.

        Columns named like feature metadata (m/z, retention time, name) mean
        the rows are features; text columns named like sample metadata (group,
        batch, sample_type) mean the rows are samples. A table with both, or
        with neither and no request, keeps the historical reading (rows are
        samples) only when nothing contradicts it.
        """
        if requested not in self.ORIENTATIONS:
            raise ValueError(
                f"orientation must be one of {', '.join(self.ORIENTATIONS)}, "
                f"got {requested!r}"
            )
        if requested != "auto":
            return requested, "requested"
        feature_cols = [c for c in metadata_cols if self._is_metadata_name(c)]
        sample_cols = [
            c for c in metadata_cols if str(c).strip().lower() in self._SAMPLE_COLUMNS
        ]
        if feature_cols and sample_cols:
            raise ValueError(
                "cannot decide the table's orientation: it has feature columns "
                f"({', '.join(map(str, feature_cols[:3]))}) and sample columns "
                f"({', '.join(map(str, sample_cols[:3]))}). Pass "
                "orientation='samples_by_features' or 'features_by_samples'."
            )
        if feature_cols:
            return "features_by_samples", "feature columns: " + ", ".join(
                map(str, feature_cols[:3])
            )
        if sample_cols:
            return "samples_by_features", "sample columns: " + ", ".join(
                map(str, sample_cols[:3])
            )
        return "samples_by_features", "default (rows are samples)"

    def _table_to_anndata(self, df: pd.DataFrame, **kwargs) -> anndata.AnnData:
        """Build samples x features AnnData from a feature table in either layout.

        Keyword arguments: ``orientation`` ("auto", "samples_by_features" or
        "features_by_samples"; ``transpose=True`` is the old spelling of
        "features_by_samples"), ``intensity_columns`` and
        ``sample_metadata_path`` (a CSV/TSV keyed by sample name in its first
        column, joined onto obs).
        """
        requested = kwargs.get("orientation") or (
            "features_by_samples" if kwargs.get("transpose") else "auto"
        )
        df = self._take_row_names(df)
        intensity_columns = kwargs.get("intensity_columns", None)
        if intensity_columns is not None:
            metadata_cols = [c for c in df.columns if c not in intensity_columns]
            intensity_df = df[list(intensity_columns)].apply(
                pd.to_numeric, errors="coerce"
            )
            metadata_df = df[metadata_cols] if metadata_cols else None
        else:
            intensity_df, metadata_df = self._separate_intensity_metadata_columns(df)
            metadata_cols = list(metadata_df.columns) if metadata_df is not None else []

        orientation, decided_by = self._decide_orientation(df, metadata_cols, requested)
        if orientation == "features_by_samples":
            var_metadata = None
            if metadata_df is not None and len(metadata_df.columns) > 0:
                var_metadata = self._standardize_metabolomics_metadata(
                    metadata_df.copy()
                )
            adata = self._create_anndata_from_dataframe(
                intensity_df, var_metadata=var_metadata, transpose=True
            )
            ids = adata.var["metabolite_id"] if "metabolite_id" in adata.var else None
            if ids is not None and ids.astype(str).is_unique:
                adata.var_names = ids.astype(str)
        else:
            obs_metadata = (
                metadata_df.copy()
                if metadata_df is not None and len(metadata_df.columns) > 0
                else None
            )
            adata = self._create_anndata_from_dataframe(
                intensity_df, obs_metadata=obs_metadata
            )
        adata.obs_names = adata.obs_names.astype(str)
        if not adata.obs_names.is_unique:
            duplicated = sorted(set(adata.obs_names[adata.obs_names.duplicated()]))
            raise ValueError(
                f"sample names are not unique: {', '.join(duplicated[:5])}"
            )

        adata.uns["load_orientation"] = {
            "orientation": orientation,
            "decided_by": decided_by,
        }
        sample_metadata_path = kwargs.get("sample_metadata_path")
        if sample_metadata_path:
            self._join_sample_metadata(adata, sample_metadata_path)
        return adata

    def _join_sample_metadata(self, adata: anndata.AnnData, path: str) -> None:
        """Join a sample sheet onto obs by sample name; record what matched."""
        sheet = self._load_csv_data(path, index_col=0)
        sheet.index = sheet.index.astype(str)
        new_cols = [c for c in sheet.columns if c not in adata.obs.columns]
        joined = adata.obs.join(sheet[new_cols], how="left")
        adata.obs = joined
        matched = adata.obs_names.isin(sheet.index)
        adata.uns["sample_metadata"] = {
            "path": str(path),
            "columns": [str(c) for c in new_cols],
            "matched": int(matched.sum()),
            "unmatched": [str(n) for n in adata.obs_names[~matched]],
        }

    def _standardize_metabolomics_metadata(
        self, metadata_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Standardize metabolomics metadata column names."""

        # Common column name mappings
        column_mappings = {
            # Metabolite identifiers
            "compound": "metabolite_name",
            "compound_name": "metabolite_name",
            "metabolite": "metabolite_name",
            "metabolite_name": "metabolite_name",
            "name": "metabolite_name",
            "metabolite_id": "metabolite_id",
            "id": "metabolite_id",
            "feature_id": "metabolite_id",
            "feature": "metabolite_id",
            "database_identifier": "metabolite_id",
            # Chemical identifiers
            "hmdb": "hmdb_id",
            "hmdb_id": "hmdb_id",
            "chebi": "chebi_id",
            "chebi_id": "chebi_id",
            "kegg": "kegg_id",
            "kegg_id": "kegg_id",
            "kegg_compound": "kegg_id",
            "pubchem": "pubchem_cid",
            "pubchem_cid": "pubchem_cid",
            "inchi": "inchi",
            "inchikey": "inchikey",
            "smiles": "smiles",
            # Chemical properties
            "formula": "chemical_formula",
            "chemical_formula": "chemical_formula",
            "molecular_formula": "chemical_formula",
            "molecular_weight": "molecular_weight",
            "mw": "molecular_weight",
            "exact_mass": "monoisotopic_mass",
            "monoisotopic_mass": "monoisotopic_mass",
            # MS-specific
            "mz": "mz",
            "m/z": "mz",
            "mass_to_charge": "mz",
            "retention_time": "retention_time",
            "rt": "retention_time",
            "retention_index": "retention_index",
            "ri": "retention_index",
            "chemical_shift": "ppm",
            "adduct": "adduct",
            "ion_mode": "adduct",
            # Quality flags
            "identification_level": "identification_level",
            "msi_level": "identification_level",
            "is_identified": "is_identified",
            "is_internal_standard": "is_internal_standard",
            "is_qc_compound": "is_qc_compound",
            # Biological annotations
            "pathway": "pathways",
            "pathways": "pathways",
            "class": "class",
            "chemical_class": "class",
            "subclass": "subclass",
        }

        # Apply mappings
        # Rename by whole name only, and never onto a name already taken.
        renames: Dict[Any, str] = {}
        taken = {str(c) for c in metadata_df.columns}
        for col in metadata_df.columns:
            new_name = column_mappings.get(str(col).strip().lower())
            if new_name and new_name != col and new_name not in taken:
                renames[col] = new_name
                taken.add(new_name)
        return metadata_df.rename(columns=renames)

    def validate(self, adata: anndata.AnnData, strict: bool = None) -> ValidationResult:
        """
        Validate AnnData against metabolomics schema.

        Args:
            adata: AnnData object to validate
            strict: Override default strict setting

        Returns:
            ValidationResult: Validation results
        """
        if strict is None:
            strict = self.strict_validation

        # Use the configured validator
        result = self.validator.validate(adata, strict=strict)

        # Add basic structural validation
        basic_result = self._validate_basic_structure(adata)
        result = result.merge(basic_result)

        return result

    def get_schema(self) -> Dict[str, Any]:
        """
        Return the expected schema for this modality.

        Returns:
            Dict[str, Any]: Schema definition
        """
        return MetabolomicsSchema.get_metabolomics_schema()

    def get_supported_formats(self) -> List[str]:
        """
        Get list of supported input formats.

        Returns:
            List[str]: List of supported file extensions
        """
        return ["csv", "tsv", "txt", "xlsx", "xls", "h5ad", "mzML"]

    def preprocess_data(self, adata: anndata.AnnData, **kwargs) -> anndata.AnnData:
        """
        Apply metabolomics-specific preprocessing steps.

        Args:
            adata: Input AnnData object
            **kwargs: Preprocessing parameters

        Returns:
            anndata.AnnData: Preprocessed data object
        """
        # Apply base preprocessing
        adata = super().preprocess_data(adata, **kwargs)

        # Add metabolomics-specific metadata
        adata = self._add_metabolomics_metadata(adata)

        return adata

    def _add_metabolomics_metadata(self, adata: anndata.AnnData) -> anndata.AnnData:
        """Add metabolomics-specific metadata to obs and var."""

        # ---------------------------------------------------------------
        # Per-sample metrics (obs)
        # ---------------------------------------------------------------

        if "n_metabolites" not in adata.obs.columns:
            # Count detected metabolites (non-NaN, non-zero values)
            if hasattr(adata.X, "isnan"):
                adata.obs["n_metabolites"] = np.array(
                    (~np.isnan(adata.X)).sum(axis=1)
                ).flatten()
            else:
                adata.obs["n_metabolites"] = np.array(
                    (adata.X > 0).sum(axis=1)
                ).flatten()

        if "total_intensity" not in adata.obs.columns:
            # Sum of all intensities (excluding NaN)
            adata.obs["total_intensity"] = np.nansum(adata.X, axis=1)

        if "median_intensity" not in adata.obs.columns:
            # Median intensity per sample
            adata.obs["median_intensity"] = np.nanmedian(adata.X, axis=1)

        if "pct_missing" not in adata.obs.columns and hasattr(adata.X, "isnan"):
            # Percentage of missing values per sample
            adata.obs["pct_missing"] = (
                np.array(np.isnan(adata.X).sum(axis=1)).flatten() / adata.n_vars * 100
            )

        # ---------------------------------------------------------------
        # Per-metabolite metrics (var)
        # ---------------------------------------------------------------

        if "n_samples" not in adata.var.columns:
            # Count samples with detection
            if hasattr(adata.X, "isnan"):
                adata.var["n_samples"] = np.array(
                    (~np.isnan(adata.X)).sum(axis=0)
                ).flatten()
            else:
                adata.var["n_samples"] = np.array((adata.X > 0).sum(axis=0)).flatten()

        if "mean_intensity" not in adata.var.columns:
            # Mean intensity per metabolite
            adata.var["mean_intensity"] = np.nanmean(adata.X, axis=0)

        if "prevalence" not in adata.var.columns:
            # Prevalence: proportion of samples with detection (non-NaN, non-zero)
            if hasattr(adata.X, "isnan"):
                detected = (~np.isnan(adata.X)) & (adata.X > 0)
                adata.var["prevalence"] = (
                    np.array(detected.sum(axis=0)).flatten() / adata.n_obs
                )
            else:
                adata.var["prevalence"] = (
                    np.array((adata.X > 0).sum(axis=0)).flatten() / adata.n_obs
                )

        if "cv" not in adata.var.columns:
            # Coefficient of variation (%)
            means = np.nanmean(adata.X, axis=0)
            stds = np.nanstd(adata.X, axis=0)
            cv = stds / means * 100
            adata.var["cv"] = np.nan_to_num(cv, nan=0.0, posinf=0.0, neginf=0.0)

        if "pct_missing" not in adata.var.columns and hasattr(adata.X, "isnan"):
            # Percentage of missing values per metabolite
            adata.var["pct_missing"] = (
                np.array(np.isnan(adata.X).sum(axis=0)).flatten() / adata.n_obs * 100
            )

        return adata

    def get_quality_metrics(self, adata: anndata.AnnData) -> Dict[str, Any]:
        """
        Calculate metabolomics-specific quality metrics.

        Args:
            adata: AnnData object to analyze

        Returns:
            Dict[str, Any]: Quality metrics dictionary
        """
        metrics = super().get_quality_metrics(adata)

        # Add metabolomics-specific metrics
        if hasattr(adata.X, "isnan"):
            total_values = adata.X.size
            missing_values = np.isnan(adata.X).sum()
            metrics["missing_value_percentage"] = float(
                (missing_values / total_values) * 100
            )

        if "n_metabolites" in adata.obs.columns:
            metrics["mean_metabolites_per_sample"] = float(
                adata.obs["n_metabolites"].mean()
            )
            metrics["median_metabolites_per_sample"] = float(
                adata.obs["n_metabolites"].median()
            )

        if "n_samples" in adata.var.columns:
            metrics["mean_samples_per_metabolite"] = float(
                adata.var["n_samples"].mean()
            )

        if "prevalence" in adata.var.columns:
            metrics["mean_prevalence"] = float(adata.var["prevalence"].mean())
            metrics["low_prevalence_metabolites"] = int(
                (adata.var["prevalence"] < 0.1).sum()
            )

        if "cv" in adata.var.columns:
            metrics["median_cv"] = float(adata.var["cv"].median())
            metrics["high_cv_metabolites"] = int((adata.var["cv"] > 50).sum())

        # Data type info
        metrics["data_type"] = self.data_type

        return metrics

    def detect_data_type(self, adata: anndata.AnnData) -> str:
        """
        Detect whether data is LC-MS, GC-MS, or NMR metabolomics.

        Uses heuristics based on metadata fields and data characteristics
        to determine the most likely analytical platform.

        Args:
            adata: AnnData object to analyze

        Returns:
            str: Detected data type ('lc_ms', 'gc_ms', or 'nmr')
        """
        # Check for platform-specific metadata indicators

        # LC-MS indicators
        lc_ms_indicators = [
            "retention_time",
            "mz",
            "adduct",
            "ionization_mode",
        ]
        lc_ms_score = sum(
            1 for indicator in lc_ms_indicators if indicator in adata.var.columns
        )

        # GC-MS indicators
        gc_ms_indicators = [
            "retention_index",
            "derivatization",
        ]
        gc_ms_score = sum(
            1 for indicator in gc_ms_indicators if indicator in adata.var.columns
        )
        # Check obs-level derivatization too
        if "derivatization" in adata.obs.columns:
            gc_ms_score += 1

        # NMR indicators
        nmr_indicators = [
            "chemical_shift",
            "ppm",
            "peak_width",
            "multiplicity",
        ]
        nmr_score = sum(
            1 for indicator in nmr_indicators if indicator in adata.var.columns
        )

        # Check uns-level platform information
        if "platform" in adata.obs.columns:
            platform_values = adata.obs["platform"].dropna().unique()
            for val in platform_values:
                val_lower = str(val).lower().replace("-", "_").replace(" ", "_")
                if "lc_ms" in val_lower:
                    lc_ms_score += 2
                elif "gc_ms" in val_lower:
                    gc_ms_score += 2
                elif "nmr" in val_lower:
                    nmr_score += 2

        # Data characteristics heuristic
        n_vars = adata.n_vars

        # NMR typically has many spectral bins (thousands)
        if nmr_score > lc_ms_score and nmr_score > gc_ms_score:
            return "nmr"

        # GC-MS typically has fewer features than LC-MS
        if gc_ms_score > lc_ms_score:
            return "gc_ms"

        # LC-MS is the most common platform
        if lc_ms_score > 0:
            return "lc_ms"

        # Fallback heuristic based on feature count
        if n_vars > 5000:
            # Very high feature count suggests NMR spectral bins
            return "nmr"
        elif n_vars < 200:
            # Lower feature count could be targeted GC-MS
            return "gc_ms"

        # Default to current setting if unclear
        return self.data_type


# =============================================================================
# Factory functions for entry-point registration
# =============================================================================


def create_lc_ms_adapter() -> MetabolomicsAdapter:
    """Create an LC-MS metabolomics adapter."""
    return MetabolomicsAdapter(data_type="lc_ms")


def create_gc_ms_adapter() -> MetabolomicsAdapter:
    """Create a GC-MS metabolomics adapter."""
    return MetabolomicsAdapter(data_type="gc_ms")


def create_nmr_adapter() -> MetabolomicsAdapter:
    """Create an NMR metabolomics adapter."""
    return MetabolomicsAdapter(data_type="nmr")
