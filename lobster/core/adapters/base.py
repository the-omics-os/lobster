"""
Base adapter implementation with common functionality.

This module provides the BaseAdapter class that implements common
functionality shared across all modality adapters, including
data validation, format detection, and provenance tracking.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import anndata
import numpy as np
import pandas as pd

from lobster.core.exceptions import HdfReadRefusal, InferenceRefused
from lobster.core.figures.errors import ManagedPathError
from lobster.core.interfaces.adapter import IModalityAdapter
from lobster.core.interfaces.validator import ValidationResult
from lobster.core.utils.h5ad_utils import repair_log1p_base

logger = logging.getLogger(__name__)


class BaseAdapter(IModalityAdapter):
    """
    Base implementation of modality adapter with common functionality.

    This class provides shared functionality for all adapter implementations
    including data loading, format detection, and basic validation.
    Subclasses need only implement the modality-specific methods.
    """

    # Lobster-internal kwargs that must NOT be passed to pandas read functions.
    # Subclasses may extend this set in their own filtering logic.
    _LOBSTER_INTERNAL_KWARGS = frozenset(
        {
            "adapter",
            "dataset_id",
            "dataset_type",
            "intensity_columns",
            "missing_value_indicators",
            "orientation",
            "protein_id_col",
            "sample_metadata_path",
            "transpose",
            "validate",
            "metabolite_id_col",
            "gene_id_col",
            "modality_name",
        }
    )

    def __init__(
        self, name: Optional[str] = None, config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the base adapter.

        Args:
            name: Optional name for this adapter instance
            config: Optional configuration dictionary (for backward compatibility)
        """
        self.name = name or self.__class__.__name__
        self.logger = logger

        # Handle legacy config parameter for backward compatibility
        self._config = config or {}
        if config:
            # Extract settings from config if provided
            self._modality_name_override = config.get("modality_name")
            self._supported_formats_override = config.get("supported_formats")
            self._schema_override = config.get("schema")

    @property
    def supported_formats(self) -> List[str]:
        """Legacy property for backward compatibility with old test API."""
        if (
            hasattr(self, "_supported_formats_override")
            and self._supported_formats_override
        ):
            return self._supported_formats_override
        return self.get_supported_formats()

    @property
    def schema(self) -> Dict[str, Any]:
        """Legacy property for backward compatibility with old test API."""
        if hasattr(self, "_schema_override") and self._schema_override:
            return self._schema_override
        return self.get_schema()

    def detect_format(self, source: Union[str, Path]) -> Optional[str]:
        """Recognize gzip text matrices; preserve other inherited format routes."""
        if isinstance(source, (str, Path)) and Path(source).suffix.casefold() == ".gz":
            from lobster.services.data_access.geo.parser import (
                resolve_text_matrix_format,
            )

            format_type, compression = resolve_text_matrix_format(Path(source))
            if compression == "gzip":
                return format_type
        return super().detect_format(source)

    def _load_csv_data(
        self, path: Union[str, Path], sep: str = None, index_col: int = 0, **kwargs
    ) -> pd.DataFrame:
        """
        Load data from CSV file with automatic delimiter detection.

        Args:
            path: Path to CSV file
            sep: Column separator (auto-detected if None)
            index_col: Column to use as row index
            **kwargs: Additional pandas.read_csv parameters

        Returns:
            pd.DataFrame: Loaded data
        """
        path = Path(path)

        # Auto-detect separator if not provided
        if sep is None:
            opener = open
            text_mode = "r"
            if path.suffix.casefold() == ".gz":
                from lobster.services.data_access.geo.parser import (
                    resolve_text_matrix_format,
                )

                _, compression = resolve_text_matrix_format(path)
                if compression == "gzip":
                    import gzip

                    opener = gzip.open
                    text_mode = "rt"
            try:
                with opener(path, text_mode) as f:
                    first_line = f.readline()
                    if "\t" in first_line:
                        sep = "\t"
                    elif "," in first_line:
                        sep = ","
                    else:
                        sep = ","  # Default fallback
            except (FileNotFoundError, OSError):
                # File doesn't exist or can't be opened, try with pandas anyway
                # (this allows mocking to work properly in tests)
                sep = ","  # Default

        try:
            safe_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in self._LOBSTER_INTERNAL_KWARGS
            }
            df = pd.read_csv(path, sep=sep, index_col=index_col, **safe_kwargs)
            self.logger.info(f"Loaded CSV data from {path}: shape {df.shape}")
            return df
        except Exception as e:
            raise ValueError(f"Failed to load CSV data from {path}: {e}") from e

    def _load_excel_data(
        self,
        path: Union[str, Path],
        sheet_name: Union[str, int] = 0,
        index_col: int = 0,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Load data from Excel file.

        Args:
            path: Path to Excel file
            sheet_name: Sheet name or index
            index_col: Column to use as row index
            **kwargs: Additional pandas.read_excel parameters

        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            safe_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in self._LOBSTER_INTERNAL_KWARGS
            }
            df = pd.read_excel(
                path, sheet_name=sheet_name, index_col=index_col, **safe_kwargs
            )
            self.logger.info(f"Loaded Excel data from {path}: shape {df.shape}")
            return df
        except Exception as e:
            raise ValueError(f"Failed to load Excel data from {path}: {e}") from e

    def _load_parquet_data(self, path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """
        Load data from Parquet file.

        Args:
            path: Path to Parquet file
            **kwargs: Additional pandas.read_parquet parameters

        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            import pyarrow.parquet  # noqa: F401 — validate availability
        except ImportError:
            from lobster.core.component_registry import get_install_command

            cmd = get_install_command("pyarrow")
            raise ImportError(
                f"pyarrow is required to load parquet files. Install with: {cmd}"
            )
        try:
            safe_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in self._LOBSTER_INTERNAL_KWARGS
            }
            df = pd.read_parquet(path, **safe_kwargs)
            self.logger.info(f"Loaded parquet data from {path}: shape {df.shape}")
            return df
        except Exception as e:
            raise ValueError(f"Failed to load parquet data from {path}: {e}") from e

    def _load_h5ad_data(self, path: Union[str, Path]) -> anndata.AnnData:
        """
        Load data from H5AD file.

        Args:
            path: Path to H5AD file

        Returns:
            anndata.AnnData: Loaded AnnData object
        """
        try:
            adata = anndata.read_h5ad(path)
            repair_log1p_base(adata)
            self.logger.info(
                f"Loaded H5AD data from {path}: {adata.n_obs} obs × {adata.n_vars} vars"
            )
            return adata
        except (HdfReadRefusal, InferenceRefused, ManagedPathError):
            raise
        except Exception as e:
            raise ValueError(f"Failed to load H5AD data from {path}: {e}") from e

    def _create_anndata_from_dataframe(
        self,
        df: pd.DataFrame,
        obs_metadata: Optional[pd.DataFrame] = None,
        var_metadata: Optional[pd.DataFrame] = None,
        transpose: bool = False,
    ) -> anndata.AnnData:
        """
        Create AnnData object from pandas DataFrame.

        Args:
            df: Expression matrix DataFrame
            obs_metadata: Optional observation metadata
            var_metadata: Optional variable metadata
            transpose: Whether to transpose the matrix (genes as rows)

        Returns:
            anndata.AnnData: Created AnnData object
        """
        try:
            # Transpose if needed (common for genomics data where genes are rows)
            if transpose:
                transposed = df.T
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if (
                    transposed.shape[1]
                    and len(numeric_cols)
                    and transposed.select_dtypes(include=[np.number]).shape[1] == 0
                ):
                    # Text values in some columns made every transposed column
                    # non-numeric, so the filter below would drop the matrix.
                    text_cols = [c for c in df.columns if c not in set(numeric_cols)]
                    shown = ", ".join(str(c) for c in text_cols[:5])
                    raise ValueError(
                        f"{len(text_cols)} text column(s) ({shown}) sit beside "
                        f"{len(numeric_cols)} numeric columns. This loader reads "
                        "such a table as genes x samples, and transposing it "
                        "would drop every value. If the rows are cells or "
                        "samples, load the table with pandas and build the "
                        "AnnData with rows as observations and the text "
                        "columns in obs."
                    )
                df = transposed

            # Ensure numeric data
            numeric_df = df.select_dtypes(include=[np.number])
            if numeric_df.shape[1] != df.shape[1]:
                self.logger.warning(
                    f"Dropping {df.shape[1] - numeric_df.shape[1]} non-numeric columns"
                )
                df = numeric_df

            # Convert to numpy array
            X = df.values.astype(np.float32)

            # Check if data is sparse and convert if appropriate
            # (sparse if >80% zeros and reasonably large)
            if X.size > 10000:  # Only check for large matrices
                nonzero = np.count_nonzero(X)
                sparsity = 1.0 - (nonzero / X.size)
                if sparsity > 0.8:
                    from scipy.sparse import csr_matrix

                    X = csr_matrix(X)
                    self.logger.info(
                        f"Converted to sparse matrix (sparsity: {sparsity:.2%})"
                    )

            # Create basic AnnData object
            adata = anndata.AnnData(
                X=X,
                obs=(
                    obs_metadata
                    if obs_metadata is not None
                    else pd.DataFrame(index=df.index)
                ),
                var=(
                    var_metadata
                    if var_metadata is not None
                    else pd.DataFrame(index=df.columns)
                ),
            )

            # Enforce unique variable names at data ingestion (industry standard)
            # Handles duplicate gene names from real-world datasets
            adata.var_names_make_unique()

            self.logger.info(
                f"Created AnnData: {adata.n_obs} obs × {adata.n_vars} vars"
            )
            return adata

        except Exception as e:
            raise ValueError(f"Failed to create AnnData from DataFrame: {e}") from e

    def _ensure_numeric_matrix(self, adata: anndata.AnnData) -> anndata.AnnData:
        """
        Ensure the expression matrix contains only numeric values.

        Args:
            adata: AnnData object to process

        Returns:
            anndata.AnnData: AnnData with numeric matrix
        """
        try:
            # Convert to float32 if needed
            if not np.issubdtype(adata.X.dtype, np.floating):
                adata.X = adata.X.astype(np.float32)

            # Count NaN values but do NOT coerce to zero.
            # In proteomics/metabolomics, NaN = below detection limit (MNAR).
            # Replacing NaN with 0 corrupts downstream DE and imputation.
            # Domain adapters handle NaN via appropriate imputation strategies.
            try:
                if hasattr(adata.X, "toarray"):
                    # Sparse matrix — NaN in sparse is unusual but check anyway
                    nan_count = (
                        np.isnan(adata.X.data).sum() if hasattr(adata.X, "data") else 0
                    )
                else:
                    nan_count = int(np.isnan(adata.X).sum())
                if nan_count > 0:
                    total = adata.X.shape[0] * adata.X.shape[1]
                    pct = nan_count / total * 100
                    self.logger.info(
                        f"Matrix contains {nan_count} NaN values ({pct:.1f}%). "
                        f"NaN preserved for domain-specific imputation."
                    )
                    adata.uns["nan_count"] = nan_count
                    adata.uns["nan_percentage"] = round(pct, 2)
            except (TypeError, ValueError):
                pass  # Non-numeric edge case, skip NaN check

            return adata
        except Exception as e:
            raise ValueError(f"Failed to ensure numeric matrix: {e}") from e

    # Noun for dropped variables in the missing-value log; subclasses override
    _missing_feature_label = "variables"

    def _handle_missing_values(self, adata: anndata.AnnData) -> anndata.AnnData:
        """Apply ``self.handle_missing_values``: keep, fill_zero or drop."""
        if self.handle_missing_values == "fill_zero":
            if hasattr(adata.X, "toarray"):
                adata.X.data = np.nan_to_num(adata.X.data, nan=0.0)
            else:
                adata.X = np.nan_to_num(adata.X, nan=0.0)
        elif self.handle_missing_values == "drop":
            adata = self._drop_high_missing_features(adata)
        return adata

    def _drop_high_missing_features(
        self,
        adata: anndata.AnnData,
        max_missing_obs: float = 0.8,
        max_missing_vars: float = 0.9,
    ) -> anndata.AnnData:
        """Drop observations and variables with high missing value rates."""
        if hasattr(adata.X, "toarray"):
            missing = adata.X.copy()
            missing.data = np.isnan(missing.data)
        else:
            missing = np.isnan(adata.X)

        original_shape = adata.shape

        # Calculate missing rates
        obs_missing_rate = np.asarray(missing.sum(axis=1)).flatten() / adata.n_vars
        vars_missing_rate = np.asarray(missing.sum(axis=0)).flatten() / adata.n_obs

        # Filter observations
        obs_keep = obs_missing_rate <= max_missing_obs
        if obs_keep.sum() < adata.n_obs:
            adata = adata[obs_keep, :].copy()
            self.logger.info(
                f"Removed {(~obs_keep).sum()} observations with >{max_missing_obs * 100}% missing values"
            )

        # Filter variables
        vars_keep = vars_missing_rate <= max_missing_vars
        if vars_keep.sum() < adata.n_vars:
            adata = adata[:, vars_keep].copy()
            self.logger.info(
                f"Removed {(~vars_keep).sum()} {self._missing_feature_label} with >{max_missing_vars * 100}% missing values"
            )

        self.logger.info(f"Shape after filtering: {adata.shape} (was {original_shape})")

        return adata

    def _add_basic_metadata(
        self, adata: anndata.AnnData, source_path: Optional[Union[str, Path]] = None
    ) -> anndata.AnnData:
        """
        Add basic metadata to AnnData object.

        Args:
            adata: AnnData object to annotate
            source_path: Optional path to source file

        Returns:
            anndata.AnnData: AnnData with basic metadata
        """
        # Add basic observation metadata if missing.
        # Use domain-neutral names — subclasses can add domain-specific aliases
        # (e.g., transcriptomics adds "n_genes", proteomics adds "n_proteins").
        if (
            "n_features_detected" not in adata.obs.columns
            and "n_genes" not in adata.obs.columns
        ):
            try:
                from scipy.sparse import issparse

                if issparse(adata.X):
                    # Sparse: getnnz is O(nnz), avoids full boolean matrix
                    adata.obs["n_features_detected"] = np.array(adata.X.getnnz(axis=1))
                else:
                    adata.obs["n_features_detected"] = np.array(
                        (adata.X > 0).sum(axis=1)
                    ).flatten()
            except (TypeError, ValueError, ImportError):
                pass

        if "total_counts" not in adata.obs.columns:
            try:
                adata.obs["total_counts"] = np.array(adata.X.sum(axis=1)).flatten()
            except (TypeError, ValueError):
                pass

        # Add basic variable metadata if missing
        if (
            "n_samples_detected" not in adata.var.columns
            and "n_cells" not in adata.var.columns
        ):
            try:
                from scipy.sparse import issparse

                if issparse(adata.X):
                    adata.var["n_samples_detected"] = np.array(adata.X.getnnz(axis=0))
                else:
                    adata.var["n_samples_detected"] = np.array(
                        (adata.X > 0).sum(axis=0)
                    ).flatten()
            except (TypeError, ValueError, ImportError):
                pass

        if "mean_counts" not in adata.var.columns:
            try:
                adata.var["mean_counts"] = np.array(adata.X.mean(axis=0)).flatten()
            except (TypeError, ValueError):
                pass

        # Add source information to uns
        if source_path:
            adata.uns["source_file"] = str(source_path)

        return adata

    def _validate_basic_structure(self, adata: anndata.AnnData) -> ValidationResult:
        """
        Perform basic structural validation of AnnData object.

        Args:
            adata: AnnData object to validate

        Returns:
            ValidationResult: Basic validation results
        """
        result = ValidationResult()

        # Check for completely empty dataset
        if adata.n_obs == 0 and adata.n_vars == 0:
            result.add_error("Dataset is empty (0 observations and 0 variables)")
            return result  # No need to check further

        # Check basic structure
        if adata.n_obs == 0:
            result.add_error("No observations in dataset")
        if adata.n_vars == 0:
            result.add_error("No variables in dataset")

        # Check matrix dimensions
        if hasattr(adata.X, "shape"):
            if adata.X.shape != (adata.n_obs, adata.n_vars):
                result.add_error(
                    f"Matrix shape {adata.X.shape} doesn't match obs/var dimensions ({adata.n_obs}, {adata.n_vars})"
                )

        # Check for completely empty observations or variables
        if hasattr(adata.X, "sum"):
            obs_sums = np.array(adata.X.sum(axis=1)).flatten()
            var_sums = np.array(adata.X.sum(axis=0)).flatten()

            empty_obs = (obs_sums == 0).sum()
            empty_vars = (var_sums == 0).sum()

            if empty_obs > 0:
                result.add_warning(f"{empty_obs} observations have zero total counts")
            if empty_vars > 0:
                result.add_warning(f"{empty_vars} variables have zero total counts")

        return result

    def get_modality_name(self) -> str:
        """
        Get the name of this modality.

        Returns:
            str: Modality name ('generic' for BaseAdapter)
        """
        # Check for config override
        if hasattr(self, "_modality_name_override") and self._modality_name_override:
            return self._modality_name_override

        # Override to return 'generic' instead of 'base' for BaseAdapter
        if self.__class__.__name__ == "BaseAdapter":
            return "generic"
        return super().get_modality_name()

    def get_supported_formats(self) -> List[str]:
        """
        Get list of supported input formats.

        Returns:
            List[str]: List of supported file extensions
        """
        return ["csv", "tsv", "xlsx", "h5ad", "parquet"]

    def preprocess_data(self, adata: anndata.AnnData, **kwargs) -> anndata.AnnData:
        """
        Apply basic preprocessing steps.

        Args:
            adata: Input AnnData object
            **kwargs: Preprocessing parameters

        Returns:
            anndata.AnnData: Preprocessed data object
        """
        # Ensure numeric matrix
        adata = self._ensure_numeric_matrix(adata)

        # Add basic metadata
        adata = self._add_basic_metadata(adata)

        return adata

    def get_quality_metrics(self, adata: anndata.AnnData) -> Dict[str, Any]:
        """
        Calculate basic quality metrics.

        Args:
            adata: AnnData object to analyze

        Returns:
            Dict[str, Any]: Quality metrics dictionary
        """
        metrics = super().get_quality_metrics(adata)

        # Add modality-agnostic metrics
        if hasattr(adata.X, "sum"):
            obs_sums = np.array(adata.X.sum(axis=1)).flatten()
            var_sums = np.array(adata.X.sum(axis=0)).flatten()

            metrics.update(
                {
                    "total_counts": float(adata.X.sum()),
                    "mean_counts_per_obs": float(obs_sums.mean()),
                    "mean_counts_per_var": float(var_sums.mean()),
                    "zero_obs": int((obs_sums == 0).sum()),
                    "zero_vars": int((var_sums == 0).sum()),
                    "density": (
                        float(adata.X.nnz / (adata.X.shape[0] * adata.X.shape[1]))
                        if hasattr(adata.X, "nnz")  # Sparse matrix - O(1) operation
                        else (
                            float(np.count_nonzero(adata.X) / adata.X.size)
                            if hasattr(adata.X, "size")
                            else 0.0
                        )
                    ),
                }
            )

        return metrics

    def detect_data_type(self, adata: anndata.AnnData) -> str:
        """
        Attempt to detect the type of biological data.

        Args:
            adata: AnnData object to analyze

        Returns:
            str: Detected data type hint
        """
        try:
            from lobster.core.omics_registry import DataTypeDetector

            results = DataTypeDetector().detect_from_data(adata)
            if results and results[0][1] > 0.01:
                return f"likely_{results[0][0]}"
            return "unknown"
        except ImportError:
            # Fallback: basic feature count heuristic
            if adata.n_vars > 10000:
                return "likely_genomics"
            elif adata.n_vars < 1000:
                return "likely_proteomics"
            else:
                return "unknown"

    def _log_operation(self, operation: str, **kwargs) -> None:
        """
        Log an adapter operation for debugging.

        Args:
            operation: Operation name
            **kwargs: Additional operation details
        """
        details = ", ".join(f"{k}={v}" for k, v in kwargs.items())
        self.logger.debug(f"{self.name} {operation}: {details}")

    # Backward compatibility aliases for old method names
    def _load_csv_file(
        self, path: Union[str, Path], index_col: int = 0, **kwargs
    ) -> pd.DataFrame:
        """Legacy alias for _load_csv_data (for backward compatibility)."""
        safe_kwargs = {
            k: v for k, v in kwargs.items() if k not in self._LOBSTER_INTERNAL_KWARGS
        }
        return pd.read_csv(path, index_col=index_col, **safe_kwargs)

    def _load_excel_file(
        self, path: Union[str, Path], index_col: int = 0, **kwargs
    ) -> pd.DataFrame:
        """Legacy alias for _load_excel_data (for backward compatibility)."""
        safe_kwargs = {
            k: v for k, v in kwargs.items() if k not in self._LOBSTER_INTERNAL_KWARGS
        }
        return pd.read_excel(path, index_col=index_col, **safe_kwargs)

    def _load_h5ad_file(self, path: Union[str, Path]) -> anndata.AnnData:
        """Legacy alias for _load_h5ad_data (for backward compatibility)."""
        return self._load_h5ad_data(path)

    def _load_file(
        self, path: Union[str, Path], **kwargs
    ) -> Union[pd.DataFrame, anndata.AnnData]:
        """
        Load file with automatic format detection (legacy method).

        Args:
            path: Path to file

        Returns:
            Union[pd.DataFrame, anndata.AnnData]: Loaded data

        Raises:
            ValueError: If format is not supported
        """
        path = Path(path)
        format_type = self.detect_format(path)

        if format_type == "h5ad":
            return self._load_h5ad_data(path)
        elif format_type in ["csv", "tsv", "txt"]:
            return self._load_csv_data(path, **kwargs)
        elif format_type in ["xlsx", "xls", "excel"]:
            return self._load_excel_data(path, **kwargs)
        elif format_type == "parquet":
            return self._load_parquet_data(path, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {format_type}")

    def _convert_dataframe_to_anndata(
        self, df: pd.DataFrame, **kwargs
    ) -> anndata.AnnData:
        """Legacy alias for _create_anndata_from_dataframe (for backward compatibility)."""
        return self._create_anndata_from_dataframe(df, **kwargs)

    def from_source(
        self, source: Union[str, Path, pd.DataFrame, anndata.AnnData], **kwargs
    ) -> anndata.AnnData:
        """
        Convert source data to AnnData (generic implementation).

        This is a generic implementation that handles common data loading scenarios.
        Subclasses should override this with modality-specific logic for more
        sophisticated preprocessing and validation.

        Args:
            source: Data source (file path, DataFrame, or AnnData)
            **kwargs: Additional parameters:
                - transpose: Whether to transpose matrix (default: False)
                - index_col: Column to use as row index (default: 0)
                - obs_metadata: Additional observation metadata
                - var_metadata: Additional variable metadata

        Returns:
            anndata.AnnData: Loaded and preprocessed data

        Raises:
            TypeError: If source type is not supported
            FileNotFoundError: If source file doesn't exist
            ValueError: If file format is not supported
        """
        self._log_operation("loading", source=str(source))

        try:
            # Handle AnnData passthrough (return as-is without modification for BaseAdapter)
            if isinstance(source, anndata.AnnData):
                # For BaseAdapter, pass through without preprocessing
                # Subclasses can override to add preprocessing
                return source

            # Handle DataFrame
            elif isinstance(source, pd.DataFrame):
                adata = self._create_anndata_from_dataframe(
                    source,
                    transpose=kwargs.get("transpose", False),
                    obs_metadata=kwargs.get("obs_metadata"),
                    var_metadata=kwargs.get("var_metadata"),
                )

            # Handle file path
            elif isinstance(source, (str, Path)):
                path = Path(source)

                # Check file existence, but allow FileNotFoundError to be raised by
                # the actual load functions for better test mocking compatibility
                format_type = self.detect_format(path)

                if format_type == "h5ad":
                    adata = self._load_h5ad_data(path)
                elif format_type in ["csv", "tsv", "txt"]:
                    df = self._load_csv_data(path, index_col=kwargs.get("index_col", 0))
                    adata = self._create_anndata_from_dataframe(df, **kwargs)
                elif format_type in ["xlsx", "xls", "excel"]:
                    df = self._load_excel_data(
                        path, index_col=kwargs.get("index_col", 0)
                    )
                    adata = self._create_anndata_from_dataframe(df, **kwargs)
                elif format_type == "parquet":
                    df = self._load_parquet_data(path)
                    adata = self._create_anndata_from_dataframe(df, **kwargs)
                else:
                    raise ValueError(f"Unsupported file format: {format_type}")

            else:
                raise ValueError(f"Unsupported data source type: {type(source)}")

            # Apply base preprocessing
            adata = self.preprocess_data(adata, **kwargs)

            # Add basic metadata
            adata = self._add_basic_metadata(
                adata, source if isinstance(source, (str, Path)) else None
            )

            self.logger.info(
                f"Loaded data: {adata.n_obs} observations × {adata.n_vars} variables"
            )
            return adata

        except (HdfReadRefusal, InferenceRefused, ManagedPathError):
            raise
        except Exception as e:
            self.logger.error(f"Failed to load data from {source}: {e}")
            raise

    def validate(
        self, adata: anndata.AnnData, strict: bool = False
    ) -> ValidationResult:
        """
        Validate AnnData with basic structural checks (generic implementation).

        This is a generic implementation that performs basic structural validation.
        Subclasses should override this with modality-specific validation logic
        including schema compliance and quality thresholds.

        Args:
            adata: AnnData object to validate
            strict: If True, treat warnings as errors

        Returns:
            ValidationResult: Validation results with errors/warnings
        """
        return self._validate_basic_structure(adata)

    def get_schema(self) -> Dict[str, Any]:
        """
        Return empty schema for generic adapter (generic implementation).

        This is a generic implementation that returns an empty schema structure.
        Subclasses should override this with modality-specific schema definitions.

        Returns:
            Dict[str, Any]: Schema definition with empty requirements
        """
        return {
            "required_obs": [],
            "required_var": [],
            "optional_obs": [],
            "optional_var": [],
            "layers": [],
            "obsm": [],
            "uns": [],
        }
