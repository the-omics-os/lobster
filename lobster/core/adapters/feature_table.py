"""
Shared base for feature-table adapters (metabolomics, proteomics).

Intensity tables of samples x features where NaN means "not detected". The
missing-value strategies live here, not in BaseAdapter, because the other
adapters have no ``handle_missing_values`` setting.
"""

from pathlib import Path
from typing import Optional, Union

import anndata
import numpy as np
import pandas as pd

from lobster.core.adapters.base import BaseAdapter
from lobster.core.utils.dtype_guards import is_text_dtype


class _FeatureTableAdapter(BaseAdapter):
    """Missing-value handling shared by the metabolomics and proteomics adapters."""

    # Noun for dropped variables in the missing-value log
    _missing_feature_label = "features"

    # Column-name fragments that mark a metadata column; each adapter sets its own
    _METADATA_PATTERNS: list[str] = []

    def _load_excel_feature_table(
        self, path: Union[str, Path], **kwargs
    ) -> anndata.AnnData:
        """Load an Excel feature table, splitting intensity from metadata."""
        transpose = kwargs.get("transpose", False)
        sheet_name = kwargs.get("sheet_name", 0)

        df = self._load_excel_data(path, sheet_name=sheet_name, index_col=0)

        intensity_df, metadata_df = self._separate_intensity_metadata_columns(df)

        return self._create_anndata_from_dataframe(
            intensity_df, var_metadata=metadata_df, transpose=transpose
        )

    def _separate_intensity_metadata_columns(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Separate intensity data from metadata columns.

        A column is metadata when its name contains one of
        ``self._METADATA_PATTERNS`` or when it is text that is not fully
        numeric-coercible.

        Args:
            df: Input DataFrame

        Returns:
            tuple: (intensity_df, metadata_df)
        """
        metadata_cols = []
        for col in df.columns:
            col_lower = str(col).lower()
            if any(pattern in col_lower for pattern in self._METADATA_PATTERNS):
                metadata_cols.append(col)
            elif is_text_dtype(df[col]) and not self._is_numeric_string_column(df[col]):
                # Non-numeric text columns are likely metadata. Test the dtype
                # semantically via is_text_dtype (object incl. object-with-NaN,
                # StringDtype, and the pandas-3 str dtype); a bare ``== "object"``
                # misses the string dtypes, leaving a text column classified as
                # intensity and silently coerced to all-NaN by pd.to_numeric.
                metadata_cols.append(col)

        intensity_cols = [col for col in df.columns if col not in metadata_cols]

        if not intensity_cols:
            raise ValueError("No intensity columns detected in the data")

        intensity_df = df[intensity_cols].copy()
        metadata_df = df[metadata_cols].copy() if metadata_cols else None

        for col in intensity_cols:
            intensity_df[col] = pd.to_numeric(intensity_df[col], errors="coerce")

        return intensity_df, metadata_df

    def _is_numeric_string_column(self, series: pd.Series) -> bool:
        """Return True only if EVERY non-null value is numeric-coercible.

        Uses ``is_text_dtype`` (object incl. object-with-NaN, StringDtype,
        pandas-3 str) rather than ``dtype == "object"`` so a numeric-encoded
        ``string``/``str`` column is still recognized as intensity data, not
        routed to metadata.

        Policy: the whole non-null column is tested, NOT a leading sample. The
        prior ``.head(10)`` was position-dependent — a text value at row 11
        after ten numeric-looking rows classified the column as intensity, and
        the downstream ``pd.to_numeric(errors="coerce")`` then silently blanked
        that text to NaN (the same silent-corruption class this guard exists to
        stop). Scanning every value removes the positional bias, and the
        fail-safe direction is deliberate: a column with ANY non-numeric token
        is routed to metadata (text preserved, recoverable) rather than treated
        as intensity (where the token is silently lost). A genuine intensity
        column that encodes missingness as a non-numeric STRING marker (e.g.
        "NA", "<LOD") therefore lands in metadata; normalizing such markers to
        real NaN at load time is the correct upstream fix, tracked separately.
        """
        if not is_text_dtype(series):
            return False

        non_null = series.dropna()
        if len(non_null) == 0:
            return False

        try:
            coerced = pd.to_numeric(non_null, errors="raise")
        except (ValueError, TypeError):
            return False
        # An empty string coerces to NaN WITHOUT raising; a column containing one
        # is not fully numeric, so route it to metadata (preserve the token)
        # rather than to intensity where the token would be silently lost.
        return bool(coerced.notna().all())

    def _handle_missing_values(self, adata: anndata.AnnData) -> anndata.AnnData:
        """Apply ``self.handle_missing_values``: keep, fill_zero or drop."""
        if not np.issubdtype(adata.X.dtype, np.floating):
            return adata  # only a float matrix can hold NaN
        if self.handle_missing_values == "fill_zero":
            if hasattr(adata.X, "toarray"):
                adata.X.data = np.nan_to_num(adata.X.data, nan=0.0)
                adata.X.eliminate_zeros()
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
