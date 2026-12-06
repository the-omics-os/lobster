"""
Shared base for feature-table adapters (metabolomics, proteomics).

Intensity tables of samples x features where NaN means "not detected". The
missing-value strategies live here, not in BaseAdapter, because the other
adapters have no ``handle_missing_values`` setting.
"""

import anndata
import numpy as np

from lobster.core.adapters.base import BaseAdapter


class _FeatureTableAdapter(BaseAdapter):
    """Missing-value handling shared by the metabolomics and proteomics adapters."""

    # Noun for dropped variables in the missing-value log
    _missing_feature_label = "features"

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
