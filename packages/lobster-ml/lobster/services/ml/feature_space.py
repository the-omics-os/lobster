"""The feature matrix an ML service models on, and the names of its columns.

One implementation for every service that can be pointed at an alternative feature
space (for example integrated factors from MOFA): ``adata.obsm[feature_space_key]``
when a key is given, ``adata.X`` otherwise, densified when it is sparse.
"""

from typing import List, Optional, Tuple

import numpy as np
from anndata import AnnData
from scipy.sparse import issparse

from lobster.services.ml.sparse_utils import check_sparse_conversion_safe
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


def extract_feature_matrix(
    adata: AnnData,
    feature_space_key: Optional[str] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract feature matrix from AnnData, validating feature_space_key.

    Args:
        adata: AnnData object
        feature_space_key: If provided, use adata.obsm[feature_space_key]
                          instead of adata.X as feature matrix.
                          Example: 'X_mofa' for integrated factors.

    Returns:
        Tuple of (feature_matrix, feature_names)

    Raises:
        KeyError: If feature_space_key not found in adata.obsm
        ValueError: If feature space shape doesn't match samples
    """
    if feature_space_key is not None:
        if feature_space_key not in adata.obsm:
            available_keys = list(adata.obsm.keys())
            raise KeyError(
                f"Feature space key '{feature_space_key}' not found in adata.obsm. "
                f"Available keys: {available_keys}. "
                f"If using integrated factors, ensure integration was run first."
            )
        X = adata.obsm[feature_space_key]
        feature_names = [f"Factor_{i + 1}" for i in range(X.shape[1])]

        if X.shape[0] != len(adata.obs):
            raise ValueError(
                f"Feature space '{feature_space_key}' has {X.shape[0]} samples "
                f"but adata has {len(adata.obs)}. Shape mismatch detected."
            )
    else:
        X = adata.X
        # Check sparse conversion safety using centralized utility (Phase 10)
        if issparse(X):
            check_sparse_conversion_safe(X, overhead_multiplier=1.5)
            logger.info(f"Densifying sparse matrix: {X.shape[0]:,} x {X.shape[1]:,}")
            X = X.toarray()
        elif hasattr(X, "toarray"):
            X = X.toarray()
        feature_names = adata.var_names.tolist()

    return X, feature_names
