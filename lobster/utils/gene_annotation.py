"""Backward-compat shim. Use lobster.core.utils.gene_annotation instead."""

import warnings as _w

_w.warn(
    "Import from 'lobster.core.utils.gene_annotation' instead of "
    "'lobster.utils.gene_annotation'. Shim will be removed in v2.0.0.",
    DeprecationWarning,
    stacklevel=2,
)
from lobster.core.utils.gene_annotation import *  # noqa: F401,F403,E402
