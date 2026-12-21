"""A quantification table loads without the optional metadata dict.

Regression for `from_quantification_dataframe(df, "bulk_rnaseq")`: `metadata`
defaults to None, and building the transpose reason called `.get` on it.
"""

from __future__ import annotations

import pandas as pd

from lobster.core.adapters.transcriptomics_adapter import TranscriptomicsAdapter


def test_quantification_dataframe_without_metadata_loads():
    df = pd.DataFrame(
        [[1, 2], [3, 4], [5, 6]],
        index=["gene1", "gene2", "gene3"],
        columns=["sample1", "sample2"],
    )

    adata = TranscriptomicsAdapter(data_type="bulk").from_quantification_dataframe(
        df, "bulk_rnaseq"
    )

    assert adata.shape == (2, 3)
    assert list(adata.obs_names) == ["sample1", "sample2"]
    assert list(adata.var_names) == ["gene1", "gene2", "gene3"]
    assert "quantification_metadata" not in adata.uns
    reason = adata.uns["transpose_info"]["transpose_reason"]
    assert reason == "Quantification format specification (genes × samples)"
