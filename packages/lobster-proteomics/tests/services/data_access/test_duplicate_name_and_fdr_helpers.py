"""The shared helpers must reproduce the copies they replaced.

Cluster A de-duplicates names, cluster B applies Benjamini-Hochberg, cluster C finishes a
Luminex matrix. Values are pinned here so a later change to a helper is visible.
"""

import anndata
import numpy as np
import pandas as pd
import pytest

from lobster.services.data_access.diann_parser import DIANNParser
from lobster.services.data_access.luminex_parser import LuminexParser
from lobster.services.data_access.proteomics_names import make_unique
from lobster.services.data_access.somascan_parser import SomaScanParser
from lobster.services.data_access.spectronaut_parser import SpectronautParser
from lobster.services.analysis.proteomics_analysis_service import (
    ProteomicsAnalysisService,
)


@pytest.mark.parametrize(
    "dedupe",
    [
        lambda names: SpectronautParser()._make_unique_sample_names(names),
        SomaScanParser._make_unique_index,
        make_unique,
    ],
    ids=["spectronaut", "somascan", "module"],
)
def test_the_scheme_is_bare_first_then_counter(dedupe):
    assert dedupe(["A", "B", "A", "A"]) == ["A", "B", "A_1", "A_2"]


def test_diann_gene_index_uses_the_same_scheme():
    metadata = pd.DataFrame(
        {
            "genes": ["TP53", "TP53", "CD3D"],
            "protein_group": ["P1", "P2", "P3"],
        }
    )

    assert list(DIANNParser()._create_unique_gene_index(metadata)) == [
        "TP53",
        "TP53_1",
        "CD3D",
    ]


def test_diann_gene_index_leaves_a_unique_index_alone():
    metadata = pd.DataFrame(
        {"genes": ["TP53", "CD3D"], "protein_group": ["P1", "P2"]}
    )

    assert list(DIANNParser()._create_unique_gene_index(metadata)) == [
        "TP53",
        "CD3D",
    ]


def test_fdr_matches_benjamini_hochberg_and_keeps_the_raw_p_values():
    from statsmodels.stats.multitest import fdrcorrection

    results = [{"p_value": p} for p in (0.001, 0.02, 0.04, 0.5)]
    adjusted = ProteomicsAnalysisService._add_fdr(results)

    _, expected = fdrcorrection([0.001, 0.02, 0.04, 0.5])
    assert [r["p_adjusted"] for r in adjusted] == pytest.approx(list(expected))
    assert [r["p_value"] for r in adjusted] == [0.001, 0.02, 0.04, 0.5]


def test_fdr_on_an_empty_result_list_is_a_no_op():
    assert ProteomicsAnalysisService._add_fdr([]) == []


def _long_frame():
    return pd.DataFrame(
        {
            "Sample": ["S1", "S1", "S2", "S2"],
            "Analyte": ["IL6", "TNF", "IL6", "TNF"],
            "MFI": [10.0, np.nan, 30.0, 40.0],
        }
    )


def _wide_frame():
    return pd.DataFrame(
        {
            "Sample": ["S1", "S2"],
            "IL6": [10.0, 30.0],
            "TNF": [np.nan, 40.0],
        }
    )


def test_long_and_wide_luminex_agree_on_values_and_statistics():
    parser = LuminexParser()
    long_adata, long_stats = parser._parse_long_format(
        _long_frame(), "Analyte", "MFI", "Sample"
    )
    wide_adata, wide_stats = parser._parse_wide_format(_wide_frame())

    assert isinstance(long_adata, anndata.AnnData)
    assert list(long_adata.var_names) == list(wide_adata.var_names)
    assert list(long_adata.obs_names) == list(wide_adata.obs_names)
    np.testing.assert_array_equal(
        np.asarray(long_adata.X, dtype=float), np.asarray(wide_adata.X, dtype=float)
    )

    assert long_stats["n_missing"] == wide_stats["n_missing"] == 1
    assert long_stats["missing_rate"] == wide_stats["missing_rate"] == 0.25
    assert long_stats["mfi_range"] == wide_stats["mfi_range"] == (10.0, 40.0)
    assert long_stats["n_samples"] == wide_stats["n_samples"] == 2
    assert long_stats["n_proteins"] == wide_stats["n_proteins"] == 2
    # The two layouts differ only in what they record about the source.
    assert (long_stats["format"], wide_stats["format"]) == ("long", "wide")
    assert (long_stats["mfi_type"], wide_stats["mfi_type"]) == (
        "MFI",
        "auto_detected",
    )
