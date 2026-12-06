"""Normalization and batch correction use the form that fits the input space.

A sample or batch that reads every protein k times as high is a factor on linear
intensities and a shift of log2(k) on log values: the correction is a ratio in
the first space and a difference in the second. Methods that only make sense on
linear intensities refuse log values, as does a second log transform.
"""

import anndata as ad
import numpy as np
import pytest

from lobster.services.quality.proteomics_preprocessing_service import (
    ProteomicsPreprocessingError,
    ProteomicsPreprocessingService,
)

RNG = np.random.default_rng(7)


def _adata(X, **uns):
    adata = ad.AnnData(X=np.asarray(X, dtype=float))
    adata.uns.update(uns)
    return adata


SERVICE = ProteomicsPreprocessingService()


def _scaled_samples(log):
    """Four samples of the same proteins; samples 2-4 read 2x, 0.5x and 4x."""
    base = RNG.lognormal(mean=18, sigma=1.5, size=(1, 40))
    factors = np.array([1.0, 2.0, 0.5, 4.0])[:, None]
    X = base * factors * RNG.lognormal(mean=0, sigma=0.05, size=(4, 40))
    return np.log2(X) if log else X


def _median_shift(X):
    sample = np.nanmedian(X, axis=1)
    return sample - np.nanmedian(sample)


def test_median_normalization_of_log_values_subtracts():
    X = _scaled_samples(log=True)
    out, stats, ir = SERVICE.normalize_intensities(
        _adata(X), method="median", log_transform=False
    )
    np.testing.assert_allclose(out.X, X - _median_shift(X)[:, None])
    assert stats["input_space"] == "log"
    assert stats["input_space_source"] == "values"
    assert stats["correction_form"] == "difference"
    assert ir.parameters["space"] == "log"


def test_median_normalization_of_linear_values_divides():
    X = _scaled_samples(log=False)
    out, stats, ir = SERVICE.normalize_intensities(
        _adata(X), method="median", log_transform=False
    )
    sample = np.nanmedian(X, axis=1)
    np.testing.assert_allclose(out.X, X * (np.nanmedian(sample) / sample)[:, None])
    assert stats["input_space"] == "linear"
    assert stats["correction_form"] == "ratio"
    assert ir.parameters["space"] == "linear"


def test_log_transform_of_log_values_is_refused():
    with pytest.raises(ProteomicsPreprocessingError, match="already log2"):
        SERVICE.normalize_intensities(
            _adata(_scaled_samples(log=True)), method="median", log_transform=True
        )


@pytest.mark.parametrize("method", ["total_sum", "vsn"])
def test_linear_only_methods_refuse_log_values(method):
    with pytest.raises(ProteomicsPreprocessingError, match="linear intensities"):
        SERVICE.normalize_intensities(
            _adata(_scaled_samples(log=True)), method=method, log_transform=False
        )


def test_quantile_normalization_takes_either_space():
    _, stats, _ = SERVICE.normalize_intensities(
        _adata(_scaled_samples(log=True)), method="quantile", log_transform=False
    )
    assert stats["input_space"] == "log"
    assert stats["correction_form"] == "ranks"


def test_an_unknown_space_uses_the_methods_default_and_says_so():
    X = RNG.lognormal(mean=0, sigma=0.5, size=(4, 40))
    out, stats, ir = SERVICE.normalize_intensities(
        _adata(X), method="median", log_transform=False
    )
    sample = np.nanmedian(X, axis=1)
    np.testing.assert_allclose(out.X, X * (np.nanmedian(sample) / sample)[:, None])
    assert stats["input_space"] == "unknown"
    assert stats["space_used"] == "linear"
    assert ir.parameters["space"] == "linear"


def test_a_declared_space_overrides_the_values():
    X = _scaled_samples(log=True)
    out, stats, _ = SERVICE.normalize_intensities(
        _adata(X), method="median", log_transform=False, space="linear"
    )
    sample = np.nanmedian(X, axis=1)
    np.testing.assert_allclose(out.X, X * (np.nanmedian(sample) / sample)[:, None])
    assert stats["input_space_source"] == "argument"


def test_a_space_other_than_log_or_linear_is_refused():
    with pytest.raises(ProteomicsPreprocessingError, match="space"):
        SERVICE.normalize_intensities(
            _adata(_scaled_samples(log=True)), method="median", space="log2"
        )


def _batches(log):
    """Two batches of the same samples; batch b reads every protein 3x as high."""
    base = RNG.lognormal(mean=18, sigma=1, size=(1, 30))
    X = np.repeat(base, 8, axis=0) * RNG.lognormal(mean=0, sigma=0.05, size=(8, 30))
    X[4:] *= 3.0
    adata = _adata(np.log2(X) if log else X)
    adata.obs["batch"] = ["a"] * 4 + ["b"] * 4
    return adata


def _in_batch(adata, name):
    return (adata.obs["batch"] == name).to_numpy()


def test_median_centering_of_linear_values_divides():
    adata = _batches(log=False)
    X = adata.X.copy()
    out, stats, ir = SERVICE.correct_batch_effects(
        adata, batch_key="batch", method="median_centering"
    )
    overall = np.nanmedian(X, axis=0)
    for name in ("a", "b"):
        rows = _in_batch(adata, name)
        expected = X[rows] * (overall / np.nanmedian(X[rows], axis=0))
        np.testing.assert_allclose(out.X[rows], expected)
    assert stats["input_space"] == "linear"
    assert stats["correction_form"] == "ratio"
    assert ir.parameters["space"] == "linear"


def test_median_centering_of_log_values_subtracts():
    adata = _batches(log=True)
    X = adata.X.copy()
    out, stats, ir = SERVICE.correct_batch_effects(
        adata, batch_key="batch", method="median_centering"
    )
    overall = np.nanmedian(X, axis=0)
    for name in ("a", "b"):
        rows = _in_batch(adata, name)
        expected = X[rows] + (overall - np.nanmedian(X[rows], axis=0))
        np.testing.assert_allclose(out.X[rows], expected)
    assert stats["correction_form"] == "difference"
    assert ir.parameters["space"] == "log"


def test_reference_correction_of_linear_values_divides():
    adata = _batches(log=False)
    X = adata.X.copy()
    out, stats, _ = SERVICE.correct_batch_effects(
        adata, batch_key="batch", method="reference_based", reference_batch="a"
    )
    rows = _in_batch(adata, "b")
    reference = np.nanmedian(X[_in_batch(adata, "a")], axis=0)
    expected = X[rows] * (reference / np.nanmedian(X[rows], axis=0))
    np.testing.assert_allclose(out.X[rows], expected)
    assert stats["correction_form"] == "ratio"


def test_batch_correction_of_an_unknown_space_assumes_log():
    adata = _batches(log=True)
    adata.X = adata.X - 24.0  # median near 3, under a quarter negative: unknown
    X = adata.X.copy()
    out, stats, ir = SERVICE.correct_batch_effects(
        adata, batch_key="batch", method="median_centering"
    )
    rows = _in_batch(adata, "b")
    expected = X[rows] + (np.nanmedian(X, axis=0) - np.nanmedian(X[rows], axis=0))
    np.testing.assert_allclose(out.X[rows], expected)
    assert stats["input_space"] == "unknown"
    assert stats["space_used"] == "log"
    assert ir.parameters["space"] == "log"


SITES = ["EGFR_Y1068", "EGFR_S1070", "AKT1_S473"]
PROTEINS = ["EGFR", "TP53", "AKT1"]


def _ptm_pair(ptm_log, protein_log):
    protein = RNG.lognormal(mean=20, sigma=1, size=(5, 3))
    ptm = protein[:, [0, 0, 2]] * RNG.lognormal(mean=-3, sigma=0.3, size=(5, 3))
    ptm_adata = _adata(np.log2(ptm) if ptm_log else ptm)
    ptm_adata.var_names = SITES
    protein_adata = _adata(np.log2(protein) if protein_log else protein)
    protein_adata.var_names = PROTEINS
    return ptm_adata, protein_adata, ptm, protein


def test_ptm_ratio_of_linear_values_divides():
    ptm_adata, protein_adata, ptm, protein = _ptm_pair(False, False)
    out, stats, ir = SERVICE.normalize_ptm_to_protein(ptm_adata, protein_adata)
    np.testing.assert_allclose(out.X, ptm / protein[:, [0, 0, 2]])
    assert stats["input_space"] == "linear"
    assert stats["correction_form"] == "ratio"
    assert ir.parameters["space"] == "linear"


def test_ptm_ratio_of_log_values_subtracts():
    ptm_adata, protein_adata, ptm, protein = _ptm_pair(True, True)
    out, stats, ir = SERVICE.normalize_ptm_to_protein(ptm_adata, protein_adata)
    np.testing.assert_allclose(out.X, np.log2(ptm) - np.log2(protein[:, [0, 0, 2]]))
    assert stats["correction_form"] == "difference"
    assert ir.parameters["space"] == "log"


def test_ptm_and_protein_values_in_different_spaces_are_refused():
    ptm_adata, protein_adata, _, _ = _ptm_pair(True, False)
    with pytest.raises(ProteomicsPreprocessingError, match="same space"):
        SERVICE.normalize_ptm_to_protein(ptm_adata, protein_adata)


def test_a_declared_space_applies_to_both_ptm_matrices():
    ptm_adata, protein_adata, ptm, protein = _ptm_pair(False, False)
    out, stats, _ = SERVICE.normalize_ptm_to_protein(
        ptm_adata, protein_adata, space="log"
    )
    np.testing.assert_allclose(out.X, ptm - protein[:, [0, 0, 2]])
    assert stats["input_space_source"] == "argument"
