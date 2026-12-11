"""Metabolomics feature tables load through the registered adapters.

Two layouts are common: one row per sample with a group column beside the
metabolites, and one row per metabolite with m/z, retention time and name
columns beside the samples. Both must load with the samples as observations.
"""

import numpy as np
import pandas as pd
import pytest

from lobster.core.adapters.factory import builtin_adapter_factories
from lobster.core.adapters.metabolomics_adapter import MetabolomicsAdapter
from lobster.core.runtime.data_manager import DataManagerV2

SAMPLES = [f"S{i}" for i in range(1, 7)]
ADAPTERS = ("metabolomics_lc_ms", "metabolomics_gc_ms", "metabolomics_nmr")


def _samples_by_features(path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.lognormal(10, 0.2, (6, 4)),
        index=pd.Index(SAMPLES, name="sample_id"),
        columns=["Aspartate", "Cortisol", "Glucose", "Lactate"],
    )
    df.insert(0, "group", ["ctrl"] * 3 + ["case"] * 3)
    df.to_csv(path)
    return df


def _features_by_samples(path):
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        rng.lognormal(10, 0.2, (5, 6)),
        index=pd.Index([f"F{i}" for i in range(1, 6)], name="feature_id"),
        columns=SAMPLES,
    )
    df.insert(0, "mz", [180.06, 90.05, 132.03, 147.05, 760.58])
    df.insert(1, "rt", [1.2, 0.9, 2.4, 3.1, 11.8])
    df.insert(2, "name", ["Glucose", "Lactate", "Aspartate", "Glutamate", "PC 34:1"])
    df.insert(3, "lipid_class", ["", "", "", "", "PC"])
    df.to_csv(path)
    return df


def test_the_three_metabolomics_adapters_are_registered(tmp_path):
    assert set(ADAPTERS) <= set(builtin_adapter_factories())
    dm = DataManagerV2(workspace_path=tmp_path)
    assert set(ADAPTERS) <= set(dm.adapters)


def test_samples_by_features_with_a_group_column_loads(tmp_path):
    path = tmp_path / "samples.csv"
    table = _samples_by_features(path)
    dm = DataManagerV2(workspace_path=tmp_path)

    adata = dm.load_modality("metab", path, adapter="metabolomics_lc_ms")

    assert list(adata.obs_names) == SAMPLES
    assert list(adata.obs["group"]) == ["ctrl"] * 3 + ["case"] * 3
    # "rt" inside "Aspartate" and "Cortisol" does not make them metadata
    assert list(adata.var_names) == ["Aspartate", "Cortisol", "Glucose", "Lactate"]
    np.testing.assert_allclose(
        np.asarray(adata.X), table.drop(columns="group").to_numpy(), rtol=1e-6
    )


def test_features_by_samples_loads_with_samples_as_observations(tmp_path):
    path = tmp_path / "features.csv"
    table = _features_by_samples(path)
    dm = DataManagerV2(workspace_path=tmp_path)

    adata = dm.load_modality("metab", path, adapter="metabolomics_lc_ms")

    assert list(adata.obs_names) == SAMPLES
    assert list(adata.var_names) == [f"F{i}" for i in range(1, 6)]
    assert list(adata.var["mz"]) == [180.06, 90.05, 132.03, 147.05, 760.58]
    assert list(adata.var["retention_time"]) == [1.2, 0.9, 2.4, 3.1, 11.8]
    assert adata.var["metabolite_name"].iloc[0] == "Glucose"
    assert "lipid_class" in adata.var.columns
    np.testing.assert_allclose(
        np.asarray(adata.X), table[SAMPLES].to_numpy().T, rtol=1e-6
    )


def test_metadata_columns_are_renamed_by_exact_name_only():
    adapter = MetabolomicsAdapter()
    renamed = adapter._standardize_metabolomics_metadata(
        pd.DataFrame(columns=["lipid_class", "mz", "name", "hmdb"])
    )
    assert list(renamed.columns) == ["lipid_class", "mz", "metabolite_name", "hmdb_id"]


def test_a_dataframe_source_loads():
    df = pd.DataFrame(
        np.random.default_rng(0).lognormal(10, 0.2, (4, 3)),
        index=["S1", "S2", "S3", "S4"],
        columns=["Glucose", "Lactate", "Alanine"],
    )
    adata = MetabolomicsAdapter().from_source(df)
    assert list(adata.obs_names) == ["S1", "S2", "S3", "S4"]
    assert "source_file" not in adata.uns


@pytest.mark.parametrize("orientation", ["samples_by_features", "features_by_samples"])
def test_an_explicit_orientation_wins(tmp_path, orientation):
    path = tmp_path / "plain.csv"
    df = pd.DataFrame(
        np.arange(1, 13, dtype=float).reshape(3, 4),
        index=["A", "B", "C"],
        columns=["W", "X", "Y", "Z"],
    )
    df.to_csv(path)
    adata = MetabolomicsAdapter().from_source(path, orientation=orientation)
    expected = ["A", "B", "C"] if orientation == "samples_by_features" else list("WXYZ")
    assert list(adata.obs_names) == expected
