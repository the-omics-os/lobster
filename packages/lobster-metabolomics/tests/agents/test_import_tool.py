"""The import tool loads a feature table of either layout as a study modality."""

import numpy as np
import pandas as pd
import pytest

FEATURES = ["Glucose", "Cortisol", "Alanine", "Citrate", "Lactate", "Aspartate"]


def _samples_by_features(tmp_path, **extra):
    """Rows are samples; one text column names the group."""
    rng = np.random.default_rng(0)
    samples = [f"S{i}" for i in range(6)]
    table = pd.DataFrame(
        np.log2(rng.lognormal(8, 0.2, (6, 6))), index=samples, columns=FEATURES
    )
    table["group"] = ["ctrl"] * 3 + ["case"] * 3
    for key, value in extra.items():
        table[key] = value
    path = tmp_path / "study.csv"
    table.to_csv(path)
    return path


def _features_by_samples(tmp_path, nmr=False):
    """Rows are features; m/z, retention time and name columns mark them."""
    rng = np.random.default_rng(1)
    samples = [f"S{i}" for i in range(6)]
    var = pd.DataFrame(
        {
            "mz": np.linspace(180.0, 300.0, 5),
            "rt": np.linspace(2.0, 9.0, 5),
            "name": FEATURES[:5],
        },
        index=[f"F{i}" for i in range(5)],
    )
    if nmr:
        var = pd.DataFrame({"ppm": np.linspace(9.5, 0.5, 5)}, index=var.index)
    table = pd.concat(
        [
            var,
            pd.DataFrame(
                np.log2(rng.lognormal(8, 0.2, (5, 6))),
                columns=samples,
                index=var.index,
            ),
        ],
        axis=1,
    )
    path = tmp_path / ("nmr.tsv" if nmr else "features.tsv")
    table.to_csv(path, sep="\t")
    return path


def test_rows_of_samples_load_with_their_group(dm, tools, tmp_path):
    path = _samples_by_features(tmp_path)

    reply = tools["import_metabolomics_data"].invoke({"file_path": str(path)})

    assert not reply.startswith("Tool error"), reply
    adata = dm.get_modality("study")
    assert list(adata.obs_names) == [f"S{i}" for i in range(6)]
    assert list(adata.var_names) == FEATURES
    assert list(adata.obs["group"]) == ["ctrl"] * 3 + ["case"] * 3
    assert "'study'" in reply


def test_rows_of_features_put_the_metadata_in_var(dm, tools, tmp_path):
    path = _features_by_samples(tmp_path)

    reply = tools["import_metabolomics_data"].invoke(
        {"file_path": str(path), "modality_name": "ms1"}
    )

    assert not reply.startswith("Tool error"), reply
    adata = dm.get_modality("ms1")
    assert list(adata.obs_names) == [f"S{i}" for i in range(6)]
    assert adata.n_vars == 5
    assert {"mz", "retention_time", "metabolite_name"} <= set(adata.var.columns)
    assert "Platform: lc_ms" in reply


def test_a_ppm_header_is_read_as_nmr(dm, tools, tmp_path):
    path = _features_by_samples(tmp_path, nmr=True)

    reply = tools["import_metabolomics_data"].invoke({"file_path": str(path)})

    assert not reply.startswith("Tool error"), reply
    assert "Platform: nmr (adapter metabolomics_nmr)" in reply
    assert dm.get_modality("nmr").n_vars == 5


def test_a_sample_sheet_is_joined_onto_obs(dm, tools, tmp_path):
    table = _samples_by_features(tmp_path)
    plain = tmp_path / "plain.csv"
    pd.read_csv(table, index_col=0).drop(columns="group").to_csv(plain)
    sheet = tmp_path / "sheet.csv"
    pd.DataFrame(
        {"batch": ["b1", "b2", "b1"] * 2 + ["b2"]},
        index=[f"S{i}" for i in range(6)] + ["S_extra"],
    ).to_csv(sheet)

    reply = tools["import_metabolomics_data"].invoke(
        {"file_path": str(plain), "sample_metadata_path": "sheet.csv"}
    )

    assert not reply.startswith("Tool error"), reply
    assert list(dm.get_modality("plain").obs["batch"]) == ["b1", "b2", "b1"] * 2
    assert "6 of 6 samples matched" in reply


def test_a_missing_file_is_refused(dm, tools, tmp_path):
    reply = tools["import_metabolomics_data"].invoke(
        {"file_path": str(tmp_path / "absent.csv")}
    )

    assert reply.startswith("Tool error (refused)")
    assert "does not exist" in reply
    assert dm.list_modalities() == []


def test_raw_and_exchange_formats_are_refused(dm, tools, tmp_path):
    path = tmp_path / "run.mzML"
    path.write_text("<mzML/>")

    reply = tools["import_metabolomics_data"].invoke({"file_path": str(path)})

    assert reply.startswith("Tool error (refused)")
    assert "feature table" in reply
    assert dm.list_modalities() == []


def test_an_undecidable_table_names_the_orientation_argument(dm, tools, tmp_path):
    """Feature columns and sample columns together: the adapter refuses."""
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.normal(0, 1, (4, 3)), columns=["A", "B", "C"])
    table["mz"] = [100.0, 200.0, 300.0, 400.0]
    table["group"] = ["a", "b"] * 2
    path = tmp_path / "both.csv"
    table.to_csv(path)

    reply = tools["import_metabolomics_data"].invoke({"file_path": str(path)})

    assert reply.startswith("Tool error (refused)")
    assert "orientation='samples_by_features'" in reply
    assert dm.list_modalities() == []


def test_a_taken_name_is_refused(dm, tools, tmp_path):
    path = _samples_by_features(tmp_path)
    tools["import_metabolomics_data"].invoke({"file_path": str(path)})

    reply = tools["import_metabolomics_data"].invoke({"file_path": str(path)})

    assert reply.startswith("Tool error (refused)")
    assert "already loaded" in reply


@pytest.mark.parametrize(
    "argument, value",
    [("orientation", "sideways"), ("platform", "capillary")],
)
def test_an_unknown_choice_is_refused(dm, tools, tmp_path, argument, value):
    path = _samples_by_features(tmp_path)

    reply = tools["import_metabolomics_data"].invoke(
        {"file_path": str(path), argument: value}
    )

    assert reply.startswith("Tool error (refused)")
    assert dm.list_modalities() == []
