"""The platform found at import holds through processing.

Imputation fills the gaps and filtering drops proteins, and both are clues the
detector reads, so a later guess on processed data can name the other platform.
"""

import numpy as np
import pandas as pd


def _ms_csv(dm):
    """A generic MS-like matrix: 1,500 proteins, 40 % missing, raw intensities."""
    rng = np.random.default_rng(0)
    X = rng.uniform(1e5, 1e7, (12, 1500))
    X[rng.random(X.shape) < 0.4] = np.nan
    df = pd.DataFrame(
        X,
        index=[f"S{i}" for i in range(12)],
        columns=[f"P{i:05d}" for i in range(1500)],
    )
    df.to_csv(dm.workspace_path / "ms_matrix.csv")


def test_mass_spec_platform_survives_imputation(agent_tools):
    dm, call = agent_tools("proteomics", _ms_csv)
    text, status = call(
        "import_proteomics_data",
        file_path=str(dm.workspace_path / "ms_matrix.csv"),
        modality_name="ms",
        save_result=False,
    )
    assert status == "success", text

    text, status = call(
        "impute_missing_values", modality_name="ms", method="mixed", save_result=False
    )
    assert status == "success", text
    assert "Mass Spectrometry" in text

    text, status = call(
        "normalize_proteomics_data", modality_name="ms_imputed", save_result=False
    )
    assert status == "success", text
    assert "**Platform:** Mass Spectrometry" in text
    assert "- Method: median" in text


def _affinity_csv(dm):
    """A large affinity panel as a generic matrix: 3,500 proteins, 20 % missing."""
    rng = np.random.default_rng(0)
    X = rng.normal(8, 2, (12, 3500))
    X[rng.random(X.shape) < 0.2] = np.nan
    df = pd.DataFrame(
        X,
        index=[f"S{i}" for i in range(12)],
        columns=[f"A{i:05d}" for i in range(3500)],
    )
    df.to_csv(dm.workspace_path / "panel.csv")


def test_affinity_platform_survives_imputation(agent_tools):
    dm, call = agent_tools("proteomics", _affinity_csv)
    text, status = call(
        "import_affinity_data",
        file_path=str(dm.workspace_path / "panel.csv"),
        modality_name="panel",
        save_result=False,
    )
    assert status == "success", text

    text, status = call(
        "impute_missing_values", modality_name="panel", method="knn", save_result=False
    )
    assert status == "success", text
    assert "Affinity Proteomics" in text

    text, status = call(
        "normalize_proteomics_data", modality_name="panel_imputed", save_result=False
    )
    assert status == "success", text
    assert "**Platform:** Affinity Proteomics" in text
    assert "- Method: quantile" in text
