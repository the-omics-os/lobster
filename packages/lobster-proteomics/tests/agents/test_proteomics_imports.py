"""Import tools on small synthetic vendor exports (``tests/fixtures/exports``).

Lane P defects: zeros in a generic matrix (P-04), what MaxQuant import removes
(P-14), PTM multiplicity columns (P-28), an Olink assay on two panels (P-29),
flags a parser does not take (P-35), a DataFrame source through the adapters
(P-37), and an import onto a loaded name.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lobster.core.tool_contract.protocol import REFUSED_PREFIX

EXPORTS = Path(__file__).resolve().parents[1] / "fixtures" / "exports"


def _copy_exports(dm):
    for f in EXPORTS.iterdir():
        shutil.copy(f, dm.workspace_path / f.name)


def _path(dm, name):
    return str(dm.workspace_path / name)


def _import(agent_tools, tool, file_name, **args):
    dm, call = agent_tools("proteomics", _copy_exports)
    text, status = call(tool, file_path=_path(dm, file_name), save_result=False, **args)
    return dm, call, text, status


def test_generic_matrix_zero_is_reported(agent_tools):
    """P-04 / G-02: zeros in a generic MS matrix are counted in the reply.

    The zeros stay values (D-03 is held at today's value); the reply says so.
    """
    dm, _, text, status = _import(
        agent_tools, "import_proteomics_data", "generic_zeros.csv", modality_name="gen"
    )
    assert status == "success", text
    X = np.asarray(dm.get_modality("gen").X, dtype=float)
    assert int((X == 0).sum()) == 3
    assert "3 values are exactly 0" in text


def test_maxquant_import_reports_removed(agent_tools):
    """P-14: the reply names what the default filters removed."""
    dm, _, text, status = _import(
        agent_tools, "import_proteomics_data", "proteinGroups.txt", modality_name="mq"
    )
    assert status == "success", text
    assert list(dm.get_modality("mq").var_names) == ["P12345", "P60709", "Q13509"]
    assert "contaminants=2" in text
    assert "P04264" in text and "CON__P02768" in text
    assert "reverse=1" in text and "REV__Q9XYZ1" in text


def test_ptm_multiplicity_is_not_a_sample(agent_tools):
    """P-28: ``Intensity c1___1/2/3`` are site multiplicities, not samples."""
    dm, _, text, status = _import(
        agent_tools, "import_ptm_sites", "Phospho (STY)Sites.txt", modality_name="ph"
    )
    assert status == "success", text
    adata = dm.get_modality("ph")
    assert list(adata.obs_names) == ["c1", "c2", "c3"]
    # 2 class I non-contaminant sites x multiplicity 1..3
    assert adata.n_vars == 6
    assert sorted(adata.var["multiplicity"].astype(int).unique()) == [1, 2, 3]
    assert all("___" in v for v in adata.var_names)
    raw = pd.read_csv(EXPORTS / "Phospho (STY)Sites.txt", sep="\t")
    egfr = adata.var_names[(adata.var["multiplicity"].astype(int) == 2)][0]
    first = raw.loc[raw["Localization prob"] >= 0.75].iloc[0]
    assert adata[:, egfr].X[0, 0] == pytest.approx(first["Intensity c1___2"])


def test_olink_assay_in_two_panels(agent_tools):
    """P-29: one assay measured on two panels imports as two features."""
    dm, _, text, status = _import(
        agent_tools,
        "import_affinity_data",
        "olink_npx_two_panels.csv",
        modality_name="olk",
    )
    assert status == "success", text
    adata = dm.get_modality("olk")
    assert adata.n_obs == 4 and adata.n_vars == 4
    il6 = adata.var[adata.var["assay"] == "IL6"]
    assert sorted(il6["panel"]) == ["Inflammation", "Oncology"]
    assert adata.var_names.is_unique


def test_olink_single_panel_keeps_assay_names(agent_tools):
    dm, _, text, status = _import(
        agent_tools, "import_affinity_data", "olink_npx.csv", modality_name="olk1"
    )
    assert status == "success", text
    assert sorted(dm.get_modality("olk1").var_names) == ["CXCL8", "IL6", "TNF"]


def _diann_report(path):
    rows = []
    for run in ("r1", "r2", "r3"):
        for i, (pg, gene) in enumerate(
            [("P1", "G1"), ("P2", "G2"), ("CON__P3", "G3"), ("P4", "G4")]
        ):
            rows.append(
                {
                    "Run": run,
                    "Protein.Group": pg,
                    "Protein.Ids": pg,
                    "Genes": gene,
                    "Precursor.Id": f"PEPTIDE{i}K2",
                    "Precursor.Quantity": 1e5 * (i + 1),
                    "Q.Value": 0.001,
                    "PG.Q.Value": 0.001,
                }
            )
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def test_import_reports_ignored_flags(agent_tools):
    """P-35: flags the parser does not take are named, not dropped in silence."""

    def setup(dm):
        _diann_report(dm.workspace_path / "report.tsv")

    dm, call = agent_tools("proteomics", setup)
    text, status = call(
        "import_proteomics_data",
        file_path=_path(dm, "report.tsv"),
        software="diann",
        modality_name="dia",
        save_result=False,
    )
    assert status == "success", text
    assert "ignored_flags=filter_contaminants, filter_reverse" in text
    assert "CON__P3" in list(dm.get_modality("dia").var["protein_group"]) or (
        dm.get_modality("dia").n_vars == 4
    )


@pytest.mark.parametrize(
    "tool, file_name",
    [
        ("import_proteomics_data", "proteinGroups.txt"),
        ("import_ptm_sites", "Phospho (STY)Sites.txt"),
        ("import_affinity_data", "olink_npx.csv"),
    ],
)
def test_import_refuses_existing_name(agent_tools, tool, file_name):
    """IMPORT creates a modality or refuses: a loaded name is not replaced."""
    dm, call, text, status = _import(agent_tools, tool, file_name, modality_name="x")
    assert status == "success", text
    before = dm.get_modality("x").copy()
    text, status = call(tool, file_path=_path(dm, file_name), modality_name="x", save_result=False)
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    after = dm.get_modality("x")
    assert after.shape == before.shape and list(after.var_names) == list(before.var_names)


@pytest.mark.parametrize(
    "tool, file_name",
    [
        ("import_proteomics_data", "proteinGroups.txt"),
        ("import_ptm_sites", "Phospho (STY)Sites.txt"),
        ("import_affinity_data", "olink_npx.csv"),
    ],
)
def test_relative_name_finds_the_workspace_file(
    agent_tools, tmp_path, monkeypatch, tool, file_name
):
    """A bare file name finds the file in the workspace from any working directory."""
    dm, call = agent_tools("proteomics", _copy_exports)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    text, status = call(tool, file_path=file_name, modality_name="x", save_result=False)
    assert status == "success", text
    # The file read is the file the export guard knows.
    from lobster.core import session_inputs

    assert session_inputs.is_input(dm.workspace_path, dm.workspace_path / file_name)


@pytest.mark.parametrize("tool", ["import_proteomics_data", "import_affinity_data"])
def test_missing_relative_name_refusal_names_the_workspace_path(agent_tools, tool):
    """The refusal shows where the tool looked, so the next call can fix the path."""
    dm, call = agent_tools("proteomics", _copy_exports)
    text, status = call(tool, file_path="missing.csv", save_result=False)
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert str(dm.workspace_path / "missing.csv") in text


@pytest.mark.parametrize("adapter", ["proteomics_ms", "proteomics_affinity"])
def test_load_modality_from_dataframe(tmp_path, adapter):
    """P-37: a pandas DataFrame source loads through both proteomics adapters."""
    from lobster.core.runtime.data_manager import DataManagerV2

    df = pd.DataFrame(
        np.random.default_rng(0).uniform(15, 25, (4, 3)),
        index=[f"s{i}" for i in range(4)],
        columns=["P1", "P2", "P3"],
    )
    dm = DataManagerV2(workspace_path=tmp_path)
    adata = dm.load_modality(f"df_{adapter}", df, adapter)
    assert adata.shape == (4, 3)
    np.testing.assert_allclose(np.asarray(adata.X, dtype=float), df.to_numpy())
