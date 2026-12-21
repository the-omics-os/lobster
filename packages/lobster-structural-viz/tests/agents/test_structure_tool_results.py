"""The structure tools compute what their replies say, on synthetic structures.

Each test runs the real tools through the factory, with RCSB replaced by a
local file (see ``structure_cases``), and checks a number or a refusal.
"""

import contextlib
import io
import os
import shutil
import subprocess  # nosec B404 # the test runs fixed commands
from pathlib import Path
from unittest.mock import MagicMock, patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from Bio.PDB import PDBParser
from structure_cases import (
    build_structures,
    call,
    fake_rcsb,
    kv,
    refused,
    structure_tools,
)

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.testing.provenance_replay import replay_ir


@pytest.fixture
def files(tmp_path):
    return build_structures(tmp_path / "structures")


@pytest.fixture
def dm(tmp_path):
    return DataManagerV2(workspace_path=tmp_path / "workspace")


def fetched(dm, monkeypatch, files, mapping, meta=None, fmt="pdb"):
    """Fetch each ``pdb_id -> fixture name`` through the tool; returns the tools."""
    fake_rcsb(monkeypatch, {pid: files[name] for pid, name in mapping.items()}, meta)
    tools = structure_tools(dm)
    for pdb_id in mapping:
        reply = call(tools["fetch_protein_structure"], pdb_id=pdb_id, format=fmt)
        assert reply.status != "error", reply.content
    return tools


def protein_rg(path, keep=lambda residue: residue.id[0] == " "):
    model = PDBParser(QUIET=True).get_structure("s", path)[0]
    xyz = np.array([a.coord for r in model.get_residues() if keep(r) for a in r])
    return float(np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1).mean())), len(xyz)


def test_rmsd_refuses_chains_with_no_residue_correspondence(dm, monkeypatch, files):
    tools = fetched(dm, monkeypatch, files, {"1AAA": "A30", "1BBB": "B20"})
    reply = call(tools["compare_structures"], pdb_id1="1AAA", pdb_id2="1BBB")
    assert refused(reply), reply.content
    assert "residue" in reply.content


def test_rmsd_of_a_structure_with_itself_names_the_matched_pairs(dm, monkeypatch, files):
    tools = fetched(dm, monkeypatch, files, {"1AAA": "A30", "1AAB": "A30"})
    reply = call(tools["compare_structures"], pdb_id1="1AAA", pdb_id2="1AAB")
    assert reply.status != "error", reply.content
    assert kv(reply.content, "matched_pairs") == "30"
    assert float(kv(reply.content, "rmsd_angstrom")) == pytest.approx(0.0, abs=1e-3)


def test_geometry_leaves_out_water_and_buffer_and_keeps_metals(dm, monkeypatch, files):
    tools = fetched(dm, monkeypatch, files, {"1WAT": "WAT"})
    reply = call(tools["analyze_protein_structure"], pdb_id="1WAT", analysis_type="geometry")
    assert reply.status != "error", reply.content
    expected, n_atoms = protein_rg(
        files["WAT"], keep=lambda r: r.id[0] == " " or r.resname == "ZN"
    )
    assert float(kv(reply.content, "rg_angstrom")) == pytest.approx(expected, abs=0.01)
    assert kv(reply.content, "atoms_used") == str(n_atoms)
    assert kv(reply.content, "water_excluded") == "40"
    assert kv(reply.content, "buffer_excluded") == "1"
    assert kv(reply.content, "centre") == "unweighted"


def test_contacts_take_a_cutoff_leave_out_water_and_report_the_total(dm, monkeypatch, files):
    tools = fetched(dm, monkeypatch, files, {"1NWT": "NEARWAT"})
    tool = tools["analyze_protein_structure"]
    assert {"distance_cutoff", "max_rows"} <= set(tool.args)
    wide = call(tool, pdb_id="1NWT", analysis_type="residue_contacts")
    tight = call(tool, pdb_id="1NWT", analysis_type="residue_contacts", distance_cutoff=4.5, max_rows=5)
    assert kv(wide.content, "cutoff_angstrom") == "8.0"
    assert int(kv(tight.content, "contacts_total")) < int(kv(wide.content, "contacts_total"))
    assert kv(tight.content, "rows_kept") == "5"
    contacts = dm.get_modality("structure_1NWT").uns["structure_analysis"]
    rows = contacts["residue_contacts_all_model1"]["contacts"]
    waters = {f"A:{401 + i}" for i in range(10)}
    assert not waters & (set(rows["residue1"]) | set(rows["residue2"]))


def test_secondary_structure_of_one_chain_counts_only_that_chain(dm, monkeypatch, files):
    import lobster.services.analysis.structure_analysis_service as sas

    class FakeDSSP(dict):
        """mkdssp answers one row per residue of every chain of the model."""

        def __init__(self, model, path, dssp="mkdssp"):
            for chain in model:
                for res in chain:
                    self[(chain.id, res.id)] = (0, "A", "H" if chain.id == "A" else "E", 0.5)

    monkeypatch.setattr(sas, "DSSP", FakeDSSP)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    tools = fetched(dm, monkeypatch, files, {"1ABC": "AB"})
    reply = call(tools["analyze_protein_structure"], pdb_id="1ABC", chain_id="A")
    assert "Helix (H): 100.0%" in reply.content, reply.content
    assert "Total Residues: 20" in reply.content


def test_bfactor_colour_on_a_predicted_model_warns_and_plddt_bands_exist(dm, monkeypatch, files):
    tools = fetched(dm, monkeypatch, files, {"1PRD": "PRED"})
    tool = tools["visualize_with_pymol"]
    warned = call(tool, pdb_id="1PRD", mode="batch", color_by="bfactor", execute=False)
    assert "pLDDT" in warned.content, warned.content
    banded = call(tool, pdb_id="1PRD", mode="batch", color_by="plddt", execute=False)
    assert banded.status != "error", banded.content
    script = Path(kv(banded.content, "script")).read_text().splitlines()
    assert "spectrum b, rainbow, protein1" not in script
    assert any(line.startswith("color") and "b < 50" in line for line in script), script


def test_link_uses_the_structure_search_and_records_hits(dm, monkeypatch):
    from lobster.tools.providers.pdb_provider import PDBProvider
    from structure_cases import metadata

    hits = {"TP53": [metadata("1TUP"), metadata("2OCJ")]}
    monkeypatch.setattr(
        PDBProvider,
        "search_structures",
        lambda self, query, max_results=10, **kw: hits.get(query.split()[0], [])[:max_results],
    )
    var = pd.DataFrame({"gene_symbol": ["TP53", "EGFR", "KRAS"]}, index=["g1", "g2", "g3"])
    dm.store_modality("expr", ad.AnnData(np.ones((3, 3), dtype=np.float32), var=var))
    tools = structure_tools(dm)
    reply = call(tools["link_to_expression_data"], modality_name="expr")
    assert reply.status != "error", reply.content
    assert kv(reply.content, "genes_with_structures") == "1"
    linked = dm.get_modality("expr_structure_linked")
    assert linked.var.loc["g1", "pdb_structures"] == "1TUP,2OCJ"
    assert not linked.var.loc["g2", "has_structure"]


def test_secondary_structure_without_mkdssp_refuses_and_names_it(dm, monkeypatch, files):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    tools = fetched(dm, monkeypatch, files, {"1ABC": "AB"})
    reply = call(tools["analyze_protein_structure"], pdb_id="1ABC", analysis_type="secondary_structure")
    assert refused(reply), reply.content
    assert "mkdssp" in reply.content


def test_unknown_chain_is_refused_with_the_chains_of_the_model(dm, monkeypatch, files):
    tools = fetched(dm, monkeypatch, files, {"1ABC": "AB"})
    reply = call(tools["analyze_protein_structure"], pdb_id="1ABC", analysis_type="geometry", chain_id="Z")
    assert refused(reply), reply.content
    assert "Valid values: A, B" in reply.content


def test_fetch_reply_keeps_the_header_when_metadata_lookup_fails(dm, monkeypatch, files):
    fake_rcsb(monkeypatch, {"9XYZ": files["A30"]}, {"9XYZ": None})
    tools = structure_tools(dm)
    reply = call(tools["fetch_protein_structure"], pdb_id="9XYZ", format="pdb")
    assert reply.status != "error", reply.content
    assert kv(reply.content, "pdb_id") == "9XYZ"
    assert "metadata lookup failed" in reply.content


def test_multi_model_file_names_the_model_used(dm, monkeypatch, files):
    tools = fetched(dm, monkeypatch, files, {"1NMR": "NMR"})
    tool = tools["analyze_protein_structure"]
    first = call(tool, pdb_id="1NMR", analysis_type="geometry")
    second = call(tool, pdb_id="1NMR", analysis_type="geometry", model_index=1)
    assert kv(first.content, "model") == "1/2"
    assert "warning=" in first.content
    assert kv(second.content, "model") == "2/2"
    centres = dm.get_modality("structure_1NMR").uns["structure_analysis"]
    shift = centres["geometry_all_model2"]["centre"][0] - centres["geometry_all_model1"]["centre"][0]
    assert shift == pytest.approx(50.0, abs=0.01)


def test_prompt_does_not_promise_publication_quality_renders():
    import inspect

    import lobster.agents.protein_structure_visualization_expert as module

    source = inspect.getsource(module).lower()
    assert "publication-quality" not in source and "publication quality" not in source


def test_structure_is_stored_as_anndata_and_saved(dm, monkeypatch, files):
    tools = fetched(dm, monkeypatch, files, {"1AAA": "A30"})
    call(tools["analyze_protein_structure"], pdb_id="1AAA", analysis_type="geometry")
    call(tools["visualize_with_pymol"], pdb_id="1AAA", mode="batch", execute=False)
    assert dm.list_modalities() == ["structure_1AAA"]
    adata = dm.get_modality("structure_1AAA")
    assert isinstance(adata, ad.AnnData) and adata.n_obs == 120
    assert Path(adata.uns["structure_file"]).exists()
    saved = dm.save_modality("structure_1AAA", "structure_1AAA.h5ad")
    # h5ad_utils.sanitize_value stores scalars of nested dicts as text
    assert int(ad.read_h5ad(saved).uns["structure_analysis"]["geometry_all_model1"]["atoms_used"]) == 120


def test_analysis_ir_replays_on_cif_and_rmsd_ir_keeps_chains(files):
    from lobster.services.analysis.structure_analysis_service import StructureAnalysisService

    svc = StructureAnalysisService()
    results, _, ir = svc.analyze_structure(files["AB_CIF"], "geometry")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        replay_ir(ir)
    assert f"{results['overall_radius_of_gyration']:.2f}" in out.getvalue()
    rmsd, _, ir = svc.calculate_rmsd(files["AB"], files["AB"], chain_id1="A", chain_id2="B", align=False)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        replay_ir(ir)
    assert f"{rmsd['rmsd']:.3f}" in out.getvalue()


def test_pymol_ir_replay_writes_one_command_per_line(files, tmp_path):
    from lobster.services.visualization.pymol_visualization_service import PyMOLVisualizationService

    data, _, ir = PyMOLVisualizationService().visualize_structure(
        files["AB"], mode="batch", execute_commands=False, workspace_path=tmp_path / "ws"
    )
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        with patch.object(subprocess, "run", MagicMock(side_effect=FileNotFoundError)):
            with contextlib.redirect_stdout(io.StringIO()):
                replay_ir(ir)
        pml = next(tmp_path.glob("*.pml")).read_text()
    finally:
        os.chdir(cwd)
    executable = [c for c in data["commands"] if c and not c.startswith("#")]
    # The replay loads and saves under its own paths; every other command is the same.
    strip = lambda c: c.split(",", 1)[-1] if c.startswith(("load ", "png ")) else c  # noqa: E731
    assert [strip(c) for c in pml.splitlines()] == [strip(c) for c in executable]
    assert "\\n" not in pml


def test_execute_without_pymol_refuses_and_logs_nothing(dm, monkeypatch, files):
    from lobster.services.visualization.pymol_visualization_service import PyMOLVisualizationService

    tools = fetched(dm, monkeypatch, files, {"1AAA": "A30"})
    missing = {"installed": False, "path": None, "version": None, "message": "PyMOL not found."}
    monkeypatch.setattr(PyMOLVisualizationService, "check_pymol_installation", lambda self: missing)
    steps = len(dm.provenance.activities)
    reply = call(tools["visualize_with_pymol"], pdb_id="1AAA", mode="batch", execute=True)
    assert refused(reply), reply.content
    assert "execute=False" in reply.content
    assert len(dm.provenance.activities) == steps


def test_unknown_style_and_colour_are_refused(dm, monkeypatch, files):
    tools = fetched(dm, monkeypatch, files, {"1AAA": "A30"})
    tool = tools["visualize_with_pymol"]
    style = call(tool, pdb_id="1AAA", mode="batch", style="ball_and_stick", execute=False)
    colour = call(tool, pdb_id="1AAA", mode="batch", color_by="hydrophobicity", execute=False)
    assert refused(style) and "cartoon" in style.content, style.content
    assert refused(colour) and "secondary_structure" in colour.content, colour.content


@pytest.mark.parametrize("fmt", ["mmcif", "CIF"])
def test_mmcif_format_is_parsed_as_cif(dm, monkeypatch, files, fmt):
    fetched(dm, monkeypatch, files, {"8ABC": "AB_CIF"}, fmt=fmt)
    adata = dm.get_modality("structure_8ABC")
    assert adata.n_obs == 160
    assert adata.uns["structure_file"].endswith(".cif")


def test_unknown_format_is_refused(dm, monkeypatch, files):
    fake_rcsb(monkeypatch, {"8ABC": files["AB"]})
    reply = call(structure_tools(dm)["fetch_protein_structure"], pdb_id="8ABC", format="xml")
    assert refused(reply) and "pdb, cif" in reply.content, reply.content


def test_fetch_counts_one_model_of_a_multi_model_file(dm, monkeypatch, files):
    fake_rcsb(monkeypatch, {"1NMR": files["NMR"]})
    reply = call(structure_tools(dm)["fetch_protein_structure"], pdb_id="1NMR", format="pdb")
    assert kv(reply.content, "models") == "2"
    assert kv(reply.content, "residues") == "20"
    assert kv(reply.content, "atoms") == "80"


def test_adapter_reads_data_saved_with_a_provenance_list(files):
    from lobster.core.adapters.protein_structure_adapter import ProteinStructureAdapter

    legacy = ad.AnnData(np.zeros((2, 3), dtype=np.float32))
    legacy.uns["provenance"] = [{"adapter": "old"}]
    adapter = ProteinStructureAdapter()
    adata = adapter.from_source(legacy)
    assert adata.uns["provenance"]["adapter_records"] == [{"adapter": "old"}]
    assert adata.uns["provenance"]["adapter"]["name"] == "ProteinStructureAdapter"
