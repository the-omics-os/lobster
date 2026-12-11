"""Tool contract of the protein structure expert, run by the kit."""

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from structure_cases import build_structures, fake_rcsb, metadata

from lobster.testing.contract_kit import (
    RecordedResponse,
    RecordedResponseCase,
    ToolCase,
    ToolContractTestMixin,
)

RECORDED = Path(__file__).parent.parent / "fixtures" / "recorded"
SEARCH = {"CRBN": metadata("1CRN"), "TP53": metadata("1TUP")}


def text(reply) -> str:
    return str(getattr(reply, "content", reply))


def structure_files(pdb_files, search=None, fetch=True):
    """Setup: synthetic structures on disk, an RCSB stand-in, and the listed
    structures fetched the way fetch_protein_structure stores them."""

    def setup(dm, mp) -> None:
        from lobster.core.adapters.protein_structure_adapter import (
            ProteinStructureAdapter,
        )
        from lobster.services.data_access.protein_structure_fetch_service import (
            ProteinStructureFetchService,
        )

        files = build_structures(dm.workspace_path / "structures")
        fake_rcsb(mp, {pid: files[name] for pid, name in pdb_files.items()}, search=search)
        for pdb_id in pdb_files if fetch else ():
            data, _, _ = ProteinStructureFetchService().fetch_structure(
                pdb_id=pdb_id, format="pdb", extract_metadata=True, data_manager=dm
            )
            adata = ProteinStructureAdapter().from_source(data["file_path"], pdb_id=pdb_id)
            adata.uns["structure_file"] = data["file_path"]
            dm.store_modality(f"structure_{pdb_id}", adata, step="raw")

    return setup


def fetched_structure(reply, dm):
    check = text(reply)
    assert "pdb_id=1AAA" in check and "models=1" in check
    assert dm.get_modality("structure_1AAA").n_obs == 120


def genes(dm, mp) -> None:
    structure_files({}, SEARCH)(dm, mp)
    var = pd.DataFrame({"gene_symbol": ["CRBN", "TP53", "EGFR"]}, index=["a", "b", "c"])
    dm.store_modality("genes", ad.AnnData(X=np.ones((4, 3), dtype=np.float32), var=var))


def says(*markers):
    def check(reply, dm):
        for marker in markers:
            assert marker in text(reply), text(reply)

    return check


def geometry(reply, dm):
    check = text(reply)
    rg = float(re.search(r"rg_angstrom=([0-9.]+)", check).group(1))
    assert 8.0 < rg < 16.0, check  # a 30-residue ideal helix
    assert "centre=unweighted" in check


def contacts(reply, dm):
    check = text(reply)
    assert 0 < int(re.search(r"contacts_total=(\d+)", check).group(1))
    assert "rows_kept=5" in check and "cutoff_angstrom=8.0" in check


def rmsd(reply, dm):
    assert float(re.search(r"rmsd_angstrom=([0-9.]+)", text(reply)).group(1)) < 0.01


def linked(reply, dm):
    var = dm.get_modality("genes_structure_linked").var
    assert var.loc["a", "pdb_structures"] == "1CRN"
    assert var.loc["b", "pdb_structures"] == "1TUP"
    assert not var.loc["c", "has_structure"]


def pml(reply, dm):
    script = Path(re.search(r"script=(\S+)", text(reply)).group(1))
    lines = script.read_text().splitlines()
    assert any(line.startswith("load ") for line in lines)
    assert "show cartoon, protein1" in lines
    assert "\\n" not in script.read_text()


def recorded_fetch(reply, dm):
    assert "pdb_id=1CRN" in text(reply)
    assert dm.get_modality("structure_1CRN").n_obs == 327


@pytest.mark.contract
class TestStructureToolContract(ToolContractTestMixin):
    agent_module = "lobster.agents.protein_structure_visualization_expert"
    factory_name = "protein_structure_visualization_expert"
    expected_tools = {
        "fetch_protein_structure",
        "link_to_expression_data",
        "visualize_with_pymol",
        "analyze_protein_structure",
        "compare_structures",
    }

    def tool_cases(self):
        two = structure_files({"1AAA": "A30", "1BBB": "AB"})
        return [
            ToolCase(
                "fetch_protein_structure",
                {"pdb_id": "1AAA", "format": "pdb"},
                structure_files({"1AAA": "A30"}, fetch=False),
                fetched_structure,
            ),
            ToolCase(
                "analyze_protein_structure",
                {"pdb_id": "1AAA", "analysis_type": "geometry"},
                two,
                geometry,
                writes=("uns:structure_analysis",),
            ),
            ToolCase(
                "analyze_protein_structure",
                {"pdb_id": "1BBB", "analysis_type": "residue_contacts", "max_rows": 5},
                two,
                contacts,
                writes=("uns:structure_analysis",),
                label="contacts",
            ),
            ToolCase(
                "compare_structures",
                {"pdb_id1": "1AAA", "pdb_id2": "1AAA"},
                two,
                rmsd,
                writes=("uns:structure_comparison",),
            ),
            ToolCase(
                "visualize_with_pymol",
                {"pdb_id": "1AAA", "mode": "batch", "execute": False},
                two,
                pml,
                label="script only",
            ),
            ToolCase(
                "link_to_expression_data",
                {"modality_name": "genes", "gene_column": "gene_symbol"},
                genes,
                linked,
                writes=(
                    "var:pdb_structures",
                    "var:has_structure",
                    "uns:protein_structure_links",
                ),
            ),
        ]

    def recorded_response_cases(self):
        return [
            RecordedResponseCase(
                "fetch_protein_structure",
                {"pdb_id": "1CRN", "format": "pdb"},
                lambda dm, mp: None,
                recorded_fetch,
                [
                    RecordedResponse(
                        r"data\.rcsb\.org/rest/v1/core/entry/1CRN",
                        RECORDED / "1CRN_entry.json",
                    ),
                    RecordedResponse(
                        r"files\.rcsb\.org/download/1CRN\.pdb", RECORDED / "1CRN.pdb"
                    ),
                ],
            )
        ]
