"""Binding-site centres exclude buffers and belong to one ligand residue."""

import pytest

from lobster.core.tool_contract.errors import ToolRefusal
from lobster.services.drug_discovery.compound_preparation_service import (
    CompoundPreparationService,
)

BUFFER_RESIDUES = (
    "HOH",
    "WAT",
    "DOD",
    "SO4",
    "PO4",
    "GOL",
    "EDO",
    "PEG",
    "ACT",
    "DMS",
    "CL",
    "NA",
    "K",
    "MG",
    "ZN",
    "CA",
)


def pdb_atom(
    serial,
    record="ATOM",
    atom_name="CA",
    res_name="ALA",
    chain_id="A",
    res_seq=1,
    insertion_code=" ",
    x=0.0,
    y=0.0,
    z=0.0,
):
    return (
        f"{record:<6}{serial:5d} {atom_name:^4} {res_name:>3} {chain_id:1}"
        f"{res_seq:4d}{insertion_code:1}   {x:8.3f}{y:8.3f}{z:8.3f}"
        "  1.00 20.00           C"
    )


@pytest.fixture
def service():
    return CompoundPreparationService()


@pytest.fixture
def protein():
    return [
        pdb_atom(1),
        pdb_atom(2, res_name="GLY", res_seq=2, x=6.0, y=1.0),
        pdb_atom(3, res_name="SER", res_seq=3, x=10.0, y=1.0),
    ]


@pytest.fixture
def ligand():
    return [
        pdb_atom(4, "HETATM", "C1", "LIG", res_seq=10, x=5.0, y=1.0),
        pdb_atom(5, "HETATM", "C2", "LIG", res_seq=10, x=7.0, y=1.0),
    ]


def test_binding_site_ignores_buffer_hetatms(service, protein, ligand):
    buffers = [
        pdb_atom(i, "HETATM", "O", name, res_seq=i, x=100.0, y=100.0, z=100.0)
        for i, name in enumerate(BUFFER_RESIDUES, start=100)
    ]
    _, clean, _ = service.identify_binding_site(
        "\n".join(protein + ligand), center_mode="ligand", radius=3.0
    )
    _, contaminated, ir = service.identify_binding_site(
        "\n".join(protein + ligand + buffers), center_mode="ligand", radius=3.0
    )

    assert contaminated["center"] == clean["center"] == [6.0, 1.0, 0.0]
    assert contaminated["residues"] == clean["residues"]
    assert contaminated["n_residues"] == 1
    assert not contaminated.get("warnings")
    assert ir.tool_name == "identify_binding_site"
    assert ir.parameters["center_mode"] == "ligand"


@pytest.mark.parametrize(
    "second_residue",
    [
        {"chain_id": "B", "res_seq": 10},
        {"chain_id": "A", "res_seq": 11},
        {"chain_id": "A", "res_seq": 10, "insertion_code": "A"},
    ],
    ids=["different-chain", "different-sequence", "different-insertion-code"],
)
def test_ligand_center_selects_one_residue(service, protein, ligand, second_residue):
    other = pdb_atom(
        6, "HETATM", "C1", "LIG", x=100.0, y=100.0, z=100.0, **second_residue
    )
    pdb = "\n".join(protein + [ligand[0], other, ligand[1]])

    _, stats, _ = service.identify_binding_site(pdb, center_mode="ligand")

    assert stats["center"] == [6.0, 1.0, 0.0]


@pytest.mark.parametrize("res_name", [None, *BUFFER_RESIDUES])
def test_no_ligand_refuses_with_an_actionable_next_step(service, protein, res_name):
    records = protein.copy()
    if res_name is not None:
        records.append(pdb_atom(4, "HETATM", "O", res_name, res_seq=100))

    with pytest.raises(ToolRefusal) as caught:
        service.identify_binding_site("\n".join(records), center_mode="ligand")

    refusal = caught.value
    assert "ligand" in refusal.what.lower()
    assert "hetatm" in refusal.why.lower()
    assert "center_mode='geometric'" in refusal.next_step
    assert "ligand residue" in refusal.next_step.lower()


def test_geometric_center_warns_that_it_is_not_a_pocket(service):
    pdb = "\n".join([pdb_atom(1), pdb_atom(2, chain_id="B", x=20.0)])

    _, stats, ir = service.identify_binding_site(pdb)

    assert stats["center"] == [10.0, 0.0, 0.0]
    warning = " ".join(stats["warnings"]).lower()
    assert "geometric centre" in warning
    assert "not a binding pocket" in warning
    assert "ligand" in warning and "residue list" in warning
    assert ir.parameters["center_mode"] == "geometric"


def test_geometric_fallback_to_all_atoms_also_warns(service):
    pdb = "\n".join([pdb_atom(1, atom_name="N"), pdb_atom(2, atom_name="C", x=4.0)])

    _, stats, _ = service.identify_binding_site(pdb)

    assert stats["center"] == [2.0, 0.0, 0.0]
    assert "not a binding pocket" in " ".join(stats["warnings"]).lower()


@pytest.mark.parametrize("center_mode", ["geometric", "ligand"])
def test_explicit_center_needs_no_ligand_or_geometric_warning(
    service, protein, center_mode
):
    _, stats, _ = service.identify_binding_site(
        "\n".join(protein), center_coords=[6.0, 1.0, 0.0], center_mode=center_mode
    )

    assert stats["center"] == [6.0, 1.0, 0.0]
    assert stats["center_mode"] == "explicit"
    assert not stats.get("warnings")


def test_ligand_preparation_method_stays_importable():
    assert callable(CompoundPreparationService.prepare_ligand)
