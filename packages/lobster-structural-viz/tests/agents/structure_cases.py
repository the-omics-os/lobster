"""Synthetic structures and a harness that runs the structure tools as the graph does.

The structures are ideal helices written as PDB text, so every expected number
can be computed in the test from the same coordinates. RCSB is replaced by a
fake provider that copies a local file and returns fixed metadata.
"""

import shutil
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.testing.provenance_replay import factory_tools
from lobster.tools.providers.pdb_provider import PDBProvider
from lobster.tools.providers.structure_provider import StructureMetadata

MODULE = "lobster.agents.protein_structure_visualization_expert"
RECORDED = Path(__file__).parent.parent / "fixtures" / "recorded"


def atom_line(serial, name, resname, chain, resseq, xyz, element, record="ATOM", bfac=20.0):
    x, y, z = xyz
    name = f" {name}" if len(name) < 4 else name
    return (
        f"{record:<6}{serial:5d} {name:<4} {resname:>3} {chain}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{bfac:6.2f}          {element:>2}"
    )


def helix(chain, n_res, start=1, offset=(0.0, 0.0, 0.0), resname="ALA", bfacs=None, serial=1):
    """Backbone atoms (N, CA, C, O) of an ideal helix; returns (lines, next serial)."""
    lines = []
    for i in range(n_res):
        theta = np.deg2rad(100 * i)
        ca = np.array([2.3 * np.cos(theta), 2.3 * np.sin(theta), 1.5 * i]) + offset
        atoms = {
            "N": ca + [-0.5, 0.9, -0.6],
            "CA": ca,
            "C": ca + [0.6, -0.4, 0.9],
            "O": ca + [1.6, -0.2, 1.2],
        }
        b = bfacs[i] if bfacs is not None else 20.0
        for name, xyz in atoms.items():
            lines.append(atom_line(serial, name, resname, chain, start + i, xyz, name[0], bfac=b))
            serial += 1
    return lines, serial


def write_pdb(path, lines, header=()):
    path = Path(path)
    path.write_text("\n".join(list(header) + lines + ["END", ""]))
    return path


def build_structures(folder) -> Dict[str, Path]:
    """Write every synthetic structure into ``folder``; returns name -> path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    lines, _ = helix("A", 30, resname="ALA")
    out["A30"] = write_pdb(folder / "A30.pdb", lines)
    # same helix geometry, other residues, renumbered from 101
    lines, _ = helix("A", 20, start=101, resname="GLY")
    out["B20"] = write_pdb(folder / "B20.pdb", lines)
    # protein (25 residues), a zinc next to it, a sulfate and 40 waters 30 A away
    prot, serial = helix("A", 25)
    het = [atom_line(serial, "ZN", "ZN", "A", 150, (2.0, 2.0, 9.0), "ZN", record="HETATM")]
    serial += 1
    het.append(atom_line(serial, "S", "SO4", "A", 160, (31.0, 31.0, 5.0), "S", record="HETATM"))
    serial += 1
    for i in range(40):
        xyz = (30.0 + (i % 5), 30.0 + (i // 5), 0.0)
        het.append(atom_line(serial, "O", "HOH", "A", 201 + i, xyz, "O", record="HETATM"))
        serial += 1
    out["WAT"] = write_pdb(folder / "WAT.pdb", prot + ["TER"] + het)
    # ten waters within 4 A of the helix axis atoms
    near = [
        atom_line(serial + i, "O", "HOH", "A", 401 + i, (4.0, 0.0, 1.5 * i), "O", record="HETATM")
        for i in range(10)
    ]
    out["NEARWAT"] = write_pdb(folder / "NEARWAT.pdb", prot + ["TER"] + near)
    chain_a, serial = helix("A", 20)
    chain_b, _ = helix("B", 20, offset=(20.0, 0.0, 0.0), serial=serial)
    out["AB"] = write_pdb(folder / "AB.pdb", chain_a + ["TER"] + chain_b)
    model_1, _ = helix("A", 20)
    model_2, _ = helix("A", 20, offset=(50.0, 0.0, 0.0))
    out["NMR"] = write_pdb(
        folder / "NMR.pdb",
        ["MODEL        1"] + model_1 + ["ENDMDL", "MODEL        2"] + model_2 + ["ENDMDL"],
    )
    plddt = [30.0] * 5 + [95.0] * 20 + [30.0] * 5
    lines, _ = helix("A", 30, bfacs=plddt)
    out["PRED"] = write_pdb(
        folder / "PRED.pdb",
        lines,
        header=["TITLE     ALPHAFOLD MONOMER V2.0 PREDICTION FOR SYNTHETIC HELIX"],
    )
    from Bio.PDB import MMCIFIO, PDBParser

    io = MMCIFIO()
    io.set_structure(PDBParser(QUIET=True).get_structure("AB", out["AB"]))
    io.save(str(folder / "AB.cif"))
    out["AB_CIF"] = folder / "AB.cif"
    return out


def metadata(pdb_id, **overrides) -> StructureMetadata:
    fields = dict(
        pdb_id=pdb_id,
        title="SYNTHETIC HELIX",
        experiment_method="X-RAY DIFFRACTION",
        resolution=2.0,
        organism="Homo sapiens",
    )
    fields.update(overrides)
    return StructureMetadata(**fields)


def fake_rcsb(
    monkeypatch,
    files: Dict[str, Path],
    meta: Optional[Dict[str, Optional[StructureMetadata]]] = None,
    search: Optional[Dict[str, StructureMetadata]] = None,
):
    """RCSB stand-in.

    ``files`` maps a PDB id to the local file the download copies; ``search``
    maps the first word of a search query to its hit (no hit: no structure).
    """
    meta = meta or {}
    search = search or {}

    def search_structures(self, query, max_results=10, **kwargs):
        words = [w for w in query.split() if w in search]
        return [search[w] for w in words[:max_results]]

    def download(self, structure_id, output_path, format="cif", **kwargs):
        shutil.copy(files[structure_id.upper()], output_path)
        return str(output_path)

    def get_metadata(self, pdb_id, **kwargs):
        pdb_id = pdb_id.upper()
        return meta[pdb_id] if pdb_id in meta else metadata(pdb_id)

    monkeypatch.setattr(PDBProvider, "download_structure", download)
    monkeypatch.setattr(PDBProvider, "get_structure_metadata", get_metadata)
    monkeypatch.setattr(PDBProvider, "search_structures", search_structures)


def structure_tools(dm):
    """The agent's tools, built by its factory, with the graph's error contract."""
    from lobster.agents.protein_structure_visualization_expert import (
        protein_structure_visualization_expert,
    )

    tools = factory_tools(protein_structure_visualization_expert, MODULE, dm)
    return {name: apply_tool_contract(tool) for name, tool in tools.items()}


def call(tool, **args):
    """Invoke ``tool`` with a full tool call; returns the ToolMessage."""
    return tool.invoke({"type": "tool_call", "name": tool.name, "id": "lane-v", "args": args})


def refused(message) -> bool:
    return message.status == "error" and message.content.startswith("Tool error (refused)")


def kv(text: str, key: str) -> str:
    """Value of the first ``key=value`` field in ``text``."""
    for line in text.splitlines():
        for part in line.split():
            if part.startswith(f"{key}="):
                return part.split("=", 1)[1]
    raise AssertionError(f"no {key}= in reply:\n{text}")
