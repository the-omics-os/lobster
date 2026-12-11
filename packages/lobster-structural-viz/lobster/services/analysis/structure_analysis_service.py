"""
Structure Analysis Service for analyzing protein structure properties.

This stateless service provides methods for calculating structural metrics,
comparing structures, and annotating structural features using BioPython,
following the Lobster 3-tuple pattern (Dict, stats, IR).
"""

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from Bio import PDB
from Bio.PDB import DSSP, Superimposer

from lobster.core.provenance.analysis_ir import AnalysisStep, ParameterSpec
from lobster.utils.logger import get_logger

logger = get_logger(__name__)

#: Crystallisation buffers and cryoprotectants left out of geometry and contacts,
#: like water (hetero flag ``W``). Metals, cofactors and ligands are kept.
BUFFER_RESIDUES = frozenset({"SO4", "GOL", "EDO", "PEG"})
ANALYSIS_TYPES = ("secondary_structure", "geometry", "residue_contacts")


def kept_residues(entity) -> Tuple[List[Any], int, int]:
    """Residues of ``entity`` without water and buffers, and the two counts left out."""
    kept, water, buffer = [], 0, 0
    for residue in entity.get_residues():
        if residue.id[0] == "W":
            water += 1
        elif residue.get_resname().strip() in BUFFER_RESIDUES:
            buffer += 1
        else:
            kept.append(residue)
    return kept, water, buffer


def parse_structure(structure_file: Path):
    """Parse a PDB or mmCIF file, chosen by its suffix."""
    structure_file = Path(structure_file)
    if structure_file.suffix.lower() in (".cif", ".mmcif"):
        parser = PDB.MMCIFParser(QUIET=True)
    else:
        parser = PDB.PDBParser(QUIET=True)
    return parser.get_structure("protein", structure_file)


class StructureAnalysisError(Exception):
    """Base exception for structure analysis operations."""

    pass


class StructureAnalysisService:
    """
    Stateless service for analyzing protein structures.

    This service implements the Lobster 3-tuple pattern:
    - Returns (Dict, stats_dict, AnalysisStep)
    - Uses BioPython for structure parsing
    - Calculates RMSD, secondary structure, geometric properties
    - Compares multiple structures
    """

    def __init__(self, config=None, **kwargs):
        """
        Initialize the structure analysis service.

        Args:
            config: Optional configuration dict (for future use)
            **kwargs: Additional arguments (ignored, for backward compatibility)
        """
        logger.debug("Initializing stateless StructureAnalysisService")
        self.config = config or {}
        logger.debug("StructureAnalysisService initialized successfully")

    def analyze_structure(
        self,
        structure_file: Path,
        analysis_type: str = "secondary_structure",
        chain_id: Optional[str] = None,
        model_index: int = 0,
        distance_cutoff: float = 8.0,
        max_rows: int = 100,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], AnalysisStep]:
        """
        Analyze protein structure and extract structural properties.

        Geometry and contacts use the protein, metals, cofactors and ligands;
        water and the buffers of ``BUFFER_RESIDUES`` are left out and counted.

        Args:
            structure_file: Path to PDB/CIF structure file
            analysis_type: Type of analysis ('secondary_structure', 'geometry', 'residue_contacts')
            chain_id: Specific chain to analyze (None for all chains)
            model_index: Model of a multi-model file (0 = first)
            distance_cutoff: Contact distance in Angstrom (minimum heavy-atom distance)
            max_rows: Contacts kept in the result (the total is always counted)

        Returns:
            Tuple[Dict, Dict, AnalysisStep]: Analysis results, stats, and IR

        Raises:
            StructureAnalysisError: If analysis fails
        """
        try:
            logger.info(
                f"Analyzing protein structure: {structure_file} (type: {analysis_type})"
            )

            structure_file = Path(structure_file)
            if not structure_file.exists():
                raise StructureAnalysisError(
                    f"Structure file not found: {structure_file}"
                )
            if analysis_type not in ANALYSIS_TYPES:
                raise StructureAnalysisError(
                    f"Unknown analysis type: {analysis_type}. "
                    f"Choose from: {', '.join(ANALYSIS_TYPES)}"
                )

            structure = self._parse_structure(structure_file)
            model = self._get_model(structure, model_index)
            entity = self._get_chain(model, chain_id) if chain_id else model

            if analysis_type == "secondary_structure":
                analysis_results = self._analyze_secondary_structure(
                    model, structure_file, chain_id
                )
            elif analysis_type == "geometry":
                analysis_results = self._analyze_geometry(entity)
            else:
                analysis_results = self._analyze_residue_contacts(
                    entity, distance_cutoff, max_rows
                )
            analysis_results["model_index"] = model_index
            analysis_results["n_models"] = len(structure)

            stats = {
                "structure_file": structure_file.name,
                "pdb_id": structure_file.stem[:4].upper(),
                "analysis_type": analysis_type,
                "chain_analyzed": chain_id if chain_id else "all_chains",
                "model_index": model_index,
                "n_models": len(structure),
                **analysis_results.get("summary_stats", {}),
            }

            logger.info(f"Structure analysis complete: {stats}")

            ir = self._create_analysis_ir(
                structure_file=structure_file,
                analysis_type=analysis_type,
                chain_id=chain_id,
                model_index=model_index,
                distance_cutoff=distance_cutoff,
            )

            return analysis_results, stats, ir

        except Exception as e:
            logger.exception(f"Error analyzing protein structure: {e}")
            raise StructureAnalysisError(f"Failed to analyze structure: {str(e)}")

    def calculate_rmsd(
        self,
        structure_file1: Path,
        structure_file2: Path,
        chain_id1: Optional[str] = None,
        chain_id2: Optional[str] = None,
        align: bool = True,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], AnalysisStep]:
        """
        Calculate RMSD between two protein structures.

        CA atoms of the first model are paired by position along each chain.
        The result counts the pairs whose two residues have the same name, so
        a caller can tell a real correspondence from two unrelated chains.

        Args:
            structure_file1: Path to first structure file
            structure_file2: Path to second structure file
            chain_id1: Chain ID in first structure (None for first available)
            chain_id2: Chain ID in second structure (None for first available)
            align: Whether to align structures before RMSD calculation

        Returns:
            Tuple[Dict, Dict, AnalysisStep]: RMSD results, stats, and IR

        Raises:
            StructureAnalysisError: If RMSD calculation fails
        """
        try:
            structure_file1, structure_file2 = Path(structure_file1), Path(structure_file2)
            logger.info(
                f"Calculating RMSD between {structure_file1.name} and {structure_file2.name}"
            )

            structure1 = self._parse_structure(structure_file1)
            structure2 = self._parse_structure(structure_file2)

            chain1 = self._get_chain(structure1[0], chain_id1)
            chain2 = self._get_chain(structure2[0], chain_id2)

            atoms1 = [atom for atom in chain1.get_atoms() if atom.get_id() == "CA"]
            atoms2 = [atom for atom in chain2.get_atoms() if atom.get_id() == "CA"]

            min_atoms = min(len(atoms1), len(atoms2))
            atoms1 = atoms1[:min_atoms]
            atoms2 = atoms2[:min_atoms]

            if len(atoms1) == 0:
                raise StructureAnalysisError(
                    "No CA atoms found for alignment. Cannot calculate RMSD."
                )
            same_name = sum(
                a.get_parent().get_resname() == b.get_parent().get_resname()
                for a, b in zip(atoms1, atoms2)
            )

            if align:
                super_imposer = Superimposer()
                super_imposer.set_atoms(atoms1, atoms2)
                rmsd = super_imposer.rms
                rotation = super_imposer.rotran[0]
                translation = super_imposer.rotran[1]

                alignment_info = {
                    "aligned": True,
                    "rotation_matrix": rotation.tolist(),
                    "translation_vector": translation.tolist(),
                }
            else:
                coords1 = np.array([atom.get_coord() for atom in atoms1])
                coords2 = np.array([atom.get_coord() for atom in atoms2])
                diff = coords1 - coords2
                rmsd = np.sqrt(np.sum(diff * diff) / len(atoms1))

                alignment_info = {"aligned": False}

            rmsd_results = {
                "rmsd": float(rmsd),
                "n_atoms_used": len(atoms1),
                "n_same_residue_name": int(same_name),
                "n_models1": len(structure1),
                "n_models2": len(structure2),
                "structure1": str(structure_file1),
                "structure2": str(structure_file2),
                "chain1": chain1.get_id(),
                "chain2": chain2.get_id(),
                **alignment_info,
            }

            stats = {
                "rmsd_angstroms": float(rmsd),
                "n_aligned_atoms": len(atoms1),
                "structure1_name": structure_file1.name,
                "structure2_name": structure_file2.name,
                "aligned": align,
                "analysis_type": "rmsd_calculation",
            }

            logger.info(f"RMSD calculated: {rmsd:.3f} Å ({len(atoms1)} atoms)")

            ir = self._create_rmsd_ir(
                structure_file1=structure_file1,
                structure_file2=structure_file2,
                align=align,
                chain_id1=chain1.get_id(),
                chain_id2=chain2.get_id(),
            )

            return rmsd_results, stats, ir

        except Exception as e:
            logger.exception(f"Error calculating RMSD: {e}")
            raise StructureAnalysisError(f"Failed to calculate RMSD: {str(e)}")

    def _parse_structure(self, structure_file: Path):
        """Parse structure file using BioPython."""
        try:
            return parse_structure(structure_file)
        except Exception as e:
            raise StructureAnalysisError(
                f"Failed to parse structure file {structure_file}: {e}"
            )

    def _get_model(self, structure, model_index: int):
        """Model ``model_index`` (0-based position in the file)."""
        models = list(structure)
        if not 0 <= model_index < len(models):
            raise StructureAnalysisError(
                f"Model index {model_index} not found; the file holds {len(models)} model(s)"
            )
        return models[model_index]

    def _get_chain(self, model, chain_id: Optional[str]):
        """Get a chain of ``model``; the first chain when ``chain_id`` is None."""
        if model.level == "S":  # a whole structure: its first model
            model = model[0]
        if chain_id:
            if chain_id not in model:
                available_chains = [c.get_id() for c in model.get_chains()]
                raise StructureAnalysisError(
                    f"Chain '{chain_id}' not found. Available chains: {available_chains}"
                )
            return model[chain_id]
        chains = list(model.get_chains())
        if not chains:
            raise StructureAnalysisError("No chains found in structure")
        return chains[0]

    def _analyze_secondary_structure(
        self, model, structure_file: Path, chain_id: Optional[str]
    ) -> Dict[str, Any]:
        """Secondary structure with DSSP (the ``mkdssp`` program must be on PATH)."""
        if shutil.which("mkdssp") is None:
            raise StructureAnalysisError(
                "the DSSP program 'mkdssp' is not on PATH; install DSSP"
            )
        dssp = DSSP(model, str(structure_file), dssp="mkdssp")
        ss_counts = {"H": 0, "B": 0, "E": 0, "G": 0, "I": 0, "T": 0, "S": 0, "-": 0}
        residue_ss = {"chain": [], "residue": [], "secondary_structure": []}
        for key in dssp.keys():
            if chain_id and key[0] != chain_id:
                continue
            ss = dssp[key][2]
            ss_counts[ss] = ss_counts.get(ss, 0) + 1
            residue_ss["chain"].append(key[0])
            residue_ss["residue"].append(int(key[1][1]))
            residue_ss["secondary_structure"].append(ss)

        total_residues = sum(ss_counts.values())
        if total_residues == 0:
            raise StructureAnalysisError("DSSP assigned no residue")
        ss_percentages = {k: (v / total_residues) * 100 for k, v in ss_counts.items()}

        return {
            "method": "DSSP",
            "secondary_structure_counts": ss_counts,
            "secondary_structure_percentages": ss_percentages,
            "residue_annotations": residue_ss,
            "summary_stats": {
                "total_residues": total_residues,
                "helix_percent": ss_percentages.get("H", 0),
                "sheet_percent": ss_percentages.get("E", 0),
                "coil_percent": ss_percentages.get("-", 0),
            },
        }

    def _analyze_geometry(self, entity) -> Dict[str, Any]:
        """Unweighted centre and radius of gyration of the kept atoms, overall and per chain."""
        chains = [entity] if entity.level == "C" else list(entity.get_chains())
        all_coords = []
        chain_data = []
        water = buffer = 0
        for chain in chains:
            residues, n_water, n_buffer = kept_residues(chain)
            water += n_water
            buffer += n_buffer
            coords = np.array([atom.get_coord() for r in residues for atom in r])
            if not len(coords):
                continue
            all_coords.extend(coords)
            center = np.mean(coords, axis=0)
            radius = np.sqrt(np.mean(np.linalg.norm(coords - center, axis=1) ** 2))
            chain_data.append(
                {
                    "chain_id": chain.get_id(),
                    "n_residues": len(residues),
                    "n_atoms": len(coords),
                    "center_of_mass": center.tolist(),
                    "radius_of_gyration": float(radius),
                }
            )
        if not all_coords:
            raise StructureAnalysisError("no protein atoms left after removing water")

        all_coords = np.array(all_coords)
        overall_center = np.mean(all_coords, axis=0)
        overall_radius = np.sqrt(
            np.mean(np.linalg.norm(all_coords - overall_center, axis=1) ** 2)
        )

        return {
            "chain_properties": chain_data,
            "overall_center_of_mass": overall_center.tolist(),
            "overall_radius_of_gyration": float(overall_radius),
            "total_atoms": len(all_coords),
            "water_excluded": water,
            "buffer_excluded": buffer,
            "summary_stats": {
                "n_chains": len(chain_data),
                "total_atoms": len(all_coords),
                "radius_of_gyration": float(overall_radius),
            },
        }

    def _analyze_residue_contacts(
        self, entity, distance_cutoff: float = 8.0, max_rows: int = 100
    ) -> Dict[str, Any]:
        """Residue pairs whose closest atoms are within ``distance_cutoff``."""
        residues, water, buffer = kept_residues(entity)

        contacts = []
        for i, res1 in enumerate(residues):
            for res2 in residues[i + 1 :]:
                min_dist = min(atom1 - atom2 for atom1 in res1 for atom2 in res2)
                if min_dist <= distance_cutoff:
                    contacts.append(
                        {
                            "residue1": f"{res1.get_parent().get_id()}:{res1.get_id()[1]}",
                            "residue2": f"{res2.get_parent().get_id()}:{res2.get_id()[1]}",
                            "distance": float(min_dist),
                        }
                    )

        return {
            "distance_cutoff": distance_cutoff,
            "n_contacts": len(contacts),
            "contacts": contacts[:max_rows],
            "water_excluded": water,
            "buffer_excluded": buffer,
            "summary_stats": {
                "n_residues": len(residues),
                "n_contacts": len(contacts),
                "avg_contacts_per_residue": (
                    len(contacts) / len(residues) if residues else 0
                ),
            },
        }

    def _create_analysis_ir(
        self,
        structure_file: Path,
        analysis_type: str,
        chain_id: Optional[str],
        model_index: int = 0,
        distance_cutoff: float = 8.0,
    ) -> AnalysisStep:
        """Create IR for structure analysis operation."""
        parameter_schema = {
            "structure_file": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=str(structure_file),
                required=True,
                description="Path to protein structure file",
            ),
            "analysis_type": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=analysis_type,
                required=False,
                validation_rule="analysis_type in ['secondary_structure', 'geometry', 'residue_contacts']",
                description="Type of structural analysis",
            ),
            "model_index": ParameterSpec(
                param_type="int",
                papermill_injectable=True,
                default_value=model_index,
                required=False,
                description="Model of a multi-model file (0 = first)",
            ),
            "distance_cutoff": ParameterSpec(
                param_type="float",
                papermill_injectable=True,
                default_value=distance_cutoff,
                required=False,
                description="Contact distance in Angstrom",
            ),
        }

        code_template = """# Analyze protein structure properties
from Bio import PDB
import numpy as np

structure_file = {{ structure_file | string | repr }}
analysis_type = {{ analysis_type | string | repr }}
chain_id = {{ chain_id | repr }}
model_index = {{ model_index }}
distance_cutoff = {{ distance_cutoff }}
buffers = {"SO4", "GOL", "EDO", "PEG"}

# Parse structure (mmCIF or PDB, by suffix)
if structure_file.lower().endswith((".cif", ".mmcif")):
    parser = PDB.MMCIFParser(QUIET=True)
else:
    parser = PDB.PDBParser(QUIET=True)
structure = parser.get_structure("protein", structure_file)
model = list(structure)[model_index]
entity = model[chain_id] if chain_id else model

# Water and buffers are left out; metals, cofactors and ligands are kept
residues = [
    r for r in entity.get_residues()
    if r.id[0] != "W" and r.get_resname().strip() not in buffers
]

if analysis_type == "secondary_structure":
    from Bio.PDB import DSSP
    dssp = DSSP(model, structure_file, dssp="mkdssp")
    ss_counts = {}
    for key in dssp.keys():
        if chain_id and key[0] != chain_id:
            continue
        ss = dssp[key][2]
        ss_counts[ss] = ss_counts.get(ss, 0) + 1
    print("Secondary structure distribution:")
    for ss, count in ss_counts.items():
        print(f"  {ss}: {count} residues")

elif analysis_type == "geometry":
    coords = np.array([atom.get_coord() for r in residues for atom in r])
    center = np.mean(coords, axis=0)  # unweighted
    distances = np.linalg.norm(coords - center, axis=1)
    radius_of_gyration = np.sqrt(np.mean(distances ** 2))
    print(f"Centre (unweighted): {center}")
    print(f"Radius of gyration: {radius_of_gyration:.2f} Å")
    print(f"Atoms used: {len(coords)}")

elif analysis_type == "residue_contacts":
    contacts = 0
    for i, res1 in enumerate(residues):
        for res2 in residues[i + 1:]:
            if min(a1 - a2 for a1 in res1 for a2 in res2) <= distance_cutoff:
                contacts += 1
    print(f"Residue contacts (<={distance_cutoff} Å): {contacts}")
    print(f"Residues: {len(residues)}")
"""

        return AnalysisStep(
            operation="biopython.analyze_structure",
            tool_name="analyze_protein_structure",
            description=f"Analyze protein structure: {analysis_type}",
            library="biopython",
            code_template=code_template,
            imports=["from Bio import PDB", "import numpy as np"],
            parameters={
                "structure_file": str(structure_file),
                "analysis_type": analysis_type,
                "chain_id": chain_id,
                "model_index": model_index,
                "distance_cutoff": distance_cutoff,
            },
            parameter_schema=parameter_schema,
            input_entities=[str(structure_file)],
            output_entities=[],
            execution_context={
                "operation_type": "structural_analysis",
                "tool": "BioPython",
                "analysis_type": analysis_type,
            },
            validates_on_export=True,
            requires_validation=False,
        )

    def _create_rmsd_ir(
        self,
        structure_file1: Path,
        structure_file2: Path,
        align: bool,
        chain_id1: Optional[str] = None,
        chain_id2: Optional[str] = None,
    ) -> AnalysisStep:
        """Create IR for RMSD calculation."""
        parameter_schema = {
            "structure_file1": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=str(structure_file1),
                required=True,
                description="Path to first structure file",
            ),
            "structure_file2": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=str(structure_file2),
                required=True,
                description="Path to second structure file",
            ),
            "align": ParameterSpec(
                param_type="bool",
                papermill_injectable=True,
                default_value=align,
                required=False,
                description="Whether to align structures before RMSD",
            ),
        }

        code_template = """# Calculate RMSD between two protein structures
from Bio import PDB
from Bio.PDB import Superimposer
import numpy as np

structure_file1 = {{ structure_file1 | string | repr }}
structure_file2 = {{ structure_file2 | string | repr }}
chain_id1 = {{ chain_id1 | repr }}
chain_id2 = {{ chain_id2 | repr }}
align = {{ align }}


def parse(path):
    if path.lower().endswith((".cif", ".mmcif")):
        return PDB.MMCIFParser(QUIET=True).get_structure("s", path)
    return PDB.PDBParser(QUIET=True).get_structure("s", path)


# CA atoms of the chosen chains of the first model, paired by position
chain1 = parse(structure_file1)[0][chain_id1]
chain2 = parse(structure_file2)[0][chain_id2]
atoms1 = [atom for atom in chain1.get_atoms() if atom.get_id() == "CA"]
atoms2 = [atom for atom in chain2.get_atoms() if atom.get_id() == "CA"]
min_atoms = min(len(atoms1), len(atoms2))
atoms1 = atoms1[:min_atoms]
atoms2 = atoms2[:min_atoms]

if align:
    super_imposer = Superimposer()
    super_imposer.set_atoms(atoms1, atoms2)
    rmsd = super_imposer.rms
    print(f"RMSD (aligned): {rmsd:.3f} Å")
else:
    coords1 = np.array([atom.get_coord() for atom in atoms1])
    coords2 = np.array([atom.get_coord() for atom in atoms2])
    diff = coords1 - coords2
    rmsd = np.sqrt(np.sum(diff * diff) / len(atoms1))
    print(f"RMSD (unaligned): {rmsd:.3f} Å")
print(f"Atoms used: {min_atoms}")
"""

        return AnalysisStep(
            operation="biopython.calculate_rmsd",
            tool_name="compare_structures",
            description=f"Calculate RMSD between two protein structures (align={align})",
            library="biopython",
            code_template=code_template,
            imports=[
                "from Bio import PDB",
                "from Bio.PDB import Superimposer",
                "import numpy as np",
            ],
            parameters={
                "structure_file1": str(structure_file1),
                "structure_file2": str(structure_file2),
                "align": align,
                "chain_id1": chain_id1,
                "chain_id2": chain_id2,
            },
            parameter_schema=parameter_schema,
            input_entities=[str(structure_file1), str(structure_file2)],
            output_entities=[],
            execution_context={
                "operation_type": "structure_comparison",
                "tool": "BioPython",
                "metric": "RMSD",
            },
            validates_on_export=True,
            requires_validation=False,
        )
