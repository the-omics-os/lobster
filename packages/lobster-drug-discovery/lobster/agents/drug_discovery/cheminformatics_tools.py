"""
Tool factory for the cheminformatics expert child agent.

9 tools for molecular analysis, descriptor calculation, fingerprint similarity,
ADMET prediction, 3D structure preparation, binding site identification, and
compound comparison.

All tools follow the Lobster AI tool pattern:
- Accept string parameters (LLM-friendly)
- Call stateless services returning 3-tuples
- Log with ir=ir for provenance
- Return human-readable summary strings

Cloud visualization integration:
- prepare_molecule_3d writes .sdf files to workspace/data/ for Mol* rendering
- fingerprint_similarity computes results only; figures are drawn on request
"""

import hashlib
from pathlib import Path
from typing import Callable, List

from langchain_core.tools import tool

from lobster.agents.drug_discovery.guards import require_extra, require_result
from lobster.core.figures.errors import ManagedPathError
from lobster.core.figures.export_dirs import assert_dirs_allowed
from lobster.core.figures.export_guard import (
    MANAGED_EXPORT_MESSAGE,
    MANAGED_EXPORT_REASON,
    assert_export_allowed,
    export_refused,
)
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolFailure, ToolRefusal, require_modality
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


def _run_chemistry(method, *args, **kwargs):
    """Refuse missing chemistry support or invalid SMILES, not computation failures."""
    require_extra("rdkit", "chemistry")
    from lobster.services.drug_discovery.admet_prediction_service import (
        ADMETPredictionError,
    )
    from lobster.services.drug_discovery.molecular_analysis_service import (
        MolecularAnalysisError,
    )

    try:
        result = method(*args, **kwargs)
    except (MolecularAnalysisError, ADMETPredictionError) as error:
        # These services also use their domain exceptions for failed computations.
        if not str(error).startswith("Invalid SMILES string:"):
            raise
        raise ToolRefusal(
            "cannot parse the molecular input",
            str(error),
            "Supply valid SMILES notation, then repeat the call.",
        ) from error
    require_result(result[1])
    return result


def _persist_similarity_result(
    data_manager, stats, smiles, fingerprint, radius, agent_name
):
    """Keep analysis output in the existing workspace metadata cache, not figures.

    The returned path is a declared pointer, not immutable identity. A later
    submit_figure must freeze its source payload through the trusted saver.
    """
    import json
    import uuid
    from datetime import datetime, timezone

    from lobster.services.data_access.workspace_content_service import (
        ContentType,
        MetadataContent,
        WorkspaceContentService,
    )

    matrix = stats["similarity_matrix"]
    identifiers = stats["compound_ids"]
    n = len(identifiers)
    if n != len(smiles) or len(matrix) != n or any(len(row) != n for row in matrix):
        raise ValueError(
            "Similarity result must contain the complete labelled NxN matrix"
        )
    payload = {
        "schema": "lobster.fingerprint_similarity_result/1",
        "analysis": dict(stats),
        "parameters": {
            "fingerprint": fingerprint,
            "radius": radius,
            "n_bits": stats.get("n_bits"),
        },
        "compound_mapping": [
            {"id": str(identifier), "smiles": smi}
            for identifier, smi in zip(identifiers, smiles)
        ],
        "coverage": f"all {n}x{n}, unsampled",
    }
    if len(json.dumps(payload, allow_nan=False).encode("utf-8")) > 64 * 1024 * 1024:
        raise ValueError(
            "Similarity result exceeds the 64 MiB source limit; it was not sampled"
        )
    key = f"fingerprint_similarity_{uuid.uuid4().hex}"
    content = MetadataContent(
        identifier=key,
        content_type="fingerprint_similarity",
        data=payload,
        description="Complete precomputed Tanimoto similarity result",
        source=agent_name,
        cached_at=datetime.now(timezone.utc).isoformat(),
    )
    # Folders are created only once this result's file is allowed: a refusal
    # (typed) leaves the workspace unchanged.
    workspace = Path(data_manager.workspace_path)
    service = WorkspaceContentService(data_manager, create_dirs=False)
    assert_export_allowed(
        workspace, service.content_target(content, ContentType.METADATA)
    )
    assert_dirs_allowed(workspace, service.metadata_dir)
    service.ensure_content_dirs()
    path = Path(service.write_content(content, ContentType.METADATA))
    return key, path.relative_to(workspace).as_posix()


def create_cheminformatics_tools(
    data_manager: DataManagerV2,
    molecular_analysis_service,
    admet_service,
    pubchem_service,
    compound_prep_service,
    agent_name: str = "drug_discovery_expert",
) -> List[Callable]:
    """
    Create cheminformatics tools for the cheminformatics expert child agent.

    Args:
        data_manager: DataManagerV2 instance for modality management.
        molecular_analysis_service: MolecularAnalysisService for descriptors,
            Lipinski, fingerprints, 3D prep, and comparison.
        admet_service: ADMETPredictionService for ADMET property prediction.
        pubchem_service: PubChemService for similarity search.
        compound_prep_service: CompoundPreparationService for CAS-to-SMILES
            conversion and binding site identification.

    Returns:
        List of 9 tool functions.
    """

    @tool
    def calculate_descriptors(smiles: str) -> str:
        """Calculate molecular descriptors from a SMILES string. Returns MW, LogP, TPSA, HBD, HBA, rotatable bonds, stereocenters, aromatic rings, formula. Args: smiles - SMILES representation of the molecule."""
        _, stats, ir = _run_chemistry(
            molecular_analysis_service.calculate_descriptors, smiles
        )
        data_manager.log_tool_usage(
            "calculate_descriptors",
            {"smiles": smiles},
            description="Calculated molecular descriptors from SMILES.",
            ir=ir,
            agent=agent_name,
        )

        return (
            f"Descriptors for '{smiles}':\n"
            f"  Formula: {stats.get('formula', 'N/A')}\n"
            f"  MW: {stats.get('molecular_weight', 'N/A')} Da\n"
            f"  LogP: {stats.get('logp', 'N/A')}\n"
            f"  TPSA: {stats.get('tpsa', 'N/A')} A^2\n"
            f"  HBD: {stats.get('hbd', 'N/A')}\n"
            f"  HBA: {stats.get('hba', 'N/A')}\n"
            f"  Rotatable bonds: {stats.get('rotatable_bonds', 'N/A')}\n"
            f"  Stereocenters: {stats.get('stereocenters', 'N/A')}\n"
            f"  Aromatic rings: {stats.get('aromatic_rings', 'N/A')}\n"
            f"  Heavy atoms: {stats.get('num_heavy_atoms', 'N/A')}"
        )

    calculate_descriptors.metadata = {"categories": ["ANALYZE"], "provenance": True}
    calculate_descriptors.tags = ["ANALYZE"]

    @tool
    def lipinski_check(smiles: str) -> str:
        """Check Lipinski Rule of Five compliance for oral bioavailability. A molecule passes if it violates at most 1 of 4 rules (MW<=500, LogP<=5, HBD<=5, HBA<=10). Args: smiles - SMILES representation of the molecule."""
        _, stats, ir = _run_chemistry(molecular_analysis_service.lipinski_check, smiles)
        data_manager.log_tool_usage(
            "lipinski_check",
            {"smiles": smiles},
            description="Checked Lipinski Rule of Five compliance.",
            ir=ir,
            agent=agent_name,
        )

        verdict = "PASS" if stats.get("overall_pass") else "FAIL"
        violations = stats.get("violations", 0)
        classification = stats.get("classification", "unknown")
        checks = stats.get("checks", {})

        lines = [
            f"Lipinski Rule of Five: {verdict} ({violations} violation(s), {classification})"
        ]
        for rule_name, check in checks.items():
            rule_pass = "PASS" if check.get("pass") else "FAIL"
            lines.append(
                f"  {rule_name}: {check.get('value', 'N/A')} "
                f"(threshold: {check.get('threshold', 'N/A')}) [{rule_pass}]"
            )

        return "\n".join(lines)

    lipinski_check.metadata = {"categories": ["QUALITY"], "provenance": True}
    lipinski_check.tags = ["QUALITY"]

    @tool
    def fingerprint_similarity(
        smiles_list: str, fingerprint: str = "morgan", radius: int = 2
    ) -> str:
        """Compute pairwise Tanimoto similarity matrix using molecular fingerprints. Args: smiles_list - comma-separated SMILES strings (at least 2), fingerprint - fingerprint type (default 'morgan'), radius - Morgan fingerprint radius (default 2 = ECFP4)."""
        parsed = [s.strip() for s in smiles_list.split(",") if s.strip()]
        if len(parsed) < 2:
            raise ToolRefusal(
                "too few molecules for similarity comparison",
                "At least two SMILES strings are required.",
                "Provide at least two comma-separated SMILES strings.",
            )

        _, stats, ir = _run_chemistry(
            molecular_analysis_service.fingerprint_similarity,
            parsed,
            fingerprint=fingerprint,
            radius=radius,
        )
        try:
            result_key, result_ref = _persist_similarity_result(
                data_manager, stats, parsed, fingerprint, radius, agent_name
            )
        except ManagedPathError:
            # The result file is inside the managed figure folder: nothing written.
            return MANAGED_EXPORT_MESSAGE
        data_manager.log_tool_usage(
            "fingerprint_similarity",
            {
                "smiles_list": parsed,
                "fingerprint": fingerprint,
                "radius": radius,
                "result_ref": result_ref,
            },
            description="Computed and retained the complete fingerprint similarity matrix.",
            ir=ir,
            agent=agent_name,
        )

        n = stats.get("n_compounds", 0)
        mean_sim = stats.get("mean_similarity", 0)
        max_sim = stats.get("max_similarity", 0)
        min_sim = stats.get("min_similarity", 0)

        return (
            f"Fingerprint similarity ({fingerprint}, radius={radius}):\n"
            f"  Compounds: {n}\n"
            f"  Mean similarity: {mean_sim:.4f}\n"
            f"  Max similarity: {max_sim:.4f}\n"
            f"  Min similarity: {min_sim:.4f}\n"
            f"  Matrix computed ({n}x{n} Tanimoto similarities)\n"
            f"  Result: {result_ref} (workspace_key={result_key})\n"
            "  Standard figure (on request): `chem.similarity_heatmap`"
        )

    fingerprint_similarity.metadata = {
        "categories": ["ANALYZE"],
        "provenance": True,
        "suggests_templates": ["chem.similarity_heatmap"],
    }
    fingerprint_similarity.tags = ["ANALYZE"]

    @tool
    def predict_admet(smiles: str) -> str:
        """Predict ADMET properties (absorption, distribution, metabolism, excretion, toxicity) using RDKit-based heuristics. These are computational predictions, not experimental data. Args: smiles - SMILES representation of the molecule."""
        _, stats, ir = _run_chemistry(admet_service.predict_admet, smiles)
        data_manager.log_tool_usage(
            "predict_admet",
            {"smiles": smiles},
            description="Computed heuristic ADMET predictions from SMILES.",
            ir=ir,
            agent=agent_name,
        )

        predictions = stats.get("predictions", {})
        overall = stats.get("overall_assessment", "unknown")
        n_flags = stats.get("n_flags", 0)
        flags = stats.get("overall_flags", [])

        lines = [
            f"ADMET Prediction for SMILES '{smiles[:50]}...':",
            f"  Overall: {overall} ({n_flags} flag(s))",
        ]

        if flags:
            lines.append(f"  Flags: {', '.join(flags)}")

        # Absorption
        abs_data = predictions.get("absorption", {})
        lines.append(
            f"  Absorption: oral={'likely' if abs_data.get('oral_absorption_likely') else 'unlikely'}, "
            f"Caco-2={abs_data.get('caco2_permeability_class', 'N/A')}, "
            f"solubility={abs_data.get('solubility_class', 'N/A')}"
        )

        # Distribution
        dist_data = predictions.get("distribution", {})
        lines.append(
            f"  Distribution: BBB={'permeable' if dist_data.get('bbb_permeable_likely') else 'limited'}, "
            f"Vd={dist_data.get('vd_class', 'N/A')}, "
            f"PPB={dist_data.get('ppb_estimate', 'N/A')}"
        )

        # Metabolism
        met_data = predictions.get("metabolism", {})
        lines.append(
            f"  Metabolism: stability={met_data.get('metabolic_stability_estimate', 'N/A')}, "
            f"CYP alerts={met_data.get('n_cyp_alerts', 0)}"
        )

        # Excretion
        exc_data = predictions.get("excretion", {})
        lines.append(
            f"  Excretion: route={exc_data.get('primary_excretion_route', 'N/A')}, "
            f"half-life={exc_data.get('halflife_class', 'N/A')}"
        )

        # Toxicity
        tox_data = predictions.get("toxicity", {})
        lines.append(
            f"  Toxicity: risk={tox_data.get('toxicity_risk_class', 'N/A')}, "
            f"PAINS={tox_data.get('n_pains_alerts', 0)}, "
            f"Brenk={tox_data.get('n_brenk_alerts', 0)}"
        )

        lines.append(
            "\nNote: These are computational predictions based on RDKit "
            "heuristics, not experimental measurements. BBB permeability and "
            "illustrative PAINS/Brenk structural alerts affect this heuristic "
            "assessment; they do not establish clinical suitability."
        )

        return "\n".join(lines)

    predict_admet.metadata = {"categories": ["ANALYZE"], "provenance": True}
    predict_admet.tags = ["ANALYZE"]

    @tool
    def prepare_molecule_3d(smiles: str, n_conformers: int = 1) -> str:
        """Generate 3D molecular conformation from SMILES using ETKDG embedding and MMFF94 force field optimization. Args: smiles - SMILES representation of the molecule, n_conformers - number of conformers to generate (best is selected, default 1)."""
        _, stats, ir = _run_chemistry(
            molecular_analysis_service.prepare_molecule_3d,
            smiles,
            n_conformers=n_conformers,
        )
        mol_block = stats.get("mol_block", "")
        if not mol_block:
            raise ToolFailure(
                "the 3D preparation produced no structure",
                "The service did not return a MOL block.",
            )
        data_manager.log_tool_usage(
            "prepare_molecule_3d",
            {"smiles": smiles, "n_conformers": n_conformers},
            description="Prepared a 3D molecular conformation from SMILES.",
            ir=ir,
            agent=agent_name,
        )

        # Write .sdf file to workspace for Mol* visualization in cloud UI
        sdf_file_info = ""
        ws_path = getattr(data_manager, "workspace_path", None)
        if mol_block and ws_path:
            try:
                smiles_hash = hashlib.md5(
                    smiles.encode(), usedforsecurity=False
                ).hexdigest()[:8]
                safe_name = f"molecule_{smiles_hash}"
                sdf_filename = f"{safe_name}.sdf"
                data_dir = Path(ws_path) / "data"
                sdf_path = data_dir / sdf_filename
                # A side file: inside the managed figure folder it is skipped.
                if export_refused(ws_path, data_dir, sdf_path):
                    sdf_file_info = (
                        f"\n  Structure file: not written ({MANAGED_EXPORT_REASON})"
                    )
                else:
                    data_dir.mkdir(parents=True, exist_ok=True)
                    if export_refused(ws_path, sdf_path):
                        sdf_file_info = (
                            f"\n  Structure file: not written ({MANAGED_EXPORT_REASON})"
                        )
                    else:
                        sdf_path.write_text(mol_block)
                        sdf_file_info = f"\n  Structure file: data/{sdf_filename}"
                        logger.info(f"Wrote 3D structure to {sdf_path}")
            except Exception as write_err:
                logger.warning(f"Failed to write SDF file: {write_err}")

        energy = stats.get("energy_kcal_mol")
        energy_str = f"{energy:.3f} kcal/mol" if energy is not None else "N/A"
        n_generated = stats.get("n_conformers_generated", 0)

        return (
            f"3D structure prepared for '{smiles[:50]}...':\n"
            f"  Atoms: {stats.get('num_atoms', 'N/A')} "
            f"(heavy: {stats.get('num_heavy_atoms', 'N/A')})\n"
            f"  Conformers generated: {n_generated}\n"
            f"  Best conformer energy: {energy_str}\n"
            f"  MOL block generated ({len(mol_block)} characters)"
            f"{sdf_file_info}"
        )

    prepare_molecule_3d.metadata = {"categories": ["UTILITY"], "provenance": True}
    prepare_molecule_3d.tags = ["UTILITY"]

    @tool
    def cas_to_smiles(cas_numbers: str) -> str:
        """Convert CAS registry numbers to canonical SMILES via PubChem REST API. Args: cas_numbers - comma-separated CAS numbers (e.g. '50-78-2, 64-17-5')."""
        parsed = [c.strip() for c in cas_numbers.split(",") if c.strip()]
        if not parsed:
            raise ToolRefusal(
                "no CAS numbers were supplied",
                "The CAS number list is empty.",
                "Provide at least one CAS number, for example 64-17-5.",
            )
        _, stats, ir = compound_prep_service.cas_to_smiles(parsed)
        require_result(stats)
        if not stats.get("n_resolved"):
            raise ToolFailure(
                "no CAS lookup completed",
                "; ".join(
                    f"{cas}: {error}" for cas, error in stats.get("errors", {}).items()
                )
                or "PubChem returned no resolved compounds.",
            )
        data_manager.log_tool_usage(
            "cas_to_smiles",
            {"cas_numbers": parsed},
            description="Resolved CAS registry numbers to SMILES via PubChem.",
            ir=ir,
            agent=agent_name,
        )

        n_resolved = stats.get("n_resolved", 0)
        n_requested = stats.get("n_requested", 0)
        mapping = stats.get("cas_to_smiles", {})
        errors = stats.get("errors", {})

        lines = [f"CAS-to-SMILES conversion: {n_resolved}/{n_requested} resolved"]
        for cas, smi in mapping.items():
            lines.append(f"  {cas} -> {smi}")
        for cas, err in errors.items():
            lines.append(f"  {cas} -> FAILED: {err}")

        return "\n".join(lines)

    cas_to_smiles.metadata = {"categories": ["ANNOTATE"], "provenance": True}
    cas_to_smiles.tags = ["ANNOTATE"]

    @tool
    def search_similar_compounds(
        smiles: str, threshold: int = 85, limit: int = 20
    ) -> str:
        """Search PubChem for structurally similar compounds using PubChem's own fingerprint, not the local Morgan fingerprint. Args: smiles - SMILES of query compound, threshold - similarity threshold in percent, 1 to 100 (default 85), limit - max results (default 20)."""
        if not 1 <= threshold <= 100:
            raise ToolRefusal(
                "invalid PubChem similarity threshold",
                "The threshold must be an integer from 1 to 100 percent.",
                "Repeat the search with a threshold between 1 and 100.",
            )
        _, stats, ir = pubchem_service.search_by_similarity(
            smiles, threshold=threshold, limit=limit
        )
        require_result(stats)
        data_manager.log_tool_usage(
            "search_similar_compounds",
            {"smiles": smiles, "threshold": threshold, "limit": limit},
            description="Searched PubChem for structurally similar compounds.",
            ir=ir,
            agent=agent_name,
        )

        n_results = stats.get("n_results", 0)
        compounds = stats.get("compounds", [])

        lines = [
            f"PubChem similarity search (>={threshold}%): {n_results} compounds found",
            "  Similarity uses PubChem's own fingerprint, not the local Morgan Tanimoto matrix.",
        ]
        for i, comp in enumerate(compounds[:10], 1):
            mw = comp.get("molecular_weight", "N/A")
            xlogp = comp.get("xlogp", "N/A")
            cid = comp.get("cid", "N/A")
            lipinski = comp.get("lipinski", {})
            lip_status = (
                ("pass" if lipinski.get("compliant") else "fail") if lipinski else "N/A"
            )
            lines.append(
                f"  {i}. CID={cid}: MW={mw}, XLogP={xlogp}, Lipinski={lip_status}"
            )

        if n_results > 10:
            lines.append(f"  ... and {n_results - 10} more compounds")

        return "\n".join(lines)

    search_similar_compounds.metadata = {"categories": ["ANALYZE"], "provenance": True}
    search_similar_compounds.tags = ["ANALYZE"]

    @tool
    def identify_binding_site(
        modality_name: str,
        center_mode: str = "geometric",
        radius: float = 8.0,
    ) -> str:
        """Identify binding site residues from PDB content stored as a modality. Finds residues within a radius of the center point. Args: modality_name - name of modality containing PDB content in uns['pdb_content'], center_mode - center calculation: 'geometric' (mean of CA atoms, not a pocket) or 'ligand' (first ligand residue, excluding water, buffers and ions), radius - search radius in Angstroms (default 8.0)."""
        adata = require_modality(data_manager, modality_name)
        pdb_content = adata.uns.get("pdb_content", "")
        if not pdb_content:
            raise ToolRefusal(
                "cannot identify a binding site without PDB content",
                f"Modality '{modality_name}' has no PDB content in uns['pdb_content'].",
                "Load a PDB file first, then use its modality name.",
            )
        _, stats, ir = compound_prep_service.identify_binding_site(
            pdb_content=pdb_content,
            center_mode=center_mode,
            radius=radius,
        )
        require_result(stats)
        data_manager.log_tool_usage(
            "identify_binding_site",
            {
                "modality_name": modality_name,
                "center_mode": center_mode,
                "radius": radius,
            },
            description="Identified residues near the selected structure centre.",
            ir=ir,
            agent=agent_name,
        )

        n_residues = stats.get("n_residues", 0)
        center = stats.get("center", [])
        residues = stats.get("residues", [])
        res_counts = stats.get("residue_type_counts", {})

        lines = [
            f"Binding site identified in '{modality_name}':",
            f"  Center: [{', '.join(f'{c:.1f}' for c in center)}] "
            f"(mode: {stats.get('center_mode', center_mode)})",
            f"  Radius: {radius} A",
            f"  Residues found: {n_residues}",
        ]
        for warning in stats.get("warnings", []):
            lines.append(f"  Warning: {warning}")

        if res_counts:
            top_res = sorted(res_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            lines.append(
                "  Top residue types: " + ", ".join(f"{r}({c})" for r, c in top_res)
            )

        for res in residues[:10]:
            lines.append(
                f"  {res.get('chain_id', '?')}:{res.get('res_name', '?')}"
                f"{res.get('res_seq', '?')} "
                f"(dist={res.get('distance_to_center', 0):.1f} A)"
            )
        if n_residues > 10:
            lines.append(f"  ... and {n_residues - 10} more residues")

        return "\n".join(lines)

    identify_binding_site.metadata = {"categories": ["ANALYZE"], "provenance": True}
    identify_binding_site.tags = ["ANALYZE"]

    @tool
    def compare_molecules(smiles_a: str, smiles_b: str) -> str:
        """Side-by-side comparison of two molecules' molecular properties and Tanimoto similarity. Args: smiles_a - SMILES of first molecule, smiles_b - SMILES of second molecule."""
        _, stats, ir = _run_chemistry(
            molecular_analysis_service.compare_molecules, smiles_a, smiles_b
        )
        data_manager.log_tool_usage(
            "compare_molecules",
            {"smiles_a": smiles_a, "smiles_b": smiles_b},
            description="Compared molecular properties and fingerprint similarity.",
            ir=ir,
            agent=agent_name,
        )

        tanimoto = stats.get("tanimoto_similarity", 0)
        comparison = stats.get("comparison_table", [])

        lines = [
            f"Molecule Comparison (Tanimoto similarity: {tanimoto:.4f}):",
            f"  {'Property':<25} {'Molecule A':>12} {'Molecule B':>12} {'Difference':>12}",
            f"  {'-' * 61}",
        ]

        for row in comparison:
            prop = row.get("property", "")
            val_a = row.get("molecule_a", "N/A")
            val_b = row.get("molecule_b", "N/A")
            diff = row.get("difference")
            diff_str = f"{diff:+.3f}" if diff is not None else "N/A"

            if isinstance(val_a, float):
                val_a = f"{val_a:.3f}"
            if isinstance(val_b, float):
                val_b = f"{val_b:.3f}"

            lines.append(
                f"  {prop:<25} {str(val_a):>12} {str(val_b):>12} {diff_str:>12}"
            )

        return "\n".join(lines)

    compare_molecules.metadata = {"categories": ["ANALYZE"], "provenance": True}
    compare_molecules.tags = ["ANALYZE"]

    tools = [
        calculate_descriptors,
        lipinski_check,
        fingerprint_similarity,
        predict_admet,
        prepare_molecule_3d,
        cas_to_smiles,
        search_similar_compounds,
        identify_binding_site,
        compare_molecules,
    ]
    return [apply_tool_contract(bound) for bound in tools]
