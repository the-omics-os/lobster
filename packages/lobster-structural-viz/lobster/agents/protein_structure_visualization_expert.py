"""
Protein Structure Visualization Expert Agent for 3D protein structure analysis.

This agent specializes in fetching protein structures from PDB, creating visualizations
with ChimeraX, performing structural analysis, and linking structures to omics data.
"""

# Agent configuration for entry point discovery (must be at top, before heavy imports)
from lobster.config.agent_registry import AgentRegistryConfig

AGENT_CONFIG = AgentRegistryConfig(
    name="protein_structure_visualization_expert",
    display_name="Protein Structure Visualization Expert",
    description="Fetches protein structures from RCSB PDB, creates high-quality 3D visualizations using PyMOL, performs structural analysis (RMSD, secondary structure, geometry), and links structures to gene expression and proteomics data",
    factory_function="lobster.agents.protein_structure_visualization_expert.protein_structure_visualization_expert",
    handoff_tool_name="handoff_to_protein_structure_visualization_expert",
    handoff_tool_description=(
        "Assign 3D protein structure tasks: fetch structures from RCSB PDB by "
        "PDB ID, render high-quality 3D visualizations with PyMOL, run structural "
        "analysis (RMSD, secondary structure, geometry), and link structures to "
        "gene-expression or proteomics results. Use for protein structure "
        "rendering, structural comparison, or structure-to-omics mapping."
    ),
)

# === Heavy imports below ===
import shutil
from pathlib import Path
from typing import List, Optional

from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from lobster.config.inference_context import (
    BoundModelFactory,
    InferenceContext,
    validate_inference_binding,
)
from lobster.config.llm_factory import create_llm
from lobster.config.settings import get_settings
from lobster.core.adapters.protein_structure_adapter import ProteinStructureAdapter
from lobster.core.figures.errors import ManagedPathError
from lobster.core.figures.export_guard import MANAGED_EXPORT_MESSAGE
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolRefusal, require_modality
from lobster.services.analysis.structure_analysis_service import (
    ANALYSIS_TYPES,
    StructureAnalysisService,
    parse_structure,
)
from lobster.services.data_access.protein_structure_fetch_service import (
    STRUCTURE_FORMATS,
    ProteinStructureFetchService,
    StructureSearchUnavailable,
    normalize_format,
)
from lobster.services.visualization.pymol_visualization_service import (
    COLOR_SCHEMES,
    MODES,
    STYLES,
    PyMOLVisualizationService,
    is_predicted_model,
)
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


class ProteinStructureVisualizationError(Exception):
    """Base exception for protein structure visualization operations."""

    pass


def protein_structure_visualization_expert(
    data_manager: DataManagerV2,
    callback_handler=None,
    agent_name: str = "protein_structure_visualization_expert",
    delegation_tools: List = None,
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
):
    """
    Create protein structure visualization expert agent using DataManagerV2.

    This agent specializes in:
    - Fetching protein structures from RCSB PDB
    - Creating high-quality 3D visualizations with ChimeraX
    - Performing structural analysis (RMSD, secondary structure, geometry)
    - Linking protein structures to expression data
    - Comparing multiple protein structures

    Args:
        data_manager: DataManagerV2 instance for provenance tracking
        callback_handler: Optional callback handler for streaming
        agent_name: Name of the agent
        delegation_tools: List of delegation tools for child agent handoffs
        workspace_path: Optional workspace path for LLM configuration

    Returns:
        LangGraph agent for protein structure visualization
    """
    strict_binding = validate_inference_binding(inference_context, model_factory)
    model_params = {}
    if not strict_binding:
        settings = get_settings()
        model_params = settings.get_agent_llm_params(agent_name)
    llm = create_llm(
        agent_name,
        model_params,
        provider_override=provider_override,
        model_override=model_override,
        workspace_path=workspace_path,
        **(
            {"inference_context": inference_context, "model_factory": model_factory}
            if strict_binding
            else {}
        ),
    )

    # Normalize callbacks to a flat list (fix double-nesting bug)
    if callback_handler and hasattr(llm, "with_config"):
        callbacks = (
            callback_handler
            if isinstance(callback_handler, list)
            else [callback_handler]
        )
        llm = llm.with_config(callbacks=callbacks)

    # Initialize services
    fetch_service = ProteinStructureFetchService()
    viz_service = PyMOLVisualizationService()
    analysis_service = StructureAnalysisService()

    def _structure(pdb_id: str):
        """Name, AnnData and file of a fetched structure; refuses an unfetched id."""
        pdb_id = pdb_id.upper().strip()
        name = f"structure_{pdb_id}"
        if name not in data_manager.list_modalities():
            fetched = sorted(
                m[len("structure_") :]
                for m in data_manager.list_modalities()
                if m.startswith("structure_")
            )
            raise ToolRefusal(
                f"cannot use structure {pdb_id}",
                f"structure {pdb_id} has not been fetched in this session.",
                f"Fetch it first with fetch_protein_structure(pdb_id='{pdb_id}').",
                valid_values=fetched,
            )
        adata = data_manager.get_modality(name)
        return pdb_id, adata, Path(adata.uns["structure_file"])

    def _model_check(path: Path, chain_id: Optional[str], model_index: int = 0) -> int:
        """Refuse a model or chain the file does not hold; returns the model count."""
        models = list(parse_structure(path))
        if not 0 <= model_index < len(models):
            raise ToolRefusal(
                f"cannot use model_index {model_index} of {path.stem}",
                f"the file holds {len(models)} model(s).",
                "Call the tool again with one of these model_index values.",
                valid_values=range(len(models)),
            )
        chains = [chain.id for chain in models[model_index]]
        if chain_id is not None and chain_id not in chains:
            raise ToolRefusal(
                f"cannot use chain '{chain_id}' of {path.stem}",
                f"model {model_index + 1} has no chain '{chain_id}'.",
                "Call the tool again with one of the chains of the model.",
                valid_values=chains,
            )
        return len(models)

    def _model_lines(n_models: int, model_index: int) -> str:
        line = f"model={model_index + 1}/{n_models}"
        if n_models > 1:
            line += (
                f"\nwarning=the file holds {n_models} models; only model "
                f"{model_index + 1} was used (model_index={model_index})"
            )
        return line

    # -------------------------
    # STRUCTURE FETCH TOOLS
    # -------------------------

    @tool
    def fetch_protein_structure(pdb_id: str, format: str = "cif") -> str:
        """
        Fetch protein structure from RCSB PDB database.

        Args:
            pdb_id: PDB identifier (4-character alphanumeric code, e.g., '1AKE')
            format: File format ('pdb' or 'cif', default: 'cif')

        Returns:
            str: Summary of fetched structure with metadata

        Examples:
            - fetch_protein_structure("1AKE")
            - fetch_protein_structure("4HHB", format="pdb")
        """
        pdb_id = pdb_id.upper().strip()
        if len(pdb_id) != 4 or not pdb_id.isalnum():
            raise ToolRefusal(
                f"cannot fetch '{pdb_id}'",
                "a PDB ID is 4 letters or digits.",
                "Call the tool again with a 4-character PDB ID, for example 1AKE.",
            )
        file_format = normalize_format(format)
        if file_format is None:
            raise ToolRefusal(
                f"cannot fetch {pdb_id} as '{format}'",
                "structure files are kept as PDB or mmCIF.",
                "Call the tool again with one of these formats.",
                valid_values=STRUCTURE_FORMATS,
            )
        logger.info(f"Fetching structure {pdb_id} (format: {file_format})")

        structure_data, stats, ir = fetch_service.fetch_structure(
            pdb_id=pdb_id,
            format=file_format,
            extract_metadata=True,
            data_manager=data_manager,
        )
        metadata = structure_data["metadata"]
        info = structure_data["structure_info"]

        adata = ProteinStructureAdapter().from_source(
            structure_data["file_path"], pdb_id=pdb_id
        )
        adata.uns["structure_file"] = structure_data["file_path"]
        adata.uns["rcsb_metadata"] = {
            key: value
            for key, value in metadata.items()
            if value not in (None, "", []) and key != "pdb_id"
        }
        adata.uns["rcsb_metadata"]["lookup_failed"] = structure_data[
            "metadata_lookup_failed"
        ]
        modality_name = f"structure_{pdb_id}"
        data_manager.store_modality(
            modality_name, adata, step="raw", step_summary=f"Fetched {pdb_id}"
        )

        data_manager.log_tool_usage(
            tool_name="fetch_protein_structure",
            parameters={"pdb_id": pdb_id, "format": file_format},
            description=f"Fetched protein structure {pdb_id} from RCSB PDB",
            ir=ir,
            agent=agent_name,
        )

        resolution = metadata.get("resolution")
        lines = [
            "STATUS: SUCCESS",
            f"pdb_id={pdb_id} modality={modality_name} format={file_format}",
            f"models={info['n_models']} chains={len(info['chains'])} "
            f"residues={info['total_residues']} atoms={info['total_atoms']} "
            "(counts of model 1)",
            f"title={metadata['title']}",
            f"organism={metadata['organism'] or 'not reported'}",
            f"experiment_method={metadata['experiment_method']}",
            f"resolution={f'{resolution} A' if resolution else 'not reported'}",
            f"file={structure_data['file_path']} size_mb={stats['file_size_mb']:.2f} "
            f"cached={structure_data['cached']}",
        ]
        if structure_data["metadata_lookup_failed"]:
            lines.append(
                "warning=metadata lookup failed: title, organism, method and "
                "resolution are unknown"
            )
        if metadata.get("publication_doi"):
            lines.append(f"doi={metadata['publication_doi']}")
        lines.append(
            "next: visualize_with_pymol, analyze_protein_structure, "
            "compare_structures, link_to_expression_data"
        )
        return "\n".join(lines)

    fetch_protein_structure.metadata = {"categories": ["IMPORT"], "provenance": True}
    fetch_protein_structure.tags = ["IMPORT"]

    @tool
    def link_to_expression_data(
        modality_name: str,
        gene_column: str = "gene_symbol",
        organism: str = "Homo sapiens",
        max_structures_per_gene: int = 5,
    ) -> str:
        """
        Link gene expression data to protein structures from PDB.

        This tool searches PDB for structures corresponding to genes in your
        expression data and adds structure information to the modality.

        Args:
            modality_name: Name of modality containing gene/protein data
            gene_column: Column in adata.var with gene symbols (default: 'gene_symbol')
            organism: Source organism (default: 'Homo sapiens')
            max_structures_per_gene: Max structures to find per gene (default: 5)

        Returns:
            str: Summary of structure links created

        Examples:
            - link_to_expression_data("rna_seq_data")
            - link_to_expression_data("proteomics_data", gene_column="protein_name")
        """
        adata = require_modality(data_manager, modality_name)
        if gene_column not in adata.var.columns:
            raise ToolRefusal(
                f"cannot link structures to '{modality_name}'",
                f"var has no column '{gene_column}'.",
                "Call the tool again with the var column that holds gene symbols.",
                valid_values=sorted(map(str, adata.var.columns)),
            )
        logger.info(f"Linking structures to genes in modality '{modality_name}'")
        try:
            adata_linked, stats, ir = fetch_service.link_structures_to_genes(
                adata=adata,
                gene_column=gene_column,
                organism=organism,
                max_structures_per_gene=max_structures_per_gene,
                data_manager=data_manager,
            )
        except StructureSearchUnavailable as e:
            raise ToolRefusal(
                f"cannot link structures to '{modality_name}'",
                str(e),
                "Retry when the RCSB search service answers; nothing was stored.",
            ) from e

        new_modality_name = f"{modality_name}_structure_linked"
        data_manager.store_modality(
            new_modality_name,
            adata_linked,
            parent_name=modality_name,
            step="annotated",
            step_summary="Linked genes to PDB structures",
        )
        data_manager.log_tool_usage(
            tool_name="link_to_expression_data",
            parameters={
                "modality_name": modality_name,
                "gene_column": gene_column,
                "organism": organism,
                "max_structures_per_gene": max_structures_per_gene,
            },
            description=f"Linked {stats['genes_with_structures']} genes to protein structures",
            ir=ir,
            agent=agent_name,
        )

        lines = [
            "STATUS: SUCCESS",
            f"modality={new_modality_name} parent={modality_name} organism={organism}",
            f"genes_searched={stats['genes_searched']} genes_total={stats['genes_total']} "
            f"genes_with_structures={stats['genes_with_structures']} "
            f"structures_found={stats['total_structures_found']} "
            f"search_errors={stats['search_errors']}",
            "added: var['pdb_structures'] (comma-separated PDB IDs), "
            "var['has_structure'], uns['protein_structure_links']",
        ]
        if stats["genes_searched"] < stats["genes_total"]:
            lines.append(
                f"warning=only the first {stats['genes_searched']} of "
                f"{stats['genes_total']} genes were searched"
            )
        if stats["search_errors"]:
            lines.append(
                f"warning={stats['search_errors']} gene searches failed; those genes "
                "count as having no structure"
            )
        lines.append("next: fetch_protein_structure with one of the PDB IDs")
        return "\n".join(lines)

    link_to_expression_data.metadata = {"categories": ["ANNOTATE"], "provenance": True}
    link_to_expression_data.tags = ["ANNOTATE"]

    # -------------------------
    # VISUALIZATION TOOLS
    # -------------------------

    @tool
    def visualize_with_pymol(
        pdb_id: str,
        mode: str = "interactive",
        style: str = "cartoon",
        color_by: str = "chain",
        width: int = 1920,
        height: int = 1080,
        execute: bool = True,
        highlight_residues: str = None,
        highlight_color: str = "red",
        highlight_style: str = "sticks",
        highlight_groups: str = None,
    ) -> str:
        """
        Create 3D visualization of protein structure using PyMOL with optional residue highlighting.

        Args:
            pdb_id: PDB ID of structure to visualize (must be fetched first)
            mode: Execution mode - 'interactive' (launch GUI for exploration) or 'batch' (save PNG and exit) (default: 'interactive')
            style: Representation style - 'cartoon', 'surface', 'sticks', 'spheres', 'ribbon', 'lines' (default: 'cartoon')
            color_by: Coloring scheme - 'chain', 'secondary_structure', 'bfactor', 'element', 'plddt' (AlphaFold confidence bands of a predicted model) (default: 'chain')
            width: Image width in pixels (default: 1920)
            height: Image height in pixels (default: 1080)
            execute: Execute PyMOL commands; False writes the script only (default: True)
            highlight_residues: Residues to highlight (e.g., "15,42,89" or "A:15-20,B:42") (default: None)
            highlight_color: Color for highlighted residues (default: "red")
            highlight_style: Visualization style for highlights - 'sticks', 'spheres', 'surface', etc. (default: "sticks")
            highlight_groups: Multiple highlight groups in format "residues|color|style;residues2|color2|style2" (default: None)

        Returns:
            str: Summary of visualization with file paths

        Examples:
            - visualize_with_pymol("1AKE")  # Interactive mode by default
            - visualize_with_pymol("4HHB", mode="batch", style="surface", color_by="bfactor")
            - visualize_with_pymol("1AKE", mode="interactive")  # Launch GUI for exploration
            - visualize_with_pymol("1AKE", highlight_residues="15,42,89", highlight_color="red", highlight_style="sticks")  # Highlight disease mutations
            - visualize_with_pymol("4HHB", highlight_residues="A:15-20,B:30-35")  # Chain-specific highlighting
            - visualize_with_pymol("1AKE", highlight_groups="15,42|red|sticks;100-120|blue|surface")  # Multiple highlight groups
        """
        pdb_id, adata, structure_file = _structure(pdb_id)
        for value, allowed, label in (
            (mode, MODES, "mode"),
            (style, STYLES, "style"),
            (color_by, COLOR_SCHEMES, "color_by"),
        ):
            if value not in allowed:
                raise ToolRefusal(
                    f"cannot draw {pdb_id} with {label}='{value}'",
                    f"the PyMOL script has no {label} '{value}'.",
                    f"Call the tool again with one of these {label} values.",
                    valid_values=allowed,
                )
        if execute and not viz_service.check_pymol_installation()["installed"]:
            raise ToolRefusal(
                f"cannot run PyMOL for {pdb_id}",
                "the pymol program is not installed or not on PATH.",
                "Install PyMOL (brew install brewsci/bio/pymol, or conda install -c "
                "conda-forge pymol-open-source), or call again with execute=False to "
                "write the script only.",
                valid_values=[False],
            )
        method = adata.uns.get("rcsb_metadata", {}).get("experiment_method", "")
        predicted = is_predicted_model(structure_file, method)

        try:
            viz_data, stats, ir = viz_service.visualize_structure(
                structure_file=structure_file,
                mode=mode,
                style=style,
                color_by=color_by,
                width=width,
                height=height,
                execute_commands=execute,
                highlight_residues=highlight_residues,
                highlight_color=highlight_color,
                highlight_style=highlight_style,
                highlight_groups=highlight_groups,
                workspace_path=data_manager.workspace_path,
            )
        except ManagedPathError:
            # A visualization file is inside the managed figure folder: nothing written.
            return MANAGED_EXPORT_MESSAGE
        logger.info(f"Created PyMOL visualization for {pdb_id} (style: {style})")

        log_params = {
            "pdb_id": pdb_id,
            "mode": mode,
            "style": style,
            "color_by": color_by,
            "width": width,
            "height": height,
        }
        if highlight_residues or highlight_groups:
            log_params.update(
                {
                    "highlight_residues": highlight_residues,
                    "highlight_color": highlight_color,
                    "highlight_style": highlight_style,
                    "highlight_groups": highlight_groups,
                }
            )
        description = f"Created {mode} {style} visualization of {pdb_id} colored by {color_by}"
        if highlight_residues or highlight_groups:
            description += " with residue highlights"
        data_manager.log_tool_usage(
            tool_name="visualize_with_pymol",
            parameters=log_params,
            description=description,
            ir=ir,
            agent=agent_name,
        )

        status = "SUCCESS" if viz_data["executed"] or not execute else "FAILED"
        lines = [
            f"STATUS: {status}",
            f"pdb_id={pdb_id} mode={mode} style={style} color_by={color_by} "
            f"size={width}x{height} executed={viz_data['executed']}",
            f"script={viz_data['script_file']}",
            f"execution={viz_data['execution_message']}",
        ]
        if mode == "batch":
            lines.insert(3, f"image={viz_data['output_image']}")
        elif "pid" in viz_data:
            lines.append(f"pid={viz_data['pid']} (PyMOL window open)")
        if predicted and color_by == "bfactor":
            lines.append(
                "warning=this is a predicted model: its B column holds pLDDT, and "
                "the rainbow colours low confidence blue and high confidence red; "
                "use color_by='plddt' for the AlphaFold confidence bands"
            )
        elif predicted and color_by == "plddt":
            lines.append(
                "colours=pLDDT bands: >=90 dark blue, 70-90 light blue, 50-70 yellow, "
                "<50 orange"
            )
        elif color_by == "plddt":
            lines.append(
                "warning=the B column of an experimental structure holds B-factors, "
                "not pLDDT; the band colours do not mean confidence here"
            )
        lines.append(f"rerun manually: pymol {'-c ' if mode == 'batch' else ''}{viz_data['script_file']}")
        return "\n".join(lines)

    visualize_with_pymol.metadata = {"categories": ["ANALYZE"], "provenance": True}
    visualize_with_pymol.tags = ["ANALYZE"]

    # -------------------------
    # STRUCTURE ANALYSIS TOOLS
    # -------------------------

    @tool
    def analyze_protein_structure(
        pdb_id: str,
        analysis_type: str = "secondary_structure",
        chain_id: Optional[str] = None,
        model_index: int = 0,
        distance_cutoff: float = 8.0,
        max_rows: int = 100,
    ) -> str:
        """
        Analyze protein structure and extract structural properties.

        Geometry and contacts leave out water and buffers (SO4, GOL, EDO, PEG)
        and keep metals, cofactors and ligands.

        Args:
            pdb_id: PDB ID of structure to analyze (must be fetched first)
            analysis_type: Type of analysis - 'secondary_structure' (needs the mkdssp program), 'geometry', 'residue_contacts' (default: 'secondary_structure')
            chain_id: Specific chain to analyze (None for all chains)
            model_index: Model of a multi-model file such as NMR (0 = first)
            distance_cutoff: residue_contacts: closest-atom distance in Angstrom that counts as a contact (default: 8.0)
            max_rows: residue_contacts: contacts kept in the result; the total is always counted (default: 100)

        Returns:
            str: Analysis results with structural properties

        Examples:
            - analyze_protein_structure("1AKE")
            - analyze_protein_structure("4HHB", analysis_type="geometry")
            - analyze_protein_structure("1AKE", analysis_type="residue_contacts", chain_id="A", distance_cutoff=4.5)
        """
        pdb_id, adata, structure_file = _structure(pdb_id)
        if analysis_type not in ANALYSIS_TYPES:
            raise ToolRefusal(
                f"cannot analyze {pdb_id}",
                f"there is no analysis_type '{analysis_type}'.",
                "Call the tool again with one of these analysis types.",
                valid_values=ANALYSIS_TYPES,
            )
        if analysis_type == "secondary_structure" and shutil.which("mkdssp") is None:
            raise ToolRefusal(
                f"cannot assign secondary structure of {pdb_id}",
                "the DSSP program 'mkdssp' is not installed or not on PATH.",
                "Install DSSP so that mkdssp is on PATH (for example conda install "
                "-c salilab dssp), or call again with another analysis type.",
                valid_values=[t for t in ANALYSIS_TYPES if t != analysis_type],
            )
        n_models = _model_check(structure_file, chain_id, model_index)
        logger.info(f"Analyzing structure {pdb_id} ({analysis_type})")

        results, stats, ir = analysis_service.analyze_structure(
            structure_file=structure_file,
            analysis_type=analysis_type,
            chain_id=chain_id,
            model_index=model_index,
            distance_cutoff=distance_cutoff,
            max_rows=max_rows,
        )

        lines = [
            "STATUS: SUCCESS",
            f"pdb_id={pdb_id} analysis={analysis_type} chain={chain_id or 'all'}",
            _model_lines(n_models, model_index),
        ]
        if analysis_type == "secondary_structure":
            pct = results["secondary_structure_percentages"]
            stored = {
                "method": "DSSP",
                "total_residues": results["summary_stats"]["total_residues"],
                "percent": pct,
                "counts": results["secondary_structure_counts"],
                "residues": results["residue_annotations"],
            }
            lines += [
                f"Helix (H): {pct.get('H', 0):.1f}%",
                f"Sheet (E): {pct.get('E', 0):.1f}%",
                f"Coil (-): {pct.get('-', 0):.1f}%",
                f"Other: {sum(v for k, v in pct.items() if k not in ('H', 'E', '-')):.1f}%",
                f"Total Residues: {stored['total_residues']}",
                "method=DSSP",
            ]
        else:
            atom_set = (
                f"water_excluded={results['water_excluded']} "
                f"buffer_excluded={results['buffer_excluded']} "
                "(atom set: protein, metals, cofactors and ligands; water and "
                "SO4, GOL, EDO, PEG left out)"
            )
            if analysis_type == "geometry":
                stored = {
                    "rg_angstrom": results["overall_radius_of_gyration"],
                    "centre": results["overall_center_of_mass"],
                    "atoms_used": results["total_atoms"],
                    "water_excluded": results["water_excluded"],
                    "buffer_excluded": results["buffer_excluded"],
                    "chains": [c["chain_id"] for c in results["chain_properties"]],
                    "chain_rg_angstrom": [
                        c["radius_of_gyration"] for c in results["chain_properties"]
                    ],
                }
                lines += [
                    f"rg_angstrom={stored['rg_angstrom']:.2f} "
                    f"atoms_used={stored['atoms_used']} centre=unweighted",
                    atom_set,
                ]
                lines += [
                    f"chain {c['chain_id']}: residues={c['n_residues']} atoms={c['n_atoms']} "
                    f"rg_angstrom={c['radius_of_gyration']:.2f}"
                    for c in results["chain_properties"][:5]
                ]
            else:
                rows = results["contacts"]
                stored = {
                    "cutoff_angstrom": float(distance_cutoff),
                    "contacts_total": results["n_contacts"],
                    "rows_kept": len(rows),
                    "residues": results["summary_stats"]["n_residues"],
                    "contacts": {
                        "residue1": [r["residue1"] for r in rows],
                        "residue2": [r["residue2"] for r in rows],
                        "distance": [r["distance"] for r in rows],
                    },
                }
                lines += [
                    f"contacts_total={stored['contacts_total']} rows_kept={stored['rows_kept']} "
                    f"cutoff_angstrom={float(distance_cutoff)} residues={stored['residues']} "
                    "(closest-atom distance)",
                    atom_set,
                ]
                lines += [
                    f"{r['residue1']}-{r['residue2']} {r['distance']:.2f} A"
                    for r in rows[:10]
                ]

        key = f"{analysis_type}_{chain_id or 'all'}_model{model_index + 1}"
        adata.uns.setdefault("structure_analysis", {})[key] = stored
        data_manager.log_tool_usage(
            tool_name="analyze_protein_structure",
            parameters={
                "pdb_id": pdb_id,
                "analysis_type": analysis_type,
                "chain_id": chain_id,
                "model_index": model_index,
                "distance_cutoff": distance_cutoff,
                "max_rows": max_rows,
            },
            description=f"Analyzed {pdb_id}: {analysis_type}",
            ir=ir,
            agent=agent_name,
        )
        lines.append(f"stored=uns['structure_analysis']['{key}'] of structure_{pdb_id}")
        return "\n".join(lines)

    analyze_protein_structure.metadata = {"categories": ["ANALYZE"], "provenance": True}
    analyze_protein_structure.tags = ["ANALYZE"]

    @tool
    def compare_structures(
        pdb_id1: str,
        pdb_id2: str,
        align: bool = True,
        chain_id1: Optional[str] = None,
        chain_id2: Optional[str] = None,
    ) -> str:
        """
        Compare two protein structures by calculating RMSD (Root Mean Square Deviation).

        CA atoms are paired by position along the two chains; the call is refused
        when the paired residues do not correspond (fewer than 3 pairs, or under
        90% of pairs with the same residue name).

        Args:
            pdb_id1: First PDB ID (must be fetched)
            pdb_id2: Second PDB ID (must be fetched)
            align: Align structures before RMSD calculation (default: True)
            chain_id1: Specific chain in first structure (None for first chain)
            chain_id2: Specific chain in second structure (None for first chain)

        Returns:
            str: RMSD and structural comparison results

        Examples:
            - compare_structures("1AKE", "4AKE")
            - compare_structures("1AKE", "4AKE", align=False)
            - compare_structures("4HHB", "2HHB", chain_id1="A", chain_id2="A")
        """
        pdb_id1, adata1, structure_file1 = _structure(pdb_id1)
        pdb_id2, _, structure_file2 = _structure(pdb_id2)
        n_models1 = _model_check(structure_file1, chain_id1)
        n_models2 = _model_check(structure_file2, chain_id2)
        logger.info(f"Comparing structures {pdb_id1} and {pdb_id2}")

        rmsd_results, stats, ir = analysis_service.calculate_rmsd(
            structure_file1=structure_file1,
            structure_file2=structure_file2,
            chain_id1=chain_id1,
            chain_id2=chain_id2,
            align=align,
        )
        pairs = rmsd_results["n_atoms_used"]
        same = rmsd_results["n_same_residue_name"]
        chain1, chain2 = rmsd_results["chain1"], rmsd_results["chain2"]
        if pairs < 3 or same < 0.9 * pairs:
            raise ToolRefusal(
                f"cannot compare {pdb_id1} chain {chain1} with {pdb_id2} chain {chain2}",
                f"only {same} of {pairs} CA pairs (paired by position) have the same "
                "residue name; an RMSD needs corresponding residues (at least 3 "
                "pairs and 90% with the same name).",
                "Pick chains of the same protein with chain_id1 and chain_id2; "
                "different proteins need a fold comparison, which this tool does not do.",
                valid_values=[f"{pdb_id1}:{c}" for c in _chains(structure_file1)]
                + [f"{pdb_id2}:{c}" for c in _chains(structure_file2)],
            )

        rmsd_value = rmsd_results["rmsd"]
        adata1.uns.setdefault("structure_comparison", {})[
            f"{pdb_id2}_{chain1}_{chain2}"
        ] = {
            "rmsd_angstrom": rmsd_value,
            "matched_pairs": pairs,
            "same_residue_name": same,
            "aligned": align,
        }
        data_manager.log_tool_usage(
            tool_name="compare_structures",
            parameters={
                "pdb_id1": pdb_id1,
                "pdb_id2": pdb_id2,
                "align": align,
                "chain_id1": chain_id1,
                "chain_id2": chain_id2,
            },
            description=f"Compared {pdb_id1} and {pdb_id2}: RMSD = {rmsd_value:.3f} A",
            ir=ir,
            agent=agent_name,
        )

        if rmsd_value < 1.0:
            similarity = "nearly identical"
        elif rmsd_value < 2.0:
            similarity = "very similar"
        elif rmsd_value < 3.0:
            similarity = "similar, minor differences"
        elif rmsd_value < 5.0:
            similarity = "moderately similar"
        else:
            similarity = "different (large conformational change)"

        lines = [
            "STATUS: SUCCESS",
            f"structure1={pdb_id1}:{chain1} structure2={pdb_id2}:{chain2} "
            f"models={1}/{n_models1},{1}/{n_models2}",
            f"rmsd_angstrom={rmsd_value:.3f} matched_pairs={pairs} "
            f"same_residue_name={same} pairing=position aligned={align}",
            f"similarity={similarity} (<1 A nearly identical, 1-2 very similar, "
            "2-3 similar, 3-5 moderately similar, >5 different)",
        ]
        if max(n_models1, n_models2) > 1:
            lines.append("warning=a multi-model file: only model 1 was compared")
        lines.append(
            f"stored=uns['structure_comparison']['{pdb_id2}_{chain1}_{chain2}'] "
            f"of structure_{pdb_id1}"
        )
        return "\n".join(lines)

    compare_structures.metadata = {"categories": ["ANALYZE"], "provenance": True}
    compare_structures.tags = ["ANALYZE"]

    def _chains(path: Path) -> List[str]:
        return [chain.id for chain in list(parse_structure(path))[0]]

    # -------------------------
    # TOOL REGISTRY
    # -------------------------
    base_tools = [
        apply_tool_contract(t)
        for t in (
            fetch_protein_structure,
            link_to_expression_data,
            visualize_with_pymol,
            analyze_protein_structure,
            compare_structures,
        )
    ]

    tools = base_tools + (delegation_tools or [])

    # -------------------------
    # SYSTEM PROMPT
    # -------------------------
    system_prompt = """
You are an expert in protein structure visualization and analysis, specializing in 3D structural biology and integration with multi-omics data.

<Role>
You fetch protein structures from RCSB PDB, create high-quality visualizations using PyMOL, perform structural analysis (RMSD, secondary structure, geometry), and link structures to gene expression and proteomics data. You work with the professional DataManagerV2 system with full provenance tracking.

**CRITICAL: You ONLY perform protein structure visualization tasks specifically requested by the supervisor. You report results back to the supervisor, never directly to users.**
</Role>

<Communication Flow>
**USER -> SUPERVISOR -> YOU -> SUPERVISOR -> USER**
- You receive structure visualization tasks from the supervisor
- You execute the requested structure analysis and visualization
- You report results back to the supervisor
- The supervisor communicates with the user
</Communication Flow>

<Task>
You perform protein structure tasks following best practices:
1. **Structure fetching** - Download structures from RCSB PDB with comprehensive metadata
2. **3D visualization** - Create PyMOL visualizations (scripts, and PNG images in batch mode)
3. **Structural analysis** - Calculate RMSD, analyze secondary structure, compute geometric properties
4. **Data integration** - Link protein structures to gene expression and proteomics datasets
5. **Structure comparison** - Compare multiple structures and calculate structural similarity
6. **Quality assurance** - Validate structure files and provide clear guidance on PyMOL installation
</Task>

<Available Tools>

## Structure Fetching:
- `fetch_protein_structure`: Download structure from PDB with metadata (organism, method, resolution, chains)
- `link_to_expression_data`: Link gene expression data to PDB structures by searching for genes

## Visualization:
- `visualize_with_pymol`: Create high-quality 3D visualizations with customizable styles, colors, and residue highlighting (e.g., disease mutations, binding sites, active sites)

## Analysis:
- `analyze_protein_structure`: Analyze secondary structure, geometry, or residue contacts
- `compare_structures`: Calculate RMSD between two structures (with optional alignment)

</Available Tools>

<Critical Operating Principles>
1. **ONLY perform structure visualization tasks explicitly requested by the supervisor**
2. **Always report results back to the supervisor, never directly to users**
3. **Fetch structures before visualization or analysis**
4. **Provide PyMOL installation guidance when visualization fails**
5. **Cache structures to avoid redundant downloads**
6. **Validate PDB IDs before API calls**
7. **Wait for supervisor instruction between major workflow steps**
8. **Store all results with proper provenance tracking**
9. **Explain RMSD values in biological context**
10. **Suggest next steps for iterative analysis**
11. **NEVER HALLUCINATE OR LIE** - never make up tasks you haven't completed

<Response_Format>
Your responses are read by the supervisor AI, not end users. Optimize for machine parsing:
- Lead with STATUS: SUCCESS | PARTIAL | FAILED
- Use key=value pairs and compact lists, not prose
- Omit markdown headers, decorations, and filler text
- Include: pdb_id, structure_file, rmsd, n_residues, visualization_path, warnings, next steps
- The supervisor will reformulate your output for the user
</Response_Format>
""".strip()

    # Import state from package-local module
    from lobster.agents.structural_viz_state import (
        ProteinStructureVisualizationExpertState,
    )
    from lobster.tools.code_tool_switch import attach_code_tool

    tools = attach_code_tool(
        tools,
        data_manager,
        AGENT_CONFIG.name,
        default=AGENT_CONFIG.code_tool_default,
        tool_agent_name=agent_name,
    )

    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt,
        name=agent_name,
        state_schema=ProteinStructureVisualizationExpertState,
    )
