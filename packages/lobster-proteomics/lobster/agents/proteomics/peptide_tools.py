"""
Peptide expert tool factory.

8 domain tools + DELEGATE (handoff_to_supervisor) + CODE_EXEC (execute_custom_code).
All domain tools follow the 3-tuple service pattern with AQUADIF metadata.
"""

import logging
from pathlib import Path
from typing import Callable, List, Literal, Optional

from langchain_core.tools import tool

from lobster.core import session_inputs
from lobster.core.figures.export_guard import MANAGED_EXPORT_MESSAGE, export_refused
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import (
    ToolFailure,
    ToolRefusal,
    require_modality,
)

logger = logging.getLogger(__name__)

#: Longest sequence the reply still calls a peptide; longer ones are named as proteins.
PEPTIDE_MAX_LENGTH = 50
#: Score above which ``predict_peptide_activity`` writes the label "positive".
ACTIVITY_LABEL_CUT = 0.5

ActivityType = Literal["antimicrobial", "cell_penetrating", "toxic"]
Enzyme = Literal["trypsin", "chymotrypsin", "pepsin", "lys_c", "asp_n", "glu_c"]
VariantType = Literal["alanine_scan", "point_mutations", "scrambled"]
PeptideDatabase = Literal["dbaasp", "peptipedia", "all"]
ReportFormat = Literal["markdown", "csv"]


def _require_peptides_library(what: str) -> None:
    """Refuse when the ``peptides`` library (a hard dependency) cannot import."""
    try:
        import peptides  # noqa: F401
    except ImportError as error:
        raise ToolRefusal(
            what,
            f"the 'peptides' library cannot be imported ({error}); without it the "
            "values would come from a partial built-in fallback.",
            "Reinstall lobster-proteomics; it requires peptides.",
        ) from error


def create_peptide_tools(
    data_manager: DataManagerV2,
    workspace_path: Optional[Path] = None,
    agent_name: str = "peptide_expert",
) -> List[Callable]:
    """Create peptide analysis tools with service wiring.

    Returns list of 8 domain tools. DELEGATE and CODE_EXEC are added
    by the agent factory (not here).
    """
    from lobster.services.peptidomics.peptide_activity_service import (
        PeptideActivityService,
    )
    from lobster.services.peptidomics.peptide_digestion_service import (
        PeptideDigestionService,
    )
    from lobster.services.peptidomics.peptide_library_service import (
        PeptideLibraryService,
    )
    from lobster.services.peptidomics.peptide_property_service import (
        PeptidePropertyService,
    )

    property_service = PeptidePropertyService()
    activity_service = PeptideActivityService()
    digestion_service = PeptideDigestionService()
    library_service = PeptideLibraryService()

    def _sequence_modality(modality_name: str, what: str):
        """The modality ``modality_name``, refusing when it holds no sequences."""
        adata = require_modality(data_manager, modality_name, what=what)
        if "sequence" not in adata.obs.columns:
            raise ToolRefusal(
                what,
                f"modality '{modality_name}' has no 'sequence' column in obs.",
                "Import sequences with import_peptide_sequences, or name a modality "
                "that holds them.",
                valid_values=list(adata.obs.columns),
            )
        return adata

    # =========================================================================
    # TOOL 1: import_peptide_sequences
    # =========================================================================

    @tool
    def import_peptide_sequences(
        file_path: str,
        modality_name: str = "peptides",
        format: str = "auto",
    ) -> str:
        """Load peptide sequences from FASTA, CSV, or TSV. Auto-detects format.

        Args:
            file_path: Path to input file (FASTA/CSV/TSV)
            modality_name: Name for the peptide modality
            format: File format — "fasta", "csv", "tsv", or "auto"
        """
        from lobster.tools.filesystem_tools import _resolve_safe_path

        what = f"cannot import peptides from '{file_path}'"
        loaded = data_manager.list_modalities()
        if modality_name in loaded:
            raise ToolRefusal(
                what,
                f"a modality named '{modality_name}' is already loaded; importing "
                "would replace it.",
                "Call the tool again with a new modality_name.",
                valid_values=[f"{modality_name}_2"],
            )
        if workspace_path and not Path(file_path).is_absolute():
            try:
                resolved = _resolve_safe_path(workspace_path, file_path)
            except ValueError as e:
                raise ToolRefusal(
                    what, str(e), "Use a path inside the workspace."
                ) from e
        else:
            resolved = Path(file_path)
        if not resolved.exists():
            raise ToolRefusal(
                what,
                f"the file {resolved} does not exist.",
                "Check the path, then call the tool again.",
            )

        try:
            adata, stats, ir = library_service.import_sequences(
                str(resolved), format=format
            )
        except ValueError as e:
            raise ToolRefusal(
                what, str(e), "Check that the file is FASTA, CSV or TSV."
            ) from e
        if stats["n_sequences"] == 0:
            raise ToolRefusal(
                what,
                f"the file holds no valid peptide sequence ({stats['n_invalid']} "
                "entries skipped: non-standard residues or length outside 2-100).",
                "Check the file content and format, then call the tool again.",
                valid_values=["fasta", "csv", "tsv"],
            )
        # An export never overwrites the file this read.
        read_files = session_inputs.note_import(data_manager, resolved)

        data_manager.store_modality(
            name=modality_name,
            adata=adata,
            step_summary=f"Imported {stats['n_sequences']} peptide sequences from {resolved.name}",
        )

        data_manager.log_tool_usage(
            tool_name="import_peptide_sequences",
            parameters={
                "file_path": str(resolved),
                "format": stats["format"],
                "read_files": read_files,
            },
            description=f"Import {stats['n_sequences']} peptides from {resolved.name}",
            ir=ir,
            agent=agent_name,
        )

        result = f"STATUS: complete\npeptides_imported={stats['n_sequences']}"
        if stats.get("names"):
            result += f"\nnames={stats['names']}; full headers in obs['header']"
        if stats.get("repeated_headers"):
            repeated = stats["repeated_headers"]
            result += (
                f"\nrepeated_headers={len(repeated)} (identical FASTA headers, so the "
                f"names repeat; tell these apart by sequence: {', '.join(repeated[:10])})"
            )
        if stats["n_invalid"]:
            result += f"\ninvalid_skipped={stats['n_invalid']}"
        too_long = adata.obs_names[adata.obs["length"] > PEPTIDE_MAX_LENGTH].tolist()
        if too_long:
            shown = ", ".join(too_long[:10]) + (" ..." if len(too_long) > 10 else "")
            result += (
                f"\nlonger_than_{PEPTIDE_MAX_LENGTH}={len(too_long)} "
                f"(protein-length sequences, not peptides: {shown})"
            )
        result += f"\nmodality='{modality_name}'"
        return result

    import_peptide_sequences.metadata = {"categories": ["IMPORT"], "provenance": True}
    import_peptide_sequences.tags = ["IMPORT"]

    # =========================================================================
    # TOOL 2: calculate_peptide_properties
    # =========================================================================

    @tool
    def calculate_peptide_properties(
        modality_name: str,
        properties: str = "all",
    ) -> str:
        """Calculate physicochemical properties (MW, pI, charge, GRAVY, Boman, etc.).

        Args:
            modality_name: Peptide modality to analyze
            properties: Comma-separated list or "all"
        """
        what = f"cannot calculate properties of '{modality_name}'"
        adata = _sequence_modality(modality_name, what)
        _require_peptides_library(what)

        prop_list = (
            None if properties == "all" else [p.strip() for p in properties.split(",")]
        )

        adata_out, stats, ir = property_service.calculate_properties(
            adata, properties=prop_list
        )

        result_name = f"{modality_name}_properties"
        data_manager.store_modality(
            name=result_name,
            adata=adata_out,
            parent_name=modality_name,
            step_summary=f"Properties: {', '.join(stats['properties_computed'])}",
        )
        data_manager.log_tool_usage(
            tool_name="calculate_peptide_properties",
            parameters={"modality_name": modality_name, "properties": properties},
            description=f"Computed {len(stats['properties_computed'])} properties for {stats['n_peptides']} peptides",
            ir=ir,
            agent=agent_name,
        )

        return (
            f"STATUS: complete\n"
            f"peptides_analyzed={stats['n_peptides']}\n"
            f"properties={','.join(stats['properties_computed'])}\n"
            f"modality='{result_name}'\n"
            f"method={stats['method']}"
        )

    calculate_peptide_properties.metadata = {
        "categories": ["ANALYZE"],
        "provenance": True,
    }
    calculate_peptide_properties.tags = ["ANALYZE"]

    # =========================================================================
    # TOOL 3: predict_peptide_activity
    # =========================================================================

    @tool
    def predict_peptide_activity(
        modality_name: str,
        activity_type: ActivityType = "antimicrobial",
    ) -> str:
        """Score peptides with a rule-based heuristic (a ranking, not a validated prediction).

        Args:
            modality_name: Peptide modality to analyze
            activity_type: "antimicrobial", "cell_penetrating", or "toxic"
        """
        what = f"cannot score activity of '{modality_name}'"
        adata = _sequence_modality(modality_name, what)
        _require_peptides_library(what)

        adata_out, stats, ir = activity_service.predict_activity(
            adata, activity_type=activity_type
        )

        result_name = f"{modality_name}_{activity_type}"
        data_manager.store_modality(
            name=result_name,
            adata=adata_out,
            parent_name=modality_name,
            step_summary=f"{activity_type}: {stats['n_positive']}/{stats['n_scored']} positive",
        )
        data_manager.log_tool_usage(
            tool_name="predict_peptide_activity",
            parameters={"modality_name": modality_name, "activity_type": activity_type},
            description=f"{activity_type} prediction: {stats['n_positive']} positive",
            ir=ir,
            agent=agent_name,
        )

        return (
            f"STATUS: complete\n"
            f"activity_type={activity_type}\n"
            f"peptides_scored={stats['n_scored']}\n"
            f"positive={stats['n_positive']}\n"
            f"negative={stats['n_negative']}\n"
            f"mean_score={stats['mean_score']:.3f}\n"
            f"method={stats['method']}\n"
            f"note=heuristic ranking, not a validated prediction; label 'positive' "
            f"means score > {ACTIVITY_LABEL_CUT}, a fixed cut with no calibration\n"
            f"modality='{result_name}'"
        )

    predict_peptide_activity.metadata = {"categories": ["ANALYZE"], "provenance": True}
    predict_peptide_activity.tags = ["ANALYZE"]

    # =========================================================================
    # TOOL 4: simulate_enzymatic_digestion
    # =========================================================================

    @tool
    def simulate_enzymatic_digestion(
        modality_name: str,
        enzyme: Enzyme = "trypsin",
        missed_cleavages: int = 0,
        min_length: int = 6,
        max_length: int = 50,
    ) -> str:
        """In silico enzymatic digestion of protein/peptide sequences.

        Args:
            modality_name: Modality containing sequences
            enzyme: Enzyme — "trypsin", "chymotrypsin", "pepsin", "lys_c", "asp_n", "glu_c"
            missed_cleavages: Allowed missed cleavages (0-3)
            min_length: Minimum fragment length
            max_length: Maximum fragment length
        """
        adata = _sequence_modality(
            modality_name, f"cannot digest '{modality_name}'"
        )

        adata_out, stats, ir = digestion_service.digest(
            adata,
            enzyme=enzyme,
            missed_cleavages=missed_cleavages,
            min_length=min_length,
            max_length=max_length,
        )

        result_name = f"{modality_name}_{enzyme}_digest"
        data_manager.store_modality(
            name=result_name,
            adata=adata_out,
            parent_name=modality_name,
            step_summary=f"{enzyme} digest: {stats['n_fragments']} fragments",
        )
        data_manager.log_tool_usage(
            tool_name="simulate_enzymatic_digestion",
            parameters={
                "modality_name": modality_name,
                "enzyme": enzyme,
                "missed_cleavages": missed_cleavages,
                "min_length": min_length,
                "max_length": max_length,
            },
            description=f"{enzyme} digest: {stats['n_fragments']} fragments from {stats['n_parents']} sequences",
            ir=ir,
            agent=agent_name,
        )

        return (
            f"STATUS: complete\n"
            f"enzyme={enzyme}\n"
            f"missed_cleavages={missed_cleavages}\n"
            f"parent_sequences={stats['n_parents']}\n"
            f"fragments={stats['n_fragments']}\n"
            f"unique_fragments={stats['n_unique_fragments']}\n"
            f"mean_length={stats['mean_fragment_length']:.1f}\n"
            f"length_range={stats['length_range']}\n"
            f"modality='{result_name}'"
        )

    simulate_enzymatic_digestion.metadata = {
        "categories": ["ANALYZE"],
        "provenance": True,
    }
    simulate_enzymatic_digestion.tags = ["ANALYZE"]

    # =========================================================================
    # TOOL 5: filter_peptides
    # =========================================================================

    @tool
    def filter_peptides(
        modality_name: str,
        min_length: int = 0,
        max_length: int = 100,
        min_charge: float = -100,
        max_charge: float = 100,
        min_hydrophobicity: float = -10,
        max_hydrophobicity: float = 10,
        min_activity_score: float = 0.0,
        activity_column: str = "",
    ) -> str:
        """Filter peptide library by property thresholds.

        Args:
            modality_name: Peptide modality to filter
            min_length: Minimum peptide length
            max_length: Maximum peptide length
            min_charge: Minimum charge
            max_charge: Maximum charge
            min_hydrophobicity: Minimum GRAVY score
            max_hydrophobicity: Maximum GRAVY score
            min_activity_score: Minimum activity prediction score
            activity_column: Activity score column to filter on
        """
        what = f"cannot filter '{modality_name}'"
        adata = require_modality(data_manager, modality_name, what=what)
        try:
            adata_filtered, stats, ir = library_service.filter_peptides(
                adata,
                min_length=min_length,
                max_length=max_length,
                min_charge=min_charge,
                max_charge=max_charge,
                min_hydrophobicity=min_hydrophobicity,
                max_hydrophobicity=max_hydrophobicity,
                min_activity_score=min_activity_score,
                activity_column=activity_column,
            )
        except ValueError as e:
            raise ToolRefusal(
                what,
                f"{e}.",
                "Compute the column first (calculate_peptide_properties or "
                "predict_peptide_activity), or drop that bound.",
                valid_values=list(adata.obs.columns),
            ) from e
        n_before, n_after = stats["n_before"], stats["n_after"]

        result_name = f"{modality_name}_filtered"
        data_manager.store_modality(
            name=result_name,
            adata=adata_filtered,
            parent_name=modality_name,
            step_summary=f"Filtered: {n_before} → {n_after} peptides",
        )

        data_manager.log_tool_usage(
            tool_name="filter_peptides",
            parameters={
                "modality_name": modality_name,
                "min_length": min_length,
                "max_length": max_length,
                "min_charge": min_charge,
                "max_charge": max_charge,
                "min_hydrophobicity": min_hydrophobicity,
                "max_hydrophobicity": max_hydrophobicity,
                "min_activity_score": min_activity_score,
                "activity_column": activity_column,
            },
            description=f"Filter: {n_before} → {n_after}",
            ir=ir,
            agent=agent_name,
        )

        return (
            f"STATUS: complete\n"
            f"before={n_before}\n"
            f"after={n_after}\n"
            f"removed={n_before - n_after}\n"
            f"modality='{result_name}'"
        )

    filter_peptides.metadata = {"categories": ["FILTER"], "provenance": True}
    filter_peptides.tags = ["FILTER"]

    # =========================================================================
    # TOOL 6: annotate_peptide_activity
    # =========================================================================

    @tool
    def annotate_peptide_activity(
        modality_name: str,
        database: PeptideDatabase = "dbaasp",
    ) -> str:
        """Cross-reference sequences against peptide databases for known activities.

        Args:
            modality_name: Peptide modality to annotate
            database: Database to query — "dbaasp", "peptipedia", or "all"
        """
        adata = _sequence_modality(modality_name, f"cannot annotate '{modality_name}'")

        from lobster.tools.providers.dbaasp_provider import DBAASPProvider
        from lobster.tools.providers.peptipedia_provider import PeptipediaProvider

        class _StrictProvider:
            """Provider whose failed lookups raise, so the call cannot report
            'annotated=0' for a database that could not be read."""

            def __init__(self, cls):
                self.cls = cls

            def __call__(self):
                provider = self.cls()
                inner = provider._make_request

                def strict(url, params=None):
                    data = inner(url, params)
                    if data is None:
                        raise ConnectionError(f"{provider.source.value} returned no data")
                    return data

                provider._make_request = strict
                return provider

        providers_map = {
            "dbaasp": _StrictProvider(DBAASPProvider),
            "peptipedia": _StrictProvider(PeptipediaProvider),
        }
        selected = (
            list(providers_map.values())
            if database == "all"
            else [providers_map[database]]
        )

        adata_out, stats, ir = library_service.annotate_known_activity(
            adata, providers=selected, database=database
        )
        n_annotated, n_queried = stats["n_annotated"], stats["n_queried"]
        if stats["n_lookups"] and stats["n_failed_lookups"] == stats["n_lookups"]:
            raise ToolFailure(
                f"cannot annotate '{modality_name}'",
                f"all {stats['n_lookups']} lookups in {database} failed (network or "
                "database error); no peptide was annotated.",
            )

        result_name = f"{modality_name}_annotated"
        data_manager.store_modality(
            name=result_name,
            adata=adata_out,
            parent_name=modality_name,
            step_summary=f"Annotated: {n_annotated}/{n_queried} with known activities",
        )

        data_manager.log_tool_usage(
            tool_name="annotate_peptide_activity",
            parameters={"modality_name": modality_name, "database": database},
            description=f"Annotated {n_annotated}/{n_queried} peptides",
            ir=ir,
            agent=agent_name,
        )

        return (
            f"STATUS: complete\n"
            f"peptides_queried={n_queried}\n"
            f"annotated={n_annotated}\n"
            f"failed_lookups={stats['n_failed_lookups']}/{stats['n_lookups']}\n"
            f"database={database}\n"
            f"modality='{result_name}'"
        )

    annotate_peptide_activity.metadata = {
        "categories": ["ANNOTATE"],
        "provenance": True,
    }
    annotate_peptide_activity.tags = ["ANNOTATE"]

    # =========================================================================
    # TOOL 7: generate_peptide_variants
    # =========================================================================

    @tool
    def generate_peptide_variants(
        modality_name: str,
        variant_type: VariantType = "alanine_scan",
        target_peptide: str = "",
    ) -> str:
        """Generate sequence variants for SAR (structure-activity relationships).

        Args:
            modality_name: Peptide modality
            variant_type: "alanine_scan", "point_mutations", or "scrambled"
            target_peptide: Unique peptide label to target (empty = first row by
                position, including when labels repeat). Missing or ambiguous
                explicit labels are rejected. Notebook replay fails closed if
                its current library differs from this recorded input.
        """
        what = f"cannot generate variants from '{modality_name}'"
        adata = _sequence_modality(modality_name, what)

        try:
            adata_out, stats, ir = library_service.generate_variants(
                adata, variant_type=variant_type, target_peptide=target_peptide
            )
        except ValueError as e:
            raise ToolRefusal(
                what,
                str(e),
                "Name one peptide label from the library as target_peptide, or "
                "leave it empty for the first row.",
                valid_values=adata.obs_names[:20],
            ) from e
        parent_name, n_variants = stats["parent"], stats["n_variants"]

        result_name = f"{modality_name}_{variant_type}"
        data_manager.store_modality(
            name=result_name,
            adata=adata_out,
            parent_name=modality_name,
            step_summary=f"{variant_type}: {n_variants} variants of {parent_name}",
        )

        data_manager.log_tool_usage(
            tool_name="generate_peptide_variants",
            parameters={
                "modality_name": modality_name,
                "variant_type": variant_type,
                "target_peptide": target_peptide,
                "parent": parent_name,
                "parent_sequence": stats["parent_sequence"],
                "parent_position": stats["parent_position"],
            },
            description=f"{variant_type}: {n_variants} variants",
            ir=ir,
            agent=agent_name,
        )

        return (
            f"STATUS: complete\n"
            f"variant_type={variant_type}\n"
            f"parent={parent_name}\n"
            f"parent_sequence={stats['parent_sequence']}\n"
            f"variants_generated={n_variants}\n"
            f"modality='{result_name}'"
        )

    generate_peptide_variants.metadata = {
        "categories": ["ANALYZE"],
        "provenance": True,
    }
    generate_peptide_variants.tags = ["ANALYZE"]

    # =========================================================================
    # TOOL 8: export_peptide_report
    # =========================================================================

    @tool
    def export_peptide_report(
        modality_name: str,
        output_format: ReportFormat = "markdown",
    ) -> str:
        """Export peptide analysis report with properties, predictions, and summary.

        Args:
            modality_name: Peptide modality to report on
            output_format: "markdown" (returned as text) or "csv" (obs table written to exports)
        """
        adata = require_modality(
            data_manager, modality_name, what=f"cannot report on '{modality_name}'"
        )

        if output_format == "csv":
            import re as _re

            safe_name = _re.sub(r"[^\w\-]", "_", modality_name)
            csv_path = data_manager.exports_dir / f"{safe_name}_report.csv"
            if export_refused(data_manager.workspace_path, csv_path):
                return MANAGED_EXPORT_MESSAGE  # e.g. the file is a link into a figure
            stats, ir = library_service.export_report_csv(adata, csv_path)

            data_manager.log_tool_usage(
                tool_name="export_peptide_report",
                parameters={"modality_name": modality_name, "format": "csv"},
                description=f"Exported CSV: {csv_path}",
                ir=ir,
                agent=agent_name,
            )
            return f"STATUS: complete\nformat=csv\nfile={csv_path}\nrows={stats['rows']}"

        report, ir = library_service.render_report(adata, modality_name)
        data_manager.log_tool_usage(
            tool_name="export_peptide_report",
            parameters={"modality_name": modality_name, "format": "markdown"},
            description=f"Generated report for {adata.n_obs} peptides",
            ir=ir,
            agent=agent_name,
        )

        return report

    export_peptide_report.metadata = {"categories": ["UTILITY"], "provenance": False}
    export_peptide_report.tags = ["UTILITY"]

    # =========================================================================
    # Return all 8 domain tools
    # =========================================================================

    tools = [
        import_peptide_sequences,
        calculate_peptide_properties,
        predict_peptide_activity,
        simulate_enzymatic_digestion,
        filter_peptides,
        annotate_peptide_activity,
        generate_peptide_variants,
        export_peptide_report,
    ]
    return [apply_tool_contract(t) for t in tools]
