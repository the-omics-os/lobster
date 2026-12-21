"""
Variant Analysis Expert Sub-Agent for clinical variant interpretation.

This sub-agent handles post-GWAS clinical interpretation tools for genomic variants.
It is called by the parent genomics_expert via delegation tools.

Tools included:
1. normalize_variants - Trim padding bases of indels
2. predict_consequences - Ensembl VEP annotation: gene, consequence, gnomAD and
   1000 Genomes frequencies, ClinVar significance, SIFT/PolyPhen/CADD
3. prioritize_variants - Rank by consequence severity + frequency + pathogenicity
4. lookup_variant - Single-variant comprehensive lookup by rsID/coordinates
5. get_ensembl_sequence - Ensembl sequence fetch (relocated from parent)
6. summarize_modality - List/inspect loaded modalities
"""

# Agent configuration for entry point discovery (must be at top, before heavy imports)
from lobster.config.agent_registry import AgentRegistryConfig

AGENT_CONFIG = AgentRegistryConfig(
    name="variant_analysis_expert",
    display_name="Variant Analysis Expert",
    description="Clinical variant interpretation: normalization, Ensembl VEP consequences, gnomAD and 1000 Genomes frequencies, ClinVar significance, variant prioritization",
    factory_function="lobster.agents.genomics.variant_analysis_expert.variant_analysis_expert",
    handoff_tool_name=None,  # Not directly accessible from supervisor
    handoff_tool_description=None,
    supervisor_accessible=False,  # Only via genomics_expert parent
    tier_requirement="free",
)

# === Heavy imports below ===
import asyncio
import re
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

from lobster.agents.expert_builder import build_expert
from lobster.agents.genomics.state import VariantAnalysisExpertState
from lobster.agents.genomics.shared_tools import guarded_modality_summary
from lobster.config.inference_context import (
    BoundModelFactory,
    InferenceContext,
)
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolRefusal, require_modality
from lobster.services.analysis.variant_annotation_service import (
    GNOMAD_POPULATIONS,
    POPULATIONS,
    VariantAnnotationError,
    VariantAnnotationService,
    resolve_genome_build,
)
from lobster.tools._async_compat import enable_sync_fallback
from lobster.tools.knowledgebase_tools import create_summarize_modality_tool
from lobster.utils.logger import get_logger

logger = get_logger(__name__)

#: Ensembl VEP takes one GET per variant at about 15 requests per second.
LARGE_ANNOTATION = 1000

#: The forms a population key takes; POPULATIONS holds every concrete key.
POPULATION_FORMS = (
    "afr",
    "amr",
    "eas",
    "eur",
    "sas",
    "gnomade_<pop>",
    "gnomadg_<pop>",
)

#: prioritize_variants ranks research candidates; it is not a clinical call.
NOT_A_DIAGNOSIS = "Research prioritization, not a diagnosis or an ACMG class."


def variant_analysis_expert(
    data_manager: DataManagerV2,
    callback_handler=None,
    agent_name: str = "variant_analysis_expert",
    delegation_tools: list = None,
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
):
    """
    Factory function for variant analysis expert sub-agent.

    This sub-agent handles clinical variant interpretation: normalization,
    consequence prediction, and variant prioritization. It is delegated to by
    genomics_expert.

    Args:
        data_manager: DataManagerV2 instance for modality management
        callback_handler: Optional callback handler for LLM interactions
        agent_name: Name identifier for the agent instance
        delegation_tools: List of delegation tools for sub-agents
        workspace_path: Optional workspace path for LLM operations
        provider_override: Optional LLM provider override
        model_override: Optional LLM override

    Returns:
        Configured ReAct agent with variant analysis capabilities
    """

    # Initialize services
    annotation_service = VariantAnnotationService()

    # =========================================================================
    # VARIANT NORMALIZATION TOOL
    # =========================================================================

    @tool
    def normalize_variants(
        modality_name: str,
        ref_col: str = "REF",
        alt_col: str = "ALT",
    ) -> str:
        """
        Normalize variant representations: trim the padding bases shared by REF and ALT.

        Left-trims the common prefix and right-trims the common suffix of REF and
        ALT (keeping at least one base of each) and shifts POS accordingly. Run it
        BEFORE annotation or frequency lookup to compare variants on one form.
        A row whose ALT holds several alleles is refused: load the VCF again,
        because load_vcf splits such rows into separate records.

        Args:
            modality_name: Name of modality with variant data
            ref_col: Column in adata.var containing reference alleles (default "REF")
            alt_col: Column in adata.var containing alternate alleles (default "ALT")

        Returns:
            Normalization summary with the count of trimmed variants
        """
        adata = require_modality(data_manager, modality_name)
        logger.info(
            f"Normalizing variants in '{modality_name}': {adata.n_vars} variants"
        )

        adata_norm, stats, ir = annotation_service.normalize_variants(
            adata=adata,
            ref_col=ref_col,
            alt_col=alt_col,
        )

        norm_modality_name = f"{modality_name}_normalized"
        data_manager.store_modality(
            name=norm_modality_name,
            adata=adata_norm,
            parent_name=modality_name,
            step_summary=f"Normalized: {stats['n_trimmed']} trimmed",
        )

        data_manager.log_tool_usage(
            tool_name="normalize_variants",
            parameters={
                "modality_name": modality_name,
                "ref_col": ref_col,
                "alt_col": alt_col,
            },
            description=f"Normalized variants: {stats['n_trimmed']} of {stats['n_variants_after']} trimmed",
            ir=ir,
            agent=agent_name,
        )

        return f"""Variant normalization completed: '{norm_modality_name}'

**Normalization Summary:**
- Variants: {stats["n_variants_after"]:,}
- Alleles trimmed: {stats["n_trimmed"]:,}

**New modality created**: '{norm_modality_name}'
**Next steps**: Run predict_consequences("{norm_modality_name}") to annotate variant consequences"""

    normalize_variants.metadata = {"categories": ["PREPROCESS"], "provenance": True}
    normalize_variants.tags = ["PREPROCESS"]

    # =========================================================================
    # CONSEQUENCE PREDICTION TOOL
    # =========================================================================

    @tool
    def predict_consequences(
        modality_name: str,
        annotation_source: str = "ensembl_vep",
        genome_build: Optional[str] = None,
        population: Optional[str] = None,
    ) -> str:
        """
        Predict functional consequences of variants using Ensembl VEP annotation.

        Annotates every variant in the modality (batch mode) with gene names,
        consequence types (missense, synonymous, etc.), SIFT and PolyPhen
        predictions, ClinVar significance and allele frequencies: gnomAD
        (gnomad_af, af_source), 1000 Genomes global (af_1kg) and, on request,
        one population (af_<population>). Each variant carries its lookup
        status (annotation_status). One request per variant; above about 1,000
        variants filter to lead variants first (clump_results).

        For single-variant lookups by rsID or coordinates, use lookup_variant().

        Args:
            modality_name: Name of modality with variant data
            annotation_source: "ensembl_vep" (the only source; the genebe client is not supported)
            genome_build: "GRCh38" or "GRCh37". Default: the build stated by the loaded file
                         (load_vcf reads the VCF header). Required when the file states none;
                         a passed build must agree with the file.
            population: Population key for an af_<population> column, e.g. "afr", "eur",
                        "gnomadg_nfe", "gnomade_nfe". Default: none.

        Returns:
            Annotation summary with gene coverage, consequence distribution,
            ClinVar classes and failed lookups
        """
        adata = require_modality(data_manager, modality_name)

        if annotation_source != "ensembl_vep":
            raise ToolRefusal(
                f'annotation_source "{annotation_source}"',
                "the genebe client needs numpy<2 and is not supported; Ensembl VEP is the "
                "only annotation source.",
                'Call predict_consequences again with annotation_source="ensembl_vep".',
                valid_values=["ensembl_vep"],
            )

        if population is not None and str(population).lower() not in POPULATIONS:
            raise ToolRefusal(
                f'unknown population "{population}"',
                "Ensembl VEP writes allele frequencies under fixed population keys: "
                f"the 1000 Genomes super-pops, or gnomade_<pop> or gnomadg_<pop> with <pop> one of "
                f"{', '.join(GNOMAD_POPULATIONS)}.",
                "Call predict_consequences again with one of the valid populations, or "
                "without population for gnomAD and 1000 Genomes global frequencies.",
                valid_values=POPULATION_FORMS,
            )

        data_build = adata.uns.get("genome_build")
        try:
            resolve_genome_build(data_build, genome_build)
        except VariantAnnotationError as error:
            if data_build and genome_build:
                what = f"data build {data_build} != genome_build {genome_build}"
                why = "positions differ between builds"
                next_step = (
                    f'Call predict_consequences again with genome_build="{data_build}", '
                    "or lift the data over to the other build first."
                )
            else:
                what = f"'{modality_name}' states no genome build"
                why = (
                    "the file header names no reference and no contig length of a known "
                    "build; positions cannot be sent to Ensembl without one"
                )
                next_step = (
                    'Call predict_consequences again with genome_build="GRCh37" or '
                    '"GRCh38", the build of the file.'
                )
            raise ToolRefusal(
                what, why, next_step, valid_values=["GRCh37", "GRCh38"]
            ) from error

        logger.info(
            f"Predicting consequences for '{modality_name}': {adata.n_vars} variants, "
            f"source={annotation_source}, build={genome_build or data_build}, population={population}"
        )

        try:
            adata_annotated, stats, ir = annotation_service.annotate_variants(
                adata=adata,
                annotation_source=annotation_source,
                genome_build=genome_build,
                population=population,
            )
        except VariantAnnotationError as error:
            if not str(error).startswith("Ensembl VEP annotated 0 of"):
                raise
            detail = str(error).split(": ", 1)[1]
            raise ToolRefusal(
                str(error).split(": ", 1)[0],
                f"lookup status per variant: {detail}",
                "Retry later; Ensembl failed on every variant. If it fails again, filter "
                "to lead variants first (clump_results) to send fewer requests.",
            ) from error

        cons_modality_name = f"{modality_name}_consequences"
        data_manager.store_modality(
            name=cons_modality_name,
            adata=adata_annotated,
            parent_name=modality_name,
            step_summary=(
                f"Consequences: {stats['n_variants_annotated']}/{stats['n_variants']} "
                "annotated"
            ),
        )

        data_manager.log_tool_usage(
            tool_name="predict_consequences",
            parameters={
                "modality_name": modality_name,
                "annotation_source": annotation_source,
                "genome_build": stats["genome_build"],
                "population": population,
            },
            description=(
                f"Consequence prediction: {stats['n_variants_annotated']}/"
                f"{stats['n_variants']} variants annotated"
            ),
            ir=ir,
            agent=agent_name,
        )

        lines = [
            f"Consequence prediction completed: '{cons_modality_name}'",
            "",
            "**Annotation Summary:**",
            f"- Annotation source: {stats['annotation_source']} (Ensembl VEP REST)",
            f"- Genome build: {stats['genome_build']}",
        ]
        if stats.get("population"):
            lines.append(f"- Population: af_{stats['population']}")
        lines += [
            f"- Variants: {stats['n_variants']:,}",
            (
                f"- Variants annotated: {stats['n_variants_annotated']:,} "
                f"({stats['annotation_rate_pct']:.1f}%)"
            ),
        ]
        failed = {
            status: count
            for status, count in stats["status_counts"].items()
            if status != "ok"
        }
        if failed:
            detail = ", ".join(
                f"{status}: {count}" for status, count in sorted(failed.items())
            )
            lines.append(f"- Lookup failures: {detail} (annotation_status per variant)")

        lines += [
            "",
            "**Annotations Added to adata.var:**",
            "- gene_symbol, gene_id, transcript_id, consequence, biotype",
            "- gnomad_af, af_source, af_1kg",
            "- clinvar_significance, cadd_score, sift_score, sift_prediction, "
            "polyphen_score, polyphen_prediction",
            f"- Variants with gnomAD AF: {stats['n_variants'] - stats['n_af_missing']:,}"
            f" of {stats['n_variants']:,} (missing AF adds no rarity score)",
        ]

        if stats.get("top_consequences"):
            lines += ["", "**Top Consequences:**"]
            for cons, count in list(stats["top_consequences"].items())[:5]:
                lines.append(f"- {cons}: {count}")

        if stats.get("clinvar_class_counts"):
            lines += ["", "**ClinVar Classes:**"]
            for clinvar_class, count in sorted(stats["clinvar_class_counts"].items()):
                lines.append(f"- {clinvar_class}: {count}")

        if adata.n_vars > LARGE_ANNOTATION:
            lines += [
                "",
                f"**Warning:** {adata.n_vars:,} variants were annotated one request each "
                f"(above {LARGE_ANNOTATION:,}); filter to lead variants first (clump_results).",
            ]

        lines += [
            "",
            f"**New modality created**: '{cons_modality_name}'",
            f'**Next steps**: Run prioritize_variants("{cons_modality_name}") to rank the '
            'variants, or lookup_variant("<rsID>") for one variant',
        ]

        return "\n".join(lines)

    predict_consequences.metadata = {"categories": ["ANNOTATE"], "provenance": True}
    predict_consequences.tags = ["ANNOTATE"]

    # =========================================================================
    # VARIANT PRIORITIZATION TOOL
    # =========================================================================

    @tool
    def prioritize_variants(modality_name: str) -> str:
        """
        Rank variants by composite priority score combining consequence severity,
        population frequency, and pathogenicity evidence.

        Requires prior annotation (run predict_consequences first). Produces a
        priority_score (0-1) and priority_rank (1=highest) for each variant.

        Score components:
        - Consequence severity (0-0.4): frameshift/stop_gained > missense > synonymous > intronic
        - Population rarity (0-0.3): absent > rare (AF<0.01) > low_freq > common; a missing
          AF adds 0
        - Pathogenicity (0-0.3): ClinVar class by the exact terms (pathogenic, VUS; a
          conflicting record adds nothing) + CADD>20 + SIFT deleterious + PolyPhen damaging

        The score is a research ranking, not a clinical classification.

        Args:
            modality_name: Name of an annotated modality

        Returns:
            Prioritization summary with top variants and score distribution
        """
        adata = require_modality(data_manager, modality_name)
        logger.info(
            f"Prioritizing variants in '{modality_name}': {adata.n_vars} variants"
        )

        adata_pri, stats, ir = annotation_service.prioritize_variants(adata=adata)

        pri_modality_name = f"{modality_name}_prioritized"
        data_manager.store_modality(
            name=pri_modality_name,
            adata=adata_pri,
            parent_name=modality_name,
            step_summary=(
                f"Prioritized: {stats['n_high_priority']} high, "
                f"{stats['n_medium_priority']} medium priority"
            ),
        )

        data_manager.log_tool_usage(
            tool_name="prioritize_variants",
            parameters={"modality_name": modality_name},
            description=(
                f"Variant prioritization: {stats['n_high_priority']} high priority of "
                f"{stats['n_variants_scored']}"
            ),
            ir=ir,
            agent=agent_name,
        )

        lines = [
            f"Variant prioritization completed: '{pri_modality_name}'",
            "",
            "**Prioritization Summary:**",
            f"- Variants scored: {stats['n_variants_scored']:,}",
            f"- High priority (score > 0.6): {stats['n_high_priority']:,}",
            f"- Medium priority (0.3-0.6): {stats['n_medium_priority']:,}",
            f"- Low priority (< 0.3): {stats['n_low_priority']:,}",
            f"- Variants without allele frequency: {stats['n_af_missing']:,} (no rarity score)",
        ]

        if stats.get("clinvar_class_counts"):
            lines.append(
                "- ClinVar classes: "
                + ", ".join(
                    f"{clinvar_class} {count}"
                    for clinvar_class, count in sorted(
                        stats["clinvar_class_counts"].items()
                    )
                )
            )

        lines += ["", "**Top Variants:**"]

        for i, var in enumerate(stats.get("top_variants", [])[:10], 1):
            line = (
                f"{i}. {var['variant_id']}: score={var['priority_score']:.3f} "
                f"(rank #{var['priority_rank']})"
            )
            if var.get("consequence"):
                line += f" [{var['consequence']}]"
            lines.append(line)

        lines += [
            "",
            f"**New modality created**: '{pri_modality_name}'",
            "**Results stored in**: adata.var['priority_score'] and adata.var['priority_rank']",
            f"**Note**: {NOT_A_DIAGNOSIS}",
        ]

        return "\n".join(lines)

    prioritize_variants.metadata = {"categories": ["ANALYZE"], "provenance": True}
    prioritize_variants.tags = ["ANALYZE"]

    # =========================================================================
    # SINGLE-VARIANT LOOKUP TOOL
    # =========================================================================

    # Lazy-loaded EnsemblService for single-variant lookups
    _ensembl_service = None

    def _get_ensembl():
        nonlocal _ensembl_service
        if _ensembl_service is None:
            from lobster.services.data_access.ensembl_service import EnsemblService

            _ensembl_service = EnsemblService()
        return _ensembl_service

    @tool
    def lookup_variant(
        notation: str,
        species: str = "human",
        notation_type: str = "id",
    ) -> str:
        """
        Comprehensive single-variant lookup by rsID or genomic coordinates.

        Returns all available information for one variant from Ensembl VEP:
        consequences, gnomAD and 1000 Genomes frequencies, ClinVar significance,
        SIFT/PolyPhen scores, affected genes and transcripts. Does NOT require
        a loaded modality and stores nothing. The report is research information,
        not a clinical classification.

        Args:
            notation: Variant identifier in one of these formats:
                - rsID: "rs1042522" (use notation_type="id")
                - HGVS genomic: "9:g.22125503G>C" (use notation_type="hgvs")
                - Region: "9:22125503-22125503:1/C" (use notation_type="region")
            species: Species name (default "human")
            notation_type: "id" (default, for rsIDs), "hgvs", or "region"

        Returns:
            Comprehensive variant report with consequences, frequencies, clinical significance
        """
        # A position is not an identifier, and Ensembl needs its allele change.
        has_allele = re.search(r"/|>|del|ins|dup", notation, re.IGNORECASE)
        if ":" in notation and (notation_type == "id" or not has_allele):
            raise ToolRefusal(
                f"cannot look up '{notation}'",
                "a genomic position needs its allele change, in HGVS or region form; "
                "notation_type 'id' takes identifiers such as rs1042522.",
                'Call again with notation="9:g.22125503G>C", notation_type="hgvs", '
                'or notation="9:22125503-22125503:1/C", notation_type="region".',
            )
        service = _get_ensembl()
        results = service.get_variant_consequences(
            notation=notation,
            species=species,
            notation_type=notation_type,
        )

        if not results:
            raise ToolRefusal(
                f"no variant found for '{notation}'",
                f"Ensembl returned no annotation for notation_type '{notation_type}'.",
                "Check the identifier, or call lookup_variant again with another notation_type.",
                valid_values=["id", "hgvs", "region"],
            )

        # Handle both list and single-result responses
        entries = results if isinstance(results, list) else [results]
        entry = entries[0]

        # === Build comprehensive report ===
        lines = [f"## Comprehensive Variant Report: {notation}\n"]

        # Basic Info
        most_severe = entry.get("most_severe_consequence", "unknown")
        allele_string = entry.get("allele_string", "")
        lines.append("### Basic Information")
        lines.append(f"- **Most severe consequence**: {most_severe}")
        if allele_string:
            lines.append(f"- **Alleles**: {allele_string}")

        # Consequences
        transcript_cons = entry.get("transcript_consequences", [])
        if transcript_cons:
            lines.append(
                f"\n### Transcript Consequences ({len(transcript_cons)} transcripts)"
            )
            for tc in transcript_cons[:10]:
                gene = tc.get("gene_symbol", tc.get("gene_id", "?"))
                tx_id = tc.get("transcript_id", "?")
                cons = ", ".join(tc.get("consequence_terms", []))
                impact = tc.get("impact", "")
                biotype = tc.get("biotype", "")

                line = f"- **{gene}** ({tx_id}): {cons}"
                if impact:
                    line += f" [{impact}]"
                if biotype:
                    line += f" ({biotype})"

                # Protein change
                amino_acids = tc.get("amino_acids", "")
                protein_pos = tc.get("protein_start", "")
                if amino_acids and protein_pos:
                    line += f" -- p.{amino_acids} at pos {protein_pos}"

                # SIFT/PolyPhen
                sift = tc.get("sift_prediction", "")
                sift_score = tc.get("sift_score", "")
                polyphen = tc.get("polyphen_prediction", "")
                polyphen_score = tc.get("polyphen_score", "")
                if sift:
                    line += f" | SIFT: {sift}({sift_score})"
                if polyphen:
                    line += f" | PolyPhen: {polyphen}({polyphen_score})"

                lines.append(line)

            if len(transcript_cons) > 10:
                lines.append(f"\n... and {len(transcript_cons) - 10} more transcripts")

        # Population Frequencies (from colocated_variants)
        colocated = entry.get("colocated_variants", [])
        gnomad_info = []
        clinvar_info = []
        known_ids = []

        for cv in colocated:
            cv_id = cv.get("id", "")
            if cv_id:
                known_ids.append(cv_id)

            # gnomAD frequencies
            if "frequencies" in cv:
                freqs = cv["frequencies"]
                for allele_key, freq_data in freqs.items():
                    if isinstance(freq_data, dict):
                        af = freq_data.get("af")
                        if af is not None:
                            gnomad_info.append((allele_key, af, freq_data))

            # ClinVar
            clin_sig = cv.get("clin_sig", [])
            if clin_sig:
                clinvar_info.extend(clin_sig)

        if known_ids:
            lines.append("\n### Known Variant IDs")
            lines.append(f"- {', '.join(known_ids[:10])}")

        if gnomad_info:
            lines.append("\n### Population Frequencies (gnomAD)")
            for allele_key, af, freq_data in gnomad_info[:5]:
                line = f"- **{allele_key}**: AF={af:.6f}"
                # Extract population-specific if available
                for pop_key in ["afr", "amr", "eas", "nfe", "sas"]:
                    pop_af = freq_data.get(pop_key)
                    if pop_af is not None:
                        line += f" | {pop_key.upper()}={pop_af:.4f}"
                lines.append(line)

        if clinvar_info:
            lines.append("\n### Clinical Significance (ClinVar)")
            unique_sigs = list(set(clinvar_info))
            for sig in unique_sigs:
                lines.append(f"- {sig}")

        lines.append(f"\n**Note**: {NOT_A_DIAGNOSIS}")

        return "\n".join(lines)

    lookup_variant.metadata = {"categories": ["UTILITY"], "provenance": False}
    lookup_variant.tags = ["UTILITY"]

    # =========================================================================
    # SEQUENCE LOOKUP TOOL (relocated from the parent)
    # =========================================================================

    @tool
    async def get_ensembl_sequence(ensembl_id: str, seq_type: str = "cdna") -> str:
        """
        Retrieve a nucleotide or protein sequence from Ensembl by stable ID.

        Reads one public sequence and stores nothing.

        Args:
            ensembl_id: Ensembl stable ID for a gene, transcript, or protein
                       (e.g. "ENSG00000141510", "ENST00000269305", "ENSP00000269305")
            seq_type: Type of sequence to retrieve:
                - "genomic": Full genomic sequence (can be very long for genes)
                - "cdna": Complementary DNA (spliced transcript, default)
                - "cds": Coding sequence only (start to stop codon)
                - "protein": Amino acid sequence

        Returns:
            Formatted sequence with metadata (ID, type, length, first 500 chars)

        Examples:
            get_ensembl_sequence("ENST00000269305", seq_type="cdna")
            get_ensembl_sequence("ENSP00000269305", seq_type="protein")
        """
        service = _get_ensembl()
        result = await asyncio.to_thread(
            service.get_sequence, ensembl_id=ensembl_id, seq_type=seq_type
        )

        seq = result.get("seq", "")
        seq_id = result.get("id", ensembl_id)
        desc = result.get("desc", "")
        molecule = result.get("molecule", seq_type)
        unit = "residues" if seq_type == "protein" else "bases"

        lines = [
            f"## Sequence: {seq_id}\n",
            f"**Type**: {seq_type} ({molecule})",
            f"**Length**: {len(seq):,} {unit}",
        ]
        if desc:
            lines.append(f"**Description**: {desc}")

        # Show a preview (cap at 500 chars to avoid context overflow)
        if len(seq) <= 500:
            lines.append(f"\n**Full sequence**:\n```\n{seq}\n```")
        else:
            lines.append(
                f"\n**Sequence preview** (first 500 of {len(seq):,}):\n"
                f"```\n{seq[:500]}...\n```"
            )

        return "\n".join(lines)

    retrieve_sequence = enable_sync_fallback(get_ensembl_sequence)
    retrieve_sequence.metadata = {"categories": ["UTILITY"], "provenance": False}
    retrieve_sequence.tags = ["UTILITY"]

    summarize_modality = guarded_modality_summary(
        create_summarize_modality_tool(data_manager), data_manager
    )
    summarize_modality.metadata = {"categories": ["UTILITY"], "provenance": False}
    summarize_modality.tags = ["UTILITY"]

    # =========================================================================
    # COLLECT ALL TOOLS
    # =========================================================================

    variant_tools = [
        normalize_variants,
        predict_consequences,
        prioritize_variants,
        lookup_variant,
        retrieve_sequence,
        summarize_modality,
    ]
    for t in variant_tools:
        apply_tool_contract(t)

    # Lazy import to allow AGENT_CONFIG discovery before the prompt module loads
    from lobster.agents.genomics.prompts import create_variant_analysis_expert_prompt

    return build_expert(
        AGENT_CONFIG.name,
        data_manager,
        variant_tools,
        create_variant_analysis_expert_prompt(),
        agent_name=agent_name,
        state_schema=VariantAnalysisExpertState,
        callback_handler=callback_handler,
        delegation_tools=delegation_tools,
        workspace_path=workspace_path,
        provider_override=provider_override,
        model_override=model_override,
        inference_context=inference_context,
        model_factory=model_factory,
        code_tool_default=AGENT_CONFIG.code_tool_default,
    )
