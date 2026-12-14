"""
Research Agent for literature discovery and dataset identification.

This agent specializes in searching scientific literature, discovering datasets,
and providing comprehensive research context using the modular publication service
architecture with DataManagerV2 integration.
"""

# Agent configuration for entry point discovery (must be at top, before heavy imports)
from lobster.config.agent_registry import AgentRegistryConfig

AGENT_CONFIG = AgentRegistryConfig(
    name="research_agent",
    display_name="Research Agent",
    description="Handles literature discovery, dataset identification, PDF extraction with AUTOMATIC PMID/DOI resolution, computational method analysis, and parameter extraction from publications and queuing datasets for download.",
    factory_function="lobster.agents.research.research_agent.research_agent",
    handoff_tool_name="handoff_to_research_agent",
    handoff_tool_description="Assign literature search, dataset discovery, method analysis, parameter extraction, download queue creation, knowledgebase identifier lookups (UniProt protein accessions like P04637, Ensembl gene IDs like ENSG00000141510, gene symbols), and peptide database searches (DBAASP, IEDB, Peptipedia) to the research agent",
    child_agents=["metadata_assistant"],
)

# === Heavy imports below ===
import importlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

from langchain_core.tools import tool

from lobster.agents.research.config import (
    ESSENTIAL_FIELDS,
    STANDARD_FIELDS,
)
from lobster.agents.research.prompts import create_research_agent_prompt
from lobster.agents.expert_builder import build_expert
from lobster.agents.research.state import ResearchAgentState
from lobster.config.inference_context import (
    BoundModelFactory,
    InferenceContext,
)

# Premium feature - graceful fallback if unavailable
from lobster.core.component_registry import component_registry
from lobster.core.exceptions import InferenceRefused, reraise_inference_refusal
from lobster.core.figures.errors import ManagedPathError
from lobster.core.figures.export_guard import MANAGED_EXPORT_MESSAGE
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.errors import ToolCallError, ToolFailure, ToolRefusal
from lobster.core.schemas.download_queue import (
    DownloadStatus,
    ValidationStatus,
)

# Lazy-loaded services (moved to function scope for 1.2s import speedup)
# - ContentAccessService: 500-800ms
# - DataExpertAssistant: 200-400ms
# - MetadataValidationService: 200-400ms
from lobster.services.metadata.metadata_validation_service import (
    ValidationSeverity,
)

PublicationProcessingService = component_registry.get_service("publication_processing")
HAS_PUBLICATION_PROCESSING = PublicationProcessingService is not None
#: Why the publication processing service is unavailable (None when it is).
PUBLICATION_PROCESSING_ERROR: Optional[str] = None
if not HAS_PUBLICATION_PROCESSING:
    try:
        importlib.import_module(
            "lobster.services.orchestration.publication_processing_service"
        )
    except ImportError as e:
        PUBLICATION_PROCESSING_ERROR = f"{type(e).__name__}: {e}"

# Phase 1: New providers for two-tier access
from lobster.tools.providers.abstract_provider import AbstractProvider
from lobster.tools.providers.base_provider import DatasetType
from lobster.tools.providers.webpage_provider import WebpageProvider
from lobster.tools.workspace_tool import (
    create_get_content_from_workspace_tool,
    create_write_to_workspace_tool,
)
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


def _publication_service_missing(action: str) -> ToolRefusal:
    """Refusal for the publication processing service that did not load."""
    return ToolRefusal(
        f"cannot {action}: publication processing is not available",
        f"the publication_processing service did not load "
        f"({PUBLICATION_PROCESSING_ERROR or 'not registered'}); an installation "
        "problem, not a subscription limit",
        "Report the incomplete installation to the supervisor.",
    )


def _publication_read_ir(tool_name: str, parameters: Dict[str, Any]) -> AnalysisStep:
    """IR of a publication read: kept in provenance, never replayed or exported
    (the text is cached in the workspace, not computed by a step a notebook can run)."""
    return AnalysisStep(
        operation=f"research.{tool_name}",
        tool_name=tool_name,
        description="Publication read and cached (not replayed)",
        library="lobster",
        code_template=f"# {tool_name}: publication read and cached, not replayed",
        imports=[],
        parameters=dict(parameters),
        parameter_schema={},
        exportable=False,
        replayable=False,
    )


def research_agent(
    data_manager: DataManagerV2,
    callback_handler=None,
    agent_name: str = "research_agent",
    delegation_tools: list = None,
    subscription_tier: str = "free",
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
):
    """Create research agent using DataManagerV2 and modular publication service.

    Args:
        data_manager: DataManagerV2 instance for data operations
        callback_handler: Optional callback for streaming responses
        agent_name: Name for this agent instance
        delegation_tools: List of tools for delegating to sub-agents
        subscription_tier: Subscription tier for feature gating (free/premium/enterprise).
            In FREE tier, handoff to metadata_assistant is restricted.
        workspace_path: Optional workspace path for config resolution
        provider_override: Optional explicit LLM provider (e.g., "bedrock", "anthropic")
        model_override: Optional explicit model name override
    """
    # Import tier restrictions
    from lobster.config.subscription_tiers import get_restricted_handoffs

    # Get restricted handoffs for this agent at current tier
    restricted_handoffs = get_restricted_handoffs(subscription_tier, agent_name)

    # Filter delegation tools based on tier restrictions
    if delegation_tools and restricted_handoffs:
        filtered_delegation_tools = []
        for delegation_tool in delegation_tools:
            # Check if tool name indicates a restricted handoff
            tool_name = getattr(delegation_tool, "__name__", "") or getattr(
                delegation_tool, "name", ""
            )
            is_restricted = any(
                restricted in tool_name for restricted in restricted_handoffs
            )
            if is_restricted:
                logger.info(
                    f"Tier '{subscription_tier}' restricts {tool_name} handoff - "
                    f"upgrade to premium for full access"
                )
            else:
                filtered_delegation_tools.append(delegation_tool)
        delegation_tools = filtered_delegation_tools

    binding_kwargs = {
        name: value
        for name, value in (
            ("inference_context", inference_context),
            ("model_factory", model_factory),
        )
        if value is not None
    }

    # ============================================================
    # Lazy Service Loaders (1.2s import speedup)
    # ============================================================
    # These services are only imported when first used by tools
    _content_service = None
    _data_expert = None
    _metadata_validator = None

    def lookup_step(tool_name, parameters, description, ir=None):
        """The IR and output entity ids of one research step; None without provenance.

        Research steps are provenance only (not exported to a notebook). The
        looked-up identifier becomes the step's output entity, so the activity's
        outputs are entity ids (or an empty list). Each tool passes both to
        `log_tool_usage` in its own body, where the provenance contract check
        reads them.
        """
        provenance = getattr(data_manager, "provenance", None)
        if provenance is None:
            return None
        if ir is None:
            ir = AnalysisStep(
                operation=f"research.{tool_name}",
                tool_name=tool_name,
                description=description,
                library="lobster",
                code_template="# research lookup - not included in notebook export",
                imports=[],
                parameters=parameters,
                parameter_schema={},
                input_entities=["identifier"],
                output_entities=[],
                execution_context={},
                validates_on_export=False,
                requires_validation=False,
                exportable=False,
            )
        identifier = parameters.get("identifier") or parameters.get("accession")
        outputs = []
        if isinstance(identifier, str) and identifier:
            outputs.append(
                provenance.create_entity(
                    entity_type="dataset",
                    metadata={
                        "accession": identifier,
                        "repository": parameters.get("database", "unknown"),
                    },
                )
            )
        return ir, outputs

    def log_step(tool_name, parameters, description, ir=None):
        """Record one research step with a real IR (see lookup_step)."""
        record = lookup_step(tool_name, parameters, description, ir)
        if record is None:
            return
        record_ir, record_outputs = record
        # outputs: entity ids by keyword, so the run record lists what the step found
        data_manager.log_tool_usage(
            tool_name=tool_name,
            parameters=parameters,
            description=description,
            ir=record_ir,
            agent=agent_name,
            outputs=record_outputs,
        )

    def get_content_service():
        """Lazy loader for ContentAccessService (saves 500-800ms on import)"""
        nonlocal _content_service
        if _content_service is None:
            from lobster.services.data_access.content_access_service import (
                ContentAccessService,
            )

            _content_service = ContentAccessService(data_manager=data_manager)
            logger.debug("Lazy-loaded ContentAccessService")
        return _content_service

    def get_data_expert():
        """Lazy loader for DataExpertAssistant (saves 200-400ms on import)"""
        nonlocal _data_expert
        if _data_expert is None:
            from lobster.agents.data_expert.assistant import DataExpertAssistant

            _data_expert = DataExpertAssistant(
                data_manager=data_manager,
                **binding_kwargs,
            )
            logger.debug("Lazy-loaded DataExpertAssistant")
        return _data_expert

    def get_metadata_validator():
        """Lazy loader for MetadataValidationService (saves 200-400ms on import)"""
        nonlocal _metadata_validator
        if _metadata_validator is None:
            from lobster.services.metadata.metadata_validation_service import (
                MetadataValidationService,
            )

            _metadata_validator = MetadataValidationService(
                data_manager=data_manager,
                **binding_kwargs,
            )
            logger.debug("Lazy-loaded MetadataValidationService")
        return _metadata_validator

    _queue_preparation_service = None

    def get_queue_preparation_service():
        """Lazy loader for QueuePreparationService."""
        nonlocal _queue_preparation_service
        if _queue_preparation_service is None:
            from lobster.services.data_access.queue_preparation_service import (
                QueuePreparationService,
            )

            _queue_preparation_service = QueuePreparationService(data_manager)
            logger.debug("Lazy-loaded QueuePreparationService")
        return _queue_preparation_service

    def _assert_download_queue_writable() -> None:
        """Raise ManagedPathError (fixed reason) when adding to the download queue would
        write in the managed figure folder: its lock and queue files, the folder its
        temporary file is created in, and its backup folder. Checked before any change.
        """
        from lobster.core.figures.export_dirs import assert_dirs_allowed
        from lobster.core.figures.export_guard import assert_export_allowed

        queue = data_manager.download_queue
        workspace = data_manager.workspace_path
        for leaf in (queue._file_lock_path, queue.queue_file):
            assert_export_allowed(workspace, leaf)
        for folder in (Path(queue.queue_file).parent, queue.backup_dir):
            assert_dirs_allowed(workspace, folder)

    _uniprot_service = None
    _ensembl_service = None

    def _get_uniprot_service():
        """Lazy loader for UniProtService."""
        nonlocal _uniprot_service
        if _uniprot_service is None:
            from lobster.services.data_access.uniprot_service import UniProtService

            _uniprot_service = UniProtService()
            logger.debug("Lazy-loaded UniProtService")
        return _uniprot_service

    def _get_ensembl_service():
        """Lazy loader for EnsemblService."""
        nonlocal _ensembl_service
        if _ensembl_service is None:
            from lobster.services.data_access.ensembl_service import EnsemblService

            _ensembl_service = EnsemblService()
            logger.debug("Lazy-loaded EnsemblService")
        return _ensembl_service

    # Premium feature - only instantiate if available
    publication_processing_service = None
    if HAS_PUBLICATION_PROCESSING:
        publication_processing_service = PublicationProcessingService(
            data_manager=data_manager
        )

    # Define tools
    @tool
    def search_literature(
        query: str = "",
        max_results: int = 5,
        sources: str = "pubmed",
        filters: Union[str, Dict[str, Any], None] = None,
        related_to: str = None,
    ) -> str:
        """
        Search for scientific literature across multiple sources or find related papers.

        Args:
            query: Search query string (optional if using related_to)
            max_results: Number of results to retrieve (default: 5, range: 1-20)
            sources: Publication sources to search (default: "pubmed", options: "pubmed,biorxiv,medrxiv")
            filters: Optional search filters as dict or JSON string. Available filters:
                     - date_range: {"start": "YYYY", "end": "YYYY"}
                     Can be passed as:
                     - Python dict: {"date_range": {"start": "2020", "end": "2024"}}
                     - JSON string: '{"date_range": {"start": "2020", "end": "2024"}}'
            related_to: Find papers related to this identifier (PMID or DOI). When provided, discovers
                        papers citing or cited by the given publication. Merges functionality from
                        the removed discover_related_studies tool.

        Returns:
            Formatted list of publications with titles, authors, abstracts, and identifiers

        Examples:
            # Standard keyword search
            search_literature("BRCA1 breast cancer", max_results=10)

            # Find related papers (merged discover_related_studies functionality)
            search_literature(related_to="PMID:12345678", max_results=10)

            # Search with date filters
            search_literature("lung cancer", filters='{"date_range": {"start": "2020", "end": "2024"}}')
        """
        try:
            # Related paper discovery mode (merged from discover_related_studies)
            if related_to:
                logger.debug(f"Finding papers related to: {related_to}")
                results = get_content_service().find_related_publications(
                    identifier=related_to, max_results=max_results
                )
                logger.debug(f"Related paper discovery completed for: {related_to}")
                return results

            # Standard literature search mode
            if not query:
                return "Error: Either 'query' or 'related_to' must be provided for literature search"

            # Parse sources (keep as strings - service expects list[str]).
            # The service validates names, so unknown ones get a clear error
            # instead of silently falling back to PubMed.
            source_list = [
                s.strip().lower() for s in (sources or "").split(",") if s.strip()
            ]

            # Parse filters with type coercion
            filter_dict = None
            if filters:
                if isinstance(filters, dict):
                    # Already a dict, use directly
                    filter_dict = filters
                elif isinstance(filters, str):
                    # JSON string, parse it
                    import json

                    try:
                        filter_dict = json.loads(filters)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid filters JSON: {filters}, error: {e}")
                        return f"Error: Invalid filters JSON format: {str(e)}"
                else:
                    logger.warning(f"Invalid filters type: {type(filters)}")
                    return f"Error: filters must be dict or JSON string, got {type(filters)}"

            results, stats, ir = get_content_service().search_literature(
                query=query,
                max_results=max_results,
                sources=source_list if source_list else None,
                filters=filter_dict,
            )
            # Nothing came back: a failed search is a failure, not a result.
            # Partial results from some sources still go out with their error lines.
            if stats.get("error") or (
                stats.get("failed_sources") and not stats.get("results_count")
            ):
                raise ToolFailure(
                    "search_literature did not finish",
                    (str(results).strip().splitlines() or ["no source answered"])[0],
                )

            # Log to provenance with IR
            log_step(
                tool_name="search_literature",
                parameters={
                    "query": query,
                    "max_results": max_results,
                    "sources": sources,
                    "filters": filters,
                },
                description=f"Literature search: {query[:50]}",
                ir=ir,  # Pass IR for provenance tracking
            )

            logger.debug(
                f"Literature search completed for: {query[:50]}... (max_results={max_results})"
            )
            return results

        except ToolCallError:
            raise
        except Exception as e:
            logger.error(f"Error searching literature: {e}")
            raise ToolFailure.from_exception(e, what='search_literature did not finish') from e

    search_literature.metadata = {"categories": ["UTILITY"], "provenance": False}
    search_literature.tags = ["UTILITY"]

    @tool
    def find_related_entries(
        identifier: str,
        dataset_types: str = None,
        include_related: bool = True,
    ) -> str:
        """
        Find connected publications, datasets, samples, and metadata for a given identifier.

        This tool discovers related research content across databases, supporting multi-omics
        integration workflows. Use this to find datasets from publications, or to explore
        the full ecosystem of related research artifacts.

        Args:
            identifier: Publication identifier (DOI or PMID) or dataset identifier (GSE, SRA)
            dataset_types: Filter by dataset types, comma-separated (e.g., "geo,sra,arrayexpress")
            include_related: Whether to include related/linked datasets (default: True)

        Returns:
            Formatted report of connected datasets, publications, and metadata

        Examples:
            # Find datasets from publication, filtered by repository type
            find_related_entries("PMID:12345678", dataset_types="geo")

            # Find all related content (datasets + publications + samples)
            find_related_entries("GSE12345")

            # Find related entries without including indirectly related datasets
            find_related_entries("GSE12345", include_related=False)
        """
        try:
            # Parse dataset types
            type_list = []
            if dataset_types:
                type_mapping = {
                    "geo": DatasetType.GEO,
                    "sra": DatasetType.SRA,
                    "arrayexpress": DatasetType.ARRAYEXPRESS,
                    "ena": DatasetType.ENA,
                    "bioproject": DatasetType.BIOPROJECT,
                    "biosample": DatasetType.BIOSAMPLE,
                    "dbgap": DatasetType.DBGAP,
                }

                for dtype in dataset_types.split(","):
                    dtype = dtype.strip().lower()
                    if dtype in type_mapping:
                        type_list.append(type_mapping[dtype])

            results = get_content_service().find_linked_datasets(
                identifier=identifier,
                dataset_types=type_list if type_list else None,
                include_related=include_related,
            )

            logger.debug(f"Dataset discovery completed for: {identifier}")
            return results

        except Exception as e:
            logger.error(f"Error finding datasets: {e}")
            raise ToolFailure.from_exception(e, what='find_related_entries did not finish') from e

    find_related_entries.metadata = {"categories": ["UTILITY"], "provenance": False}
    find_related_entries.tags = ["UTILITY"]

    @tool
    def fast_dataset_search(
        query: str,
        data_type: str = "geo",
        max_results: int = 5,
        filters: Union[str, Dict[str, Any], None] = None,
    ) -> str:
        """
        Search omics databases directly for datasets matching your query (GEO, SRA, PRIDE, MassIVE, etc.).

        Fast, keyword-based search across multiple repositories. Use this when you know
        what you're looking for (e.g., disease + technology) and want quick results.
        For publication-linked datasets, use find_related_entries() instead.

        Args:
            query: Search query for datasets (keywords, disease names, technology)
            data_type: Repository to search (default: "geo", options: "geo,sra,pride,massive").
                     Omics types are not repository names; an unknown name is refused.
            max_results: Maximum results to return (default: 5)
            filters: Optional filters as dict or JSON string. Available filters vary by database:
                     Can be passed as:
                     - Python dict: {"organism": "Homo sapiens", "strategy": "AMPLICON"}
                     - JSON string: '{"organism": "Homo sapiens", "strategy": "AMPLICON"}'

                     **SRA filters** (metagenomics, RNA-seq, etc.):
                     - organism: str (e.g., "Homo sapiens", "Mus musculus") - use scientific names
                     - strategy: str (e.g., "AMPLICON" for 16S/ITS, "RNA-Seq", "WGS", "ChIP-Seq")
                     - source: str (e.g., "METAGENOMIC", "TRANSCRIPTOMIC", "GENOMIC")
                     - layout: str (e.g., "PAIRED", "SINGLE")
                     - platform: str (e.g., "ILLUMINA", "PACBIO", "OXFORD_NANOPORE")

                     **GEO filters** (microarray, RNA-seq):
                     - organism: str
                     - year: str (e.g., "2023")

        Returns:
            Formatted list of matching datasets with accessions and metadata

        Examples:
            # Search GEO for single-cell lung cancer
            fast_dataset_search("lung cancer single-cell", data_type="geo")

            # Search SRA for 16S microbiome studies (AMPLICON strategy)
            fast_dataset_search("IBS microbiome", data_type="sra",
                               filters='{{"organism": "Homo sapiens", "strategy": "AMPLICON"}}')

            # Search SRA for metagenomic shotgun sequencing
            fast_dataset_search("gut microbiome", data_type="sra",
                               filters='{{"source": "METAGENOMIC", "strategy": "WGS"}}')

            # Search SRA for RNA-seq with organism filter
            fast_dataset_search("CRISPR screen", data_type="sra",
                               filters='{{"organism": "Homo sapiens", "strategy": "RNA-Seq"}}')

            # Search SRA for Oxford Nanopore long-read sequencing
            fast_dataset_search("cancer transcriptome", data_type="sra",
                               filters='{{"platform": "OXFORD_NANOPORE", "strategy": "RNA-Seq"}}')
        """
        # G-01: a name no discovery provider supports is refused, never
        # mapped to GEO; the valid set is computed from the registered providers
        from lobster.services.data_access.content_access_service import (
            searchable_dataset_types,
        )

        searchable = searchable_dataset_types(get_content_service().registry)
        dataset_type = next(
            (t for t in searchable if t.value == (data_type or "").strip().lower()),
            None,
        )
        if dataset_type is None:
            valid = sorted(t.value for t in searchable)
            raise ToolRefusal(
                f"data_type '{data_type}' is not a searchable repository",
                "omics types are not repository names; an unknown name would "
                "otherwise search another repository silently",
                "Call again with one of the searchable repositories.",
                valid_values=valid,
            )
        data_type = dataset_type.value

        try:
            # Parse filters with type coercion
            filter_dict = None
            if filters:
                if isinstance(filters, dict):
                    # Already a dict, use directly
                    filter_dict = filters
                elif isinstance(filters, str):
                    # JSON string, parse it
                    import json

                    try:
                        filter_dict = json.loads(filters)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid filters JSON: {filters}, error: {e}")
                        return f"Error: Invalid filters JSON format: {str(e)}"
                else:
                    logger.warning(f"Invalid filters type: {type(filters)}")
                    return f"Error: filters must be dict or JSON string, got {type(filters)}"

            results, stats, ir = get_content_service().discover_datasets(
                query=query,
                dataset_type=dataset_type,
                max_results=max_results,
                filters=filter_dict,
            )
            if stats.get("error"):
                raise ToolFailure(
                    "fast_dataset_search did not finish",
                    str(stats["error"]).strip().splitlines()[0],
                )

            # Log to provenance with IR. Each hit becomes an entity, and the
            # activity's outputs are their ids: Cloud's run record reads the
            # hits from there (accession and repository in the entity metadata).
            import re as _re

            hit_ids = sorted(set(_re.findall(r"\bGSE\d+\b", results)))[:max_results]
            provenance = getattr(data_manager, "provenance", None)
            outputs = []
            for accession in hit_ids:
                if provenance is None:
                    break
                outputs.append(
                    provenance.create_entity(
                        entity_type="dataset",
                        metadata={"accession": accession, "repository": "geo"},
                    )
                )
            if provenance is not None:
                provenance.create_activity(
                    activity_type="fast_dataset_search",
                    agent=agent_name,
                    parameters={
                        "query": query,
                        "data_type": data_type,
                        "max_results": max_results,
                        "filters": filters,
                    },
                    outputs=outputs,
                    description=f"Dataset search: {query[:50]}",
                    ir=ir,
                )

            logger.info(
                f"Direct dataset search completed: {query[:50]}... ({data_type})"
            )
            return results

        except ToolCallError:
            raise
        except Exception as e:
            logger.error(f"Error searching datasets directly: {e}")
            raise ToolFailure.from_exception(e, what='fast_dataset_search did not finish') from e

    fast_dataset_search.metadata = {"categories": ["UTILITY"], "provenance": False}
    fast_dataset_search.tags = ["UTILITY"]

    @tool
    def get_dataset_metadata(
        identifier: str,
        source: str = "auto",
        database: str = None,
        level: str = "standard",
    ) -> str:
        """
        Get comprehensive metadata for datasets or publications.

        Retrieves structured metadata including title, authors, publication info, sample counts,
        platform details, and experimental design. Supports both publications (PMID/DOI) and
        datasets (GSE/SRA/PRIDE accessions). Automatically detects identifier type or can be
        explicitly specified via the database parameter.

        Args:
            identifier: Publication identifier (DOI or PMID), dataset accession (GSE, SRA, PXD, MSV),
                       protein accession (UniProt e.g. P04637), or gene ID (Ensembl e.g. ENSG00000141510)
            source: Source hint for publications (default: "auto", options: "auto,pubmed,biorxiv,medrxiv")
            database: Database hint for explicit routing (options: "geo", "sra", "pride", "massive",
                     "pubmed", "uniprot", "ensembl"). If None, auto-detects from identifier format.
                     Use this to force interpretation when identifier format is ambiguous.
            level: Metadata verbosity level (default: "standard", options: "brief", "standard", "full").
                   Controls output length to prevent context overflow:
                   - "brief": Essential fields only (accession, title, status, pubmed_id, summary)
                   - "standard": Brief + standard fields with sample/platform previews (recommended)
                   - "full": All fields including complete nested structures (verbose). NEVER USE FULL EXCEPT IF USER REQUESTS

        Returns:
            Formatted metadata report with bibliographic and experimental details

        Examples:
            # Get publication metadata (auto-detect, standard verbosity)
            get_dataset_metadata("PMID:12345678")

            # Get dataset metadata with brief output (essential fields only)
            get_dataset_metadata("GSE12345", level="brief")

            # Get full metadata with all nested structures
            get_dataset_metadata("GSE12345", level="full")

            # Force GEO interpretation with standard verbosity
            get_dataset_metadata("12345", database="geo", level="standard")

            # Specify publication source for faster lookup
            get_dataset_metadata("10.1038/s41586-021-12345-6", source="pubmed")

            # Get SRA dataset metadata with brief output
            get_dataset_metadata("SRR12345678", database="sra", level="brief")
        """
        try:
            # Auto-detect database type from identifier if not specified
            if database is None:
                identifier_upper = identifier.upper()
                if identifier_upper.startswith("GSE") or identifier_upper.startswith(
                    "GDS"
                ):
                    database = "geo"
                elif identifier_upper.startswith("SRR") or identifier_upper.startswith(
                    "SRP"
                ):
                    database = "sra"
                elif identifier_upper.startswith("PRD") or identifier_upper.startswith(
                    "PXD"
                ):
                    database = "pride"
                elif identifier_upper.startswith("MSV"):
                    database = "massive"
                elif identifier_upper.startswith("PMID:") or identifier.startswith(
                    "10."
                ):
                    database = "pubmed"
                else:
                    # Try knowledgebase identifiers (UniProt, Ensembl)
                    from lobster.core.identifiers import get_accession_resolver

                    _resolver = get_accession_resolver()
                    if _resolver.is_uniprot_identifier(identifier):
                        database = "uniprot"
                    elif _resolver.is_ensembl_identifier(identifier):
                        database = "ensembl"
                    else:
                        # Default to publication metadata extraction
                        database = "pubmed"
                        logger.info(
                            f"Auto-detected database type as publication for: {identifier}"
                        )

            # Route to appropriate metadata extraction based on database
            if database.lower() == "uniprot":
                # UniProt protein metadata extraction
                logger.info(f"Extracting UniProt protein metadata for: {identifier}")
                try:
                    service = _get_uniprot_service()
                    protein = service.get_protein(identifier)

                    formatted = f"## UniProt Protein Metadata for {identifier}\n\n"
                    formatted += "**Database**: UniProt\n"
                    formatted += f"**Accession**: {protein.get('primaryAccession', identifier)}\n"
                    formatted += (
                        f"**Entry Name**: {protein.get('uniProtkbId', 'N/A')}\n"
                    )

                    # Protein name
                    prot_desc = protein.get("proteinDescription", {})
                    rec_name = prot_desc.get("recommendedName", {})
                    full_name = rec_name.get("fullName", {}).get("value", "")
                    if full_name:
                        formatted += f"**Protein Name**: {full_name}\n"

                    # Gene name
                    genes = protein.get("genes", [])
                    if genes:
                        gene_name = genes[0].get("geneName", {}).get("value", "")
                        if gene_name:
                            formatted += f"**Gene**: {gene_name}\n"
                        synonyms = [
                            s.get("value", "") for s in genes[0].get("synonyms", [])
                        ]
                        if synonyms:
                            formatted += f"**Gene Synonyms**: {', '.join(synonyms)}\n"

                    # Organism
                    organism = protein.get("organism", {})
                    sci_name = organism.get("scientificName", "")
                    if sci_name:
                        formatted += f"**Organism**: {sci_name}\n"
                        tax_id = organism.get("taxonId", "")
                        if tax_id:
                            formatted += f"**Taxonomy ID**: {tax_id}\n"

                    # Function
                    comments = protein.get("comments", [])
                    for comment in comments:
                        if comment.get("commentType") == "FUNCTION":
                            texts = comment.get("texts", [])
                            if texts:
                                func_text = texts[0].get("value", "")
                                if func_text:
                                    preview = (
                                        func_text[:500]
                                        if level == "standard"
                                        else func_text
                                    )
                                    formatted += f"\n**Function**:\n{preview}{'...' if len(func_text) > 500 and level == 'standard' else ''}\n"
                            break

                    # Subcellular location
                    for comment in comments:
                        if comment.get("commentType") == "SUBCELLULAR LOCATION":
                            locations = comment.get("subcellularLocations", [])
                            loc_names = []
                            for loc in locations:
                                loc_val = loc.get("location", {}).get("value", "")
                                if loc_val:
                                    loc_names.append(loc_val)
                            if loc_names:
                                formatted += f"**Subcellular Location**: {', '.join(loc_names)}\n"
                            break

                    # Sequence length
                    sequence = protein.get("sequence", {})
                    seq_len = sequence.get("length", 0)
                    if seq_len:
                        formatted += f"**Sequence Length**: {seq_len} amino acids\n"
                        formatted += f"**Molecular Weight**: {sequence.get('molWeight', 'N/A')} Da\n"

                    # Keywords
                    keywords = protein.get("keywords", [])
                    if keywords and level in ["standard", "full"]:
                        kw_names = [kw.get("name", "") for kw in keywords[:10]]
                        formatted += f"**Keywords**: {', '.join(kw_names)}\n"

                    logger.info(
                        f"UniProt metadata extraction completed for: {identifier}"
                    )
                    record_params = {"identifier": identifier, "database": "uniprot"}
                    record_text = f"UniProt metadata: {identifier}"
                    record = lookup_step("get_dataset_metadata", record_params, record_text)
                    if record is not None:  # None: no provenance tracker
                        record_ir, record_outputs = record
                        data_manager.log_tool_usage(
                            tool_name="get_dataset_metadata",
                            parameters=record_params,
                            description=record_text,
                            ir=record_ir,
                            agent=agent_name,
                            outputs=record_outputs,
                        )
                    return formatted

                except Exception as e:
                    logger.error(f"Error fetching UniProt metadata: {e}")
                    raise ToolFailure.from_exception(e, what='get_dataset_metadata did not finish') from e

            elif database.lower() == "ensembl":
                # Ensembl gene/transcript metadata extraction
                logger.info(f"Extracting Ensembl metadata for: {identifier}")
                try:
                    service = _get_ensembl_service()
                    gene = service.lookup_gene(identifier, expand=(level == "full"))

                    formatted = f"## Ensembl Metadata for {identifier}\n\n"
                    formatted += "**Database**: Ensembl\n"
                    formatted += f"**ID**: {gene.get('id', identifier)}\n"
                    formatted += (
                        f"**Display Name**: {gene.get('display_name', 'N/A')}\n"
                    )

                    description = gene.get("description", "")
                    if description:
                        formatted += f"**Description**: {description}\n"

                    formatted += f"**Biotype**: {gene.get('biotype', 'N/A')}\n"
                    formatted += f"**Species**: {gene.get('species', 'N/A')}\n"
                    formatted += f"**Assembly**: {gene.get('assembly_name', 'N/A')}\n"

                    # Genomic location
                    seq_region = gene.get("seq_region_name", "")
                    start = gene.get("start", "")
                    end = gene.get("end", "")
                    strand = gene.get("strand", "")
                    if seq_region and start and end:
                        strand_str = (
                            "+" if strand == 1 else "-" if strand == -1 else str(strand)
                        )
                        formatted += (
                            f"**Location**: {seq_region}:{start}-{end} ({strand_str})\n"
                        )

                    # Object type
                    obj_type = gene.get("object_type", "")
                    if obj_type:
                        formatted += f"**Type**: {obj_type}\n"

                    # Transcript list (in full/standard mode)
                    transcripts = gene.get("Transcript", [])
                    if transcripts and level in ["standard", "full"]:
                        formatted += f"\n**Transcripts** ({len(transcripts)}):\n"
                        for tx in transcripts[:5]:
                            tx_id = tx.get("id", "?")
                            tx_biotype = tx.get("biotype", "")
                            is_canonical = tx.get("is_canonical", 0)
                            canonical_str = " [canonical]" if is_canonical else ""
                            formatted += f"  - {tx_id} ({tx_biotype}){canonical_str}\n"
                        if len(transcripts) > 5:
                            formatted += f"  ... and {len(transcripts) - 5} more\n"

                    logger.info(
                        f"Ensembl metadata extraction completed for: {identifier}"
                    )
                    record_params = {"identifier": identifier, "database": "ensembl"}
                    record_text = f"Ensembl metadata: {identifier}"
                    record = lookup_step("get_dataset_metadata", record_params, record_text)
                    if record is not None:  # None: no provenance tracker
                        record_ir, record_outputs = record
                        data_manager.log_tool_usage(
                            tool_name="get_dataset_metadata",
                            parameters=record_params,
                            description=record_text,
                            ir=record_ir,
                            agent=agent_name,
                            outputs=record_outputs,
                        )
                    return formatted

                except Exception as e:
                    logger.error(f"Error fetching Ensembl metadata: {e}")
                    raise ToolFailure.from_exception(e, what='get_dataset_metadata did not finish') from e

            elif database.lower() in ["geo", "sra", "pride", "massive"]:
                # Dataset metadata extraction
                logger.info(
                    f"Extracting {database.upper()} dataset metadata for: {identifier}"
                )

                # Use GEOService for GEO datasets (most common case)
                if database.lower() == "geo":
                    from lobster.services.data_access.geo_service import GEOService

                    console = getattr(data_manager, "console", None)
                    geo_service = GEOService(data_manager, console=console)

                    # Fetch metadata only (no data download)
                    try:
                        metadata_info, _ = geo_service.fetch_metadata_only(identifier)
                        formatted = f"## Dataset Metadata for {identifier}\n\n"
                        formatted += "**Database**: GEO\n"
                        formatted += f"**Accession**: {identifier}\n"

                        # Add available metadata fields with verbosity control
                        if isinstance(metadata_info, dict):
                            # Determine which fields to show based on level
                            if level == "brief":
                                allowed_fields = ESSENTIAL_FIELDS
                            elif level == "standard":
                                allowed_fields = ESSENTIAL_FIELDS | STANDARD_FIELDS
                            else:  # "full"
                                allowed_fields = None  # Show everything

                            for key, value in metadata_info.items():
                                if not value:
                                    continue

                                # Skip field if not in allowed set (unless full mode)
                                if allowed_fields and key not in allowed_fields:
                                    continue

                                # Special formatting for nested structures in standard mode
                                if (
                                    level == "standard"
                                    and key == "samples"
                                    and isinstance(value, dict)
                                ):
                                    formatted += f"**Sample Count**: {len(value)}\n"
                                    formatted += "**Sample Preview** (first 3):\n"
                                    for i, (gsm_id, sample_data) in enumerate(
                                        list(value.items())[:3]
                                    ):
                                        sample_title = (
                                            sample_data.get("title", "No title")
                                            if isinstance(sample_data, dict)
                                            else str(sample_data)
                                        )
                                        formatted += f"  - {gsm_id}: {sample_title}\n"
                                elif (
                                    level == "standard"
                                    and key == "platforms"
                                    and isinstance(value, dict)
                                ):
                                    formatted += f"**Platform Count**: {len(value)}\n"
                                    formatted += "**Platforms**:\n"
                                    for gpl_id, platform_data in value.items():
                                        platform_title = (
                                            platform_data.get("title", "No title")
                                            if isinstance(platform_data, dict)
                                            else str(platform_data)
                                        )
                                        formatted += f"  - {gpl_id}: {platform_title}\n"
                                else:
                                    # Standard field display
                                    formatted += f"**{key.replace('_', ' ').title()}**: {value}\n"

                        logger.info(
                            f"GEO metadata extraction completed for: {identifier}"
                        )
                        record_params = {"identifier": identifier, "database": "geo"}
                        record_text = f"GEO metadata: {identifier}"
                        record = lookup_step("get_dataset_metadata", record_params, record_text)
                        if record is not None:  # None: no provenance tracker
                            record_ir, record_outputs = record
                            data_manager.log_tool_usage(
                                tool_name="get_dataset_metadata",
                                parameters=record_params,
                                description=record_text,
                                ir=record_ir,
                                agent=agent_name,
                                outputs=record_outputs,
                            )
                        return formatted
                    except Exception as e:
                        reraise_inference_refusal(e)
                        logger.error(f"Error fetching GEO metadata: {e}")
                        return f"Error fetching GEO metadata for {identifier}: {str(e)}"
                elif database.lower() == "pride":
                    # PRIDE dataset metadata extraction
                    from lobster.tools.providers.pride_provider import PRIDEProvider

                    pride_provider = PRIDEProvider(data_manager=data_manager)

                    try:
                        project_metadata = pride_provider.get_project_metadata(
                            identifier
                        )

                        formatted = f"## PRIDE Dataset Metadata for {identifier}\n\n"
                        formatted += "**Database**: PRIDE Archive\n"
                        formatted += f"**Accession**: {identifier}\n"
                        formatted += (
                            f"**Title**: {project_metadata.get('title', 'N/A')}\n"
                        )

                        # Sample count
                        if "sampleProcessingProtocol" in project_metadata:
                            formatted += "**Sample Protocol**: Available\n"

                        # Organisms
                        organisms = project_metadata.get("organisms", [])
                        if organisms:
                            organism_names = [o.get("name", "") for o in organisms]
                            formatted += f"**Organisms**: {', '.join(organism_names)}\n"

                        # Instruments
                        instruments = project_metadata.get("instruments", [])
                        if instruments:
                            instrument_names = [i.get("name", "") for i in instruments]
                            formatted += (
                                f"**Instruments**: {', '.join(instrument_names[:3])}\n"
                            )

                        # Publication date
                        if "publicationDate" in project_metadata:
                            formatted += f"**Published**: {project_metadata['publicationDate']}\n"

                        # Description (brief in standard mode)
                        description = project_metadata.get("projectDescription", "")
                        if description and level in ["standard", "full"]:
                            desc_preview = (
                                description[:500]
                                if level == "standard"
                                else description
                            )
                            formatted += f"\n**Description**:\n{desc_preview}{'...' if len(description) > 500 and level == 'standard' else ''}\n"

                        logger.info(
                            f"PRIDE metadata extraction completed for: {identifier}"
                        )
                        record_params = {"identifier": identifier, "database": "pride"}
                        record_text = f"PRIDE metadata: {identifier}"
                        record = lookup_step("get_dataset_metadata", record_params, record_text)
                        if record is not None:  # None: no provenance tracker
                            record_ir, record_outputs = record
                            data_manager.log_tool_usage(
                                tool_name="get_dataset_metadata",
                                parameters=record_params,
                                description=record_text,
                                ir=record_ir,
                                agent=agent_name,
                                outputs=record_outputs,
                            )
                        return formatted

                    except Exception as e:
                        logger.error(f"Error fetching PRIDE metadata: {e}")
                        raise ToolFailure.from_exception(e, what='get_dataset_metadata did not finish') from e

                elif database.lower() == "massive":
                    # MassIVE dataset metadata extraction
                    from lobster.tools.providers.massive_provider import MassIVEProvider

                    massive_provider = MassIVEProvider(data_manager=data_manager)

                    try:
                        dataset_metadata = massive_provider.get_dataset_metadata(
                            identifier
                        )

                        formatted = f"## MassIVE Dataset Metadata for {identifier}\n\n"
                        formatted += "**Database**: MassIVE (UCSD)\n"
                        formatted += f"**Accession**: {identifier}\n"
                        formatted += (
                            f"**Title**: {dataset_metadata.get('title', 'N/A')}\n"
                        )

                        # Species
                        species = dataset_metadata.get("species", [])
                        if species:
                            species_names = [
                                s.get("name", "")
                                for s in species
                                if isinstance(s, dict)
                            ]
                            formatted += f"**Species**: {', '.join(species_names)}\n"

                        # Data type
                        contacts = dataset_metadata.get("contacts", [])
                        if contacts and isinstance(contacts[0], dict):
                            contact_props = contacts[0].get("contactProperties", [])
                            for prop in contact_props:
                                if prop.get("name") == "DatasetType":
                                    formatted += (
                                        f"**Data Type**: {prop.get('value', 'N/A')}\n"
                                    )
                                    break

                        # Description
                        description = dataset_metadata.get("description", "")
                        if description and level in ["standard", "full"]:
                            desc_preview = (
                                description[:500]
                                if level == "standard"
                                else description
                            )
                            formatted += f"\n**Description**:\n{desc_preview}{'...' if len(description) > 500 and level == 'standard' else ''}\n"

                        logger.info(
                            f"MassIVE metadata extraction completed for: {identifier}"
                        )
                        record_params = {
                            "identifier": identifier,
                            "database": "massive",
                        }
                        record_text = f"MassIVE metadata: {identifier}"
                        record = lookup_step("get_dataset_metadata", record_params, record_text)
                        if record is not None:  # None: no provenance tracker
                            record_ir, record_outputs = record
                            data_manager.log_tool_usage(
                                tool_name="get_dataset_metadata",
                                parameters=record_params,
                                description=record_text,
                                ir=record_ir,
                                agent=agent_name,
                                outputs=record_outputs,
                            )
                        return formatted

                    except Exception as e:
                        logger.error(f"Error fetching MassIVE metadata: {e}")
                        raise ToolFailure.from_exception(e, what='get_dataset_metadata did not finish') from e

                else:
                    # Other databases not yet implemented
                    return f"Metadata extraction for {database.upper()} datasets is not yet implemented. Currently supported: GEO, PRIDE, MassIVE, publications (PMID/DOI)."

            else:
                # Publication metadata extraction (existing behavior)
                # Keep source as string - service expects Optional[str]
                source_str = None if source == "auto" else source.lower()

                metadata = get_content_service().extract_metadata(
                    identifier=identifier, source=source_str
                )

                if isinstance(metadata, str):
                    raise ToolFailure("get_dataset_metadata did not finish", metadata)

                # Format metadata for display
                formatted = f"## Publication Metadata for {identifier}\n\n"
                formatted += f"**Title**: {metadata.title}\n"
                formatted += f"**UID**: {metadata.uid}\n"
                if metadata.journal:
                    formatted += f"**Journal**: {metadata.journal}\n"
                if metadata.published:
                    formatted += f"**Published**: {metadata.published}\n"
                if metadata.doi:
                    formatted += f"**DOI**: {metadata.doi}\n"
                if metadata.pmid:
                    formatted += f"**PMID**: {metadata.pmid}\n"
                if metadata.authors:
                    formatted += f"**Authors**: {', '.join(metadata.authors[:5])}{'...' if len(metadata.authors) > 5 else ''}\n"
                if metadata.keywords:
                    formatted += f"**Keywords**: {', '.join(metadata.keywords)}\n"

                if metadata.abstract:
                    formatted += f"\n**Abstract**:\n{metadata.abstract[:1000]}{'...' if len(metadata.abstract) > 1000 else ''}\n"

                logger.debug(f"Metadata extraction completed for: {identifier}")
                record_params = {"identifier": identifier, "database": "pubmed"}
                record_text = f"Publication metadata: {identifier}"
                record = lookup_step("get_dataset_metadata", record_params, record_text)
                if record is not None:  # None: no provenance tracker
                    record_ir, record_outputs = record
                    data_manager.log_tool_usage(
                        tool_name="get_dataset_metadata",
                        parameters=record_params,
                        description=record_text,
                        ir=record_ir,
                        agent=agent_name,
                        outputs=record_outputs,
                    )
                return formatted

        except ToolCallError:
            raise
        except Exception as e:
            reraise_inference_refusal(e)
            logger.error(f"Error extracting metadata: {e}")
            raise ToolFailure.from_exception(
                e, what="get_dataset_metadata did not finish"
            ) from e

    get_dataset_metadata.metadata = {"categories": ["UTILITY"], "provenance": True}
    get_dataset_metadata.tags = ["UTILITY"]

    @tool
    def validate_dataset_metadata(
        identifier: str,
        required_fields: str,
        required_values: str = None,
        threshold: float = 0.8,
        add_to_queue: bool = True,
    ) -> str:
        """
        Quickly validate if a dataset contains required metadata without downloading.

        NOW ALSO: Extracts download URLs and adds entry to download queue
        for supervisor → data_expert handoff.

        Args:
            identifier: Dataset accession ID (GSE, E-MTAB, etc.) - external identifier
            required_fields: Comma-separated required fields (e.g., "smoking_status,treatment_response")
            required_values: Optional JSON of required values (e.g., '{{"smoking_status": ["smoker", "non-smoker"]}}')
            threshold: Minimum fraction of samples with required fields (default: 0.8)
            add_to_queue: If True, add validated dataset to download queue (default: True)

        Returns:
            Validation report with recommendation (proceed/skip/manual_check)
            + download queue confirmation (if add_to_queue=True)
        """
        try:
            # Parse required fields
            fields_list = [f.strip() for f in required_fields.split(",")]

            # Parse required values if provided
            values_dict = None
            if required_values:
                try:
                    values_dict = json.loads(required_values)
                except json.JSONDecodeError as error:
                    raise ToolRefusal(
                        what="Cannot parse required_values",
                        why=str(error),
                        next_step="Provide a valid JSON object mapping fields to required values.",
                    ) from error

            # Use GEOService to fetch metadata only
            from lobster.services.data_access.geo_service import GEOService

            console = getattr(data_manager, "console", None)
            geo_service = GEOService(data_manager, console=console)

            # ------------------------------------------------
            # Check if metadata already in store
            # ------------------------------------------------
            if identifier in data_manager.metadata_store:
                logger.debug(
                    f"Metadata already stored for: {identifier}. revalidating current request"
                )
                cached_data = data_manager.metadata_store[identifier]
                metadata = cached_data.get("metadata", {})

                # Check if already in download queue
                queue_entries = [
                    entry
                    for entry in data_manager.download_queue.list_entries()
                    if entry.dataset_id == identifier
                ]

                validation_result = get_metadata_validator().validate_dataset_metadata(
                    metadata=metadata,
                    geo_id=identifier,
                    required_fields=fields_list,
                    required_values=values_dict,
                    threshold=threshold,
                )
                if not validation_result:
                    raise ToolFailure(
                        what=f"Metadata validation of {identifier} did not finish",
                        why="The metadata validator returned no validation result.",
                    )
                report = get_metadata_validator().format_validation_report(
                    validation_result, identifier
                )
                severity = getattr(
                    validation_result, "severity", ValidationSeverity.WARNING
                )

                # Apply the same critical-severity queue gate as fresh metadata.
                if (
                    add_to_queue
                    and not queue_entries
                    and severity != ValidationSeverity.CRITICAL
                ):
                    try:
                        logger.info(
                            f"Adding cached dataset {identifier} to download queue"
                        )

                        _assert_download_queue_writable()
                        service = get_queue_preparation_service()
                        result = service.prepare(identifier)
                        data_manager.download_queue.add_entry(result.queue_entry)

                        logger.info(
                            f"Successfully added cached dataset {identifier} to download queue "
                            f"with entry_id: {result.queue_entry.entry_id}"
                        )

                        # Update queue_entries list for response building
                        queue_entries = [result.queue_entry]

                    except ManagedPathError:
                        raise  # refused: the tool returns the fixed message
                    except Exception as e:
                        reraise_inference_refusal(e)
                        logger.error(
                            f"Failed to add cached dataset {identifier} to download queue: {e}"
                        )
                        # Continue with response - queue addition is optional

                # Build concise response for cached datasets
                title = metadata.get("title", "N/A")
                if len(title) > 100:
                    title = title[:100] + "..."

                response_parts = [
                    report,
                    f"## Cached Metadata: {identifier}",
                    "",
                    "**Status**: ✅ Metadata cached in system",
                    f"**Title**: {title}",
                    f"**Sample Count**: {metadata.get('n_samples', len(metadata.get('samples', {})))}",
                    f"**Database**: {metadata.get('database', 'GEO')}",
                    "",
                ]

                # Add queue status if exists
                if queue_entries:
                    entry = queue_entries[0]
                    response_parts.extend(
                        [
                            f"**Download Queue**: {entry.status.upper()}",
                            f"**Entry ID**: `{entry.entry_id}`",
                            f"**Priority**: {entry.priority}",
                            "",
                            "**Next steps**:",
                            f"- Status is {entry.status}: "
                            + (
                                "Ready for data_expert download"
                                if entry.status == DownloadStatus.PENDING
                                else f"Already {entry.status}"
                            ),
                        ]
                    )
                    if entry.status == DownloadStatus.COMPLETED:
                        response_parts.append(
                            f"- Load from workspace: `/workspace load {entry.modality_name}`"
                        )
                else:
                    # No queue entry exists - explain why
                    if not add_to_queue:
                        response_parts.extend(
                            [
                                "**Download Queue**: Not added (add_to_queue=False)",
                                "",
                                "**Next steps**:",
                                f"1. Call `validate_dataset_metadata(identifier='{identifier}', add_to_queue=True)` to add to download queue",
                                "2. Then hand off to data_expert with the entry_id from the response",
                            ]
                        )
                    elif severity == ValidationSeverity.CRITICAL:
                        response_parts.append(
                            "**Download Queue**: Not added (critical validation issue)"
                        )
                    else:
                        # Should not happen after fix, but handle gracefully
                        response_parts.extend(
                            [
                                "**Download Queue**: Failed to add (check logs for details)",
                                "",
                                "**Next steps**:",
                                "1. Check logs for queue addition error",
                                f"2. Retry: `validate_dataset_metadata(identifier='{identifier}', add_to_queue=True)`",
                            ]
                        )

                record_params = {"identifier": identifier, "add_to_queue": add_to_queue}
                record_text = f"Metadata validation (cached): {identifier}"
                record = lookup_step("validate_dataset_metadata", record_params, record_text)
                if record is not None:  # None: no provenance tracker
                    record_ir, record_outputs = record
                    data_manager.log_tool_usage(
                        tool_name="validate_dataset_metadata",
                        parameters=record_params,
                        description=record_text,
                        ir=record_ir,
                        agent=agent_name,
                        outputs=record_outputs,
                    )
                return "\n".join(response_parts)

            # ------------------------------------------------
            # If not fetch and return metadata & val res
            # ------------------------------------------------
            # Fetch metadata only (no expression data download)
            try:
                if identifier.startswith("G"):
                    metadata, validation_result = geo_service.fetch_metadata_only(
                        identifier
                    )

                    # Use metadata validation service to validate metadata
                    validation_result = (
                        get_metadata_validator().validate_dataset_metadata(
                            metadata=metadata,
                            geo_id=identifier,
                            required_fields=fields_list,
                            required_values=values_dict,
                            threshold=threshold,
                        )
                    )

                    if validation_result:
                        # Format the validation report
                        report = get_metadata_validator().format_validation_report(
                            validation_result, identifier
                        )

                        logger.info(
                            f"Metadata validation completed for {identifier}: {validation_result.recommendation}"
                        )

                        # NEW: Relax validation gate - only block CRITICAL severity
                        severity = getattr(
                            validation_result, "severity", ValidationSeverity.WARNING
                        )

                        if add_to_queue and severity != ValidationSeverity.CRITICAL:
                            # Determine validation status for queue entry
                            if validation_result.recommendation == "proceed":
                                validation_status = ValidationStatus.VALIDATED_CLEAN
                            elif validation_result.recommendation == "skip":
                                validation_status = ValidationStatus.VALIDATION_FAILED
                            else:  # manual_check
                                validation_status = (
                                    ValidationStatus.VALIDATED_WITH_WARNINGS
                                )

                            try:
                                _assert_download_queue_writable()
                                service = get_queue_preparation_service()
                                result = service.prepare(identifier)
                                queue_entry = result.queue_entry

                                # Enrich with validation data from this flow
                                queue_entry.validation_result = (
                                    validation_result.__dict__
                                )
                                queue_entry.validation_status = validation_status

                                data_manager.download_queue.add_entry(queue_entry)

                                entry_id = queue_entry.entry_id
                                recommended_strategy = queue_entry.recommended_strategy

                                logger.info(
                                    f"Added {identifier} to download queue with entry_id: {entry_id}"
                                )

                                # Enhanced response with strategy information
                                report += "\n\n## Download Queue\n\n"
                                report += f"✅ Dataset '{identifier}' validated and added to queue\n"
                                report += f"- **Entry ID**: `{entry_id}`\n"
                                report += f"- **Validation status**: {validation_status.value}\n"
                                if recommended_strategy:
                                    report += f"- **Recommended strategy**: {recommended_strategy.strategy_name} (confidence: {recommended_strategy.confidence:.2f})\n"
                                    report += f"- **Rationale**: {recommended_strategy.rationale}\n"
                                if result.url_data:
                                    report += f"- **Files found**: {result.url_data.file_count}\n"

                                # Add warnings if validation status has warnings
                                if (
                                    validation_status
                                    == ValidationStatus.VALIDATED_WITH_WARNINGS
                                ):
                                    warnings = getattr(
                                        validation_result, "warnings", []
                                    )
                                    if warnings:
                                        report += "\n⚠️ **Warnings**:\n"
                                        for warning in warnings[:3]:
                                            report += f"  - {warning}\n"

                                report += "\n**Next steps**:\n"
                                report += "1. Supervisor can query queue: `get_content_from_workspace(workspace='download_queue')`\n"
                                report += f"2. Hand off to data_expert with entry_id: `{entry_id}`\n"

                            except ManagedPathError:
                                raise  # refused: the tool returns the fixed message
                            except Exception as e:
                                reraise_inference_refusal(e)
                                logger.error(
                                    f"Failed to add {identifier} to download queue: {e}"
                                )
                                # Return validation result even if queue addition fails
                                report += f"\n\n⚠️ Warning: Could not add to download queue: {str(e)}\n"

                        record_params = {
                            "identifier": identifier,
                            "add_to_queue": add_to_queue,
                        }
                        record_text = f"Metadata validation: {identifier}"
                        record = lookup_step("validate_dataset_metadata", record_params, record_text)
                        if record is not None:  # None: no provenance tracker
                            record_ir, record_outputs = record
                            data_manager.log_tool_usage(
                                tool_name="validate_dataset_metadata",
                                parameters=record_params,
                                description=record_text,
                                ir=record_ir,
                                agent=agent_name,
                                outputs=record_outputs,
                            )
                        return report
                    else:
                        raise ToolFailure(
                            what=f"Metadata validation of {identifier} did not finish",
                            why="The metadata validator returned no validation result.",
                        )
                else:
                    # Non-GEO identifier — suggest using prepare_dataset_download
                    return (
                        f"GEO metadata validation is only available for GEO identifiers (GSE*/GDS*). "
                        f"For '{identifier}', use `prepare_dataset_download(accession='{identifier}')` instead."
                    )

            except (InferenceRefused, ManagedPathError, ToolCallError):
                raise
            except Exception as e:
                reraise_inference_refusal(e)
                logger.error(f"Error accessing dataset {identifier}: {e}")
                raise ToolFailure.from_exception(
                    e, what=f"Metadata lookup for {identifier} did not finish"
                ) from e

        except (InferenceRefused, ToolCallError):
            raise
        except ManagedPathError:
            # Refused at the download queue: nothing was added.
            return MANAGED_EXPORT_MESSAGE
        except Exception as e:
            reraise_inference_refusal(e)
            logger.error(f"Error in metadata validation: {e}")
            raise ToolFailure.from_exception(
                e, what="validate_dataset_metadata did not finish"
            ) from e

    validate_dataset_metadata.metadata = {
        "categories": ["UTILITY"],
        "provenance": True,
    }
    validate_dataset_metadata.tags = ["UTILITY"]

    @tool
    def prepare_dataset_download(accession: str, priority: int = 5) -> str:
        """
        Prepare any supported dataset for download (database-agnostic).

        Detects the database from the accession pattern, fetches metadata,
        extracts download URLs, recommends a strategy, and creates a
        DownloadQueueEntry. Works for GEO (GSE*), PRIDE (PXD*),
        SRA (SRR*/SRP*), and MassIVE (MSV*) datasets.

        Use this tool for:
        - PRIDE datasets (PXD*) — proteomics
        - SRA datasets (SRR*/SRP*) — sequencing data
        - MassIVE datasets (MSV*) — mass spectrometry
        - GEO datasets (GSE*) — when you just need queue creation without
          full GEO metadata validation (use validate_dataset_metadata for
          GEO if you need validation details)

        Args:
            accession: Dataset accession (e.g., "PXD063610", "GSE180759",
                      "SRP123456", "MSV000012345")
            priority: Download priority, 1=highest, 10=lowest (default: 5)

        Returns:
            Report with entry_id, strategy, and next steps for data_expert handoff

        Examples:
            prepare_dataset_download(accession="PXD063610")
            prepare_dataset_download(accession="SRP123456", priority=3)
            prepare_dataset_download(accession="MSV000012345")
        """
        try:
            service = get_queue_preparation_service()

            # Check for existing queue entry (dedup)
            existing = [
                entry
                for entry in data_manager.download_queue.list_entries()
                if entry.dataset_id == accession
            ]
            if existing:
                entry = existing[0]
                return (
                    f"Dataset '{accession}' is already in the download queue.\n"
                    f"- **Entry ID**: `{entry.entry_id}`\n"
                    f"- **Status**: {entry.status}\n"
                    f"- **Database**: {entry.database}\n\n"
                    f"To proceed, hand off to data_expert with entry_id: `{entry.entry_id}`"
                )

            # Detect database
            database = service.detect_database(accession)
            if database is None:
                supported = list(service.list_supported_databases())
                raise ToolRefusal(
                    f"prepare_dataset_download cannot detect a database for '{accession}'",
                    "the accession does not match a supported repository's format",
                    "Check the accession format, then call again with an accession from a supported repository.",
                    valid_values=supported,
                )

            # Prepare queue entry (the queue is checked first: nothing is fetched or
            # changed when it would write in the managed figure folder)
            _assert_download_queue_writable()
            result = service.prepare(accession, database=database, priority=priority)

            # Add to download queue
            data_manager.download_queue.add_entry(result.queue_entry)

            entry = result.queue_entry
            strategy = entry.recommended_strategy

            # Build response
            report_parts = [
                f"## Download Prepared: {accession}",
                "",
                f"**Database**: {entry.database.upper()}",
                f"**Entry ID**: `{entry.entry_id}`",
                f"**Status**: {entry.status}",
            ]

            if strategy:
                report_parts.extend(
                    [
                        f"**Strategy**: {strategy.strategy_name} "
                        f"(confidence: {strategy.confidence:.2f})",
                        f"**Rationale**: {strategy.rationale}",
                    ]
                )

            if result.url_data:
                report_parts.append(f"**Files found**: {result.url_data.file_count}")

            report_parts.extend(
                [
                    "",
                    "**Next steps**:",
                    "1. Supervisor can query queue: "
                    "`get_content_from_workspace(workspace='download_queue')`",
                    f"2. Hand off to data_expert with entry_id: `{entry.entry_id}`",
                ]
            )

            logger.info(
                f"Prepared {accession} for download: {entry.entry_id} "
                f"(database={database})"
            )

            record_params = {"accession": accession, "priority": priority}
            record_text = f"Download prepared: {accession}"
            record = lookup_step("prepare_dataset_download", record_params, record_text)
            if record is not None:  # None: no provenance tracker
                record_ir, record_outputs = record
                data_manager.log_tool_usage(
                    tool_name="prepare_dataset_download",
                    parameters=record_params,
                    description=record_text,
                    ir=record_ir,
                    agent=agent_name,
                    outputs=record_outputs,
                )
            return "\n".join(report_parts)

        except ManagedPathError:
            # Refused at the queue's write (its backup file): nothing was added.
            return MANAGED_EXPORT_MESSAGE
        except ToolCallError:
            raise
        except Exception as e:
            reraise_inference_refusal(e)
            logger.error(f"Failed to prepare download for {accession}: {e}")
            raise ToolFailure.from_exception(
                e, what="prepare_dataset_download did not finish"
            ) from e

    prepare_dataset_download.metadata = {"categories": ["UTILITY"], "provenance": True}
    prepare_dataset_download.tags = ["UTILITY"]

    @tool
    def extract_methods(identifier: str, focus: str = None) -> str:
        """
        Extract computational methods from publication(s) - supports single or batch processing.

        Automatically extracts:
        - Software/tools used (e.g., Scanpy, Seurat, DESeq2)
        - Parameter values and cutoffs (e.g., min_genes=200, p<0.05)
        - Statistical methods (e.g., Wilcoxon test, FDR correction)
        - Data sources and sample sizes
        - Normalization and QC workflows

        The service handles batch processing transparently (2-10 papers typical). Use this for
        competitive intelligence, protocol standardization, or replicating published analyses.

        Supported Identifiers:
        - PMID (e.g., "PMID:12345678" or "12345678") - Auto-resolves via PMC/bioRxiv
        - DOI (e.g., "10.1038/s41586-021-12345-6") - Auto-resolves to open access PDF
        - Direct PDF URL (e.g., https://nature.com/articles/paper.pdf)
        - Webpage URL (webpage-first extraction, then PDF fallback)
        - Comma-separated for batch (e.g., "PMID:123,PMID:456" - processes sequentially)

        Extraction Strategy: PMC XML → Webpage → PDF (automatic cascade)

        Args:
            identifier: Publication identifier - single or comma-separated for batch processing
            focus: Optional focus area (options: "software", "parameters", "statistics").
                   When specified, returns only the focused aspect from extraction results.
                   Useful for targeted analysis (e.g., "What software did competitors use?")

        Returns:
            JSON-formatted extraction of methods, parameters, and software used
            OR helpful suggestions if paper is paywalled

        Examples:
            # Single paper extraction
            extract_methods("PMID:12345678")

            # Focus on software tools only
            extract_methods("PMID:12345678", focus="software")

            # Focus on parameter values
            extract_methods("10.1038/s41586-021-12345-6", focus="parameters")

            # Batch processing (2-10 papers typical)
            extract_methods("PMID:123,PMID:456,PMID:789")

            # Batch with software focus for competitive analysis
            extract_methods("PMID:123,PMID:456", focus="software")
        """
        read = []  # the papers whose text was read; recorded in the finally
        try:
            # Check if batch processing (comma-separated identifiers)
            identifiers = [id.strip() for id in identifier.split(",")]

            if len(identifiers) > 1:
                # Batch processing mode
                logger.debug(f"Batch processing {len(identifiers)} publications")
                batch_results = []

                for idx, identifier in enumerate(identifiers, 1):
                    try:
                        logger.info(
                            f"Processing {idx}/{len(identifiers)}: {identifier}"
                        )

                        # Get full content
                        content = get_content_service().get_full_content(
                            source=identifier,
                            prefer_webpage=True,
                            keywords=["methods", "materials", "analysis", "workflow"],
                            max_paragraphs=100,
                        )

                        # Extract methods
                        methods = get_content_service().extract_methods(content)
                        read.append(identifier)

                        batch_results.append(
                            {
                                "identifier": identifier,
                                "status": "success",
                                "software_used": methods.get("software_used", []),
                                "parameters": methods.get("parameters", {}),
                                "statistical_methods": methods.get(
                                    "statistical_methods", []
                                ),
                                "extraction_confidence": methods.get(
                                    "extraction_confidence", 0.0
                                ),
                                "source_type": content.get("source_type", "unknown"),
                            }
                        )

                    except Exception as e:
                        logger.error(
                            f"Failed to extract methods from {identifier}: {e}"
                        )
                        batch_results.append(
                            {
                                "identifier": identifier,
                                "status": "failed",
                                "error": str(e),
                            }
                        )

                # Format batch results
                response = f"## Batch Method Extraction Results ({len(identifiers)} papers)\n\n"

                # Apply focus filter if specified
                if focus and focus.lower() in ["software", "parameters", "statistics"]:
                    response += f"**Focus**: {focus.title()}\n\n"

                for result in batch_results:
                    response += f"### {result['identifier']}\n"
                    if result["status"] == "success":
                        if focus == "software":
                            response += f"**Software**: {', '.join(result['software_used']) if result['software_used'] else 'None detected'}\n\n"
                        elif focus == "parameters":
                            response += f"**Parameters**: {json.dumps(result['parameters'], indent=2)}\n\n"
                        elif focus == "statistics":
                            response += f"**Statistical Methods**: {', '.join(result['statistical_methods']) if result['statistical_methods'] else 'None detected'}\n\n"
                        else:
                            # Full extraction
                            response += f"**Software**: {', '.join(result['software_used']) if result['software_used'] else 'None'}\n"
                            response += f"**Parameters**: {len(result['parameters'])} parameters detected\n"
                            response += f"**Statistical Methods**: {', '.join(result['statistical_methods']) if result['statistical_methods'] else 'None'}\n"
                            response += f"**Confidence**: {result['extraction_confidence']:.2f}\n\n"
                    else:
                        response += f"**Status**: Failed - {result['error']}\n\n"

                logger.info(
                    f"Batch processing complete: {len(batch_results)} papers processed"
                )
                return response

            else:
                # Single paper processing mode
                identifier = identifiers[0]

                # Get full content (webpage-first, with PDF fallback)
                content = get_content_service().get_full_content(
                    source=identifier,
                    prefer_webpage=True,
                    keywords=["methods", "materials", "analysis", "workflow"],
                    max_paragraphs=100,
                )

                if content.get("error"):
                    # No text to read: say why, with the service's next step
                    raise ToolFailure(
                        "extract_methods did not finish",
                        f"{content['error']}. {content.get('suggestions', '')}".rstrip(". "),
                    )
                # Extract methods section
                methods = get_content_service().extract_methods(content)
                read.append(identifier)

                # Apply focus filter if specified
                if focus and focus.lower() in ["software", "parameters", "statistics"]:
                    if focus.lower() == "software":
                        formatted_result = {
                            "software_used": methods.get("software_used", []),
                            "focus": "software",
                        }
                    elif focus.lower() == "parameters":
                        formatted_result = {
                            "parameters": methods.get("parameters", {}),
                            "focus": "parameters",
                        }
                    elif focus.lower() == "statistics":
                        formatted_result = {
                            "statistical_methods": methods.get(
                                "statistical_methods", []
                            ),
                            "focus": "statistics",
                        }
                else:
                    # Full extraction (no focus)
                    formatted_result = {
                        "software_used": methods.get("software_used", []),
                        "parameters": methods.get("parameters", {}),
                        "statistical_methods": methods.get("statistical_methods", []),
                        "extraction_confidence": methods.get(
                            "extraction_confidence", 0.0
                        ),
                        "content_source": content.get("source_type", "unknown"),
                        "extraction_time": content.get("extraction_time", 0.0),
                    }

                formatted = json.dumps(formatted_result, indent=2)
                logger.info(
                    f"Successfully extracted methods from paper: {identifier[:80]}..."
                )

                return f"## Extracted Methods from Paper\n\n{formatted}\n\n**Source Type**: {content.get('source_type')}\n**Extraction Time**: {content.get('extraction_time', 0):.2f}s"

        except ToolCallError:
            raise
        except Exception as e:
            logger.error(f"Error extracting paper methods: {e}")
            raise ToolFailure.from_exception(
                e, what="extract_methods did not finish"
            ) from e
        finally:
            if read:
                parameters = {"identifiers": read, "focus": focus}
                try:
                    data_manager.log_tool_usage(
                        tool_name="extract_methods",
                        parameters=parameters,
                        description="Publication read and cached (not replayed)",
                        ir=_publication_read_ir("extract_methods", parameters),
                        agent=agent_name,
                    )
                except Exception as e:  # a lost record must not hide the read
                    logger.warning(f"extract_methods: step not recorded: {e}")

    extract_methods.metadata = {"categories": ["UTILITY"], "provenance": True}
    extract_methods.tags = ["UTILITY"]

    # ============================================================
    # Phase 1 NEW TOOLS: Two-Tier Access & Webpage-First Strategy
    # ============================================================

    @tool
    def fast_abstract_search(identifier: str) -> str:
        """
        Fast abstract retrieval for publication discovery (200-500ms).

        This is the FAST PATH for two-tier content access strategy. Use this to quickly
        screen publications for relevance before committing to full content extraction.
        Perfect for batch screening, relevance checking, or when you just need the summary.

        Two-Tier Strategy:
        - Tier 1 (this tool): Quick abstract via NCBI (200-500ms) ✅ FAST
        - Tier 2 (read_full_publication): Full content with methods (2-8 seconds)

        Use Cases:
        - Screen multiple papers for relevance (5 papers = 2.5 seconds)
        - Get high-level understanding without full download
        - Check abstract before deciding on method extraction
        - User asks for "abstract" or "summary" only

        Supported Identifiers:
        - PMID: "PMID:12345678" or "12345678"
        - DOI: "10.1038/s41586-021-12345-6"

        Args:
            identifier: PMID or DOI of the publication

        Returns:
            Formatted abstract with title, authors, journal, and full abstract text

        Examples:
            # Fast screening workflow
            fast_abstract_search("PMID:35042229")

            # DOI lookup
            fast_abstract_search("10.1038/s41586-021-03852-1")

        Performance: 200-500ms typical (10x faster than full extraction)
        """
        try:
            logger.info(f"Getting quick abstract for: {identifier}")

            # Initialize AbstractProvider
            abstract_provider = AbstractProvider(data_manager=data_manager)

            # Get abstract metadata
            metadata = abstract_provider.get_abstract(identifier)

            # Format response
            response = f"""## {metadata.title}

**Authors:** {", ".join(metadata.authors[:5])}{"..." if len(metadata.authors) > 5 else ""}
**Journal:** {metadata.journal or "N/A"}
**Published:** {metadata.published or "N/A"}
**PMID:** {metadata.pmid or "N/A"}
**DOI:** {metadata.doi or "N/A"}

### Abstract

{metadata.abstract}

*Retrieved via fast abstract API (no PDF download)*
*For full content with Methods section, use read_full_publication()*
"""

            logger.info(
                f"Successfully retrieved abstract: {len(metadata.abstract)} chars"
            )
            return response

        except Exception as e:
            logger.error(f"Error getting quick abstract: {e}")
            raise ToolFailure.from_exception(e, what='fast_abstract_search did not finish') from e

    fast_abstract_search.metadata = {"categories": ["UTILITY"], "provenance": False}
    fast_abstract_search.tags = ["UTILITY"]

    @tool
    def read_full_publication(identifier: str, prefer_webpage: bool = True) -> str:
        """
        Read full publication content with automatic caching - the DEEP PATH.

        Extracts complete publication content with intelligent three-tier cascade strategy.
        Content is automatically cached for future workspace access. Use after screening
        with fast_abstract_search() or when you need the full Methods section.

        Three-Tier Cascade Strategy:
        - PRIORITY: PMC Full Text XML (500ms, 95% accuracy, structured) ⭐ FASTEST
        - Fallback 1: Webpage extraction (Nature, Science, Cell Press) - 2-5 seconds
        - Fallback 2: PDF parsing with Docling - 3-8 seconds

        Use Cases:
        - Extract complete Methods section for protocol replication
        - User asks for "parameters", "software used", "full text"
        - After relevance check with fast_abstract_search()
        - Need tables, figures, supplementary references

        Automatic Workspace Caching:
        - Content cached as `publication_PMID12345` or `publication_DOI...`
        - Retrieve later with get_content_from_workspace()
        - Enables handoff to specialists with full context

        PMC-First Strategy (Phase 4):
        - Covers 30-40% of biomedical papers (NIH-funded + open access)
        - 95% method extraction accuracy vs 70% from abstracts alone
        - 100% table parsing success vs 80% heuristic approaches
        - Automatic fallback to webpage → PDF if PMC unavailable

        Supported Identifiers:
        - PMID: "PMID:12345678" (auto-tries PMC, then resolves)
        - DOI: "10.1038/s41586-021-12345-6" (auto-tries PMC, then resolves)
        - Direct URL: "https://www.nature.com/articles/s41586-025-09686-5"
        - PDF URL: "https://biorxiv.org/content/10.1101/2024.01.001.pdf"

        Args:
            identifier: PMID, DOI, or URL
            prefer_webpage: Try webpage before PDF (default: True)

        Returns:
            Full content markdown with sections, tables, metadata, and cache location

        Examples:
            # Read with PMC-first auto-cascade
            read_full_publication("PMID:35042229")

            # Read publisher webpage
            read_full_publication("https://www.nature.com/articles/s41586-025-09686-5")

            # Force PDF extraction
            read_full_publication("10.1038/s41586-021-12345-6", prefer_webpage=False)

        Performance:
        - PMC XML: 500ms (fastest path, 30-40% of papers)
        - Webpage: 2-5 seconds
        - PDF: 3-8 seconds
        """
        read_from = None  # where the text came from; recorded in the finally
        try:
            logger.info(f"Getting publication overview for: {identifier}")

            # Check if identifier is a direct webpage URL
            is_webpage_url = identifier.startswith(
                "http"
            ) and not identifier.lower().endswith(".pdf")

            if is_webpage_url and prefer_webpage:
                # Try webpage extraction first
                try:
                    logger.info(
                        f"Attempting webpage extraction for: {identifier[:80]}..."
                    )
                    webpage_provider = WebpageProvider(data_manager=data_manager)

                    # Extract full content
                    markdown_content = webpage_provider.extract(
                        identifier, max_paragraphs=100
                    )

                    response = f"""## Publication Overview (Webpage Extraction)

**Source:** {identifier[:100]}...
**Extraction Method:** Webpage (faster, structure-aware)
**Content Length:** {len(markdown_content)} characters

{markdown_content}

*Extracted from publisher webpage using structure-aware parsing*
*For abstract-only view, use fast_abstract_search()*
"""

                    logger.info(
                        f"Successfully extracted webpage: {len(markdown_content)} chars"
                    )
                    read_from = "webpage"
                    return response

                except Exception as webpage_error:
                    logger.warning(
                        f"Webpage extraction failed, trying PDF fallback: {webpage_error}"
                    )
                    # Fall through to UnifiedContentService extraction below

            # Fallback: Use UnifiedContentService for full extraction (now handles DOI resolution)
            logger.info(
                f"Using ContentAccessService for comprehensive extraction: {identifier}"
            )

            # get_full_content() now handles DOI resolution automatically
            content_result = get_content_service().get_full_content(
                source=identifier,
                prefer_webpage=False,  # Already tried webpage above if applicable
                keywords=["methods", "materials", "analysis"],
                max_paragraphs=100,
            )
            if content_result.get("error"):
                # Nothing to read: the reason and the service's next step
                raise ToolFailure(
                    "read_full_publication did not finish",
                    f"{content_result['error']}. {content_result.get('suggestions', '')}".rstrip(". "),
                )

            # Format response with extracted content
            content = content_result.get("content", "")
            methods_text = content_result.get("methods_text", "")
            tier_used = content_result.get("tier_used", "unknown")
            source_type = content_result.get("source_type", "unknown")
            metadata = content_result.get("metadata", {})
            if not (content or methods_text):
                raise ToolFailure(
                    "read_full_publication did not finish",
                    f"no text came back for {identifier}",
                )

            response = f"""## Publication Overview ({tier_used.replace("_", " ").title()})

**Source:** {identifier}
**Extraction Method:** {source_type.title()} extraction via {tier_used}
**Content Length:** {len(content)} characters
**Software Detected:** {", ".join(metadata.get("software", [])[:5]) if metadata.get("software") else "None"}
**Tables Found:** {metadata.get("tables", 0)}
**Formulas Found:** {metadata.get("formulas", 0)}

{content or methods_text}

*Extracted using {source_type} parsing with automatic DOI/PMID resolution*
*For abstract-only view, use fast_abstract_search()*
"""

            logger.info(
                f"Successfully extracted content via UnifiedContentService: {len(content)} chars"
            )
            read_from = tier_used
            return response

        except ToolCallError:
            raise
        except Exception as e:
            logger.error(f"Error getting publication overview: {e}")
            raise ToolFailure.from_exception(
                e, what="read_full_publication did not finish"
            ) from e
        finally:
            if read_from is not None:
                parameters = {"identifier": identifier, "source": read_from}
                try:
                    data_manager.log_tool_usage(
                        tool_name="read_full_publication",
                        parameters=parameters,
                        description="Publication read and cached (not replayed)",
                        ir=_publication_read_ir("read_full_publication", parameters),
                        agent=agent_name,
                    )
                except Exception as e:  # a lost record must not hide the read
                    logger.warning(f"read_full_publication: step not recorded: {e}")

    read_full_publication.metadata = {"categories": ["UTILITY"], "provenance": True}
    read_full_publication.tags = ["UTILITY"]

    # ============================================================
    # Helper: Flexible Identifier Resolution for Publication Queue
    # ============================================================

    def _find_or_create_queue_entry(identifier: str, data_manager) -> str:
        """
        Resolve flexible identifier to queue entry_id (find existing or create new).

        Handles three identifier types:
        1. Entry ID: "pub_queue_doi_..." → Return as-is (backward compatible)
        2. PMID: "PMID:31204333" or "31204333" → Find or create entry
        3. DOI: "10.1038/..." → Find or create entry

        Args:
            identifier: Entry ID, PMID, or DOI
            data_manager: DataManagerV2 instance for queue access

        Returns:
            Queue entry_id (existing or newly created)

        Raises:
            ValueError: If identifier format invalid or metadata fetch fails
        """
        # Step 1: Check if it's already an entry_id
        if identifier.startswith("pub_queue_"):
            logger.debug(f"Identifier is entry_id: {identifier}")
            return identifier  # Return as-is (backward compatible)

        # Step 2: Parse PMID or DOI
        pmid = None
        doi = None

        # Try parsing as PMID
        if identifier.upper().startswith("PMID:"):
            pmid = identifier[5:].strip()
        elif identifier.isdigit() and len(identifier) == 8:  # Bare PMID (8 digits)
            pmid = identifier
        else:
            # Try parsing as DOI (contains "10.")
            if "10." in identifier:
                doi = identifier.strip()

        if not pmid and not doi:
            raise ValueError(
                f"Invalid identifier '{identifier}'. "
                f"Expected: entry_id (pub_queue_...), PMID (31204333), or DOI (10.1038/...)"
            )

        logger.info(f"Resolving identifier: pmid={pmid}, doi={doi}")

        # Step 3: Search existing queue for matching entry
        queue = data_manager.publication_queue
        if queue and queue.queue_file.exists():
            entries = queue.list_entries()
            for entry in entries:
                # Match by PMID or DOI
                if (pmid and entry.pmid == pmid) or (doi and entry.doi == doi):
                    logger.info(f"Found existing queue entry: {entry.entry_id}")
                    return entry.entry_id

        # Step 4: Not found - create new entry
        logger.info(f"Creating new queue entry for {identifier}")

        # Fetch metadata from PubMed
        try:
            # Use AbstractProvider for quick metadata fetch
            abstract_provider = AbstractProvider(data_manager=data_manager)
            metadata = abstract_provider.get_abstract(pmid or doi)

            # Create entry_id from PMID or DOI
            if pmid:
                entry_id = f"pub_queue_pmid_{pmid}"
            else:
                # Sanitize DOI for entry_id
                doi_sanitized = doi.replace("/", "_").replace(".", "_")
                entry_id = f"pub_queue_doi_{doi_sanitized}"

            # Create PublicationQueueEntry
            from datetime import datetime

            from lobster.core.schemas.publication_queue import (
                PublicationQueueEntry,
                PublicationStatus,
            )

            now = datetime.now()

            entry = PublicationQueueEntry(
                entry_id=entry_id,
                pmid=metadata.pmid,
                doi=metadata.doi,
                title=metadata.title,
                authors=metadata.authors,
                journal=metadata.journal,
                year=metadata.published[:4] if metadata.published else None,
                abstract=metadata.abstract,
                priority=5,  # Default priority
                status=PublicationStatus.PENDING,
                schema_type="general",  # Default schema
                extraction_level="methods",
                created_at=now,
                updated_at=now,
            )

            # Add to queue (auto-creates queue file if needed)
            queue.add_entry(entry)

            logger.info(f"Created queue entry: {entry_id}")
            return entry_id

        except ManagedPathError:
            raise  # refused at the queue's write: not a metadata failure
        except Exception as e:
            reraise_inference_refusal(e)
            logger.error(f"Failed to create queue entry for {identifier}: {e}")
            raise ValueError(f"Could not fetch metadata for {identifier}: {e}")

    # ============================================================
    # Publication Queue Management (3 tools)
    # ============================================================

    @tool
    def process_publication_entry(
        entry_id: str,
        extraction_tasks: str = "resolve_identifiers,ncbi_enrich,metadata,methods,identifiers,validate_provenance,fetch_sra_metadata",
        status_override: str = None,
        error_message: str = None,
    ) -> str:
        """
        Process a publication queue entry OR manually update its status.

        **Two modes of operation:**

        1. **Processing mode** (default): Full 7-step pipeline with NCBI enrichment
        2. **Status override mode**: Manually update status without processing

        **Processing Mode** - Flexible identifier handling:
        - Queue entry ID: "pub_queue_doi_10_1234..." (existing entry)
        - PMID: "PMID:31204333" or "31204333" (find or create entry)
        - DOI: "10.1038/..." (find or create entry)

        If PMID/DOI provided and not in queue:
        - Auto-creates queue entry with metadata from PubMed/DOI.org
        - Initializes queue file if doesn't exist
        - Returns processing report as normal

        **Status Override Mode** - Use ONLY for:
        - Resetting stale entries (stuck in "extracting") to "pending" before retry
        - Marking unrecoverable entries as "failed" with error messages
        - Administrative corrections when processing is impossible

        Args:
            entry_id: Entry ID OR PMID OR DOI (flexible)
            extraction_tasks: Comma-separated tasks (default: full 7-step pipeline)
                            Individual tasks:
                            - "resolve_identifiers": DOI → PMID resolution via NCBI ID Converter
                            - "ncbi_enrich": E-Link dataset discovery (GEO, SRA, BioProject, BioSample)
                            - "metadata": Abstract/introduction/methods extraction from PMC/publisher
                            - "methods": Detailed methods section extraction
                            - "identifiers": Regex-based identifier extraction from full text
                            - "validate_provenance": Section-based provenance (primary vs referenced data)
                            - "fetch_sra_metadata": BioProject → SRA sample metadata via pysradb
                            Shortcuts:
                            - "full_text": Runs all 7 steps (same as default)
                            Subset examples:
                            - "metadata,identifiers": Quick text mining only
                            - "ncbi_enrich,fetch_sra_metadata": NCBI-only enrichment
                            Ignored if status_override is set.
            status_override: Manual status update (default: None = processing mode)
                           Options: "pending", "extracting", "completed", "failed", "paywalled", "handoff_ready"
                           When set, skips processing and directly updates status.
            error_message: Error message for failed status (only used with status_override="failed")

        Returns:
            Processing report with extracted content OR status update confirmation

        Examples:
            # PROCESSING MODE: Process existing queue entry
            process_publication_entry("pub_queue_abc123")

            # PROCESSING MODE: Process PMID (auto-creates entry if needed)
            process_publication_entry("PMID:31204333")
            process_publication_entry("31204333")

            # PROCESSING MODE: Process DOI (auto-creates entry if needed)
            process_publication_entry("10.1038/s41586-021-03852-1")

            # STATUS OVERRIDE MODE: Reset stale entry to pending
            process_publication_entry("pub_queue_abc123", status_override="pending")

            # STATUS OVERRIDE MODE: Mark as failed with error
            process_publication_entry("pub_queue_abc123", status_override="failed",
                                    error_message="Content not accessible")

            # STATUS OVERRIDE MODE: Mark as paywalled (when extraction is blocked)
            process_publication_entry("pub_queue_abc123", status_override="paywalled")
        """
        if not HAS_PUBLICATION_PROCESSING:
            raise _publication_service_missing("process a publication entry")

        from lobster.services.orchestration.publication_processing_service import (
            publication_queue_refused,
        )

        # The queue's lock file, queue file, temporary sibling or backups inside the
        # managed figure folder: nothing is created, fetched, changed or logged.
        if publication_queue_refused(data_manager):
            return MANAGED_EXPORT_MESSAGE

        # STATUS OVERRIDE MODE: Manual status update without processing
        if status_override:
            try:
                # Validate status
                valid_statuses = [
                    "pending",
                    "extracting",
                    "metadata_extracted",
                    "metadata_enriched",
                    "handoff_ready",
                    # NOTE: "completed" is intentionally excluded
                    # ONLY metadata_assistant can set COMPLETED status after harmonization
                    # research_agent should NEVER mark entries as complete
                    "failed",
                    "paywalled",
                ]
                if status_override.lower() not in valid_statuses:
                    return f"Error: Invalid status '{status_override}'. Valid options: {', '.join(valid_statuses)}"

                # Get current entry
                try:
                    entry = data_manager.publication_queue.get_entry(entry_id)
                except Exception as e:
                    raise ToolFailure.from_exception(e, what='process_publication_entry did not finish') from e

                # Update status
                old_status = str(entry.status)
                if publication_queue_refused(data_manager):  # at the write
                    return MANAGED_EXPORT_MESSAGE
                data_manager.publication_queue.update_status(
                    entry_id=entry_id,
                    status=(
                        status_override.lower()
                        if isinstance(entry.status, str)
                        else entry.status.__class__(status_override.lower())
                    ),
                    error=(
                        error_message if status_override.lower() == "failed" else None
                    ),
                    processed_by="research_agent",
                )

                # Log provenance (PROV-inspired; orchestration operation - no IR)
                record_params = {
                    "entry_id": entry_id,
                    "mode": "status_override",
                    "old_status": old_status,
                    "new_status": status_override.lower(),
                    "error_message": (
                        error_message
                        if status_override.lower() == "failed"
                        else None
                    ),
                    "title": entry.title or "N/A",
                    "pmid": entry.pmid,
                    "doi": entry.doi,
                }
                record_text = f"Updated publication status {entry_id}: {old_status} → {status_override.lower()}"
                record = lookup_step("process_publication_entry", record_params, record_text)
                if record is not None:  # None: no provenance tracker
                    record_ir, record_outputs = record
                    data_manager.log_tool_usage(
                        tool_name="process_publication_entry",
                        parameters=record_params,
                        description=record_text,
                        ir=record_ir,
                        agent=agent_name,
                        outputs=record_outputs,
                    )

                response = f"""## Publication Status Updated (Manual Override)

**Entry ID**: {entry_id}
**Title**: {entry.title or "N/A"}
**Old Status**: {old_status}
**New Status**: {status_override.upper()}
"""

                if error_message:
                    response += f"\n**Error Message**: {error_message}\n"

                return response

            except ManagedPathError:
                # Refused at the queue's write (its backup file): nothing changed.
                return MANAGED_EXPORT_MESSAGE
            except Exception as e:
                logger.error(f"Failed to update publication status: {e}")
                raise ToolFailure.from_exception(e, what='process_publication_entry did not finish') from e

        # PROCESSING MODE: Full content extraction workflow
        # Resolve identifier: entry_id, PMID, or DOI → entry_id
        try:
            resolved_entry_id = _find_or_create_queue_entry(entry_id, data_manager)
        except ManagedPathError:
            # Refused at the queue's write (its backup file): nothing was added.
            return MANAGED_EXPORT_MESSAGE

        # Process the entry (returns structured outcome)
        outcome = publication_processing_service.process_entry(
            entry_id=resolved_entry_id, extraction_tasks=extraction_tasks
        )
        from lobster.services.orchestration.publication_processing_service import (
            entry_refused,
        )

        if entry_refused(outcome):
            return outcome.response_markdown  # refused: nothing processed or logged
        record_params = {
            "entry_id": resolved_entry_id,
            "extraction_tasks": extraction_tasks,
        }
        record_text = f"Publication processed: {resolved_entry_id}"
        record = lookup_step("process_publication_entry", record_params, record_text)
        if record is not None:  # None: no provenance tracker
            record_ir, record_outputs = record
            data_manager.log_tool_usage(
                tool_name="process_publication_entry",
                parameters=record_params,
                description=record_text,
                ir=record_ir,
                agent=agent_name,
                outputs=record_outputs,
            )
        return outcome.response_markdown

    process_publication_entry.metadata = {
        "categories": ["UTILITY"],
        "provenance": True,
    }
    process_publication_entry.tags = ["UTILITY"]

    @tool
    def process_publication_queue(
        status_filter: str = "pending",
        max_entries: int = 0,
        extraction_tasks: str = "resolve_identifiers,ncbi_enrich,metadata,methods,identifiers,validate_provenance,fetch_sra_metadata",
        parallel_workers: int = 1,
        force_reprocess: bool = False,
    ) -> str:
        """
        Batch process multiple publication queue entries.

        Args:
            status_filter: Queue status to target (default: "pending").
                          Options: pending, extracting, completed, handoff_ready, etc.
                          Ignored if force_reprocess=True.
            max_entries: Maximum entries to process (0 = all matching).
            extraction_tasks: Comma-separated tasks (default: full 7-step pipeline).
                            Individual tasks:
                            - "resolve_identifiers": DOI → PMID resolution via NCBI ID Converter
                            - "ncbi_enrich": E-Link dataset discovery (GEO, SRA, BioProject, BioSample)
                            - "metadata": Abstract/introduction/methods extraction from PMC/publisher
                            - "methods": Detailed methods section extraction
                            - "identifiers": Regex-based identifier extraction from full text
                            - "validate_provenance": Section-based provenance (primary vs referenced data)
                            - "fetch_sra_metadata": BioProject → SRA sample metadata via pysradb
                            Shortcuts:
                            - "full_text": Runs all 7 steps (same as default)
                            Subset examples:
                            - "metadata,identifiers": Quick text mining only
                            - "ncbi_enrich,fetch_sra_metadata": NCBI-only enrichment
            parallel_workers: Number of parallel workers (default: 1 = sequential).
                             Use 2-8 for faster processing of large queues.
                             Higher values (>5) risk NCBI API rate limit issues.
            force_reprocess: Reprocess ALL entries regardless of current status (default: False).
                            When True, ignores status_filter and processes all queue entries.
                            Use for: batch re-enrichment with updated logic, comprehensive reprocessing.
                            Combine with max_entries to limit scope (e.g., first 10 entries only).

        Returns:
            Processing report with per-entry status, identifiers found, and workspace keys.

        Examples:
            # Process first 3 pending entries (sequential)
            process_publication_queue(max_entries=3)

            # Process 10 entries with 2 parallel workers
            process_publication_queue(max_entries=10, parallel_workers=2)

            # Process all metadata_enriched entries (re-extraction)
            process_publication_queue(status_filter="metadata_enriched", max_entries=0)

            # BATCH REPROCESSING: Reprocess first 10 entries regardless of status
            process_publication_queue(force_reprocess=True, max_entries=10)

            # BATCH REPROCESSING: Reprocess ALL entries (use with caution!)
            process_publication_queue(force_reprocess=True, max_entries=0)
        """
        if not HAS_PUBLICATION_PROCESSING:
            raise _publication_service_missing("process the publication queue")

        if parallel_workers > 1:
            # Use parallel processing with Rich progress display
            try:
                from lobster.core.schemas.publication_queue import PublicationStatus
            except ImportError as e:
                raise ToolFailure(
                    "cannot process the publication queue in parallel",
                    f"the queue schema did not load ({e}); an installation problem, "
                    "not a subscription limit",
                ) from e

            queue = data_manager.publication_queue
            status_enum = None

            # Force reprocess mode: ignore status filter, process all entries
            if force_reprocess:
                status_enum = None  # None = all entries
            elif status_filter and status_filter.lower() not in {"any", "all"}:
                try:
                    status_enum = PublicationStatus(status_filter.lower())
                except ValueError:
                    return f"Error: Invalid status filter '{status_filter}'"

            entries = sorted(
                queue.list_entries(status=status_enum), key=lambda e: e.created_at
            )
            if max_entries and max_entries > 0:
                entries = entries[:max_entries]

            if not entries:
                return (
                    f"No publication queue entries found with status '{status_filter}'."
                )

            entry_ids = [e.entry_id for e in entries]

            result = publication_processing_service.process_entries_parallel(
                entry_ids=entry_ids,
                extraction_tasks=extraction_tasks,
                max_workers=parallel_workers,
                show_progress=True,
            )
            # One batch record holding each entry's outcome (no per-entry records)
            record_params = {
                "status_filter": status_filter,
                "max_entries": max_entries,
                "entries": result.entry_records(entry_ids),
            }
            record_text = f"Batch processing: {len(entry_ids)} publication entries"
            record = lookup_step("process_publication_queue", record_params, record_text)
            if record is not None:  # None: no provenance tracker
                record_ir, record_outputs = record
                data_manager.log_tool_usage(
                    tool_name="process_publication_queue",
                    parameters=record_params,
                    description=record_text,
                    ir=record_ir,
                    agent=agent_name,
                    outputs=record_outputs,
                )
            return result.to_summary_string()
        else:
            # Sequential processing
            # Force reprocess mode: pass None to process all entries
            final_status_filter = None if force_reprocess else status_filter
            entries = []
            result = publication_processing_service.process_queue_entries(
                status_filter=final_status_filter,
                max_entries=max_entries,
                extraction_tasks=extraction_tasks,
                entry_records=entries,
            )
            if not entries:  # nothing processed: no record, as in the parallel path
                return result
            # The same batch record as the parallel path
            record_params = {
                "status_filter": status_filter,
                "max_entries": max_entries,
                "entries": entries,
            }
            record_text = f"Batch processing: {len(entries)} publication entries"
            record = lookup_step("process_publication_queue", record_params, record_text)
            if record is not None:  # None: no provenance tracker
                record_ir, record_outputs = record
                data_manager.log_tool_usage(
                    tool_name="process_publication_queue",
                    parameters=record_params,
                    description=record_text,
                    ir=record_ir,
                    agent=agent_name,
                    outputs=record_outputs,
                )
            return result

    process_publication_queue.metadata = {
        "categories": ["UTILITY"],
        "provenance": True,
    }
    process_publication_queue.tags = ["UTILITY"]

    # ============================================================
    # Phase 4 TOOLS: Workspace Management (shared tools from workspace_tool.py)
    # ============================================================

    # Create workspace tools using shared factories (Phase 7+: deduplication complete)
    write_to_workspace = create_write_to_workspace_tool(data_manager)
    write_to_workspace.metadata = {"categories": ["UTILITY"], "provenance": True}
    write_to_workspace.tags = ["UTILITY"]
    get_content_from_workspace = create_get_content_from_workspace_tool(
        data_manager, agent_name="research_agent"
    )
    get_content_from_workspace.metadata = {
        "categories": ["UTILITY"],
        "provenance": False,
    }
    get_content_from_workspace.tags = ["UTILITY"]

    # ============================================================
    # Peptide database search tool
    # ============================================================

    @tool
    def search_peptide_databases(
        query: str,
        database: str = "all",
        max_results: int = 10,
    ) -> str:
        """Search peptide databases (DBAASP, IEDB, Peptipedia) for sequences matching query.

        Args:
            query: Search query (sequence, keyword, activity type)
            database: Which database — "dbaasp", "iedb", "peptipedia", or "all"
            max_results: Max results per database (default 10)
        """
        from lobster.tools.providers.dbaasp_provider import DBAASPProvider
        from lobster.tools.providers.iedb_provider import IEDBProvider
        from lobster.tools.providers.peptipedia_provider import PeptipediaProvider

        providers_map = {
            "dbaasp": DBAASPProvider,
            "iedb": IEDBProvider,
            "peptipedia": PeptipediaProvider,
        }

        db_lower = database.lower()
        if db_lower == "all":
            selected = list(providers_map.items())
        elif db_lower in providers_map:
            selected = [(db_lower, providers_map[db_lower])]
        else:
            raise ToolRefusal(
                f"search_peptide_databases cannot search '{database}'",
                "it is not a peptide database this tool knows",
                "Pass one of the valid values as database.",
                valid_values=["dbaasp", "iedb", "peptipedia", "all"],
            )

        all_results = []
        failures = []
        for db_name, provider_cls in selected:
            try:
                provider = provider_cls()
                results = provider.search_sequences(query, max_results=max_results)
                if results:
                    formatted = provider.format_results(results, query)
                    all_results.append(formatted)
            except Exception as e:
                logger.warning(f"Peptide search failed for {db_name}: {e}")
                failures.append(f"{db_name}: {e}")
                all_results.append(f"## {db_name.upper()}\nSearch failed: {e}\n")

        if len(failures) == len(selected):
            raise ToolFailure(
                "search_peptide_databases did not finish", "; ".join(failures)
            )
        if not all_results:
            return f"No peptide results found for query: {query}"

        return "\n---\n\n".join(all_results)

    search_peptide_databases.metadata = {"categories": ["UTILITY"], "provenance": False}
    search_peptide_databases.tags = ["UTILITY"]

    base_tools = [
        # --------------------------------
        # Literature discovery tools (3 tools)
        search_literature,
        fast_dataset_search,
        find_related_entries,
        # --------------------------------
        # Content analysis tools (4 tools)
        get_dataset_metadata,
        fast_abstract_search,
        read_full_publication,
        extract_methods,
        # --------------------------------
        # Publication Queue Management (2 tools)
        process_publication_entry,  # Now includes status_override for manual updates
        process_publication_queue,
        # --------------------------------
        # Workspace management tools (2 tools)
        write_to_workspace,
        get_content_from_workspace,
        # --------------------------------
        # System tools (2 tools)
        validate_dataset_metadata,
        prepare_dataset_download,  # Multi-database queue preparation (GEO, PRIDE, SRA, MassIVE)
        # --------------------------------
        # Peptide database search (1 tool)
        search_peptide_databases,
        # --------------------------------
        # Total: 14 tools (3 discovery + 4 content + 2 pub queue + 2 workspace + 2 system + 1 peptide)
    ]

    return build_expert(
        AGENT_CONFIG.name,
        data_manager,
        base_tools,
        create_research_agent_prompt(),
        agent_name=agent_name,
        state_schema=ResearchAgentState,
        callback_handler=callback_handler,
        delegation_tools=delegation_tools,
        workspace_path=workspace_path,
        provider_override=provider_override,
        model_override=model_override,
        inference_context=inference_context,
        model_factory=model_factory,
        capture_binding=True,
        # External text must never reach custom code.
        code_tool=False,
    )
