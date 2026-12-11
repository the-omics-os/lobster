"""Services for orchestrating publication queue extraction workflows."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from lobster.core.data_manager_v2 import DataManagerV2
from lobster.core.figures.errors import ManagedPathError
from lobster.core.figures.export_dirs import assert_dirs_allowed
from lobster.core.figures.export_guard import (
    MANAGED_EXPORT_MESSAGE,
    assert_export_allowed,
    export_refused,
)
from lobster.core.schemas.publication_queue import (
    PublicationQueueEntry,
    PublicationStatus,
)
from lobster.core.tool_contract.errors import ToolFailure
from lobster.services.data_access.content_access_service import ContentAccessService
from lobster.services.data_access.workspace_content_service import (
    ContentType,
    MetadataContent,
    WorkspaceContentService,
)
from lobster.services.metadata.identifier_provenance_service import (
    IdentifierProvenanceService,
)
from lobster.tools.providers.sra_provider import SRAProvider
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


# Root loggers to suppress during Rich progress display
# Using root loggers + propagation ensures ALL child loggers are suppressed
_LOGGERS_TO_SUPPRESS = [
    "lobster",  # Root: catches all lobster.* loggers
    "urllib3",  # HTTP client library
    "httpx",  # HTTP client library
    "httpcore",  # HTTP client internals
    "filelock",  # File locking library
]


@contextmanager
def _suppress_logs(min_level: int = logging.CRITICAL + 1):
    """
    Temporarily suppress logs during Rich progress display.

    This prevents log messages from interleaving with and disrupting the
    Rich progress bars. By default, ALL logs are suppressed (CRITICAL+1).

    Strategy:
    - Suppress root "lobster" logger (catches ALL child loggers via propagation)
    - Suppress common HTTP client loggers (urllib3, httpx, httpcore)
    - Save/restore original levels to avoid side effects

    Args:
        min_level: Minimum log level to show (default: CRITICAL+1 = suppress all).
                   Use logging.ERROR to show errors, logging.WARNING for warnings, etc.
    """
    original_levels = {}

    # Suppress root loggers (child loggers inherit via propagation)
    for name in _LOGGERS_TO_SUPPRESS:
        log = logging.getLogger(name)
        original_levels[name] = log.level
        log.setLevel(min_level)

    # Also capture all existing lobster.* child loggers for safety
    # (in case propagate=False was set somewhere)
    for logger_name in list(logging.Logger.manager.loggerDict.keys()):
        if logger_name.startswith("lobster."):
            log = logging.getLogger(logger_name)
            if logger_name not in original_levels:
                original_levels[logger_name] = log.level
                log.setLevel(min_level)

    try:
        yield
    finally:
        for name, level in original_levels.items():
            logging.getLogger(name).setLevel(level)


class PublicationProcessingService:
    """High-level orchestration for publication queue extraction."""

    def __init__(
        self, data_manager: DataManagerV2, suppress_provider_logs: bool = True
    ) -> None:
        self.data_manager = data_manager
        self.content_service = ContentAccessService(data_manager=data_manager)
        self.workspace_service = WorkspaceContentService(data_manager=data_manager)
        self.sra_provider = SRAProvider(data_manager=data_manager)
        # Lazy-initialized to avoid creating new provider (and Redis connection) per entry
        self._pubmed_provider = None
        self._suppress_provider_logs = suppress_provider_logs
        if getattr(self.data_manager, "profile_timings_enabled", False):
            self.enable_timing(True)
        self._timing_enabled = False
        # Batch E-Link cache for 100x speedup (populated in process_entries_parallel)
        self._batch_elink_cache = {}
        self._latest_timings: Dict[str, float] = {}

    @property
    def pubmed_provider(self):
        """
        Lazy-initialized PubMedProvider singleton for this service.

        Avoids creating a new provider (and triggering Redis connection pool
        initialization) for every entry processed. The provider is created
        once and reused for the lifetime of the service.
        """
        if self._pubmed_provider is None:
            from lobster.tools.providers.pubmed_provider import PubMedProvider

            self._pubmed_provider = PubMedProvider(data_manager=self.data_manager)
        return self._pubmed_provider

    @property
    def provenance_service(self) -> IdentifierProvenanceService:
        """
        Lazy-initialized IdentifierProvenanceService.

        Uses the shared PubMedProvider for E-Link validation to avoid
        creating redundant connections.
        """
        if not hasattr(self, "_provenance_service") or self._provenance_service is None:
            self._provenance_service = IdentifierProvenanceService(
                pubmed_provider=self.pubmed_provider
            )
        return self._provenance_service

    def _get_best_source_for_extraction(
        self, entry: PublicationQueueEntry
    ) -> Optional[str]:
        """
        Get best source for content extraction with PMC-first strategy.

        Priority (identifiers first for PMC Open Access, URLs as fallback):
        1. PMC ID (from NCBI enrichment - guaranteed free open access XML)
        2. PMID (triggers PMC lookup in content_access_service)
        3. PubMed URL (extract PMID for PMC lookup)
        4. DOI (can resolve to PMC via content_access_service)
        5. Fulltext URL (publisher page - often paywalled, fallback only)
        6. PDF URL (direct PDF for Docling extraction)
        7. Metadata URL (webpage scraping - last resort)

        This ordering ensures PMC Open Access is tried BEFORE publisher URLs,
        avoiding 403 Forbidden errors from paywalled publishers (Cell, Elsevier, etc.).

        Args:
            entry: PublicationQueueEntry with URL fields populated from RIS

        Returns:
            Best source identifier/URL for content extraction, or None
        """
        # Priority 1: PMC ID (from NCBI enrichment - guaranteed free open access)
        if entry.pmc_id:
            logger.debug(f"Using PMC ID (priority 1, open access): {entry.pmc_id}")
            return entry.pmc_id

        # Priority 2: PMID (triggers automatic PMC lookup in content_access_service)
        if entry.pmid:
            logger.debug(
                f"Using PMID (priority 2, may resolve to PMC): PMID:{entry.pmid}"
            )
            return f"PMID:{entry.pmid}"

        # Priority 3: PubMed URL → extract PMID for PMC lookup
        if entry.pubmed_url:
            pmid = self._extract_pmid_from_url(entry.pubmed_url)
            if pmid:
                logger.debug(f"Using PubMed URL (priority 3), extracted PMID:{pmid}")
                return f"PMID:{pmid}"

        # Priority 4: DOI (can resolve to PMC via content_access_service)
        if entry.doi:
            doi_value = entry.doi.strip()
            lower_doi = doi_value.lower()
            if lower_doi.startswith("http://") or lower_doi.startswith("https://"):
                parsed = urllib.parse.urlparse(doi_value)
                host = (parsed.hostname or "").lower()
                if host and host not in {"doi.org", "www.doi.org"}:
                    logger.debug(
                        f"DOI field contains URL (treating as fulltext): {doi_value}"
                    )
                    return doi_value
            logger.debug(f"Using DOI (priority 4): {entry.doi}")
            return entry.doi

        # Priority 5: Fulltext URL (fallback - may be paywalled)
        if entry.fulltext_url:
            logger.debug(
                f"Using fulltext URL (priority 5, fallback): {entry.fulltext_url}"
            )
            return entry.fulltext_url

        # Priority 6: Direct PDF (fallback for Docling extraction)
        if entry.pdf_url:
            logger.debug(f"Using PDF URL (priority 6, fallback): {entry.pdf_url}")
            return entry.pdf_url

        # Priority 7: Article/metadata URL (last resort - webpage scraping)
        if entry.metadata_url:
            logger.debug(
                f"Using metadata URL (priority 7, last resort): {entry.metadata_url}"
            )
            return entry.metadata_url

        return None

    def _extract_pmid_from_url(self, pubmed_url: str) -> Optional[str]:
        """
        Extract PMID from a PubMed URL.

        Handles formats:
        - http://www.ncbi.nlm.nih.gov/pubmed/38906102
        - https://pubmed.ncbi.nlm.nih.gov/38906102/

        Args:
            pubmed_url: PubMed URL string

        Returns:
            PMID string or None if extraction fails
        """
        if not pubmed_url:
            return None

        # Pattern for PMID in URL path
        match = re.search(r"/pubmed/(\d+)", pubmed_url.lower())
        if match:
            return match.group(1)

        # Alternative pattern for newer PubMed URLs
        match = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", pubmed_url.lower())
        if match:
            return match.group(1)

        return None

    def _resolve_identifiers_via_ncbi(self, doi: str) -> Dict[str, str]:
        """
        Resolve DOI to PMID and PMC ID using NCBI ID Converter API.

        This enables E-Link enrichment for publications that only have DOIs
        (common in RIS exports from Crossref and publisher websites).

        API: http://www.ncbi.nlm.nih.gov/pmc/tools/id-converter-api/

        Args:
            doi: Digital Object Identifier (e.g., "10.3389/fendo.2022.970825")

        Returns:
            Dict with keys: 'pmid', 'pmc', 'doi' (empty string if not found)
        """
        import requests
        from lxml import html

        from lobster.config.settings import get_settings

        settings = get_settings()
        ncbi_email = getattr(settings, "NCBI_EMAIL", "lobster@omics-os.com")

        convert_url = (
            f"https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
            f"?tool=lobster&email={ncbi_email}&ids={doi}"
        )

        try:
            response = requests.get(convert_url, timeout=10)
            response.raise_for_status()

            tree = html.fromstring(response.content)
            record = tree.find(".//record")

            if record is None:
                logger.debug(f"No record found for DOI {doi} in NCBI ID Converter")
                return {"pmid": "", "pmc": "", "doi": doi}

            attrib = record.attrib

            # Check for error status (DOI not in PubMed)
            if "status" in attrib and attrib["status"] == "error":
                errmsg = attrib.get("errmsg", "Unknown error")
                logger.debug(f"NCBI ID Converter error for DOI {doi}: {errmsg}")
                return {"pmid": "", "pmc": "", "doi": doi}

            result = {
                "pmid": attrib.get("pmid", ""),
                "pmc": attrib.get("pmcid", ""),
                "doi": attrib.get("doi", doi),
            }

            if result["pmid"]:
                logger.debug(
                    f"Resolved DOI {doi} → PMID:{result['pmid']}, PMC:{result['pmc']}"
                )
            else:
                logger.debug(
                    f"DOI {doi} not found in PubMed (may be preprint or non-indexed)"
                )

            return result

        except Exception as e:
            logger.warning(f"NCBI ID Converter failed for DOI {doi}: {e}")
            return {"pmid": "", "pmc": "", "doi": doi}

    # ------------------------------------------------------------------
    # Timing helpers
    # ------------------------------------------------------------------

    @contextmanager
    def _measure_step(self, name: str):
        """Context manager to capture elapsed time for a processing step."""

        if not self._timing_enabled:
            yield
            return

        start = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - start
            self._latest_timings[name] = elapsed
            logger.debug("%s completed in %.2fs", name, elapsed)

    def enable_timing(self, enabled: bool = True) -> None:
        """Enable or disable per-step timing instrumentation."""

        self._timing_enabled = enabled
        if not enabled:
            self._latest_timings = {}

    def get_latest_timings(self, clear: bool = False) -> Dict[str, float]:
        """Return the most recent per-step timing measurements."""

        result = dict(self._latest_timings)
        if clear:
            self._latest_timings = {}
        return result

    def _resolve_identifiers(self, entry: PublicationQueueEntry) -> Dict[str, Any]:
        """
        Resolve missing identifiers from DOI before NCBI enrichment.

        This enables E-Link dataset discovery for publications that only have DOIs
        in their RIS data (common with Crossref and publisher exports).

        Priority:
        1. Skip if PMID already present
        2. DOI → NCBI ID Converter → PMID + PMC ID

        Args:
            entry: PublicationQueueEntry with DOI but potentially missing PMID

        Returns:
            Dict with resolution results:
            - resolved_pmid: The resolved PMID (or None)
            - resolved_pmc: The resolved PMC ID (or None)
            - success: Whether resolution found new identifiers
            - skipped: Whether resolution was skipped (PMID already present)
            - error: Error message if failed
        """
        result = {
            "resolved_pmid": None,
            "resolved_pmc": None,
            "success": False,
            "skipped": False,
            "error": None,
        }

        # Check if PMID already available
        pmid = entry.pmid
        if not pmid and entry.pubmed_url:
            pmid = self._extract_pmid_from_url(entry.pubmed_url)

        if pmid:
            # Ensure entry.pmid is set even if extracted from URL
            if not entry.pmid and pmid:
                entry.pmid = pmid
            result["skipped"] = True
            result["resolved_pmid"] = pmid
            logger.debug(
                f"Skipping identifier resolution - PMID already present: {pmid}"
            )
            return result

        # Try to resolve from DOI
        if not entry.doi:
            result["error"] = "No DOI available for identifier resolution"
            return result

        logger.debug(f"Resolving identifiers for DOI: {entry.doi}")

        resolved = self._resolve_identifiers_via_ncbi(entry.doi)

        if resolved["pmid"]:
            result["resolved_pmid"] = resolved["pmid"]
            result["resolved_pmc"] = resolved["pmc"] if resolved["pmc"] else None
            result["success"] = True

            # Update the entry with resolved identifiers
            entry.pmid = resolved["pmid"]
            if resolved["pmc"] and not entry.pmc_id:
                entry.pmc_id = resolved["pmc"]

            logger.debug(
                f"Successfully resolved DOI {entry.doi} → "
                f"PMID:{resolved['pmid']}, PMC:{resolved['pmc'] or 'N/A'}"
            )
        else:
            result["error"] = (
                f"DOI {entry.doi} not found in PubMed (may be preprint or non-indexed)"
            )
            logger.debug(result["error"])

        return result

    def _enrich_from_ncbi(self, entry: PublicationQueueEntry) -> Dict[str, Any]:
        """
        Enrich publication entry with NCBI E-Link data before full content extraction.

        Uses NCBI E-Link API to find linked datasets (GEO, SRA, BioProject, BioSample)
        directly from the PMID, without needing to read the full publication.

        This is faster and more reliable than regex extraction from full text because:
        1. No need to download/parse the full publication
        2. Uses official NCBI database links (authoritative)
        3. Works even for paywalled publications
        4. Discovers datasets that may not be mentioned in the text

        Args:
            entry: PublicationQueueEntry with PMID or pubmed_url

        Returns:
            Dict with enrichment results:
            - pmid: The PMID used
            - linked_datasets: Dict of database → List of accessions
            - pmc_id: PMC ID if available (for full text access)
            - success: Whether enrichment succeeded
            - error: Error message if failed
        """
        result = {
            "pmid": None,
            "linked_datasets": {},
            "pmc_id": None,
            "success": False,
            "error": None,
        }

        # Get PMID from entry or extract from URL
        pmid = entry.pmid
        if not pmid and entry.pubmed_url:
            pmid = self._extract_pmid_from_url(entry.pubmed_url)

        if not pmid:
            result["error"] = "No PMID available for NCBI enrichment"
            return result

        result["pmid"] = pmid
        logger.debug(f"Enriching publication from NCBI E-Link: PMID {pmid}")

        try:
            # Use lazy-initialized provider to avoid repeated Redis pool initialization
            provider = self.pubmed_provider

            # Get linked datasets via E-Link (batch cache or fallback to sequential)
            with self._measure_step("ncbi_enrich:linked_datasets"):
                # Check if batch cache is available (100x faster)
                if (
                    hasattr(self, "_batch_elink_cache")
                    and pmid in self._batch_elink_cache
                ):
                    linked_datasets = self._batch_elink_cache[pmid]
                    logger.debug(f"Using batch E-Link cache for PMID {pmid}")
                else:
                    # Fallback to sequential E-Link (slower, but reliable)
                    linked_datasets = provider._find_linked_datasets(pmid)
                    logger.debug(f"Sequential E-Link for PMID {pmid} (cache miss)")
            result["linked_datasets"] = linked_datasets

            # Also try to get PMC ID for better full text access via E-Link
            try:
                with self._measure_step("ncbi_enrich:pmc_lookup"):
                    # Note: Don't use linkname parameter - it can miss some links
                    # Match pmc_provider.get_pmc_id approach for consistency
                    elink_url = provider.build_ncbi_url(
                        "elink",
                        {
                            "dbfrom": "pubmed",
                            "db": "pmc",
                            "id": pmid,
                            "retmode": "json",
                        },
                    )
                    content = provider._make_ncbi_request(
                        elink_url, f"get PMC ID for {pmid}"
                    )
                    text = content.decode("utf-8")
                    pmc_data = json.loads(text)

                    # Extract PMC ID from response
                    # Must iterate and check db["dbto"] == "pmc" (not assume linksetdbs[0])
                    linksets = pmc_data.get("linksets", [])
                    for linkset in linksets:
                        linksetdbs = linkset.get("linksetdbs", [])
                        for db in linksetdbs:
                            if db.get("dbto") == "pmc":
                                links = db.get("links", [])
                                if links:
                                    pmc_id = f"PMC{links[0]}"
                                    result["pmc_id"] = pmc_id
                                    logger.debug(f"Found PMC ID: {pmc_id}")
                                    break
                        if result.get("pmc_id"):
                            break
            except Exception as e:
                logger.debug(f"Could not get PMC ID: {e}")

            result["success"] = True

            # Log results
            total_linked = sum(len(v) for v in linked_datasets.values())
            logger.debug(
                f"NCBI E-Link enrichment complete: {total_linked} linked datasets found"
            )
            for db, ids in linked_datasets.items():
                if ids:
                    logger.debug(f"  {db}: {', '.join(ids[:5])}")

        except Exception as e:
            logger.error(f"NCBI E-Link enrichment failed: {e}")
            result["error"] = str(e)

        return result

    # Step definitions for progress callback (step_name -> (index, total_steps))
    PROCESSING_STEPS = {
        "resolve_identifiers": (1, 7),
        "ncbi_enrich": (2, 7),
        "metadata": (3, 7),
        "methods": (4, 7),
        "identifiers": (5, 7),
        "validate_provenance": (6, 7),  # P1/P3: section-based + E-Link validation
        "fetch_sra_metadata": (
            7,
            7,
        ),  # Moved to end to combine E-Link + text-extracted BioProjects
    }

    def _entry_file(self, metadata_dir: Path, entry_id: str, kind: str) -> Path:
        """The workspace file for one extraction result of a queue entry.

        The entry id becomes part of a file name: it must stay a single plain name
        inside ``metadata/`` (an id carrying a path separator is declined), and the
        file must not be in the managed figure folder. Raises before anything is
        written; a managed-folder refusal ends the entry with the fixed refused
        outcome.
        """
        from lobster.core.figures.export_guard import assert_export_allowed

        name = f"{entry_id}_{kind}.json"
        if Path(name).name != name or "\\" in name or "\x00" in name:
            raise ValueError("the entry id is not a plain file name")
        target = metadata_dir / name
        assert_export_allowed(self.data_manager.workspace_path, target)
        return target

    def _entry_refusal(self, entry_id: str) -> Optional[str]:
        """The fixed refusal for an entry whose files cannot be written, else None.

        Pure: no I/O beyond the guard's own lookups. An id that is not one plain
        name is refused; so is an entry whose metadata files, or the queue files its
        status update writes, would be in the managed figure folder.
        """
        if (
            not isinstance(entry_id, str)
            or entry_id in ("", ".", "..")
            or Path(entry_id).name != entry_id
            or "/" in entry_id
            or "\\" in entry_id
            or "\x00" in entry_id
        ):
            return ENTRY_ID_REFUSED
        workspace = self.data_manager.workspace_path
        metadata_dir = Path(workspace) / "metadata"
        targets = [metadata_dir / f"{entry_id}_{kind}.json" for kind in _ENTRY_KINDS]
        if export_refused(workspace, *targets) or publication_queue_refused(
            self.data_manager
        ):
            return MANAGED_EXPORT_MESSAGE
        return None

    @staticmethod
    def _refused_outcome(entry_id: str, message: str) -> "EntryProcessingOutcome":
        """The fixed refused outcome; logs one path-free warning."""
        code = "entry_id_not_plain" if message == ENTRY_ID_REFUSED else "managed_path"
        logger.warning("publication entry refused (reason=%s)", code)
        return EntryProcessingOutcome(
            entry_id=entry_id,
            final_status="failed",
            error=message,
            response_markdown=message,
        )

    def process_entry(
        self,
        entry_id: str,
        extraction_tasks: str = "resolve_identifiers,ncbi_enrich,metadata,methods,identifiers,validate_provenance,fetch_sra_metadata",
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> "EntryProcessingOutcome":
        """Process a single publication queue entry, returning structured outcome."""
        with self._provider_log_context():
            return self._process_entry_internal(
                entry_id=entry_id,
                extraction_tasks=extraction_tasks,
                progress_callback=progress_callback,
            )

    def _process_entry_internal(
        self,
        entry_id: str,
        extraction_tasks: str = "resolve_identifiers,ncbi_enrich,metadata,methods,identifiers,validate_provenance,fetch_sra_metadata",
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> "EntryProcessingOutcome":
        """
        Process a single publication queue entry.

        Args:
            entry_id: Publication queue entry identifier
            extraction_tasks: Comma-separated tasks to run
            progress_callback: Optional callback(step_name, current_step, total_steps)
                              Called after each major processing step for progress tracking.

        Returns:
            EntryProcessingOutcome with structured results and actual PublicationStatus.
        """
        import time as time_module

        entry_start_time = time_module.time()
        data_manager = self.data_manager

        def _report_progress(step_name: str):
            """Report progress if callback is provided."""
            if progress_callback and step_name in self.PROCESSING_STEPS:
                current, total = self.PROCESSING_STEPS[step_name]
                progress_callback(step_name, current, total)

        # Track step results for structured output
        step_results: Dict[str, bool] = {}

        try:
            try:
                entry = data_manager.publication_queue.get_entry(entry_id)
            except Exception as e:  # pragma: no cover - defensive
                return EntryProcessingOutcome(
                    entry_id=entry_id,
                    final_status="failed",
                    error=f"Entry not found: {str(e)}",
                    response_markdown=(
                        f"## Error: Publication Queue Entry Not Found\n\n"
                        f"Entry ID '{entry_id}' not found in publication queue.\n\n"
                        f"**Error**: {str(e)}"
                    ),
                )

            # An entry whose files cannot be written is refused before any task.
            refusal = self._entry_refusal(entry_id)
            if refusal is not None:
                return self._refused_outcome(entry_id, refusal)

            tasks = [task.strip().lower() for task in extraction_tasks.split(",")]
            if self._timing_enabled:
                self._latest_timings = {}

            # In-memory collection for all extracted identifiers (merged at end)
            all_extracted_identifiers = {}
            is_paywalled = False
            paywall_error = None

            response_parts = [
                f"## Processing Publication: {entry.title or entry.entry_id}",
                "",
                f"**Entry ID**: {entry_id}",
                "**Status**: EXTRACTING → Processing",
                "",
            ]

            extracted_data = {}
            identifiers_found = None
            content_result = None
            ncbi_enrichment_result = None
            identifier_resolution_result = None
            workspace_keys: List[str] = []

            # Identifier Resolution (runs FIRST - DOI → PMID before E-Link enrichment)
            # This enables E-Link for RIS files that only have DOIs (Crossref, publishers)
            if "resolve_identifiers" in tasks or "full_text" in tasks:
                _report_progress("resolve_identifiers")
                with self._measure_step("resolve_identifiers"):
                    try:
                        identifier_resolution_result = self._resolve_identifiers(entry)

                        if identifier_resolution_result["success"]:
                            response_parts.append("✓ Identifier resolution complete:")
                            response_parts.append(
                                f"  - DOI: {entry.doi} → PMID:{identifier_resolution_result['resolved_pmid']}"
                            )
                            if identifier_resolution_result["resolved_pmc"]:
                                response_parts.append(
                                    f"  - PMC ID: {identifier_resolution_result['resolved_pmc']}"
                                )
                            extracted_data["identifier_resolution"] = {
                                "pmid": identifier_resolution_result["resolved_pmid"],
                                "pmc": identifier_resolution_result["resolved_pmc"],
                            }
                        elif identifier_resolution_result["skipped"]:
                            response_parts.append(
                                f"⚠ Identifier resolution skipped: PMID already present ({identifier_resolution_result['resolved_pmid']})"
                            )
                        else:
                            error = identifier_resolution_result.get(
                                "error", "Unknown error"
                            )
                            response_parts.append(f"⚠ Identifier resolution: {error}")

                    except Exception as e:
                        response_parts.append(
                            f"✗ Identifier resolution failed: {str(e)}"
                        )

                response_parts.append("")

            # NCBI E-Link enrichment (runs after identifier resolution)
            # This is fast and reliable - uses official NCBI database links
            if "ncbi_enrich" in tasks or "full_text" in tasks:
                _report_progress("ncbi_enrich")
                with self._measure_step("ncbi_enrich"):
                    try:
                        ncbi_enrichment_result = self._enrich_from_ncbi(entry)

                        if ncbi_enrichment_result["success"]:
                            linked = ncbi_enrichment_result["linked_datasets"]
                            total_linked = sum(len(v) for v in linked.values())

                            response_parts.append("✓ NCBI E-Link enrichment complete:")
                            response_parts.append(
                                f"  - PMID: {ncbi_enrichment_result['pmid']}"
                            )

                            if ncbi_enrichment_result["pmc_id"]:
                                response_parts.append(
                                    f"  - PMC ID: {ncbi_enrichment_result['pmc_id']}"
                                )
                                # Update entry with PMC ID for better full text access
                                if not entry.pmc_id:
                                    entry.pmc_id = ncbi_enrichment_result["pmc_id"]

                            if total_linked > 0:
                                response_parts.append(
                                    f"  - Linked datasets: {total_linked}"
                                )
                                for db, ids in linked.items():
                                    if ids:
                                        response_parts.append(
                                            f"    - {db}: {', '.join(ids[:5])}"
                                        )
                                        if len(ids) > 5:
                                            response_parts.append(
                                                f"      (+{len(ids) - 5} more)"
                                            )

                                # Merge NCBI-linked datasets with existing identifiers
                                # Convert to lowercase keys to match existing schema
                                ncbi_identifiers = {
                                    "geo": linked.get("GEO", []),
                                    "sra": linked.get("SRA", []),
                                    "bioproject": linked.get("BioProject", []),
                                    "biosample": linked.get("BioSample", []),
                                }

                                # FIX: Collect in-memory instead of writing to disk
                                # Will be merged and written once at the end
                                for key, values in ncbi_identifiers.items():
                                    if values:
                                        if key in all_extracted_identifiers:
                                            all_extracted_identifiers[key].extend(
                                                values
                                            )
                                        else:
                                            all_extracted_identifiers[key] = list(
                                                values
                                            )
                                extracted_data["ncbi_enrichment"] = ncbi_identifiers
                            else:
                                response_parts.append(
                                    "  - No linked datasets found in NCBI"
                                )
                        else:
                            error = ncbi_enrichment_result.get("error", "Unknown error")
                            response_parts.append(
                                f"⚠ NCBI E-Link enrichment skipped: {error}"
                            )

                    except Exception as e:
                        response_parts.append(
                            f"✗ NCBI E-Link enrichment failed: {str(e)}"
                        )

                response_parts.append("")

            # Fetch once before claiming any extraction. A determined paywall is
            # an access outcome; an HTTP/parser failure must leave the queue alone.
            content_tasks = {"metadata", "methods", "identifiers", "full_text"}
            if content_tasks.intersection(tasks):
                source = self._get_best_source_for_extraction(entry)
                if source:
                    options = {"known_pmc_id": entry.pmc_id}
                    if "metadata" in tasks or "full_text" in tasks:
                        options.update(
                            prefer_webpage=True,
                            keywords=["abstract", "introduction", "methods"],
                            max_paragraphs=100,
                        )
                        fetch_step = "metadata:get_content"
                    elif "methods" in tasks:
                        fetch_step = "methods:get_content"
                    else:
                        fetch_step = "identifiers:get_content"
                    try:
                        with self._measure_step(fetch_step):
                            content_result = self.content_service.get_full_content(
                                source=source, **options
                            )
                    except Exception as e:
                        raise ToolFailure.from_exception(
                            e, what="publication content fetch did not finish"
                        ) from e
                    error = (
                        content_result.get("error")
                        if isinstance(content_result, dict)
                        else None
                    )
                    if error and "paywalled" in str(error).lower():
                        is_paywalled = True
                        paywall_error = str(error)
                        response_parts.extend(
                            [
                                f"⚠ Publication is paywalled: {error}",
                                "User can manually add content later.",
                            ]
                        )
                    elif (
                        not isinstance(content_result, dict)
                        or error
                        or not content_result.get("content")
                    ):
                        raise ToolFailure(
                            "publication content fetch did not finish",
                            str(error or "No publication text returned"),
                        )

            # Metadata extraction
            if ("metadata" in tasks or "full_text" in tasks) and not is_paywalled:
                _report_progress("metadata")
                with self._measure_step("metadata"):
                    try:
                        # Use priority-based URL selection (fulltext > pdf > metadata > pubmed > doi)
                        source = self._get_best_source_for_extraction(entry)
                        if source:
                            content = content_result["content"]
                            extracted_data["metadata_extracted"] = True
                            response_parts.append("✓ Metadata extracted successfully")
                        else:
                            response_parts.append(
                                "⚠ No identifier or URL available for metadata extraction"
                            )
                    except ToolFailure:
                        raise
                    except Exception as e:
                        raise ToolFailure.from_exception(
                            e, what="publication metadata fetch did not finish"
                        ) from e

            # Methods extraction
            if ("methods" in tasks or "full_text" in tasks) and not is_paywalled:
                _report_progress("methods")
                with self._measure_step("methods"):
                    try:
                        # Use priority-based URL selection (fulltext > pdf > metadata > pubmed > doi)
                        source = self._get_best_source_for_extraction(entry)
                        if source:
                            with self._measure_step("methods:extract"):
                                methods_dict = self.content_service.extract_methods(
                                    content_result
                                )
                            if methods_dict.get("error"):
                                raise ToolFailure(
                                    "publication methods extraction did not finish",
                                    str(methods_dict["error"]),
                                )
                            methods_content = methods_dict.get("methods_text", "")
                            if methods_content:
                                extracted_data["methods_extracted"] = True
                                response_parts.append(
                                    "✓ Methods section extracted successfully"
                                )
                            else:
                                response_parts.append(
                                    "⚠ Methods section not found in content"
                                )
                        else:
                            response_parts.append(
                                "⚠ No identifier or URL available for methods extraction"
                            )
                    except ToolFailure:
                        raise
                    except Exception as e:
                        raise ToolFailure.from_exception(
                            e, what="publication methods fetch did not finish"
                        ) from e

            # Identifier extraction
            if ("identifiers" in tasks or "full_text" in tasks) and not is_paywalled:
                _report_progress("identifiers")
                with self._measure_step("identifiers"):
                    try:
                        # Initialize full_content to prevent UnboundLocalError if source is None
                        full_content = ""

                        # Use priority-based URL selection (fulltext > pdf > metadata > pubmed > doi)
                        source = self._get_best_source_for_extraction(entry)
                        if source:
                            full_content = content_result["content"]
                            extracted_data["identifiers_extracted"] = True

                            import re

                            with self._measure_step("identifiers:regex"):
                                # Expanded identifier patterns based on manual inspection
                                # Categories:
                                # 1. NCBI databases (GEO, SRA, BioProject, BioSample)
                                # 2. European databases (ENA/EBI, ArrayExpress, EGA)
                                # 3. Japanese database (DDBJ)
                                # 4. Chinese database (CNGB/NGDC)
                                # 5. Controlled access (dbGaP)
                                # 6. General repositories (Zenodo, Figshare)
                                identifiers_found = {
                                    # GEO: Gene Expression Omnibus (NCBI)
                                    "geo": re.findall(
                                        r"GSE\d{4,}|GDS\d{4,}", full_content
                                    ),
                                    # SRA: Sequence Read Archive (NCBI + ENA + DDBJ)
                                    # S=NCBI SRA, E=ENA, D=DDBJ
                                    "sra": re.findall(
                                        r"[SED]RP\d{6,}|[SED]RX\d{6,}|[SED]RR\d{6,}",
                                        full_content,
                                    ),
                                    # BioProject: NCBI, EBI, DDBJ, CNGB
                                    # PRJNA=NCBI, PRJEB=EBI, PRJDA/PRJDB=DDBJ, PRJCA=CNGB
                                    "bioproject": re.findall(
                                        r"PRJ[A-Z]{2}\d+", full_content
                                    ),
                                    # BioSample: NCBI (SAMN), EBI (SAME), DDBJ (SAMD)
                                    "biosample": re.findall(
                                        r"SAM[A-Z]+\d+", full_content
                                    ),
                                    # ArrayExpress (EBI) - microarray/RNA-seq
                                    "arrayexpress": re.findall(
                                        r"E-[A-Z]+-\d+", full_content
                                    ),
                                    # CNGB/NGDC: Chinese National GeneBank Database
                                    # CRA=raw reads, CNP=project, CRX=experiment, CRR=run
                                    "cngb": re.findall(
                                        r"CRA\d{6,}|CNP\d{7,}|CRX\d{6,}|CRR\d{6,}",
                                        full_content,
                                    ),
                                    # EGA: European Genome-phenome Archive (controlled access)
                                    # Patterns: EGAS=Study, EGAD=Dataset, EGAN=Sample, EGAF=File, EGAR=Run
                                    "ega": re.findall(
                                        r"EGA[SDNFAR]\d{11}", full_content
                                    ),
                                    # dbGaP: Database of Genotypes and Phenotypes (controlled)
                                    "dbgap": re.findall(
                                        r"phs\d{6}", full_content, re.I
                                    ),
                                    # Zenodo: General-purpose repository
                                    "zenodo": re.findall(
                                        r"10\.5281/zenodo\.\d+", full_content
                                    ),
                                    # Figshare: General-purpose repository
                                    "figshare": re.findall(
                                        r"10\.6084/m9\.figshare\.\d+", full_content
                                    ),
                                }

                            for key in identifiers_found:
                                identifiers_found[key] = list(
                                    set(identifiers_found[key])
                                )

                            # FIX: Collect identifiers in-memory, merge with NCBI identifiers
                            # Will be written once at the end
                            for key, values in identifiers_found.items():
                                if values:
                                    if key in all_extracted_identifiers:
                                        # Merge and deduplicate
                                        all_extracted_identifiers[key] = list(
                                            set(all_extracted_identifiers[key] + values)
                                        )
                                    else:
                                        all_extracted_identifiers[key] = list(values)

                            extracted_data["identifiers"] = identifiers_found

                            total_ids = sum(len(v) for v in identifiers_found.values())
                            if total_ids > 0:
                                response_parts.append(
                                    f"✓ Found {total_ids} dataset identifiers:"
                                )
                                for id_type, id_list in identifiers_found.items():
                                    if id_list:
                                        response_parts.append(
                                            f"  - {id_type.upper()}: {', '.join(id_list[:5])}"
                                        )
                                        if len(id_list) > 5:
                                            response_parts.append(
                                                f"    (+{len(id_list) - 5} more)"
                                            )
                            else:
                                response_parts.append(
                                    "⚠ No dataset identifiers found in publication"
                                )
                        else:
                            response_parts.append(
                                "⚠ No identifier or URL available for identifier extraction"
                            )
                    except ToolFailure:
                        raise
                    except Exception as e:
                        raise ToolFailure.from_exception(
                            e, what="publication identifier extraction did not finish"
                        ) from e

            # Provenance validation (runs AFTER identifier extraction)
            # Uses 2-layer validation:
            # 1. Section-based: Data Availability → primary, Methods/Body → uncertain
            # 2. E-Link validation: For non-DA BioProjects, check NCBI linkage
            if "validate_provenance" in tasks or "full_text" in tasks:
                _report_progress("validate_provenance")
                with self._measure_step("validate_provenance"):
                    try:
                        # Get PMC full text content including Data Availability section
                        data_availability_text = ""
                        if content_result and content_result.get(
                            "data_availability_section"
                        ):
                            data_availability_text = content_result.get(
                                "data_availability_section", ""
                            )

                        # Get PMID for E-Link validation
                        source_pmid = entry.pmid or (
                            entry.extracted_identifiers.get("pmid")
                            if entry.extracted_identifiers
                            else None
                        )

                        if full_content:
                            # Run provenance validation
                            provenance_results = (
                                self.provenance_service.extract_and_validate(
                                    full_text=full_content,
                                    data_availability_text=data_availability_text,
                                    source_pmid=source_pmid,
                                    validate_elink=bool(
                                        source_pmid
                                    ),  # Only validate if PMID available
                                )
                            )

                            if provenance_results:
                                # Store provenance metadata
                                extracted_data["identifier_provenance"] = (
                                    self.provenance_service.to_dict_list(
                                        provenance_results
                                    )
                                )

                                # Separate by provenance type for reporting
                                primary_ids = [
                                    r
                                    for r in provenance_results
                                    if r.provenance == "primary"
                                ]
                                referenced_ids = [
                                    r
                                    for r in provenance_results
                                    if r.provenance == "referenced"
                                ]
                                controlled_ids = [
                                    r
                                    for r in provenance_results
                                    if r.access_type == "controlled"
                                ]
                                downloadable_ids = [
                                    r for r in provenance_results if r.is_downloadable
                                ]

                                # Report results
                                response_parts.append(
                                    f"✓ Provenance validation: {len(provenance_results)} identifiers analyzed"
                                )
                                if primary_ids:
                                    response_parts.append(
                                        f"  - Primary (study's own data): {len(primary_ids)}"
                                    )
                                if referenced_ids:
                                    response_parts.append(
                                        f"  - Referenced (from other studies): {len(referenced_ids)}"
                                    )
                                if downloadable_ids:
                                    response_parts.append(
                                        f"  - Auto-downloadable: {len(downloadable_ids)}"
                                    )

                                # Controlled access notification
                                if controlled_ids:
                                    controlled_accs = ", ".join(
                                        r.accession for r in controlled_ids[:3]
                                    )
                                    more_text = (
                                        f" (+{len(controlled_ids) - 3} more)"
                                        if len(controlled_ids) > 3
                                        else ""
                                    )
                                    response_parts.append(
                                        f"  ⚠ Controlled-access: {controlled_accs}{more_text} (DAC application required)"
                                    )

                                # Referenced identifiers notification
                                if referenced_ids:
                                    ref_accs = ", ".join(
                                        r.accession for r in referenced_ids[:3]
                                    )
                                    more_text = (
                                        f" (+{len(referenced_ids) - 3} more)"
                                        if len(referenced_ids) > 3
                                        else ""
                                    )
                                    response_parts.append(
                                        f"  ℹ Excluded from download: {ref_accs}{more_text} (from referenced studies)"
                                    )
                            else:
                                response_parts.append(
                                    "⚠ No identifiers found for provenance validation"
                                )
                        else:
                            response_parts.append(
                                "⚠ No content available for provenance validation"
                            )
                    except Exception as e:  # pragma: no cover - provider errors
                        logger.warning(f"Provenance validation failed: {e}")
                        response_parts.append(
                            f"⚠ Provenance validation skipped: {str(e)}"
                        )

            # SRA metadata fetching (runs AFTER identifier extraction to combine all BioProject sources)
            # Fetches detailed sample metadata for BioProject IDs from BOTH:
            # 1. NCBI E-Link (official database links)
            # 2. Text extraction (regex from publication content)
            # Note: E-Link returns internal SRA link IDs (SRA12345678) which pysradb cannot use
            # Instead, we use BioProject IDs (PRJNA*) which pysradb can resolve to samples
            if "fetch_sra_metadata" in tasks or "full_text" in tasks:
                _report_progress("fetch_sra_metadata")
                with self._measure_step("fetch_sra_metadata"):
                    try:
                        # Combine BioProject IDs from BOTH sources
                        ncbi_bioprojects = extracted_data.get(
                            "ncbi_enrichment", {}
                        ).get("bioproject", [])
                        text_bioprojects = (
                            identifiers_found.get("bioproject", [])
                            if identifiers_found
                            else []
                        )

                        # Deduplicate and combine (use list to preserve order for logging)
                        all_bioprojects = list(
                            set(ncbi_bioprojects) | set(text_bioprojects)
                        )

                        # Track sources for logging
                        ncbi_count = len(ncbi_bioprojects)
                        text_count = len(text_bioprojects)
                        unique_count = len(all_bioprojects)

                        if all_bioprojects:
                            response_parts.append(
                                f"✓ Fetching SRA metadata for {unique_count} BioProject(s) "
                                f"(E-Link: {ncbi_count}, text: {text_count}):"
                            )

                            sra_fetch_success = 0
                            sra_fetch_failed = 0
                            sra_workspace_keys = []  # Track SRA workspace keys for handoff

                            for bioproject_id in all_bioprojects:
                                try:
                                    # Get SRAweb instance from provider
                                    sraweb = self.sra_provider._get_sraweb()

                                    # Fetch metadata using pysradb with BioProject ID
                                    df = sraweb.sra_metadata(
                                        bioproject_id, detailed=True
                                    )

                                    if df is not None and not df.empty:
                                        # Convert DataFrame to dict for storage
                                        metadata_dict = df.to_dict(orient="records")

                                        # Create MetadataContent for workspace storage
                                        metadata_content = MetadataContent(
                                            identifier=f"sra_{bioproject_id}_samples",
                                            content_type="sra_samples",
                                            description=f"SRA sample metadata for BioProject {bioproject_id}",
                                            data={
                                                "samples": metadata_dict,
                                                "sample_count": len(df),
                                            },
                                            related_datasets=[bioproject_id],
                                            source="SRAProvider",
                                            cached_at=datetime.now().isoformat(),
                                        )

                                        # Write to workspace
                                        workspace_path = (
                                            self.workspace_service.write_content(
                                                metadata_content, ContentType.METADATA
                                            )
                                        )

                                        # Track workspace key for handoff
                                        sra_workspace_keys.append(
                                            f"sra_{bioproject_id}_samples"
                                        )

                                        sra_fetch_success += 1
                                        response_parts.append(
                                            f"  - {bioproject_id}: {len(df)} sample(s) → {workspace_path}"
                                        )

                                        logger.debug(
                                            f"Fetched {len(df)} samples for BioProject {bioproject_id}"
                                        )
                                    else:
                                        response_parts.append(
                                            f"  - {bioproject_id}: No metadata found (may be restricted or invalid)"
                                        )
                                        sra_fetch_failed += 1

                                except ManagedPathError:
                                    raise  # refused, never warn-and-continue
                                except Exception as e:
                                    logger.warning(
                                        f"Failed to fetch SRA metadata for {bioproject_id}: {e}"
                                    )
                                    response_parts.append(
                                        f"  - {bioproject_id}: ✗ Failed ({str(e)})"
                                    )
                                    sra_fetch_failed += 1

                            # Summary
                            if sra_fetch_success > 0:
                                response_parts.append(
                                    f"✓ SRA metadata fetch complete: {sra_fetch_success} succeeded, {sra_fetch_failed} failed"
                                )
                            else:
                                response_parts.append(
                                    f"⚠ SRA metadata fetch: All {sra_fetch_failed} ID(s) failed"
                                )

                            # Extend workspace_keys with SRA workspace keys for handoff
                            if sra_workspace_keys:
                                workspace_keys.extend(sra_workspace_keys)

                        else:
                            response_parts.append(
                                "⚠ SRA metadata fetch skipped: No BioProject IDs found (E-Link or text extraction)"
                            )

                    except ManagedPathError:
                        raise  # refused, never warn-and-continue
                    except Exception as e:
                        response_parts.append(f"✗ SRA metadata fetch failed: {str(e)}")
                        logger.error(f"SRA metadata fetch error: {e}")

                response_parts.append("")

            # Persist extracted data to workspace
            try:
                metadata_dir = data_manager.workspace_path / "metadata"
                metadata_dir.mkdir(parents=True, exist_ok=True)

                if extracted_data.get("metadata_extracted") and content_result:
                    metadata_file = self._entry_file(metadata_dir, entry_id, "metadata")
                    metadata_content = {
                        "content": content_result.get("content", ""),
                        "summary": content_result.get("summary"),
                        "source": entry.pmid or entry.doi or entry.pmc_id,
                        "authors": entry.authors,
                        "year": entry.year,
                        "journal": entry.journal,
                        "extracted_at": datetime.now().isoformat(),
                        "extraction_type": "metadata",
                    }
                    metadata_file.write_text(json.dumps(metadata_content, indent=2))
                    workspace_keys.append(f"{entry_id}_metadata.json")
                    logger.debug("Saved metadata to %s", metadata_file)

                if (
                    extracted_data.get("methods_extracted")
                    and "methods_content" in locals()
                ):
                    methods_file = self._entry_file(metadata_dir, entry_id, "methods")
                    methods_data = {
                        "methods_text": methods_content,
                        "methods_dict": (
                            methods_dict if "methods_dict" in locals() else {}
                        ),
                        "source": entry.pmid or entry.doi or entry.pmc_id,
                        "extracted_at": datetime.now().isoformat(),
                        "extraction_type": "methods",
                    }
                    methods_file.write_text(json.dumps(methods_data, indent=2))
                    workspace_keys.append(f"{entry_id}_methods.json")
                    logger.debug("Saved methods to %s", methods_file)

                if extracted_data.get("identifiers_extracted") and identifiers_found:
                    identifiers_file = self._entry_file(
                        metadata_dir, entry_id, "identifiers"
                    )
                    identifiers_data = {
                        "identifiers": identifiers_found,
                        "source": entry.pmid or entry.doi or entry.pmc_id,
                        "full_content_length": (
                            len(full_content) if "full_content" in locals() else 0
                        ),
                        "extracted_at": datetime.now().isoformat(),
                        "extraction_type": "identifiers",
                    }
                    identifiers_file.write_text(json.dumps(identifiers_data, indent=2))
                    workspace_keys.append(f"{entry_id}_identifiers.json")
                    logger.debug("Saved identifiers to %s", identifiers_file)

                if workspace_keys:
                    response_parts.append(
                        f"✓ Saved {len(workspace_keys)} files to workspace/metadata/"
                    )

            except ManagedPathError:
                raise  # refused, never warn-and-continue
            except Exception as e:  # pragma: no cover - workspace errors
                logger.error("Failed to save extracted data to workspace: %s", e)
                response_parts.append(
                    f"⚠ Warning: Workspace persistence failed: {str(e)}"
                )

            # Aggregate all dataset IDs for easy access
            all_dataset_ids = []
            for db_type in [
                "geo",
                "sra",
                "bioproject",
                "biosample",
                "arrayexpress",
                "cngb",
            ]:
                if db_type in all_extracted_identifiers:
                    all_dataset_ids.extend(all_extracted_identifiers[db_type])
            all_dataset_ids = list(set(all_dataset_ids))  # Deduplicate

            # Determine if entry is ready for metadata assistant handoff
            # Conditions: has identifiers AND has datasets AND has SRA SAMPLE metadata (filterable)
            # Note: metadata_assistant requires sra_*_samples files for filtering, not just identifiers
            has_sra_samples = any(
                key.startswith("sra_") and key.endswith("_samples")
                for key in workspace_keys
            )
            is_ready_for_handoff = (
                bool(all_extracted_identifiers)  # Has extracted identifiers
                and bool(all_dataset_ids)  # Has dataset IDs
                and has_sra_samples  # Has filterable SRA sample metadata
            )

            # FIX: Determine final status including paywall and handoff readiness
            # CRITICAL INVARIANT: research_agent NEVER sets COMPLETED status
            # COMPLETED is ONLY set by metadata_assistant after harmonization
            if is_paywalled:
                final_status = PublicationStatus.PAYWALLED.value
                handoff_status = None  # Don't set handoff for paywalled
                logger.debug(
                    f"Entry {entry_id}: Setting status=PAYWALLED (paywall detected)"
                )
            elif is_ready_for_handoff:
                # Has identifiers AND datasets AND SRA sample metadata
                final_status = PublicationStatus.HANDOFF_READY.value
                from lobster.core.schemas.publication_queue import HandoffStatus

                handoff_status = HandoffStatus.READY_FOR_METADATA
                logger.debug(
                    f"Entry {entry_id}: Setting status=HANDOFF_READY "
                    f"(identifiers={len(all_extracted_identifiers)}, "
                    f"datasets={len(all_dataset_ids)}, sra_samples={has_sra_samples})"
                )
            elif extracted_data:
                # Has extracted data but NOT ready for handoff
                # (missing identifiers OR missing SRA sample metadata)
                # Use METADATA_ENRICHED (intermediate) - NOT COMPLETED (terminal)
                # COMPLETED is reserved for after metadata_assistant finishes harmonization
                final_status = PublicationStatus.METADATA_ENRICHED.value
                handoff_status = None
                logger.debug(
                    f"Entry {entry_id}: Setting status=METADATA_ENRICHED "
                    f"(extracted_data keys={list(extracted_data.keys())}, "
                    f"workspace_files={len(workspace_keys)}, "
                    f"identifiers_empty={not all_extracted_identifiers}, "
                    f"datasets_empty={not all_dataset_ids})"
                )
            else:
                # No extraction succeeded - mark as failed
                final_status = PublicationStatus.FAILED.value
                handoff_status = None
                logger.warning(
                    f"Entry {entry_id}: Setting status=FAILED "
                    f"(no data extracted, workspace_files={len(workspace_keys)})"
                )

            # DEFENSIVE CHECK: research_agent should NEVER set COMPLETED
            # This guard catches bugs where status_override or logic errors set completed
            if final_status == PublicationStatus.COMPLETED.value:
                logger.warning(
                    f"Invalid status transition: research_agent attempted to set COMPLETED for {entry_id}. "
                    f"Auto-correcting to METADATA_ENRICHED (research_agent must not finalize entries)"
                )
                # Force correction to METADATA_ENRICHED
                final_status = PublicationStatus.METADATA_ENRICHED.value

            # FIX: SINGLE update_status call with ALL collected data
            # This replaces 4 intermediate calls that caused O(n²) file rewrites
            # Phase B1: Persist PMC ID and PMID discovered during enrichment for reuse
            _assert_publication_queue_writable(data_manager)  # at the write
            data_manager.publication_queue.update_status(
                entry_id=entry_id,
                status=final_status,
                processed_by="research_agent",
                workspace_metadata_keys=workspace_keys if workspace_keys else None,
                extracted_identifiers=(
                    all_extracted_identifiers if all_extracted_identifiers else None
                ),
                dataset_ids=all_dataset_ids if all_dataset_ids else None,
                handoff_status=handoff_status,
                error=paywall_error,
                pmc_id=entry.pmc_id,  # Persist PMC ID for content access optimization
                pmid=entry.pmid,  # Persist PMID for publication tracking
            )

            response_parts.extend(
                [
                    "",
                    f"**Final Status**: {final_status.upper()}",
                    "",
                    "**Next Steps**:",
                    "- View extracted content: get_content_from_workspace("
                    + f"identifier='{entry_id}', workspace='publication_queue')",
                    "- Process more entries: process_publication_entry('next_entry_id')",
                ]
            )

            elapsed = time_module.time() - entry_start_time
            return EntryProcessingOutcome(
                entry_id=entry_id,
                final_status=final_status,
                title=entry.title,
                extracted_identifiers=all_extracted_identifiers,
                dataset_ids=all_dataset_ids,
                workspace_keys=workspace_keys,
                step_results=step_results,
                error=paywall_error,
                is_paywalled=is_paywalled,
                elapsed_seconds=elapsed,
                step_timings=dict(self._latest_timings) if self._timing_enabled else {},
                response_markdown="\n".join(response_parts),
            )

        except ManagedPathError:
            # A late refusal: no status update, no tool log, the fixed outcome.
            return self._refused_outcome(entry_id, MANAGED_EXPORT_MESSAGE)
        except ToolFailure:
            raise
        except Exception as e:  # pragma: no cover - outer safety net
            logger.error("Failed to process publication entry %s: %s", entry_id, e)
            return EntryProcessingOutcome(
                entry_id=entry_id,
                final_status="failed",
                error=str(e),
                response_markdown=(
                    f"## Error Processing Publication Entry\n\n"
                    f"Entry ID: {entry_id}\n\n"
                    f"**Error**: {str(e)}"
                ),
            )

    def process_queue_entries(
        self,
        status_filter: str = "pending",
        max_entries: Optional[int] = None,
        extraction_tasks: str = "resolve_identifiers,ncbi_enrich,metadata,methods,identifiers,validate_provenance,fetch_sra_metadata",
        *,
        entry_records: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Process multiple publication queue entries in sequence.

        ``entry_records``, when given, receives each processed entry's outcome
        (see ``batch_entry_record``) for the calling tool's single batch record.
        """

        queue = getattr(self.data_manager, "publication_queue", None)
        if queue is None:
            return "Error: Publication queue is not initialized in DataManagerV2."

        status_enum = None
        if status_filter:
            try:
                status_enum = PublicationStatus(status_filter.lower())
            except ValueError:
                return "Error: Invalid status filter '" + status_filter + "'."

        entries = queue.list_entries(status=status_enum)
        if not entries:
            scope = status_filter or "any"
            return f"No publication queue entries found with status '{scope}'."

        entries = sorted(entries, key=lambda e: e.created_at)
        if max_entries:
            entries = entries[: max(0, max_entries)]

        summary = [
            "## Publication Queue Processing",
            "",
            f"**Status Filter**: {status_filter or 'any'}",
            f"**Entries Selected**: {len(entries)}",
            f"**Extraction Tasks**: {extraction_tasks}",
            "",
        ]

        status_counts: Dict[str, int] = {}
        fetch_failures = []
        for idx, entry in enumerate(entries, start=1):
            refusal = self._entry_refusal(entry.entry_id)
            if refusal is not None:
                summary.append(f"### Entry {idx}: {REFUSED_ENTRY_LABEL}")
                summary.append(f"- Entry ID: {REFUSED_ENTRY_LABEL}")
            else:
                summary.append(f"### Entry {idx}: {entry.title or entry.entry_id}")
                summary.append(f"- Entry ID: {entry.entry_id}")
            summary.append(f"- Current Status: {entry.status}")
            try:
                outcome = self.process_entry(
                    entry.entry_id, extraction_tasks=extraction_tasks
                )
            except ToolFailure as e:
                if refusal is None:
                    label, text = entry.entry_id, str(e)
                else:  # the failure text may echo the refused id: fixed text only
                    label, text = REFUSED_ENTRY_LABEL, refusal
                fetch_failures.append(f"{label}: {text}")
                status_counts["error"] = status_counts.get("error", 0) + 1
                summary.extend([text, ""])
                if entry_records is not None:
                    entry_records.append(
                        batch_entry_record(
                            entry.entry_id, "error", {}, refusal is not None
                        )
                    )
                continue
            if entry_records is not None:
                entry_records.append(
                    batch_entry_record(
                        entry.entry_id,
                        outcome.final_status,
                        outcome.extracted_identifiers,
                        entry_refused(outcome),
                    )
                )
            summary.append(outcome.response_markdown)
            summary.append("")
            # Track status counts
            status_counts[outcome.final_status] = (
                status_counts.get(outcome.final_status, 0) + 1
            )

        if fetch_failures and len(fetch_failures) == len(entries):
            raise ToolFailure(
                "publication queue processing did not finish", "; ".join(fetch_failures)
            )
        # Compact summary at end
        status_str = ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items()))
        summary.append(f"Processed {len(entries)} entries. Status: [{status_str}]")
        return "\n".join(summary)

    # =========================================================================
    # PARALLEL PROCESSING (Phase D optimization)
    # =========================================================================

    def process_entries_parallel(
        self,
        entry_ids: List[str],
        extraction_tasks: str = "all",
        max_workers: int = 8,
        show_progress: bool = True,
        debug: bool = False,
    ) -> "ParallelProcessingResult":
        """
        Process multiple publication entries in parallel with Rich progress display.

        This method processes entries concurrently using a ThreadPoolExecutor while
        respecting NCBI rate limits through a shared rate limiter. All workers reuse
        the same PubMedProvider/ContentAccessService instances to ensure coordinated
        rate limiting.

        When show_progress=True, displays stacked Rich progress bars:
        - One bar per worker showing current entry
        - Overall progress bar at bottom

        **Thread Safety Guarantees:**
        - Rate limiter: Redis-based, coordinates across threads via shared keys
        - PublicationQueue: File-locked, atomic writes per operation
        - Per-entry state: Local to each worker (no shared mutable state)
        - Providers: Thread-safe (stateless request/response pattern)

        **Rate Limiting Behavior:**
        - Workers share the same NCBIRateLimiter instance
        - Redis keys coordinate across all threads: `ratelimit:{api}:{user}`
        - If a worker hits the limit, it blocks (backpressure) while others continue
        - Without Redis: Falls back to in-memory limiting (less coordinated)

        Args:
            entry_ids: List of entry IDs to process
            extraction_tasks: Tasks to run ("all", "metadata", "methods", "identifiers")
            max_workers: Maximum concurrent workers (default: 8, safe with Redis coordination)
                        Higher values risk rate limit floods on slow networks
            show_progress: Show Rich progress bars during processing (default: True)
            debug: Show ERROR-level logs during progress (default: False, suppresses all logs)

        Returns:
            ParallelProcessingResult with per-entry results and aggregate statistics

        Example:
            >>> service = PublicationProcessingService(data_manager)
            >>> entry_ids = ["pub_123", "pub_456", "pub_789"]
            >>> result = service.process_entries_parallel(
            ...     entry_ids,
            ...     max_workers=2,
            ...     show_progress=True,
            ... )
            >>> print(f"Processed {result.total_entries} entries in {result.total_time:.1f}s")
            >>> print(f"Effective throughput: {result.entries_per_minute:.1f} entries/min")

        Notes:
            - Redis coordinates rate limits across workers (safe to use 8+ workers)
            - Monitor for "Rate limit wait timeout" logs; reduce workers if they spike
            - Each worker holds provider contexts; monitor memory with many entries
            - Uses graceful shutdown; Ctrl+C will complete in-flight work then exit
        """
        if not entry_ids:
            return ParallelProcessingResult(
                entry_results=[],
                total_entries=0,
                successful=0,
                failed=0,
                total_time=0.0,
                entries_per_minute=0.0,
            )

        # Entries whose files cannot be written are refused before any preparation.
        refused = {
            entry_id: refusal
            for entry_id in entry_ids
            if (refusal := self._entry_refusal(entry_id)) is not None
        }

        # Bound concurrency (Redis coordinates rate limits across workers)
        effective_workers = min(max_workers, len(entry_ids))
        logger.debug(
            f"Starting parallel processing: {len(entry_ids)} entries, "
            f"{effective_workers} workers (Redis-coordinated rate limiting)"
        )

        # Pre-fetch batch E-Link results (100x speedup: 1 API call vs N calls)
        batch_elink_cache = {}
        if "ncbi_enrich" in extraction_tasks:
            pmids_to_batch = []
            entry_pmid_map = {}  # entry_id → pmid

            for entry_id in entry_ids:
                if entry_id in refused:
                    continue
                try:
                    entry = self.data_manager.publication_queue.get_entry(entry_id)
                    if entry and entry.pmid:
                        pmids_to_batch.append(entry.pmid)
                        entry_pmid_map[entry_id] = entry.pmid
                except Exception as e:
                    logger.debug(
                        f"Could not get entry {entry_id} for batch E-Link: {e}"
                    )
                    continue

            if pmids_to_batch:
                logger.debug(
                    f"Pre-fetching batch E-Link results for {len(pmids_to_batch)} PMIDs "
                    f"(100x speedup vs sequential)"
                )
                try:
                    batch_elink_cache = (
                        self.pubmed_provider._find_linked_datasets_batch(pmids_to_batch)
                    )
                    logger.debug(
                        f"Batch E-Link cache ready: {len(batch_elink_cache)} PMIDs cached"
                    )
                except Exception as e:
                    logger.warning(
                        f"Batch E-Link pre-fetch failed: {e}, falling back to sequential"
                    )
                    batch_elink_cache = {}

        # Store cache in service for workers to access
        self._batch_elink_cache = batch_elink_cache

        # Use work-stealing queue pattern with Rich progress UI
        if show_progress:
            return self._process_parallel_with_progress(
                entry_ids=entry_ids,
                extraction_tasks=extraction_tasks,
                effective_workers=effective_workers,
                debug=debug,
                refused=refused,
            )
        else:
            return self._process_parallel_simple(
                entry_ids=entry_ids,
                extraction_tasks=extraction_tasks,
                effective_workers=effective_workers,
                refused=refused,
            )

    def _process_parallel_simple(
        self,
        entry_ids: List[str],
        extraction_tasks: str,
        effective_workers: int,
        refused: Optional[Dict[str, str]] = None,
    ) -> "ParallelProcessingResult":
        """Process entries in parallel without progress UI (for programmatic use)."""
        results: List[EntryProcessingResult] = []
        results_lock = threading.Lock()
        start_time = time.time()
        refused = refused or {}

        def process_single_entry(entry_id: str) -> EntryProcessingResult:
            if entry_id in refused:
                return EntryProcessingResult.from_outcome(
                    self._refused_outcome(entry_id, refused[entry_id])
                )
            try:
                outcome = self.process_entry(
                    entry_id=entry_id,
                    extraction_tasks=extraction_tasks,
                )
                return EntryProcessingResult.from_outcome(outcome)
            except Exception as e:
                logger.error(f"Error processing {entry_id}: {e}")
                return EntryProcessingResult(
                    entry_id=entry_id,
                    status="error",
                    response=f"Error: {str(e)}",
                    elapsed_seconds=0.0,
                    timings={},
                )

        executor = ThreadPoolExecutor(max_workers=effective_workers)
        try:
            future_to_entry = {
                executor.submit(process_single_entry, entry_id): entry_id
                for entry_id in entry_ids
            }
            for future in as_completed(future_to_entry):
                entry_id = future_to_entry[future]
                try:
                    result = future.result()
                    with results_lock:
                        results.append(result)
                except Exception as e:
                    logger.error(f"Future failed for {entry_id}: {e}")
                    with results_lock:
                        results.append(
                            EntryProcessingResult(
                                entry_id=entry_id,
                                status="error",
                                response=f"Execution error: {str(e)}",
                                elapsed_seconds=0.0,
                                timings={},
                            )
                        )
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

        return self._parallel_result(results, start_time)

    def _provider_log_context(self):
        if self._suppress_provider_logs:
            return _suppress_logs(logging.WARNING)
        return nullcontext()

    @staticmethod
    def _parallel_result(
        results: List[EntryProcessingResult], start_time: float
    ) -> "ParallelProcessingResult":
        """Aggregate a parallel run's entry results."""
        if results and all(r.status == "error" for r in results):
            raise ToolFailure(
                "publication queue processing did not finish",
                "; ".join(f"{r.entry_id}: {r.response}" for r in results),
            )
        total_time = time.time() - start_time
        # Count by actual PublicationStatus values
        successful = sum(
            1
            for r in results
            if r.status in ("metadata_enriched", "handoff_ready", "completed")
        )
        failed = sum(1 for r in results if r.status in ("failed", "error"))
        entries_per_minute = len(results) / total_time * 60 if total_time > 0 else 0

        logger.debug(
            f"Parallel processing complete: {successful}/{len(results)} successful "
            f"in {total_time:.1f}s ({entries_per_minute:.1f} entries/min)"
        )

        return ParallelProcessingResult(
            entry_results=results,
            total_entries=len(results),
            successful=successful,
            failed=failed,
            total_time=total_time,
            entries_per_minute=entries_per_minute,
        )

    def _process_parallel_with_progress(
        self,
        entry_ids: List[str],
        extraction_tasks: str,
        effective_workers: int,
        debug: bool = False,
        refused: Optional[Dict[str, str]] = None,
    ) -> "ParallelProcessingResult":
        """Process entries in parallel with Rich progress bars (work-stealing pattern)."""
        refused = refused or {}
        from lobster.ui.components.parallel_workers_progress import (
            parallel_workers_progress,
        )

        results: List[EntryProcessingResult] = []
        results_lock = threading.Lock()

        # Work-stealing queue: workers pull entries as they become available
        entry_queue = list(enumerate(entry_ids))  # (index, entry_id) tuples
        queue_lock = threading.Lock()

        def get_next_entry():
            """Thread-safe entry acquisition."""
            with queue_lock:
                if entry_queue:
                    return entry_queue.pop(0)
                return None

        start_time = time.time()

        # Suppress logs that would disrupt Rich progress display
        # debug=True shows ERROR-level logs for troubleshooting
        log_level = logging.ERROR if debug else logging.CRITICAL + 1
        with _suppress_logs(min_level=log_level):
            with parallel_workers_progress(
                effective_workers, len(entry_ids)
            ) as progress:

                def worker_func(worker_id: int):
                    """Worker function that processes entries from queue."""
                    while True:
                        # Get next entry from queue
                        next_item = get_next_entry()
                        if next_item is None:
                            # No more entries, worker done
                            progress.worker_done(worker_id)
                            break

                        idx, entry_id = next_item

                        if entry_id in refused:
                            # Refused before any work; the id is never shown.
                            progress.worker_start(worker_id, REFUSED_ENTRY_LABEL)
                            result = EntryProcessingResult.from_outcome(
                                self._refused_outcome(entry_id, refused[entry_id])
                            )
                            progress.worker_complete(
                                worker_id, result.status, result.elapsed_seconds
                            )
                            with results_lock:
                                results.append(result)
                            continue

                        # Get entry title for progress display
                        try:
                            entry = self.data_manager.publication_queue.get_entry(
                                entry_id
                            )
                            title = (entry.title or entry_id)[:35]
                        except Exception:
                            title = entry_id[:35]

                        # Update progress: worker starting
                        progress.worker_start(worker_id, title)

                        # Create step-level progress callback for this worker
                        def make_step_callback(wid: int):
                            """Create closure to capture worker_id."""

                            def step_callback(step_name: str, current: int, total: int):
                                # Convert step progress to percentage (0-100)
                                percent = (
                                    int((current / total) * 100) if total > 0 else 0
                                )
                                progress.worker_update_step(wid, step_name, percent)

                            return step_callback

                        step_callback = make_step_callback(worker_id)

                        # Process entry
                        try:
                            outcome = self.process_entry(
                                entry_id=entry_id,
                                extraction_tasks=extraction_tasks,
                                progress_callback=step_callback,
                            )
                            result = EntryProcessingResult.from_outcome(outcome)
                        except Exception as e:
                            result = EntryProcessingResult(
                                entry_id=entry_id,
                                status="error",
                                response=f"Error: {str(e)}",
                                elapsed_seconds=0.0,
                                timings={},
                            )

                        # Update progress: worker completed entry
                        progress.worker_complete(
                            worker_id, result.status, result.elapsed_seconds
                        )

                        with results_lock:
                            results.append(result)

                # Launch workers
                executor = ThreadPoolExecutor(max_workers=effective_workers)
                try:
                    futures = [
                        executor.submit(worker_func, i)
                        for i in range(effective_workers)
                    ]
                    for future in as_completed(futures):
                        try:
                            future.result()
                        except Exception as e:
                            logger.error(f"Worker error: {e}")
                finally:
                    executor.shutdown(wait=True, cancel_futures=True)

        return self._parallel_result(results, start_time)


ENTRY_ID_REFUSED = (
    "Error: this publication entry id is not a plain file name; the entry was not "
    "processed."
)
REFUSED_ENTRY_LABEL = "refused entry"
_ENTRY_KINDS = ("metadata", "methods", "identifiers")
_REFUSAL_MESSAGES = frozenset({ENTRY_ID_REFUSED, MANAGED_EXPORT_MESSAGE})
# An identifier list longer than this is recorded as its count.
_RECORD_ID_LIMIT = 20


def batch_entry_record(
    entry_id: str,
    status: str,
    identifiers: Optional[Dict[str, List[str]]],
    refused: bool,
) -> Dict[str, Any]:
    """One entry's outcome in a queue batch's single provenance record.

    A refused entry is recorded only as refused, never with its id (which may be
    hostile). Identifiers are sorted, so the sequential and parallel batches
    record the same value.
    """
    if refused:
        return {"entry_id": REFUSED_ENTRY_LABEL, "status": "refused"}
    return {
        "entry_id": entry_id,
        "status": status,
        "identifiers": {
            kind: sorted(ids) if len(ids) <= _RECORD_ID_LIMIT else len(ids)
            for kind, ids in sorted((identifiers or {}).items())
        },
    }


def _publication_queue_paths(data_manager):
    """What a publication queue update writes: its lock file and queue file, and
    the folders it writes new files in (the queue folder, for the temporary file
    that replaces the queue file, and the backup folder). Pure; attributes that are
    not paths are skipped."""
    queue = getattr(data_manager, "publication_queue", None)
    files, folders = [], []
    for name in ("_file_lock_path", "queue_file"):
        value = getattr(queue, name, None)
        if isinstance(value, (str, os.PathLike)):
            files.append(Path(value))
    queue_file = getattr(queue, "queue_file", None)
    if isinstance(queue_file, (str, os.PathLike)):
        folders.append(Path(queue_file).parent)
    backup_dir = getattr(queue, "backup_dir", None)
    if isinstance(backup_dir, (str, os.PathLike)):
        folders.append(Path(backup_dir))
    return files, folders


def publication_queue_refused(data_manager) -> bool:
    """True when updating the publication queue would write inside the managed
    figure folder (its lock file, queue file, queue folder or backups)."""
    try:
        _assert_publication_queue_writable(data_manager)
    except ManagedPathError:
        return True
    return False


def _assert_publication_queue_writable(data_manager) -> None:
    """Raise the typed refusal (fixed reason) right before a queue update."""
    workspace = getattr(data_manager, "workspace_path", None)
    if isinstance(workspace, (str, os.PathLike)):
        files, folders = _publication_queue_paths(data_manager)
        for target in files:
            assert_export_allowed(workspace, target)
        for folder in folders:
            assert_dirs_allowed(workspace, folder)


def entry_refused(outcome: "EntryProcessingOutcome") -> bool:
    """True only for the fixed refused outcome (never for an ordinary failure)."""
    return (
        outcome.final_status == "failed"
        and outcome.error in _REFUSAL_MESSAGES
        and outcome.response_markdown == outcome.error
    )


@dataclass
class EntryProcessingOutcome:
    """Structured outcome of processing a single publication entry.

    This is the canonical result returned by process_entry, containing
    both the actual PublicationStatus and structured extraction results.
    Eliminates string-parsing to determine status.
    """

    entry_id: str
    final_status: (
        str  # PublicationStatus value (e.g., "metadata_enriched", "handoff_ready")
    )
    title: Optional[str] = None

    # Extraction results
    extracted_identifiers: Dict[str, List[str]] = field(default_factory=dict)
    dataset_ids: List[str] = field(default_factory=list)
    workspace_keys: List[str] = field(default_factory=list)

    # Step-level success tracking
    step_results: Dict[str, bool] = field(
        default_factory=dict
    )  # step_name -> succeeded

    # Error info
    error: Optional[str] = None
    is_paywalled: bool = False

    # Timing
    elapsed_seconds: float = 0.0
    step_timings: Dict[str, float] = field(default_factory=dict)

    # For backward compat - full markdown response if needed
    response_markdown: str = ""

    def is_successful(self) -> bool:
        """Entry reached a non-error terminal state."""
        return self.final_status in ("metadata_enriched", "handoff_ready", "completed")

    def is_handoff_ready(self) -> bool:
        """Entry is ready for metadata_assistant."""
        return self.final_status == "handoff_ready"


@dataclass
class EntryProcessingResult:
    """Result of processing a single publication entry (parallel processing)."""

    entry_id: str
    status: str  # Actual PublicationStatus value
    response: str
    elapsed_seconds: float
    timings: Dict[str, float] = field(default_factory=dict)

    # Structured data from EntryProcessingOutcome
    extracted_identifiers: Dict[str, List[str]] = field(default_factory=dict)
    dataset_ids: List[str] = field(default_factory=list)
    step_results: Dict[str, bool] = field(default_factory=dict)

    @classmethod
    def from_outcome(cls, outcome: EntryProcessingOutcome) -> "EntryProcessingResult":
        """Create from structured outcome."""
        return cls(
            entry_id=outcome.entry_id,
            status=outcome.final_status,
            response=outcome.response_markdown,
            elapsed_seconds=outcome.elapsed_seconds,
            timings=outcome.step_timings,
            extracted_identifiers=outcome.extracted_identifiers,
            dataset_ids=outcome.dataset_ids,
            step_results=outcome.step_results,
        )


@dataclass
class ParallelProcessingResult:
    """Aggregate result of parallel publication processing."""

    entry_results: List[EntryProcessingResult]
    total_entries: int
    successful: int
    failed: int
    total_time: float
    entries_per_minute: float

    def entry_records(self, entry_ids: List[str]) -> List[Dict[str, Any]]:
        """Each entry's outcome (see ``batch_entry_record``) in ``entry_ids`` order."""
        order = {entry_id: i for i, entry_id in enumerate(entry_ids)}
        results = sorted(
            self.entry_results, key=lambda r: order.get(r.entry_id, len(order))
        )
        return [
            batch_entry_record(
                r.entry_id,
                r.status,
                r.extracted_identifiers,
                r.status == "failed" and r.response in _REFUSAL_MESSAGES,
            )
            for r in results
        ]

    def to_summary_string(self) -> str:
        """
        Compact, precise summary of processing results.

        Returns:
            Compact string with actual PublicationStatus counts.
        """
        # Group by actual status
        status_counts: Dict[str, int] = {}
        for r in self.entry_results:
            status_counts[r.status] = status_counts.get(r.status, 0) + 1

        # Build compact output
        parts = [
            f"processed={self.total_entries}",
            f"time={self.total_time:.1f}s",
            f"rate={self.entries_per_minute:.1f}/min",
        ]

        # Add status breakdown (sorted by count desc)
        status_parts = []
        for status, count in sorted(status_counts.items(), key=lambda x: -x[1]):
            status_parts.append(f"{status}={count}")
        parts.append(f"status=[{', '.join(status_parts)}]")

        errors = [r for r in self.entry_results if r.status == "error"]
        if errors:
            parts.append(
                "errors=["
                + "; ".join(
                    f"{r.entry_id}: {' '.join(r.response.splitlines())}" for r in errors
                )
                + "]"
            )

        # Count identifiers and datasets across all results
        total_identifiers = sum(
            sum(len(v) for v in r.extracted_identifiers.values())
            for r in self.entry_results
        )
        total_datasets = sum(len(r.dataset_ids) for r in self.entry_results)
        if total_identifiers > 0:
            parts.append(f"identifiers={total_identifiers}")
        if total_datasets > 0:
            parts.append(f"datasets={total_datasets}")

        # Count handoff_ready entries specifically
        handoff_count = status_counts.get("handoff_ready", 0)
        if handoff_count > 0:
            parts.append(f"ready_for_metadata_assistant={handoff_count}")

        return " | ".join(parts)

    def get_timing_summary(self) -> Dict[str, Dict[str, float]]:
        """
        Aggregate timing statistics across all entries.

        Returns:
            Dict mapping step names to {"avg": ..., "max": ..., "total": ...}
        """
        step_times: Dict[str, List[float]] = {}
        for result in self.entry_results:
            for step, duration in result.timings.items():
                if step not in step_times:
                    step_times[step] = []
                step_times[step].append(duration)

        summary = {}
        for step, times in step_times.items():
            summary[step] = {
                "avg": sum(times) / len(times) if times else 0,
                "max": max(times) if times else 0,
                "total": sum(times),
                "samples": len(times),
            }

        return summary
