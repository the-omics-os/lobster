"""
ChEMBL API service for compound search, bioactivity retrieval, and
target-compound association queries.

Wraps the ChEMBL REST API (https://www.ebi.ac.uk/chembl/api/data) with
synchronous httpx calls. All methods return 3-tuples
(None, Dict, AnalysisStep) since this is an API-only service that does
not modify AnnData objects.

All methods handle HTTP errors gracefully and return error information
in the stats dict rather than raising exceptions to the caller.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

from lobster.agents.drug_discovery.config import (
    CENSORED_RELATIONS,
    CHEMBL_API_BASE,
    CONCENTRATION_UNITS_TO_NM,
    DEFAULT_HTTP_TIMEOUT,
    DEFAULT_SEARCH_LIMIT,
)
from lobster.core.provenance.analysis_ir import AnalysisStep, ParameterSpec
from lobster.services.drug_discovery.base_api_service import BaseAPIService
from lobster.utils.logger import get_logger

logger = get_logger(__name__)

# ChEMBL activity pages: records per request (the exported cell uses the
# same 100), and the most records one call reads.
ACTIVITY_PAGE_SIZE = 100
MAX_BIOACTIVITY_RECORDS = 1000


def activity_in_nanomolar(record: Dict[str, Any]) -> Dict[str, Any]:
    """Read one activity record as a comparable potency, or say why it is not.

    Returns ``value_nM`` together with ``comparable``, ``censored`` and a
    ``why`` that names what stopped it. A record joins a potency ranking only
    when it is a molar concentration and not a bound.
    """
    units = (record.get("standard_units") or "").strip()
    relation = (record.get("standard_relation") or "").strip()
    raw = record.get("standard_value")
    try:
        value = float(raw) if raw is not None else None
    except (ValueError, TypeError):
        value = None

    censored = relation in CENSORED_RELATIONS
    factor = CONCENTRATION_UNITS_TO_NM.get(units)

    if value is None or not math.isfinite(value) or value < 0:
        why = "no finite nonnegative standard_value"
    elif factor is None:
        why = (
            f"'{units}' is not a molar concentration"
            if units
            else "the record carries no unit"
        )
    elif censored:
        why = f"'{relation}' makes the value a bound, not a measurement"
    elif relation != "=":
        why = "no exact standard_relation"
    elif not math.isfinite(value * factor):
        why = "the concentration exceeds the numeric range"
    else:
        why = ""

    return {
        "value_nM": value * factor if not why else None,
        "value": raw,
        "units": units,
        "relation": relation,
        "censored": censored,
        "comparable": not why,
        "why": why,
    }


def summarize_potency(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The best comparable potency of a set of activity records, and what was
    left out of it.

    ``best_value_nM`` is ``None`` when no record is a molar concentration
    measurement, which is a different statement from a missing value: it says
    the records exist but cannot be ranked against each other.
    """
    readings = [activity_in_nanomolar(record) for record in records]
    comparable = [r for r in readings if r["comparable"]]
    censored = [r for r in readings if r["censored"]]
    not_comparable = [r for r in readings if not r["comparable"] and not r["censored"]]
    best = min((r["value_nM"] for r in comparable), default=None)
    return {
        "best_value_nM": best,
        "n_records": len(readings),
        "n_comparable": len(comparable),
        "n_censored": len(censored),
        "n_not_comparable": len(not_comparable),
        "units_not_comparable": sorted(
            {r["units"] for r in not_comparable if r["units"]}
        ),
        "bounds": [
            f"{r['relation']} {r['value']} {r['units']}".strip() for r in censored
        ],
    }


class ChEMBLService(BaseAPIService):
    """
    Stateless service for querying the ChEMBL REST API.

    Provides compound search, bioactivity retrieval, and target-compound
    association lookups. Each method returns (None, stats_dict, AnalysisStep)
    following the Lobster AI service pattern.
    """

    def __init__(self) -> None:
        """Initialize the ChEMBL service (stateless)."""
        super().__init__(
            service_name="ChEMBL",
            default_timeout=DEFAULT_HTTP_TIMEOUT,
        )
        logger.debug("Initializing stateless ChEMBLService")

    # =========================================================================
    # IR builders
    # =========================================================================

    def _create_ir_search_compounds(self, query: str, limit: int) -> AnalysisStep:
        """Create IR for compound search."""
        return AnalysisStep(
            operation="chembl.molecule.search",
            tool_name="search_compounds",
            description=f"Search ChEMBL for compounds matching '{query}'",
            library="httpx",
            code_template="""# Search ChEMBL for compounds
import httpx

response = httpx.get(
    {{ (base_url ~ '/molecule/search') | repr }},
    params={"q": {{ query | tojson }}, "format": "json", "limit": {{ limit }}},
    timeout={{ timeout }},
)
response.raise_for_status()
data = response.json()
molecules = data.get("molecules", [])
print(f"Found {len(molecules)} compounds matching '{ {{ query | repr }} }'")""",
            imports=["import httpx"],
            parameters={
                "query": query,
                "limit": limit,
                "base_url": CHEMBL_API_BASE,
                "timeout": DEFAULT_HTTP_TIMEOUT,
            },
            parameter_schema={
                "query": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="",
                    required=True,
                    description="Compound name, synonym, or SMILES to search",
                ),
                "limit": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=DEFAULT_SEARCH_LIMIT,
                    required=False,
                    validation_rule="limit > 0",
                    description="Maximum number of results to return",
                ),
            },
            input_entities=[],
            output_entities=["compound_results"],
        )

    def _create_ir_get_bioactivity(
        self,
        chembl_id: str,
        target_chembl_id: Optional[str],
        max_records: int = MAX_BIOACTIVITY_RECORDS,
    ) -> AnalysisStep:
        """Create IR for bioactivity retrieval."""
        return AnalysisStep(
            operation="chembl.activity.get",
            tool_name="get_bioactivity",
            description=(
                f"Retrieve bioactivity data for {chembl_id}"
                + (f" against target {target_chembl_id}" if target_chembl_id else "")
            ),
            library="httpx",
            code_template="""# Get bioactivity data from ChEMBL
import httpx

params = {
    "molecule_chembl_id": {{ chembl_id | tojson }},
    "format": "json",
    "limit": 100,
    "offset": 0,
}
{% if target_chembl_id %}params["target_chembl_id"] = {{ target_chembl_id | tojson }}{% endif %}
activities = []
while len(activities) < {{ max_records }}:
    params["limit"] = min(100, {{ max_records }} - len(activities))
    response = httpx.get({{ (base_url ~ '/activity') | repr }}, params=params, timeout={{ timeout }})
    response.raise_for_status()
    data = response.json()
    page = data.get("activities", [])
    activities.extend(page)
    if not page or not (data.get("page_meta") or {}).get("next"):
        break
    params["offset"] += len(page)
total = (data.get("page_meta") or {}).get("total_count", len(activities))
print(f"Read {len(activities)} of {total} bioactivity records for { {{ chembl_id | repr }} }")""",
            imports=["import httpx"],
            parameters={
                "chembl_id": chembl_id,
                "target_chembl_id": target_chembl_id,
                "max_records": max_records,
                "base_url": CHEMBL_API_BASE,
                "timeout": DEFAULT_HTTP_TIMEOUT,
            },
            parameter_schema={
                "chembl_id": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="",
                    required=True,
                    description="ChEMBL molecule ID (e.g., CHEMBL25)",
                ),
                "target_chembl_id": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value=None,
                    required=False,
                    description="Optional target ChEMBL ID to filter activities",
                ),
                "max_records": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=MAX_BIOACTIVITY_RECORDS,
                    required=False,
                    validation_rule="max_records > 0",
                    description="Most activity records to read across pages",
                ),
            },
            input_entities=[],
            output_entities=["bioactivity_results"],
        )

    def _create_ir_get_target_compounds(
        self,
        target_chembl_id: str,
        activity_type: str,
        limit: int,
    ) -> AnalysisStep:
        """Create IR for target compound lookup."""
        return AnalysisStep(
            operation="chembl.activity.by_target",
            tool_name="get_target_compounds",
            description=(
                f"Find compounds tested against target {target_chembl_id} "
                f"with {activity_type} data"
            ),
            library="httpx",
            code_template="""from lobster.services.drug_discovery.chembl_service import ChEMBLService
_, stats, _ = ChEMBLService().get_target_compounds(
    {{ target_chembl_id | tojson }}, activity_type={{ activity_type | tojson }}, limit={{ limit }}
)
if stats.get("error"):
    raise RuntimeError(stats["error"])
for compound in stats['compounds']:
    print(compound['molecule_chembl_id'], compound['best_value_nM'], 'nM')
print('Censored:', stats['n_censored'], 'not comparable:', stats['n_not_comparable'])""",
            imports=[
                "from lobster.services.drug_discovery.chembl_service import ChEMBLService"
            ],
            parameters={
                "target_chembl_id": target_chembl_id,
                "activity_type": activity_type,
                "limit": limit,
                "base_url": CHEMBL_API_BASE,
                "timeout": DEFAULT_HTTP_TIMEOUT,
            },
            parameter_schema={
                "target_chembl_id": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="",
                    required=True,
                    description="ChEMBL target ID (e.g., CHEMBL202)",
                ),
                "activity_type": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="IC50",
                    required=False,
                    description="Activity type filter (IC50, Ki, EC50, etc.)",
                ),
                "limit": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=50,
                    required=False,
                    validation_rule="limit > 0",
                    description="Maximum number of activity records to return",
                ),
            },
            input_entities=[],
            output_entities=["stats"],
        )

    # =========================================================================
    # Public methods
    # =========================================================================

    def search_compounds(
        self,
        query: str,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> Tuple[None, Dict[str, Any], AnalysisStep]:
        """
        Search ChEMBL for molecules by name, synonym, or SMILES fragment.

        Calls GET {CHEMBL_API_BASE}/molecule/search with the query string
        and returns parsed compound records including ChEMBL IDs, names,
        molecular properties, and structure data.

        Args:
            query: Compound name, synonym, or SMILES fragment to search.
            limit: Maximum number of results (default 20).

        Returns:
            Tuple of (None, stats_dict, AnalysisStep).
            On error, stats_dict contains an ``error`` key with details.
        """
        logger.info(f"Searching ChEMBL compounds: query='{query}', limit={limit}")

        ir = self._create_ir_search_compounds(query, limit)

        url = f"{CHEMBL_API_BASE}/molecule/search.json"
        params: Dict[str, Any] = {"q": query, "limit": limit, "format": "json"}

        data, error = self._get_json(url, params)

        if error is not None:
            stats: Dict[str, Any] = {
                "error": error,
                "query": query,
                "n_results": 0,
                "analysis_type": "chembl_compound_search",
            }
            return None, stats, ir

        molecules_raw: List[Dict[str, Any]] = data.get("molecules", [])

        # Extract a clean summary for each molecule
        compounds: List[Dict[str, Any]] = []
        for mol in molecules_raw:
            props = mol.get("molecule_properties") or {}
            compound = {
                "chembl_id": mol.get("molecule_chembl_id", ""),
                "pref_name": mol.get("pref_name", ""),
                "molecule_type": mol.get("molecule_type", ""),
                "max_phase": mol.get("max_phase", 0),
                "molecular_weight": props.get("full_mwt"),
                "alogp": props.get("alogp"),
                "hba": props.get("hba"),
                "hbd": props.get("hbd"),
                "psa": props.get("psa"),
                "ro5_violations": props.get("num_ro5_violations"),
                "canonical_smiles": (mol.get("molecule_structures", {}) or {}).get(
                    "canonical_smiles", ""
                ),
            }
            compounds.append(compound)

        stats = {
            "query": query,
            "n_results": len(compounds),
            "compounds": compounds,
            "has_more": data.get("page_meta", {}).get("next") is not None,
            "analysis_type": "chembl_compound_search",
        }

        logger.info(
            f"ChEMBL search complete: {len(compounds)} compounds found for '{query}'"
        )
        return None, stats, ir

    def get_bioactivity(
        self,
        chembl_id: str,
        target_chembl_id: Optional[str] = None,
        max_records: int = MAX_BIOACTIVITY_RECORDS,
    ) -> Tuple[None, Dict[str, Any], AnalysisStep]:
        """
        Retrieve bioactivity data (IC50, Ki, EC50, etc.) for a compound.

        Calls GET {CHEMBL_API_BASE}/activity filtered by molecule ChEMBL ID
        and optionally by target ChEMBL ID, following pages until all
        records are read or *max_records* is reached.

        Args:
            chembl_id: ChEMBL molecule identifier (e.g., "CHEMBL25").
            target_chembl_id: Optional target ChEMBL ID to filter results.
            max_records: Most activity records to read (default 1000).

        Returns:
            Tuple of (None, stats_dict, AnalysisStep).
            stats_dict[``activities``] contains a list of activity records;
            ``total_count``, ``truncated`` and ``coverage`` say how much of
            ChEMBL's total was read.

        Raises:
            ValueError: If *max_records* is below 1.
        """
        if max_records < 1:
            raise ValueError(f"max_records must be at least 1, got {max_records}")

        logger.info(
            f"Getting bioactivity for {chembl_id}"
            + (f" vs target {target_chembl_id}" if target_chembl_id else "")
        )

        ir = self._create_ir_get_bioactivity(chembl_id, target_chembl_id, max_records)

        url = f"{CHEMBL_API_BASE}/activity.json"
        params: Dict[str, Any] = {
            "molecule_chembl_id": chembl_id,
            "format": "json",
            "offset": 0,
        }
        if target_chembl_id:
            params["target_chembl_id"] = target_chembl_id

        activities_raw: List[Dict[str, Any]] = []
        total_count: Optional[int] = None
        has_next = False
        error: Optional[str] = None
        while len(activities_raw) < max_records:
            params["limit"] = min(ACTIVITY_PAGE_SIZE, max_records - len(activities_raw))
            data, error = self._get_json(url, dict(params))
            if error is not None:
                break
            page = data.get("activities", [])
            activities_raw.extend(page)
            page_meta = data.get("page_meta") or {}
            total_count = page_meta.get("total_count", total_count)
            has_next = bool(page_meta.get("next")) and bool(page)
            if not has_next:
                break
            params["offset"] += len(page)

        if error is not None and not activities_raw:
            stats: Dict[str, Any] = {
                "error": error,
                "chembl_id": chembl_id,
                "target_chembl_id": target_chembl_id,
                "n_activities": 0,
                "analysis_type": "chembl_bioactivity",
            }
            return None, stats, ir

        n_read = len(activities_raw)
        if total_count is None:
            total_count = n_read
        truncated = error is not None or has_next or n_read < total_count
        if error is not None:
            coverage = (
                f"{n_read} of {total_count} activities (a later page failed: {error})"
            )
        elif truncated and n_read >= max_records:
            coverage = (
                f"{n_read} of {total_count} activities "
                f"(stopped at the limit of {max_records})"
            )
        elif truncated:
            coverage = (
                f"{n_read} of {total_count} activities "
                f"(ChEMBL returned no further pages)"
            )
        else:
            coverage = f"all {n_read} activities"

        # Parse and summarize activity records
        activities: List[Dict[str, Any]] = []
        activity_type_counts: Dict[str, int] = {}
        for act in activities_raw:
            std_type = act.get("standard_type", "")
            activity_type_counts[std_type] = activity_type_counts.get(std_type, 0) + 1

            record = {
                "activity_id": act.get("activity_id"),
                "molecule_chembl_id": act.get("molecule_chembl_id", ""),
                "target_chembl_id": act.get("target_chembl_id", ""),
                "target_pref_name": act.get("target_pref_name", ""),
                "target_organism": act.get("target_organism", ""),
                "standard_type": std_type,
                "standard_value": act.get("standard_value"),
                "standard_units": act.get("standard_units", ""),
                "standard_relation": act.get("standard_relation", ""),
                "pchembl_value": act.get("pchembl_value"),
                "assay_type": act.get("assay_type", ""),
                "assay_description": act.get("assay_description", ""),
            }
            activities.append(record)

        # Per activity type, the best potency that can be compared, and what
        # had to be left out of it. Without this a caller reaching for the
        # lowest standard_value gets whichever unit happens to be smallest.
        by_type: Dict[str, List[Dict[str, Any]]] = {}
        for record in activities:
            by_type.setdefault(record["standard_type"], []).append(record)
        potency_summary = {
            std_type: summarize_potency(records)
            for std_type, records in by_type.items()
        }

        stats = {
            "chembl_id": chembl_id,
            "target_chembl_id": target_chembl_id,
            "n_activities": len(activities),
            "total_count": total_count,
            "truncated": truncated,
            "max_records": max_records,
            "coverage": coverage,
            "activity_type_counts": activity_type_counts,
            "potency_summary": potency_summary,
            "activities": activities,
            "analysis_type": "chembl_bioactivity",
        }

        logger.info(f"Bioactivity retrieval complete for {chembl_id}: {coverage}")
        return None, stats, ir

    def get_target_compounds(
        self,
        target_chembl_id: str,
        activity_type: str = "IC50",
        limit: int = 50,
    ) -> Tuple[None, Dict[str, Any], AnalysisStep]:
        """
        Find compounds tested against a specific ChEMBL target.

        Calls GET {CHEMBL_API_BASE}/activity filtered by target ChEMBL ID
        and activity measurement type (e.g., IC50, Ki, EC50).

        Args:
            target_chembl_id: ChEMBL target identifier (e.g., "CHEMBL202").
            activity_type: Standard activity measurement type (default "IC50").
            limit: Maximum number of activity records (default 50).

        Returns:
            Tuple of (None, stats_dict, AnalysisStep).
            stats_dict[``compounds``] contains unique compound summaries
            with their best activity values.
        """
        logger.info(
            f"Searching compounds for target {target_chembl_id}: "
            f"type={activity_type}, limit={limit}"
        )

        ir = self._create_ir_get_target_compounds(
            target_chembl_id, activity_type, limit
        )

        url = f"{CHEMBL_API_BASE}/activity.json"
        params: Dict[str, Any] = {
            "target_chembl_id": target_chembl_id,
            "standard_type": activity_type,
            "limit": limit,
            "format": "json",
        }

        data, error = self._get_json(url, params)

        if error is not None:
            stats: Dict[str, Any] = {
                "error": error,
                "target_chembl_id": target_chembl_id,
                "activity_type": activity_type,
                "n_activities": 0,
                "n_unique_compounds": 0,
                "analysis_type": "chembl_target_compounds",
            }
            return None, stats, ir

        activities_raw: List[Dict[str, Any]] = data.get("activities", [])

        # Aggregate by compound, keeping its best comparable potency. A record
        # in mass concentration, in a dose unit or carrying a '>' relation is
        # counted and reported, but never ranked against a molar measurement.
        compound_map: Dict[str, Dict[str, Any]] = {}
        n_censored = 0
        n_not_comparable = 0
        units_not_comparable: set = set()
        units_seen: Dict[str, int] = {}
        for act in activities_raw:
            mol_id = act.get("molecule_chembl_id", "")
            if not mol_id:
                continue

            reading = activity_in_nanomolar(act)
            if reading["units"]:
                units_seen[reading["units"]] = units_seen.get(reading["units"], 0) + 1
            if reading["censored"]:
                n_censored += 1
            elif not reading["comparable"]:
                n_not_comparable += 1
                if reading["units"]:
                    units_not_comparable.add(reading["units"])

            pchembl = act.get("pchembl_value")
            try:
                pchembl_float = float(pchembl) if pchembl is not None else None
            except (ValueError, TypeError):
                pchembl_float = None

            entry = compound_map.setdefault(
                mol_id,
                {
                    "molecule_chembl_id": mol_id,
                    "molecule_pref_name": act.get("molecule_pref_name", ""),
                    "best_value_nM": None,
                    "best_units": "",
                    "best_pchembl": None,
                    "n_measurements": 0,
                    "n_comparable": 0,
                    "canonical_smiles": act.get("canonical_smiles", ""),
                },
            )
            entry["n_measurements"] += 1

            if reading["comparable"]:
                entry["n_comparable"] += 1
                if (
                    entry["best_value_nM"] is None
                    or reading["value_nM"] < entry["best_value_nM"]
                ):
                    entry["best_value_nM"] = reading["value_nM"]
                    entry["best_units"] = "nM"

            # Keep the highest pChEMBL (more potent). pChEMBL is -log10 of a
            # molar value, so it is comparable across the molar units.
            if (
                reading["comparable"]
                and pchembl_float is not None
                and math.isfinite(pchembl_float)
                and (
                    entry["best_pchembl"] is None
                    or pchembl_float > entry["best_pchembl"]
                )
            ):
                entry["best_pchembl"] = pchembl_float

        # Only compounds with a comparable measurement can be ranked.
        compounds = sorted(
            (c for c in compound_map.values() if c["best_value_nM"] is not None),
            key=lambda c: c["best_value_nM"],
        )
        unranked = [
            {
                "molecule_chembl_id": c["molecule_chembl_id"],
                "molecule_pref_name": c["molecule_pref_name"],
                "n_measurements": c["n_measurements"],
                "best_pchembl": c["best_pchembl"],
            }
            for c in compound_map.values()
            if c["best_value_nM"] is None
        ]

        stats = {
            "target_chembl_id": target_chembl_id,
            "activity_type": activity_type,
            "n_activities": len(activities_raw),
            "n_unique_compounds": len(compound_map),
            "compounds": compounds,
            "unranked_compounds": unranked,
            "n_censored": n_censored,
            "n_not_comparable": n_not_comparable,
            "units_not_comparable": sorted(units_not_comparable),
            "units_seen": units_seen,
            "has_more": data.get("page_meta", {}).get("next") is not None,
            "analysis_type": "chembl_target_compounds",
        }

        logger.info(
            f"Target compound search complete: {len(compounds)} of "
            f"{len(compound_map)} unique compounds ranked in nM "
            f"from {len(activities_raw)} {activity_type} records for "
            f"{target_chembl_id} ({n_censored} censored, "
            f"{n_not_comparable} not a molar concentration)"
        )
        return None, stats, ir
