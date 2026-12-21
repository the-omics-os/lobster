"""Stateless symbol resolution, binding-assay curation and trial-registry reads."""

import json
import math
import re
from collections import defaultdict

import anndata as ad
import numpy as np
import pandas as pd

from lobster.agents.drug_discovery.config import (
    CHEMBL_API_BASE,
    CLINICALTRIALS_API_BASE,
    DEFAULT_HTTP_TIMEOUT,
    OPENTARGETS_GRAPHQL,
)
from lobster.core.provenance.analysis_ir import AnalysisStep, ParameterSpec
from lobster.core.tool_contract.errors import ToolRefusal
from lobster.services.drug_discovery.base_api_service import BaseAPIService

_SEARCH_QUERY = """query Resolve($query: String!, $size: Int!) {
  search(queryString: $query, entityNames: ["target"], page: {index: 0, size: $size}) {
    total hits { id entity name }
  }
}"""


def _object(value):
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _array(value):
    if not isinstance(value, list):
        raise ValueError("expected a JSON array")
    return value


def _strings(value):
    if not all(isinstance(item, str) for item in _array(value)):
        raise ValueError("expected an array of strings")
    return value


def _count(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("invalid result count")
    return value


def _require_page(limit, offset=0):
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ToolRefusal(
            "invalid page limit",
            "The API page limit must be an integer from 1 to 1000.",
            "Choose a limit within that range.",
        )
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ToolRefusal(
            "invalid page offset",
            "Offset must be a nonnegative integer.",
            "Use offset 0 for the first page.",
        )


def _ir(method: str, arguments: dict) -> AnalysisStep:
    return AnalysisStep(
        operation=f"lobster.services.drug_discovery.biomedical_evidence_service.BiomedicalEvidenceService.{method}",
        tool_name=method,
        description=f"Run {method} against its public evidence source.",
        library="lobster",
        code_template=(
            "service = BiomedicalEvidenceService()\n"
            f"result, stats, _ = service.{method}(**{{{{ arguments | repr }}}})\n"
            "if stats.get('error'):\n"
            "    raise RuntimeError(stats['error'])"
        ),
        imports=[
            "from lobster.services.drug_discovery.biomedical_evidence_service import BiomedicalEvidenceService"
        ],
        parameters={"arguments": arguments},
        parameter_schema={
            "arguments": ParameterSpec(
                param_type="dict",
                papermill_injectable=False,
                default_value={},
                required=True,
                description="Source query and paging arguments",
            )
        },
        input_entities=[],
        output_entities=["result", "stats"],
    )


class BiomedicalEvidenceService(BaseAPIService):
    """Return (AnnData or None, stats, AnalysisStep); never store or log results."""

    def __init__(self) -> None:
        super().__init__(
            service_name="Biomedical evidence", default_timeout=DEFAULT_HTTP_TIMEOUT
        )

    def resolve_biomedical_identifier(
        self, gene_symbol: str, limit: int = 20
    ) -> tuple[None, dict, AnalysisStep]:
        """Resolve only a unique exact symbol in a complete target search."""
        _require_page(limit)
        if not isinstance(gene_symbol, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", gene_symbol
        ):
            raise ToolRefusal(
                "invalid gene symbol",
                "Supply a nonempty gene symbol, not a description or query expression.",
                "Use a symbol such as BRAF.",
            )
        ir = _ir(
            "resolve_biomedical_identifier",
            {"gene_symbol": gene_symbol, "limit": limit},
        )
        body, error = self._post_json(
            OPENTARGETS_GRAPHQL,
            json_body={
                "query": _SEARCH_QUERY,
                "variables": {"query": gene_symbol, "size": limit},
            },
            max_retries=0,
        )
        if error:
            return None, {"error": error}, ir
        try:
            body = _object(body)
            if body.get("errors"):
                raise ValueError(f"GraphQL errors: {body['errors']}")
            search = _object(_object(body["data"])["search"])
            hits = _array(search["hits"])
            total = _count(search["total"], len(hits))
            candidates = []
            for hit in hits:
                hit = _object(hit)
                if (
                    hit.get("entity") != "target"
                    or not isinstance(hit.get("id"), str)
                    or not re.fullmatch(r"ENSG\d{11}", hit["id"])
                    or not isinstance(hit.get("name"), str)
                ):
                    raise ValueError("search hit lacks an Ensembl gene ID and symbol")
                candidates.append({"ensembl_id": hit["id"], "symbol": hit["name"]})
        except (KeyError, TypeError, ValueError) as exc:
            return None, {"error": f"Malformed Open Targets response: {exc}"}, ir
        exact = {
            row["ensembl_id"]
            for row in candidates
            if row["symbol"].casefold() == gene_symbol.casefold()
        }
        has_more = total > len(hits)
        selected = next(iter(exact)) if len(exact) == 1 and not has_more else None
        return (
            None,
            {
                "source": "Open Targets",
                "gene_symbol": gene_symbol,
                "ensembl_id": selected,
                "ambiguous": bool(total and selected is None),
                "candidates": candidates,
                "total_count": total,
                "has_more": has_more,
                "resolution": "Only a unique exact symbol in a complete search is resolved; otherwise choose a candidate explicitly or increase limit.",
            },
            ir,
        )

    def curate_target_bioactivity(
        self,
        target_chembl_id: str,
        activity_type: str = "IC50",
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[ad.AnnData | None, dict, AnalysisStep]:
        """Summarize one page of exact nM binding measurements by compound."""
        _require_page(limit, offset)
        if not isinstance(target_chembl_id, str) or not re.fullmatch(
            r"CHEMBL\d+", target_chembl_id
        ):
            raise ToolRefusal(
                "invalid ChEMBL target ID",
                "A CHEMBL identifier is required.",
                "Use a target ID such as CHEMBL203.",
            )
        if not isinstance(activity_type, str) or not activity_type.strip():
            raise ToolRefusal(
                "missing activity type",
                "Different endpoints must not be pooled.",
                "Name one endpoint, such as IC50 or Ki.",
            )
        arguments = {
            "target_chembl_id": target_chembl_id,
            "activity_type": activity_type,
            "limit": limit,
            "offset": offset,
        }
        ir = _ir("curate_target_bioactivity", arguments)
        filters = {
            "target_chembl_id": target_chembl_id,
            "standard_type": activity_type,
            "standard_units": "nM",
            "standard_relation": "=",
            "assay_type": "B",
        }
        body, error = self._get_json(
            f"{CHEMBL_API_BASE}/activity",
            params={**filters, "format": "json", "limit": limit, "offset": offset},
            max_retries=0,
        )
        if error:
            return None, {"error": error}, ir
        try:
            body = _object(body)
            records = _array(body["activities"])
            meta = _object(body["page_meta"])
            total = _count(meta["total_count"], len(records))
            groups = defaultdict(list)
            excluded = 0
            for record in records:
                record = _object(record)
                if any(record.get(key) != value for key, value in filters.items()):
                    raise ValueError(
                        "activity does not match the requested target, endpoint, unit, relation or assay class"
                    )
                molecule = record.get("molecule_chembl_id")
                if not isinstance(molecule, str) or not re.fullmatch(
                    r"CHEMBL\d+", molecule
                ):
                    raise ValueError("activity lacks a ChEMBL molecule ID")
                raw = record.get("standard_value")
                try:
                    value = float(raw) if not isinstance(raw, bool) else math.nan
                except (ValueError, TypeError):
                    value = math.nan
                if not math.isfinite(value) or value < 0:
                    excluded += 1
                    continue
                groups[molecule].append(value)
        except (KeyError, TypeError, ValueError) as exc:
            return None, {"error": f"Malformed ChEMBL response: {exc}"}, ir
        summaries = []
        for molecule, values in sorted(groups.items()):
            q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
            summaries.append(
                {
                    "target_chembl_id": target_chembl_id,
                    "molecule_chembl_id": molecule,
                    "standard_type": activity_type,
                    "median_nM": float(median),
                    "q25_nM": float(q25),
                    "q75_nM": float(q75),
                    "iqr_nM": float(q75 - q25),
                    "n": len(values),
                }
            )
        stats = {
            "source": "ChEMBL",
            "filters": filters,
            "n_records": len(records),
            "n_excluded": excluded,
            "total_count": total,
            "offset": offset,
            "limit": limit,
            "has_more": bool(meta.get("next")) or offset + len(records) < total,
            "coverage": f"Read {len(records)} of {total} matching records at offset {offset}; summaries cover this page only, not all target evidence or assay contexts.",
            "quantiles": "linear interpolation",
            "summaries": summaries,
        }
        table = pd.DataFrame(
            summaries,
            index=[
                f"{target_chembl_id}_{row['molecule_chembl_id']}" for row in summaries
            ],
        )
        return ad.AnnData(obs=table) if summaries else None, stats, ir

    def search_trial_registry(  # nosec B107 # empty default, not a password
        self,
        condition: str = "",
        intervention: str = "",
        limit: int = 20,
        page_token: str = "",
    ) -> tuple[ad.AnnData | None, dict, AnalysisStep]:
        """Read one ClinicalTrials.gov v2 page without inferring trial outcomes."""
        _require_page(limit)
        if (
            not isinstance(condition, str)
            or not isinstance(intervention, str)
            or not (condition.strip() or intervention.strip())
        ):
            raise ToolRefusal(
                "missing registry query",
                "At least one condition or intervention is required.",
                "Supply condition, intervention, or both.",
            )
        if not isinstance(page_token, str):
            raise ToolRefusal(
                "invalid page token",
                "The registry page token must be text.",
                "Use the previous response's next_page_token, or omit it.",
            )
        arguments = {
            "condition": condition,
            "intervention": intervention,
            "limit": limit,
            "page_token": page_token,
        }
        ir = _ir("search_trial_registry", arguments)
        params = {"countTotal": "true", "pageSize": limit, "format": "json"}
        if condition.strip():
            params["query.cond"] = condition
        if intervention.strip():
            params["query.intr"] = intervention
        if page_token:
            params["pageToken"] = page_token
        body, error = self._get_json(
            f"{CLINICALTRIALS_API_BASE}/studies", params=params, max_retries=0
        )
        if error:
            return None, {"error": error}, ir
        try:
            body = _object(body)
            studies = _array(body["studies"])
            total = _count(body["totalCount"], len(studies))
            next_token = body.get("nextPageToken", "")
            if not isinstance(next_token, str):
                raise ValueError("invalid nextPageToken")
            rows = []
            for study in studies:
                protocol = _object(_object(study)["protocolSection"])
                nct_id = _object(protocol["identificationModule"])["nctId"]
                status = _object(protocol["statusModule"])["overallStatus"]
                if (
                    not isinstance(nct_id, str)
                    or not re.fullmatch(r"NCT\d{8}", nct_id)
                    or not isinstance(status, str)
                    or not status
                ):
                    raise ValueError("study lacks an NCT ID or overall status")
                phases = _strings(
                    _object(protocol.get("designModule", {})).get("phases", [])
                )
                conditions = _strings(
                    _object(protocol.get("conditionsModule", {})).get("conditions", [])
                )
                interventions = []
                for item in _array(
                    _object(protocol.get("armsInterventionsModule", {})).get(
                        "interventions", []
                    )
                ):
                    item = _object(item)
                    if not isinstance(item.get("name"), str) or not isinstance(
                        item.get("type"), str
                    ):
                        raise ValueError("intervention lacks a name or type")
                    interventions.append({"name": item["name"], "type": item["type"]})
                rows.append(
                    {
                        "nct_id": nct_id,
                        "status": status,
                        "phases": phases,
                        "conditions": conditions,
                        "interventions": interventions,
                    }
                )
            if len({row["nct_id"] for row in rows}) != len(rows):
                raise ValueError("duplicate NCT IDs in one registry page")
        except (KeyError, TypeError, ValueError) as exc:
            return None, {"error": f"Malformed ClinicalTrials.gov response: {exc}"}, ir
        stats = {
            "source": "ClinicalTrials.gov v2",
            **arguments,
            "n_studies": len(rows),
            "total_count": total,
            "next_page_token": next_token,
            "studies": rows,
        }
        # JSON text preserves list-valued fields in AnnData's tabular storage.
        table = pd.DataFrame(
            [
                {
                    key: json.dumps(value) if isinstance(value, list) else value
                    for key, value in row.items()
                }
                for row in rows
            ],
            index=[row["nct_id"] for row in rows],
        )
        return ad.AnnData(obs=table) if rows else None, stats, ir
