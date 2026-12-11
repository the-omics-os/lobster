"""Cached and fresh metadata run the same validator with the current request."""

import json

import pytest

from lobster.services.data_access.geo_service import GEOService
from lobster.services.metadata.metadata_validation_service import (
    MetadataValidationService,
)
from lobster.testing import ToolCase, ToolContractTestMixin


class ValidationHarness(ToolContractTestMixin):
    agent_module = "lobster.agents.research.research_agent"
    factory_name = "research_agent"


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("scenario", ["present", "missing", "values", "empty"])
def test_cached_and_fresh_metadata_use_current_validation(
    tmp_path, monkeypatch, cached, scenario
):
    from lobster.tools import rate_limiter

    monkeypatch.setattr(rate_limiter, "_POOL_INITIALIZED", True)
    monkeypatch.setattr(rate_limiter, "_REDIS_POOL", None)
    metadata = {
        "title": "Synthetic request validation",
        "n_samples": 2,
        "samples": {
            "S1": {"characteristics_ch1": ["condition: Control"]},
            "S2": {"characteristics_ch1": ["condition: Treatment"]},
        },
    }
    if scenario == "empty":
        metadata.update(n_samples=0, samples={})
    missing = scenario in {"missing", "empty"}
    field = "definitely_missing_field" if scenario == "missing" else "condition"
    values = {"condition": ["absent"]} if scenario == "values" else None
    threshold = 0.65
    reply = {
        "has_required_fields": not missing,
        "missing_fields": [field] if missing else [],
        "available_fields": {} if missing else {"condition": ["Control", "Treatment"]},
        "sample_count_by_field": {field: 0 if missing else 2},
        "total_samples": len(metadata["samples"]),
        "field_coverage": {field: 0.0 if missing else 100.0},
        "recommendation": "skip" if missing else "proceed",
        "confidence_score": 1.0,
        "warnings": [],
    }
    seen = []
    validate = MetadataValidationService.validate_dataset_metadata

    def record(self, **kwargs):
        result = validate(self, **kwargs)
        seen.append((self, kwargs, result))
        return result

    monkeypatch.setattr(MetadataValidationService, "validate_dataset_metadata", record)
    monkeypatch.setattr(
        GEOService, "fetch_metadata_only", lambda self, identifier: (metadata, None)
    )

    def setup(dm, mp):
        if cached:
            dm.metadata_store["GSE30720"] = {
                "metadata": metadata,
                "validation_result": {"recommendation": "proceed"},
            }

    def checked(text, dm):
        assert len(seen) == 1, "the current request bypassed validation"
        service, kwargs, result = seen[0]
        assert kwargs == {
            "metadata": metadata,
            "geo_id": "GSE30720",
            "required_fields": [field],
            "required_values": values,
            "threshold": threshold,
        }
        assert text.startswith(service.format_validation_report(result, "GSE30720"))
        if scenario == "missing":
            assert "**SKIP**" in text and "definitely_missing_field" in text
        elif scenario == "empty":
            assert "**SKIP**" in text and "**Total Samples:** 0" in text
        elif scenario == "values":
            assert (
                "**MANUAL_CHECK**" in text and "doesn't contain required values" in text
            )
        else:
            assert "**PROCEED**" in text
        assert "Dataset Already Validated" not in text
        assert dm.download_queue.list_entries() == []
        steps = dm.provenance.activities
        assert len(steps) == 1 and steps[0]["ir"] is not None

    args = {
        "identifier": "GSE30720",
        "required_fields": field,
        "threshold": threshold,
        "add_to_queue": scenario == "empty",
    }
    if values is not None:
        args["required_values"] = json.dumps(values)
    case = ToolCase(
        "validate_dataset_metadata",
        args,
        setup,
        checked,
        model_replies=(json.dumps(reply),),
    )
    harness = ValidationHarness()
    with harness._context(tmp_path, case.setup) as ctx:
        problems = harness._run(ctx, case, "current_validation", case.tool_name)
        assert not problems, problems
