"""D8 figure contract for lobster-metadata (W8, step 5.5)."""

import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_mixins import FigureContractTestMixin, FigureToolCase

MOD = "geo_gse0"
STORE_KEY = "geo_gse1"

#: Eight GEO-like samples: five carry a disease label, four are 16S stool samples.
SAMPLES = {
    f"GSM{i}": {
        "platform": "Illumina MiSeq" if i < 4 else "Illumina NovaSeq 6000",
        "library_strategy": "AMPLICON" if i < 4 else "WGS",
        "organism": "human",
        "sample_type": "fecal" if i < 4 else "blood",
        "disease": [
            "crc",
            "normal",
            "crc",
            "normal",
            "normal",
            "crc",
            "normal",
            "normal",
        ][i],
        "title": f"sample {i}",
    }
    for i in range(8)
}


def _store(dm, monkeypatch):
    rng = np.random.default_rng(0)
    n = 20
    obs = pd.DataFrame(
        {
            "condition": ["control"] * (n // 2) + ["treated"] * (n - n // 2),
            "organism": ["Homo sapiens"] * n,
            "tissue": ["colon"] * n,
            "disease": ["normal"] * n,
            "age": rng.integers(20, 70, n),
            "sex": ["male", "female"] * (n // 2),
            "library_strategy": ["RNA-Seq"] * n,
            "platform": ["Illumina NovaSeq 6000"] * n,
            "sequencing_type": ["bulk_rna_seq"] * n,
        },
        index=[f"GSM{i}" for i in range(n)],
    )
    dm.store_modality(MOD, ad.AnnData(X=rng.normal(size=(n, 5)), obs=obs))


def _store_metadata_store(dm, monkeypatch):
    _store(dm, monkeypatch)
    rows = []
    for name, sample in SAMPLES.items():
        row = dict(sample, sample_id=name)
        rows.append(row)
    dm.metadata_store = {STORE_KEY: {"samples": rows}}


def _store_metadata_file(dm, monkeypatch):
    from lobster.services.data_access.workspace_content_service import (
        WorkspaceContentService,
    )

    service = WorkspaceContentService(dm)
    service.metadata_dir.mkdir(parents=True, exist_ok=True)
    payload = {"identifier": STORE_KEY, "data": {"metadata": {"samples": SAMPLES}}}
    (service.metadata_dir / f"{STORE_KEY}.json").write_text(json.dumps(payload))


def _check(marker):
    """A success marker is present and no failure text appears in the reply."""

    def check(reply, dm):
        text = str(reply)
        low = text.lower()
        first = low.lstrip().splitlines()[0] if low.strip() else ""
        for bad in ("not found", "unavailable", "traceback", "failed to"):
            assert bad not in low, f"reply carries {bad!r}: {text[:400]}"
        # A failure reply leads with the failure; later text may say "are not available".
        assert not re.match(
            r"\s*(❌\s*)?(error|not available)", first
        ), f"reply is an error: {text[:400]}"
        assert marker.lower() in low, f"expected {marker!r}: {text[:400]}"

    return check


def _count(reply, label, minimum=1):
    matches = re.findall(rf"{label}\*{{0,2}}:?\*{{0,2}}\s*(\d+)", str(reply))
    assert matches, f"no {label!r} count in reply"
    assert int(matches[0]) >= minimum, f"{label} was {matches[0]}"


def _filter_kept_samples(reply, dm):
    _count(reply, "Filtered Samples")


def _standardized_samples_are_valid(reply, dm):
    _count(reply, "Valid Samples", minimum=20)
    _count(reply, "Validation Errors", minimum=0)
    assert re.search(r"Validation Errors\*{0,2}:?\*{0,2}\s*0", str(reply))


@pytest.mark.contract
class TestMetadataAssistantFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.metadata_assistant.metadata_assistant"
    factory_name = "metadata_assistant"

    figure_contract_skips = {
        "standardize_tissue_term": "needs an embedding backend (openai package)",
        "map_cross_database_ids": "needs UniProt ID Mapping / Ensembl REST network access",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "standardize_sample_metadata",
                {
                    "source": MOD,
                    "source_type": "modality",
                    "target_schema": "transcriptomics",
                },
                _store,
                _standardized_samples_are_valid,
            ),
            FigureToolCase(
                "validate_dataset_content",
                {"source": MOD, "source_type": "modality"},
                _store,
                _check("validation"),
            ),
            FigureToolCase(
                "standardize_disease_term",
                {"term": "colorectal cancer"},
                lambda dm, mp: None,
                _check("colorectal"),
            ),
            FigureToolCase(
                "enrich_samples_with_disease",
                {
                    "workspace_key": STORE_KEY,
                    "enrichment_mode": "column_scan",
                    "dry_run": True,
                },
                _store_metadata_store,
                _check("enrichment"),
            ),
            FigureToolCase(
                "filter_samples_by",
                {"workspace_key": STORE_KEY, "filter_criteria": "human fecal"},
                _store_metadata_file,
                _filter_kept_samples,
            ),
        ]
