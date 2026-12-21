"""Execute every metadata-assistant tool through its real factory."""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing import (
    ChainCase,
    ChainStep,
    RecordedResponse,
    RecordedResponseCase,
    Skip,
    SkipReason,
    ToolCase,
    ToolContractTestMixin,
)
from lobster.testing.contract_doubles import use_fake_vector_service

RECORDED = Path(__file__).resolve().parents[1] / "fixtures" / "recorded"
KEY = "sra_prjna123456_samples"
ENTRY = "pub_queue_35042229"
PAPER = "PMID:35042229"


@pytest.fixture(autouse=True)
def no_shared_redis(monkeypatch):
    from lobster.tools import rate_limiter

    monkeypatch.setattr(rate_limiter, "_POOL_INITIALIZED", True)
    monkeypatch.setattr(rate_limiter, "_REDIS_POOL", None)


def _modalities(dm, mp):
    table = ad.AnnData(
        np.array([[1, 2, 3], [4, 3, 2]], dtype=np.float32),
        obs=pd.DataFrame(
            {
                "sample_id": ["S1", "S2"],
                "condition": ["Control", "Treatment"],
                "platform": ["Illumina NovaSeq", "Illumina NovaSeq"],
                "sequencing_type": ["bulk", "bulk"],
            },
            index=["S1", "S2"],
        ),
        var=pd.DataFrame(index=["g1", "g2", "g3"]),
    )
    dm.store_modality("cells", table)
    dm.store_modality("other", table.copy())


def _records(dm, mp):
    from lobster.services.data_access.workspace_content_service import (
        ContentType,
        MetadataContent,
        WorkspaceContentService,
    )

    samples = [
        {
            "run_accession": f"SRR123456{i}",
            "experiment_accession": f"SRX123456{i}",
            "sample_accession": f"SRS123456{i}",
            "study_accession": "SRP123456",
            "bioproject": "PRJNA123456",
            "biosample": f"SAMN123456{i}",
            "library_strategy": "AMPLICON",
            "assay_type": "16s sequencing",
            "library_source": "METAGENOMIC",
            "library_selection": "PCR",
            "library_layout": "PAIRED",
            "organism_name": "Homo sapiens",
            "organism_taxid": "9606",
            "instrument": "ILLUMINA",
            "instrument_model": "Illumina MiSeq",
            "host": "Homo sapiens",
            "env_medium": "feces",
            "sample_type": "fecal",
            "sample_title": f"16S human fecal sample {i}",
            "public_url": f"https://example.test/SRR123456{i}.fastq.gz",
            "publication_entry_id": ENTRY,
        }
        for i in (1, 2)
    ]
    data = {"samples": samples}
    dm.metadata_store[KEY] = data
    WorkspaceContentService(dm).write_content(
        MetadataContent(
            identifier=KEY,
            content_type="sample_metadata",
            data=data,
            source="contract_fixture",
            cached_at="2026-12-01T00:00:00",
        ),
        ContentType.METADATA,
    )


def _queued(dm, mp):
    from lobster.core.schemas.publication_queue import PublicationQueueEntry

    _records(dm, mp)
    dm.publication_queue.add_entry(
        PublicationQueueEntry(
            entry_id=ENTRY,
            pmid="35042229",
            title="Synthetic microbiome study",
            status="handoff_ready",
            workspace_metadata_keys=[KEY],
        )
    )


def _paper(dm, mp):
    dm.metadata_store[PAPER] = {
        "identifier": PAPER,
        "title": "Synthetic metadata study",
        "abstract": "Two synthetic samples.",
        "source": "PubMed",
        "cached_at": "2026-12-01T00:00:00",
    }


def _paper_file(dm, mp):
    from lobster.services.data_access.workspace_content_service import (
        ContentType,
        PublicationContent,
        WorkspaceContentService,
    )

    _paper(dm, mp)
    WorkspaceContentService(dm).write_content(
        PublicationContent(**dm.metadata_store[PAPER]), ContentType.PUBLICATION
    )


def _llm_records(dm, mp):
    _records(dm, mp)
    (dm.workspace_path / "metadata" / f"{ENTRY}_metadata.json").write_text(
        json.dumps({"content": "Both synthetic participants have colorectal cancer."})
    )


def _mixed_records(dm, mp):
    _llm_records(dm, mp)
    samples = dm.metadata_store[KEY]["samples"]
    samples[0]["sample_title"] = "CRC patient donor_1"
    samples[1]["sample_title"] = "Healthy control donor_2"
    (dm.workspace_path / "metadata" / f"{ENTRY}_metadata.json").write_text(
        json.dumps(
            {
                "content": "We compare one colorectal cancer patient with one healthy control."
            }
        )
    )


def _vectors(dm, mp):
    use_fake_vector_service(
        mp,
        {
            "uberon": [("liver", "UBERON:0002107")],
            "mondo": [("colorectal cancer", "MONDO:0005575")],
        },
    )


def _contains(text):
    def check(reply, dm):
        assert text in reply, reply[:600]

    return check


def _one_unreplayed_step(dm, tool_name):
    """The queue write left one step of its own, which a replay does not run."""
    steps = [a for a in dm.provenance.activities if a["type"] == tool_name]
    assert len(steps) == 1, [a["type"] for a in dm.provenance.activities]
    ir = steps[0]["ir"]
    assert ir is not None and ir["replayable"] is False and ir["exportable"] is False


def _entry_processed(reply, dm):
    _one_unreplayed_step(dm, "process_metadata_entry")
    entry = dm.publication_queue.get_entry(ENTRY)
    assert entry.status == "completed", reply[:600]
    assert entry.handoff_status == "metadata_complete"
    samples = entry.harmonization_metadata["samples"]
    assert {sample["run_accession"] for sample in samples} == {
        "SRR1234561",
        "SRR1234562",
    }
    assert all(sample["publication_entry_id"] == ENTRY for sample in samples)


def _queue_processed(reply, dm):
    _one_unreplayed_step(dm, "process_metadata_queue")
    entry = dm.publication_queue.get_entry(ENTRY)
    assert entry.status == "completed", reply[:600]
    assert entry.handoff_status == "metadata_complete"
    saved = dm.workspace_path / "metadata" / "contract_aggregated.json"
    samples = json.loads(saved.read_text())["data"]["samples"]
    assert {sample["run_accession"] for sample in samples} == {
        "SRR1234561",
        "SRR1234562",
    }
    assert all(sample["publication_entry_id"] == ENTRY for sample in samples)
    assert samples == dm.metadata_store["contract_aggregated"]["samples"]


def _enriched(reply, dm):
    samples = dm.metadata_store[KEY]["samples"]
    assert len(samples) == 2 and all(sample["disease"] == "crc" for sample in samples)
    assert all(sample["disease_source"] == "manual_override" for sample in samples)
    saved = dm.workspace_path / "metadata" / f"{KEY}.json"
    stored = json.loads(saved.read_text())["data"]["samples"]
    assert all(sample["disease"] == "crc" for sample in stored)
    assert "100.0%" in reply


def _llm_enriched(reply, dm):
    samples = dm.metadata_store[KEY]["samples"]
    assert len(samples) == 2 and all(sample["disease"] == "crc" for sample in samples)
    assert all(sample["disease_source"] == "abstract_llm" for sample in samples)
    assert all(sample["disease_confidence"] == 0.95 for sample in samples)
    assert all(
        sample["disease_evidence"] == "Both participants have colorectal cancer."
        for sample in samples
    )
    saved = dm.workspace_path / "metadata" / f"{KEY}.json"
    assert json.loads(saved.read_text())["data"]["samples"] == samples
    assert "Final Coverage**: 100.0%" in reply


def _mixed_abstract_warning(reply, dm):
    assert (
        "disease label taken from the publication abstract and applied to all 2 samples; "
        "per-sample case/control status was not checked"
    ) in reply
    samples = dm.metadata_store[KEY]["samples"]
    assert len(samples) == 2
    assert all(sample["disease_source"] == "abstract_llm" for sample in samples)
    saved = dm.workspace_path / "metadata" / f"{KEY}.json"
    stored = json.loads(saved.read_text())["data"]["samples"]
    assert all(sample["disease_source"] == "abstract_llm" for sample in stored)


def _status_updated(reply, dm):
    _one_unreplayed_step(dm, "update_metadata_status")
    assert dm.publication_queue.get_entry(ENTRY).handoff_status == "metadata_complete"
    assert "metadata_complete" in reply


def _written(reply, dm):
    files = list((dm.workspace_path / "literature").glob("*35042229*.json"))
    assert len(files) == 1, reply[:600]
    assert json.loads(files[0].read_text())["title"] == "Synthetic metadata study"


@pytest.mark.contract
class TestMetadataAssistantContract(ToolContractTestMixin):
    agent_module = "lobster.agents.metadata_assistant.metadata_assistant"
    factory_name = "metadata_assistant"
    tool_contract_skips = {
        "map_cross_database_ids": Skip(
            SkipReason.NETWORK,
            "Executed by the Ensembl recorded case, including HTML, cut-body and 429 variants",
        ),
    }
    expected_tools = {
        "map_samples_by_id",
        "read_sample_metadata",
        "standardize_sample_metadata",
        "validate_dataset_content",
        "process_metadata_entry",
        "process_metadata_queue",
        "update_metadata_status",
        "enrich_samples_with_disease",
        "get_content_from_workspace",
        "write_to_workspace",
        "map_cross_database_ids",
        "filter_samples_by",
        "standardize_tissue_term",
        "standardize_disease_term",
    }

    def tool_cases(self):
        return [
            ToolCase(
                "map_samples_by_id",
                {
                    "source": "cells",
                    "target": "other",
                    "source_type": "modality",
                    "target_type": "modality",
                    "strategies": "exact",
                },
                _modalities,
                _contains("100.0%"),
            ),
            ToolCase(
                "read_sample_metadata",
                {
                    "source": "cells",
                    "source_type": "modality",
                    "return_format": "detailed",
                },
                _modalities,
                _contains("S1"),
            ),
            ToolCase(
                "standardize_sample_metadata",
                {
                    "source": "cells",
                    "source_type": "modality",
                    "target_schema": "transcriptomics",
                },
                _modalities,
                _contains("**Valid Samples:** 2"),
            ),
            ToolCase(
                "validate_dataset_content",
                {"source": "cells", "source_type": "modality", "expected_samples": 2},
                _modalities,
                _contains("Sample Count: 2 samples"),
            ),
            ToolCase(
                "process_metadata_entry", {"entry_id": ENTRY}, _queued, _entry_processed
            ),
            ToolCase(
                "process_metadata_queue",
                {"max_entries": 1, "output_key": "contract_aggregated"},
                _queued,
                _queue_processed,
            ),
            ToolCase(
                "update_metadata_status",
                {"entry_id": ENTRY, "handoff_status": "metadata_complete"},
                _queued,
                _status_updated,
            ),
            ToolCase(
                "enrich_samples_with_disease",
                {
                    "workspace_key": KEY,
                    "enrichment_mode": "manual",
                    "manual_mappings": json.dumps({ENTRY: "crc"}),
                },
                _records,
                _enriched,
            ),
            ToolCase(
                "enrich_samples_with_disease",
                {"workspace_key": KEY, "enrichment_mode": "llm_auto"},
                _llm_records,
                _llm_enriched,
                label="one-call abstract enrichment",
                model_replies=(
                    json.dumps(
                        {
                            "disease": "crc",
                            "confidence": 0.95,
                            "evidence": "Both participants have colorectal cancer.",
                        }
                    ),
                ),
            ),
            ToolCase(
                "enrich_samples_with_disease",
                {"workspace_key": KEY, "enrichment_mode": "hybrid"},
                _mixed_records,
                _mixed_abstract_warning,
                label="project-level abstract warning",
                model_replies=(
                    json.dumps(
                        {
                            "disease": "crc",
                            "confidence": 0.95,
                            "evidence": "The publication compares colorectal cancer with healthy controls.",
                        }
                    ),
                ),
            ),
            ToolCase(
                "get_content_from_workspace",
                {"identifier": PAPER},
                _paper_file,
                _contains(PAPER),
            ),
            ToolCase(
                "write_to_workspace",
                {"identifier": PAPER, "workspace": "literature"},
                _paper,
                _written,
            ),
            ToolCase(
                "filter_samples_by",
                {"workspace_key": KEY, "filter_criteria": "16S human fecal"},
                _records,
                _contains("**Filtered Samples**: 2"),
            ),
            ToolCase(
                "standardize_tissue_term",
                {"term": "liver"},
                _vectors,
                _contains("UBERON:0002107"),
            ),
            ToolCase(
                "standardize_disease_term",
                {"term": "colorectal cancer"},
                _vectors,
                _contains("MONDO:0005575"),
            ),
        ]

    def recorded_response_cases(self):
        return [
            RecordedResponseCase(
                "map_cross_database_ids",
                {
                    "ids": "ENSG00000141510",
                    "from_db": "Ensembl",
                    "to_db": "UniProtKB_AC-ID",
                },
                None,
                _contains("P04637"),
                [
                    RecordedResponse(
                        r"https://rest\.ensembl\.org/xrefs/id/ENSG00000141510",
                        RECORDED / "ensembl_tp53_xrefs.json",
                    )
                ],
            )
        ]

    def chain_cases(self):
        return [
            ChainCase(
                "write then list publication",
                _paper,
                [
                    ChainStep(
                        "write_to_workspace",
                        {"identifier": PAPER, "workspace": "literature"},
                        _written,
                    ),
                    ChainStep("get_content_from_workspace", {}, _contains("35042229")),
                ],
            )
        ]
