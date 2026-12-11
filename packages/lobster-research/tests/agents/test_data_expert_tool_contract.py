"""Executed data-management and filesystem tool contracts."""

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

RECORDED = Path(__file__).resolve().parents[1] / "fixtures" / "recorded"
GSE = "GSE900000000001"
DOWNLOADED = "geo_gse900000000001_transcriptomics_bulk"


@pytest.fixture(autouse=True)
def no_shared_redis(monkeypatch):
    from lobster.tools import rate_limiter

    monkeypatch.setattr(rate_limiter, "_POOL_INITIALIZED", True)
    monkeypatch.setattr(rate_limiter, "_REDIS_POOL", None)


def _queued_download(dm, mp):
    from lobster.core.schemas.download_queue import DownloadQueueEntry

    dm.metadata_store[GSE] = {
        "metadata": {
            "title": "Synthetic gene count matrix",
            "platforms": {"GPL11154": {"title": "Illumina HiSeq 2000"}},
            "samples": {
                "GSM900000000001": {
                    "title": "Synthetic A",
                    "characteristics_ch1": ["condition: first"],
                },
                "GSM900000000002": {
                    "title": "Synthetic B",
                    "characteristics_ch1": ["condition: second"],
                },
            },
            "supplementary_file": ["https://example.test/synthetic_gene_counts.tsv"],
        },
        "strategy_config": {},
    }
    dm.download_queue.add_entry(
        DownloadQueueEntry(
            entry_id="synthetic_download", dataset_id=GSE, database="geo"
        )
    )


def _downloaded(reply, dm):
    assert "Download completed successfully" in reply, reply[:400]
    assert dm.list_modalities() == [DOWNLOADED]
    expected = np.array([[1, 2, 5, 2], [3, 4, 6, 5]], dtype=np.float32)
    np.testing.assert_array_equal(dm.get_modality(DOWNLOADED).X, expected)
    saved = dm.data_dir / f"{DOWNLOADED}_raw.h5ad"
    np.testing.assert_array_equal(ad.read_h5ad(saved).X, expected)
    assert dm.download_queue.get_entry("synthetic_download").status == "completed"
    download_steps = [
        step
        for step in dm.provenance.activities
        if step["type"]
        in {
            "execute_download_from_queue",
            "download_geo_dataset_strategic",
            "download_orchestrator.execute_download",
        }
    ]
    assert len(download_steps) == 1
    assert download_steps[0]["type"] == "execute_download_from_queue"
    assert download_steps[0]["ir"] is not None
    assert (
        download_steps[0]["ir"]["execution_context"]["data_requirement"]
        == "gene_counts"
    )
    assert list(dm.get_modality(DOWNLOADED).obs["source_sample_id"]) == [
        "GSM900000000001",
        "GSM900000000002",
    ]


def _table(prefix="c"):
    return ad.AnnData(
        X=np.array([[1, 2, 3], [4, 3, 2], [2, 5, 1]], dtype=np.float32),
        obs=pd.DataFrame(
            {"condition": ["control", "treated", "treated"]},
            index=[f"{prefix}{i}" for i in range(3)],
        ),
        var=pd.DataFrame(index=["g1", "g2", "g3"]),
    )


def _stored(dm, mp):
    dm.store_modality("cells", _table())


def _two_tables(dm, mp):
    _stored(dm, mp)
    dm.store_modality("other", _table("d"))


def _local_file(dm, mp):
    _table().write_h5ad(dm.workspace_path / "input.h5ad")


def _text_file(dm, mp):
    (dm.workspace_path / "notes.txt").write_text("study fixture\n")


def _contains(expected):
    def check(reply, dm):
        assert expected in reply, reply[:400]

    return check


def _loaded(reply, dm):
    assert "loaded" in dm.list_modalities(), reply[:400]
    assert dm.get_modality("loaded").shape == (3, 3)
    np.testing.assert_array_equal(dm.get_modality("loaded").X, _table().X)


def _saved(reply, dm):
    saved = dm.data_dir / "saved.h5ad"
    assert saved.is_file(), reply[:400]
    np.testing.assert_array_equal(ad.read_h5ad(saved).X, dm.get_modality("cells").X)


def _removed(reply, dm):
    assert dm.list_modalities() == [], reply[:400]
    assert "Removed Modality: cells" in reply


def _concatenated(reply, dm):
    joined = dm.get_modality("joined")
    assert joined.shape == (6, 3), reply[:400]
    np.testing.assert_array_equal(joined.X, np.concatenate([_table().X, _table().X]))
    assert "kept 3 of 3 genes" in reply


def _file_written(reply, dm):
    assert (dm.workspace_path / "written.txt").read_text() == "saved study\n"


@pytest.mark.contract
class TestDataExpertToolContract(ToolContractTestMixin):
    agent_module = "lobster.agents.data_expert.data_expert"
    factory_name = "data_expert"
    tool_contract_skips = {
        "execute_download_from_queue": Skip(
            SkipReason.NETWORK,
            "Executed by the real GEO recorded case, including HTML, cut-body and 429 variants",
        ),
    }
    expected_tools = {
        "execute_download_from_queue",
        "concatenate_samples",
        "get_queue_status",
        "list_available_modalities",
        "get_modality_details",
        "load_modality",
        "remove_modality",
        "save_modality",
        "validate_modality_compatibility",
        "get_adapter_info",
        "list_files",
        "read_file",
        "write_file",
        "glob_files",
        "grep_files",
        "shell_execute",
    }

    def tool_cases(self):
        return [
            ToolCase("get_queue_status", {}, None, _contains("Queue")),
            ToolCase("list_available_modalities", {}, _stored, _contains("cells")),
            ToolCase(
                "get_modality_details",
                {"modality_name": "cells"},
                _stored,
                _contains("3 obs"),
            ),
            ToolCase(
                "remove_modality",
                {"modality_name": "cells"},
                _stored,
                _removed,
                removes=("cells",),
            ),
            ToolCase(
                "save_modality",
                {"modality_name": "cells", "filename": "saved.h5ad"},
                _stored,
                _saved,
            ),
            ToolCase(
                "validate_modality_compatibility",
                {"modality_names": ["cells", "other"]},
                _two_tables,
                _contains("Shared variables: 3"),
            ),
            ToolCase(
                "load_modality",
                {
                    "modality_name": "loaded",
                    "file_path": "input.h5ad",
                    "adapter": "transcriptomics_single_cell",
                },
                _local_file,
                _loaded,
            ),
            ToolCase("get_adapter_info", {}, None, _contains("h5ad")),
            ToolCase(
                "concatenate_samples",
                {
                    "sample_modalities": ["cells", "other"],
                    "output_modality_name": "joined",
                    "save_to_file": False,
                },
                _two_tables,
                _concatenated,
                new_row_axis="Union of cells from both source modalities; neither input is modified",
            ),
            ToolCase("list_files", {"path": "."}, _text_file, _contains("notes.txt")),
            ToolCase(
                "read_file",
                {"path": "notes.txt"},
                _text_file,
                _contains("study fixture"),
            ),
            ToolCase(
                "write_file",
                {"path": "written.txt", "content": "saved study\n"},
                None,
                _file_written,
            ),
            ToolCase(
                "glob_files",
                {"pattern": "*.txt", "path": "."},
                _text_file,
                _contains("notes.txt"),
            ),
            ToolCase(
                "grep_files",
                {"pattern": "study", "path": ".", "glob": "*.txt"},
                _text_file,
                _contains("study fixture"),
            ),
            ToolCase(
                "shell_execute",
                {"command": "printf 'fixture-shell\\n'"},
                None,
                _contains("fixture-shell"),
            ),
        ]

    def recorded_response_cases(self):
        return [
            RecordedResponseCase(
                "execute_download_from_queue",
                {"entry_id": "synthetic_download", "data_requirement": "gene_counts"},
                _queued_download,
                _downloaded,
                [
                    RecordedResponse(
                        r"https://example\.test/synthetic_gene_counts\.tsv",
                        RECORDED / "synthetic_gene_counts.tsv",
                        content_type="text/tab-separated-values",
                    )
                ],
                failure_writes=(".lobster/queues/download_queue.jsonl",),
                model_replies=(
                    json.dumps(
                        {
                            "modality": "bulk_rna",
                            "confidence": 1.0,
                            "is_supported": True,
                            "compatibility_reason": "Synthetic bulk gene-count matrix",
                            "detected_signals": [
                                "gene-count matrix",
                                "Illumina HiSeq 2000",
                            ],
                            "suggestions": [],
                        }
                    ),
                ),
            )
        ]

    def chain_cases(self):
        return [
            ChainCase(
                "load then inspect",
                _local_file,
                [
                    ChainStep(
                        "load_modality",
                        {
                            "modality_name": "loaded",
                            "file_path": "input.h5ad",
                            "adapter": "transcriptomics_single_cell",
                        },
                    ),
                    ChainStep(
                        "get_modality_details",
                        {"modality_name": "loaded"},
                        _contains("3 obs"),
                    ),
                ],
            ),
        ]
