"""D8 figure contract for lobster-metadata (W8, step 5.5)."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_mixins import FigureContractTestMixin, FigureToolCase

MOD = "geo_gse0"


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
        },
        index=[f"GSM{i}" for i in range(n)],
    )
    dm.store_modality(MOD, ad.AnnData(X=rng.normal(size=(n, 5)), obs=obs))


def _reply(text):
    def check(reply, dm):
        assert (
            text.lower() in str(reply).lower()
        ), f"expected {text!r}: {str(reply)[:500]}"

    return check


@pytest.mark.contract
class TestMetadataAssistantFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.metadata_assistant.metadata_assistant"
    factory_name = "metadata_assistant"

    figure_contract_skips = {
        "enrich_samples_with_disease": "needs the disease ontology network service",
        "filter_samples_by": "needs a cached GEO metadata store (workspace_key)",
        "map_cross_database_ids": "needs the identifier mapping database",
        "standardize_tissue_term": "needs the ontology embedding model",
        "standardize_disease_term": "needs the ontology embedding model",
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
                _reply("standard"),
            ),
            FigureToolCase(
                "validate_dataset_content",
                {"source": MOD, "source_type": "modality"},
                _store,
                _reply("valid"),
            ),
        ]
