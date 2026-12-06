"""D8 figure contract for lobster-research (W8, step 5.5)."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_mixins import FigureContractTestMixin, FigureToolCase

MOD_A = "sample_a"
MOD_B = "sample_b"


def _store_two(dm, monkeypatch):
    rng = np.random.default_rng(0)
    obs_a = pd.DataFrame({"batch": ["a"] * 5}, index=[f"a{i}" for i in range(5)])
    obs_b = pd.DataFrame({"batch": ["b"] * 5}, index=[f"b{i}" for i in range(5)])
    dm.store_modality(MOD_A, ad.AnnData(X=rng.normal(size=(5, 4)), obs=obs_a))
    dm.store_modality(MOD_B, ad.AnnData(X=rng.normal(size=(5, 4)), obs=obs_b))


def _store_h5ad(dm, monkeypatch):
    rng = np.random.default_rng(1)
    a = ad.AnnData(
        X=rng.normal(size=(6, 4)),
        obs=pd.DataFrame(
            {"group": ["a"] * 3 + ["b"] * 3}, index=[f"s{i}" for i in range(6)]
        ),
    )
    a.write_h5ad(dm.workspace_path / "mini.h5ad")


def _reply(text):
    def check(reply, dm):
        assert (
            text.lower() in str(reply).lower()
        ), f"expected {text!r}: {str(reply)[:500]}"

    return check


@pytest.mark.contract
class TestDataExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.data_expert.data_expert"
    factory_name = "data_expert"

    figure_contract_skips = {
        "execute_download_from_queue": "needs a queued download entry and network access",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "load_modality",
                {
                    "file_path": "mini.h5ad",
                    "adapter": "transcriptomics_single_cell",
                    "modality_name": "loaded",
                },
                _store_h5ad,
                _reply("loaded"),
            ),
            FigureToolCase(
                "concatenate_samples",
                {"sample_modalities": [MOD_A, MOD_B]},
                _store_two,
                _reply("concatenat"),
            ),
            FigureToolCase(
                "validate_modality_compatibility",
                {"modality_names": [MOD_A, MOD_B]},
                _store_two,
                _reply("compatib"),
            ),
        ]
