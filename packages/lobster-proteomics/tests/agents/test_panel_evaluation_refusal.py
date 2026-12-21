"""The refusal of evaluate_biomarker_panel states the limits it checks: at least 2
samples in each class and at least 10 labelled samples in all."""

import anndata as ad
import numpy as np
import pandas as pd


def _store(labels):
    def setup(dm):
        n = len(labels)
        adata = ad.AnnData(
            np.random.default_rng(0).normal(10, 1, (n, 4)),
            obs=pd.DataFrame({"group": labels}, index=[f"s{i}" for i in range(n)]),
            var=pd.DataFrame(index=[f"P{i}" for i in range(4)]),
        )
        dm.store_modality("prot", adata)

    return setup


def _evaluate(agent_tools, labels):
    _, call = agent_tools("biomarker", _store(labels))
    return call(
        "evaluate_biomarker_panel",
        modality_name="prot",
        target_column="group",
        proteins=["P0", "P1"],
        positive_class="b",
    )


def test_too_few_samples_in_all_is_named(agent_tools):
    text, status = _evaluate(agent_tools, ["a"] * 4 + ["b"] * 4)
    assert status == "error", text
    assert "8 labelled samples" in text, text
    assert "at least 10 labelled samples" in text, text
    assert "10 samples per class" not in text, text


def test_a_class_under_two_is_named(agent_tools):
    text, status = _evaluate(agent_tools, ["a"] * 11 + ["b"])
    assert status == "error", text
    assert "at least 2 samples in each class" in text, text
