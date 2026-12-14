"""A panel refusal names the real class labels and the columns that would work,
not the encoded numbers 0, 1, 2."""

import anndata as ad
import numpy as np
import pandas as pd


def _samples(dm):
    rng = np.random.default_rng(0)
    obs = pd.DataFrame(
        {
            "stage": ["I"] * 12 + ["II"] * 11 + ["III"] * 9,
            "responder": ["yes"] * 16 + ["no"] * 16,
            "site": ["A"] * 29 + ["B"] * 3,
        },
        index=[f"s{i}" for i in range(32)],
    )
    adata = ad.AnnData(
        rng.normal(10, 1, (32, 6)),
        obs=obs,
        var=pd.DataFrame(index=[f"P{i}" for i in range(6)]),
    )
    dm.store_modality("prot", adata)


def test_three_classes_name_the_labels_and_the_usable_columns(agent_tools):
    _, call = agent_tools("biomarker", _samples)
    text, status = call(
        "select_biomarker_panel", modality_name="prot", target_column="stage"
    )
    assert status == "error", text
    assert "I (12), II (11), III (9)" in text, text
    valid = text.split("Valid values:")[1]
    assert "responder" in valid and "0" not in valid, text


def test_a_small_class_names_its_size_and_the_usable_columns(agent_tools):
    _, call = agent_tools("biomarker", _samples)
    text, status = call(
        "select_biomarker_panel", modality_name="prot", target_column="site"
    )
    assert status == "error", text
    assert "A (29), B (3)" in text, text
    valid = text.split("Valid values:")[1]
    assert "responder" in valid and "site" not in valid and "0" not in valid, text
