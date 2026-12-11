"""Biomarker tools: honest evaluation of a panel (P-02, P-17), an empty selection
(P-24), a three-class target (P-25), a named positive class (P-26) and the
samples-per-class guard (G-05)."""

import anndata as ad
import numpy as np
import pandas as pd

from lobster.core.tool_contract.protocol import REFUSED_PREFIX


def _noise(n=40, n_proteins=300, seed=0, labels=None):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame(
        {"group": labels if labels is not None else rng.integers(0, 2, n)},
        index=[f"s{i}" for i in range(n)],
    )
    x = rng.normal(0, 1, (n, n_proteins))
    return ad.AnnData(x, obs=obs, var=pd.DataFrame(index=[f"P{i}" for i in range(n_proteins)]))


def _selected(modality_name="noise", seed=0, **kw):
    def setup(dm):
        a = _noise(seed=seed, **kw)
        a.uns["biomarker_panel"] = {
            "method_results": {},
            "final_panel": [f"P{i}" for i in range(5)],
            "n_features": 5,
            "methods_used": ["lasso", "stability"],
            "target_column": "group",
        }
        dm.store_modality(modality_name, a)

    return setup


def test_panel_auc_on_noise_is_near_chance(agent_tools):
    """P-02: a panel chosen on all samples scores high on pure noise; selecting
    inside each fold must bring the AUC back to chance."""
    aucs = []
    for seed in range(10):
        dm, call = agent_tools("biomarker", _selected(seed=seed))
        text, status = call(
            "evaluate_biomarker_panel", modality_name="noise", target_column="group"
        )
        assert status == "success", text
        line = next(ln for ln in text.splitlines() if "In-fold selection AUC" in ln)
        aucs.append(float(line.split("AUC: ")[1].split()[0]))
    assert np.mean(aucs) < 0.65, aucs


def test_panel_reply_reports_ci(agent_tools):
    """P-17: the reply gives mean +/- SD over folds and a 95% CI of the pooled AUC."""
    dm, call = agent_tools("biomarker", _selected())
    text, status = call("evaluate_biomarker_panel", modality_name="noise", target_column="group")
    assert status == "success", text
    assert "95% CI" in text
    assert "+/-" in text


def test_empty_selection_gives_empty_panel(agent_tools):
    """P-24: a selection that finds nothing returns an empty panel and says so."""
    def setup(dm):
        # constant proteins: no method selects anything
        a = _noise()
        a.X[:] = 1.0
        dm.store_modality("flat", a)

    dm, call = agent_tools("biomarker", setup)
    text, status = call("select_biomarker_panel", modality_name="flat", target_column="group", methods="stability")
    assert status == "success", text
    panel = dm.get_modality("flat_panel_selected").uns["biomarker_panel"]["final_panel"]
    assert panel == []
    assert "**Selected Panel** (0 proteins)" in text


def test_multiclass_target_refuses(agent_tools):
    """P-25 / G-07: a three-class target is refused, not reported with AUC 0.5."""
    labels = np.array([0, 1, 2] * 13 + [0])
    dm, call = agent_tools("biomarker", _selected(labels=labels))
    text, status = call("evaluate_biomarker_panel", modality_name="noise", target_column="group")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "0, 1, 2" in text
    assert "0.5" not in text.split("Next step")[0]


def test_positive_class_is_named(agent_tools):
    """P-26 / G-06: labels that are not 0 and 1 need positive_class."""
    labels = np.array(["control", "case"] * 20)
    dm, call = agent_tools("biomarker", _selected(labels=labels))
    text, status = call("evaluate_biomarker_panel", modality_name="noise", target_column="group")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "positive_class" in text
    text, status = call(
        "evaluate_biomarker_panel",
        modality_name="noise",
        target_column="group",
        positive_class="case",
    )
    assert status == "success", text
    assert "Positive class: case" in text


def test_few_samples_per_class_refuses(agent_tools):
    """G-05: fewer than 10 samples in the smaller class refuses the panel selection."""
    labels = np.array([0] * 35 + [1] * 5)
    def setup(dm):
        dm.store_modality("small", _noise(labels=labels))

    dm, call = agent_tools("biomarker", setup)
    text, status = call("select_biomarker_panel", modality_name="small", target_column="group")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "10" in text
