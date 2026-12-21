"""Network tools of the differential expert on a recorded STRING reply: the
networkx guard (P-05, G-10) and inputs left unchanged (P-33); the DE reply on its
two thresholds (P-13)."""

import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.core.tool_contract.protocol import REFUSED_PREFIX

GENES = ["TP53", "MDM2", "CDKN1A", "ATM", "CHEK2", "BRCA1"] + [f"G{i}" for i in range(24)]
EDGES = [
    {
        "preferredName_A": a,
        "preferredName_B": b,
        "stringId_A": f"9606.{a}",
        "stringId_B": f"9606.{b}",
        "score": 0.9,
        "nscore": 0,
        "escore": 0.5,
        "tscore": 0.7,
    }
    for a, b in [("TP53", "MDM2"), ("TP53", "CDKN1A"), ("TP53", "ATM"), ("TP53", "CHEK2"), ("ATM", "CHEK2"), ("BRCA1", "ATM")]
]


class _FakeResponse:
    status_code = 200
    text = ""

    def json(self):
        return EDGES

    def raise_for_status(self):
        pass


@pytest.fixture
def de_tools(agent_tools, monkeypatch):
    import requests

    calls = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append(k.get("data")) or _FakeResponse())

    def setup(dm):
        rng = np.random.default_rng(5)
        X = rng.normal(22, 0.3, (10, len(GENES)))
        X[5:, :6] += 2.0
        obs = pd.DataFrame({"g": ["a"] * 5 + ["b"] * 5}, index=[f"s{i}" for i in range(10)])
        dm.store_modality("prot", ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=GENES)))

    dm, call = agent_tools("de", setup)
    text, status = call("find_differential_proteins", modality_name="prot", group_column="g", platform_type="mass_spec")
    assert status == "success", text
    de_name = [m for m in dm.list_modalities() if m != "prot"][-1]
    return dm, call, de_name, calls, text


def test_string_without_networkx_refuses(de_tools, monkeypatch):
    """P-05 / G-10: without networkx the tool refuses and names the extra."""
    dm, call, de_name, calls, _ = de_tools
    monkeypatch.setitem(sys.modules, "networkx", None)
    text, status = call("run_string_network_analysis", modality_name=de_name)
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "network-analysis" in text
    assert calls == []


def test_string_and_ksea_leave_the_input_unchanged(de_tools):
    """P-33: results go to the new modality only."""
    pytest.importorskip("networkx")
    dm, call, de_name, _, _ = de_tools
    before = dm.get_modality(de_name)
    keys, x_before = set(before.uns.keys()), np.asarray(before.X).copy()
    text, status = call("run_string_network_analysis", modality_name=de_name)
    assert status == "success", text
    assert "**Hub Proteins" in text
    after = dm.get_modality(de_name)
    assert set(after.uns.keys()) == keys
    np.testing.assert_array_equal(np.asarray(after.X), x_before)
    text, status = call("run_kinase_enrichment", modality_name=de_name)
    assert status == "success", text
    after = dm.get_modality(de_name)
    assert set(after.uns.keys()) == keys


def test_concordance_keeps_input_and_category(agent_tools):
    """P-33: concordance stores its own result; the input is unchanged."""
    rng = np.random.default_rng(1)
    names = [f"P{i}" for i in range(8)]
    X = rng.normal(20, 1, (8, 8))
    obs = pd.DataFrame(index=[f"s{i}" for i in range(8)])

    def setup(dm):
        dm.store_modality("a", ad.AnnData(X=X.copy(), obs=obs, var=pd.DataFrame(index=names)))
        dm.store_modality("b", ad.AnnData(X=X + rng.normal(0, 0.2, X.shape), obs=obs, var=pd.DataFrame(index=names)))

    dm, call = agent_tools("proteomics", setup)
    text, status = call("assess_cross_platform_concordance", modality_name_1="a", modality_name_2="b")
    assert status == "success", text
    assert "cross_platform_concordance" not in dm.get_modality("a").uns
    assert dm.get_modality("a_concordance").uns["cross_platform_concordance"]["n_matching_samples"] == 8


def test_de_reply_states_the_fdr_scope(de_tools):
    """P-13: the reply says the FDR applies to the p-value cut only."""
    reply = de_tools[4]
    assert "applies to the p-value cut only" in reply
    assert "does not hold" in reply
