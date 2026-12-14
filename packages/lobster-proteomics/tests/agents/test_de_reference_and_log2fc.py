"""find_differential_proteins: a named reference group sets the sign of log2FC,
and the fold-change cut-off can be given in log2.

Without a reference, the comparison order follows the order in which the groups
first appear in the data, so the sign of log2FC depends on the sample order.
"""

import anndata as ad
import numpy as np
import pandas as pd

from lobster.core.tool_contract.protocol import REFUSED_PREFIX


def _control_first(dm):
    """12 samples on a log2 scale, controls first. P0 is 4x (log2 +2) higher in
    disease, P1 is 1.5x (log2 +0.6) higher, the other proteins are noise."""
    rng = np.random.default_rng(0)
    X = rng.normal(20, 0.3, (12, 50))
    X[6:, 0] += 2.0
    X[6:, 1] += 0.6
    obs = pd.DataFrame(
        {"condition": ["control"] * 6 + ["disease"] * 6},
        index=[f"S{i}" for i in range(12)],
    )
    var = pd.DataFrame(index=[f"P{i}" for i in range(50)])
    dm.store_modality("prot", ad.AnnData(X=X, obs=obs, var=var))


def _de(agent_tools, **args):
    dm, call = agent_tools("de", _control_first)
    return call(
        "find_differential_proteins",
        modality_name="prot",
        group_column="condition",
        method="t_test",
        **args,
    )


def test_reference_group_puts_disease_up(agent_tools):
    text, status = _de(agent_tools, reference_group="control")
    assert status == "success", text
    up = text[text.index("**Top Upregulated Proteins:**") :]
    up = up[: up.index("\n\n")]
    assert "- P0: log2FC=2." in up and "(disease_vs_control)" in up, text
    assert "Reference group: control" in text


def test_unknown_reference_group_refuses(agent_tools):
    text, status = _de(agent_tools, reference_group="healthy")
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
    assert "control" in text and "disease" in text


def test_log2fc_threshold_is_log2(agent_tools):
    # log2FC >= 1 means at least 2x: P0 (4x) passes, P1 (about 1.8x as measured) does not.
    text, status = _de(agent_tools, reference_group="control", log2fc_threshold=1.0)
    assert status == "success", text
    assert "- Significant proteins: 1\n" in text, text


def test_fold_change_threshold_keeps_its_linear_meaning(agent_tools):
    # 1.5x is log2 0.585: P0 and P1 both pass, as before (no new parameter).
    text, status = _de(agent_tools, fold_change_threshold=1.5)
    assert status == "success", text
    assert "- Significant proteins: 2\n" in text, text


def test_both_thresholds_refuse(agent_tools):
    text, status = _de(
        agent_tools,
        reference_group="control",
        fold_change_threshold=1.5,
        log2fc_threshold=1.0,
    )
    assert status == "error" and text.startswith(REFUSED_PREFIX), text
