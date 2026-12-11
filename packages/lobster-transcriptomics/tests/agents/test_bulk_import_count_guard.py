"""import_bulk_counts refuses tables that hold TPM/CPM, log values or negatives."""

import numpy as np
import pandas as pd
import pytest

from lobster.agents.transcriptomics.transcriptomics_expert import transcriptomics_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.provenance_replay import factory_tools

MODULE = "lobster.agents.transcriptomics.transcriptomics_expert"
GENES = [f"ENSG{i:011d}" for i in range(200)]
SAMPLES = [f"S{i}" for i in range(4)]


def _counts():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.negative_binomial(5, 0.1, size=(len(GENES), len(SAMPLES))) + 1,
        index=GENES,
        columns=SAMPLES,
    )


def _tables():
    counts = _counts().astype(float)
    tpm = counts / counts.sum() * 1e6
    log = np.log2(counts + 1)
    negative = counts.copy()
    negative.iloc[0, 0] = -3
    estimated = counts + 0.37
    return {
        "tpm": tpm,
        "cpm_whole": (counts / counts.sum() * 1e6).round(0) + 0.5,
        "log": log,
        "negative": negative,
        "raw": counts.astype(int),
        "estimated": estimated,
    }


def _import(tmp_path, table):
    path = tmp_path / "counts.csv"
    table.to_csv(path)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    tools = factory_tools(transcriptomics_expert, MODULE, dm)
    reply = tools["import_bulk_counts"].invoke(
        {"modality_name": "bulk", "file_path": str(path)}
    )
    return dm, reply


@pytest.mark.parametrize(
    "kind, reason",
    [
        ("tpm", "TPM/CPM"),
        ("cpm_whole", "TPM/CPM"),
        ("log", "log"),
        ("negative", "negative"),
    ],
)
def test_values_that_are_not_counts_are_refused(tmp_path, kind, reason):
    dm, reply = _import(tmp_path, _tables()[kind])

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert reason in refusal.why, reply
    assert "raw count matrix" in refusal.next_step
    assert set(refusal.valid_values) == {"raw", "estimated"}
    assert "bulk" not in dm.list_modalities()
    assert not dm.provenance.activities


@pytest.mark.parametrize("kind", ["raw", "estimated"])
def test_raw_and_estimated_counts_import(tmp_path, kind):
    table = _tables()[kind]
    dm, reply = _import(tmp_path, table)

    assert parse_tool_error(reply) is None, reply
    np.testing.assert_allclose(dm.get_modality("bulk").X, table.T.to_numpy(), rtol=1e-6)
