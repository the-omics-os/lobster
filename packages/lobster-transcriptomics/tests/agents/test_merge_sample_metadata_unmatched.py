"""merge_sample_metadata refuses a sheet that leaves many samples, or a group, unmatched."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.agents.transcriptomics.transcriptomics_expert import transcriptomics_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.provenance_replay import factory_tools

MODULE = "lobster.agents.transcriptomics.transcriptomics_expert"


def _session(tmp_path, samples):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality(
        "bulk",
        ad.AnnData(
            np.ones((len(samples), 3)),
            obs=pd.DataFrame(index=samples),
            var=pd.DataFrame(index=["g1", "g2", "g3"]),
        ),
    )
    return dm, factory_tools(transcriptomics_expert, MODULE, dm)


def _merge(tmp_path, dm, tools, sheet):
    path = tmp_path / "sheet.csv"
    sheet.to_csv(path, index=False)
    activities = len(dm.provenance.activities)
    reply = tools["merge_sample_metadata"].invoke(
        {"modality_name": "bulk", "metadata_file": str(path), "sample_id_column": "sample"}
    )
    return reply, len(dm.provenance.activities) - activities


def _cases():
    many = [f"s{i}" for i in range(10)]
    many_sheet = pd.DataFrame(
        {"sample": many[:7] + ["S7", "S8", "S9"], "condition": ["a", "b"] * 5}
    )
    groups = [f"a_{i}" for i in range(9)] + [f"b_{i}" for i in range(8)] + ["c_1", "c_2", "c_3"]
    group_sheet = pd.DataFrame(
        {
            "sample": groups[:17] + ["C-1", "C-2", "C-3"],
            "condition": ["a"] * 9 + ["b"] * 8 + ["c"] * 3,
        }
    )
    return {"over_20_percent": (many, many_sheet), "whole_group": (groups, group_sheet)}


@pytest.mark.parametrize("case", ["over_20_percent", "whole_group"])
def test_a_sheet_that_misses_samples_is_refused(tmp_path, case):
    samples, sheet = _cases()[case]
    dm, tools = _session(tmp_path, samples)

    reply, logged = _merge(tmp_path, dm, tools, sheet)

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "check the sample id column" in refusal.next_step.lower()
    assert set(refusal.valid_values) == {"sample", "condition"}
    assert "condition" not in dm.get_modality("bulk").obs
    assert logged == 0


@pytest.mark.parametrize(
    "sheet_samples, condition, unmatched",
    [
        # s9 is unmatched (10 %), and no group of the sheet is missing.
        ([f"s{i}" for i in range(9)], ["a", "b"] * 4 + ["a"], 1),
        # Every sample matched; group "d" lists samples this modality does not hold.
        ([f"s{i}" for i in range(10)] + ["x1", "x2"], ["a", "b"] * 5 + ["d", "d"], 0),
    ],
    ids=["few_unmatched", "larger_sheet"],
)
def test_a_few_unmatched_samples_or_a_larger_sheet_still_merge(
    tmp_path, sheet_samples, condition, unmatched
):
    samples = [f"s{i}" for i in range(10)]
    dm, tools = _session(tmp_path, samples)
    sheet = pd.DataFrame({"sample": sheet_samples, "condition": condition})

    reply, logged = _merge(tmp_path, dm, tools, sheet)

    assert parse_tool_error(reply) is None, reply
    assert f"- Samples unmatched: {unmatched}" in reply
    assert dm.get_modality("bulk").obs["condition"].notna().sum() == 10 - unmatched
    assert logged == 1
