"""load_modality forwards an explicit transpose to the adapter and leaves None to it."""

import sys
from pathlib import Path

import pytest

from lobster.core.runtime.data_manager import DataManagerV2

sys.path.insert(0, str(Path(__file__).parent))
from research_agent_tools import agent_tools, call  # noqa: E402


@pytest.mark.parametrize("transpose", [True, False, None])
def test_transpose_reaches_the_adapter_only_when_given(tmp_path, transpose):
    path = tmp_path / "counts.csv"
    path.write_text("gene,s1,s2,s3\nENSG00000000001,1,2,3\nENSG00000000002,4,5,6\n")
    dm = DataManagerV2(workspace_path=tmp_path, auto_scan=False)
    adapter = dm.adapters["transcriptomics_bulk"]
    real = adapter.from_source
    seen = []

    def recording(source, **kwargs):
        seen.append(kwargs)
        return real(source, **kwargs)

    adapter.from_source = recording
    args = {
        "modality_name": "counts",
        "file_path": str(path),
        "adapter": "transcriptomics_bulk",
    }
    if transpose is not None:
        args["transpose"] = transpose
    with agent_tools(dm, "data_expert_agent") as tools:
        text, status = call(tools["load_modality"], **args)

    assert status == "success", text
    [kwargs] = seen
    [activity] = [a for a in dm.provenance.activities if a["type"] == "load_modality"]
    if transpose is None:
        assert "transpose" not in kwargs
        assert "transpose" not in activity["parameters"]
    else:
        assert kwargs["transpose"] is transpose
        # The existing HDF-safe activity serializer stores booleans as text.
        assert activity["parameters"]["transpose"] == str(transpose)
        expected = (3, 2) if transpose else (2, 3)
        assert dm.modalities["counts"].shape == expected
