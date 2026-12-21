"""load_plink refuses an empty path instead of failing inside pathlib."""

import pytest

from lobster.agents.genomics.genomics_expert import genomics_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import REFUSED_PREFIX
from lobster.testing.provenance_replay import factory_tools


@pytest.mark.parametrize("path", ["", "   "])
def test_empty_path_refuses(tmp_path, path):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    tools = factory_tools(
        genomics_expert, "lobster.agents.genomics.genomics_expert", dm
    )

    reply = tools["load_plink"].invoke({"file_path": path, "modality_name": "p"})

    assert reply.startswith(REFUSED_PREFIX), reply
    assert ".bed" in reply, reply
