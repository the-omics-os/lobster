"""load_vcf refuses a sample name the file does not have and lists the names it has."""

import shutil
from pathlib import Path

import pytest

from lobster.agents.genomics.genomics_expert import genomics_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import REFUSED_PREFIX
from lobster.testing.provenance_replay import factory_tools

pytest.importorskip("cyvcf2")

MINI_VCF = Path(__file__).resolve().parents[1] / "fixtures" / "mini.vcf"


def test_unknown_sample_refuses_with_the_file_samples(tmp_path):
    vcf = tmp_path / "mini.vcf"
    shutil.copy(MINI_VCF, vcf)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    tools = factory_tools(
        genomics_expert, "lobster.agents.genomics.genomics_expert", dm
    )

    reply = tools["load_vcf"].invoke(
        {"file_path": str(vcf), "modality_name": "m", "samples": "S1,S9"}
    )

    assert reply.startswith(REFUSED_PREFIX), reply
    assert "S9" in reply and "Valid values: S1, S2, S3, S4" in reply, reply
    assert "m" not in dm.list_modalities()
