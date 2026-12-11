"""load_vcf and load_plink read a bare file name from the workspace.

The workspace file tools list names relative to the workspace; the loaders read
them there first, then in the working directory, from any working directory.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sgkit")

from lobster.agents.genomics.genomics_expert import genomics_expert  # noqa: E402
from lobster.core import session_inputs  # noqa: E402
from lobster.core.runtime.data_manager import DataManagerV2  # noqa: E402
from lobster.testing.provenance_replay import factory_tools  # noqa: E402

MINI_VCF = Path(__file__).resolve().parents[1] / "fixtures" / "mini.vcf"


@pytest.fixture
def elsewhere(tmp_path, monkeypatch):
    """A data manager whose workspace is not the working directory."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    return dm, factory_tools(
        genomics_expert, "lobster.agents.genomics.genomics_expert", dm
    )


def test_load_vcf_reads_a_bare_name_from_the_workspace(elsewhere):
    dm, t = elsewhere
    target = dm.workspace_path / "variants.vcf"
    shutil.copy(MINI_VCF, target)
    reply = t["load_vcf"].invoke({"file_path": "variants.vcf", "modality_name": "m"})
    assert "Successfully loaded VCF file: 'm'" in reply, reply
    assert dm.get_modality("m").n_obs == 4
    # The file read is the file the export guard knows.
    assert session_inputs.is_input(dm.workspace_path, target)


def test_load_plink_reads_a_bare_prefix_from_the_workspace(elsewhere):
    bed_reader = pytest.importorskip("bed_reader")
    dm, t = elsewhere
    n, m = 6, 4
    genotypes = (
        np.random.default_rng(3).binomial(2, 0.3, size=(n, m)).astype(np.float32)
    )
    bed_reader.to_bed(
        str(dm.workspace_path / "study.bed"),
        genotypes,
        properties={
            "iid": [f"s{i}" for i in range(n)],
            "sid": [f"rs{j}" for j in range(m)],
            "chromosome": ["1"] * m,
            "bp_position": [1000 * (j + 1) for j in range(m)],
            "allele_1": ["A"] * m,
            "allele_2": ["G"] * m,
        },
    )
    reply = t["load_plink"].invoke({"file_path": "study", "modality_name": "p"})
    assert "p" in dm.list_modalities(), reply
    assert dm.get_modality("p").shape == (n, m)
    assert session_inputs.is_input(dm.workspace_path, dm.workspace_path / "study.bed")
