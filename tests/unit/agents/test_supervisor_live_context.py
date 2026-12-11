"""The supervisor describes what exists now, and describing it changes nothing:
no modality is loaded to list it, and only created agents and the tools they
bind are named."""

import re

import anndata as ad
import numpy as np
import pytest

from lobster.agents import supervisor
from lobster.config.agent_registry import get_worker_agents
from lobster.config.aquadif import AquadifCategory
from lobster.config.supervisor_config import SupervisorConfig
from lobster.core.backends.h5ad_modality_backend import H5ADModalityBackend
from lobster.core.runtime.data_manager import DataManagerV2


def _matrix(n_obs, n_vars):
    return ad.AnnData(np.ones((n_obs, n_vars), dtype=np.float32))


def test_describing_the_data_loads_and_dirties_nothing(tmp_path, monkeypatch):
    dm = DataManagerV2(workspace_path=tmp_path / "ws", enable_provenance=False)
    _matrix(3, 2).write_h5ad(tmp_path / "backed.h5ad")
    dm.modalities["backed"] = ad.read_h5ad(tmp_path / "backed.h5ad", backed="r")
    dm.store_modality("spilled", _matrix(4, 2))
    dm.store_modality("resident", _matrix(1, 1))
    assert dm._spill_modality("spilled") is not None
    backend = H5ADModalityBackend(tmp_path / "backend")
    backend.ingest_anndata("cold", _matrix(6, 5))
    dm._modality_backend = backend
    monkeypatch.setattr(dm, "get_modality", lambda name: pytest.fail("loaded"))
    before = (set(dm.modalities), dict(dm._modality_spilled), set(dm._modality_dirty))

    block = supervisor.build_session_context(dm, SupervisorConfig())

    assert (set(dm.modalities), dict(dm._modality_spilled)) == before[:2]
    assert set(dm._modality_dirty) == before[2]
    assert dm.modalities["backed"].isbacked
    assert "cold" not in dm.modalities
    assert "Loaded modalities (4):" in block
    for line in (
        "  - backed: 3 obs x 2 vars",
        "  - cold: 6 obs x 5 vars",
        "  - resident: 1 obs x 1 vars",
        "  - spilled: spilled to disk",
    ):
        assert line in block


def _prompt(**kwargs):
    return supervisor.create_supervisor_prompt(
        None, config=SupervisorConfig(), interactive=False, **kwargs
    )


def test_the_directory_lists_only_created_children():
    everything = _prompt(active_agents=["transcriptomics_expert"])
    created = _prompt(
        active_agents=["transcriptomics_expert"],
        expert_tools={"transcriptomics_expert": [], "annotation_expert": []},
    )

    assert "(de_analysis_expert)" in everything
    assert "(annotation_expert)" in created
    assert "(de_analysis_expert)" not in created


def test_a_tool_is_named_only_when_its_agent_binds_it():
    route = "create_interactive_plot"
    agents = list(get_worker_agents())

    assert route not in _prompt(active_agents=agents)
    assert route not in _prompt(
        active_agents=agents, expert_tools={"data_expert_agent": ["load_modality"]}
    )
    assert route in _prompt(
        active_agents=agents, expert_tools={"data_expert_agent": [route]}
    )


def test_the_prompt_says_how_to_read_a_handoff_status_and_no_category():
    prompt = _prompt(active_agents=list(get_worker_agents()), expert_tools={})

    rule = prompt[prompt.index("HANDOFF STATUS:") :]
    for status in ("failed:", "out_of_steps:", "no_text:"):
        assert status in rule
    text = prompt.replace("RESPONSE QUALITY", "")
    assert [
        c.value for c in AquadifCategory if re.search(rf"\b{c.value}\b", text)
    ] == []
