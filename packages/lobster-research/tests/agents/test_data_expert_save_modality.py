"""data_expert's save_modality: a modality saved under the name the user gives.

Without it, "save it as X" was done with shell or custom code: the file was never
recorded in the workspace catalog and an overwrite made no new version, while the
agent said the catalog kept the earlier one.
"""

from unittest.mock import MagicMock, patch

import anndata as ad
import numpy as np
import pytest


def _tools(dm, tmp_path):
    captured = {}

    def capture_agent(**kwargs):
        captured["tools"] = kwargs.get("tools", [])
        return MagicMock()

    settings = MagicMock()
    settings.get_agent_llm_params.return_value = {}
    llm = MagicMock()
    llm.with_config.return_value = llm
    with (
        patch(
            "lobster.agents.data_expert.data_expert.get_settings", return_value=settings
        ),
        patch("lobster.agents.data_expert.data_expert.create_llm", return_value=llm),
        patch(
            "lobster.agents.data_expert.data_expert.create_react_agent",
            side_effect=capture_agent,
        ),
    ):
        from lobster.agents.data_expert.data_expert import data_expert

        data_expert(data_manager=dm, workspace_path=tmp_path)
    return {t.name: t for t in captured["tools"]}


@pytest.fixture
def dm(tmp_path):
    from lobster.core.runtime.data_manager import DataManagerV2

    manager = DataManagerV2(workspace_path=tmp_path / "ws", auto_scan=False)
    adata = ad.AnnData(np.arange(6, dtype=np.float32).reshape(3, 2))
    manager.store_modality("pbmc_clustered", adata)
    return manager


@pytest.fixture
def save(dm, tmp_path):
    return _tools(dm, tmp_path)["save_modality"]


def test_a_modality_is_saved_under_the_name_given(dm, save):
    reply = save.invoke(
        {"modality_name": "pbmc_clustered", "filename": "pbmc_clustered.h5ad"}
    )
    written = dm.data_dir / "pbmc_clustered.h5ad"
    assert written.is_file(), reply
    assert ad.read_h5ad(written).shape == (3, 2)
    assert "pbmc_clustered.h5ad" in reply
    # The catalog is off here: the reply must not claim a record or versions.
    assert "not recorded" in reply and "catalog is off" in reply


def test_a_name_without_its_suffix_gets_h5ad(dm, save):
    save.invoke({"modality_name": "pbmc_clustered", "filename": "kept"})
    assert (dm.data_dir / "kept.h5ad").is_file()


def test_the_save_is_logged_with_its_step(dm, save):
    save.invoke({"modality_name": "pbmc_clustered", "filename": "a/b.h5ad"})
    activity = dm.provenance.activities[-1]
    assert activity["type"] == "save_modality"
    assert activity["parameters"] == {
        "modality_name": "pbmc_clustered",
        "filename": "a/b.h5ad",
    }
    ir = activity["ir"]
    assert ir["operation"] == "modality_management.save_modality"
    assert ir["parameters"] == {
        "modality_name": "pbmc_clustered",
        "filename": "a/b.h5ad",
    }
    assert ir["input_entities"] == ["pbmc_clustered"]


@pytest.mark.parametrize("filename", ["/tmp/x.h5ad", "../x.h5ad", "a/../../x.h5ad", ""])
def test_a_name_outside_the_data_folder_is_refused(dm, save, filename):
    reply = save.invoke({"modality_name": "pbmc_clustered", "filename": filename})
    assert reply.startswith("Error"), reply
    assert not list(dm.data_dir.parent.parent.glob("**/x.h5ad"))


def test_an_unknown_modality_is_refused_with_the_loaded_ones(save):
    reply = save.invoke({"modality_name": "nope", "filename": "x.h5ad"})
    assert reply.startswith("Error") and "pbmc_clustered" in reply


def test_save_modality_is_a_utility_tool(save):
    assert save.metadata == {"categories": ["UTILITY"], "provenance": False}
    assert save.tags == ["UTILITY"]
