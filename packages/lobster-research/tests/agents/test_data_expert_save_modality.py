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
            "lobster.agents.expert_builder.get_settings", return_value=settings
        ),
        patch("lobster.agents.expert_builder.create_llm", return_value=llm),
        patch(
            "lobster.agents.expert_builder.create_react_agent",
            side_effect=capture_agent,
        ),
    ):
        from lobster.agents.data_expert.data_expert import data_expert

        data_expert(data_manager=dm, workspace_path=tmp_path)
    from lobster.core.tool_contract.apply import apply_tool_contract

    # the graph applies the error contract to every bound tool
    return {t.name: apply_tool_contract(t) for t in captured["tools"]}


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


@pytest.mark.parametrize(
    "filename", ["{tmp}/x.h5ad", "../x.h5ad", "a/../../x.h5ad", ""]
)
def test_a_name_outside_the_data_folder_is_refused(dm, save, tmp_path, filename):
    filename = filename.format(tmp=tmp_path)
    reply = save.invoke({"modality_name": "pbmc_clustered", "filename": filename})
    assert reply.startswith("Tool error (refused): save_modality cannot write"), reply
    assert not list(dm.data_dir.parent.parent.glob("**/x.h5ad"))


def test_an_unknown_modality_is_refused_with_the_loaded_ones(save):
    reply = save.invoke({"modality_name": "nope", "filename": "x.h5ad"})
    assert reply.startswith("Tool error (refused): save_modality cannot save 'nope'"), reply
    assert "Valid values: pbmc_clustered" in reply, reply


def test_save_modality_is_a_utility_tool(save):
    assert save.metadata == {"categories": ["UTILITY"], "provenance": False}
    assert save.tags == ["UTILITY"]


def test_a_name_given_with_the_data_folder_is_not_put_in_a_second_one(dm, save):
    # "data/x.h5ad" was once written to data/data/x.h5ad.
    for filename in ("data/kept.h5ad", ".lobster_workspace/data/kept2"):
        reply = save.invoke({"modality_name": "pbmc_clustered", "filename": filename})
        assert reply.startswith("## Saved Modality"), reply
    assert (dm.data_dir / "kept.h5ad").is_file()
    assert (dm.data_dir / "kept2.h5ad").is_file()
    assert not (dm.data_dir / "data").exists()
    assert not (dm.data_dir / ".lobster_workspace").exists()


@pytest.fixture
def loaded(tmp_path):
    """A session that loaded data/x.h5ad as modality x, then changed x."""
    from lobster.core.runtime.data_manager import DataManagerV2

    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    ad.AnnData(np.ones((3, 2), dtype=np.float32)).write_h5ad(ws / "data" / "x.h5ad")
    manager = DataManagerV2(workspace_path=ws)
    assert "x" in manager.list_modalities()
    manager.modalities["x"] = ad.AnnData(np.zeros((3, 2), dtype=np.float32))
    return manager


@pytest.mark.parametrize("filename", ["x.h5ad", "data/x.h5ad", "x"])
def test_the_file_a_modality_was_loaded_from_is_not_saved_over(
    loaded, tmp_path, filename
):
    target = loaded.data_dir / "x.h5ad"
    before = target.read_bytes()
    save = _tools(loaded, tmp_path)["save_modality"]
    reply = save.invoke({"modality_name": "x", "filename": filename})
    assert reply.startswith("Not saved"), reply
    for said in ("data/x.h5ad", "loaded", "unchanged", "another file name"):
        assert said in reply, reply
    assert "modality name" not in reply  # the remedy is a file name
    assert target.read_bytes() == before
    assert not (loaded.data_dir / "data").exists()


def test_a_load_says_that_no_file_was_saved(dm, tmp_path):
    # "load it and save it as pbmc_sv" once ran only load_modality,
    # and the reply said the data was saved.
    from lobster.services.data_management.modality_management_service import (
        ModalityManagementService,
    )

    stats = {
        "modality_name": "pbmc_sv",
        "shape": {"n_obs": 3, "n_vars": 2},
        "adapter": "h5ad",
        "file_path": "data/x.h5ad",
        "dataset_type": "custom",
        "validation_status": "passed",
        "quality_metrics_count": 0,
    }
    dm.log_tool_usage = MagicMock()
    with patch.object(
        ModalityManagementService,
        "load_modality",
        return_value=(None, stats, MagicMock()),
    ):
        load = _tools(dm, tmp_path)["load_modality"]
        reply = load.invoke(
            {"modality_name": "pbmc_sv", "file_path": "x.h5ad", "adapter": "h5ad"}
        )
    assert reply.startswith("## Loaded Modality"), reply
    assert "No file was saved" in reply and "save_modality" in reply
