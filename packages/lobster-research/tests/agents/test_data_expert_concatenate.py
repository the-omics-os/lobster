"""data_expert's concatenate_samples: the reply reports the genes it kept and
says where the result is, for both the preview and the saved run."""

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
        patch("lobster.agents.expert_builder.get_settings", return_value=settings),
        patch("lobster.agents.expert_builder.create_llm", return_value=llm),
        patch(
            "lobster.agents.expert_builder.create_react_agent",
            side_effect=capture_agent,
        ),
    ):
        from lobster.agents.data_expert.data_expert import data_expert

        data_expert(data_manager=dm, workspace_path=tmp_path)
    return {t.name: t for t in captured["tools"]}


def _modality(n_genes, offset, n_cells=3):
    genes = [f"G{i + offset:04d}" for i in range(n_genes)]
    return ad.AnnData(
        X=np.ones((n_cells, n_genes), dtype=np.float32),
        obs=pd_index([f"c{i}" for i in range(n_cells)]),
        var=pd_index(genes),
    )


def pd_index(names):
    import pandas as pd

    return pd.DataFrame(index=names)


@pytest.fixture
def dm(tmp_path):
    from lobster.core.runtime.data_manager import DataManagerV2

    manager = DataManagerV2(workspace_path=tmp_path)
    manager.store_modality("s_a", _modality(100, 0))
    manager.store_modality("s_b", _modality(100, 90))  # 10 shared genes
    return manager


def test_inner_join_reports_genes_kept_of_union(dm, tmp_path):
    tool = _tools(dm, tmp_path)["concatenate_samples"]

    reply = tool.func(sample_modalities=["s_a", "s_b"], output_modality_name="cat")

    assert "inner join kept 10 of 190 genes" in reply
    assert "190 of 190 genes dropped" not in reply
    assert "more than half of the genes were dropped" in reply


def test_outer_join_reports_all_genes(dm, tmp_path):
    tool = _tools(dm, tmp_path)["concatenate_samples"]

    reply = tool.func(
        sample_modalities=["s_a", "s_b"],
        output_modality_name="cat",
        use_intersecting_genes_only=False,
    )

    assert "outer join kept 190 of 190 genes" in reply
    assert "dropped" not in reply.split("genes")[1].split("\n")[0]


def test_preview_says_it_is_stored_and_names_the_next_step(dm, tmp_path):
    tool = _tools(dm, tmp_path)["concatenate_samples"]

    reply = tool.func(
        sample_modalities=["s_a", "s_b"],
        output_modality_name="cat",
        save_to_file=False,
    )

    assert "stored in this session as 'cat'" in reply
    assert "save_modality('cat'" in reply
    assert "not saved" not in reply
    assert "save_to_file=True" not in reply
    # the data is there, under that name
    assert dm.list_modalities() == ["cat", "s_a", "s_b"]
