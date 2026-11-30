""" "Load X and save it as Y" cannot end with only a load.

Asked to load a file and save it as pbmc_qc, the supervisor handed the data
expert "save it as a modality named pbmc_qc", the expert only loaded, and no file
was written. The data expert's handoff carries ``save_as``; when the expert has
not written that file, Lobster saves the one modality the handoff loaded or
changed, in code.

Scripted models only: no model is called.
"""

import asyncio
from unittest.mock import MagicMock, patch

import anndata as ad
import numpy as np
import pytest


class _Fake:
    @staticmethod
    def model(responses):
        from langchain_core.language_models.fake_chat_models import (
            FakeMessagesListChatModel,
        )

        class Fake(FakeMessagesListChatModel):
            def bind_tools(self, tools, **kwargs):
                return self

        return Fake(responses=responses)


def _call(name, args, n):
    from langchain_core.messages import AIMessage

    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": n}])


def _done(text):
    from langchain_core.messages import AIMessage

    return AIMessage(content=text)


def _expert_tools(dm, tmp_path):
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
    manager.data_dir.mkdir(parents=True, exist_ok=True)
    raw = ad.AnnData(np.arange(12, dtype=np.float32).reshape(4, 3))
    raw.write_h5ad(manager.data_dir / "pbmc_raw.h5ad")
    return manager


LOAD = {
    "modality_name": "pbmc_qc",
    "file_path": "data/pbmc_raw.h5ad",
    "adapter": "transcriptomics_single_cell",
}


def _handoff(dm, expert_steps, *, save_as, data_manager=True):
    """One supervisor handoff to a scripted data expert; returns the tool's reply."""
    from langgraph.prebuilt import create_react_agent

    from lobster.agents.graph import PLAN_LOADER, _create_agent_tool

    tools = _expert_tools(dm, dm.workspace_path)
    names = sorted({step["name"] for step in expert_steps})
    steps = [_call(s["name"], s["args"], f"e{i}") for i, s in enumerate(expert_steps)]
    expert = create_react_agent(
        _Fake.model([*steps, _done("Loaded the file as modality pbmc_qc.")]),
        [tools[n] for n in names],
    )
    handoff = _create_agent_tool(
        agent_name=PLAN_LOADER,
        agent=expert,
        tool_name=f"handoff_to_{PLAN_LOADER}",
        description="Delegate data work to the data expert.",
        data_manager=dm if data_manager else None,
        save_as=True,
    )
    args = {
        "task_description": "Load the file and save it as a modality named pbmc_qc."
    }
    if save_as is not None:
        args["save_as"] = save_as
    return asyncio.run(handoff.ainvoke(args))


def test_the_data_expert_handoff_takes_save_as_and_others_do_not():
    from lobster.agents.graph import _create_agent_tool

    saving = _create_agent_tool(
        "data_expert_agent", MagicMock(), "h1", "d", save_as=True
    )
    plain = _create_agent_tool("research_agent", MagicMock(), "h2", "d")
    assert "save_as" in saving.args and "save_as" not in plain.args
    assert "a modality name saves no file" in saving.args["save_as"]["description"]


def test_a_load_only_expert_still_leaves_the_file_asked_for(dm):
    reply = _handoff(dm, [{"name": "load_modality", "args": LOAD}], save_as="pbmc_qc")
    target = dm.data_dir / "pbmc_qc.h5ad"
    assert target.is_file(), reply
    assert ad.read_h5ad(target).shape == (4, 3)
    assert "Saved modality 'pbmc_qc' to data/pbmc_qc.h5ad, as asked." in reply
    assert "**Catalog**:" in reply
    tools_logged = [a.get("type") for a in dm.provenance.activities]
    assert "save_modality" in tools_logged


def test_an_expert_that_saved_is_not_saved_over(dm):
    steps = [
        {"name": "load_modality", "args": LOAD},
        {
            "name": "save_modality",
            "args": {"modality_name": "pbmc_qc", "filename": "pbmc_qc.h5ad"},
        },
    ]
    reply = _handoff(dm, steps, save_as="data/pbmc_qc.h5ad")
    assert (dm.data_dir / "pbmc_qc.h5ad").is_file()
    assert "as asked" not in reply
    saves = [a for a in dm.provenance.activities if a.get("type") == "save_modality"]
    assert len(saves) == 1


def test_no_save_over_the_file_the_session_loaded(dm):
    before = (dm.data_dir / "pbmc_raw.h5ad").read_bytes()
    reply = _handoff(dm, [{"name": "load_modality", "args": LOAD}], save_as="pbmc_raw")
    assert (dm.data_dir / "pbmc_raw.h5ad").read_bytes() == before
    assert "Not saved to data/pbmc_raw.h5ad:" in reply
    assert "unchanged" in reply


def test_nothing_to_save_says_so(dm):
    reply = _handoff(
        dm,
        [{"name": "list_available_modalities", "args": {}}],
        save_as="pbmc_qc",
    )
    assert not (dm.data_dir / "pbmc_qc.h5ad").exists()
    assert "Not saved to data/pbmc_qc.h5ad:" in reply
    assert "no single modality" in reply


def test_while_a_plan_waits_nothing_is_saved(dm):
    from lobster.agents import graph

    refused = []
    graph.hold_for_plan(refused.append)
    try:
        reply = _handoff(
            dm, [{"name": "load_modality", "args": LOAD}], save_as="pbmc_qc"
        )
    finally:
        graph.open_plan()
    assert not (dm.data_dir / "pbmc_qc.h5ad").exists()
    assert "Not saved to data/pbmc_qc.h5ad:" in reply and "plan" in reply
    assert refused == ["save_modality"]


def test_without_save_as_nothing_extra_happens(dm):
    reply = _handoff(dm, [{"name": "load_modality", "args": LOAD}], save_as=None)
    assert not (dm.data_dir / "pbmc_qc.h5ad").exists()
    assert "Saved modality" not in reply and "Not saved" not in reply


@pytest.fixture
def project_dm(tmp_path):
    """A project: the user works in my-study/, Lobster writes under
    my-study/.lobster_workspace/."""
    from lobster.core.runtime.data_manager import DataManagerV2

    project = tmp_path / "my-study"
    (project / "data").mkdir(parents=True)
    raw = ad.AnnData(np.arange(12, dtype=np.float32).reshape(4, 3))
    raw.write_h5ad(project / "data" / "pbmc_raw.h5ad")
    manager = DataManagerV2(
        workspace_path=project / ".lobster_workspace", auto_scan=False
    )
    manager.data_dir.mkdir(parents=True, exist_ok=True)
    return manager


def test_in_a_project_the_saved_path_is_named_from_the_project_folder(project_dm):
    # data/pbmc_qc.h5ad would name the project's own data/ folder, where no
    # file was written
    reply = _handoff(
        project_dm,
        [{"name": "load_modality", "args": LOAD}],
        save_as="data/pbmc_qc.h5ad",
    )
    assert (project_dm.data_dir / "pbmc_qc.h5ad").is_file(), reply
    assert (
        "Saved modality 'pbmc_qc' to .lobster_workspace/data/pbmc_qc.h5ad, as asked."
        in reply
    )


def test_in_a_project_the_save_target_is_named_from_the_project_folder(project_dm):
    from lobster.services.data_management.modality_management_service import (
        ModalityManagementService,
    )

    target, shown = ModalityManagementService(project_dm).save_target("pbmc_qc")
    assert target == project_dm.data_dir / "pbmc_qc.h5ad"
    assert shown == ".lobster_workspace/data/pbmc_qc.h5ad"


def test_the_save_reports_itself_to_the_reply_check(project_dm):
    from lobster.core.governance.reply_facts import ReplyFacts
    from lobster.core.runtime.workspace import file_root

    project_dm.reply_facts = ReplyFacts(file_root(project_dm.workspace_path))
    _handoff(
        project_dm,
        [{"name": "load_modality", "args": LOAD}],
        save_as="data/pbmc_qc.h5ad",
    )
    facts = project_dm.reply_facts
    assert facts.correction("Saved to `.lobster_workspace/data/pbmc_qc.h5ad`.") == ""
    note = facts.correction("Saved to `data/pbmc_qc.h5ad`.")
    assert "The file is at `.lobster_workspace/data/pbmc_qc.h5ad`" in note
    assert "**Catalog**:" in note
