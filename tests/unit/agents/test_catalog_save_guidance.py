"""The agents are told which files the LaminDB catalog records.

A user asked to save under a name; the file was copied with shell or custom code,
never recorded, and the reply said the catalog kept the earlier version (and, once,
that the file was registered because ``adata.uns`` holds provenance).
"""

from unittest.mock import MagicMock

from lobster.agents.supervisor import create_supervisor_prompt
from lobster.tools.custom_code_tool import create_execute_custom_code_tool
from lobster.tools.filesystem_tools import create_filesystem_tools

NOT_RECORDED = "not recorded in the workspace's LaminDB catalog"


def test_the_code_tool_says_its_files_are_not_recorded():
    tool = create_execute_custom_code_tool(MagicMock(), MagicMock())
    assert NOT_RECORDED in tool.description
    assert "save_modality" in tool.description


def test_the_shell_tool_says_its_files_are_not_recorded(tmp_path):
    tool = {t.name: t for t in create_filesystem_tools(workspace_path=tmp_path)}[
        "shell_execute"
    ]
    assert NOT_RECORDED in tool.description
    assert "save_modality" in tool.description


def test_the_supervisor_knows_what_the_catalog_records():
    dm = MagicMock()
    dm.list_modalities.return_value = []
    dm.workspace_path = "/tmp/does-not-exist"  # nosec B108 # never created
    prompt = create_supervisor_prompt(dm, active_agents=["data_expert_agent"])
    assert (
        "The catalog records only the files Lobster's own steps save, load or "
        "export; a named save goes through data_expert's save_modality. A file "
        "written by shell or custom code is not recorded, whatever it contains: "
        "never tell the user the catalog keeps a version of it."
    ) in prompt


def test_the_supervisor_hands_on_a_named_save_as_a_file_save():
    # Round 3 (R3-1): the supervisor handed "load it and save it as pbmc_cp" on as
    # "save it as a new modality with the name pbmc_cp"; only a load ran, and the
    # reply said the data was saved.
    dm = MagicMock()
    dm.list_modalities.return_value = []
    dm.workspace_path = "/tmp/does-not-exist"  # nosec B108 # never created
    prompt = create_supervisor_prompt(dm, active_agents=["data_expert_agent"])
    assert (
        '"Save it as X" means a file: ask data_expert to save the modality to the '
        "file X.h5ad with save_modality, in those words. Naming a modality, or "
        "loading a file under a name, saves no file. Pass on the save's catalog "
        "line as data_expert gives it."
    ) in prompt


def test_a_refused_save_over_a_loaded_file_offers_no_way_around(tmp_path):
    # Round 3 (R3-2): the reply offered to remove the modality and save over the
    # file after all; that is refused too.
    import anndata as ad
    import numpy as np

    from lobster.core.runtime.data_manager import DataManagerV2, RecordedInputError
    from lobster.services.data_management.modality_management_service import (
        ModalityManagementService,
    )

    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    ad.AnnData(np.ones((3, 2), dtype=np.float32)).write_h5ad(ws / "data" / "x.h5ad")
    dm = DataManagerV2(workspace_path=ws)
    dm.modalities["y"] = ad.AnnData(np.zeros((3, 2), dtype=np.float32))
    dm.remove_modality("x")
    service = ModalityManagementService(dm)
    try:
        service.save_modality("y", "data/x.h5ad")
    except RecordedInputError as refused:
        text = str(refused)
    else:
        raise AssertionError("the loaded file was saved over")
    assert "even after the modality is removed" in text
    assert "unchanged" in text and "another file name" in text
