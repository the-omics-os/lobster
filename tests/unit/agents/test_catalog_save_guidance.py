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
