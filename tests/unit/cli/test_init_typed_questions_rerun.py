"""A second `lobster init` in a configured workspace keeps a typed-questions flag.

Without --force, init leaves an existing provider setup as it is and exits 0. A
--typed-questions or --no-typed-questions given to that run is still the user's
answer: it is saved, not dropped.
"""

import pytest
import typer

from lobster.cli_internal.commands.heavy import init_commands
from lobster.cli_internal.commands.heavy.init_commands import init_impl
from lobster.config.global_config import GlobalProviderConfig
from lobster.config.workspace_config import WorkspaceProviderConfig
from tests.unit.cli.test_init_typed_questions import (  # noqa: F401 (fixtures)
    _init_kwargs,
    _run_init,
    _saved,
    cfg,
    project,
)

pytestmark = pytest.mark.unit


def _rerun(**overrides):
    """An init without --force in a workspace that is already set up."""
    with pytest.raises(typer.Exit) as exc_info:
        init_impl(**_init_kwargs(force=False, **overrides))
    return exc_info.value.exit_code


@pytest.mark.parametrize("non_interactive", [True, False])
@pytest.mark.parametrize("first,then", [(False, True), (True, False)])
def test_a_rerun_without_force_saves_the_flag(
    project, monkeypatch, non_interactive, first, then
):
    ws = project / ".lobster_workspace"
    monkeypatch.setenv("LOBSTER_WORKSPACE", str(ws))
    _run_init(typed_questions=first)
    assert _saved(ws) is first
    assert _rerun(non_interactive=non_interactive, typed_questions=then) == 0
    assert _saved(ws) is then
    out = " ".join(init_commands.console.file.getvalue().split())
    assert f"Typed questions: {'on' if then else 'off'} (saved in" in out


def test_a_rerun_without_the_flag_keeps_the_answer(project, monkeypatch):
    ws = project / ".lobster_workspace"
    monkeypatch.setenv("LOBSTER_WORKSPACE", str(ws))
    _run_init(typed_questions=False)
    assert _rerun() == 0
    assert _saved(ws) is False


def test_a_global_rerun_without_force_saves_the_flag(project):
    _run_init(global_config=True, typed_questions=False)
    assert _rerun(global_config=True, typed_questions=True) == 0
    assert GlobalProviderConfig.load().typed_questions is True


def test_an_already_configured_cloud_rerun_saves_the_flag(project, monkeypatch):
    ws = project / ".lobster_workspace"
    monkeypatch.setenv("LOBSTER_WORKSPACE", str(ws))
    monkeypatch.setenv("OMICS_OS_API_KEY", "omk_local_setup_test")
    (project / ".env").write_text(
        "LOBSTER_LLM_PROVIDER=omics-os\nOMICS_OS_API_KEY=omk_local_setup_test\n"
    )
    ws.mkdir()
    WorkspaceProviderConfig(global_provider="omics-os", typed_questions=True).save(ws)
    code = _rerun(nebius_key=None, use_omics_os=True, typed_questions=False)
    assert code == 0
    out = " ".join(init_commands.console.file.getvalue().split())
    assert "already configured for Omics-OS Cloud" in out
    assert _saved(ws) is False
