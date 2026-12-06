"""A second `lobster init` in a configured workspace keeps a --lamin/--no-lamin flag.

Without --force, init leaves an existing provider setup as it is and exits 0. The
catalog answer given to that run is still the user's answer: it is saved, not dropped.
"""

import pytest
import typer

from lobster.cli_internal.commands.heavy import init_commands
from lobster.cli_internal.commands.heavy.init_commands import init_impl
from lobster.config.global_config import GlobalProviderConfig
from lobster.core.catalog.factory import parse_flag, resolve_catalog_config
from tests.unit.cli.test_init_typed_questions import (  # noqa: F401 (fixtures)
    _init_kwargs,
    _run_init,
    cfg,
    project,
)

pytestmark = pytest.mark.unit


def _rerun(**overrides):
    """An init without --force in a workspace that is already set up."""
    with pytest.raises(typer.Exit) as exc_info:
        init_impl(**_init_kwargs(force=False, **overrides))
    return exc_info.value.exit_code


def _on(ws):
    return resolve_catalog_config(ws, environ={}).enabled


@pytest.mark.parametrize("non_interactive", [True, False])
@pytest.mark.parametrize("first,then", [(False, True), (True, False)])
def test_a_rerun_without_force_saves_the_flag(
    project, monkeypatch, non_interactive, first, then
):
    ws = project / ".lobster_workspace"
    monkeypatch.setenv("LOBSTER_WORKSPACE", str(ws))
    _run_init(lamin=first)
    assert _on(ws) is first
    assert _rerun(non_interactive=non_interactive, lamin=then) == 0
    assert _on(ws) is then
    out = " ".join(init_commands.console.file.getvalue().split())
    assert f"LaminDB catalog: {'on' if then else 'off'}." in out


def test_a_rerun_without_the_flag_keeps_the_answer(project, monkeypatch):
    ws = project / ".lobster_workspace"
    monkeypatch.setenv("LOBSTER_WORKSPACE", str(ws))
    _run_init(lamin=True)
    assert _rerun() == 0
    assert _on(ws) is True


def test_a_global_rerun_without_force_saves_the_flag(project):
    _run_init(global_config=True, lamin=False)
    assert _rerun(global_config=True, lamin=True) == 0
    assert parse_flag(GlobalProviderConfig.load().lamin_enabled) is True
