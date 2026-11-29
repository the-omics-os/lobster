"""Packages a tool extra already installs are not asked for again.

A real terminal walk (step 8.5) of `lobster init --global --skip-extras` in a
`uv tool install 'lobster-ai[anthropic,full]'` environment ended with
"Install later: uv tool install --reinstall ... --with 'lobster-research>=1.3.0'
--with 'lobster-transcriptomics>=1.3.0'", though `full` already installs both.
Without --skip-extras, init offered that reinstall.
"""

import importlib.metadata
import sys

import pytest

from lobster.cli_internal.commands.heavy import init_commands
from lobster.core import uv_tool_env

pytestmark = pytest.mark.no_auto_config

REQUIRES = [
    'lobster-research~=1.3; extra == "transcriptomics"',
    'lobster-transcriptomics[batch-integration]~=1.3; extra == "transcriptomics"',
    'lobster-genomics~=1.3; extra == "genomics"',
    'lobster-ai[genomics,transcriptomics]; extra == "full"',
    'lobster-metadata~=1.3; extra == "full"',
]


@pytest.fixture
def tool_env(monkeypatch, tmp_path):
    def receipt(extras):
        listed = ", ".join(f'"{e}"' for e in extras)
        (tmp_path / "uv-receipt.toml").write_text(
            f'[tool]\nrequirements = [{{ name = "lobster-ai", extras = [{listed}] }}]\n'
        )

    monkeypatch.setattr(uv_tool_env.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(uv_tool_env.shutil, "which", lambda _name: "uv")
    monkeypatch.setattr("lobster.version.__version__", "1.3.0")
    real = importlib.metadata.requires
    monkeypatch.setattr(
        importlib.metadata,
        "requires",
        lambda name: REQUIRES if name == "lobster-ai" else real(name),
    )
    return receipt


def _with(cmd):
    return [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--with"]


def test_packages_from_a_nested_extra_are_not_added_again(tool_env):
    tool_env(["anthropic", "full"])
    cmd = init_commands._build_uv_tool_init_command(
        None, ["transcriptomics_expert", "research_agent"]
    )
    assert _with(cmd) == []
    assert cmd == init_commands._build_uv_tool_init_command(None, None)


def test_a_package_no_extra_installs_is_still_added(tool_env):
    tool_env(["genomics"])
    cmd = init_commands._build_uv_tool_init_command(None, ["transcriptomics_expert"])
    assert _with(cmd) == ["lobster-transcriptomics>=1.3.0"]
    assert cmd[-2:] == ["--python", f"{sys.version_info[0]}.{sys.version_info[1]}"]
