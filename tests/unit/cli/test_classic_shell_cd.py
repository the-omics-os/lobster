"""Classic chat's shell commands and slash commands share one working directory.

The classic chat loop ran its own copy of execute_shell_command with its own
current_directory, so after `cd sub`, /read, /load and /open still resolved
paths from the old directory: with a notes.txt in both, /read showed the old one.
"""

import io
from types import SimpleNamespace

import pytest
from rich.console import Console

from lobster.cli_internal.commands.heavy import chat_commands, slash_commands


class _Output:
    def __init__(self):
        self.messages = []

    def print(self, message, style=None):
        self.messages.append((style, message))

    def print_table(self, table_data):
        self.messages.append(("table", table_data))

    def print_code_block(self, code, language="python"):
        self.messages.append(("code", language, code))

    def render_blocks(self, blocks):
        self.messages.extend(blocks)


@pytest.fixture
def start(tmp_path, monkeypatch):
    start = tmp_path / "start"
    (start / "sub").mkdir(parents=True)
    (start / "empty").mkdir()
    (start / "sub" / "notes.txt").write_text("alpha\n", encoding="utf-8")
    (start / "notes.txt").write_text("start-dir copy\n", encoding="utf-8")
    monkeypatch.chdir(start)  # cd changes the process directory; restored after
    for module in (chat_commands, slash_commands):
        monkeypatch.setattr(module, "current_directory", start, raising=False)
    return start


@pytest.fixture
def printed(monkeypatch):
    buffer = io.StringIO()
    console = Console(file=buffer, width=200, color_system=None)
    for module in (chat_commands, slash_commands):
        monkeypatch.setattr(module, "console", console)
    return buffer


def test_read_after_cd_resolves_from_the_new_directory(start, tmp_path):
    client = SimpleNamespace(
        workspace_path=tmp_path / "workspace",
        locate_file=lambda name: {"found": False, "error": f"{name} not found"},
        detect_file_type=lambda path: {
            "description": "Text file",
            "category": "text",
            "binary": False,
        },
    )

    output = _Output()

    assert chat_commands.execute_shell_command("cd sub")
    chat_commands._execute_command(
        "/read notes.txt",
        client,
        original_command="/read notes.txt",
        output=output,
    )

    shown = repr(output.messages)
    assert "alpha" in shown and "start-dir copy" not in shown, shown


def test_cd_to_a_missing_directory_prints_the_shell_error(start, printed):
    assert chat_commands.execute_shell_command("cd nowhere")
    assert "cd: no such file or directory: nowhere" in printed.getvalue()


def test_ls_of_an_empty_directory_says_so(start, printed):
    assert chat_commands.execute_shell_command("ls empty")
    assert "Empty directory:" in printed.getvalue()
