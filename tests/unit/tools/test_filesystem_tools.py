"""Tests for filesystem_tools factory."""

import os
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def workspace(tmp_path):
    """Create a workspace with test files."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "counts.csv").write_text("gene,sample1\nTP53,100\nBRCA1,200\n")
    (data_dir / "metadata.json").write_text('{"samples": 2}')
    (data_dir / "nested").mkdir()
    (data_dir / "nested" / "deep.txt").write_text("deep content")
    (tmp_path / "exports").mkdir()
    return tmp_path


class TestCreateFilesystemTools:
    """Test that factory returns correct tools with AQUADIF metadata."""

    def test_factory_returns_six_tools(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = create_filesystem_tools(workspace_path=workspace)
        assert len(tools) == 6
        names = {t.name for t in tools}
        assert names == {
            "list_files",
            "read_file",
            "write_file",
            "glob_files",
            "grep_files",
            "shell_execute",
        }

    def test_all_tools_have_aquadif_metadata(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = create_filesystem_tools(workspace_path=workspace)
        for t in tools:
            assert hasattr(t, "metadata"), f"{t.name} missing .metadata"
            assert hasattr(t, "tags"), f"{t.name} missing .tags"
            assert t.metadata["categories"] == ["UTILITY"]
            # shell_execute and write_file record each call as a step that is not replayed
            assert t.metadata["provenance"] is (
                t.name in {"shell_execute", "write_file"}
            )
            assert t.tags == ["UTILITY"]


class TestListFiles:
    """Test list_files tool."""

    def test_list_root(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["list_files"].invoke({"path": "."})
        assert "data" in result
        assert "exports" in result

    def test_list_subdirectory(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["list_files"].invoke({"path": "data"})
        assert "counts.csv" in result
        assert "metadata.json" in result

    def test_list_nonexistent_returns_error(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["list_files"].invoke({"path": "nonexistent"})
        assert "Error" in result or "not found" in result.lower()

    def test_path_traversal_blocked(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["list_files"].invoke({"path": "../../../etc"})
        assert "Error" in result or "outside" in result.lower()


class TestReadFile:
    """Test read_file tool."""

    def test_read_full_file(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["read_file"].invoke({"path": "data/counts.csv"})
        assert "TP53" in result
        assert "BRCA1" in result

    def test_read_with_pagination(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["read_file"].invoke(
            {"path": "data/counts.csv", "offset": 0, "limit": 1}
        )
        # Should contain first line (header)
        assert "gene" in result
        # Line count should be limited
        lines = [l for l in result.strip().split("\n") if l.strip()]
        # With cat -n format, should have limited lines
        assert len(lines) <= 3  # header + 1 line + possible metadata

    def test_read_nonexistent_returns_error(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["read_file"].invoke({"path": "data/nonexistent.csv"})
        assert "Error" in result or "not found" in result.lower()

    def test_read_path_traversal_blocked(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["read_file"].invoke({"path": "../../etc/passwd"})
        assert "Error" in result or "outside" in result.lower()

    def test_read_absolute_path_inside_workspace(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        target = workspace / "data" / "counts.csv"
        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["read_file"].invoke({"path": str(target)})
        assert "TP53" in result

    def test_read_absolute_path_outside_workspace_blocked(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        outside = workspace.parent / "outside.txt"
        outside.write_text("not in workspace")
        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["read_file"].invoke({"path": str(outside)})
        assert "Error" in result or "outside" in result.lower()


class TestWriteFile:
    """Test write_file tool."""

    def test_write_new_file(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["write_file"].invoke(
            {"path": "data/output.csv", "content": "col1,col2\n1,2\n"}
        )
        assert "success" in result.lower() or "wrote" in result.lower()
        assert (workspace / "data" / "output.csv").read_text() == "col1,col2\n1,2\n"

    def test_write_creates_parent_dirs(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["write_file"].invoke(
            {"path": "data/new_dir/output.txt", "content": "hello"}
        )
        assert (workspace / "data" / "new_dir" / "output.txt").exists()

    def test_write_path_traversal_blocked(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["write_file"].invoke(
            {"path": "../../evil.sh", "content": "rm -rf /"}
        )
        assert "Error" in result or "outside" in result.lower()

    def test_write_into_the_managed_figure_folder_is_refused(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        for path in ("plots/f_x/r_y/revision.json", "plots/f_x/new.json"):
            result = tools["write_file"].invoke({"path": path, "content": "{}"})
            assert result.startswith("Error:") and "submit_figure" in result
            assert not (workspace / path).exists()
        # a symlink into the managed folder is resolved and refused too
        (workspace / "plots" / "f_x").mkdir(parents=True, exist_ok=True)
        (workspace / "alias").symlink_to(workspace / "plots" / "f_x")
        result = tools["write_file"].invoke({"path": "alias/r.json", "content": "{}"})
        assert result.startswith("Error:")
        assert not (workspace / "plots" / "f_x" / "r.json").exists()
        # a flat file directly in plots/ (legacy layout) is not managed
        result = tools["write_file"].invoke({"path": "plots/notes.txt", "content": "x"})
        assert "Wrote" in result

    def test_write_guards_the_original_spelling(self, workspace):
        """Symlinks at managed locations and 'symlink/..' are refused; ordinary
        inside paths are written; the outside boundary is unchanged."""
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        write = tools["write_file"]
        rev = workspace / "plots" / "f_1" / "r_1"
        rev.mkdir(parents=True)
        # a managed-location final symlink pointing INSIDE the workspace
        (workspace / "plots" / "legacy.html").symlink_to(workspace / "data" / "x.html")
        result = write.invoke({"path": "plots/legacy.html", "content": "x"})
        assert result.startswith("Error:")
        assert not (workspace / "data" / "x.html").exists()
        # symlink/.. resolves into plots/f_1/figure.json (managed)
        (workspace / "alias2").symlink_to(rev, target_is_directory=True)
        result = write.invoke({"path": "alias2/../figure.json", "content": "{}"})
        assert result.startswith("Error:")
        assert not (workspace / "plots" / "f_1" / "figure.json").exists()
        # an ordinary inside path with '..' is written
        result = write.invoke({"path": "data/../data/ok.txt", "content": "ok"})
        assert "Wrote" in result and (workspace / "data" / "ok.txt").read_text() == "ok"
        # the outside boundary is unchanged
        result = write.invoke({"path": "../outside_write_guard.txt", "content": "x"})
        assert (
            "Error" in result
            and not (workspace.parent / "outside_write_guard.txt").exists()
        )

    def test_write_refuses_a_symlinked_plots_root(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        inner = workspace / "inner"
        inner.mkdir()
        (workspace / "plots").symlink_to(inner, target_is_directory=True)
        result = tools["write_file"].invoke({"path": "plots/notes.txt", "content": "x"})
        assert result.startswith("Error:")
        assert not (inner / "notes.txt").exists()


class TestGlobFiles:
    """Test glob_files tool."""

    def test_glob_csv(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["glob_files"].invoke({"pattern": "**/*.csv"})
        assert "counts.csv" in result

    def test_glob_recursive(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["glob_files"].invoke({"pattern": "**/*.txt"})
        assert "deep.txt" in result

    def test_glob_no_matches(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["glob_files"].invoke({"pattern": "**/*.xyz"})
        assert "no matches" in result.lower() or "0 " in result.lower()


class TestGrepFiles:
    """Test grep_files tool."""

    def test_grep_finds_content(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["grep_files"].invoke({"pattern": "TP53"})
        assert "counts.csv" in result
        assert "TP53" in result

    def test_grep_with_glob_filter(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["grep_files"].invoke({"pattern": "TP53", "glob": "*.json"})
        # TP53 is in CSV not JSON
        assert "counts.csv" not in result or "no matches" in result.lower()

    def test_grep_no_matches(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = tools["grep_files"].invoke({"pattern": "NONEXISTENT_GENE_XYZ"})
        assert "no matches" in result.lower() or "0 " in result.lower()


class TestShellExecute:
    """Test shell_execute tool (async)."""

    @pytest.mark.asyncio
    async def test_basic_command(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = await tools["shell_execute"].ainvoke({"command": "echo hello"})
        assert "hello" in result

    @pytest.mark.asyncio
    async def test_command_runs_in_workspace(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = await tools["shell_execute"].ainvoke({"command": "ls data/"})
        assert "counts.csv" in result

    @pytest.mark.asyncio
    async def test_timeout_enforced(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = await tools["shell_execute"].ainvoke(
            {"command": "sleep 120", "timeout": 2}
        )
        assert "timeout" in result.lower() or "timed out" in result.lower()

    @pytest.mark.asyncio
    async def test_failed_command_returns_stderr(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        result = await tools["shell_execute"].ainvoke(
            {"command": "ls nonexistent_dir_xyz"}
        )
        assert (
            "exit_code" in result.lower()
            or "error" in result.lower()
            or "no such" in result.lower()
        )

    @pytest.mark.asyncio
    async def test_output_truncation(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        tools = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}
        # Generate large output
        result = await tools["shell_execute"].ainvoke({"command": "seq 1 100000"})
        # Result should be capped, not 100K lines
        assert len(result) < 50000


class _Recorder:
    """A data manager that records log_tool_usage calls."""

    def __init__(self):
        self.calls = []

    def log_tool_usage(self, tool_name, parameters, description=None, ir=None, **kw):
        self.calls.append(
            {"tool_name": tool_name, "parameters": parameters, "ir": ir, **kw}
        )


def _shell(workspace, data_manager):
    from lobster.tools.filesystem_tools import create_filesystem_tools

    tools = create_filesystem_tools(workspace_path=workspace, data_manager=data_manager)
    return {t.name: t for t in tools}["shell_execute"]


class TestShellExecuteStepRecord:
    """Each shell call is a recorded step that a replay does not run."""

    @pytest.mark.asyncio
    async def test_a_call_is_recorded_with_its_command_exit_code_and_files_written(
        self, workspace
    ):
        dm = _Recorder()
        (workspace / "data" / "counts.csv").write_text("changed\n")
        os.utime(workspace / "data" / "counts.csv", (1, 1))
        await _shell(workspace, dm).ainvoke(
            {"command": "echo x > data/new.txt && echo y >> data/counts.csv"}
        )

        (call,) = dm.calls
        assert call["tool_name"] == "shell_execute"
        assert call["parameters"] == {
            "command": "echo x > data/new.txt && echo y >> data/counts.csv",
            "exit_code": 0,
            "files_written": ["data/counts.csv", "data/new.txt"],
        }
        ir = call["ir"]
        assert ir.replayable is False and ir.exportable is False
        assert ir.parameters == call["parameters"]
        assert ir.execution_context.get("replay_incomplete") is not True

    @pytest.mark.asyncio
    async def test_a_failing_command_records_its_exit_code(self, workspace):
        dm = _Recorder()
        await _shell(workspace, dm).ainvoke({"command": "exit 3"})

        (call,) = dm.calls
        assert call["parameters"]["exit_code"] == 3
        assert call["parameters"]["files_written"] == []

    @pytest.mark.asyncio
    async def test_a_timed_out_command_is_recorded_as_such(self, workspace):
        dm = _Recorder()
        await _shell(workspace, dm).ainvoke({"command": "sleep 5", "timeout": 1})

        (call,) = dm.calls
        assert call["parameters"]["exit_code"] == "timeout"

    @pytest.mark.asyncio
    async def test_a_long_command_is_cut(self, workspace):
        from lobster.tools.filesystem_tools import MAX_RECORDED_COMMAND_CHARS

        dm = _Recorder()
        command = "true " + "#" * (MAX_RECORDED_COMMAND_CHARS + 50)
        await _shell(workspace, dm).ainvoke({"command": command})

        recorded = dm.calls[0]["parameters"]["command"]
        assert recorded.startswith("true ###")
        assert len(recorded) < len(command)

    @pytest.mark.asyncio
    async def test_files_under_the_lobster_folders_are_not_listed(self, workspace):
        dm = _Recorder()
        await _shell(workspace, dm).ainvoke(
            {"command": "mkdir -p .lobster .lamindb && touch .lobster/a .lamindb/b c"}
        )

        assert dm.calls[0]["parameters"]["files_written"] == ["c"]

    @pytest.mark.asyncio
    async def test_too_many_files_to_watch_are_not_listed(self, workspace, monkeypatch):
        from lobster.tools import filesystem_tools

        monkeypatch.setattr(filesystem_tools, "MAX_WATCHED_FILES", 2)
        dm = _Recorder()
        await _shell(workspace, dm).ainvoke({"command": "touch z"})

        assert dm.calls[0]["parameters"]["files_written"] == "not recorded"

    @pytest.mark.asyncio
    async def test_without_a_data_manager_nothing_is_recorded(self, workspace):
        from lobster.tools.filesystem_tools import create_filesystem_tools

        shell = {t.name: t for t in create_filesystem_tools(workspace_path=workspace)}[
            "shell_execute"
        ]
        assert "hello" in await shell.ainvoke({"command": "echo hello"})

    @pytest.mark.asyncio
    async def test_a_failing_record_never_fails_the_command(self, workspace):
        class Broken:
            def log_tool_usage(self, *a, **k):
                raise RuntimeError("provenance unavailable")

        result = await _shell(workspace, Broken()).ainvoke({"command": "echo ok"})
        assert "ok" in result


def _write_file(workspace, data_manager):
    from lobster.tools.filesystem_tools import create_filesystem_tools

    tools = create_filesystem_tools(workspace_path=workspace, data_manager=data_manager)
    return {t.name: t for t in tools}["write_file"]


class TestWriteFileStepRecord:
    """Each written file is a recorded step that a replay does not run."""

    def test_a_write_is_recorded_with_its_path_and_size(self, workspace):
        dm = _Recorder()
        result = _write_file(workspace, dm).invoke(
            {"path": "./data/notes.txt", "content": "hello"}
        )

        assert "Wrote" in result
        (call,) = dm.calls
        assert call["tool_name"] == "write_file"
        assert call["parameters"] == {"path": "data/notes.txt", "size_bytes": 5}
        ir = call["ir"]
        assert ir.replayable is False and ir.exportable is False
        assert ir.parameters == call["parameters"]

    def test_a_refused_write_is_not_recorded(self, workspace):
        dm = _Recorder()
        result = _write_file(workspace, dm).invoke(
            {"path": "../../evil.sh", "content": "x"}
        )

        assert "Error" in result
        assert dm.calls == []

    def test_a_failing_record_never_fails_the_write(self, workspace):
        class Broken:
            def log_tool_usage(self, *a, **k):
                raise RuntimeError("provenance unavailable")

        result = _write_file(workspace, Broken()).invoke(
            {"path": "data/ok.txt", "content": "ok"}
        )

        assert "Wrote" in result
        assert (workspace / "data" / "ok.txt").read_text() == "ok"
