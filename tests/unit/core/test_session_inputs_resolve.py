"""session_inputs.resolve: the file an import tool reads for a relative path.

The workspace file comes first, then the file in the working directory (where the
tools read it before). A path found in neither names the workspace path, so the
refusal shows where the tool looked.
"""

from types import SimpleNamespace

import pytest

from lobster.core import session_inputs


@pytest.fixture
def places(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    cwd = tmp_path / "cwd"
    ws.mkdir()
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return SimpleNamespace(workspace_path=ws), ws, cwd


def test_a_workspace_file_is_found_from_another_directory(places):
    dm, ws, _ = places
    (ws / "counts.csv").write_text("x")
    assert session_inputs.resolve(dm, "counts.csv") == str(ws / "counts.csv")


def test_a_file_only_in_the_working_directory_is_read_as_before(places):
    dm, _, cwd = places
    (cwd / "counts.csv").write_text("x")
    assert session_inputs.resolve(dm, "counts.csv") == "counts.csv"


def test_the_workspace_file_wins_when_both_hold_the_name(places):
    dm, ws, cwd = places
    (ws / "counts.csv").write_text("workspace")
    (cwd / "counts.csv").write_text("cwd")
    assert session_inputs.resolve(dm, "counts.csv") == str(ws / "counts.csv")


def test_a_name_found_nowhere_names_the_workspace_path(places):
    dm, ws, _ = places
    assert session_inputs.resolve(dm, "missing.csv") == str(ws / "missing.csv")


def test_absolute_and_empty_paths_are_unchanged(places, tmp_path):
    dm, _, _ = places
    absolute = str(tmp_path / "elsewhere.csv")
    assert session_inputs.resolve(dm, absolute) == absolute
    assert session_inputs.resolve(dm, "") == ""
    assert session_inputs.resolve(dm, None) is None


def test_a_dotdot_path_reads_what_the_working_directory_read_before(places, tmp_path):
    """``../x`` relative to the working directory stays as given when only it exists."""
    dm, _, _ = places
    (tmp_path / "beside.csv").write_text("x")
    # ws/../beside.csv and cwd/../beside.csv are the same file here: tmp_path/beside.csv
    assert session_inputs.resolve(dm, "../beside.csv") == str(
        dm.workspace_path / "../beside.csv"
    )
    (tmp_path / "cwd" / "sub").mkdir()
    (tmp_path / "cwd" / "only_here.csv").write_text("x")
    assert session_inputs.resolve(dm, "sub/../only_here.csv") == "sub/../only_here.csv"
