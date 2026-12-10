"""A cached dataset is only ever created in data/; loaded files are kept from exports.

data/ also holds the user's own files and the files a session loaded. A cached
dataset summary used to be written over them (``data/<identifier>.csv|json``), so a
user's ``samples.csv`` loaded as modality ``samples`` became a one-row summary.
Nothing tells the cache's own earlier file apart from a user's file that looks like
it, so the cache never replaces a file: it refuses and nothing is written.

The export guard missed files loaded at start-up or on restore (they were kept in
the data manager's own index only), so a file tool could also write over them.
"""

import errno
import hashlib
import json
import os
from unittest.mock import Mock

import pytest

from lobster.core.figures.export_guard import (
    MANAGED_EXPORT_MESSAGE,
    ManagedPathError,
    assert_export_allowed,
)
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.services.data_access.workspace_content_service import (
    ContentType,
    DatasetContent,
    WorkspaceContentService,
)
from lobster.tools.filesystem_tools import create_filesystem_tools
from lobster.tools.workspace_tool import create_write_to_workspace_tool

USER_CSV = "sample_id,condition,age\n" + "".join(
    f"S{i},{'ctrl' if i % 2 else 'treated'},{30 + i}\n" for i in range(20)
)
USER_JSON = '{"samples": ["S1", "S2"], "note": "my own annotations"}\n'
# A user's own files that begin exactly like the cache's output.
LOOKALIKE_CSV = ",".join(DatasetContent.model_fields) + "\nGSE1,my curated title\n"
LOOKALIKE_JSON = '{\n  "identifier": "GSE1",\n  "note": "my own annotations"\n}\n'
USER_FILES = {
    "csv-user": ("csv", USER_CSV),
    "json-user": ("json", USER_JSON),
    "csv-lookalike": ("csv", LOOKALIKE_CSV),
    "json-lookalike": ("json", LOOKALIKE_JSON),
    "csv-lookalike-crlf": ("csv", LOOKALIKE_CSV.replace("\n", "\r\n")),
    "json-lookalike-crlf": ("json", LOOKALIKE_JSON.replace("\n", "\r\n")),
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(dm, identifier, output_format):
    tool = create_write_to_workspace_tool(dm)
    return tool.invoke(
        {"identifier": identifier, "workspace": "data", "output_format": output_format}
    )


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "ws" / "data").mkdir(parents=True)
    return tmp_path / "ws"


@pytest.fixture
def started(ws):
    """A session started on a workspace whose data/ holds the user's samples.csv."""
    (ws / "data" / "samples.csv").write_text(USER_CSV)
    return DataManagerV2(workspace_path=ws)


@pytest.mark.parametrize("output_format", ["csv", "json"])
def test_a_loaded_user_file_is_not_replaced_by_its_summary(started, output_format):
    user_file = started.data_dir / "samples.csv"
    before = _sha(user_file)
    assert started.recorded_input(user_file) == "samples"

    reply = _write(started, "samples", output_format)

    assert _sha(user_file) == before
    if output_format == "csv":
        assert reply == MANAGED_EXPORT_MESSAGE
    else:  # data/samples.json is a new file
        assert "Content Cached Successfully" in reply


@pytest.mark.parametrize("case", list(USER_FILES))
def test_a_user_file_never_loaded_is_not_replaced(ws, case):
    output_format, content = USER_FILES[case]
    dm = DataManagerV2(workspace_path=ws)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "A dataset"}}
    # Placed after the session started, so it was never loaded.
    user_file = ws / "data" / f"gse1.{output_format}"
    user_file.write_bytes(content.encode())
    before = _sha(user_file)

    reply = _write(dm, "GSE1", output_format)

    assert _sha(user_file) == before
    assert f"data/gse1.{output_format} already exists" in reply
    assert "Nothing was written" in reply
    assert "workspace='metadata'" in reply


@pytest.mark.parametrize("output_format", ["csv", "json"])
def test_the_cache_never_rewrites_a_file_even_its_own(ws, output_format):
    dm = DataManagerV2(workspace_path=ws)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "First title"}}
    assert "Content Cached Successfully" in _write(dm, "GSE1", output_format)
    cached = ws / "data" / f"gse1.{output_format}"
    before = _sha(cached)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "Second title"}}

    reply = _write(dm, "GSE1", output_format)

    assert "already exists" in reply and "Nothing was written" in reply
    assert _sha(cached) == before


def test_a_new_cache_file_is_written_and_named(ws):
    dm = DataManagerV2(workspace_path=ws)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "A dataset"}}

    csv_reply = _write(dm, "GSE1", "csv")
    json_reply = _write(dm, "GSE1", "json")

    assert "Content Cached Successfully" in csv_reply
    assert "**File Name**: gse1.csv" in csv_reply
    assert "Error" not in csv_reply
    assert "A dataset" in (ws / "data" / "gse1.csv").read_text()
    assert "Content Cached Successfully" in json_reply
    assert json.loads((ws / "data" / "gse1.json").read_text())["identifier"] == "GSE1"


def test_a_loaded_file_moved_away_is_not_recreated(started, tmp_path):
    user_file = started.data_dir / "samples.csv"
    os.replace(user_file, tmp_path / "moved.csv")

    reply = _write(started, "samples", "csv")

    assert "is a file this session loaded (as modality 'samples')" in reply
    assert not user_file.exists()
    assert (tmp_path / "moved.csv").read_text() == USER_CSV


def test_a_file_that_appears_after_the_checks_is_kept(ws, monkeypatch):
    dm = DataManagerV2(workspace_path=ws)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "A dataset"}}
    target = ws / "data" / "gse1.json"
    recorded_input = dm.recorded_input

    def competitor_writes_first(path):  # the last check before the file is created
        if os.path.basename(path) == target.name and not target.exists():
            target.write_bytes(b"competitor")
        return recorded_input(path)

    monkeypatch.setattr(dm, "recorded_input", competitor_writes_first)

    reply = _write(dm, "GSE1", "json")

    assert "already exists" in reply
    assert target.read_bytes() == b"competitor"


def test_a_write_that_fails_at_close_leaves_no_file(ws, monkeypatch):
    from lobster.services.data_access import workspace_content_service as service

    dm = DataManagerV2(workspace_path=ws)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "A dataset"}}
    target = ws / "data" / "gse1.json"

    class FullDisk:  # half the text lands, then the flush at close fails
        def __init__(self, handle):
            self._handle = handle

        def write(self, text):
            return self._handle.write(text[: len(text) // 2])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._handle.close()
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(
        service, "open", lambda *a, **k: FullDisk(open(*a, **k)), raising=False
    )
    reply = _write(dm, "GSE1", "json")
    monkeypatch.undo()

    assert "No space left on device" in reply
    assert not target.exists()
    assert "Content Cached Successfully" in _write(dm, "GSE1", "json")


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_dangling_link_at_the_target_is_not_followed(ws, tmp_path):
    dm = DataManagerV2(workspace_path=ws)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "A dataset"}}
    referent = tmp_path / "elsewhere.json"
    (ws / "data" / "gse1.json").symlink_to(referent)

    reply = _write(dm, "GSE1", "json")

    assert "already exists" in reply
    assert not referent.exists()


def test_a_mocked_data_manager_reads_as_no_loaded_file(ws):
    dm = Mock(spec=DataManagerV2)
    dm.workspace_path = ws
    service = WorkspaceContentService(data_manager=dm)
    content = DatasetContent(
        identifier="GSE1", sample_count=0, source="test", cached_at="now"
    )

    written = service.write_content(content, ContentType.DATASET, output_format="json")

    assert isinstance(written, str)
    assert json.loads((ws / "data" / "gse1.json").read_text())["identifier"] == "GSE1"


def test_a_file_tool_does_not_write_over_a_file_loaded_at_start_up(started):
    user_file = started.data_dir / "samples.csv"
    before = _sha(user_file)
    write_file = next(
        t
        for t in create_filesystem_tools(started.workspace_path, started)
        if t.name == "write_file"
    )

    write_file.invoke({"path": "data/samples.csv", "content": "replacement\n"})

    assert _sha(user_file) == before


def test_a_restarted_session_keeps_its_start_up_files_from_exports(started):
    user_file = started.data_dir / "samples.csv"
    restarted = DataManagerV2(workspace_path=started.workspace_path)
    del started  # the restarted session alone answers for the file

    with pytest.raises(ManagedPathError):
        assert_export_allowed(restarted.workspace_path, user_file)
