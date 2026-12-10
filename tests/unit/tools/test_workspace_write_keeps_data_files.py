"""write_to_workspace(workspace="data") never replaces a file it did not write.

data/ also holds the user's own files and the files a session loaded. A cached
dataset summary used to be written over them (``data/<identifier>.csv|json``),
so a user's ``samples.csv`` loaded as modality ``samples`` became a one-row
summary. Now such a target is refused and nothing is written; the tool's own
earlier cache file for the identifier can still be refreshed.
"""

import hashlib
import json

import pytest

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.tools.workspace_tool import create_write_to_workspace_tool

USER_CSV = "sample_id,condition,age\n" + "".join(
    f"S{i},{'ctrl' if i % 2 else 'treated'},{30 + i}\n" for i in range(20)
)
USER_JSON = '{"samples": ["S1", "S2"], "note": "my own annotations"}\n'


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


def test_a_loaded_user_file_is_not_replaced_by_its_summary(ws):
    user_file = ws / "data" / "samples.csv"
    user_file.write_text(USER_CSV)
    before = _sha(user_file)
    dm = DataManagerV2(workspace_path=ws)
    assert dm.recorded_input(user_file) == "samples"

    reply = _write(dm, "samples", "csv")

    assert _sha(user_file) == before
    assert "data/samples.csv" in reply
    assert "this session loaded (as modality 'samples')" in reply
    assert "Nothing was written" in reply
    assert "Content Cached Successfully" not in reply


@pytest.mark.parametrize(
    "output_format,content", [("csv", USER_CSV), ("json", USER_JSON)]
)
def test_a_user_file_never_loaded_is_not_replaced(ws, output_format, content):
    dm = DataManagerV2(workspace_path=ws)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "A dataset"}}
    # Placed after the session started, so it was never loaded.
    user_file = ws / "data" / f"gse1.{output_format}"
    user_file.write_text(content)
    before = _sha(user_file)

    reply = _write(dm, "GSE1", output_format)

    assert _sha(user_file) == before
    assert f"data/gse1.{output_format}" in reply
    assert "was not written by write_to_workspace" in reply
    assert "Nothing was written" in reply


@pytest.mark.parametrize("output_format", ["csv", "json"])
def test_the_tools_own_cache_file_is_refreshed(ws, output_format):
    dm = DataManagerV2(workspace_path=ws)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "First title"}}
    assert "Content Cached Successfully" in _write(dm, "GSE1", output_format)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "Second title"}}

    reply = _write(dm, "GSE1", output_format)

    assert "Content Cached Successfully" in reply
    text = (ws / "data" / f"gse1.{output_format}").read_text()
    assert "Second title" in text and "First title" not in text
    if output_format == "json":
        assert json.loads(text)["identifier"] == "GSE1"


def test_a_csv_cache_reply_names_the_file(ws):
    dm = DataManagerV2(workspace_path=ws)
    dm.metadata_store["GSE1"] = {"metadata": {"title": "A dataset"}}

    reply = _write(dm, "GSE1", "csv")

    assert "Content Cached Successfully" in reply
    assert "**File Name**: gse1.csv" in reply
    assert "Error" not in reply
