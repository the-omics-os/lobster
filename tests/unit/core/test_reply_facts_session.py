"""A continued session keeps what its earlier processes' tools reported.

`lobster query`, `lobster chat`, the terminal UI and a continued MCP run load the
saved conversation into a new process. A reply there that restates a catalog
record or a saved path from that conversation is not corrected; a record no tool
reported in any process of the session still is.
"""

import json

from lobster.core.client import AgentClient
from lobster.core.governance.reply_facts import ReplyFacts
from tests.unit.core.test_client_stream_narrator_boundary import _make_client

UID = "ywHYMrjdP7GQ0000"
SAVED = ".lobster_workspace/data/pbmc_hv.h5ad"
REPORT = (
    f"**File**: {SAVED}\n"
    f"**Catalog**: recorded as `{SAVED}`, version 1 (artifact {UID}).\n"
)
RESTATED = f"Earlier I saved it to `{SAVED}`; the catalog record is `{UID}`."


def _first_process(tmp_path):
    client = _make_client(tmp_path, [])
    client.reply_facts.add_tool_output("save_modality", REPORT)
    client.reply_facts.add_save(
        SAVED, f"**Catalog**: recorded as `{SAVED}`, version 1."
    )
    path = AgentClient._save_session_json(client)
    assert path is not None
    return path


def test_the_saved_session_carries_the_reported_facts(tmp_path):
    saved = json.loads(_first_process(tmp_path).read_text())
    assert UID in saved["reply_facts"]["uids"]
    assert SAVED in saved["reply_facts"]["paths"]


def test_a_continued_session_does_not_correct_a_restated_fact(tmp_path):
    path = _first_process(tmp_path)
    client = _make_client(tmp_path, [])
    assert client.load_session(path)["success"]
    client.reply_facts.start_turn("what did you save?")
    assert client.reply_facts.correction(RESTATED) == ""


def test_a_continued_session_still_corrects_an_invented_record(tmp_path):
    path = _first_process(tmp_path)
    client = _make_client(tmp_path, [])
    client.load_session(path)
    client.reply_facts.start_turn("what did you save?")
    note = client.reply_facts.correction("The record is `AbCdEfGh12345678`.")
    assert "No tool reported `AbCdEfGh12345678`" in note


def test_a_session_saved_without_facts_loads_with_none(tmp_path):
    path = _first_process(tmp_path)
    saved = json.loads(path.read_text())
    del saved["reply_facts"]
    path.write_text(json.dumps(saved))
    client = _make_client(tmp_path, [])
    assert client.load_session(path)["success"]
    assert UID in client.reply_facts.correction(RESTATED)


def test_restore_takes_strings_only(tmp_path):
    facts = ReplyFacts(tmp_path)
    facts.restore({"uids": [UID, 7, None], "paths": [SAVED, {"x": 1}]})
    facts.restore("not a dict")
    facts.restore({"uids": "AbCdEfGh12345678", "paths": None})
    assert facts.to_dict() == {"uids": [UID], "paths": [SAVED]}
