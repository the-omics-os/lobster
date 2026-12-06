"""A reply that says it saved a file this session wrote is not corrected.

Tools report saves in many forms ("Saved PNG: <path>", "Files written: ..."), and
not all of them read as "saved ... to <path>". A reply naming such a file ended with
"Correction: No tool reported saving it" although the file was there. A file written
since the session began is a save; a file older than the session is still corrected.
"""

import os
import time

from lobster.core.governance.reply_facts import ReplyFacts

REPLY = "I saved the volcano plot to plots/volcano.png."


def _facts(tmp_path):
    facts = ReplyFacts(tmp_path)
    facts.start_turn("Plot the volcano and save it.")
    return facts


def test_a_file_written_this_session_is_not_corrected(tmp_path):
    facts = _facts(tmp_path)
    (tmp_path / "plots").mkdir()
    (tmp_path / "plots" / "volcano.png").write_bytes(b"png")
    facts.add_tool_output("create_volcano_plot", "Saved PNG: plots/volcano.png")
    assert facts.correction(REPLY) == ""


def test_a_file_older_than_the_session_is_still_corrected(tmp_path):
    (tmp_path / "plots").mkdir()
    old = tmp_path / "plots" / "volcano.png"
    old.write_bytes(b"png")
    an_hour_ago = time.time() - 3600
    os.utime(old, (an_hour_ago, an_hour_ago))
    note = _facts(tmp_path).correction(REPLY)
    assert "No tool reported saving `plots/volcano.png`." in note


def test_a_missing_file_is_still_corrected(tmp_path):
    note = _facts(tmp_path).correction(REPLY)
    assert "No tool reported saving `plots/volcano.png`." in note
