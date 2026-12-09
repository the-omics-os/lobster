"""One reader for an entry's SRA sample files, used by both queue paths.

Characterisation: the parallel worker and the sequential loop inside
``process_metadata_queue`` read an entry's ``sra_*_samples`` workspace files the
same way, so the read lives in one closure and both paths call it. Behaviour is
covered by the metadata package's queue tests; this file pins the shape that makes
the two paths agree.
"""

from pathlib import Path

MODULE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "lobster-metadata"
    / "lobster"
    / "agents"
    / "metadata_assistant"
    / "metadata_assistant.py"
)


def test_one_reader_serves_both_queue_paths():
    source = MODULE.read_text()
    assert "def _read_sra_samples(entry):" in source
    assert source.count("= _read_sra_samples(entry)") == 2


def test_the_read_loop_is_not_copied_again():
    source = MODULE.read_text()
    # One SRA filter in the queue-preparation tool, one in the shared reader.
    assert (
        source.count('ws_key.startswith("sra_") and ws_key.endswith("_samples")') == 2
    )
    # One per-file debug line: the reader's.
    assert source.count('f"Processing SRA sample file: {ws_key} for entry') == 1
