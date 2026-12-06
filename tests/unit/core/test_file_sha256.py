"""Every file-hash helper in the tree returns the standard SHA-256 of the file.

The four helpers used to carry the same 1 MiB block loop. They now use
``hashlib.file_digest``; these cases pin the digest, including a read that
crosses the old block edge.
"""

import hashlib

import pytest

from lobster.cli_internal.commands.light.replay_commands import _sha256 as cli_sha256
from lobster.core.provenance.provenance import _file_sha256
from lobster.core.session_inputs import _sha256 as session_sha256
from lobster.testing.replay_compare import _sha256 as compare_sha256

HELPERS = [
    pytest.param(_file_sha256, id="provenance"),
    pytest.param(session_sha256, id="session-inputs"),
    pytest.param(compare_sha256, id="replay-compare"),
    pytest.param(cli_sha256, id="replay-commands"),
]


@pytest.mark.parametrize("helper", HELPERS)
@pytest.mark.parametrize("size", [0, (2 << 20) + 1], ids=["empty", "2mib-plus-one"])
def test_file_hash_helpers_match_hashlib(tmp_path, helper, size):
    data = bytes(range(256)) * (size // 256) + bytes(size % 256)
    path = tmp_path / "input.bin"
    path.write_bytes(data)

    assert helper(path) == hashlib.sha256(data).hexdigest()
