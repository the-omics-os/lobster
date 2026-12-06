"""Saving data from a program that has set up no logging leaves its stdout alone."""

import os
import subprocess  # nosec B404
import sys
import textwrap

import pytest

pytestmark = pytest.mark.unit

PROGRAM = textwrap.dedent("""
    import sys
    from pathlib import Path

    import anndata as ad
    import numpy as np

    from lobster.core.runtime.data_manager import DataManagerV2

    dm = DataManagerV2(workspace_path=Path(sys.argv[1]))
    dm.modalities["x"] = ad.AnnData(X=np.ones((3, 4), dtype=np.float32))
    dm.save_modality("x", "x.h5ad")
    """)


def test_saving_writes_nothing_to_the_programs_stdout(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "LOBSTER_LOG_LEVEL"}
    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", PROGRAM, str(tmp_path / "ws")],
        capture_output=True,
        text=True,
        env=env,
        timeout=240,
    )
    assert result.returncode == 0, result.stderr
    assert any((tmp_path / "ws").rglob("x.h5ad"))
    assert result.stdout == ""
