"""The file analyzer imports scanpy only when it reads an H5AD file."""

import subprocess  # nosec B404 # the test runs fixed commands
import sys
import textwrap

import anndata as ad
import numpy as np


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # nosec B603 # fixed argument list, no shell
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_the_module_imports_with_scanpy_blocked(tmp_path):
    csv = tmp_path / "counts.csv"
    csv.write_text("gene,a,b\nx,1,2\ny,3,4\n")
    result = _run(f"""
        import sys
        sys.modules["scanpy"] = None  # any import of scanpy now fails
        from lobster.utils.file_analyzer import analyze_file_metadata
        info = analyze_file_metadata({str(csv)!r})
        assert info["row_count"] == 2 and info["has_header"], info
        assert "scanpy" not in sys.modules or sys.modules["scanpy"] is None
        print("ok")
        """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_an_h5ad_file_is_still_read(tmp_path):
    from lobster.utils.file_analyzer import analyze_file_metadata

    path = tmp_path / "small.h5ad"
    adata = ad.AnnData(np.ones((3, 2), dtype=np.float32))
    adata.obs["group"] = ["a", "b", "a"]
    adata.write_h5ad(path)

    info = analyze_file_metadata(path)
    assert info["row_count"] == 3 and info["column_count"] == 2
    assert info["obs_keys"] == ["group"]
