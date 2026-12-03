"""Reading VCF without cyvcf2: Windows users are told it needs WSL 2.

lobster-genomics declares cyvcf2 only off Windows (it has no Windows build), so
on Windows the package installs without it and the loader must say why.
"""

import os
import subprocess  # nosec B404 # runs this interpreter on a fixed import check
import sys

import pytest

from lobster.core.adapters.genomics.vcf_adapter import VCFAdapter


@pytest.fixture
def vcf_file(tmp_path):
    path = tmp_path / "calls.vcf"
    path.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    )
    return path


@pytest.fixture
def no_cyvcf2(monkeypatch):
    monkeypatch.setitem(sys.modules, "cyvcf2", None)


def test_windows_names_wsl2(no_cyvcf2, monkeypatch, vcf_file):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ImportError) as raised:
        VCFAdapter(strict_validation=False).from_source(vcf_file)
    assert "WSL 2" in str(raised.value)
    assert "Install with" not in str(raised.value)


def test_elsewhere_keeps_the_install_hint(no_cyvcf2, monkeypatch, vcf_file):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(ImportError, match="Install with"):
        VCFAdapter(strict_validation=False).from_source(vcf_file)


def test_modules_import_without_cyvcf2():
    code = (
        "import sys; sys.modules['cyvcf2'] = None\n"
        "import lobster.core.adapters.genomics.vcf_adapter\n"
        "import lobster.agents.genomics.genomics_expert\n"
    )
    pytest.importorskip("lobster.agents.genomics.genomics_expert")
    done = subprocess.run(  # nosec B603
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
