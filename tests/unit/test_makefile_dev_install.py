"""make dev-install installs every agent package, test targets reuse the venv, and the
pre-commit hook is installed only when the repository has a pre-commit config."""

import re
import shutil
import subprocess  # nosec B404
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAKE = shutil.which("make")


def _makefile_value(name):
    return re.search(rf"^{name} := (.*)$", (ROOT / "Makefile").read_text(), re.M).group(
        1
    )


def test_dev_install_covers_every_agent_package():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    from_extras = {
        re.match(r"[A-Za-z0-9_.-]+", dep).group(0)
        for extra in _makefile_value("DEV_INSTALL_EXTRAS").split(",")
        for dep in extras.get(extra, [])
    }
    local = {Path(p).name for p in _makefile_value("DEV_LOCAL_PACKAGES").split()}

    agent_packages = {
        p.parent.name
        for p in (ROOT / "packages").glob("lobster-*/pyproject.toml")
        if '"lobster.agents"' in p.read_text()
    }
    missing = sorted(agent_packages - from_extras - local)
    assert not missing, f"make dev-install does not install {missing}"


def _sandbox(tmp_path):
    shutil.copy(ROOT / "Makefile", tmp_path / "Makefile")
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    return tmp_path


def _make(cwd, *args):
    return subprocess.run(  # nosec B603
        [MAKE, "--no-print-directory", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.skipif(MAKE is None, reason="needs make")
def test_test_targets_reuse_an_existing_venv(tmp_path):
    out = _make(_sandbox(tmp_path), "-n", "test-fast")

    assert out.returncode == 0, out.stderr
    assert "-m venv" not in out.stdout


@pytest.mark.skipif(MAKE is None, reason="needs make")
@pytest.mark.parametrize("has_config", [True, False])
def test_hook_is_installed_only_with_a_pre_commit_config(tmp_path, has_config):
    sandbox = _sandbox(tmp_path)
    fake = sandbox / ".venv" / "bin" / "pre-commit"
    fake.write_text('#!/bin/sh\necho "$@" > "$(dirname "$0")/called"\n')
    fake.chmod(0o755)
    if has_config:
        (sandbox / ".pre-commit-config.yaml").write_text("repos: []\n")

    out = _make(sandbox, "install-hooks")

    assert out.returncode == 0, out.stderr
    called = sandbox / ".venv" / "bin" / "called"
    if has_config:
        assert called.read_text().strip() == "install"
    else:
        assert not called.exists()
        assert ".pre-commit-config.yaml" in out.stdout
