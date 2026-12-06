"""`lobster-ai[full]` installs on native Windows.

cyvcf2 (lobster-genomics) and harmonypy (lobster-transcriptomics[batch-integration])
publish no Windows wheel and do not build there: cyvcf2 needs htslib, and
harmonypy 2's C++ does not compile with MSVC. Both are declared only off Windows,
and the code that uses them says on Windows that it needs WSL 2.
"""

import tomllib
from pathlib import Path

import pytest
from packaging.markers import Marker
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[3]

# Only the keys a dependency marker can test for a platform; the rest come from
# the running interpreter.
PLATFORMS = {
    "windows": {"sys_platform": "win32", "platform_system": "Windows", "os_name": "nt"},
    "linux": {"sys_platform": "linux", "platform_system": "Linux", "os_name": "posix"},
    "macos": {
        "sys_platform": "darwin",
        "platform_system": "Darwin",
        "os_name": "posix",
    },
}

NO_WINDOWS_BUILD = [
    ("packages/lobster-genomics/pyproject.toml", None, "cyvcf2"),
    (
        "packages/lobster-transcriptomics/pyproject.toml",
        "batch-integration",
        "harmonypy",
    ),
]


def requirement(pyproject: str, extra, name: str) -> Requirement:
    project = tomllib.loads((ROOT / pyproject).read_text())["project"]
    entries = (
        project["optional-dependencies"][extra] if extra else project["dependencies"]
    )
    found = [Requirement(entry) for entry in entries if Requirement(entry).name == name]
    assert len(found) == 1, found
    return found[0]


@pytest.mark.parametrize("pyproject, extra, name", NO_WINDOWS_BUILD)
def test_not_installed_on_windows(pyproject, extra, name):
    marker = requirement(pyproject, extra, name).marker
    assert marker is not None
    assert not marker.evaluate(PLATFORMS["windows"])


@pytest.mark.parametrize("pyproject, extra, name", NO_WINDOWS_BUILD)
@pytest.mark.parametrize("system", ["linux", "macos"])
def test_still_installed_on_linux_and_macos(pyproject, extra, name, system):
    marker = requirement(pyproject, extra, name).marker
    assert marker is None or marker.evaluate(PLATFORMS[system])


def windows_resolution(lock: dict, name: str, extras: list) -> set:
    """Every package name the lock installs on Windows for ``name[extras]``."""
    env = {**PLATFORMS["windows"], "platform_machine": "AMD64"}
    packages = {}
    for package in lock["package"]:
        packages.setdefault(package["name"], []).append(package)
    seen, todo = set(), [(name, tuple(extras))]
    while todo:
        current, wanted = todo.pop()
        if (current, wanted) in seen:
            continue
        seen.add((current, wanted))
        for package in packages.get(current, []):
            deps = list(package.get("dependencies", []))
            for extra in wanted:
                deps += package.get("optional-dependencies", {}).get(extra, [])
            for dep in deps:
                if "marker" in dep and not Marker(dep["marker"]).evaluate(env):
                    continue
                todo.append((dep["name"], tuple(dep.get("extra", ()))))
    return {current for current, _ in seen}


def test_full_resolves_on_windows_without_them():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    names = windows_resolution(lock, "lobster-ai", ["full"])
    assert {"lobster-genomics", "lobster-transcriptomics"} <= names
    assert not {"cyvcf2", "harmonypy"} & names
