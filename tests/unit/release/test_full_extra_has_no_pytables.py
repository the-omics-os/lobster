"""No published extra installs PyTables, and uv.lock does not contain it.

PyTables (`tables`) unpickles HDF5 attributes when it reads them
(GHSA-3r7g-mq96-7hhc, no patched release), and no Lobster code reads through
it. Resolved against uv.lock, the dependencies the published extras install
must not contain it. The tests that write pandas HDF fixtures install it
themselves in CI, outside the lock.
"""

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def resolved(lock: dict, name: str, extras: list) -> set:
    """Every package name the lock installs for ``name[extras]``."""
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
            todo += [(d["name"], tuple(d.get("extra", ()))) for d in deps]
    return {current for current, _ in seen}


@pytest.mark.parametrize("extra", ["full", "all"])
def test_the_extra_installs_no_pytables(extra):
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    names = resolved(lock, "lobster-ai", [extra])
    assert "lobster-transcriptomics" in names  # the walk reaches the plugins
    assert "tables" not in names


def test_the_lock_has_no_pytables():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    assert "tables" not in {package["name"] for package in lock["package"]}
