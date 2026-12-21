"""Every install hint that names a package extra names one that exists.

A refusal that tells the user to install ``lobster-genomics[plink]`` when the
package has no such extra sends them to a command that fails. The hints are
plain strings in the source, so they drift when an extra is renamed, removed or
replaced by a required dependency.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HINT = re.compile(r"\b(lobster-[a-z0-9-]+)\[([a-z0-9,\s-]+)\]")
# A docstring that explains the syntax (lobster/core/component_registry.py).
PLACEHOLDERS = {"extra"}


def extras_by_distribution() -> dict:
    found = {}
    for pyproject in [ROOT / "pyproject.toml", *ROOT.glob("packages/*/pyproject.toml")]:
        project = tomllib.loads(pyproject.read_text())["project"]
        found[project["name"]] = set(project.get("optional-dependencies", {}))
    return found


def source_files():
    yield from (ROOT / "lobster").rglob("*.py")
    for package in ROOT.glob("packages/*/lobster"):
        yield from package.rglob("*.py")


def test_install_hints_name_existing_extras():
    extras = extras_by_distribution()
    missing = []
    for path in source_files():
        for match in HINT.finditer(path.read_text(encoding="utf-8")):
            name = match.group(1)
            if name not in extras:
                continue
            for extra in (e.strip() for e in match.group(2).split(",")):
                if extra not in extras[name] and extra not in PLACEHOLDERS:
                    missing.append(f"{path.relative_to(ROOT)}: {name}[{extra}]")
    assert not missing, "install hints name extras that do not exist:\n" + "\n".join(
        sorted(set(missing))
    )
