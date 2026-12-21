"""The root ``full`` extra installs every agent package, and every install hint in
core names an extra that exists."""

import ast
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AGENT_PACKAGES = {
    "lobster-transcriptomics",
    "lobster-genomics",
    "lobster-proteomics",
    "lobster-metabolomics",
    "lobster-ml",
    "lobster-drug-discovery",
    "lobster-research",
    "lobster-metadata",
    "lobster-visualization",
    "lobster-structural-viz",
}
NOT_AGENT_PACKAGES = {"lobster-vector", "lobster-ai-tui"}
_REQUIREMENT = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[([^\]]*)\])?")
_SELF_EXTRA = re.compile(r"lobster-ai\[([a-z0-9,-]+)\]")


def _extras(pyproject: Path) -> dict:
    with pyproject.open("rb") as f:
        return tomllib.load(f)["project"].get("optional-dependencies", {})


ROOT_EXTRAS = _extras(ROOT / "pyproject.toml")


def _package_extras(name: str) -> dict:
    return _extras(ROOT / "packages" / name / "pyproject.toml")


def _installed_by(extra: str, seen=None) -> set:
    """Package names an extra of lobster-ai installs, following self-extras."""
    seen = set() if seen is None else seen
    if extra in seen:
        return set()
    seen.add(extra)
    names = set()
    for requirement in ROOT_EXTRAS[extra]:
        name, extras = _REQUIREMENT.match(requirement).groups()
        if name == "lobster-ai":
            for inner in extras.split(","):
                names |= _installed_by(inner.strip(), seen)
        else:
            names.add(name)
    return names


def test_full_installs_every_agent_package():
    installed = _installed_by("full")
    assert AGENT_PACKAGES <= installed, sorted(AGENT_PACKAGES - installed)
    assert not installed & NOT_AGENT_PACKAGES


def test_every_full_requirement_names_extras_that_exist():
    for requirement in ROOT_EXTRAS["full"]:
        name, extras = _REQUIREMENT.match(requirement).groups()
        known = ROOT_EXTRAS if name == "lobster-ai" else _package_extras(name)
        for extra in filter(None, (e.strip() for e in (extras or "").split(","))):
            assert extra in known, f"{requirement}: no extra {extra!r}"


def _core_hints():
    """(where, package, extras) for each install hint in core source."""
    for path in sorted((ROOT / "lobster").rglob("*.py")):
        if "scaffold" in path.parts:
            continue  # templates for generated packages, not core hints
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(
                node,
                (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
            )
            and ast.get_docstring(node) is not None
        }
        where = path.relative_to(ROOT)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", None))
                == "get_install_command"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                value = node.args[0].value
                is_extra = any(
                    k.arg == "is_extra" and getattr(k.value, "value", False)
                    for k in node.keywords
                )
                if is_extra:
                    yield f"{where}:{node.lineno}", "lobster-ai", value
                else:
                    name, extras = _REQUIREMENT.match(value).groups()
                    if extras:
                        yield f"{where}:{node.lineno}", name, extras
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
            ):
                for extras in _SELF_EXTRA.findall(node.value):
                    yield f"{where}:{node.lineno}", "lobster-ai", extras


HINTS = list(_core_hints())


def test_core_has_install_hints_to_check():
    assert any(package == "lobster-ai" for _, package, _ in HINTS)


@pytest.mark.parametrize("where,package,extras", HINTS, ids=[h[0] for h in HINTS])
def test_each_install_hint_names_an_extra_that_exists(where, package, extras):
    known = ROOT_EXTRAS if package == "lobster-ai" else _package_extras(package)
    for extra in (e.strip() for e in extras.split(",")):
        assert extra in known, f"{where}: {package}[{extra}] does not exist"
