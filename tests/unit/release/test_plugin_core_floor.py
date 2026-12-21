"""Each plugin imports only core modules and names that its lowest allowed core has.

A plugin names the core it runs on as ``lobster-ai~=X.Y``, so pip may install
it next to core X.Y.0. A plugin that imports a core module, or a function or
class from one, added after that installs without complaint and fails on
import. The core's modules and their top-level names at the floor come from a
list taken from git at that release and checked in, never from an installed
wheel or the clone's history, so a shallow clone runs every row.
"""

import ast
import hashlib
import io
import subprocess  # nosec B404
import sys
import tarfile
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, Iterator, List, Optional, Set, Tuple

import pytest
from packaging.requirements import Requirement

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
# Packages with no Python code under lobster/: nothing they import can be missing
NO_LOBSTER_CODE = {"lobster-ai-tui"}  # ships the Go binary
PLUGINS = sorted(
    p.parent
    for p in (ROOT / "packages").glob("*/pyproject.toml")
    if p.parent.name not in NO_LOBSTER_CODE
)
# The core modules and names a plugin imports that its floor core lacks, until
# its lobster-ai floor moves to the release being built (a release decision).
# Exact, so a row fails as soon as its pin moves or its imports change, and
# the plugin must then leave this map. The release contract run allows no
# skipped or expected-failure rows, so a known gap is asserted, not xfailed.
PINNED_TOO_LOW: Dict[str, Set[str]] = {}
# The core's modules and names at each floor a plugin names: a checked-in list
# taken from git at that release (its header has the commit and the command),
# or None for the release being built, which this tree stands for. Replace None
# with a list once that release exists.
CORE_LISTS = {
    "1.3.0": "core_1_3_0.txt",
    "1.3.1": "core_1_3_1.txt",
    "1.3.2": "core_1_3_2.txt",
    # 1.3.5 reached TestPyPI only, from the commit tagged v1.3.5-test
    "1.3.5": "core_1_3_5.txt",
    # 1.3.7 from the frozen commit tagged v1.3.7-test; the production tag waits
    # for approval
    "1.3.7": "core_1_3_7.txt",
    "1.3.8": None,
}
# sha256 of each list's lines, so a list is not edited by hand unnoticed
CORE_LISTS_SHA256 = {
    "core_1_3_0.txt": "b9acacc50f910171d0d3b77dc979713bf684f58ecf9f6a10a004a5596a259a7f",
    "core_1_3_1.txt": "65d980d927c6374d4b9f37fd500189828f12c4f52f61b39379de5827cf653065",
    "core_1_3_2.txt": "c6acd9a4b98f3af5b94093a759e9c99c65c220ecc6d549d300ea8d54b14c3c5d",
    "core_1_3_5.txt": "5c6c41b7785efd8ddb1dde474712a7fdbab82c4d88e64faddf95b1cc2cadb018",
    "core_1_3_7.txt": "438e5911a9c0a766849f5d41a7598316f5352bb4c2b97f1d59da46f64a99a4ba",
}
# Import failures the plugin handles itself
_OPTIONAL = {"ImportError", "ModuleNotFoundError", "Exception"}
# A module's top-level names; None when any name may resolve (a star import or a
# module-level __getattr__)
Names = Optional[FrozenSet[str]]


def _floor(plugin: Path) -> Optional[str]:
    """The lowest core version the plugin allows, as X.Y.Z; None without one."""
    project = tomllib.loads((plugin / "pyproject.toml").read_text())["project"]
    for line in project.get("dependencies", []):
        requirement = Requirement(line)
        if requirement.name != "lobster-ai":
            continue
        for spec in requirement.specifier:
            if spec.operator in ("~=", ">=", "=="):
                parts = spec.version.split(".")
                return ".".join((parts + ["0", "0"])[:3])
    return None


def _modules(paths) -> Set[str]:
    """The modules and packages of files under lobster/, by dotted name."""
    found = set()
    for path in paths:
        parts = Path(path).with_suffix("").parts
        if Path(path).suffix != ".py" or parts[0] != "lobster":
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        found.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
    return found


def _names(tree: ast.Module) -> Names:
    """The names a module defines at its top level, also under an if, try or
    with there; None when any name may resolve."""
    found: Set[str] = set()
    pending = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "__getattr__":
                return None
            found.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                found.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, ast.Import):
            found.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if any(a.name == "*" for a in node.names):
                return None
            found.update(a.asname or a.name for a in node.names)
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            for field in ("body", "orelse", "finalbody"):
                pending.extend(getattr(node, field, []))
            for handler in getattr(node, "handlers", []):
                pending.extend(handler.body)
    return frozenset(found)


def _core(sources: Iterable[Tuple[str, str]]) -> Dict[str, Names]:
    """{module: its names} for (path, source) pairs of files under lobster/; a
    package that only holds modules has no names of its own."""
    core: Dict[str, Names] = {}
    for path, source in sources:
        modules = sorted(_modules([path]), key=len)
        if not modules:
            continue
        for package in modules[:-1]:
            core.setdefault(package, frozenset())
        try:
            core[modules[-1]] = _names(ast.parse(source))
        except SyntaxError:
            core[modules[-1]] = None
    return core


def _listing(version: str, commit: str, tag: Optional[str] = None) -> Optional[str]:
    """The checked-in list for core *version*, from git at *commit*; None when
    this clone does not have the commit. *tag* is the header's tag text
    (default ``v<version>``)."""
    found = subprocess.run(  # nosec B603 B607
        ["git", "-C", str(ROOT), "archive", commit, "lobster"], capture_output=True
    )
    if found.returncode != 0:
        return None
    with tarfile.open(fileobj=io.BytesIO(found.stdout)) as tar:
        core = _core(
            (m.name, tar.extractfile(m).read().decode("utf-8"))
            for m in tar.getmembers()
            if m.isfile() and m.name.endswith(".py")
        )
    lines = [
        f"{module}: {'*' if names is None else ' '.join(sorted(names))}".rstrip()
        for module, names in sorted(core.items())
    ]
    header = [
        f"# Core (lobster-ai) modules and their top-level names at release {version},"
        f" commit {commit} (tag {tag or 'v' + version}).",
        f"# Regenerate: python tests/unit/release/{Path(__file__).name}"
        f" {version} {commit}" + (f" '{tag}'" if tag else ""),
        '# One line per module, "module: names"; "*" means any name may resolve.',
    ]
    return "\n".join(header + lines) + "\n"


def _listed(name: str) -> List[str]:
    """The module lines of a checked-in list, without its # header."""
    text = (FIXTURES / name).read_text(encoding="utf-8")
    return [line for line in text.splitlines() if line and not line.startswith("#")]


@lru_cache(maxsize=None)
def _core_at(floor: str) -> Dict[str, Names]:
    """The core's modules and their names at release *floor*."""
    if floor not in CORE_LISTS:
        pytest.fail(
            f"no list for core {floor}: add one to CORE_LISTS"
            f" (None while {floor} is the release being built)"
        )
    name = CORE_LISTS[floor]
    if name is None:
        return _core_now()
    core: Dict[str, Names] = {}
    for line in _listed(name):
        module, _, names = line.partition(":")
        core[module] = None if names.split() == ["*"] else frozenset(names.split())
    return core


@lru_cache(maxsize=1)
def _core_now() -> Dict[str, Names]:
    return _core(
        (p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8"))
        for p in (ROOT / "lobster").rglob("*.py")
    )


def _optional(tree: ast.AST) -> Set[int]:
    """Nodes under a try that handles an import failure, or under TYPE_CHECKING."""
    skipped = set()
    for node in ast.walk(tree):
        handled = isinstance(node, ast.Try) and any(
            h.type is None
            or {getattr(t, "id", None) for t in getattr(h.type, "elts", [h.type])}
            & _OPTIONAL
            for h in node.handlers
        )
        typing_only = isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(
            node.test
        )
        if handled or typing_only:
            skipped.update(id(n) for part in node.body for n in ast.walk(part))
    return skipped


def _imports(plugin: Path) -> Iterator[Tuple[str, int, str, Optional[str]]]:
    """(file, line, module, name) of each ``lobster.*`` import in the plugin's
    code: the module with name None, and each name taken from it, which may be a
    submodule."""
    for path in sorted((plugin / "lobster").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skipped = _optional(tree)
        for node in ast.walk(tree):
            if id(node) in skipped:
                continue
            if isinstance(node, ast.Import):
                pairs = [(a.name, None) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                pairs = [(node.module, None)]
                pairs += [(node.module, a.name) for a in node.names]
            else:
                continue
            for module, name in pairs:
                if module == "lobster" or module.startswith("lobster."):
                    file = path.relative_to(plugin.parent).as_posix()
                    yield file, node.lineno, module, name


def _missing(plugin: Path, floor: Dict[str, Names]) -> List[str]:
    now = _core_now()
    own = _modules(p.relative_to(plugin) for p in (plugin / "lobster").rglob("*.py"))
    missing = []
    for path, line, module, name in _imports(plugin):
        dotted = f"{module}.{name}" if name else module
        if dotted in now:  # a core module or package
            gone = dotted not in own and dotted not in floor
        elif name and name != "*" and module in now and module not in own:
            # a name taken from a core module; a module the floor lacks is
            # reported on its own
            names = floor.get(module, frozenset())
            gone = module in floor and names is not None and name not in names
        else:
            gone = False
        if gone:
            missing.append(f"{path}:{line} imports {dotted}")
    return missing


@pytest.mark.parametrize("plugin", PLUGINS, ids=[p.name for p in PLUGINS])
def test_a_plugin_imports_only_modules_and_names_its_floor_core_has(plugin):
    floor = _floor(plugin)
    assert floor, f"{plugin.name} names no lowest lobster-ai version"

    missing = _missing(plugin, _core_at(floor))

    known = PINNED_TOO_LOW.get(plugin.name, set())
    assert {m.rsplit(" ", 1)[1] for m in missing} == known, (
        f"{plugin.name} allows lobster-ai {floor}, which lacks:\n"
        + ("\n".join(missing) or "nothing")
        + f"\nPINNED_TOO_LOW lists: {sorted(known)}"
    )


@pytest.mark.parametrize(
    "line, floor",
    [("lobster-ai~=1.3", "1.3.0"), ("lobster-ai>=1.2.4,<2", "1.2.4"), ("numpy", None)],
)
def test_the_floor_is_read_from_the_core_requirement(tmp_path, line, floor):
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "p"\ndependencies = ["{line}"]\n'
    )
    assert _floor(tmp_path) == floor


def test_module_names_come_from_files_under_lobster():
    assert _modules(["lobster/a/__init__.py", "lobster/a/b.py", "x/c.py"]) == {
        "lobster",
        "lobster.a",
        "lobster.a.b",
    }


def test_a_module_taken_by_name_counts_and_the_plugins_own_do_not(tmp_path):
    code = tmp_path / "lobster" / "services" / "analysis"
    code.mkdir(parents=True)
    (code / "bulk_rnaseq_service.py").write_text("")  # its own copy of a core path
    (code / "uses.py").write_text(
        "from lobster.services.analysis import mann_whitney, bulk_rnaseq_service\n"
        "try:\n"
        "    import lobster.services.analysis.mann_whitney\n"
        "except ImportError:\n"
        "    pass\n"
    )
    newer = {
        "lobster.services.analysis.mann_whitney",
        "lobster.services.analysis.bulk_rnaseq_service",
    }
    floor = {m: names for m, names in _core_now().items() if m not in newer}

    missing = _missing(tmp_path, floor)

    assert [m.rsplit(" ", 1)[1] for m in missing] == [
        "lobster.services.analysis.mann_whitney"
    ], missing


def test_a_name_its_floor_module_lacks_counts(tmp_path):
    code = tmp_path / "lobster" / "plugin_x"
    code.mkdir(parents=True)
    (code / "uses.py").write_text(
        "from lobster.config.settings import get_settings, Settings\n"
        "try:\n"
        "    from lobster.config.settings import newer_name\n"
        "except ImportError:\n"
        "    newer_name = None\n"
    )
    floor = {module: None for module in _core_now()}
    floor["lobster.config.settings"] = {"Settings"}

    missing = _missing(tmp_path, floor)

    assert [m.rsplit(" ", 1)[1] for m in missing] == [
        "lobster.config.settings.get_settings"
    ], missing


def test_top_level_names_include_guarded_definitions_and_imports():
    tree = ast.parse(
        "import os.path\n"
        "from x import a as b, c\n"
        "K: int = 1\n"
        "def f(): pass\n"
        "class C: pass\n"
        "try:\n    import yaml\nexcept ImportError:\n    yaml = None\n"
        "if K:\n    G = 2\nelse:\n    H = 3\n"
        "def g():\n    inner = 3\n"
    )

    assert _names(tree) == {"os", "b", "c", "K", "f", "C", "yaml", "G", "H", "g"}


@pytest.mark.parametrize(
    "source", ["from x import *\n", "def __getattr__(name):\n    return name\n"]
)
def test_a_star_import_or_a_module_getattr_lets_any_name_resolve(source):
    assert _names(ast.parse(source)) is None


def test_each_core_list_is_unchanged_and_matches_its_release():
    for version, name in CORE_LISTS.items():
        if name is None:
            continue
        lines = _listed(name)
        joined = "".join(line + "\n" for line in lines)
        digest = hashlib.sha256(joined.encode()).hexdigest()
        assert digest == CORE_LISTS_SHA256[name], name
        assert all(line.startswith("lobster") and ":" in line for line in lines)
        # where this clone has the release commit, the list is what git gives
        text = (FIXTURES / name).read_text(encoding="utf-8")
        first = text.splitlines()[0]
        commit = first.split("commit ")[1].split()[0]
        tag = first.split("(tag ", 1)[1].rsplit(").", 1)[0]
        regenerated = _listing(version, commit, None if tag == f"v{version}" else tag)
        if regenerated is not None:
            assert regenerated == text, name
    assert set(CORE_LISTS_SHA256) == {n for n in CORE_LISTS.values() if n}


def test_a_package_left_out_has_no_lobster_code_and_no_core_floor():
    for name in NO_LOBSTER_CODE:
        package = ROOT / "packages" / name
        assert not (package / "lobster").exists(), name
        assert _floor(package) is None, name
        for path in package.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names = [node.module or ""]
                else:
                    continue
                assert not [
                    n for n in names if n == "lobster" or n.startswith("lobster.")
                ], path


if __name__ == "__main__":
    listing = _listing(sys.argv[1], sys.argv[2], *sys.argv[3:4])
    if listing is None:
        sys.exit(f"git cannot read commit {sys.argv[2]}")
    sys.stdout.write(listing)
