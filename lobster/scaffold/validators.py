"""
Post-generation plugin validation.

Provides AST-level and structural checks for generated plugin packages.
Used by `lobster validate-plugin <dir>` CLI command.

Ten validation checks (ordered by severity):
1. PEP 420 compliance — no __init__.py at lobster/ or lobster/agents/ level
2. pyproject.toml entry points — lobster.agents group exists with correct format
3. AGENT_CONFIG position — before heavy imports in an agent module; a separate config
   module an entry point names imports only the standard library, typing and
   lobster.config.agent_registry (AST check)
4. Factory signature — the factory each entry point's AGENT_CONFIG names has the
   standard parameters
5. AQUADIF metadata — each @tool in any module under lobster/agents/ has valid metadata
6. Provenance calls — each tool with provenance: True calls log_tool_usage(ir=...) itself,
   with an ir other than None
7. No core imports — no module under lobster/agents/ imports another package's
   lobster.agents.<domain>.<module>; the package's own domains may import one another
8. No ImportError guards — no ImportError-based discovery or optional-import guards
   that remove tools; service availability flags alone do not imply missing tools
9. Figure contract — tests use FigureContractTestMixin or ToolContractTestMixin and
   every provenance-primary tool has a case or a skip declaration.
   This is a PRESENCE check only, never behavioural acceptance: the contract assertion itself is
   executed by the package's own pytest run
   (lobster.testing.contract_mixins.FigureContractTestMixin). Only LITERAL tool names in
   ``FigureToolCase``, ``ToolCase``, ``RecordedResponseCase`` and ``ChainStep`` calls
   and literal skip keys are seen, including called package-local recipe helpers
   (no execution); non-literal ones are reported as "not checked". A
   ToolContractTestMixin class with non-literal declarations can also name tools
   in literal expected_tools; these warn and defer coverage to the executed kit.
10. Prompt size — system prompt plus tool descriptions of each expert, against
   PROMPT_BUDGET_CHARS; a warning, never a failure. The one check that runs the
   package's code: it builds each agent with an inert model, so the package must
   be installed from this folder.

The lobster-dev skill's scripts/validate_plugin.py runs ``lobster validate-plugin``, so it
has no checks of its own to keep aligned.
"""

import ast
import contextvars
import os
import stat
import sys
import tokenize
import traceback
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List, Optional, Tuple

# Delta 1: Import has_provenance_call from aquadif.py, don't reimplement
from lobster.config.aquadif import (
    PROVENANCE_REQUIRED,
    AquadifCategory,
    has_provenance_call,
)


@dataclass
class ValidationResult:
    """A single validation check result."""

    check: str
    passed: bool
    message: str
    severity: str = "error"  # "error" or "warning"


def validate_plugin(plugin_dir: Path) -> List[ValidationResult]:
    """Validate a plugin package for contract compliance.

    Runs 10 checks against the plugin directory. Each check runs on
    its own: one that raises is a named failure, and the others still run.
    Entries that are not regular files are never opened; a last "Files read"
    result names them.

    Args:
        plugin_dir: Root directory of the plugin package

    Returns:
        List of ValidationResult objects (all checks, pass or fail)
    """
    checks = (
        ("PEP 420 compliance", _check_pep420),
        ("Entry points", _check_entry_points),
        ("AGENT_CONFIG position", _check_agent_config_position),
        ("Factory signature", _check_factory_signature),
        ("AQUADIF metadata", _check_aquadif_metadata),
        ("Provenance calls", _check_provenance_calls),
        ("Import boundaries", _check_import_boundaries),
        ("No ImportError guard", _check_no_import_error_guard),
        ("Figure contract (D8)", _check_figure_contract),
        ("Prompt size", _check_prompt_size),
    )
    results = []
    passed_over = set()
    token = _PASSED_OVER.set(passed_over)
    try:
        for number, (name, check) in enumerate(checks, 1):
            try:
                found = check(plugin_dir)
            except Exception as e:  # one check's bug must not hide the others
                found = ValidationResult(
                    name,
                    False,
                    f"check {number} could not finish: {type(e).__name__} at "
                    f"{_raised_at(e)}",
                    "error",
                )
            results.extend(found if isinstance(found, list) else [found])
    finally:
        _PASSED_OVER.reset(token)
    if passed_over:
        results.append(
            ValidationResult(
                "Files read",
                True,
                "passed over, as not regular files (a folder, a FIFO, a device or "
                "a broken link), which no check opens: "
                + ", ".join(
                    sorted(
                        Path(os.path.relpath(p, plugin_dir)).as_posix()
                        for p in passed_over
                    )
                ),
                "warning",
            )
        )
    return results


def _raised_at(error: BaseException) -> str:
    """``file:line`` where *error* was raised: the deepest frame in this module,
    else the deepest frame."""
    frames = traceback.extract_tb(error.__traceback__)
    frame = ([f for f in frames if f.filename == __file__] or frames)[-1]
    return f"{os.path.basename(frame.filename)}:{frame.lineno}"


# The entries checks passed over as not regular files, while validate_plugin runs.
_PASSED_OVER: contextvars.ContextVar = contextvars.ContextVar(
    "_PASSED_OVER", default=None
)


def _regular_file(path: Path) -> bool:
    """True when *path* is a regular file, also through a symlink: what every
    check asks before it opens or parses a file. Anything else (a folder, a
    FIFO, a socket, a device, a broken link) is passed over and named in the
    "Files read" result: Python never imports it, and opening a FIFO blocks."""
    try:
        if stat.S_ISREG(os.stat(path).st_mode):
            return True
    except (OSError, ValueError):
        pass
    passed_over = _PASSED_OVER.get()
    if passed_over is not None and os.path.lexists(path):
        passed_over.add(path)
    return False


def _open_regular(path: Path):
    """*path* opened for binary reading without waiting on a FIFO; OSError when
    it is not a regular file once open (it may have changed since it was
    listed)."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    f = open(os.open(path, flags), "rb")
    if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
        f.close()
        raise OSError(f"{path.name} is not a regular file")
    return f


def _read_source(path: Path) -> str:
    """A module's text, decoded as Python decodes it (coding cookie, BOM, else
    UTF-8). A file that cannot be read or decoded raises SyntaxError, so each
    check reports it as it reports a syntax error instead of crashing."""
    try:
        with _open_regular(path) as f:
            encoding, _ = tokenize.detect_encoding(f.readline)
            f.seek(0)
            data = f.read()
        return data.decode(encoding)
    except (OSError, UnicodeDecodeError, LookupError) as e:
        raise SyntaxError(f"cannot be read: {e}") from e


class _TooDeep(SyntaxError):
    """Python's parser ran out of depth on a module that may well be valid."""


def _parse_module(path: Path) -> ast.AST:
    """The module's AST; anything that stops Python parsing it raises SyntaxError.
    Running out of parser depth raises its subclass ``_TooDeep``: that limit moves
    with the caller's stack, so Python itself may import the module."""
    source = _read_source(path)
    try:
        return ast.parse(source)
    except (RecursionError, MemoryError) as e:
        raise _TooDeep(
            f"too deeply nested for the static reader to parse ({type(e).__name__}); "
            "Python may not import it either, which the contract tests' import "
            "decides"
        ) from e
    except ValueError as e:
        raise SyntaxError(f"cannot be parsed: {type(e).__name__}: {e}") from e


def _listdir(folder: Path) -> List[Path]:
    """The entries of *folder*, sorted; none when it cannot be listed."""
    try:
        return [folder / name for name in sorted(os.listdir(folder))]
    except OSError:
        return []


def _find_agent_modules(plugin_dir: Path) -> List[Path]:
    """Find agent modules in flat and domain layouts, excluding test modules."""
    return [p for p in _agent_python_files(plugin_dir) if p.name != "__init__.py"]


def _check_pep420(plugin_dir: Path) -> ValidationResult:
    """Check 1: PEP 420 compliance — no __init__.py at namespace boundaries."""
    violations = []
    lobster_init = plugin_dir / "lobster" / "__init__.py"
    agents_init = plugin_dir / "lobster" / "agents" / "__init__.py"

    # Python makes a regular package only of a regular __init__.py file.
    if _regular_file(lobster_init):
        violations.append("lobster/__init__.py")
    if _regular_file(agents_init):
        violations.append("lobster/agents/__init__.py")

    if violations:
        return ValidationResult(
            check="PEP 420 compliance",
            passed=False,
            message=f"Namespace boundary files exist (must be deleted): {', '.join(violations)}",
        )
    return ValidationResult(
        check="PEP 420 compliance",
        passed=True,
        message="No __init__.py at namespace boundaries",
    )


def _check_entry_points(plugin_dir: Path) -> List[ValidationResult]:
    """Check 2: pyproject.toml has lobster.agents entry points."""
    results = []
    pyproject = plugin_dir / "pyproject.toml"

    if not _regular_file(pyproject):
        results.append(
            ValidationResult(
                check="Entry points",
                passed=False,
                message=(
                    "pyproject.toml is not a regular file, so its entry points "
                    "cannot be read"
                    if os.path.lexists(pyproject)
                    else "pyproject.toml not found"
                ),
            )
        )
        return results

    try:
        import tomllib

        with _open_regular(pyproject) as f:
            parsed = tomllib.load(f)

        eps = (
            parsed.get("project", {}).get("entry-points", {}).get("lobster.agents", {})
        )
        if not eps:
            results.append(
                ValidationResult(
                    check="Entry points",
                    passed=False,
                    message="No lobster.agents entry points found in pyproject.toml",
                )
            )
        else:
            # Check format: value should end with :AGENT_CONFIG
            for name, value in eps.items():
                if not value.endswith(":AGENT_CONFIG"):
                    results.append(
                        ValidationResult(
                            check="Entry points",
                            passed=False,
                            message=f"Entry point '{name}' value must end with ':AGENT_CONFIG', got '{value}'",
                        )
                    )
                else:
                    results.append(
                        ValidationResult(
                            check="Entry points",
                            passed=True,
                            message=f"Entry point '{name}' = '{value}'",
                        )
                    )

    except Exception as e:
        results.append(
            ValidationResult(
                check="Entry points",
                passed=False,
                message=f"Failed to parse pyproject.toml: {e}",
            )
        )

    return results


def _check_agent_config_position(plugin_dir: Path) -> List[ValidationResult]:
    """Check 3: where AGENT_CONFIG lives (AST check).

    A config module that a ``lobster.agents`` entry point names, apart from its
    agent module, imports only the standard library, typing and
    ``lobster.config.agent_registry`` when loaded: itself, the packages Python
    imports before it, and the package's own modules it imports. In an agent
    module, AGENT_CONFIG comes before any LangChain or LangGraph import.

    Neither makes discovery light today: ``entry.load()`` imports the whole
    module an entry point names, and a package's ``lobster.states`` entry
    points load its state module, which imports LangGraph in the scaffold and
    in the shipped packages that declare one.
    """
    results = []
    config_modules = _config_modules(plugin_dir)
    for path, (name, module) in config_modules.items():
        results.append(_light_config_result(plugin_dir, path, name, module))

    for module_path in _find_agent_modules(plugin_dir):
        if module_path in config_modules:
            continue
        if module_path.name in (
            "shared_tools.py",
            "state.py",
            "config.py",
            "prompts.py",
            "conftest.py",
        ):
            continue

        try:
            tree = _parse_module(module_path)
        except _TooDeep as e:
            results.append(
                ValidationResult(
                    check="AGENT_CONFIG position",
                    passed=True,
                    message=f"{module_path.name}: {e}; its AGENT_CONFIG position "
                    "is not checked",
                    severity="warning",
                )
            )
            continue
        except SyntaxError as e:
            results.append(
                ValidationResult(
                    check="AGENT_CONFIG position",
                    passed=False,
                    message=f"{module_path.name}: syntax error: {e}",
                )
            )
            continue

        # Find AGENT_CONFIG assignment position
        config_line = None
        heavy_import_line = None

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "AGENT_CONFIG":
                        config_line = node.lineno
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [alias.name for alias in getattr(node, "names", [])]
                if any(m.startswith(("langgraph", "langchain")) for m in [mod] + names):
                    if heavy_import_line is None or node.lineno < heavy_import_line:
                        heavy_import_line = node.lineno

        if config_line is None:
            # Not every .py file needs AGENT_CONFIG — skip non-agent modules
            continue

        if heavy_import_line and config_line > heavy_import_line:
            results.append(
                ValidationResult(
                    check="AGENT_CONFIG position",
                    passed=False,
                    message=f"{module_path.name}: AGENT_CONFIG at line {config_line} is after heavy import at line {heavy_import_line}",
                )
            )
        else:
            results.append(
                ValidationResult(
                    check="AGENT_CONFIG position",
                    passed=True,
                    message=f"{module_path.name}: AGENT_CONFIG at line {config_line} (before heavy imports)",
                )
            )

    return results


# What a config module may import (check 3), besides the standard library.
_LIGHT_IMPORTS = frozenset({"lobster.config.agent_registry"})


def _config_modules(plugin_dir: Path) -> dict:
    """``path -> (entry point, module)`` for each module a ``lobster.agents``
    entry point names that is not its agent module: the factory its config
    names is elsewhere, and it defines no function taking ``data_manager``."""
    found = {}
    for name, value in _entry_points(plugin_dir):
        module, _, attr = value.partition(":")
        path = _package_module(plugin_dir, module.strip())
        if path is None or path in found:
            continue
        try:
            tree = _parse_module(path)
        except SyntaxError:
            continue  # the module checks and check 4 report it
        if any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(
                x.arg == "data_manager"
                for x in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            )
            for node in tree.body
        ):
            continue
        dotted, _ = _config_factory(plugin_dir, path, attr.strip() or "AGENT_CONFIG")
        if dotted is not None and _factory_def(plugin_dir, dotted)[1] == path:
            continue
        found[path] = (name, module.strip())
    return found


def _load_time_imports(tree: ast.AST):
    """The imports a module runs when it is loaded: not in a function or
    lambda body, nor under ``if TYPE_CHECKING:``."""
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        elif isinstance(node, ast.If) and _callee(node.test) == "TYPE_CHECKING":
            stack.extend(node.orelse)
        else:
            stack.extend(
                child
                for child in ast.iter_child_nodes(node)
                if isinstance(child, (ast.stmt, ast.excepthandler, ast.match_case))
            )


def _imported_modules(plugin_dir: Path, path: Path, node: ast.AST) -> List[str]:
    """The dotted modules one import statement in *path* loads: ``a.b`` for
    ``import a.b``; ``a`` and, for each name, ``a.<name>`` when that is a
    module of this package, for ``from a import <name>``."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    parts = (node.module or "").split(".") if node.module else []
    if node.level:
        here = list(Path(os.path.relpath(path, plugin_dir)).parent.parts)
        if node.level - 1 > len(here):
            return []
        parts = here[: len(here) - (node.level - 1)] + parts
    base = ".".join(parts)
    found = [base] if base else []
    for alias in node.names:
        dotted = f"{base}.{alias.name}" if base else alias.name
        if alias.name != "*" and _package_module(plugin_dir, dotted) is not None:
            found.append(dotted)
    return found


def _heavy_imports(
    plugin_dir: Path, module: str, seen: set
) -> List[Tuple[Path, int, str]]:
    """``(file, line, module)`` for each import loading *module* runs that is
    not the standard library, typing or lobster.config.agent_registry: in the
    package's own ``__init__.py`` files Python loads first, in the module, and
    in the package's modules they import, followed the same way."""
    parts = module.split(".")
    files = [
        _package_module(plugin_dir, ".".join(parts[:i]))
        for i in range(3, len(parts) + 1)  # lobster and lobster.agents are namespaces
    ]
    heavy = []
    for path in files:
        if path is None or path in seen:
            continue
        seen.add(path)
        try:
            tree = _parse_module(path)
        except SyntaxError:
            continue  # the module checks report it
        for node in _load_time_imports(tree):
            for dotted in _imported_modules(plugin_dir, path, node):
                top = dotted.split(".")[0]
                if top in sys.stdlib_module_names or dotted in _LIGHT_IMPORTS:
                    continue
                if dotted == "lobster.config" and isinstance(node, ast.ImportFrom):
                    if all(a.name == "agent_registry" for a in node.names):
                        continue
                if _package_module(plugin_dir, dotted) is not None or os.path.isdir(
                    plugin_dir.joinpath(*dotted.split("."))
                ):  # the package's own module, or a namespace folder of it
                    heavy.extend(_heavy_imports(plugin_dir, dotted, seen))
                else:
                    heavy.append((path, node.lineno, dotted))
    return heavy


def _light_config_result(
    plugin_dir: Path, path: Path, name: str, module: str
) -> ValidationResult:
    """Check 3's result for the config module *path* that entry point *name* names."""
    agents = plugin_dir / "lobster" / "agents"

    def shown(p):
        return Path(os.path.relpath(p, agents)).as_posix()

    heavy = _heavy_imports(plugin_dir, module, set())
    if not heavy:
        return ValidationResult(
            "AGENT_CONFIG position",
            True,
            f"entry point {name!r}: {shown(path)} is a config module that imports "
            "only the standard library, typing and lobster.config.agent_registry",
        )
    listed = ", ".join(f"{m} ({shown(p)}:{line})" for p, line, m in heavy[:3])
    more = f" and {len(heavy) - 3} more" if len(heavy) > 3 else ""
    return ValidationResult(
        "AGENT_CONFIG position",
        False,
        f"entry point {name!r}: {shown(path)} is a config module apart from its "
        f"agent module, but loading it imports {listed}{more}; a config module "
        "may import only the standard library, typing and "
        "lobster.config.agent_registry",
    )


# The parameters every agent factory takes (AgentContractTestMixin.STANDARD_PARAMS).
_FACTORY_PARAMS = frozenset(
    {
        "data_manager",
        "callback_handler",
        "agent_name",
        "delegation_tools",
        "workspace_path",
    }
)


def _entry_points(plugin_dir: Path) -> List[Tuple[str, str]]:
    """``(name, value)`` of each ``lobster.agents`` entry point; none when
    pyproject.toml cannot be read, which check 2 reports."""
    pyproject = plugin_dir / "pyproject.toml"
    if not _regular_file(pyproject):
        return []
    try:
        import tomllib

        with _open_regular(pyproject) as f:
            parsed = tomllib.load(f)
        eps = (
            parsed.get("project", {}).get("entry-points", {}).get("lobster.agents", {})
        )
        return [
            (str(name), value) for name, value in eps.items() if isinstance(value, str)
        ]
    except Exception:  # check 2 says what is wrong with the file
        return []


def _package_module(plugin_dir: Path, dotted: str) -> Optional[Path]:
    """The file of this package that Python imports for *dotted*: a package's
    ``__init__.py`` before a module of the same name; None if neither exists."""
    parts = dotted.split(".")
    if not all(part.isidentifier() for part in parts):
        return None
    folder = plugin_dir.joinpath(*parts)
    for path in (folder / "__init__.py", folder.with_name(parts[-1] + ".py")):
        if _regular_file(path):
            return path
    return None


def _top_level(tree: ast.AST, name: str) -> Optional[ast.AST]:
    """The last module-level statement that binds *name* (the one Python keeps):
    a def or class, an assignment or an import; None if none does."""
    found = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                found = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name.split(".")[0]) == name for a in node.names):
                found = node
        elif any(
            isinstance(t, ast.Name) and t.id == name for t, _ in _assignments(node)
        ):
            found = node
    return found


def _imported_from(
    plugin_dir: Path, path: Path, node: ast.AST, name: str
) -> Tuple[Optional[Path], str]:
    """For ``from <module> import <x> as <name>``: the package's file of
    ``<module>`` and ``<x>``; None when the module is not in this package."""
    alias = next(a for a in node.names if (a.asname or a.name.split(".")[0]) == name)
    if not isinstance(node, ast.ImportFrom) or alias.name == "*":
        return None, alias.name
    parts = (node.module or "").split(".") if node.module else []
    if node.level:
        here = Path(os.path.relpath(path, plugin_dir)).parent.parts
        if node.level - 1 > len(here):
            return None, alias.name
        parts = list(here[: len(here) - (node.level - 1)]) + parts
    return (_package_module(plugin_dir, ".".join(parts)) if parts else None), alias.name


def _config_factory(
    plugin_dir: Path, path: Path, name: str, hops: int = 0
) -> Tuple[Optional[str], str]:
    """The ``factory_function`` string of the config bound to *name* in *path*,
    through plain aliases and imports within the package; else None and why."""
    if hops > 8:
        return None, f"{name} is reached through too many aliases"
    try:
        tree = _parse_module(path)
    except SyntaxError as e:
        return None, f"{path.name} cannot be parsed ({e})"
    node = _top_level(tree, name)
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        source, original = _imported_from(plugin_dir, path, node, name)
        if source is None:
            return None, f"{name} is imported from outside this package"
        return _config_factory(plugin_dir, source, original, hops + 1)
    value = (
        next(
            (
                v
                for t, v in _assignments(node)
                if isinstance(t, ast.Name) and t.id == name
            ),
            None,
        )
        if node is not None
        else None
    )
    if isinstance(value, ast.Name):
        return _config_factory(plugin_dir, path, value.id, hops + 1)
    if isinstance(value, ast.Call):
        given = [kw.value for kw in value.keywords if kw.arg == "factory_function"]
        if (
            not given and len(value.args) >= 4
        ):  # name, display_name, description, factory
            given = [value.args[3]]
        if (
            given
            and isinstance(given[0], ast.Constant)
            and isinstance(given[0].value, str)
        ):
            return given[0].value, ""
        return None, "its factory_function is not a literal string"
    return None, f"{name} is not a config call at the top of {path.name}"


def _factory_def(
    plugin_dir: Path, dotted: str, hops: int = 0
) -> Tuple[Optional[ast.AST], Optional[Path], str]:
    """The top-level def that *dotted* (``module.function``) names, following
    imports within the package; else None and why."""
    module, _, function = dotted.rpartition(".")
    path = _package_module(plugin_dir, module) if module else None
    if path is None:
        return None, None, f"its module {module or dotted} is not in this package"
    return _function_in(plugin_dir, path, function, hops)


def _function_in(
    plugin_dir: Path, path: Path, function: str, hops: int
) -> Tuple[Optional[ast.AST], Optional[Path], str]:
    if hops > 8:
        return None, path, f"{function} is reached through too many imports"
    try:
        tree = _parse_module(path)
    except SyntaxError as e:
        return None, path, f"{path.name} cannot be parsed ({e})"
    node = _top_level(tree, function)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return node, path, ""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        source, original = _imported_from(plugin_dir, path, node, function)
        if source is not None:
            return _function_in(plugin_dir, source, original, hops + 1)
    return None, path, f"{function} is not a def at the top of {path.name}"


def _check_factory_signature(plugin_dir: Path) -> List[ValidationResult]:
    """Check 4: the factory each entry point's AGENT_CONFIG names has the
    standard parameters, as AgentContractTestMixin checks it. The config and
    the factory are followed through plain aliases and imports within the
    package; a factory the static reader cannot find, or no entry point to
    follow, is a named warning. So is a factory with all standard parameters
    under a decorator other than one of its module that uses
    ``functools.wraps``: ``inspect.signature``, which the contract tests use,
    reads the wrapper's parameters then."""
    check = "Factory signature"
    results = []
    agents = plugin_dir / "lobster" / "agents"
    seen = set()
    entry_points = _entry_points(plugin_dir)
    if not entry_points:
        results.append(
            ValidationResult(
                check,
                True,
                "no lobster.agents entry point names a config, so no factory is "
                "checked",
                "warning",
            )
        )
    for name, value in entry_points:
        module, _, attr = value.partition(":")
        path = _package_module(plugin_dir, module.strip())
        if path is None:
            results.append(
                ValidationResult(
                    check,
                    True,
                    f"entry point {name!r}: module {module.strip()} is not in this "
                    "package, so its factory is not checked",
                    "warning",
                )
            )
            continue
        dotted, why = _config_factory(plugin_dir, path, attr.strip() or "AGENT_CONFIG")
        node = where = None
        if dotted is not None:
            node, where, why = _factory_def(plugin_dir, dotted)
        if node is None:
            what = f"factory {dotted}: " if dotted else ""
            results.append(
                ValidationResult(
                    check,
                    True,
                    f"entry point {name!r}: {what}{why}; its factory's signature is "
                    "checked only by the contract tests",
                    "warning",
                )
            )
            continue
        if (where, node.name) in seen:
            continue
        seen.add((where, node.name))
        a = node.args
        params = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
        params |= {x.arg for x in (a.vararg, a.kwarg) if x is not None}
        missing = _FACTORY_PARAMS - params
        shown = Path(os.path.relpath(where, agents)).as_posix()
        hidden = [d for d in node.decorator_list if not _wraps_in(where, d)]
        if hidden and not missing:
            results.append(
                ValidationResult(
                    check,
                    True,
                    f"{shown}:{node.name}() has all standard params, but under "
                    f"@{_shown(hidden[0])} its signature may be the wrapper's; it "
                    "is checked only by the contract tests",
                    "warning",
                )
            )
            continue
        results.append(
            ValidationResult(
                check,
                not missing,
                (
                    f"{shown}:{node.name}() missing params: {sorted(missing)}"
                    if missing
                    else f"{shown}:{node.name}() has all standard params"
                ),
            )
        )
    return results


def _wraps_in(path: Path, decorator: ast.AST) -> bool:
    """*decorator* is a function defined at the top of *path* whose body uses
    ``functools.wraps``, so the factory keeps its own signature."""
    if not isinstance(decorator, ast.Name):
        return False
    try:
        node = _top_level(_parse_module(path), decorator.id)
    except SyntaxError:
        return False
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
        _callee(n.func if isinstance(n, ast.Call) else n) == "wraps"
        for n in ast.walk(node)
        if isinstance(n, (ast.Call, ast.Name, ast.Attribute))
    )


@dataclass
class _ToolDefinition:
    """One tool as the static reader sees it in one module."""

    name: str
    module: str
    node: Optional[ast.AST]  # the decorated function; None if built elsewhere
    metadata: Optional[ast.AST]  # the value assigned to <name>.metadata
    problem: str = ""  # why its metadata cannot be paired or read
    identified: bool = True  # False: metadata on a name not known to be a tool
    builder: str = ""  # the function that defines and returns it, if any
    holds: str = ""  # unidentified: the function whose result the name holds
    # (line, value) of each .metadata another function assigns to this tool
    assigned_elsewhere: tuple = ()


def _python_files(root: Path, skip_tests: bool = False) -> List[Path]:
    """Every ``*.py`` file under *root*, nested or flat; never raises.

    Folders that cannot be listed and files that cannot be reached are passed
    over, as are __pycache__ and hidden folders (``.ipynb_checkpoints``), which
    Python never imports. With *skip_tests*, so are ``tests/`` folders, ``test/``
    folders inside a domain and ``conftest.py``, which hold no agent's tools.
    """
    found = []
    for folder, subfolders, files in os.walk(root):
        tests = ("tests", "test") if Path(folder) != root else ("tests",)
        for name in subfolders:
            if name.endswith(".py"):
                _regular_file(Path(folder) / name)
        subfolders[:] = [
            d
            for d in subfolders
            if d != "__pycache__"
            and not d.endswith(".py")
            and not d.startswith(".")
            and not (skip_tests and d in tests)
        ]
        for name in files:
            path = os.path.join(folder, name)
            if (
                name.endswith(".py")
                and not (skip_tests and name == "conftest.py")
                and _regular_file(Path(path))
            ):
                found.append(Path(path))
    return sorted(found)


def _is_test_module(name: str, tree: ast.AST) -> bool:
    """A pytest module, by its name and what it holds: it imports pytest or
    unittest, or has a ``Test*`` class or a ``test*`` function (fixtures or
    none), and it holds no agent: no ``AGENT_CONFIG`` and no function taking
    ``data_manager``. (An agent's factory may itself be named ``test_<x>``.) A
    ``test*`` function under LangChain's ``@tool`` is a tool, not a test."""
    if not (name.startswith("test_") or name.endswith("_test.py")):
        return False
    tests = False
    names = _scope_names(tree)
    for node in tree.body:
        if any(
            isinstance(t, ast.Name) and t.id == "AGENT_CONFIG"
            for t, _ in _assignments(node)
        ):
            return False
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            if any(
                x.arg == "data_manager" for x in a.posonlyargs + a.args + a.kwonlyargs
            ):
                return False
            tests = tests or (
                node.name.startswith("test")
                and not any(_is_tool_decorator(d, names) for d in node.decorator_list)
            )
        elif isinstance(node, ast.ClassDef):
            tests = tests or node.name.startswith("Test")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            tests = tests or any(
                m.split(".")[0] in ("pytest", "unittest") for m in modules
            )
    return tests


def _agent_python_files(plugin_dir: Path) -> List[Path]:
    """Every module file under lobster/agents/ (see ``_python_files``)."""
    return _python_files(plugin_dir / "lobster" / "agents", skip_tests=True)


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


_TOOL_CLASSES = ("BaseTool", "StructuredTool", "Tool")


@dataclass
class _Names:
    """What one module binds LangChain's tool API to."""

    tool: set  # the @tool decorator, under any name the module gives it
    partial: set  # functools.partial
    modules: set  # names whose ``.tool`` is the decorator: LangChain modules, ``tools``
    classes: set  # LangChain's tool classes, and classes deriving from one
    foreign: set  # another library's ``tool`` decorator, or the module's own
    foreign_modules: set  # other libraries' modules: their ``.tool`` is not LangChain's


_DEFAULTS = ("tool", "partial", *_TOOL_CLASSES)  # what a bare name means unless bound


def _callee(node: ast.AST) -> Optional[str]:
    return node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)


def _root(node: ast.AST) -> Optional[str]:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _names_tool(node: ast.AST, names: _Names) -> bool:
    """``tool`` under one of its names, or ``<module>.tool``; never ``server.tool``."""
    if isinstance(node, ast.Name):
        return node.id in names.tool
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "tool"
        and _root(node) in names.modules
    )


def _is_partial_of_tool(node: ast.AST, names: _Names) -> bool:
    """``functools.partial(tool, ...)`` or ``partial(tool, ...)``, under any name."""
    return (
        isinstance(node, ast.Call)
        and _callee(node.func) in names.partial
        and bool(node.args)
        and _names_tool(node.args[0], names)
    )


def _is_decorator_factory(node: ast.AST, names: _Names) -> bool:
    """``tool("name")`` or ``tool(return_direct=True)``: a decorator, not a tool.
    Given a function or a runnable (by position or keyword), it builds a tool."""
    if not (isinstance(node, ast.Call) and _names_tool(node.func, names)):
        return False
    given = dict(zip(("name_or_callable", "runnable"), node.args))
    given.update(
        (k.arg, k.value)
        for k in node.keywords
        if k.arg in ("name_or_callable", "runnable")
    )
    first = given.get("name_or_callable")
    return "runnable" not in given and (
        first is None
        or (isinstance(first, ast.Constant) and isinstance(first.value, str))
    )


def _is_foreign_tool(decorator: ast.AST, names: _Names) -> bool:
    """A ``tool`` decorator that is not LangChain's."""
    func = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(func, ast.Name):
        return func.id in names.foreign
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "tool"
        and _root(func) in names.foreign_modules
    )


_UNKNOWN = ast.Name(id="<unpacked>", ctx=ast.Load())  # a value the reader cannot pair


def _pairs(target: ast.AST, value: ast.AST):
    """``(target, value)`` for each target of one assignment. A tuple target takes
    the matching element of a tuple value of its length; with any other value,
    and for a starred target, the value is one the reader cannot evaluate."""
    if isinstance(target, ast.Starred):
        yield from _pairs(target.value, _UNKNOWN)
    elif isinstance(target, (ast.Tuple, ast.List)):
        same = (
            isinstance(value, (ast.Tuple, ast.List))
            and len(value.elts) == len(target.elts)
            and not any(isinstance(e, ast.Starred) for e in target.elts + value.elts)
        )
        for i, element in enumerate(target.elts):
            yield from _pairs(element, value.elts[i] if same else _UNKNOWN)
    else:
        yield target, value


def _assignments(node: ast.AST):
    """``(target, value)`` for ``a = v``, ``a: T = v`` and ``a, b = v, w``."""
    if isinstance(node, ast.Assign):
        for target in node.targets:
            yield from _pairs(target, node.value)
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        yield from _pairs(node.target, node.value)


def _recognised(value: ast.AST, names: _Names) -> bool:
    """*value* is LangChain's decorator: under a name, partially applied, or
    called with a name or options only."""
    return (
        _names_tool(value, names)
        or _is_partial_of_tool(value, names)
        or _is_decorator_factory(value, names)
    )


def _names_class(node: ast.AST, names: _Names) -> bool:
    """A LangChain tool class: under a name the scope gives it, or
    ``<LangChain module>.<class>``; never another library's ``x.Tool``."""
    if isinstance(node, ast.Name):
        return node.id in names.classes
    return (
        isinstance(node, ast.Attribute)
        and node.attr in _TOOL_CLASSES
        and _root(node) in names.modules
    )


_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _own_nodes(scope: ast.AST):
    """The nodes of *scope* itself. A nested function, class or lambda is
    yielded, as it binds its name here, but not entered; nor is a
    comprehension, whose targets are its own."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPES + _COMPREHENSIONS):
            stack.extend(ast.iter_child_nodes(node))


def _target_names(target: ast.AST):
    """The names a binding target binds: ``a``, ``a, *b``; not ``x.a`` or ``x[0]``."""
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, ast.Starred):
        yield from _target_names(target.value)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _target_names(element)


def _bindings(scope: ast.AST) -> dict:
    """How many times *scope* itself binds each name: an assignment, a walrus,
    ``del``, a loop, ``with``, ``except`` or ``match`` target, a parameter, an
    import, a ``def`` or a ``class``. Names it declares global or nonlocal are
    left out; a comprehension's variables are its own."""
    names, declared = [], set()
    for n in _own_nodes(scope):
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            names.append(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(n.name)
        elif isinstance(n, ast.arg):
            names.append(n.arg)
        elif isinstance(n, ast.alias):
            names.append((n.asname or n.name).split(".")[0])
        elif isinstance(n, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and n.name:
            names.append(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            names.append(n.rest)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            declared.update(n.names)
    counts = {}
    for name in names:
        if name not in declared:
            counts[name] = counts.get(name, 0) + 1
    return counts


def _rebound(own: list, names: _Names, module: bool) -> set:
    """Names the scope binds to something other than LangChain's tool API. At
    module level, where bindings run in order, a default name defined or
    assigned there; in a function or class, where any binding makes a name
    local, every kind of binding of a default name or one the scope inherits."""
    found = []
    for node in own:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.append(node.name)  # a class deriving from a tool class is
            # added back with the class bases
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            found.extend(
                n
                for t, v in _assignments(node)
                if not _recognised(v, names)
                and _callee(v) not in names.partial
                and not _names_class(v, names)
                for n in _target_names(t)
            )
        elif module:
            continue
        elif isinstance(node, ast.arg):
            found.append(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            found.append(node.name)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.AugAssign, ast.NamedExpr)):
            found.extend(_target_names(node.target))
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            found.extend(_target_names(node.optional_vars))
    inherited = (
        set() if module else names.tool | names.partial | names.modules | names.classes
    )
    return {n for n in found if n in _DEFAULTS or n in inherited}


def _scope_names(
    scope: ast.AST, outer: Optional[_Names] = None, before: Optional[int] = None
) -> _Names:
    """Every name *scope* gives LangChain's decorator, functools.partial and
    LangChain's tool classes: what it inherits from *outer* (the enclosing
    function or the module; none for the module itself), overlaid with its own
    imports (the last import of a name wins), aliases, class bases and
    rebindings. A ``tool`` from any other library, the scope's own, or one
    rebound to anything else goes into ``foreign``. With *before*, only the
    module's statements above that line count: what a module-level decorator
    or call sees when it runs."""
    module = outer is None
    if module:
        names = _Names({"tool"}, {"partial"}, set(), set(_TOOL_CLASSES), set(), set())
    else:
        names = _Names(*(set(getattr(outer, f.name)) for f in fields(_Names)))
    groups = (
        names.tool,
        names.partial,
        names.modules,
        names.classes,
        names.foreign,
        names.foreign_modules,
    )
    own = [
        n
        for n in _own_nodes(scope)
        if before is None or getattr(n, "lineno", before) < before
    ]
    imports = sorted(
        (n for n in own if isinstance(n, (ast.Import, ast.ImportFrom))),
        key=lambda n: n.lineno,
    )
    for node in imports:
        for alias in node.names:
            if isinstance(node, ast.Import):
                source, name = alias.name, None
                bound = alias.asname or alias.name.split(".")[0]
            else:
                source, name = node.module or "", alias.name
                bound = alias.asname or alias.name
            for group in groups:
                group.discard(bound)  # the last import of a name wins
            langchain = source.startswith("langchain")
            if name is None:
                (names.modules if langchain else names.foreign_modules).add(bound)
            elif name == "tool":
                (names.tool if langchain else names.foreign).add(bound)
            elif name == "tools" and langchain:
                names.modules.add(bound)
            elif name == "partial" and source == "functools":
                names.partial.add(bound)
            elif name in _TOOL_CLASSES and langchain:
                names.classes.add(bound)
    rebound = _rebound(own, names, module)
    for name in rebound:
        if name in names.tool:
            names.foreign.add(name)
        for group in groups[:4]:
            group.discard(name)
    bindings = [
        (t.id, v)
        for node in own
        for t, v in _assignments(node)
        if isinstance(t, ast.Name) and t.id not in rebound
    ]
    classes = [n for n in own if isinstance(n, ast.ClassDef)]
    while True:
        before = len(names.tool) + len(names.partial) + len(names.classes)
        for name, value in bindings:
            if _recognised(value, names):
                names.tool.add(name)
            elif isinstance(value, (ast.Name, ast.Attribute)):
                if _callee(value) in names.partial:
                    names.partial.add(name)
                elif _names_class(value, names):
                    names.classes.add(name)
        for node in classes:
            if any(_names_class(base, names) for base in node.bases):
                names.classes.add(node.name)
        if len(names.tool) + len(names.partial) + len(names.classes) == before:
            break
    return names


def _is_tool_decorator(decorator: ast.AST, names: _Names) -> bool:
    if _is_partial_of_tool(decorator, names):
        return True
    func = decorator.func if isinstance(decorator, ast.Call) else decorator
    return _names_tool(func, names)


def _is_tool_construction(call: ast.Call, names: _Names) -> bool:
    """``tool(fn)``, ``tool("name")(fn)``, ``partial(tool)(fn)``, or a LangChain
    tool class called, or its ``from_function(...)``, under any name."""
    if _is_decorator_factory(call, names):
        return False
    func = call.func
    if (
        _names_tool(func, names)
        or _is_decorator_factory(func, names)
        or _is_partial_of_tool(func, names)
    ):
        return True
    return _names_class(func, names) or (
        isinstance(func, ast.Attribute)
        and func.attr == "from_function"
        and _names_class(func.value, names)
    )


def _scoped_nodes(tree: ast.AST):
    """``(scope, node)`` for every node; the scope is the nearest enclosing function,
    class or module, so a ``def`` belongs to the scope it binds its name in."""
    stack = [(tree, tree)]
    while stack:
        scope, node = stack.pop()
        for child in ast.iter_child_nodes(node):
            yield scope, child
            stack.append((child if isinstance(child, _SCOPES) else scope, child))


def _metadata_assignments(node: ast.AST):
    """``(owner, value)`` for ``owner.metadata = value`` (also annotated or in a
    tuple assignment), ``setattr(owner, "metadata", value)``,
    ``object.__setattr__(owner, ...)`` and ``owner.__setattr__("metadata", ...)``.
    A name that is not a literal, or unpacked arguments, give the call itself,
    which reads as a value the reader cannot evaluate; when the owner itself is
    unpacked, the owner is the call too, which the reader cannot name."""
    if isinstance(node, ast.Call):
        args, func = node.args, node.func
        if _callee(func) not in ("setattr", "__setattr__"):
            return []
        bound = isinstance(func, ast.Attribute) and _root(func) != "object"
        if any(isinstance(a, ast.Starred) for a in args) or any(
            k.arg is None for k in node.keywords
        ):
            plain = not bound and args and not isinstance(args[0], ast.Starred)
            return [(args[0] if plain else node, node)]
        if len(args) == 3:
            owner, name, value = args
        elif bound and len(args) == 2:
            owner, (name, value) = func.value, args
        else:
            return []
        if not isinstance(name, ast.Constant):
            return [(owner, node)]
        return [(owner, value)] if name.value == "metadata" else []
    return [
        (target.value, value)
        for target, value in _assignments(node)
        if isinstance(target, ast.Attribute) and target.attr == "metadata"
    ]


_MUTATORS = (
    "update",
    "setdefault",
    "pop",
    "popitem",
    "clear",
    "append",
    "extend",
    "insert",
    "remove",
    "sort",
    "reverse",
    "__setitem__",
    "__delitem__",
)


def _metadata_owner(node: ast.AST, aliased=None) -> Optional[ast.AST]:
    """``X`` when *node* is ``X.metadata``, or an item, attribute or call result
    inside it (``X.metadata.get("categories")``), or a name that *aliased* says
    holds one of those."""
    while isinstance(node, (ast.Subscript, ast.Attribute, ast.Call)):
        if isinstance(node, ast.Attribute) and node.attr == "metadata":
            return node.value
        node = node.func if isinstance(node, ast.Call) else node.value
    if aliased is not None and isinstance(node, ast.Name):
        return aliased(node.id)
    return None


def _metadata_changes(node: ast.AST, aliased=None) -> List[ast.AST]:
    """Owners whose ``.metadata`` *node* changes in place (an item, ``|=``,
    ``update()``, ``del``...), directly, through a call on it or through a name
    *aliased* gives, rather than assigns."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _MUTATORS
    ):
        targets = [node.func.value]
    elif isinstance(node, ast.AugAssign):
        targets = [node.target]
    elif isinstance(node, ast.Delete):
        targets = node.targets
    else:
        targets = [
            t.value
            for t, _ in _assignments(node)
            if isinstance(t, (ast.Subscript, ast.Attribute))
        ]
    owners = (_metadata_owner(t, aliased) for t in targets)
    return [o for o in owners if o is not None]


def _is_object_dict(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call) and _callee(node.func) == "vars" and bool(node.args)
    ) or (isinstance(node, ast.Attribute) and node.attr == "__dict__")


def _may_hold(value: Optional[ast.AST], *keys: str) -> bool:
    """False only for a dict literal with literal keys, none of them *keys*."""
    if not isinstance(value, ast.Dict):
        return True
    return any(not isinstance(k, ast.Constant) or k.value in keys for k in value.keys)


def _sets_attributes_unseen(node: ast.AST) -> bool:
    """``exec``/``eval``, a write into ``vars(x)`` or ``x.__dict__`` that may name
    ``metadata``, or ``copy``/``model_copy`` with an ``update`` that may set it."""
    if isinstance(node, ast.Call):
        callee = _callee(node.func)
        if isinstance(node.func, ast.Name) and callee in ("exec", "eval"):
            return True
        if (
            isinstance(node.func, ast.Attribute)
            and callee in ("update", "setdefault", "__setitem__")
            and _is_object_dict(node.func.value)
        ):
            return True
        return callee in ("copy", "model_copy") and any(
            k.arg == "update" and _may_hold(k.value, "metadata") for k in node.keywords
        )
    targets = (
        [node.target]
        if isinstance(node, (ast.AugAssign, ast.AnnAssign))
        else getattr(node, "targets", [])
    )
    return any(
        isinstance(t, ast.Subscript)
        and _is_object_dict(t.value)
        and not (isinstance(t.slice, ast.Constant) and t.slice.value != "metadata")
        for target in targets
        for t in ast.walk(target)
    )


def _first_line(node: ast.AST) -> int:
    """The line a definition starts running at: its first decorator's, or its own."""
    return min([d.lineno for d in node.decorator_list] + [node.lineno])


def _decorated_above_tool(node: ast.AST, names: _Names) -> bool:
    """A decorator applied over the tool decorator, which may give the tool
    its metadata."""
    first = next(
        i for i, d in enumerate(node.decorator_list) if _is_tool_decorator(d, names)
    )
    return first > 0


def _shown(node: ast.AST) -> str:
    """The source of *node* for a message."""
    try:
        return ast.unparse(node)
    except RecursionError:
        return "<an expression too deep to show>"
    except ValueError:  # an int too long to convert
        return "<an expression with a number too large to show>"


def _tool_base(node: ast.ClassDef, names: _Names) -> Optional[str]:
    """The tool class a class derives from directly, if any."""
    for base in node.bases:
        if _names_class(base, names):
            return _callee(base)
    return None


def _is_aquadif_dict(node: ast.AST) -> bool:
    return isinstance(node, ast.Dict) and any(
        isinstance(key, ast.Constant) and key.value in ("categories", "provenance")
        for key in node.keys
    )


def _returned_names(scope: ast.AST) -> set:
    """The names a function returns, alone or inside a tuple or list display:
    ``return t``, ``return a, b``, ``return [a, *rest]``."""
    found = set()
    if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return found
    stack = [n.value for n in _own_nodes(scope) if isinstance(n, ast.Return)]
    while stack:
        value = stack.pop()
        if isinstance(value, ast.Name):
            found.add(value.id)
        elif isinstance(value, (ast.Tuple, ast.List)):
            stack.extend(value.elts)
        elif isinstance(value, ast.Starred):
            stack.append(value.value)
    return found


def _module_tools(
    module: str,
    tree: ast.AST,
    doubts: Optional[List[str]] = None,
    tagged: Optional[set] = None,
) -> List["_ToolDefinition"]:
    """Pair each tool with its ``<name>.metadata = ...`` in the same scope.

    Tools are ``@tool`` functions (any alias of LangChain's decorator) and names
    bound to a tool-building call, the tool API's names resolved scope by scope.
    A ``.metadata`` dict with AQUADIF keys on a name that is neither may be a
    tool built elsewhere: its metadata is read, its implementation is not.
    Anything that cannot be paired carries a ``problem``.

    *doubts* collects the lines where the module may give some tool metadata in
    a way the reader cannot follow: on a loop variable or a parameter, through an
    index, ``vars()`` or ``exec``, or by changing ``.metadata`` of an object it
    cannot name. ``self`` and ``cls`` in a method are the method's class.

    *tagged* collects the functions whose result the module binds to a name and
    gives ``.metadata``; each tool notes the function that defines and returns
    it, if any (``builder``).
    """
    doubts = [] if doubts is None else doubts
    tagged = set() if tagged is None else tagged
    nodes = list(_scoped_nodes(tree))
    parents = {id(n): s for s, n in nodes if isinstance(n, _SCOPES)}
    cache = {id(tree): _scope_names(tree)}

    def names_in(scope):
        """What *scope* binds the tool API to (see ``_scope_names``)."""
        if id(scope) not in cache:
            outer = parents[id(scope)]
            if not isinstance(scope, ast.ClassDef):
                while isinstance(outer, ast.ClassDef):  # a class body is not
                    outer = parents[id(outer)]  # visible to its methods
            cache[id(scope)] = _scope_names(scope, names_in(outer))
        return cache[id(scope)]

    def names_at(scope, line):
        """What code at *line* in *scope* binds the tool API to: in the module,
        whose statements run in order, only what is bound above *line*; in a
        function, which runs after the module, what ``names_in`` gives."""
        if scope is not tree:
            return names_in(scope)
        if ("line", line) not in cache:
            cache[("line", line)] = _scope_names(tree, before=line)
        return cache[("line", line)]

    functions, metadata, built, decorators = {}, {}, {}, set()
    changed, used = {}, {}
    scopes = {id(tree): tree}
    classes = {}  # (scope, name) -> the class definitions of that name there
    foreign, selfs, loose, in_comprehension = [], {}, {}, {}
    for scope, node in nodes:
        scopes[id(scope)] = scope
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = names_at(scope, _first_line(node))
            if any(_is_tool_decorator(d, names) for d in node.decorator_list):
                functions.setdefault((id(scope), node.name), []).append(node)
                decorators.update(id(d) for d in node.decorator_list)
            elif any(_is_foreign_tool(d, names) for d in node.decorator_list):
                foreign.append(node)
        elif isinstance(node, ast.ClassDef):
            classes.setdefault((id(scope), node.name), []).append(node)
            for method in node.body:
                params = getattr(method, "args", None)
                params = params and params.posonlyargs + params.args
                if params and not any(
                    _callee(d) == "staticmethod" for d in method.decorator_list
                ):
                    selfs[id(method)] = params[0].arg
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = node.args
            loose.setdefault(id(node), set()).update(
                x.arg
                for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]
                if x
            )
        if isinstance(node, _COMPREHENSIONS):  # its variables are its own
            names = {
                n.id
                for g in node.generators
                for n in ast.walk(g.target)
                if isinstance(n, ast.Name)
            }
            for inner in ast.walk(node):
                in_comprehension.setdefault(id(inner), set()).update(names)
        bound = None
        if isinstance(node, (ast.For, ast.AsyncFor)):
            bound = node.target
        elif isinstance(node, ast.withitem):
            bound = node.optional_vars
        elif isinstance(node, ast.ExceptHandler) and node.name:
            loose.setdefault(id(scope), set()).add(node.name)
        if bound is not None:
            loose.setdefault(id(scope), set()).update(
                n.id for n in ast.walk(bound) if isinstance(n, ast.Name)
            )

    _self = object()
    bindings = {}

    def binds(scope, name):
        """How many times *scope* itself binds *name*; with none, Python looks
        further (see ``_bindings``)."""
        if id(scope) not in bindings:
            bindings[id(scope)] = _bindings(scope)
        return bindings[id(scope)].get(name, 0)

    def resolve(scope, name):
        """The scope whose *name* code in *scope* sees, as Python resolves it:
        *scope*, then the enclosing functions (class bodies aside), then the
        module."""
        while scope is not tree and not binds(scope, name):
            scope = parents[id(scope)]
            while isinstance(scope, ast.ClassDef):
                scope = parents[id(scope)]
        return scope

    def owner_key(scope, owner, line, follow=False):
        """``tool`` in this scope, or ``Cls.tool`` for a tool in the class of that
        name defined last before *line*, in this scope or else in the module;
        ``_self`` for self or cls in a method; None when the reader cannot tell
        which object it is (an index, a loop variable, a parameter, a name bound
        to a tool and bound again...). A plain alias of a tool (``t = tool_name``),
        or of such an alias, is that tool. With *follow*, a plain name is looked
        up as Python does (see ``resolve``)."""
        if isinstance(owner, ast.Name):
            if owner.id in in_comprehension.get(id(owner), ()):
                return None
            for where in [scope] + ([resolve(scope, owner.id)] if follow else []):
                if owner.id == selfs.get(id(where)):
                    return _self
                if owner.id in loose.get(id(where), ()):
                    return None
            key = (id(where), owner.id)
            if key in ambiguous:
                return None
            return aliases.get(key, key)
        if isinstance(owner, ast.Attribute) and isinstance(owner.value, ast.Name):
            for where in (id(scope), id(tree)):
                defined = [
                    c
                    for c in classes.get((where, owner.value.id), [])
                    if c.lineno <= line
                ]
                if defined:
                    return (id(max(defined, key=lambda c: c.lineno)), owner.attr)
        return None

    unnamed = [
        (scope, node)
        for scope, node in nodes
        if isinstance(node, ast.Call)
        and id(node) not in decorators
        and _is_tool_construction(node, names_at(scope, node.lineno))
    ]
    for scope, node in nodes:
        for target, value in _assignments(node):
            if not isinstance(target, ast.Name):
                continue
            inner = {id(n) for n in ast.walk(value)}
            calls = [c for s, c in unnamed if id(c) in inner]
            if calls:
                built[(id(scope), target.id)] = calls[0]
                unnamed = [(s, c) for s, c in unnamed if id(c) not in inner]

    # A name for a tool; a name holding a tool's .metadata; a name bound to a
    # tool and bound again in its scope; the function whose result a name holds.
    aliases, held, ambiguous, called, plain = {}, {}, set(), {}, []
    direct = set()  # names bound to a call of a plain name, not of a method
    for scope, node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(
            node.value, ast.Call
        ):
            callee = _callee(node.value.func)
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for name in (n for t in targets for n in _target_names(t)):
                if callee:
                    called[(id(scope), name)] = callee
                if isinstance(node.value.func, ast.Name):
                    direct.add((id(scope), name))
        for target, value in _assignments(node):
            if not isinstance(target, ast.Name):
                continue
            key = (id(scope), target.id)
            source = value
            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and len(value.args) == 1
                and not value.keywords
            ):
                where = resolve(scope, value.func.id)
                imported = _top_level(where, value.func.id)
                if (
                    isinstance(imported, ast.ImportFrom)
                    and imported.level == 0
                    and imported.module == "lobster.tools._async_compat"
                    and any(
                        a.name == "enable_sync_fallback"
                        and (a.asname or a.name) == value.func.id
                        for a in imported.names
                    )
                    and binds(where, value.func.id) == 1
                ):
                    source = value.args[0]  # this helper returns the same tool
            if (
                isinstance(source, ast.Name)
                and key not in functions
                and key not in built
            ):
                plain.append((scope, key, source.id))
            owner = _metadata_owner(value)
            if owner is not None:
                held[key] = owner
    # An alias of an alias (t = tool; u = t) is that tool too, and a copy of
    # what a function returned holds that too. The source is looked up as
    # Python looks it up, in this scope or the module; a name bound more than
    # once in its scope, or a copy of such a name, is ambiguous.
    while True:
        before = len(aliases) + len(ambiguous) + len(called)
        for scope, key, name in plain:
            where = resolve(scope, name)
            if where is not scope and where is not tree:
                continue  # a name of an enclosing function: not followed
            found, once = (id(where), name), binds(scope, key[1]) == 1
            if found in called and binds(where, name) != 1:
                ambiguous.add(key)  # a copy of a name that may hold another value
            elif found in called and once:
                called.setdefault(key, called[found])
            tool = found if found in functions or found in built else aliases.get(found)
            if found in ambiguous or (tool is not None and not once):
                ambiguous.add(key)
                aliases.pop(key, None)
            elif tool is not None:
                aliases[key] = tool
        if len(aliases) + len(ambiguous) + len(called) == before:
            break

    elsewhere = {}  # a tool -> (line, value) of .metadata other functions assign
    for scope, node in nodes:
        line = getattr(node, "lineno", 0)

        def aliased(name, where=id(scope)):
            return held.get((where, name))

        for owner, value in _metadata_assignments(node):
            key = owner_key(scope, owner, line)
            if key is None:
                if _may_hold(value, "categories", "provenance"):
                    doubts.append(f"{module} line {line}")
            elif key is not _self:
                far = owner_key(scope, owner, line, follow=True)
                if far != key and (far in functions or far in built):
                    # a tool of an enclosing scope, given .metadata from here
                    elsewhere.setdefault(far, []).append((line, value))
                    continue
                metadata.setdefault(key, []).append(value)
                if key in called:
                    tagged.add(called[key])
        for owner in _metadata_changes(node, aliased):
            key = owner_key(scope, owner, line, follow=True)
            if key is None:
                doubts.append(f"{module} line {line}")
            elif key is not _self:
                changed.setdefault(key, line)
                if key in called:
                    tagged.add(called[key])
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "metadata"
            and isinstance(node.ctx, ast.Load)
        ):
            key = owner_key(scope, node.value, line, follow=True)
            if key is not None and key is not _self:
                used.setdefault(key, line)
        if _sets_attributes_unseen(node):
            doubts.append(f"{module} line {line}")

    def changed_after(key, tool=True):
        if key in elsewhere:
            return (
                f"its .metadata is assigned at line {elsewhere[key][0][0]} in another "
                "function, so the static reader cannot pair "
                + ("them" if key not in metadata else "it with the one set here")
            )
        if key in changed:
            return f"its .metadata is changed at line {changed[key]} after it is set"
        if tool and key in used:
            return (
                f"its .metadata is used at line {used[key]} (aliased, passed on or "
                "read), where the static reader cannot tell whether it is changed"
            )
        return ""

    tool_classes = [
        (node, base)
        for (where, _), defined in classes.items()
        for node in defined
        if (base := _tool_base(node, names_at(scopes[where], _first_line(node))))
    ]
    tools = []
    for (scope, name), defs in functions.items():
        values = metadata.get((scope, name), [])
        problem = ""
        if len(defs) > 1 or len(values) > 1:
            problem = (
                f"{len(defs)} @tool functions and {len(values)} .metadata "
                "assignments share this name in one scope, so they cannot be paired"
            )
        elif not values and any(
            n == name and (s, n) not in functions and (s, n) not in built
            for s, n in metadata
        ):
            problem = (
                "its .metadata is assigned in another function, so the static "
                "reader cannot pair them"
            )
        elif not values and _decorated_above_tool(
            defs[0], names_at(scopes[scope], _first_line(defs[0]))
        ):
            problem = (
                f"no {name}.metadata assignment, and a decorator over its @tool "
                "may set one"
            )
        returned = _returned_names(scopes[scope])
        tools.append(
            _ToolDefinition(
                name,
                module,
                defs[0],
                values[0] if values else None,
                problem or changed_after((scope, name)),
                builder=(
                    scopes[scope].name
                    if not values
                    and (
                        name in returned
                        or any(
                            aliases.get((scope, r)) == (scope, name) for r in returned
                        )
                    )
                    else ""
                ),
                assigned_elsewhere=tuple(elsewhere.get((scope, name), ())),
            )
        )
    for (scope, name), call in built.items():
        values = metadata.get((scope, name), [])
        if values and (scope, name) in functions:
            continue  # paired with the @tool function of this name above
        if not values:  # metadata= given to the constructor
            values = [k.value for k in call.keywords if k.arg == "metadata"]
        if not values:
            tools.append(
                _ToolDefinition(
                    name,
                    module,
                    None,
                    None,
                    f"built by {_shown(call.func)}(...) at line {call.lineno}, "
                    "not as an @tool function, and given no .metadata in its scope",
                    assigned_elsewhere=tuple(elsewhere.get((scope, name), ())),
                )
            )
            continue
        problem = (
            f"{len(values)} .metadata assignments in one scope, so they cannot be paired"
            if len(values) > 1
            else changed_after((scope, name))
        )
        tools.append(
            _ToolDefinition(
                name,
                module,
                None,
                values[0],
                problem,
                assigned_elsewhere=tuple(elsewhere.get((scope, name), ())),
            )
        )
    for scope, call in unnamed:
        tools.append(
            _ToolDefinition(
                f"line {call.lineno}",
                module,
                None,
                None,
                f"a tool built by {_shown(call.func)}(...) and not bound to a name",
            )
        )
    for node, base in tool_classes:
        tools.append(
            _ToolDefinition(
                node.name,
                module,
                None,
                None,
                f"a tool class (subclass of {base}) at line {node.lineno}; "
                "the static reader does not read tool classes",
            )
        )
    for node in foreign:
        tools.append(
            _ToolDefinition(
                node.name,
                module,
                None,
                None,
                f"decorated at line {node.lineno} by a tool decorator that is not "
                "LangChain's @tool; the static reader does not read it",
            )
        )
    for (scope, name), values in metadata.items():
        if (scope, name) in functions or (scope, name) in built:
            continue
        if not any(_is_aquadif_dict(v) for v in values):
            continue  # not tool metadata as far as the reader can tell
        problem = (
            f"{len(values)} .metadata assignments in one scope, so they cannot be paired"
            if len(values) > 1
            else changed_after((scope, name), tool=False)
        )
        tools.append(
            _ToolDefinition(
                name,
                module,
                None,
                values[0],
                problem,
                identified=False,
                holds=(
                    called.get((scope, name), "")
                    if (scope, name) in direct and binds(scopes[scope], name) == 1
                    else ""
                ),
            )
        )
    return tools


def _tool_definitions(
    plugin_dir: Path,
    results: List[ValidationResult],
    skipped: Optional[List[str]] = None,
):
    """Every tool in every module under lobster/agents/ (see ``_module_tools``).

    Unreadable modules go into ``results`` as failures; a module too deeply
    nested to parse or read is a named warning. Test modules are left out and
    listed in *skipped*. When any module may set metadata where the reader
    cannot follow, a tool with none it can pair, or with a literal that is only
    incomplete (a missing key, no category, provenance not True), is named, not
    failed; an invalid value still fails.
    """
    agents = plugin_dir / "lobster" / "agents"
    tools, doubts, tagged = [], [], set()
    for module_path in _agent_python_files(plugin_dir):
        module = module_path.relative_to(agents).as_posix()
        try:
            tree = _parse_module(module_path)
            if _is_test_module(module_path.name, tree):
                if skipped is not None:
                    skipped.append(module)
                continue
            tools.extend(_module_tools(module, tree, doubts, tagged))
        except _TooDeep as e:
            reason = str(e)
        except SyntaxError as e:
            for check in ("AQUADIF metadata", "Provenance calls"):
                results.append(
                    ValidationResult(check, False, f"{module}: syntax error: {e}")
                )
            continue
        except RecursionError:
            reason = "too deeply nested for the static reader"
        else:
            continue
        doubts.append(f"{module}, too deeply nested to read")
        for check in ("AQUADIF metadata", "Provenance calls"):
            results.append(
                ValidationResult(
                    check,
                    True,
                    f"{module}: {reason}; its tools are checked only by the "
                    "contract tests",
                    "warning",
                )
            )
    builders = {tool.builder for tool in tools if tool.builder}
    for tool in tools:
        if not tool.identified and tool.holds in builders:
            tool.identified = True  # what a function returning a tool returns
        if tool.builder in tagged and tool.metadata is None and not tool.problem:
            tool.problem = (
                f"returned by {tool.builder}() with no {tool.name}.metadata in its "
                f"scope, and a caller gives what {tool.builder}() returns a "
                ".metadata, which the static reader cannot pair"
            )
    if doubts:
        where = doubts[0] + (f" and {len(doubts) - 1} more" if len(doubts) > 1 else "")
        for tool in tools:
            if tool.problem or not tool.identified:
                continue
            if tool.metadata is None:
                tool.problem = (
                    f"no {tool.name}.metadata assignment the static reader can "
                    f"pair, and the package may set .metadata where it cannot "
                    f"follow ({where})"
                )
                continue
            value, _, _ = _literal_metadata(tool)
            findings = _metadata_findings(value) if isinstance(value, dict) else []
            if findings and _only_incomplete(value, findings):
                tool.problem = (
                    "it would fail (" + "; ".join(findings) + "), but the package "
                    f"may change .metadata where the static reader cannot follow "
                    f"({where})"
                )
    return tools


def _only_incomplete(metadata: dict, findings: List[str]) -> bool:
    """Every finding is something missing, which a later change may add: the
    ``categories`` key or any category, the ``provenance`` key, or
    provenance=True. None is an invalid value. So is an empty ``{}``: a
    placeholder, like ``None``, not a literal a later change completes."""
    if not metadata:
        return False
    if metadata.get("categories", []) == []:
        return True
    return all(
        f == "'provenance' is missing" or f.endswith("requires provenance=True")
        for f in findings
    )


def _repr(value) -> str:
    """``repr(value)``; a placeholder for an int too long to convert."""
    try:
        return repr(value)
    except ValueError:
        return "<a number too large to show>"


def _metadata_findings(metadata: dict) -> List[str]:
    """Contract rules of AgentContractTestMixin, applied to one literal metadata dict."""
    categories = metadata.get("categories")
    if not isinstance(categories, list) or not categories:
        return ["'categories' is missing, empty or not a list"]
    findings = []
    if "provenance" not in metadata:
        findings.append("'provenance' is missing")
    parsed = []
    for category in categories:
        try:
            parsed.append(AquadifCategory(category))
        except (ValueError, TypeError):
            findings.append(f"invalid category {_repr(category)}")
    if len(categories) > 3:
        findings.append(f"{len(categories)} categories (max is 3)")
    if len(parsed) == len(categories):
        primary, rest = parsed[0], parsed[1:]
        if primary not in PROVENANCE_REQUIRED and any(
            c in PROVENANCE_REQUIRED for c in rest
        ):
            findings.append(
                f"provenance category buried behind primary {primary.value!r}"
            )
        if primary in PROVENANCE_REQUIRED and not metadata.get("provenance"):
            findings.append(
                f"primary category {primary.value!r} requires provenance=True"
            )
    return findings


def _elsewhere_literals(tool: _ToolDefinition):
    """``(line, value)`` for each literal another function assigns as the
    tool's ``.metadata``; values the reader cannot evaluate are left out."""
    for line, node in tool.assigned_elsewhere:
        try:
            yield line, ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            continue


def _wrong_elsewhere(tool: _ToolDefinition) -> List[str]:
    """What is wrong, not only missing, in a literal another function assigns
    as the tool's ``.metadata``: whenever it runs, the tool gets it."""
    wrong = []
    for line, value in _elsewhere_literals(tool):
        where = f"its .metadata assigned at line {line} in another function"
        if not isinstance(value, dict):
            wrong.append(f"{where} is {_repr(value)}, not a dict")
        elif (findings := _metadata_findings(value)) and not _only_incomplete(
            value, findings
        ):
            wrong.append(f"{where}: " + "; ".join(findings))
    return wrong


def _literal_metadata(tool: _ToolDefinition):
    """``(dict, None, None)``, ``(None, why it was not read, None)`` or
    ``(None, None, why it is wrong)``; ``(None, None, None)`` when there is none."""
    if tool.problem:
        return None, tool.problem, None
    if tool.metadata is None:
        return None, None, None
    try:
        value = ast.literal_eval(tool.metadata)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return (
            None,
            "its .metadata is not a literal the static reader can evaluate",
            None,
        )
    if not isinstance(value, dict):
        return None, None, f"its .metadata is {_repr(value)}, not a dict"
    return value, None, None


def _check_aquadif_metadata(plugin_dir: Path) -> List[ValidationResult]:
    """Check 5: every tool has valid AQUADIF metadata (per tool, AST).

    Mirrors AgentContractTestMixin: categories present and valid, at most 3, no
    provenance category buried behind the primary, and provenance=True when the
    primary category requires it. Metadata the reader cannot evaluate is a named
    warning: it is checked only by the package's contract tests.

    Every tool the reader identifies is checked or named; none passes silently.
    Where it cannot be sure, it names what it saw as a warning; it never fails a
    tool on a guess, and never crashes or hangs. It reads one module at a time,
    test modules aside (``tests/``, ``conftest.py``, and a ``test_*.py`` or
    ``*_test.py`` that looks like pytest and defines no agent, which the output
    names); a module too deeply nested for Python's parser is named. Names are
    resolved scope by scope: an import, a rebinding or a parameter named
    ``tool`` in a function holds in that function only; at module level, a
    decorator or call sees only what is bound above it. A ``test*`` function
    under ``@tool`` is a tool, not a test. It identifies:

    - ``@tool`` functions, LangChain's decorator under any name the module gives
      it: ``tool as t``, ``t = tool`` (also annotated or in a tuple),
      ``t = partial(tool, ...)`` with ``functools.partial`` under any name,
      ``t = tool("name")``, ``@<imported LangChain module>.tool``;
    - names bound (also annotated) to ``tool(fn)`` (``fn`` by position or as
      ``name_or_callable=``), ``tool("name")(fn)``, or a LangChain tool class,
      or its ``from_function(...)``, called under any name, with ``metadata=``
      read from the call; another library's ``x.Tool(...)`` is not a tool;
    - tool calls bound to no name, classes deriving (directly or through the
      module's own classes) from LangChain's ``BaseTool``, ``StructuredTool`` or
      ``Tool`` under any name, and functions under another library's ``tool``
      decorator, or the module's own: named warnings;
    - AQUADIF metadata on a name it does not know to be a tool: read, and what
      would fail is named as a warning.

    Metadata is read from ``t.metadata = ...`` (also annotated or in a tuple),
    ``setattr(t, "metadata", ...)`` and ``Cls.t.metadata = ...``, in the scope of
    the tool, also through a plain alias of it or an alias of that alias
    (``t2 = t``), its source looked up as Python looks it up (this scope or the
    module). A tool with no metadata it can pair fails, unless the package may
    set metadata where it cannot follow: on a loop or comprehension variable or
    a parameter (a helper or a decorator), through an index, ``vars()``,
    ``__dict__``, ``exec``, ``copy(update=...)`` or ``setattr`` with unpacked
    arguments, on a name bound to a tool and bound again in the same scope (by
    any binding: ``=``, a walrus, ``match``...) or an alias of such a name, or in
    a decorator over ``@tool``; then the tool is named. In such a package, so
    is a literal that is only incomplete (a missing key, no category,
    provenance not True); an invalid value still fails. A tool a function
    defines and returns (by name, through an alias, or in a tuple or list) is
    named when a caller anywhere under ``lobster/agents/`` binds what a
    function of that name returns and gives it, or a plain alias of it,
    ``.metadata``; otherwise it fails. The caller's literal is then checked as
    a tool's: an invalid or incomplete one fails. A copy of a name bound more
    than once is not followed. A tool given ``.metadata`` from another function
    (also through a module-level alias) is named. ``{}`` is a placeholder, like
    ``None``: it fails beside a doubt too. A tool whose ``.metadata`` is changed in
    place after it is set (also through an alias of the dict or a call on it,
    such as ``.get()``), or is aliased, passed on or read, is named; there a
    name is looked up as Python looks it up, so a change in another function or
    a closure that sees the tool counts.
    ``self.metadata`` in a method belongs to the method's class.
    ``@server.tool()`` on a variable is not a LangChain tool.

    It cannot follow, and leaves to the contract tests, which run the factories:
    aliases or tool base classes imported from another module of the package;
    a plain alias of a tool made in another function; tools built by any other
    helper (``create_retriever_tool``, a package's own builder); a builder's
    caller, which is matched by the function's name only; a helper given
    the ``.metadata`` of an object the reader cannot name
    (``fix(tools[0].metadata)``); one dict shared by two tools; metadata assigned where it never
    runs (after ``return``); a tool name rebound to another tool; a decorator
    under ``@tool`` that hides the body without ``functools.wraps``; modules in
    symlinked folders; and tools defined, or given metadata, outside
    ``lobster/agents/``, which the output names as not read.
    """
    check = "AQUADIF metadata"
    results: List[ValidationResult] = []
    skipped: List[str] = []
    tools = _tool_definitions(plugin_dir, results, skipped)
    if not tools and not results and not skipped:
        return [
            ValidationResult(
                check,
                True,
                "no tools defined under lobster/agents/ (skeleton)",
                "warning",
            )
        ]
    complete = {}
    for tool in tools:
        metadata, unread, wrong = _literal_metadata(tool)
        if elsewhere := _wrong_elsewhere(tool):
            results.append(
                ValidationResult(
                    check, False, f"{tool.module}: {tool.name}: " + "; ".join(elsewhere)
                )
            )
        elif unread:
            results.append(
                ValidationResult(
                    check,
                    True,
                    f"{tool.module}: {tool.name}: {unread}; its metadata and "
                    "provenance call are checked only by the contract tests",
                    "warning",
                )
            )
        elif not tool.identified and (
            wrong or (metadata is not None and _metadata_findings(metadata))
        ):
            findings = [wrong] if wrong else _metadata_findings(metadata)
            results.append(
                ValidationResult(
                    check,
                    True,
                    f"{tool.module}: {tool.name}: not identified as a tool; if it is "
                    f"one, " + "; ".join(findings) + "; it is checked only by the "
                    "contract tests",
                    "warning",
                )
            )
        elif wrong:
            results.append(
                ValidationResult(check, False, f"{tool.module}: {tool.name}: {wrong}")
            )
        elif metadata is None:
            results.append(
                ValidationResult(
                    check,
                    False,
                    f"{tool.module}: {tool.name}: no {tool.name}.metadata assignment",
                )
            )
        elif findings := _metadata_findings(metadata):
            results.append(
                ValidationResult(
                    check, False, f"{tool.module}: {tool.name}: " + "; ".join(findings)
                )
            )
        elif tool.identified:
            complete[tool.module] = complete.get(tool.module, 0) + 1
    for module, count in complete.items():
        results.append(
            ValidationResult(
                check, True, f"{module}: metadata complete for {count} tool(s)"
            )
        )
    results.append(
        ValidationResult(
            check,
            True,
            f"read {len(_agent_python_files(plugin_dir)) - len(skipped)} "
            "module(s) under lobster/agents/, tests aside"
            + (f" (not read, as test modules: {', '.join(skipped)})" if skipped else "")
            + "; tools defined outside "
            "lobster/agents/ are not read here, nor is metadata set there; both "
            "are checked only by the contract tests",
        )
    )
    return results


def _has_only_hollow_provenance(tree: ast.AST) -> bool:
    """True if any log_tool_usage call passes ``ir=``.

    Only meaningful after has_provenance_call() returned False: then every ``ir=``
    left is a literal None, so the tool logs but records nothing reproducible.
    """
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "log_tool_usage"
            and any(keyword.arg == "ir" for keyword in node.keywords)
        ):
            return True
    return False


def _check_provenance_calls(plugin_dir: Path) -> List[ValidationResult]:
    """Check 6: each tool declaring provenance=True calls log_tool_usage(ir=...) itself.

    Per tool, on that tool's own function body, with has_provenance_call() from
    lobster.config.aquadif, as AgentContractTestMixin does on the tool's source.
    One tool that logs does not cover for another. A tool built outside the
    package's modules cannot be read here and is a named warning.
    """
    check = "Provenance calls"
    results: List[ValidationResult] = []
    logged = {}
    tools = _tool_definitions(plugin_dir, [])
    for tool in tools:
        metadata, unread, wrong = _literal_metadata(tool)
        if unread and tool.node is not None:
            # a literal another function assigns still declares what it declares
            metadata = next(
                (
                    v
                    for _, v in _elsewhere_literals(tool)
                    if isinstance(v, dict) and v.get("provenance")
                ),
                None,
            )
            unread = None if metadata else unread
        if unread or wrong or not metadata or not metadata.get("provenance"):
            continue  # reported by check 5, or no provenance declared
        where = f"{tool.module}: {tool.name}"
        if tool.node is None:
            results.append(
                ValidationResult(
                    check,
                    True,
                    f"{where}: declares provenance=True but is not an @tool "
                    "function in this module; its log_tool_usage call is checked "
                    "only by the contract tests",
                    "warning",
                )
            )
        elif has_provenance_call(tool.node):
            logged[tool.module] = logged.get(tool.module, 0) + 1
        elif _has_only_hollow_provenance(tool.node):
            results.append(
                ValidationResult(
                    check,
                    False,
                    f"{where}: declares provenance=True but only calls "
                    "log_tool_usage(ir=None), which records nothing reproducible. "
                    "Pass a real AnalysisStep, or set provenance=False for a tool "
                    "that changes no data.",
                )
            )
        else:
            results.append(
                ValidationResult(
                    check,
                    False,
                    f"{where}: declares provenance=True but does not call "
                    "log_tool_usage(ir=...)",
                )
            )
    for module, count in logged.items():
        results.append(
            ValidationResult(
                check,
                True,
                f"{module}: {count} provenance tool(s) call log_tool_usage(ir=...)",
            )
        )
    if tools and not results:
        results.append(
            ValidationResult(check, True, "no tool declares provenance=True")
        )
    return results


def _imported_names(plugin_dir: Path, path: Path, node: ast.AST) -> List[str]:
    """The dotted names one import statement in *path* names: ``a.b`` for
    ``import a.b``; ``a`` and ``a.<name>`` for each name of ``from a import``,
    a relative module resolved from *path*'s folder."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    parts = (node.module or "").split(".") if node.module else []
    if node.level:
        here = list(Path(os.path.relpath(path, plugin_dir)).parent.parts)
        if node.level - 1 > len(here):
            return []
        parts = here[: len(here) - (node.level - 1)] + parts
    base = ".".join(parts)
    return [base] + [f"{base}.{a.name}" for a in node.names if a.name != "*"]


# lobster-ai's own modules under lobster/agents/ (state, graph...), which a plugin may import.
# shortcut: in a site-packages install, plugins' flat modules share this folder and
# count too; domains are folders, so an import of another package's domain still fails.
_CORE_AGENT_MODULES = frozenset(
    p.stem for p in (Path(__file__).resolve().parents[1] / "agents").glob("*.py")
)


def _check_import_boundaries(plugin_dir: Path) -> List[ValidationResult]:
    """Check 7: no module under lobster/agents/ (nested or flat) imports
    ``lobster.agents.<domain>`` or anything under it for a domain outside this
    package, in any form (``import``, ``from``, relative, inside a function),
    read from the AST, so a string or a comment never counts. The package's
    own domains may import one another, and any module may import lobster-ai's
    own modules under ``lobster.agents`` (``lobster.agents.state``)."""
    results = []

    # The package's own lobster.agents names: its domain folders and flat modules.
    agents = plugin_dir / "lobster" / "agents"
    own = {
        p.stem if p.suffix == ".py" else p.name
        for p in _listdir(agents)
        if p.suffix == ".py" or os.path.isdir(p)
    }

    for module_path in _agent_python_files(plugin_dir):
        shown = Path(os.path.relpath(module_path, agents)).as_posix()
        try:
            tree = _parse_module(module_path)
        except _TooDeep as e:
            results.append(
                ValidationResult(
                    check="Import boundaries",
                    passed=True,
                    message=f"{shown}: {e}; its imports are not checked",
                    severity="warning",
                )
            )
            continue
        except SyntaxError as e:
            results.append(
                ValidationResult(
                    check="Import boundaries",
                    passed=False,
                    message=f"{shown}: "
                    + (
                        str(e)
                        if str(e).startswith("cannot be read")
                        else f"cannot be read: {e}"
                    ),
                )
            )
            continue

        found = set()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for dotted in _imported_names(plugin_dir, module_path, node):
                parts = dotted.split(".")
                if (
                    parts[:2] == ["lobster", "agents"]
                    and len(parts) > 2
                    and not parts[2].startswith("__")
                    and parts[2] not in own
                    and parts[2] not in _CORE_AGENT_MODULES
                ):
                    found.add(dotted)
        # the most specific name of each import: a.b.c, not also a.b
        violations = sorted(
            d for d in found if not any(o.startswith(d + ".") for o in found)
        )

        if violations:
            results.append(
                ValidationResult(
                    check="Import boundaries",
                    passed=False,
                    message=f"{shown}: imports another package's agent modules: "
                    + ", ".join(violations),
                )
            )
        else:
            results.append(
                ValidationResult(
                    check="Import boundaries",
                    passed=True,
                    message=f"{shown}: no cross-agent imports",
                )
            )

    return results


def _optional_tool_omissions(tree: ast.AST) -> set:
    """Lines where optional imports control tool creation or the bound inventory."""
    tools = [t for t in _module_tools("", tree) if t.identified]
    definitions = {id(t.node) for t in tools if t.node is not None}
    names = {t.name for t in tools}
    factories = {
        n.name
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and id(n) not in definitions
        and any(id(child) in definitions for child in ast.walk(n))
    }
    guards = [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.Try, ast.TryStar))
        and any(
            h.type is None
            or any(
                isinstance(t, ast.Name) and t.id == "ImportError"
                for t in ast.walk(h.type)
            )
            for h in n.handlers
        )
    ]
    flags = {
        target.id
        for guard in guards
        for handler in guard.handlers
        for statement in ast.walk(handler)
        for target, value in _assignments(statement)
        if isinstance(target, ast.Name)
        and isinstance(value, ast.Constant)
        and value.value is False
    }

    def binds_tool(nodes):
        for node in nodes:
            for n in ast.walk(node):
                if id(n) in definitions or (
                    isinstance(n, ast.Name)
                    and isinstance(n.ctx, ast.Store)
                    and n.id in names
                ):
                    return True
                values = []
                if isinstance(n, ast.Call):
                    if isinstance(n.func, ast.Name) and n.func.id in factories:
                        return True
                    if isinstance(n.func, ast.Attribute) and n.func.attr in (
                        "append",
                        "extend",
                        "insert",
                    ):
                        values = n.args
                elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.Return)):
                    if isinstance(
                        getattr(n, "value", None),
                        (ast.Name, ast.List, ast.Tuple, ast.Set),
                    ):
                        values = [n.value]
                if any(
                    isinstance(ref, ast.Name) and ref.id in names | factories
                    for value in values
                    for ref in ast.walk(value)
                ):
                    return True
        return False

    lines = {g.lineno for g in guards if binds_tool(g.body)}
    for scope, node in _scoped_nodes(tree):
        if id(scope) in definitions or not isinstance(node, (ast.If, ast.IfExp)):
            continue  # an install refusal inside an already-bound tool is valid
        if not any(
            isinstance(n, ast.Name) and n.id in flags for n in ast.walk(node.test)
        ):
            continue
        if binds_tool([node]) or (
            getattr(scope, "name", None) in factories
            and any(isinstance(n, ast.Return) for n in ast.walk(node))
        ):
            lines.add(node.lineno)
    return lines


def _check_no_import_error_guard(plugin_dir: Path) -> List[ValidationResult]:
    """Check 8: no ImportError discovery or optional-import tool omissions.

    Discovery uses entry points. Optional dependencies may refuse a bound tool's
    call with an install hint, but must not decide whether that tool exists.
    A service availability flag alone says nothing about the bound inventory.
    """
    results = []

    modules = sorted(
        set(_agent_python_files(plugin_dir))
        | set(_python_files(plugin_dir / "lobster" / "services", skip_tests=True))
        | set(_python_files(plugin_dir / "lobster" / "tools", skip_tests=True))
    )
    for init_file in modules:
        shown = init_file.relative_to(plugin_dir).as_posix()
        try:
            tree = _parse_module(init_file)
        except SyntaxError:
            continue

        if init_file.name != "__init__.py":
            omissions = _optional_tool_omissions(tree)
            results.append(
                ValidationResult(
                    "No ImportError guard",
                    not omissions,
                    (
                        f"{shown}: optional dependency controls tool creation or binding at "
                        f"line(s) {', '.join(str(n) for n in sorted(omissions))}; "
                        "keep the tool bound and refuse with an install hint"
                        if omissions
                        else f"{shown}: no optional-import tool omissions found"
                    ),
                )
            )
            continue

        # Walk AST looking for except ImportError handlers
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                exc_type = node.type
                # Match: except ImportError, except (ImportError, ...), bare except
                if exc_type is None:
                    # Bare except — flag it
                    results.append(
                        ValidationResult(
                            check="No ImportError guard",
                            passed=False,
                            message=f"{shown}: bare except handler (line {node.lineno})",
                        )
                    )
                    break
                elif isinstance(exc_type, ast.Name) and exc_type.id == "ImportError":
                    results.append(
                        ValidationResult(
                            check="No ImportError guard",
                            passed=False,
                            message=f"{shown}: except ImportError at line {node.lineno} — use entry points for agent discovery",
                        )
                    )
                    break
                elif isinstance(exc_type, ast.Tuple):
                    for elt in exc_type.elts:
                        if isinstance(elt, ast.Name) and elt.id == "ImportError":
                            results.append(
                                ValidationResult(
                                    check="No ImportError guard",
                                    passed=False,
                                    message=f"{shown}: except (..., ImportError) at line {node.lineno} — use entry points for agent discovery",
                                )
                            )
                            break
                    else:
                        continue
                    break
        else:
            results.append(
                ValidationResult(
                    check="No ImportError guard",
                    passed=True,
                    message=f"{shown}: clean (no ImportError guards)",
                )
            )

    return results


def _declared_tool_categories(plugin_dir: Path) -> dict:
    """``(module, line, public name) -> primary category``, preserving duplicates."""
    out = {}
    for tool in _tool_definitions(plugin_dir, []):
        metadata, unread, wrong = _literal_metadata(tool)
        if unread or wrong or not metadata:
            continue
        categories = metadata.get("categories")
        if not isinstance(categories, list) or not categories:
            continue
        name = tool.name
        if isinstance(tool.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in tool.node.decorator_list:
                if (
                    isinstance(decorator, ast.Call)
                    and _callee(decorator.func) == "tool"
                    and decorator.args
                    and isinstance(decorator.args[0], ast.Constant)
                    and isinstance(decorator.args[0].value, str)
                ):
                    name = decorator.args[0].value
        out[(tool.module, getattr(tool.node, "lineno", 0), name)] = categories[0]
    return out


def _contract_nodes(plugin_dir: Path, path: Path, node: ast.AST, seen=None):
    """Read literal declarations through called recipe helpers, never import them."""
    seen = set() if seen is None else seen
    pending = [(path, node)]
    while pending:
        path, node = pending.pop()
        yield from ast.walk(node)
        for call in ast.walk(node):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                continue
            key = (path, call.func.id)
            if key in seen:
                continue
            seen.add(key)
            function, source, _ = _function_in(plugin_dir, path, call.func.id, 0)
            if function is not None:
                pending.append((source, function))


def _figure_contract_declarations(plugin_dir: Path):
    """Mixin use, literal cases/skips, deferred inventories, non-literal count (AST).

    Follow called package-local helpers without importing them. Only kit classes
    with non-literal declarations can defer their literal inventory to pytest.
    """
    uses_mixin, cases, skips, expected, dynamic = False, set(), set(), set(), 0
    for test_file in _python_files(plugin_dir / "tests"):
        try:
            tree = _parse_module(test_file)
        except SyntaxError:
            continue
        for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            if not any(
                _callee(base) in ("FigureContractTestMixin", "ToolContractTestMixin")
                for base in cls.bases
            ):
                continue
            uses_mixin = True
            identity = (str(test_file), cls.name)
            attributes = {
                t.id: value.value
                for statement in cls.body
                for t, value in _assignments(statement)
                if isinstance(t, ast.Name)
                and isinstance(value, ast.Constant)
                and isinstance(value.value, str)
            }
            if "agent_module" in attributes:
                identity = (
                    attributes["agent_module"],
                    attributes.get("factory_name", ""),
                )
            before_dynamic = dynamic
            expected_names = set()
            for node in _contract_nodes(plugin_dir, test_file, cls):
                if isinstance(node, ast.Call):
                    fname = _callee(node.func)
                    if fname not in (
                        "FigureToolCase",
                        "ToolCase",
                        "RecordedResponseCase",
                        "ChainStep",
                    ):
                        continue
                    first = node.args[0] if node.args else None
                    for kw in node.keywords:
                        if kw.arg == "tool_name":
                            first = kw.value
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        cases.add((identity, first.value))
                    else:
                        dynamic += 1
            for statement in cls.body:
                for target, value in _assignments(statement):
                    if getattr(target, "id", None) == "expected_tools" and isinstance(
                        value, (ast.Set, ast.List, ast.Tuple)
                    ):
                        expected_names.update(
                            item.value
                            for item in value.elts
                            if isinstance(item, ast.Constant)
                            and isinstance(item.value, str)
                        )
                    if getattr(target, "id", None) not in (
                        "figure_contract_skips",
                        "tool_contract_skips",
                    ):
                        continue
                    mappings = [
                        n
                        for n in _contract_nodes(plugin_dir, test_file, value)
                        if isinstance(n, ast.Dict)
                    ]
                    if not mappings:
                        dynamic += 1
                    for mapping in mappings:
                        for key in mapping.keys:
                            if isinstance(key, ast.Constant) and isinstance(
                                key.value, str
                            ):
                                skips.add((identity, key.value))
                            else:
                                dynamic += 1
            if dynamic > before_dynamic and any(
                _callee(base) == "ToolContractTestMixin" for base in cls.bases
            ):
                expected.update((identity, name) for name in expected_names)
    return uses_mixin, cases, skips, expected, dynamic


def _check_figure_contract(plugin_dir: Path) -> List[ValidationResult]:
    """Check 9: figure contract is wired (presence only; pytest executes it)."""
    check = "Figure contract (D8)"
    covered = sorted(
        key[2]
        for key, primary in _declared_tool_categories(plugin_dir).items()
        if primary in {c.value for c in PROVENANCE_REQUIRED}
        or primary not in {c.value for c in AquadifCategory}
    )
    if not covered:
        return [
            ValidationResult(
                check=check,
                passed=True,
                message="no tools with a provenance-required primary category",
                severity="warning",
            )
        ]
    uses_mixin, cases, skips, expected, dynamic = _figure_contract_declarations(
        plugin_dir
    )
    if not uses_mixin:
        return [
            ValidationResult(
                check=check,
                passed=False,
                message="tests do not use FigureContractTestMixin or ToolContractTestMixin",
            )
        ]
    results = []
    if dynamic:
        results.append(
            ValidationResult(
                check=check,
                passed=True,
                message=(
                    f"{dynamic} non-literal case name(s) or skip(s) not checked "
                    "(presence check is literal-only; pytest executes D8)"
                ),
                severity="warning",
            )
        )
    # A declaration for one agent cannot cover identical tool names in several
    # implementations. Runtime contracts still decide which factory binds each one.
    required = Counter(covered)
    case_counts = Counter(name for _, name in cases)
    skip_counts = Counter(name for _, name in skips - cases)
    expected_counts = Counter(name for _, name in expected - cases - skips)
    for name, count in sorted(required.items()):
        if case_counts[name] >= count:
            results.append(
                ValidationResult(
                    check=check, passed=True, message=f"{name}: has a case"
                )
            )
        elif case_counts[name] + skip_counts[name] >= count:
            results.append(
                ValidationResult(
                    check=check,
                    passed=True,
                    message=f"{name}: skipped (reason in contract skip declaration)",
                    severity="warning",
                )
            )
        elif case_counts[name] + skip_counts[name] + expected_counts[name] >= count:
            results.append(
                ValidationResult(
                    check=check,
                    passed=True,
                    message=(
                        f"{name}: declared in expected_tools; coverage enforced by "
                        "ToolContractTestMixin.test_tool_contract_coverage"
                    ),
                    severity="warning",
                )
            )
        else:
            results.append(
                ValidationResult(
                    check=check,
                    passed=False,
                    message=f"{name}: no contract case and no skip declaration",
                )
            )
    return results


# System prompt plus tool descriptions, per expert: what the model receives on
# every call. The 19 experts of 1.3.8 measure 3,527 to 29,550 characters, about
# 11,000 at the median; 16,000 marks the clear outliers.
PROMPT_BUDGET_CHARS = 16_000


def _check_prompt_size(plugin_dir: Path) -> List[ValidationResult]:
    """Check 10: what each expert sends the model on every call, against
    PROMPT_BUDGET_CHARS. Unlike the other checks this one runs the package's
    code: it imports each entry point and builds the agent with an inert model,
    as the snapshot tests do. A package that is not importable from this
    folder (not installed, or installed from elsewhere) is not measured. Never
    a failure: over the budget is a warning."""
    import importlib

    from lobster.testing.agent_snapshot import measure_like_cloud

    check = "Prompt size"
    results = []
    root = plugin_dir.resolve()
    entry_points = _entry_points(plugin_dir)
    if not entry_points:
        results.append(
            ValidationResult(
                check,
                True,
                "no lobster.agents entry point names a config, so no prompt is "
                "measured",
                "warning",
            )
        )
    for name, value in entry_points:
        module_name, _, attr = value.partition(":")
        try:
            module = importlib.import_module(module_name.strip())
            here = Path(module.__file__).resolve().is_relative_to(root)
            config = getattr(module, attr.strip()) if here else None
        except Exception as e:
            config, why = None, type(e).__name__
        else:
            why = "imported from another folder"
        if config is None:
            results.append(
                ValidationResult(
                    check,
                    True,
                    f"{name}: not measured ({why}); install this package with "
                    f"'uv pip install -e {plugin_dir}' to measure it",
                    "warning",
                )
            )
            continue
        try:
            size = measure_like_cloud(config.factory_function, config.name)
        except Exception as e:
            results.append(
                ValidationResult(
                    check,
                    True,
                    f"{name}: not measured, the agent could not be built "
                    f"({type(e).__name__} at {_raised_at(e)})",
                    "warning",
                )
            )
            continue
        total = size["prompt"] + size["tool_descriptions"]
        over = total > PROMPT_BUDGET_CHARS
        results.append(
            ValidationResult(
                check,
                True,
                f"{config.name}: {total:,} characters per call (system prompt "
                f"{size['prompt']:,} + tool descriptions "
                f"{size['tool_descriptions']:,}); "
                + ("over the budget" if over else "budget")
                + f" of {PROMPT_BUDGET_CHARS:,}",
                "warning" if over else "error",
            )
        )
    return results
