"""
Post-generation plugin validation.

Provides AST-level and structural checks for generated plugin packages.
Used by `lobster validate-plugin <dir>` CLI command.

Nine validation checks (ordered by severity):
1. PEP 420 compliance — no __init__.py at lobster/ or lobster/agents/ level
2. pyproject.toml entry points — lobster.agents group exists with correct format
3. AGENT_CONFIG position — appears before heavy imports (AST check)
4. Factory signature — has standard parameters
5. AQUADIF metadata — each @tool in any module under lobster/agents/ has valid metadata
6. Provenance calls — each tool with provenance: True calls log_tool_usage(ir=...) itself
7. No core imports — plugin doesn't import from lobster.agents.* core agents
8. No ImportError guards — domain __init__.py must not use try/except ImportError
9. Figure contract — tests use FigureContractTestMixin and every tool whose primary
   AQUADIF category requires provenance has a FigureToolCase or a skip with a reason.
   This is a PRESENCE check only, never behavioural acceptance: the contract assertion itself is
   executed by the package's own pytest run
   (lobster.testing.contract_mixins.FigureContractTestMixin). Only LITERAL tool names in
   ``FigureToolCase(...)`` and literal ``figure_contract_skips`` keys are seen (no AST
   evaluation); non-literal ones are reported as "not checked".

SYNC NOTE: Standalone equivalent at skills/lobster-dev/scripts/validate_plugin.py — keep checks aligned.
"""

import ast
import os
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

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

    Runs 9 structural checks against the plugin directory.

    Args:
        plugin_dir: Root directory of the plugin package

    Returns:
        List of ValidationResult objects (all checks, pass or fail)
    """
    results = []

    results.append(_check_pep420(plugin_dir))
    results.extend(_check_entry_points(plugin_dir))
    results.extend(_check_agent_config_position(plugin_dir))
    results.extend(_check_factory_signature(plugin_dir))
    results.extend(_check_aquadif_metadata(plugin_dir))
    results.extend(_check_provenance_calls(plugin_dir))
    results.extend(_check_import_boundaries(plugin_dir))
    results.extend(_check_no_import_error_guard(plugin_dir))
    results.extend(_check_figure_contract(plugin_dir))

    return results


def _read_source(path: Path) -> str:
    """A module's text, decoded as Python decodes it (coding cookie, BOM, else
    UTF-8). A file that cannot be read or decoded raises SyntaxError, so each
    check reports it as it reports a syntax error instead of crashing."""
    try:
        with tokenize.open(path) as f:
            return f.read()
    except (OSError, UnicodeDecodeError, LookupError) as e:
        raise SyntaxError(f"cannot be read: {e}") from e


def _parse_module(path: Path) -> ast.AST:
    """The module's AST; anything that stops Python parsing it raises SyntaxError."""
    source = _read_source(path)
    try:
        return ast.parse(source)
    except (RecursionError, MemoryError, ValueError) as e:
        raise SyntaxError(f"cannot be parsed: {type(e).__name__}: {e}") from e


def _listdir(folder: Path) -> List[Path]:
    """The entries of *folder*, sorted; none when it cannot be listed."""
    try:
        return [folder / name for name in sorted(os.listdir(folder))]
    except OSError:
        return []


def _find_agent_modules(plugin_dir: Path) -> List[Path]:
    """Find all Python files in lobster/agents/*/."""
    modules = []
    for d in _listdir(plugin_dir / "lobster" / "agents"):
        if d.name != "__pycache__" and os.path.isdir(d):
            modules.extend(
                p for p in _listdir(d) if p.suffix == ".py" and p.name != "__init__.py"
            )
    return modules


def _check_pep420(plugin_dir: Path) -> ValidationResult:
    """Check 1: PEP 420 compliance — no __init__.py at namespace boundaries."""
    violations = []
    lobster_init = plugin_dir / "lobster" / "__init__.py"
    agents_init = plugin_dir / "lobster" / "agents" / "__init__.py"

    if os.path.exists(lobster_init):
        violations.append("lobster/__init__.py")
    if os.path.exists(agents_init):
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

    if not os.path.exists(pyproject):
        results.append(
            ValidationResult(
                check="Entry points",
                passed=False,
                message="pyproject.toml not found",
            )
        )
        return results

    try:
        import tomllib

        content = pyproject.read_text()
        parsed = tomllib.loads(content)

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
    """Check 3: AGENT_CONFIG appears before heavy imports (AST check)."""
    results = []

    for module_path in _find_agent_modules(plugin_dir):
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


def _check_factory_signature(plugin_dir: Path) -> List[ValidationResult]:
    """Check 4: Factory functions have standard parameters."""
    results = []
    required_params = {
        "data_manager",
        "callback_handler",
        "agent_name",
        "delegation_tools",
        "workspace_path",
    }

    for module_path in _find_agent_modules(plugin_dir):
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
        except SyntaxError:
            continue

        # Check if this file has AGENT_CONFIG (it's an agent module)
        has_config = any(
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "AGENT_CONFIG" for t in node.targets
            )
            for node in ast.walk(tree)
        )
        if not has_config:
            continue

        # Find factory function (function with same name as file stem, or named in AGENT_CONFIG)
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef):
                params = {arg.arg for arg in node.args.args}
                missing = required_params - params
                if not missing:
                    results.append(
                        ValidationResult(
                            check="Factory signature",
                            passed=True,
                            message=f"{module_path.name}:{node.name}() has all standard params",
                        )
                    )
                    break
                elif params & required_params:
                    # Looks like a factory but missing some params
                    results.append(
                        ValidationResult(
                            check="Factory signature",
                            passed=False,
                            message=f"{module_path.name}:{node.name}() missing params: {sorted(missing)}",
                        )
                    )
                    break

    return results


@dataclass
class _ToolDefinition:
    """One tool as the static reader sees it in one module."""

    name: str
    module: str
    node: Optional[ast.AST]  # the decorated function; None if built elsewhere
    metadata: Optional[ast.AST]  # the value assigned to <name>.metadata
    problem: str = ""  # why its metadata cannot be paired or read
    identified: bool = True  # False: metadata on a name not known to be a tool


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
        subfolders[:] = [
            d
            for d in subfolders
            if d != "__pycache__"
            and not d.startswith(".")
            and not (skip_tests and d in tests)
        ]
        for name in files:
            path = os.path.join(folder, name)
            if (
                name.endswith(".py")
                and os.path.isfile(path)
                and not (skip_tests and name == "conftest.py")
            ):
                found.append(Path(path))
    return sorted(found)


def _is_test_module(name: str, tree: ast.AST) -> bool:
    """A pytest module, by its name and what it holds: it imports pytest or
    unittest, or has a ``Test*`` class or a ``test*()`` function that takes no
    argument. (An agent's factory may itself be named ``test_<x>``.)"""
    if not (name.startswith("test_") or name.endswith("_test.py")):
        return False
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            modules = []
        if any(m.split(".")[0] in ("pytest", "unittest") for m in modules):
            return True
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            return True
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test")
            and not any(
                (
                    node.args.posonlyargs,
                    node.args.args,
                    node.args.kwonlyargs,
                    node.args.vararg,
                    node.args.kwarg,
                )
            )
        ):
            return True
    return False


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
    classes: set  # tool classes, and the module's classes deriving from one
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


def _module_names(tree: ast.AST) -> _Names:
    """Every name the module gives LangChain's decorator, functools.partial and
    LangChain's tool classes, followed through imports, assignments and the
    module's own class bases. A ``tool`` from any other library, or the module's
    own, goes into ``foreign``."""
    names = _Names({"tool"}, {"partial"}, set(), set(_TOOL_CLASSES), set(), set())
    groups = (
        names.tool,
        names.partial,
        names.modules,
        names.classes,
        names.foreign,
        names.foreign_modules,
    )
    imports = sorted(
        (n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))),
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
    for node in tree.body:  # the module's own definitions of a default name
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name in _DEFAULTS
        ):
            if node.name in names.tool:
                names.foreign.add(node.name)
            for group in groups[:4]:
                group.discard(node.name)
    bindings, classes = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            classes.append(node)
        bindings.extend(
            (t.id, v) for t, v in _assignments(node) if isinstance(t, ast.Name)
        )

    def recognised(value):
        return (
            _names_tool(value, names)
            or _is_partial_of_tool(value, names)
            or _is_decorator_factory(value, names)
        )

    while True:
        before = len(names.tool) + len(names.partial) + len(names.classes)
        for name, value in bindings:
            if recognised(value):
                names.tool.add(name)
            elif isinstance(value, (ast.Name, ast.Attribute)):
                if _callee(value) in names.partial:
                    names.partial.add(name)
                elif _callee(value) in names.classes:
                    names.classes.add(name)
        for node in classes:
            if any(_callee(base) in names.classes for base in node.bases):
                names.classes.add(node.name)
        if len(names.tool) + len(names.partial) + len(names.classes) == before:
            break
    for node in tree.body:  # a default name rebound at module level to another thing
        for target, value in _assignments(node):
            if (
                isinstance(target, ast.Name)
                and target.id in _DEFAULTS
                and not recognised(value)
                and _callee(value) not in names.partial | names.classes
            ):
                if target.id in names.tool:
                    names.foreign.add(target.id)
                for group in groups[:4]:
                    group.discard(target.id)
    return names


def _is_tool_decorator(decorator: ast.AST, names: _Names) -> bool:
    if _is_partial_of_tool(decorator, names):
        return True
    func = decorator.func if isinstance(decorator, ast.Call) else decorator
    return _names_tool(func, names)


def _is_tool_construction(call: ast.Call, names: _Names) -> bool:
    """``tool(fn)``, ``tool("name")(fn)``, ``partial(tool)(fn)``, a tool class
    called under any name, or ``*.from_function(...)``."""
    if _is_decorator_factory(call, names):
        return False
    func = call.func
    if (
        _names_tool(func, names)
        or _is_decorator_factory(func, names)
        or _is_partial_of_tool(func, names)
    ):
        return True
    return _callee(func) in names.classes or _callee(func) == "from_function"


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
    A name that is not a literal gives the call itself, which reads as a value
    the reader cannot evaluate."""
    if isinstance(node, ast.Call):
        args = node.args
        if _callee(node.func) in ("setattr", "__setattr__") and len(args) == 3:
            owner, name, value = args
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "__setattr__"
            and len(args) == 2
        ):
            owner, (name, value) = node.func.value, args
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


def _metadata_owner(node: ast.AST) -> Optional[ast.AST]:
    """``X`` when *node* is ``X.metadata`` or an item or attribute inside it."""
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        if isinstance(node, ast.Attribute) and node.attr == "metadata":
            return node.value
        node = node.value
    return None


def _metadata_changes(node: ast.AST) -> List[ast.AST]:
    """Owners whose ``.metadata`` *node* changes in place (an item, ``|=``,
    ``update()``, ``del``...) rather than assigns."""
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
    return [o for o in map(_metadata_owner, targets) if o is not None]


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


def _tool_base(node: ast.ClassDef, names: _Names) -> Optional[str]:
    """The tool class a class derives from directly, if any."""
    for base in node.bases:
        if _callee(base) in names.classes:
            return _callee(base)
    return None


def _is_aquadif_dict(node: ast.AST) -> bool:
    return isinstance(node, ast.Dict) and any(
        isinstance(key, ast.Constant) and key.value in ("categories", "provenance")
        for key in node.keys
    )


def _module_tools(
    module: str, tree: ast.AST, doubts: Optional[List[str]] = None
) -> List["_ToolDefinition"]:
    """Pair each tool with its ``<name>.metadata = ...`` in the same scope.

    Tools are ``@tool`` functions (any alias of LangChain's decorator) and names
    bound to a tool-building call. A ``.metadata`` dict with AQUADIF keys on a
    name that is neither may be a tool built elsewhere: its metadata is read, its
    implementation is not. Anything that cannot be paired carries a ``problem``.

    *doubts* collects the lines where the module may give some tool metadata in
    a way the reader cannot follow: on a loop variable or a parameter, through an
    index, ``vars()`` or ``exec``, or by changing ``.metadata`` of an object it
    cannot name. ``self`` and ``cls`` in a method are the method's class.
    """
    doubts = [] if doubts is None else doubts
    names = _module_names(tree)
    functions, metadata, built, changed, decorators = {}, {}, {}, {}, set()
    nodes = list(_scoped_nodes(tree))
    classes = {}  # (scope, name) -> the class definitions of that name there
    foreign, selfs, loose = [], {}, {}
    for scope, node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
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
        bound = None
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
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

    def owner_key(scope, owner, line):
        """``tool`` in this scope, or ``Cls.tool`` for a tool in the class of that
        name defined last before *line*, in this scope or else in the module;
        ``_self`` for self or cls in a method; None when the reader cannot tell
        which object it is (an index, a loop variable, a parameter...)."""
        if isinstance(owner, ast.Name):
            if owner.id == selfs.get(id(scope)):
                return _self
            if owner.id in loose.get(id(scope), ()):
                return None
            return (id(scope), owner.id)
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

    unnamed = []
    for scope, node in nodes:
        line = getattr(node, "lineno", 0)
        for owner, value in _metadata_assignments(node):
            key = owner_key(scope, owner, line)
            if key is None:
                if _may_hold(value, "categories", "provenance"):
                    doubts.append(f"{module} line {line}")
            elif key is not _self:
                metadata.setdefault(key, []).append(value)
        for owner in _metadata_changes(node):
            key = owner_key(scope, owner, line)
            if key is None:
                doubts.append(f"{module} line {line}")
            elif key is not _self:
                changed.setdefault(key, line)
        if _sets_attributes_unseen(node):
            doubts.append(f"{module} line {line}")
        if (
            isinstance(node, ast.Call)
            and id(node) not in decorators
            and _is_tool_construction(node, names)
        ):
            unnamed.append((scope, node))
    for scope, node in nodes:
        for target, value in _assignments(node):
            if not isinstance(target, ast.Name):
                continue
            inner = {id(n) for n in ast.walk(value)}
            calls = [c for s, c in unnamed if id(c) in inner]
            if calls:
                built[(id(scope), target.id)] = calls[0]
                unnamed = [(s, c) for s, c in unnamed if id(c) not in inner]

    def changed_after(key):
        return (
            f"its .metadata is changed at line {changed[key]} after it is set"
            if key in changed
            else ""
        )

    tool_classes = [
        node
        for defined in classes.values()
        for node in defined
        if _tool_base(node, names)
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
        elif not values and _decorated_above_tool(defs[0], names):
            problem = (
                f"no {name}.metadata assignment, and a decorator over its @tool "
                "may set one"
            )
        tools.append(
            _ToolDefinition(
                name,
                module,
                defs[0],
                values[0] if values else None,
                problem or changed_after((scope, name)),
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
                )
            )
            continue
        problem = (
            f"{len(values)} .metadata assignments in one scope, so they cannot be paired"
            if len(values) > 1
            else changed_after((scope, name))
        )
        tools.append(_ToolDefinition(name, module, None, values[0], problem))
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
    for node in tool_classes:
        tools.append(
            _ToolDefinition(
                node.name,
                module,
                None,
                None,
                f"a tool class (subclass of {_tool_base(node, names)}) at line "
                f"{node.lineno}; "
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
            else changed_after((scope, name))
        )
        tools.append(
            _ToolDefinition(name, module, None, values[0], problem, identified=False)
        )
    return tools


def _tool_definitions(plugin_dir: Path, results: List[ValidationResult]):
    """Every tool in every module under lobster/agents/ (see ``_module_tools``).

    Unreadable modules go into ``results`` as failures. When any module may set
    metadata where the reader cannot follow, a tool with none it can pair is
    named, not failed.
    """
    agents = plugin_dir / "lobster" / "agents"
    tools, doubts = [], []
    for module_path in _agent_python_files(plugin_dir):
        module = module_path.relative_to(agents).as_posix()
        try:
            tree = _parse_module(module_path)
        except SyntaxError as e:
            for check in ("AQUADIF metadata", "Provenance calls"):
                results.append(
                    ValidationResult(check, False, f"{module}: syntax error: {e}")
                )
            continue
        if _is_test_module(module_path.name, tree):
            continue
        try:
            tools.extend(_module_tools(module, tree, doubts))
        except RecursionError:
            doubts.append(f"{module}, too deeply nested to read")
            for check in ("AQUADIF metadata", "Provenance calls"):
                results.append(
                    ValidationResult(
                        check,
                        True,
                        f"{module}: too deeply nested for the static reader; its "
                        "tools are checked only by the contract tests",
                        "warning",
                    )
                )
    if doubts:
        where = doubts[0] + (f" and {len(doubts) - 1} more" if len(doubts) > 1 else "")
        for tool in tools:
            if tool.metadata is None and not tool.problem:
                tool.problem = (
                    f"no {tool.name}.metadata assignment the static reader can "
                    f"pair, and the package may set .metadata where it cannot "
                    f"follow ({where})"
                )
    return tools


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
            findings.append(f"invalid category {category!r}")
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
        return None, None, f"its .metadata is {value!r}, not a dict"
    return value, None, None


def _check_aquadif_metadata(plugin_dir: Path) -> List[ValidationResult]:
    """Check 5: every tool has valid AQUADIF metadata (per tool, AST).

    Mirrors AgentContractTestMixin: categories present and valid, at most 3, no
    provenance category buried behind the primary, and provenance=True when the
    primary category requires it. Metadata the reader cannot evaluate is a named
    warning: it is checked only by the package's contract tests.

    Every tool the reader identifies is checked or named; none passes silently.
    Where it cannot be sure, it names what it saw as a warning; it never fails a
    tool on a guess, and never crashes. It reads one module at a time, test
    modules aside, and identifies:

    - ``@tool`` functions, LangChain's decorator under any name the module gives
      it: ``tool as t``, ``t = tool`` (also annotated or in a tuple),
      ``t = partial(tool, ...)`` with ``functools.partial`` under any name,
      ``t = tool("name")``, ``@<imported LangChain module>.tool``;
    - names bound (also annotated) to ``tool(fn)`` (``fn`` by position or as
      ``name_or_callable=``), ``tool("name")(fn)``, ``*.from_function(...)`` or
      a LangChain tool class called under any name, with ``metadata=`` read
      from the call;
    - tool calls bound to no name, classes deriving (directly or through the
      module's own classes) from LangChain's ``BaseTool``, ``StructuredTool`` or
      ``Tool`` under any name, and functions under another library's ``tool``
      decorator, or the module's own: named warnings;
    - AQUADIF metadata on a name it does not know to be a tool: read, and what
      would fail is named as a warning.

    Metadata is read from ``t.metadata = ...`` (also annotated or in a tuple),
    ``setattr(t, "metadata", ...)`` and ``Cls.t.metadata = ...``, in the scope of
    the tool. A tool with no metadata it can pair fails, unless the package may
    set metadata where it cannot follow: on a loop variable or a parameter (a
    helper or a decorator), through an index, ``vars()``, ``__dict__``,
    ``exec`` or ``copy(update=...)``, in place after it is set, or in a
    decorator over ``@tool``; then the tool is named. ``self.metadata`` in a
    method belongs to the method's class. ``@server.tool()`` on a variable is
    not a LangChain tool.

    It cannot follow, and leaves to the contract tests, which run the factories:
    aliases or tool base classes imported from another module of the package;
    tools built by any other helper (``create_retriever_tool``, a package's own
    builder); one dict shared by two tools; metadata assigned where it never
    runs (after ``return``); a tool name rebound to another tool; a decorator
    under ``@tool`` that hides the body without ``functools.wraps``; modules in
    symlinked folders; and tools defined, or given metadata, outside
    ``lobster/agents/``, which the output names as not read.
    """
    check = "AQUADIF metadata"
    results: List[ValidationResult] = []
    tools = _tool_definitions(plugin_dir, results)
    if not tools and not results:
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
        if unread:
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
        else:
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
            f"read {len(_agent_python_files(plugin_dir))} module(s) under "
            "lobster/agents/, tests aside; tools defined outside "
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
            # Transition: `ir=None` was documented as an acceptable bridge, so
            # existing plugins get one release of warning before it fails.
            results.append(
                ValidationResult(
                    check,
                    True,
                    f"{where}: declares provenance=True but only calls "
                    "log_tool_usage(ir=None), which records nothing reproducible. "
                    "Pass a real AnalysisStep, or set provenance=False for a tool "
                    "that changes no data. This will fail in a future release.",
                    "warning",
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


def _check_import_boundaries(plugin_dir: Path) -> List[ValidationResult]:
    """Check 7: Plugin doesn't import from core lobster.agents.* agents."""
    results = []

    # Core agent modules that plugins should NOT import from
    core_agent_pattern = re.compile(
        r"from\s+lobster\.agents\."
        r"(?!__)"  # Not __init__
        r"(\w+)"  # domain
        r"\."
        r"(\w+)"  # module
        r"\s+import"
    )

    for module_path in _find_agent_modules(plugin_dir):
        try:
            source = _read_source(module_path)
        except SyntaxError as e:
            results.append(
                ValidationResult(
                    check="Import boundaries",
                    passed=False,
                    message=f"{module_path.name}: cannot be read: {e}",
                )
            )
            continue

        # Find the domain this plugin is in
        # Plugin structure: lobster/agents/{domain}/
        domain = module_path.parent.name

        violations = []
        for match in core_agent_pattern.finditer(source):
            imported_domain = match.group(1)
            if imported_domain != domain:
                violations.append(f"lobster.agents.{imported_domain}.{match.group(2)}")

        if violations:
            results.append(
                ValidationResult(
                    check="Import boundaries",
                    passed=False,
                    message=f"{module_path.name}: imports from core agents: {', '.join(violations)}",
                )
            )
        else:
            results.append(
                ValidationResult(
                    check="Import boundaries",
                    passed=True,
                    message=f"{module_path.name}: no cross-agent imports",
                )
            )

    return results


def _check_no_import_error_guard(plugin_dir: Path) -> List[ValidationResult]:
    """Check 8: Domain __init__.py must not use try/except ImportError.

    Agent discovery uses entry points, not eager imports. The try/except
    ImportError pattern contradicts PEP 420 and Hard Rule #8.
    """
    results = []

    for domain_dir in _listdir(plugin_dir / "lobster" / "agents"):
        if domain_dir.name == "__pycache__" or not os.path.isdir(domain_dir):
            continue

        init_file = domain_dir / "__init__.py"
        if not os.path.exists(init_file):
            continue

        try:
            tree = _parse_module(init_file)
        except SyntaxError:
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
                            message=f"{domain_dir.name}/__init__.py: bare except handler (line {node.lineno})",
                        )
                    )
                    break
                elif isinstance(exc_type, ast.Name) and exc_type.id == "ImportError":
                    results.append(
                        ValidationResult(
                            check="No ImportError guard",
                            passed=False,
                            message=f"{domain_dir.name}/__init__.py: except ImportError at line {node.lineno} — use entry points for agent discovery",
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
                                    message=f"{domain_dir.name}/__init__.py: except (..., ImportError) at line {node.lineno} — use entry points for agent discovery",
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
                    message=f"{domain_dir.name}/__init__.py: clean (no ImportError guards)",
                )
            )

    return results


def _declared_tool_categories(plugin_dir: Path) -> dict:
    """``tool name -> primary category`` from ``<tool>.metadata = {"categories": [...]}``."""
    out = {}
    for module_path in _find_agent_modules(plugin_dir):
        try:
            tree = _parse_module(module_path)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
                continue
            for target in node.targets:
                if not (
                    isinstance(target, ast.Attribute)
                    and target.attr == "metadata"
                    and isinstance(target.value, ast.Name)
                ):
                    continue
                for key, value in zip(node.value.keys, node.value.values):
                    if (
                        isinstance(key, ast.Constant)
                        and key.value == "categories"
                        and isinstance(value, ast.List)
                        and value.elts
                        and isinstance(value.elts[0], ast.Constant)
                    ):
                        out[target.value.id] = value.elts[0].value
    return out


def _figure_contract_declarations(plugin_dir: Path):
    """``(uses_mixin, literal case names, literal skip names, non-literal count)`` (AST).

    Literal-only: a case name or skips mapping that is not a literal is counted as
    dynamic and is NOT evaluated.
    """
    uses_mixin, cases, skips, dynamic = False, set(), set(), 0
    for test_file in _python_files(plugin_dir / "tests"):
        try:
            tree = _parse_module(test_file)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    name = getattr(base, "id", None) or getattr(base, "attr", None)
                    if name == "FigureContractTestMixin":
                        uses_mixin = True
            elif isinstance(node, ast.Call):
                fname = getattr(node.func, "id", None) or getattr(
                    node.func, "attr", None
                )
                if fname != "FigureToolCase":
                    continue
                first = node.args[0] if node.args else None
                for kw in node.keywords:
                    if kw.arg == "tool_name":
                        first = kw.value
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    cases.add(first.value)
                else:
                    dynamic += 1
            elif isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "figure_contract_skips" for t in node.targets
            ):
                if not isinstance(node.value, ast.Dict):
                    dynamic += 1
                    continue
                for k in node.value.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        skips.add(k.value)
                    else:
                        dynamic += 1
    return uses_mixin, cases, skips, dynamic


def _check_figure_contract(plugin_dir: Path) -> List[ValidationResult]:
    """Check 9: figure contract is wired (presence only; pytest executes it)."""
    check = "Figure contract (D8)"
    covered = sorted(
        name
        for name, primary in _declared_tool_categories(plugin_dir).items()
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
    uses_mixin, cases, skips, dynamic = _figure_contract_declarations(plugin_dir)
    if not uses_mixin:
        return [
            ValidationResult(
                check=check,
                passed=False,
                message="tests do not use FigureContractTestMixin (lobster.testing.contract_mixins)",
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
    for name in covered:
        if name in cases:
            results.append(
                ValidationResult(
                    check=check, passed=True, message=f"{name}: has a case"
                )
            )
        elif name in skips:
            results.append(
                ValidationResult(
                    check=check,
                    passed=True,
                    message=f"{name}: skipped (reason in figure_contract_skips)",
                    severity="warning",
                )
            )
        else:
            results.append(
                ValidationResult(
                    check=check,
                    passed=False,
                    message=f"{name}: no FigureToolCase and no figure_contract_skips entry",
                )
            )
    return results
