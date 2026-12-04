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


def _find_agent_modules(plugin_dir: Path) -> List[Path]:
    """Find all Python files in lobster/agents/*/."""
    agent_dirs = list((plugin_dir / "lobster" / "agents").glob("*"))
    modules = []
    for d in agent_dirs:
        if d.is_dir() and d.name != "__pycache__":
            for py_file in d.glob("*.py"):
                if py_file.name != "__init__.py":
                    modules.append(py_file)
    return modules


def _check_pep420(plugin_dir: Path) -> ValidationResult:
    """Check 1: PEP 420 compliance — no __init__.py at namespace boundaries."""
    violations = []
    lobster_init = plugin_dir / "lobster" / "__init__.py"
    agents_init = plugin_dir / "lobster" / "agents" / "__init__.py"

    if lobster_init.exists():
        violations.append("lobster/__init__.py")
    if agents_init.exists():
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

    if not pyproject.exists():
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


def _agent_python_files(plugin_dir: Path) -> List[Path]:
    """Every module file under lobster/agents/, nested or flat; not in __pycache__
    or a hidden folder (``.ipynb_checkpoints``), which Python never imports."""
    agents = plugin_dir / "lobster" / "agents"
    return sorted(
        p
        for p in agents.rglob("*.py")
        if p.is_file()
        and not any(
            part == "__pycache__" or part.startswith(".")
            for part in p.relative_to(agents).parts
        )
    )


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


_TOOL_CLASSES = ("BaseTool", "StructuredTool", "Tool")


@dataclass
class _Names:
    """What one module binds LangChain's tool API to."""

    tool: set  # the @tool decorator, under any name the module gives it
    partial: set  # functools.partial
    modules: set  # names whose ``.tool`` is the decorator: imported modules, ``tools``
    classes: (
        set  # tool classes under any name, and the module's classes deriving from one
    )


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
    """``tool("name")`` or ``tool(return_direct=True)``: a decorator, not a tool."""
    return (
        isinstance(node, ast.Call)
        and _names_tool(node.func, names)
        and (
            not node.args
            or (
                len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            )
        )
    )


def _pairs(target: ast.AST, value: ast.AST):
    """``(target, value)`` for each target of one assignment; a tuple target takes
    the matching element of a tuple value, else the whole value."""
    if isinstance(target, (ast.Tuple, ast.List)):
        same = isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(
            target.elts
        )
        for i, element in enumerate(target.elts):
            yield from _pairs(element, value.elts[i] if same else value)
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
    """Every name the module gives the decorator, partial and the tool classes,
    followed through imports, assignments and the module's own class bases."""
    names = _Names({"tool"}, {"partial"}, set(), set(_TOOL_CLASSES))
    bindings, classes = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.modules.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "tool":
                    names.tool.add(bound)
                elif alias.name == "partial":
                    names.partial.add(bound)
                elif alias.name == "tools":
                    names.modules.add(bound)
                elif alias.name in _TOOL_CLASSES:
                    names.classes.add(bound)
        elif isinstance(node, ast.ClassDef):
            classes.append(node)
        bindings.extend(
            (t.id, v) for t, v in _assignments(node) if isinstance(t, ast.Name)
        )
    while True:
        before = len(names.tool) + len(names.partial) + len(names.classes)
        for name, value in bindings:
            if (
                _names_tool(value, names)
                or _is_partial_of_tool(value, names)
                or _is_decorator_factory(value, names)
            ):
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
    tuple assignment) and ``setattr(owner, "metadata", value)``. A ``setattr``
    whose name is not a literal gives the call itself, which reads as a value the
    reader cannot evaluate."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "setattr"
        and len(node.args) == 3
    ):
        name = node.args[1]
        if not isinstance(name, ast.Constant):
            return [(node.args[0], node)]
        return [(node.args[0], node.args[2])] if name.value == "metadata" else []
    return [
        (target.value, value)
        for target, value in _assignments(node)
        if isinstance(target, ast.Attribute) and target.attr == "metadata"
    ]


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


def _module_tools(module: str, tree: ast.AST) -> List["_ToolDefinition"]:
    """Pair each tool with its ``<name>.metadata = ...`` in the same scope.

    Tools are ``@tool`` functions (any alias of the decorator) and names bound to
    a tool-building call. A ``.metadata`` dict with AQUADIF keys on a name that is
    neither is a tool built elsewhere: its metadata is checked, its implementation
    is not. Anything that cannot be paired carries a ``problem``.
    """
    names = _module_names(tree)
    functions, metadata, built, decorators = {}, {}, {}, set()
    nodes = list(_scoped_nodes(tree))
    classes = {}  # (scope, name) -> the class definitions of that name there
    for scope, node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            _is_tool_decorator(d, names) for d in node.decorator_list
        ):
            functions.setdefault((id(scope), node.name), []).append(node)
            decorators.update(id(d) for d in node.decorator_list)
        elif isinstance(node, ast.ClassDef):
            classes.setdefault((id(scope), node.name), []).append(node)

    def owner_key(scope, owner, line):
        """``tool`` in this scope, or ``Cls.tool`` for a tool in the class of that
        name defined last before *line*, in this scope or else in the module."""
        if isinstance(owner, ast.Name):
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
        for owner, value in _metadata_assignments(node):
            key = owner_key(scope, owner, node.lineno)
            if key:
                metadata.setdefault(key, []).append(value)
        if (
            isinstance(node, ast.Call)
            and id(node) not in decorators
            and _is_tool_construction(node, names)
        ):
            unnamed.append((scope, node))
    for scope, node in nodes:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            inner = {id(n) for n in ast.walk(node.value)}
            calls = [c for s, c in unnamed if id(c) in inner]
            if calls:
                built[(id(scope), node.targets[0].id)] = calls[0]
                unnamed = [(s, c) for s, c in unnamed if id(c) not in inner]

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
        tools.append(
            _ToolDefinition(
                name, module, defs[0], values[0] if values else None, problem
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
                    f"built by {ast.unparse(call.func)}(...) at line {call.lineno}, "
                    "not as an @tool function, and given no .metadata in its scope",
                )
            )
            continue
        problem = (
            f"{len(values)} .metadata assignments in one scope, so they cannot be paired"
            if len(values) > 1
            else ""
        )
        tools.append(_ToolDefinition(name, module, None, values[0], problem))
    for scope, call in unnamed:
        tools.append(
            _ToolDefinition(
                f"line {call.lineno}",
                module,
                None,
                None,
                f"a tool built by {ast.unparse(call.func)}(...) and not bound to a name",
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
    for (scope, name), values in metadata.items():
        if (scope, name) in functions or (scope, name) in built:
            continue
        if not any(_is_aquadif_dict(v) for v in values):
            continue  # not tool metadata as far as the reader can tell
        problem = (
            f"{len(values)} .metadata assignments in one scope, so they cannot be paired"
            if len(values) > 1
            else ""
        )
        tools.append(_ToolDefinition(name, module, None, values[0], problem))
    return tools


def _tool_definitions(plugin_dir: Path, results: List[ValidationResult]):
    """Every tool in every module under lobster/agents/ (see ``_module_tools``).

    Unreadable modules go into ``results`` as failures.
    """
    agents = plugin_dir / "lobster" / "agents"
    tools = []
    for module_path in _agent_python_files(plugin_dir):
        module = module_path.relative_to(agents).as_posix()
        try:
            tools.extend(_module_tools(module, _parse_module(module_path)))
        except (SyntaxError, RecursionError) as e:
            for check in ("AQUADIF metadata", "Provenance calls"):
                results.append(
                    ValidationResult(check, False, f"{module}: syntax error: {e}")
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
    It reads one module at a time and identifies:

    - ``@tool`` functions, the decorator under any name the module gives it:
      ``tool as t``, ``t = tool`` (also annotated or in a tuple),
      ``t = partial(tool, ...)`` with ``partial`` under any name,
      ``t = tool("name")``, ``@<imported module>.tool``;
    - names bound to ``tool(fn)``, ``tool("name")(fn)``, ``*.from_function(...)``
      or a tool class called under any name, with ``metadata=`` read from the call;
    - tool calls bound to no name, and classes deriving (directly or through the
      module's own classes) from ``BaseTool``, ``StructuredTool`` or ``Tool``
      under any name: named warnings;
    - AQUADIF metadata on a name built elsewhere: its metadata is checked.

    Metadata is read from ``t.metadata = ...`` (also annotated or in a tuple),
    ``setattr(t, "metadata", ...)`` and ``Cls.t.metadata = ...``, in the scope of
    the tool. ``@server.tool()`` on a variable is not a LangChain tool.

    It cannot follow, and leaves to the contract tests, which run the factories:
    aliases or tool base classes imported from another module of the package;
    tools built by any other helper (``create_retriever_tool``, a package's own
    builder); metadata changed after it is set; one dict shared by two tools;
    metadata assigned where it never runs (after ``return``); a tool name rebound
    to another tool; a decorator under ``@tool`` that hides the body without
    ``functools.wraps``; modules in symlinked folders; and tools defined outside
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
            "lobster/agents/; tools defined outside lobster/agents/ are not read "
            "here and are checked only by the contract tests",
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

    agents_dir = plugin_dir / "lobster" / "agents"
    if not agents_dir.exists():
        return results

    for domain_dir in agents_dir.iterdir():
        if not domain_dir.is_dir() or domain_dir.name == "__pycache__":
            continue

        init_file = domain_dir / "__init__.py"
        if not init_file.exists():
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
    tests_dir = plugin_dir / "tests"
    for test_file in sorted(tests_dir.rglob("*.py")) if tests_dir.is_dir() else []:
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
