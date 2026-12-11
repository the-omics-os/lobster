"""Product regressions from plugin packages using the executed contract kit."""

import textwrap

import pytest

from lobster.scaffold import validators


def _write(root, name, source):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source))
    return path


def _tool(root):
    _write(
        root,
        "lobster/agents/domain/agent.py",
        '''\
        from langchain_core.tools import tool
        def factory(data_manager):
            @tool
            def analyze_data():
                """Analyze data."""
                return "done"
            analyze_data.metadata = {"categories": ["ANALYZE"], "provenance": True}
            return [analyze_data]
        ''',
    )


@pytest.mark.parametrize("case", ["RecordedResponseCase", "ChainStep"])
def test_executed_kit_cases_satisfy_figure_presence(tmp_path, case):
    _tool(tmp_path)
    _write(
        tmp_path,
        "tests/test_contract.py",
        f"""\
        class TestAgent(ToolContractTestMixin):
            def recorded_response_cases(self):
                return [{case}("analyze_data", {{}})]
        """,
    )
    results = validators._check_figure_contract(tmp_path)
    assert results and all(r.passed for r in results), results


@pytest.mark.parametrize("imported", [False, True])
def test_called_recipe_helpers_supply_literal_cases_without_execution(
    tmp_path, imported
):
    _tool(tmp_path)
    helper = """\
    raise RuntimeError("validation must not import recipes")
    def recipes():
        return [ToolCase("analyze_data", {})]
    """
    if imported:
        _write(tmp_path, "tests/recipes.py", helper)
        helper = "from .recipes import recipes\n"
    _write(
        tmp_path,
        "tests/test_contract.py",
        textwrap.dedent(helper)
        + "\nclass TestAgent(ToolContractTestMixin):\n"
        + "    def tool_cases(self):\n"
        + "        return recipes()\n",
    )
    results = validators._check_figure_contract(tmp_path)
    assert results and all(r.passed for r in results), results


@pytest.mark.parametrize("helper", [False, True])
def test_kit_skip_declarations_are_visible_to_figure_presence(tmp_path, helper):
    _tool(tmp_path)
    value = '{"analyze_data": Skip(SkipReason.OPTIONAL_DEP, "needs extra")}'
    prefix = ""
    if helper:
        _write(tmp_path, "tests/recipes.py", f"def skips():\n    return {value}\n")
        prefix = "from .recipes import skips\n"
        value = "skips()"
    _write(
        tmp_path,
        "tests/test_contract.py",
        prefix
        + f"class TestAgent(ToolContractTestMixin):\n    tool_contract_skips = {value}\n",
    )
    results = validators._check_figure_contract(tmp_path)
    assert results and all(r.passed for r in results), results
    assert any(r.severity == "warning" and "skipped" in r.message for r in results)


def test_uncalled_helper_does_not_supply_a_case(tmp_path):
    _tool(tmp_path)
    _write(
        tmp_path,
        "tests/test_contract.py",
        """\
        def unused():
            return [ToolCase("analyze_data", {})]
        class TestAgent(ToolContractTestMixin):
            def tool_cases(self):
                return []
        """,
    )
    assert any(not r.passed for r in validators._check_figure_contract(tmp_path))


def test_cyclic_recipe_helpers_finish_without_covering_missing_case(tmp_path):
    _tool(tmp_path)
    _write(
        tmp_path,
        "tests/test_contract.py",
        """\
        def first():
            return second()
        def second():
            return first()
        class TestAgent(ToolContractTestMixin):
            def tool_cases(self):
                return first()
        """,
    )
    results = validators._check_figure_contract(tmp_path)
    assert any(not r.passed for r in results), results


@pytest.mark.parametrize("alias", ["enable_sync_fallback", "with_sync"])
@pytest.mark.parametrize("mode", ["valid", "bad_metadata", "no_ir"])
def test_sync_fallback_preserves_tool_metadata_and_provenance_checks(
    tmp_path, alias, mode
):
    path = _write(
        tmp_path,
        "lobster/agents/domain/agent.py",
        f'''\
        from langchain_core.tools import tool
        from lobster.tools._async_compat import enable_sync_fallback as {alias}
        def factory(data_manager):
            @tool
            async def analyze_data():
                """Analyze data."""
                data_manager.log_tool_usage("analyze_data", {{}}, ir=step)
                return "done"
            sync_tool = {alias}(analyze_data)
            sync_tool.metadata = {{"categories": ["ANALYZE"], "provenance": True}}
            return [sync_tool]
        ''',
    )
    source = path.read_text()
    if mode == "bad_metadata":
        source = source.replace('"ANALYZE"', '"INVALID"')
    elif mode == "no_ir":
        source = source.replace("ir=step", "ir=None")
    path.write_text(source)
    results = validators._check_aquadif_metadata(tmp_path)
    assert results and all(r.passed for r in results) == (
        mode != "bad_metadata"
    ), results
    results = validators._check_provenance_calls(tmp_path)
    assert results and all(r.passed for r in results) == (mode != "no_ir"), results
    if mode == "valid":
        assert any("1 provenance tool(s)" in r.message for r in results), results


@pytest.mark.parametrize("folder", ["agents/domain", "tools", "services/analysis"])
def test_optional_service_refusal_does_not_mean_a_tool_disappears(tmp_path, folder):
    _write(
        tmp_path,
        f"lobster/{folder}/optional.py",
        """\
        try:
            import optional_dependency
        except ImportError:
            DEPENDENCY_AVAILABLE = False
        def guard():
            if not DEPENDENCY_AVAILABLE:
                return "Not installed. Install with: pip install example[extra]"
        """,
    )
    results = validators._check_no_import_error_guard(tmp_path)
    assert results and all(r.passed for r in results), results


@pytest.mark.parametrize(
    "shape", ["definition", "listing", "early_return", "import_guard"]
)
@pytest.mark.parametrize("folder", ["agents/domain", "tools", "services/analysis"])
def test_optional_dependency_cannot_hide_tool_creation_or_listing(
    tmp_path, shape, folder
):
    prefix = """\
from langchain_core.tools import tool
try:
    import optional_dependency
except ImportError:
    DEPENDENCY_AVAILABLE = False
"""
    function = '''\
@tool
def analyze_data():
    """Analyze data."""
    return "done"
'''
    if shape == "definition":
        source = (
            prefix + "if DEPENDENCY_AVAILABLE:\n" + textwrap.indent(function, "    ")
        )
    elif shape == "listing":
        source = (
            prefix
            + function
            + "tools = []\nif DEPENDENCY_AVAILABLE:\n    tools.append(analyze_data)\n"
        )
    elif shape == "early_return":
        source = (
            prefix
            + "def factory(data_manager):\n    if not DEPENDENCY_AVAILABLE:\n        return []\n"
            + textwrap.indent(function, "    ")
            + "    return [analyze_data]\n"
        )
    else:
        source = (
            "try:\n    import optional_dependency\n"
            + textwrap.indent(function, "    ")
            + "except ImportError:\n    pass\n"
        )
    _write(tmp_path, f"lobster/{folder}/optional.py", source)
    results = validators._check_no_import_error_guard(tmp_path)
    assert any(not r.passed for r in results), results


@pytest.mark.parametrize(
    "after", ["", "if DEPENDENCY_AVAILABLE:\n    analyze_data.invoke({})\n"]
)
def test_optional_refusal_inside_a_bound_tool_is_not_an_omission(tmp_path, after):
    _write(
        tmp_path,
        "lobster/tools/optional.py",
        '''\
        from langchain_core.tools import tool
        try:
            import optional_dependency
        except ImportError:
            DEPENDENCY_AVAILABLE = False
        @tool
        def analyze_data():
            """Analyze data."""
            if not DEPENDENCY_AVAILABLE:
                return "Install with: pip install example[extra]"
            return "done"
        tools = [analyze_data]
        ''',
    )
    path = tmp_path / "lobster/tools/optional.py"
    path.write_text(path.read_text() + after)
    results = validators._check_no_import_error_guard(tmp_path)
    assert results and all(r.passed for r in results), results
