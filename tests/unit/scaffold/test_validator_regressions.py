"""Validator failures must remain visible across supported package layouts."""

import textwrap

import pytest

from lobster.scaffold import validators


def _module(tmp_path, relative, source):
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source))
    return path


def test_crashed_check_is_an_error_and_other_checks_still_run(tmp_path, monkeypatch):
    def broken(_):
        raise RuntimeError("broken check")

    monkeypatch.setattr(validators, "_check_pep420", broken)
    results = validators.validate_plugin(tmp_path)
    assert not results[0].passed
    assert results[0].severity == "error"
    assert "RuntimeError" in results[0].message
    assert any(r.check == "Entry points" for r in results)


def test_flat_agent_config_after_heavy_import_is_rejected(tmp_path):
    _module(
        tmp_path,
        "lobster/agents/flat.py",
        """
        from langgraph.prebuilt import create_react_agent
        AGENT_CONFIG = object()
    """,
    )
    results = validators._check_agent_config_position(tmp_path)
    assert any(not r.passed and "flat.py" in r.message for r in results)


def _analyze_source(public_name="analyze_data"):
    return f'''\
from langchain_core.tools import tool

def factory(data_manager):
    @tool("{public_name}")
    def implementation():
        """Analyze data."""
        return "done"
    implementation.metadata = {{"categories": ["ANALYZE"], "provenance": True}}
    return [implementation]
'''


def test_flat_figure_tool_requires_a_case(tmp_path):
    _module(tmp_path, "lobster/agents/flat.py", _analyze_source())
    results = validators._check_figure_contract(tmp_path)
    assert any(not r.passed for r in results)


def _figure_case(agent, tool="analyze_data"):
    return f"""\
class Test{agent}(FigureContractTestMixin):
    agent_module = "lobster.agents.{agent}"
    factory_name = "factory"
    def figure_tool_cases(self):
        return [FigureToolCase("{tool}", {{}})]
"""


def test_figure_cases_use_the_public_tool_name(tmp_path):
    _module(
        tmp_path, "lobster/agents/domain/tools.py", _analyze_source("analyze_public")
    )
    _module(tmp_path, "tests/test_contract.py", _figure_case("flat", "analyze_public"))
    results = validators._check_figure_contract(tmp_path)
    assert results and all(r.passed for r in results), results


def test_one_agent_case_does_not_cover_another_agents_same_named_tool(tmp_path):
    _module(tmp_path, "lobster/agents/first.py", _analyze_source())
    _module(tmp_path, "lobster/agents/second.py", _analyze_source())
    tests = _module(tmp_path, "tests/test_contract.py", _figure_case("first"))
    assert any(not r.passed for r in validators._check_figure_contract(tmp_path))
    tests.write_text(tests.read_text() + "\n" + _figure_case("second"))
    assert all(r.passed for r in validators._check_figure_contract(tmp_path))


@pytest.mark.parametrize("folder", ["agents/domain", "services/analysis"])
def test_optional_dependency_flag_cannot_silently_remove_tools(tmp_path, folder):
    _module(
        tmp_path,
        f"lobster/{folder}/tools.py",
        """
        from langchain_core.tools import tool
        try:
            import missing_dependency
        except ImportError:
            DEPENDENCY_AVAILABLE = False
        if DEPENDENCY_AVAILABLE:
            @tool
            def optional_tool():
                'An optional tool must not disappear.'
                return "done"
    """,
    )
    results = validators._check_no_import_error_guard(tmp_path)
    assert any(not r.passed and "tools.py" in r.message for r in results)
