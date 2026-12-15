"""Tests for plugin validation checks."""

import os
import re
import shutil
import subprocess  # nosec B404 # runs the validator CLI in a child process with a timeout
import sys
import textwrap
from pathlib import Path

import pytest

from lobster.scaffold import scaffold_agent, validators
from lobster.scaffold.validators import (
    _check_aquadif_metadata,
    _check_import_boundaries,
    _check_provenance_calls,
    validate_plugin,
)


class TestValidatePlugin:
    """Test validate_plugin on scaffolded packages."""

    def test_scaffold_passes_all_checks(self, tmp_path):
        """A freshly scaffolded package should pass all validation checks."""
        pkg_dir = scaffold_agent(
            name="test_expert",
            display_name="Test Expert",
            description="Test agent",
            tier="free",
            output_dir=tmp_path,
        )
        results = validate_plugin(pkg_dir)
        failures = [r for r in results if not r.passed]
        assert not failures, "Scaffolded package should pass all checks:\n" + "\n".join(
            f"  FAIL [{r.check}] {r.message}" for r in failures
        )

    def test_pep420_violation_detected(self, tmp_path):
        """Detect PEP 420 violations (extra __init__.py)."""
        pkg_dir = scaffold_agent(
            name="test_expert",
            display_name="Test Expert",
            description="Test",
            tier="free",
            output_dir=tmp_path,
        )
        # Create forbidden __init__.py
        (pkg_dir / "lobster" / "__init__.py").write_text("# bad")

        results = validate_plugin(pkg_dir)
        pep420_results = [r for r in results if r.check == "PEP 420 compliance"]
        assert any(not r.passed for r in pep420_results)

    def test_entry_points_validated(self, tmp_path):
        """Entry points must end with :AGENT_CONFIG."""
        pkg_dir = scaffold_agent(
            name="test_expert",
            display_name="Test Expert",
            description="Test",
            tier="free",
            output_dir=tmp_path,
        )
        results = validate_plugin(pkg_dir)
        ep_results = [r for r in results if r.check == "Entry points"]
        assert any(r.passed for r in ep_results)

    def test_agent_config_position_validated(self, tmp_path):
        """AGENT_CONFIG position check works."""
        pkg_dir = scaffold_agent(
            name="test_expert",
            display_name="Test Expert",
            description="Test",
            tier="free",
            output_dir=tmp_path,
        )
        results = validate_plugin(pkg_dir)
        config_results = [r for r in results if r.check == "AGENT_CONFIG position"]
        assert any(r.passed for r in config_results)

    def test_factory_signature_validated(self, tmp_path):
        """Factory signature check works."""
        pkg_dir = scaffold_agent(
            name="test_expert",
            display_name="Test Expert",
            description="Test",
            tier="free",
            output_dir=tmp_path,
        )
        results = validate_plugin(pkg_dir)
        factory_results = [r for r in results if r.check == "Factory signature"]
        assert any(r.passed for r in factory_results)

    def test_aquadif_metadata_validated(self, tmp_path):
        """AQUADIF metadata check works."""
        pkg_dir = scaffold_agent(
            name="test_expert",
            display_name="Test Expert",
            description="Test",
            tier="free",
            output_dir=tmp_path,
        )
        results = validate_plugin(pkg_dir)
        aquadif_results = [r for r in results if r.check == "AQUADIF metadata"]
        assert any(r.passed for r in aquadif_results)

    def test_provenance_calls_validated(self, tmp_path):
        """Provenance call check uses has_provenance_call from aquadif.py (Delta 1)."""
        pkg_dir = scaffold_agent(
            name="test_expert",
            display_name="Test Expert",
            description="Test",
            tier="free",
            output_dir=tmp_path,
        )
        results = validate_plugin(pkg_dir)
        prov_results = [r for r in results if r.check == "Provenance calls"]
        assert any(r.passed for r in prov_results)

    def test_import_boundaries_validated(self, tmp_path):
        """Import boundary check works."""
        pkg_dir = scaffold_agent(
            name="test_expert",
            display_name="Test Expert",
            description="Test",
            tier="free",
            output_dir=tmp_path,
        )
        results = validate_plugin(pkg_dir)
        import_results = [r for r in results if r.check == "Import boundaries"]
        assert any(r.passed for r in import_results)

    def test_children_scaffold_passes(self, tmp_path):
        """Package with children should also pass all checks."""
        pkg_dir = scaffold_agent(
            name="epigenomics_expert",
            display_name="Epigenomics Expert",
            description="Epigenomics analysis",
            tier="free",
            children=["methylation_expert", "chromatin_expert"],
            output_dir=tmp_path,
        )
        results = validate_plugin(pkg_dir)
        failures = [r for r in results if not r.passed]
        assert (
            not failures
        ), "Scaffolded package with children should pass all checks:\n" + "\n".join(
            f"  FAIL [{r.check}] {r.message}" for r in failures
        )


class TestIrNoneFails:
    """`log_tool_usage(ir=None)` records nothing reproducible: validate-plugin fails
    it, as AgentContractTestMixin's provenance test does."""

    @staticmethod
    def _provenance_results(tmp_path, transform):
        pkg_dir = scaffold_agent(
            name="test_expert",
            display_name="Test Expert",
            description="Test",
            tier="free",
            output_dir=tmp_path,
        )
        shared = next(pkg_dir.rglob("shared_tools.py"))
        shared.write_text(transform(shared.read_text()))
        results = validate_plugin(pkg_dir)
        return [r for r in results if r.check == "Provenance calls"]

    def test_only_ir_none_fails(self, tmp_path):
        results = self._provenance_results(
            tmp_path, lambda src: src.replace("ir=ir,", "ir=None,")
        )
        failed = [r for r in results if not r.passed]
        assert failed and all("ir=None" in r.message for r in failed)
        assert not any(r.severity == "warning" for r in results)

    def test_no_ir_keyword_still_fails(self, tmp_path):
        results = self._provenance_results(
            tmp_path, lambda src: src.replace("ir=ir,", "")
        )
        assert any(not r.passed for r in results)

    def test_real_ir_passes_without_warning(self, tmp_path):
        results = self._provenance_results(tmp_path, lambda src: src)
        assert results and all(r.passed and r.severity == "error" for r in results)


class TestEachToolIsChecked:
    """Metadata and provenance are checked tool by tool, in every agent module.

    One correct tool must not cover for another, and a tool outside a file named
    shared_tools.py, or in a flat lobster/agents/<module>.py layout, is checked too.
    """

    TOOLS = "lobster/agents/epigenomics/shared_tools.py"
    ANALYZE_META = (
        "    analyze_epigenomics.metadata = {\n"
        '        "categories": ["ANALYZE"],\n'
        '        "provenance": True,\n'
        "    }"
    )
    UTILITY_META = (
        "    list_epigenomics_modalities.metadata = {\n"
        '        "categories": ["UTILITY"],\n'
        '        "provenance": False,\n'
        "    }\n"
    )
    ANALYZE_LOG = (
        "        data_manager.log_tool_usage(\n"
        '            tool_name="analyze_epigenomics",'
    )

    @pytest.fixture(scope="class")
    def scaffolded(self, tmp_path_factory):
        return scaffold_agent(
            name="epigenomics_expert",
            display_name="Epigenomics Expert",
            description="DNA methylation analysis",
            tier="free",
            output_dir=tmp_path_factory.mktemp("scaffold"),
        )

    @pytest.fixture
    def pkg(self, scaffolded, tmp_path):
        return Path(shutil.copytree(scaffolded, tmp_path / scaffolded.name))

    def _edit(self, pkg, old, new, path=None):
        target = pkg / (path or self.TOOLS)
        text = target.read_text()
        assert old in text, old
        target.write_text(text.replace(old, new, 1))

    def _analyze_ir_none(self, pkg):
        target = pkg / self.TOOLS
        text = target.read_text()
        start = text.index(self.ANALYZE_LOG)
        at = text.index("ir=ir,", start)
        target.write_text(text[:at] + "ir=None," + text[at + len("ir=ir,") :])

    def _analyze_without_log(self, pkg):
        target = pkg / self.TOOLS
        text = target.read_text()
        start = text.index(self.ANALYZE_LOG)
        end = text.index("        )\n", start) + len("        )\n")
        target.write_text(text[:start] + text[end:])

    @staticmethod
    def _about(results, check, tool):
        return [r for r in results if r.check == check and tool in r.message]

    def test_a_clean_scaffold_names_no_tool_in_a_finding(self, pkg):
        # Prompt size is measured only for an installed package; this one is not.
        results = [r for r in validate_plugin(pkg) if r.check != "Prompt size"]
        assert all(r.passed and r.severity == "error" for r in results)

    @pytest.mark.parametrize(
        "old,new,tool",
        [
            (
                UTILITY_META,
                UTILITY_META.replace('"categories": ["UTILITY"],\n', ""),
                "list_epigenomics_modalities",
            ),
            (
                ANALYZE_META,
                ANALYZE_META.replace('"ANALYZE"', '"ANALYSE"'),
                "analyze_epigenomics",
            ),
            (
                ANALYZE_META,
                ANALYZE_META.replace('["ANALYZE"]', '["UTILITY", "ANALYZE"]'),
                "analyze_epigenomics",
            ),
            (
                ANALYZE_META,
                ANALYZE_META.replace(
                    '["ANALYZE"]', '["ANALYZE", "UTILITY", "ANNOTATE", "QUALITY"]'
                ),
                "analyze_epigenomics",
            ),
            (
                ANALYZE_META,
                ANALYZE_META.replace('"provenance": True', '"provenance": False'),
                "analyze_epigenomics",
            ),
        ],
        ids=[
            "no-categories",
            "invalid-category",
            "buried-category",
            "four-categories",
            "flag-false",
        ],
    )
    def test_a_metadata_defect_fails_and_names_the_tool(self, pkg, old, new, tool):
        self._edit(pkg, old, new)
        found = self._about(validate_plugin(pkg), "AQUADIF metadata", tool)
        assert found and not any(r.passed for r in found)

    def test_one_tool_without_a_log_call_fails_beside_tools_that_log(self, pkg):
        self._analyze_without_log(pkg)
        found = self._about(
            validate_plugin(pkg), "Provenance calls", "analyze_epigenomics"
        )
        assert found and not any(r.passed for r in found)

    def test_one_tool_passing_ir_none_fails_by_name(self, pkg):
        self._analyze_ir_none(pkg)
        results = validate_plugin(pkg)
        found = self._about(results, "Provenance calls", "analyze_epigenomics")
        assert found and not any(r.passed for r in found)
        assert "ir=None" in found[0].message
        failed = [r for r in results if r.check == "Provenance calls" and not r.passed]
        assert failed == found

    def test_metadata_the_reader_cannot_evaluate_is_a_named_warning(self, pkg):
        self._edit(
            pkg,
            self.ANALYZE_META,
            '    analyze_epigenomics.metadata = make_metadata("ANALYZE")',
        )
        found = self._about(
            validate_plugin(pkg), "AQUADIF metadata", "analyze_epigenomics"
        )
        assert found and all(r.severity == "warning" for r in found)

    def test_a_tools_module_of_another_name_is_checked(self, pkg):
        tools = pkg / self.TOOLS
        tools.rename(tools.with_name("epigenomics_tools.py"))
        self._edit(
            pkg,
            self.ANALYZE_META,
            self.ANALYZE_META.replace('"ANALYZE"', '"ANALYSE"'),
            "lobster/agents/epigenomics/epigenomics_tools.py",
        )
        found = self._about(
            validate_plugin(pkg), "AQUADIF metadata", "analyze_epigenomics"
        )
        assert found and not any(r.passed for r in found)

    def test_a_flat_agents_layout_is_checked(self, pkg):
        tools = pkg / self.TOOLS
        tools.rename(pkg / "lobster/agents/epigenomics_tools.py")
        self._edit(
            pkg,
            self.ANALYZE_META,
            self.ANALYZE_META.replace('"ANALYZE"', '"ANALYSE"'),
            "lobster/agents/epigenomics_tools.py",
        )
        found = self._about(
            validate_plugin(pkg), "AQUADIF metadata", "analyze_epigenomics"
        )
        assert found and not any(r.passed for r in found)


class TestNoToolPassesSilently:
    """Tool patterns the static reader cannot pair are findings, never silent passes."""

    GOOD = (
        "\n\ndef _good():\n"
        "    @tool\n"
        "    def ok_tool() -> str:\n"
        '        """ok"""\n'
        '        return "x"\n'
        "\n"
        '    ok_tool.metadata = {"categories": ["UTILITY"], "provenance": False}\n'
    )

    @classmethod
    def _results(cls, tmp_path, source):
        module = tmp_path / "lobster" / "agents" / "dom"
        module.mkdir(parents=True)
        (module / "agent.py").write_text(
            "from langchain_core.tools import StructuredTool, tool\n"
            + textwrap.dedent(source)
            + cls.GOOD
        )
        return _check_aquadif_metadata(tmp_path) + _check_provenance_calls(tmp_path)

    @staticmethod
    def _about(results, tool):
        return [r for r in results if tool in r.message]

    def test_an_aliased_tool_decorator_is_checked(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            from langchain_core.tools import tool as lc_tool

            def factory(data_manager):
                @lc_tool
                def hidden() -> str:
                    \"\"\"h\"\"\"
                    return "x"

                return [hidden]
            """,
        )
        found = self._about(results, "hidden")
        assert found and not any(r.passed for r in found)

    @pytest.mark.parametrize(
        "build",
        [
            "tool(_impl)",
            'tool("hidden")(_impl)',
            'StructuredTool.from_function(func=_impl, name="hidden", description="d", '
            'metadata={"categories": ["ANALYZE"], "provenance": True})',
        ],
        ids=["tool-call", "tool-name-call", "from-function"],
    )
    def test_a_tool_built_by_a_call_is_a_named_warning(self, tmp_path, build):
        results = self._results(
            tmp_path,
            f"""
            def _impl() -> str:
                \"\"\"h\"\"\"
                return "x"

            def factory(data_manager):
                hidden = {build}
                return [hidden]
            """,
        )
        found = self._about(results, "hidden")
        assert found and all(r.severity == "warning" for r in found)

    def test_metadata_that_is_not_a_dict_fails(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            def factory(data_manager):
                @tool
                def bad() -> str:
                    \"\"\"b\"\"\"
                    return "x"

                bad.metadata = None
                return [bad]
            """,
        )
        found = self._about(results, "bad")
        assert found and not any(r.passed for r in found)

    def test_metadata_from_another_function_does_not_complete_a_tool(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            def factory(data_manager):
                @tool
                def analyze() -> str:
                    \"\"\"a\"\"\"
                    data_manager.log_tool_usage(tool_name="analyze", ir=None)
                    return "x"

                return [analyze]

            def _tag(analyze):
                analyze.metadata = {"categories": ["UTILITY"], "provenance": False}
            """,
        )
        found = self._about(results, "analyze")
        assert found and all(not r.passed or r.severity == "warning" for r in found)

    def test_the_good_tool_beside_them_passes(self, tmp_path):
        results = self._results(tmp_path, "")
        assert results and all(r.passed and r.severity == "error" for r in results)

    @pytest.mark.parametrize(
        "bind, decorator",
        [
            ("my_tool = tool", "@my_tool"),
            ("ptool = functools.partial(tool, parse_docstring=False)", "@ptool"),
            ("", "@functools.partial(tool, parse_docstring=False)"),
        ],
        ids=["assigned", "partial-bound", "partial-inline"],
    )
    def test_a_rebound_tool_decorator_is_checked(self, tmp_path, bind, decorator):
        results = self._results(
            tmp_path,
            f"""
            import functools

            {bind}

            def factory(data_manager):
                {decorator}
                def hidden() -> str:
                    \"\"\"h\"\"\"
                    return "x"

                return [hidden]
            """,
        )
        found = self._about(results, "hidden")
        assert found and not any(r.passed for r in found)

    def test_a_basetool_subclass_is_a_named_warning(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            from langchain_core.tools import BaseTool

            class Hidden(BaseTool):
                name: str = "hidden"
                description: str = "d"

                def _run(self) -> str:
                    return "x"

            def factory(data_manager):
                return [Hidden()]
            """,
        )
        found = self._about(results, "Hidden")
        assert found and all(r.severity == "warning" for r in found)

    @pytest.mark.parametrize(
        "value", ["None", '{"owner": "me"}'], ids=["none", "no-aquadif-keys"]
    )
    def test_a_built_tool_with_wrong_metadata_fails(self, tmp_path, value):
        results = self._results(
            tmp_path,
            f"""
            def _impl() -> str:
                \"\"\"h\"\"\"
                return "x"

            def factory(data_manager):
                hidden = tool(_impl)
                hidden.metadata = {value}
                return [hidden]
            """,
        )
        found = self._about(results, "hidden")
        assert found and not any(r.passed for r in found)

    def test_a_built_tool_with_metadata_from_a_name_is_a_named_warning(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            META = {"owner": "me"}

            def _impl() -> str:
                \"\"\"h\"\"\"
                return "x"

            def factory(data_manager):
                hidden = tool(_impl)
                hidden.metadata = META
                return [hidden]
            """,
        )
        found = self._about(results, "hidden")
        assert found and all(r.severity == "warning" for r in found)

    def test_metadata_on_a_reused_name_built_elsewhere_is_read(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            from somewhere import make_analyze

            def factory_a(data_manager):
                @tool
                def analyze() -> str:
                    \"\"\"a\"\"\"
                    return "x"

                analyze.metadata = {"categories": ["UTILITY"], "provenance": False}
                return [analyze]

            def factory_b(data_manager):
                analyze = make_analyze(data_manager)
                analyze.metadata = {"categories": ["ANALYSE"], "provenance": True}
                return [analyze]
            """,
        )
        found = self._about(results, "analyze")
        # make_analyze may or may not build a tool: what would fail is named
        assert any(r.severity == "warning" and "ANALYSE" in r.message for r in found)
        assert all(r.passed for r in found)

    def test_a_reused_name_without_its_own_metadata_fails(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            def factory_a(data_manager):
                @tool
                def analyze() -> str:
                    \"\"\"a\"\"\"
                    return "x"

                analyze.metadata = {"categories": ["UTILITY"], "provenance": False}
                return [analyze]

            def factory_b(data_manager):
                @tool
                def analyze() -> str:
                    \"\"\"a\"\"\"
                    return "x"

                return [analyze]
            """,
        )
        found = self._about(results, "analyze")
        assert any(not r.passed for r in found)
        assert not any("another function" in r.message for r in found)

    @pytest.mark.parametrize(
        "source",
        [
            """
            def factory(data_manager):
                @tool
                def ping() -> str:
                    \"\"\"p\"\"\"
                    return "x"

                setattr(ping, "metadata", {"categories": ["UTILITY"], "provenance": False})
                return [ping]
            """,
            """
            def factory(data_manager):
                @tool
                def ping() -> str:
                    \"\"\"p\"\"\"
                    return "x"

                ping.metadata: dict = {"categories": ["UTILITY"], "provenance": False}
                return [ping]
            """,
            """
            class Tools:
                @tool
                def ping() -> str:
                    \"\"\"p\"\"\"
                    return "x"

            Tools.ping.metadata = {"categories": ["UTILITY"], "provenance": False}

            def factory(data_manager):
                return [Tools.ping]
            """,
        ],
        ids=["setattr", "annotated", "class-attribute"],
    )
    def test_metadata_set_another_valid_way_passes(self, tmp_path, source):
        results = self._results(tmp_path, source)
        assert not self._about(results, "ping")
        assert results and all(r.passed and r.severity == "error" for r in results)


class TestSourcesInAnyEncoding:
    """A module Python can read is read the same way; one it cannot is a failure, never a crash."""

    TOOL = (
        "from langchain_core.tools import tool\n"
        "# café\n"
        "def factory(data_manager):\n"
        "    @tool\n"
        "    def hidden() -> str:\n"
        '        """h"""\n'
        '        return "x"\n'
        "    return [hidden]\n"
    )

    @staticmethod
    def _write(tmp_path, data: bytes) -> Path:
        module = tmp_path / "lobster" / "agents" / "dom"
        module.mkdir(parents=True)
        (module / "agent.py").write_bytes(data)
        return tmp_path

    @pytest.mark.parametrize(
        "data",
        [
            ("# -*- coding: latin-1 -*-\n" + TOOL).encode("latin-1"),
            b"\xef\xbb\xbf" + TOOL.encode("utf-8"),
        ],
        ids=["latin-1-cookie", "utf-8-bom"],
    )
    def test_a_valid_module_in_another_encoding_is_checked(self, tmp_path, data):
        plugin = self._write(tmp_path, data)
        results = validate_plugin(plugin)
        hidden = [r for r in results if "hidden" in r.message]
        assert hidden and not any(r.passed for r in hidden)
        assert not any("syntax error" in r.message for r in results)

    def test_an_undecodable_module_is_a_failure_not_a_crash(self, tmp_path):
        plugin = self._write(tmp_path, self.TOOL.encode("latin-1"))
        results = validate_plugin(plugin)
        unread = [r for r in results if "agent.py" in r.message and not r.passed]
        assert unread


class TestCoverageIsNamed:
    def test_the_metadata_check_says_what_it_did_not_read(self, tmp_path):
        module = tmp_path / "lobster" / "agents" / "dom"
        module.mkdir(parents=True)
        (module / "agent.py").write_text(
            "from langchain_core.tools import tool\n" + TestNoToolPassesSilently.GOOD
        )
        messages = [r.message for r in _check_aquadif_metadata(tmp_path) if r.passed]
        assert any(
            "tools defined outside lobster/agents/ are not read" in m for m in messages
        )


class TestNeverACrash:
    """A module no check can read is a failure that names it, and one too deeply
    nested for the parser a named warning; the validator never crashes."""

    @staticmethod
    def _plugin(tmp_path) -> Path:
        module = tmp_path / "lobster" / "agents" / "dom"
        module.mkdir(parents=True)
        (module / "agent.py").write_text(
            "from langchain_core.tools import tool\n" + TestNoToolPassesSilently.GOOD
        )
        return module

    @pytest.mark.parametrize(
        "name, make",
        [
            ("rot.py", lambda p: p.write_bytes(b"# -*- coding: rot13 -*-\nk = 1\n")),
        ],
        ids=["non-text-codec"],
    )
    def test_an_unreadable_module_is_a_failure(self, tmp_path, name, make):
        module = self._plugin(tmp_path)
        make(module / name)
        results = validate_plugin(tmp_path)
        assert any(not r.passed and name in r.message for r in results)

    def test_a_module_too_deep_to_parse_is_named(self, tmp_path):
        module = self._plugin(tmp_path)
        (module / "deep.py").write_text("X = " + "+".join(["1"] * 200000) + "\n")
        about = [r for r in validate_plugin(tmp_path) if "deep.py" in r.message]
        assert about and all(r.passed for r in about), [r.message for r in about]
        assert any("too deeply nested" in r.message for r in about)


class TestListedFormsAreIdentified:
    """Each listed way to make a tool, written another way, is still read."""

    _results = TestNoToolPassesSilently._results
    _about = staticmethod(TestNoToolPassesSilently._about)

    @pytest.mark.parametrize(
        "bind, decorator",
        [
            (
                "from functools import partial as P\nptool = P(tool, parse_docstring=False)",
                "@ptool",
            ),
            ("from typing import Any\nmy_tool: Any = tool", "@my_tool"),
            ("my_tool, _unused = tool, None", "@my_tool"),
            ("lc = tool('renamed', return_direct=False)", "@lc"),
            ("import langchain_core.tools as lt", "@lt.tool"),
        ],
        ids=["partial-renamed", "annotated", "tuple", "decorator-factory", "module"],
    )
    def test_the_decorator_written_another_way_is_checked(
        self, tmp_path, bind, decorator
    ):
        source = textwrap.indent(bind, " " * 12)
        results = self._results(
            tmp_path,
            f"""
{source}

            def factory(data_manager):
                {decorator}
                def hidden() -> str:
                    \"\"\"h\"\"\"
                    return "x"

                return [hidden]
            """,
        )
        found = self._about(results, "hidden")
        assert found and not any(r.passed for r in found)
        assert not any("lc: built by" in r.message for r in results)

    @pytest.mark.parametrize(
        "header, base",
        [
            ("from langchain_core.tools import BaseTool as BT", "BT"),
            (
                "from langchain_core.tools import BaseTool\n"
                "class DomBase(BaseTool):\n"
                "    pass",
                "DomBase",
            ),
        ],
        ids=["aliased", "through-a-base"],
    )
    def test_a_tool_class_written_another_way_is_a_named_warning(
        self, tmp_path, header, base
    ):
        source = textwrap.indent(header, " " * 12)
        results = self._results(
            tmp_path,
            f"""
{source}

            class Analyze({base}):
                name: str = "analyze"
                description: str = "d"

                def _run(self) -> str:
                    return "x"

            def factory(data_manager):
                return [Analyze()]
            """,
        )
        found = self._about(results, "Analyze")
        assert found and all(r.severity == "warning" for r in found)

    def test_an_aliased_tool_constructor_is_a_named_warning(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            from langchain_core.tools import StructuredTool as ST

            def _impl() -> str:
                return "x"

            def factory(data_manager):
                hidden = ST(name="hidden", description="d", func=_impl)
                return [hidden]
            """,
        )
        found = self._about(results, "hidden")
        assert found and all(r.severity == "warning" for r in found)

    @pytest.mark.parametrize(
        "metadata, fails",
        [
            ('{"categories": ["UTILITY"], "provenance": False}', False),
            ('{"categories": ["ANALYSE"], "provenance": False}', True),
        ],
        ids=["valid", "invalid"],
    )
    def test_metadata_passed_to_the_constructor_is_read(
        self, tmp_path, metadata, fails
    ):
        results = self._results(
            tmp_path,
            f"""
            def _impl() -> str:
                \"\"\"h\"\"\"
                return "x"

            def factory(data_manager):
                hidden = StructuredTool.from_function(
                    func=_impl, name="hidden", description="d", metadata={metadata}
                )
                return [hidden]
            """,
        )
        found = self._about(results, "hidden")
        if fails:
            assert any(not r.passed and "ANALYSE" in r.message for r in found)
        else:
            assert not found


class TestNoFalseFailure:
    """Code the contract tests accept is never a failure."""

    _results = TestNoToolPassesSilently._results
    _about = staticmethod(TestNoToolPassesSilently._about)
    UTIL = '{"categories": ["UTILITY"], "provenance": False}'

    def test_setattr_with_the_name_in_a_variable_is_not_a_failure(self, tmp_path):
        results = self._results(
            tmp_path,
            f"""
            ATTR = "metadata"

            def factory(data_manager):
                @tool
                def ping() -> str:
                    \"\"\"p\"\"\"
                    return "x"

                setattr(ping, ATTR, {self.UTIL})
                return [ping]
            """,
        )
        assert all(r.passed for r in self._about(results, "ping"))

    @pytest.mark.parametrize(
        "first, fails",
        [(UTIL, False), ('{"categories": ["ANALYSE"], "provenance": False}', True)],
        ids=["valid", "invalid"],
    )
    def test_metadata_set_by_tuple_unpacking_is_paired(self, tmp_path, first, fails):
        results = self._results(
            tmp_path,
            f"""
            def factory(data_manager):
                @tool
                def ping() -> str:
                    \"\"\"p\"\"\"
                    return "x"

                @tool
                def pong() -> str:
                    \"\"\"p\"\"\"
                    return "x"

                ping.metadata, pong.metadata = {first}, {self.UTIL}
                return [ping, pong]
            """,
        )
        assert all(r.passed for r in self._about(results, "pong"))
        ping = self._about(results, "ping")
        if fails:
            assert any(not r.passed and "ANALYSE" in r.message for r in ping)
        else:
            assert all(r.passed for r in ping)

    def test_the_same_class_name_in_two_factories_is_paired_in_each(self, tmp_path):
        results = self._results(
            tmp_path,
            f"""
            def factory_a(data_manager):
                class Tools:
                    @tool
                    def ping() -> str:
                        \"\"\"p\"\"\"
                        return "x"

                Tools.ping.metadata = {self.UTIL}
                return [Tools.ping]

            def factory_b(data_manager):
                class Tools:
                    @tool
                    def ping() -> str:
                        \"\"\"p\"\"\"
                        return "x"

                Tools.ping.metadata = {self.UTIL}
                return [Tools.ping]
            """,
        )
        assert results and all(r.passed and r.severity == "error" for r in results)

    def test_a_server_tool_decorator_is_not_a_langchain_tool(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            from mcp.server.fastmcp import FastMCP

            server = FastMCP("x")

            @server.tool()
            def search() -> str:
                return "x"
            """,
        )
        assert not self._about(results, "search")

    def test_a_hidden_folder_is_not_read(self, tmp_path):
        stale = tmp_path / "lobster" / "agents" / "other" / ".ipynb_checkpoints"
        stale.mkdir(parents=True)
        (stale / "agent-checkpoint.py").write_text(
            "from langchain_core.tools import tool\n"
            "def factory(data_manager):\n"
            "    @tool\n"
            "    def hidden() -> str:\n"
            '        """h"""\n'
            '        return "x"\n'
            "    return [hidden]\n"
        )
        results = self._results(tmp_path, "")
        assert not self._about(results, "hidden")


class TestWhatTheReaderCannotFollowIsNamed:
    """Where the static reader cannot be sure, a named warning: never a failure,
    never silence, never a crash."""

    UTIL = TestNoFalseFailure.UTIL
    TWO = """
        @tool
        def ping() -> str:
            \"\"\"p\"\"\"
            return "x"

        @tool
        def pong() -> str:
            \"\"\"p\"\"\"
            return "x"
    """

    @staticmethod
    def _write(tmp_path, source, name="agent.py"):
        module = tmp_path / "lobster" / "agents" / "dom"
        module.mkdir(parents=True, exist_ok=True)
        (module / name).write_text(textwrap.dedent(source))
        return tmp_path

    @classmethod
    def _results(cls, tmp_path, source):
        cls._write(tmp_path, source)
        return _check_aquadif_metadata(tmp_path) + _check_provenance_calls(tmp_path)

    @staticmethod
    def _named_not_failed(results, *tools):
        for name in tools:
            found = [r for r in results if f": {name}" in r.message]
            assert found, f"{name} is not named"
            assert all(r.passed for r in found), [r.message for r in found]

    @pytest.mark.parametrize(
        "tagging",
        [
            "for t in (ping, pong):\n    t.metadata = {UTIL}",
            "def _tag(t):\n    t.metadata = {UTIL}\n\n_tag(ping)\n_tag(pong)",
            "tools = [ping, pong]\ntools[0].metadata = {UTIL}\ntools[1].metadata = {UTIL}",
            "for t in (ping, pong):\n    object.__setattr__(t, 'metadata', {UTIL})",
            "for t in (ping, pong):\n    vars(t)['metadata'] = {UTIL}",
        ],
        ids=["loop", "helper", "index", "object-setattr", "vars"],
    )
    def test_metadata_set_where_the_reader_cannot_follow_is_not_a_failure(
        self, tmp_path, tagging
    ):
        tagging = tagging.replace("{UTIL}", self.UTIL)
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n"
            + textwrap.dedent(self.TWO)
            + "\n"
            + tagging
            + "\n",
        )
        self._named_not_failed(results, "ping", "pong")

    def test_metadata_set_by_a_decorator_is_not_a_failure(self, tmp_path):
        results = self._results(
            tmp_path,
            f"""
            from langchain_core.tools import tool

            def aquadif(t):
                t.metadata = {self.UTIL}
                return t

            @aquadif
            @tool
            def ping() -> str:
                \"\"\"p\"\"\"
                return "x"
            """,
        )
        self._named_not_failed(results, "ping")

    def test_metadata_set_by_a_helper_in_another_module_is_not_a_failure(
        self, tmp_path
    ):
        self._write(
            tmp_path,
            f"""
            def tag(tools):
                for t in tools:
                    t.metadata = {self.UTIL}
                return tools
            """,
            name="common.py",
        )
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n"
            "from lobster.agents.dom.common import tag\n"
            + textwrap.dedent(self.TWO)
            + "\ntag([ping, pong])\n",
        )
        self._named_not_failed(results, "ping", "pong")

    @pytest.mark.parametrize(
        "assign",
        [
            "ping.metadata, *_rest = {UTIL}, None, None",
            'ping.metadata = {"categories": ["UTILITY"]}\nping.metadata["provenance"] = False',
            'ping.metadata = {"categories": [], "provenance": False}\n'
            'ping.metadata["categories"].append("UTILITY")',
        ],
        ids=["starred", "completed-later", "appended-later"],
    )
    def test_metadata_the_reader_cannot_finish_reading_is_not_a_failure(
        self, tmp_path, assign
    ):
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n"
            "@tool\n"
            "def ping() -> str:\n"
            '    """p"""\n'
            '    return "x"\n' + assign.replace("{UTIL}", self.UTIL) + "\n",
        )
        self._named_not_failed(results, "ping")

    def test_a_tool_without_metadata_still_fails_beside_a_class_with_metadata(
        self, tmp_path
    ):
        results = self._results(
            tmp_path,
            """
            from langchain_core.tools import tool

            class Record:
                def __init__(self):
                    self.metadata = {"provenance": True, "source": "GEO"}

            @tool
            def ping() -> str:
                \"\"\"p\"\"\"
                return "x"
            """,
        )
        assert any(not r.passed and ": ping" in r.message for r in results)
        assert not any(": self" in r.message for r in results)

    def test_metadata_on_something_that_is_not_a_tool_is_not_a_failure(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            class Summary:
                pass

            summary = Summary()
            summary.metadata = {"categories": ["control", "treated"]}
            """,
        )
        self._named_not_failed(results, "summary")
        assert any("control" in r.message for r in results)

    @pytest.mark.parametrize(
        "source",
        [
            "from smolagents import tool\n\n@tool\ndef fetch() -> str:\n"
            '    """f"""\n    return "x"\n',
            "import strands\n\n@strands.tool\ndef fetch() -> str:\n"
            '    """f"""\n    return "x"\n',
            "def tool(f):\n    return f\n\n@tool\ndef fetch() -> str:\n"
            '    """f"""\n    return "x"\n',
        ],
        ids=["smolagents", "strands-module", "own-decorator"],
    )
    def test_another_librarys_tool_is_not_a_failure(self, tmp_path, source):
        results = self._results(tmp_path, source)
        self._named_not_failed(results, "fetch")

    def test_another_librarys_tool_class_is_not_a_tool(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            from mcp.types import Tool

            spec = Tool(name="fetch", inputSchema={"type": "object"})
            """,
        )
        assert all(r.passed for r in results)
        assert not any(": spec" in r.message for r in results)

    @pytest.mark.parametrize(
        "path, header",
        [
            ("tests/test_helpers.py", ""),
            ("test/helpers.py", ""),
            ("test_helpers.py", "import pytest\n"),
            ("conftest.py", "import pytest\n"),
        ],
        ids=["tests-folder", "test-folder", "pytest-module", "conftest"],
    )
    def test_a_test_module_in_the_package_is_not_read(self, tmp_path, path, header):
        target = tmp_path / "lobster" / "agents" / "dom" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            header + "from langchain_core.tools import tool\n\n@tool\n"
            'def echo(text: str) -> str:\n    """e"""\n    return text\n\n\n'
            "def test_echo_round_trip():\n"
            '    assert echo.invoke({"text": "a"}) == "a"\n'
        )
        results = _check_aquadif_metadata(tmp_path) + _check_provenance_calls(tmp_path)
        assert not any("echo" in r.message for r in results)

    def test_an_agent_module_named_like_a_test_is_read(self, tmp_path):
        target = tmp_path / "lobster" / "agents" / "test" / "test_expert.py"
        target.parent.mkdir(parents=True)
        target.write_text(
            "from langchain_core.tools import tool\n\n"
            "def test_expert(data_manager):\n"
            "    @tool\n"
            "    def echo() -> str:\n"
            '        """e"""\n'
            '        return "x"\n\n'
            "    return [echo]\n"
        )
        results = _check_aquadif_metadata(tmp_path)
        assert any(not r.passed and ": echo" in r.message for r in results)

    def test_an_expression_too_deep_to_show_is_not_a_syntax_error(self, tmp_path):
        chain = "x" + ".a" * 600
        results = self._results(
            tmp_path,
            f"""
            from langchain_core.tools import tool

            def never_called(x):
                return {chain}.from_function(func=len)
            """,
        )
        assert all(r.passed for r in results)
        assert not any("syntax error" in r.message for r in results)

    def test_the_tool_function_given_by_keyword_is_a_tool(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            from langchain_core.tools import tool

            def _impl() -> str:
                \"\"\"h\"\"\"
                return "x"

            hidden = tool(name_or_callable=_impl)
            """,
        )
        found = [r for r in results if ": hidden" in r.message]
        assert found and all(r.severity == "warning" for r in found)

    def test_an_annotated_built_tool_is_named_by_its_name(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            from langchain_core.tools import BaseTool, tool

            def _impl() -> str:
                \"\"\"h\"\"\"
                return "x"

            hidden: BaseTool = tool(_impl)
            """,
        )
        assert any(": hidden" in r.message for r in results)
        assert not any("not bound to a name" in r.message for r in results)


class TestNeverFailedOnAGuess:
    """Aliases, builders, scopes, test modules and deep sources: what the reader
    cannot be sure of is read correctly or named, never failed."""

    UTIL = TestNoFalseFailure.UTIL
    PING = '@tool\ndef ping() -> str:\n    """p"""\n    return "x"\n'
    _write = staticmethod(TestWhatTheReaderCannotFollowIsNamed._write)
    _results = TestWhatTheReaderCannotFollowIsNamed._results
    _named_not_failed = staticmethod(
        TestWhatTheReaderCannotFollowIsNamed._named_not_failed
    )

    def _module(self, tmp_path, tail, header="from langchain_core.tools import tool\n"):
        return self._results(
            tmp_path, header + self.PING + tail.replace("{UTIL}", self.UTIL) + "\n"
        )

    def test_a_tool_returned_by_its_builder_is_not_a_failure(self, tmp_path):
        results = self._results(
            tmp_path,
            f"""
            from langchain_core.tools import tool

            def _make_ping():
                @tool
                def ping() -> str:
                    \"\"\"p\"\"\"
                    return "x"

                return ping

            def factory(data_manager):
                p = _make_ping()
                p.metadata = {self.UTIL}
                return [p]
            """,
        )
        self._named_not_failed(results, "ping")
        assert all(r.passed for r in results)

    def test_metadata_on_an_alias_of_the_tool_is_read(self, tmp_path):
        results = self._module(tmp_path, "t = ping\nt.metadata = {UTIL}")
        assert all(r.passed for r in results), [r.message for r in results]
        assert any("metadata complete for 1 tool" in r.message for r in results)

    def test_an_alias_does_not_hide_invalid_metadata(self, tmp_path):
        results = self._module(
            tmp_path,
            't = ping\nt.metadata = {"categories": ["ANALYSE"], "provenance": False}',
        )
        assert any(
            not r.passed and ": ping" in r.message and "ANALYSE" in r.message
            for r in results
        )

    @pytest.mark.parametrize(
        "change",
        [
            'md = ping.metadata\nmd["categories"] = ["UTILITY"]',
            'cats = ping.metadata["categories"]\ncats.append("UTILITY")',
            'ping.metadata.get("categories").append("UTILITY")',
        ],
        ids=["alias-item", "alias-of-an-item", "call-chain"],
    )
    def test_a_change_through_an_alias_or_a_call_is_not_a_failure(
        self, tmp_path, change
    ):
        results = self._module(
            tmp_path,
            'ping.metadata = {"categories": [], "provenance": False}\n' + change,
        )
        self._named_not_failed(results, "ping")

    @pytest.mark.parametrize(
        "tagging",
        [
            'setattr(ping, *("metadata", {UTIL}))',
            'spec = (ping, "metadata", {UTIL})\nsetattr(*spec)',
            'object.__setattr__(*(ping, "metadata", {UTIL}))',
        ],
        ids=["starred-rest", "starred-all", "object-starred"],
    )
    def test_setattr_with_unpacked_arguments_is_not_a_failure(self, tmp_path, tagging):
        results = self._module(tmp_path, tagging)
        self._named_not_failed(results, "ping")

    @pytest.mark.parametrize(
        "completion",
        [
            'tools = [ping]\ntools[0].metadata["categories"].append("UTILITY")',
            'tools = [ping]\nfor t in tools:\n    t.metadata["provenance"] = False',
        ],
        ids=["through-an-index", "in-a-loop"],
    )
    def test_an_incomplete_literal_completed_where_the_reader_cannot_follow(
        self, tmp_path, completion
    ):
        first = (
            '{"categories": [], "provenance": False}'
            if "categories" in completion
            else '{"categories": ["UTILITY"]}'
        )
        results = self._module(tmp_path, f"ping.metadata = {first}\n" + completion)
        self._named_not_failed(results, "ping")
        named = " ".join(r.message for r in results if ": ping" in r.message)
        assert "missing" in named

    def test_an_invalid_category_still_fails_beside_an_unrelated_doubt(self, tmp_path):
        results = self._module(
            tmp_path,
            'ping.metadata = {"categories": ["ANALYSE"], "provenance": False}\n'
            "def _tag(t):\n    t.metadata = {UTIL}\n",
        )
        assert any(
            not r.passed and ": ping" in r.message and "ANALYSE" in r.message
            for r in results
        )

    def test_a_function_local_import_does_not_relabel_another_librarys_tool(
        self, tmp_path
    ):
        results = self._results(
            tmp_path,
            f"""
            from smolagents import tool

            @tool
            def fetch() -> str:
                \"\"\"f\"\"\"
                return "x"

            def factory(data_manager):
                from langchain_core.tools import tool

                @tool
                def ping() -> str:
                    \"\"\"p\"\"\"
                    return "x"

                ping.metadata = {self.UTIL}
                return [ping]
            """,
        )
        self._named_not_failed(results, "fetch")
        assert all(r.passed for r in results)
        assert any("metadata complete for 1 tool" in r.message for r in results)

    def test_a_tool_under_a_function_local_langchain_import_is_still_checked(
        self, tmp_path
    ):
        results = self._results(
            tmp_path,
            """
            def factory(data_manager):
                from langchain_core.tools import tool

                @tool
                def ping() -> str:
                    \"\"\"p\"\"\"
                    return "x"

                return [ping]
            """,
        )
        assert any(not r.passed and ": ping" in r.message for r in results)

    def test_a_loop_variable_named_tool_elsewhere_hides_no_tool(self, tmp_path):
        results = self._module(
            tmp_path, "def show(tools):\n    for tool in tools:\n        print(tool)"
        )
        assert any(not r.passed and ": ping" in r.message for r in results)

    @pytest.mark.parametrize(
        "builder",
        [
            "def build(server):\n    tool = server.tool\n\n    @tool()\n",
            "def build(tool):\n    @tool\n",
            "def build(server):\n    from fastmcp import tool\n\n    @tool\n",
        ],
        ids=["local-rebinding", "parameter", "local-foreign-import"],
    )
    def test_tool_rebound_inside_a_function_is_not_a_failure(self, tmp_path, builder):
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n\n"
            + builder
            + '    def search() -> str:\n        """s"""\n        return "x"\n\n'
            "    return search\n",
        )
        self._named_not_failed(results, "search")

    @pytest.mark.parametrize(
        "construction",
        [
            "import pydantic_ai\n\nspec = pydantic_ai.Tool(_search, metadata={META})",
            "from fastmcp.tools import Tool as McpTool\n\n"
            "spec = McpTool.from_function(_search, metadata={META})",
            "class Registry:\n    @classmethod\n    def from_function(cls, f, metadata):\n"
            "        return f\n\nspec = Registry.from_function(_search, metadata={META})",
        ],
        ids=["module-Tool", "foreign-from_function", "own-from_function"],
    )
    def test_another_librarys_tool_construction_is_not_a_failure(
        self, tmp_path, construction
    ):
        results = self._results(
            tmp_path,
            'def _search() -> str:\n    """s"""\n    return "x"\n\n'
            + construction.replace("{META}", '{"source": "pubmed"}')
            + "\n",
        )
        assert all(r.passed for r in results), [r.message for r in results]

    def test_the_packages_own_tool_classes_are_not_langchains(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            class BaseTool:
                def __init__(self, name, metadata=None):
                    self.name = name
                    self.metadata = metadata

            class Tool(BaseTool):
                pass

            fetch = Tool("fetch", metadata={"categories": ["search"]})
            """,
        )
        assert all(r.passed for r in results), [r.message for r in results]

    @pytest.mark.parametrize(
        "construction",
        [
            "from langchain_core.tools import StructuredTool\n\n"
            "spec = StructuredTool.from_function(func=_search, metadata={META})",
            "import langchain_core.tools as lct\n\n"
            "spec = lct.StructuredTool.from_function(func=_search, metadata={META})",
        ],
        ids=["imported-class", "module-attribute"],
    )
    def test_langchains_tool_construction_is_still_checked(
        self, tmp_path, construction
    ):
        results = self._results(
            tmp_path,
            'def _search() -> str:\n    """s"""\n    return "x"\n\n'
            + construction.replace(
                "{META}", '{"categories": ["ANALYSE"], "provenance": False}'
            )
            + "\n",
        )
        assert any(
            not r.passed and ": spec" in r.message and "ANALYSE" in r.message
            for r in results
        )

    @pytest.mark.parametrize(
        "name, test",
        [
            ("test_echo.py", "def test_echo_round_trip(tmp_path):"),
            ("echo_test.py", "async def test_echo_async(monkeypatch):"),
        ],
    )
    def test_a_test_module_with_fixtures_is_not_read_and_is_named(
        self, tmp_path, name, test
    ):
        self._write(
            tmp_path,
            "from langchain_core.tools import tool\n\n@tool\n"
            'def echo(text: str) -> str:\n    """e"""\n    return text\n\n\n'
            + test
            + '\n    assert echo.invoke({"text": "a"}) == "a"\n',
            name=name,
        )
        results = _check_aquadif_metadata(tmp_path) + _check_provenance_calls(tmp_path)
        assert not any("echo:" in r.message for r in results)
        assert any(name in r.message and r.passed for r in results)

    def test_an_agent_module_with_a_test_like_helper_is_read(self, tmp_path):
        self._write(
            tmp_path,
            "from langchain_core.tools import tool\n\n"
            'AGENT_CONFIG = {"name": "probe"}\n\n'
            "def test_connection(url):\n    return url\n\n@tool\n"
            'def echo(text: str) -> str:\n    """e"""\n    return text\n',
            name="test_tools.py",
        )
        results = _check_aquadif_metadata(tmp_path)
        assert any(not r.passed and ": echo" in r.message for r in results)

    def test_a_module_too_deep_for_the_parser_is_named_not_failed(
        self, tmp_path, monkeypatch
    ):
        import ast

        from lobster.scaffold import validators

        text = 'AGENT_CONFIG = {"name": "probe"}\n'

        class Parser:
            """The validator's ast, whose parser runs out of depth on *text*."""

            def __getattr__(self, name):
                return getattr(ast, name)

            @staticmethod
            def parse(source, *args, **kwargs):
                if source == text:
                    raise RecursionError("maximum recursion depth exceeded")
                return ast.parse(source, *args, **kwargs)

        self._write(tmp_path, text)
        monkeypatch.setattr(validators, "ast", Parser())
        results = validate_plugin(tmp_path)
        about = [r for r in results if "agent.py" in r.message]
        assert about and all(r.passed for r in about), [r.message for r in about]
        assert any("too deeply nested" in r.message for r in about)

    @pytest.mark.parametrize(
        "metadata",
        [
            '{"categories": [0x' + "f" * 3600 + '], "provenance": False}',
            "0x" + "f" * 3600,
        ],
        ids=["category", "whole-value"],
    )
    def test_a_huge_number_in_metadata_is_a_finding_not_a_crash(
        self, tmp_path, metadata
    ):
        results = self._module(tmp_path, f"ping.metadata = {metadata}")
        assert any(not r.passed and ": ping" in r.message for r in results)

    def test_only_identified_tools_are_counted_as_complete(self, tmp_path):
        results = self._module(
            tmp_path,
            "ping.metadata = {UTIL}\nclass S:\n    pass\n\nsummary = S()\n"
            "summary.metadata = {UTIL}",
        )
        assert any("metadata complete for 1 tool(s)" in r.message for r in results)

    def test_an_unreadable_module_is_said_once(self, tmp_path):
        module = tmp_path / "lobster" / "agents" / "dom"
        module.mkdir(parents=True)
        (module / "agent.py").write_bytes(b"X = 1\nY = 2\nZ = '\xff'\n")
        results = _check_import_boundaries(tmp_path)
        assert any("cannot be read" in r.message for r in results)
        assert not any("cannot be read: cannot be read" in r.message for r in results)


class TestFollowedAcrossScopesAndBuilders:
    """A change from another function, an alias chain or a reused alias, and a
    tool a builder returns: followed or named, never failed on a guess, never
    silent."""

    UTIL = TestNoFalseFailure.UTIL
    PING = TestNeverFailedOnAGuess.PING
    PONG = PING.replace("ping", "pong")
    _write = staticmethod(TestWhatTheReaderCannotFollowIsNamed._write)
    _results = TestWhatTheReaderCannotFollowIsNamed._results
    _named_not_failed = staticmethod(
        TestWhatTheReaderCannotFollowIsNamed._named_not_failed
    )

    def _module(self, tmp_path, tail, tools=None):
        return self._results(
            tmp_path,
            "from langchain_core.tools import tool\n"
            + (tools if tools is not None else self.PING)
            + tail.replace("{UTIL}", self.UTIL)
            + "\n",
        )

    def test_a_change_from_another_function_is_not_a_failure(self, tmp_path):
        results = self._module(
            tmp_path,
            'ping.metadata = {"categories": ["ANALYZE"], "provenance": False}\n\n'
            'def _enable():\n    ping.metadata["provenance"] = True\n',
        )
        self._named_not_failed(results, "ping")

    def test_a_change_from_a_closure_is_not_a_failure(self, tmp_path):
        results = self._results(
            tmp_path,
            """
            from langchain_core.tools import tool

            def factory(data_manager):
                @tool
                def ping() -> str:
                    \"\"\"p\"\"\"
                    return "x"

                ping.metadata = {"categories": ["UTILITY"]}

                def _fix():
                    ping.metadata["provenance"] = False

                _fix()
                return [ping]
            """,
        )
        self._named_not_failed(results, "ping")

    def test_a_change_from_another_function_is_never_silent(self, tmp_path):
        results = self._module(
            tmp_path,
            "ping.metadata = {UTIL}\n\n"
            'def _retag():\n    ping.metadata["categories"] = ["ANALYSE"]\n',
        )
        named = [r for r in results if ": ping" in r.message]
        assert named and all(r.severity == "warning" for r in named)
        assert not any("metadata complete" in r.message for r in results)

    def test_a_local_name_in_another_function_is_not_the_tool(self, tmp_path):
        results = self._module(
            tmp_path,
            "ping.metadata = {UTIL}\n\n"
            "def other(thing):\n    ping = thing\n"
            '    ping.metadata["source"] = "x"\n',
        )
        assert all(r.passed for r in results), [r.message for r in results]
        assert any("metadata complete for 1 tool" in r.message for r in results)

    def test_an_alias_reused_for_two_tools_is_not_a_failure(self, tmp_path):
        results = self._module(
            tmp_path,
            "t = ping\nt.metadata = {UTIL}\nt = pong\nt.metadata = {UTIL}",
            tools=self.PING + self.PONG,
        )
        self._named_not_failed(results, "ping", "pong")

    def test_an_alias_of_an_alias_is_read(self, tmp_path):
        results = self._module(tmp_path, "t = ping\nu = t\nu.metadata = {UTIL}")
        assert all(r.passed for r in results), [r.message for r in results]
        assert any("metadata complete for 1 tool" in r.message for r in results)

    @pytest.mark.parametrize(
        "returned, caller",
        [
            ("    t = ping\n    return t\n", "p = _make()\np.metadata = {UTIL}"),
            (
                "    return ping, pong\n",
                "a, b = _make()\na.metadata = {UTIL}\nb.metadata = {UTIL}",
            ),
            (
                "    return [ping, pong]\n",
                "a, b = _make()\na.metadata = {UTIL}\nb.metadata = {UTIL}",
            ),
        ],
        ids=["through-an-alias", "in-a-tuple", "in-a-list"],
    )
    def test_tools_a_builder_returns_and_its_caller_tags_are_not_failures(
        self, tmp_path, returned, caller
    ):
        tools = "def _make():\n" + textwrap.indent(self.PING + self.PONG, "    ")
        results = self._module(tmp_path, returned + "\n" + caller, tools=tools)
        self._named_not_failed(results, "ping")

    def test_a_builder_whose_caller_is_in_another_module(self, tmp_path):
        self._write(
            tmp_path,
            "from langchain_core.tools import tool\n\n"
            "def make_ping():\n"
            + textwrap.indent(self.PING, "    ")
            + "    return ping\n",
            name="common.py",
        )
        results = self._results(
            tmp_path,
            "from lobster.agents.dom.common import make_ping\n\n"
            f"p = make_ping()\np.metadata = {self.UTIL}\n",
        )
        self._named_not_failed(results, "ping")

    @pytest.mark.parametrize(
        "returned", ["    return ping\n", "    return [ping, pong]\n"]
    )
    def test_a_returned_tool_nobody_tags_still_fails(self, tmp_path, returned):
        tools = "def _make():\n" + textwrap.indent(self.PING + self.PONG, "    ")
        results = self._module(
            tmp_path,
            returned + "\ndef factory(data_manager):\n    return _make()\n",
            tools=tools,
        )
        assert any(not r.passed and ": ping" in r.message for r in results)

    def test_a_shared_tools_builder_still_fails_its_untagged_tool(self, tmp_path):
        tools = (
            "def create_shared_tools(data_manager):\n"
            + textwrap.indent(self.PING + self.PONG, "    ")
            + f"    ping.metadata = {self.UTIL}\n    return [ping, pong]\n"
        )
        results = self._module(
            tmp_path,
            "\ndef factory(data_manager):\n"
            "    tools = create_shared_tools(data_manager)\n    return tools\n",
            tools=tools,
        )
        assert any(not r.passed and ": pong" in r.message for r in results)

    def test_a_huge_number_in_the_tool_options_is_not_a_crash(self, tmp_path):
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n\n"
            'def _impl() -> str:\n    """h"""\n    return "x"\n\n'
            'hidden = tool("hidden", return_direct=0x' + "f" * 3600 + ")(_impl)\n",
        )
        assert any(": hidden" in r.message for r in results)


class TestNamesAreResolvedAsPythonDoes:
    """A name a function binds is that function's own, a doubt carries down an
    alias chain, every kind of rebinding counts, a comprehension's variable is
    its own, and what a builder returns is followed through an alias."""

    UTIL = TestNoFalseFailure.UTIL
    _results = TestWhatTheReaderCannotFollowIsNamed._results
    _named_not_failed = staticmethod(
        TestWhatTheReaderCannotFollowIsNamed._named_not_failed
    )
    LS = '@tool\ndef list_samples() -> str:\n    """l"""\n    return "a"\n'
    CS = LS.replace("list_samples", "count_samples")
    AN = LS.replace("list_samples", "analyze")

    def _run(self, tmp_path, body, module="", factory=""):
        source = (
            textwrap.dedent(body)
            .replace("{MODULE}", module)
            .replace("{TOOLS}", textwrap.indent(factory, "    "))
            .replace("{UTIL}", self.UTIL)
        )
        return self._results(
            tmp_path,
            "from types import SimpleNamespace\n"
            "from langchain_core.tools import tool\n\n" + source,
        )

    @pytest.mark.parametrize(
        "body",
        [
            """
            {MODULE}
            t = list_samples

            def factory(data_manager):
                t = SimpleNamespace()
                u = t
                u.metadata = {UTIL}
                return [list_samples]
            """,
            """
            {MODULE}
            def factory(data_manager):
                list_samples = SimpleNamespace()
                u = list_samples
                u.metadata = {UTIL}
                return []
            """,
        ],
        ids=["local-name-over-a-module-alias", "local-name-over-the-tool"],
    )
    def test_a_name_the_function_binds_is_not_the_modules_tool(self, tmp_path, body):
        results = self._run(tmp_path, body, module=self.LS)
        assert any(
            not r.passed and ": list_samples: no list_samples.metadata" in r.message
            for r in results
        ), [r.message for r in results]

    @pytest.mark.parametrize(
        "body",
        [
            """
            {MODULE}
            list_samples.metadata = {UTIL}

            def _retag(items):
                names = [list_samples.name for list_samples in items]
                list_samples.metadata["categories"] = ["ANALYSE"]
                return names
            """,
            """
            def factory(data_manager):
            {TOOLS}
                list_samples.metadata = {UTIL}

                def _retag(items):
                    _ = [list_samples for list_samples in items]
                    list_samples.metadata["categories"] = ["ANALYSE"]

                _retag([])
                return [list_samples]
            """,
        ],
        ids=["in-another-function", "in-a-closure"],
    )
    def test_a_comprehension_variable_does_not_hide_a_change(self, tmp_path, body):
        results = self._run(tmp_path, body, module=self.LS, factory=self.LS)
        named = [r for r in results if ": list_samples" in r.message]
        assert named and all(r.passed and r.severity == "warning" for r in named), [
            r.message for r in results
        ]
        assert not any("metadata complete" in r.message for r in results)

    def test_a_change_through_a_comprehension_variable_is_still_a_doubt(self, tmp_path):
        results = self._run(
            tmp_path,
            """
            {MODULE}
            _ = [t.metadata.update({UTIL}) for t in (list_samples, count_samples)]
            """,
            module=self.LS + self.CS,
        )
        self._named_not_failed(results, "list_samples", "count_samples")

    @pytest.mark.parametrize(
        "lines, tools, named",
        [
            (
                "t = list_samples\nu = t\nt = None\nu.metadata = {UTIL}",
                "LS",
                ["list_samples"],
            ),
            (
                "t = None\nt = list_samples\nu = t\nu.metadata = {UTIL}",
                "LS",
                ["list_samples"],
            ),
            (
                "t = list_samples\nu = t\nt = count_samples\nu.metadata = {UTIL}\n"
                "count_samples.metadata = {UTIL}",
                "LS CS",
                ["list_samples"],
            ),
            (
                "t = list_samples\nt.metadata = {UTIL}\n"
                "if (t := analyze) is not None:\n    t.metadata = {UTIL}",
                "LS AN",
                ["list_samples", "analyze"],
            ),
            (
                "t = list_samples\nt.metadata = {UTIL}\n"
                "match analyze:\n    case t:\n        t.metadata = {UTIL}",
                "LS AN",
                ["list_samples", "analyze"],
            ),
        ],
        ids=[
            "rebound-after-the-alias",
            "bound-twice-before-the-alias",
            "reused-for-a-second-tool",
            "rebound-by-a-walrus",
            "rebound-by-a-match-capture",
        ],
    )
    def test_an_alias_chain_through_a_rebound_name_is_not_a_failure(
        self, tmp_path, lines, tools, named
    ):
        factory = "".join(getattr(self, t) for t in tools.split()) + lines + "\n"
        results = self._run(
            tmp_path,
            "def factory(data_manager):\n{TOOLS}    return []\n",
            factory=factory,
        )
        self._named_not_failed(results, *named)

    def test_an_alias_in_a_function_of_a_module_tool_is_still_read(self, tmp_path):
        results = self._run(
            tmp_path,
            """
            {MODULE}
            def factory(data_manager):
                t = list_samples
                t.metadata = {UTIL}
                return [list_samples]
            """,
            module=self.LS,
        )
        assert all(r.passed for r in results), [r.message for r in results]
        assert any("metadata complete for 1 tool" in r.message for r in results)

    def test_what_a_builder_returns_is_followed_through_an_alias(self, tmp_path):
        results = self._run(
            tmp_path,
            """
            def _make(data_manager):
            {TOOLS}    return list_samples

            def factory(data_manager):
                ls = _make(data_manager)
                t = ls
                t.metadata = {UTIL}
                return [t]
            """,
            factory=self.LS,
        )
        self._named_not_failed(results, "list_samples")


class TestEveryCheckFinishes:
    """A check that raises is a named failure, and the other checks still run."""

    def test_a_check_that_raises_is_named_and_the_others_still_run(
        self, tmp_path, monkeypatch
    ):
        pkg = scaffold_agent(
            name="test_expert",
            display_name="Test Expert",
            description="Test agent",
            tier="free",
            output_dir=tmp_path,
        )
        before = validate_plugin(pkg)

        def boom(plugin_dir):
            raise RuntimeError("boom")

        monkeypatch.setattr(validators, "_check_provenance_calls", boom)
        after = validate_plugin(pkg)
        check = "Provenance calls"
        named = [r for r in after if r.check == check]
        assert len(named) == 1, [r.message for r in named]
        assert not named[0].passed and named[0].severity == "error"
        assert re.fullmatch(
            r"check 6 could not finish: RuntimeError at [\w.]+:\d+", named[0].message
        ), named[0].message
        assert [r for r in after if r.check != check] == [
            r for r in before if r.check != check
        ]


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions that apply to this user",
)
class TestListingNeverCrashes:
    """A folder the validator cannot enter, or a file where a folder belongs, is never a crash."""

    GOOD = TestNoToolPassesSilently.GOOD

    @pytest.mark.parametrize(
        "locked",
        ["lobster/agents/dom/locked", "lobster/agents/dom", "lobster/agents"],
        ids=["nested", "domain", "agents"],
    )
    def test_a_folder_that_can_be_listed_but_not_entered(self, tmp_path, locked):
        module = tmp_path / "lobster" / "agents" / "dom"
        (module / "locked").mkdir(parents=True)
        (module / "agent.py").write_text(
            "from langchain_core.tools import tool\n" + self.GOOD
        )
        (module / "__init__.py").write_text("")
        (module / "locked" / "stray.py").write_text("X = 1\n")
        folder = tmp_path / locked
        folder.chmod(0o444)
        try:
            validate_plugin(tmp_path)
        finally:
            folder.chmod(0o755)

    def test_agents_is_a_file(self, tmp_path):
        (tmp_path / "lobster").mkdir()
        (tmp_path / "lobster" / "agents").write_text("not a folder\n")
        validate_plugin(tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX FIFOs and symlinks")
class TestOddEntriesAreNotModules:
    """A folder, a broken link or a FIFO named ``*.py`` in a domain, and a FIFO
    named ``__init__.py`` or ``pyproject.toml``, is never opened: never a hang,
    and the "Files read" line names it."""

    @staticmethod
    def _plugin(tmp_path):
        module = tmp_path / "lobster" / "agents" / "dom"
        module.mkdir(parents=True)
        (module / "agent.py").write_text(
            'AGENT_CONFIG = {"name": "probe"}\n' + TestNoToolPassesSilently.GOOD
        )
        return module

    @pytest.mark.parametrize("kind", ["folder", "broken-link"])
    def test_an_entry_that_is_not_a_file_is_passed_over(self, tmp_path, kind):
        module = self._plugin(tmp_path)
        if kind == "folder":
            (module / "helpers.py").mkdir()
        else:
            (module / "helpers.py").symlink_to(module / "missing.py")
        results = validate_plugin(tmp_path)
        assert not any("helpers.py" in r.message and not r.passed for r in results), [
            r.message for r in results if "helpers.py" in r.message
        ]
        assert any(
            r.check == "Files read" and "lobster/agents/dom/helpers.py" in r.message
            for r in results
        ), [r.message for r in results]

    @pytest.mark.parametrize(
        "where",
        [
            "lobster/agents/dom/stuck.py",
            "lobster/agents/dom/__init__.py",
            "pyproject.toml",
        ],
        ids=["module", "package-init", "pyproject"],
    )
    def test_a_fifo_never_hangs_the_cli(self, tmp_path, where):
        self._plugin(tmp_path)
        os.mkfifo(tmp_path / where)
        code = (
            "from lobster.cli_internal.commands.light.validate_commands "
            "import validate_app; validate_app()"
        )
        try:
            done = (
                subprocess.run(  # nosec B603 # this interpreter, an argv list, no shell
                    [sys.executable, "-B", "-c", code, str(tmp_path)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            )
        except subprocess.TimeoutExpired:
            pytest.fail(f"the validator CLI blocked on a FIFO named {where}")
        assert "Traceback" not in done.stderr, done.stderr
        assert any(
            "[Files read]" in line and where in line
            for line in done.stdout.splitlines()
        ), done.stdout


class TestFactoryAndImportsAsTheRegistryFindsThem:
    """Check 4 judges the factory each entry point's AGENT_CONFIG names, not the
    first function that shares a parameter name; check 7 allows imports between
    the package's own domains and reads flat modules too."""

    DOMAIN = "lobster/agents/epigenomics"

    @staticmethod
    def _pkg(tmp_path):
        return scaffold_agent(
            name="epigenomics_expert",
            display_name="Epigenomics Expert",
            description="Epigenomics analysis",
            tier="free",
            output_dir=tmp_path,
        )

    @staticmethod
    def _check(pkg, name):
        return [r for r in validate_plugin(pkg) if r.check == name]

    def _agent(self, pkg):
        return pkg / self.DOMAIN / "epigenomics_expert.py"

    def _put_above_factory(self, pkg, text):
        agent = self._agent(pkg)
        source = agent.read_text()
        at = source.index("def epigenomics_expert(")
        agent.write_text(source[:at] + text + "\n\n" + source[at:])

    def _drop_param(self, pkg, module):
        source = module.read_text()
        assert "    workspace_path: Optional[Path] = None,\n" in source
        module.write_text(
            source.replace("    workspace_path: Optional[Path] = None,\n", "", 1)
        )

    def test_a_helper_above_the_factory_is_not_judged_as_the_factory(self, tmp_path):
        pkg = self._pkg(tmp_path)
        self._put_above_factory(
            pkg, "def _resolve_root(data_manager, workspace_path=None):\n    return 1"
        )
        results = self._check(pkg, "Factory signature")
        assert results and all(r.passed for r in results), [r.message for r in results]
        assert any("epigenomics_expert()" in r.message for r in results)

    def test_the_named_factory_missing_a_param_fails_by_its_name(self, tmp_path):
        pkg = self._pkg(tmp_path)
        self._put_above_factory(pkg, "def _helper(data_manager):\n    return 1")
        self._drop_param(pkg, self._agent(pkg))
        results = self._check(pkg, "Factory signature")
        assert any(
            not r.passed
            and "epigenomics_expert()" in r.message
            and "workspace_path" in r.message
            for r in results
        ), [r.message for r in results]

    def test_a_config_in_the_domain_package_names_a_factory_elsewhere(self, tmp_path):
        """AGENT_CONFIG in the domain's __init__.py, the factory in a module."""
        pkg = self._pkg(tmp_path)
        agent = self._agent(pkg)
        source = agent.read_text()
        start = source.index("AGENT_CONFIG = ")
        end = source.index("\n)\n", start) + 3
        (pkg / self.DOMAIN / "__init__.py").write_text(
            "from lobster.config.agent_registry import AgentRegistryConfig\n\n"
            + source[start:end]
        )
        agent.write_text(source[:start] + source[end:])
        pyproject = pkg / "pyproject.toml"
        pyproject.write_text(
            pyproject.read_text().replace(
                '"lobster.agents.epigenomics.epigenomics_expert:AGENT_CONFIG"',
                '"lobster.agents.epigenomics:AGENT_CONFIG"',
            )
        )
        self._drop_param(pkg, agent)
        results = self._check(pkg, "Factory signature")
        assert any(not r.passed and "workspace_path" in r.message for r in results), [
            r.message for r in results
        ]

    def test_a_config_imported_from_a_config_module_is_followed(self, tmp_path):
        """AGENT_CONFIG = X_CONFIG, imported from the domain's config module."""
        pkg = self._pkg(tmp_path)
        agent = self._agent(pkg)
        source = agent.read_text()
        start = source.index("AGENT_CONFIG = ")
        end = source.index("\n)\n", start) + 3
        (pkg / self.DOMAIN / "agent_configs.py").write_text(
            "from lobster.config.agent_registry import AgentRegistryConfig\n\n"
            + source[start:end].replace("AGENT_CONFIG = ", "EPI_CONFIG = ", 1)
        )
        agent.write_text(
            source[:start]
            + "from lobster.agents.epigenomics.agent_configs import EPI_CONFIG\n\n"
            + "AGENT_CONFIG = EPI_CONFIG\n"
            + source[end:]
        )
        self._drop_param(pkg, agent)
        results = self._check(pkg, "Factory signature")
        assert any(not r.passed and "workspace_path" in r.message for r in results), [
            r.message for r in results
        ]

    @pytest.mark.parametrize(
        "factory",
        [
            "lobster.agents.epigenomics.epigenomics_expert.no_such_factory",
            "lobster.agents.elsewhere.module.epigenomics_expert",
        ],
        ids=["not-defined-in-its-module", "module-not-in-the-package"],
    )
    def test_a_factory_the_reader_cannot_find_is_named(self, tmp_path, factory):
        pkg = self._pkg(tmp_path)
        agent = self._agent(pkg)
        agent.write_text(
            agent.read_text().replace(
                'factory_function="lobster.agents.epigenomics.epigenomics_expert.'
                'epigenomics_expert"',
                f'factory_function="{factory}"',
            )
        )
        results = self._check(pkg, "Factory signature")
        assert not any(r.passed and r.severity == "error" for r in results), [
            r.message for r in results
        ]
        assert any(factory in r.message for r in results), [r.message for r in results]

    @pytest.mark.parametrize(
        "change",
        ["entry-point-module-outside", "non-literal-factory", "alias-cycle"],
    )
    def test_a_config_the_reader_cannot_follow_is_named(self, tmp_path, change):
        pkg = self._pkg(tmp_path)
        agent = self._agent(pkg)
        source = agent.read_text()
        if change == "entry-point-module-outside":
            pyproject = pkg / "pyproject.toml"
            pyproject.write_text(
                pyproject.read_text().replace(
                    '"lobster.agents.epigenomics.epigenomics_expert:AGENT_CONFIG"',
                    '"lobster.agents.elsewhere.expert:AGENT_CONFIG"',
                )
            )
            expected = "lobster.agents.elsewhere.expert is not in this package"
        elif change == "non-literal-factory":
            agent.write_text(
                source.replace(
                    'factory_function="lobster.agents.epigenomics.epigenomics_expert.'
                    'epigenomics_expert"',
                    "factory_function=FACTORY",
                ).replace("AGENT_CONFIG = ", 'FACTORY = "x.y"\nAGENT_CONFIG = ', 1)
            )
            expected = "not a literal string"
        else:
            agent.write_text(
                source.replace("AGENT_CONFIG = ", "CONFIG = ", 1)
                + "\nCONFIG = AGENT_CONFIG\nAGENT_CONFIG = CONFIG\n"
            )
            expected = "too many aliases"
        results = self._check(pkg, "Factory signature")
        assert results and all(r.passed and r.severity == "warning" for r in results), [
            r.message for r in results
        ]
        assert any(expected in r.message for r in results), [r.message for r in results]

    def test_every_check_answers_for_a_package_without_entry_points(self, tmp_path):
        pkg = self._pkg(tmp_path)
        every = {r.check for r in validate_plugin(pkg)}
        pyproject = pkg / "pyproject.toml"
        pyproject.write_text(
            pyproject.read_text().replace(
                '[project.entry-points."lobster.agents"]',
                '[project.entry-points."lobster.unused"]',
            )
        )
        assert {r.check for r in validate_plugin(pkg)} >= every
        results = self._check(pkg, "Factory signature")
        assert results and all(r.passed and r.severity == "warning" for r in results), [
            r.message for r in results
        ]
        assert any("lobster.agents entry point" in r.message for r in results)

    def test_a_module_check_7_cannot_read_fails_by_name(self, tmp_path):
        pkg = self._pkg(tmp_path)
        broken = self._agent(pkg).parent / "broken.py"
        broken.write_bytes(b"# one\n# two\nx = '\xff'\n")
        results = self._check(pkg, "Import boundaries")
        named = [r for r in results if "broken.py" in r.message]
        assert len(named) == 1 and not named[0].passed, [r.message for r in results]
        assert "epigenomics/broken.py: cannot be read" in named[0].message

    def test_an_import_from_the_packages_own_other_domain_is_allowed(self, tmp_path):
        pkg = self._pkg(tmp_path)
        other = pkg / "lobster" / "agents" / "chromatin"
        other.mkdir()
        (other / "helpers.py").write_text("def peaks():\n    return []\n")
        self._put_above_factory(
            pkg, "from lobster.agents.chromatin.helpers import peaks"
        )
        results = self._check(pkg, "Import boundaries")
        assert results and all(r.passed for r in results), [r.message for r in results]

    def test_an_import_from_a_domain_outside_the_package_still_fails(self, tmp_path):
        pkg = self._pkg(tmp_path)
        self._put_above_factory(
            pkg, "from lobster.agents.transcriptomics.shared_tools import x"
        )
        results = self._check(pkg, "Import boundaries")
        assert any(
            not r.passed and "lobster.agents.transcriptomics.shared_tools" in r.message
            for r in results
        ), [r.message for r in results]

    def test_a_flat_module_is_read_for_imports(self, tmp_path):
        pkg = self._pkg(tmp_path)
        (pkg / "lobster" / "agents" / "flat_helper.py").write_text(
            "from lobster.agents.transcriptomics.shared_tools import x\n"
        )
        results = self._check(pkg, "Import boundaries")
        assert any(not r.passed and "flat_helper.py" in r.message for r in results), [
            r.message for r in results
        ]


class TestTheSkillScriptIsTheCommand:
    """The lobster-dev skill's scripts/validate_plugin.py runs the installed
    engine's validate-plugin, so its checks cannot drift from the command's."""

    SCRIPT = (
        Path(validators.__file__).parents[1]
        / "skills"
        / "lobster-dev"
        / "scripts"
        / "validate_plugin.py"
    )

    @staticmethod
    def _run(argv):
        # Both children import the checkout under test, whatever lobster-ai is
        # installed: the script's own folder comes first on its sys.path.
        root = str(Path(validators.__file__).parents[2])
        path = os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p)
        return subprocess.run(  # nosec B603 # this interpreter, an argv list, no shell
            [sys.executable, "-B", *argv],
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "PYTHONPATH": path},
        )

    def _main_when_import_fails(self, monkeypatch, capsys, missing, installed):
        import importlib.metadata
        import importlib.util

        command = "lobster.cli_internal.commands.light.validate_commands"

        class Fails:
            @staticmethod
            def find_spec(name, path=None, target=None):
                if name == command:
                    raise ModuleNotFoundError(
                        f"No module named {missing!r}", name=missing
                    )
                return None

        def distribution(name):
            if name == "lobster-ai" and not installed:
                raise importlib.metadata.PackageNotFoundError(name)
            return None

        monkeypatch.delitem(sys.modules, command, raising=False)
        monkeypatch.setattr(sys, "meta_path", [Fails, *sys.meta_path])
        monkeypatch.setattr(importlib.metadata, "distribution", distribution)
        spec = importlib.util.spec_from_file_location("skill_script", self.SCRIPT)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        code = script.main()
        return code, capsys.readouterr().err

    def test_a_broken_dependency_is_not_called_lobster_ai_missing(
        self, monkeypatch, capsys
    ):
        code, err = self._main_when_import_fails(
            monkeypatch, capsys, "a_broken_dependency", installed=True
        )
        assert code == 2
        assert "not installed" not in err, err
        assert "a_broken_dependency" in err, err

    def test_without_lobster_ai_the_script_says_so(self, monkeypatch, capsys):
        code, err = self._main_when_import_fails(
            monkeypatch, capsys, "lobster", installed=False
        )
        assert code == 2
        assert "lobster-ai is not installed in this Python" in err, err

    def test_a_figure_contract_defect_fails_the_script_as_it_fails_the_command(
        self, tmp_path
    ):
        pkg = scaffold_agent(
            name="epigenomics_expert",
            display_name="Epigenomics Expert",
            description="Epigenomics analysis",
            tier="free",
            output_dir=tmp_path,
        )
        tests = pkg / "tests" / "test_contract.py"
        tests.write_text(
            tests.read_text().replace(
                "class TestEpigenomicsExpertFigureContract(ToolContractTestMixin):",
                "class TestEpigenomicsExpertFigureContract:",
            )
        )
        command = self._run(
            [
                "-c",
                "from lobster.cli_internal.commands.light.validate_commands "
                "import validate_app; validate_app()",
                str(pkg),
            ]
        )
        script = self._run([str(self.SCRIPT), str(pkg)])
        assert command.returncode == 1, command.stdout + command.stderr
        assert script.returncode == command.returncode, script.stdout + script.stderr
        assert script.stdout == command.stdout


class TestDecoratedFactoriesAndImportForms:
    """Check 4 names a decorated factory whose decorator the reader cannot see
    through; check 7 reads imports from the AST, in every form, and never from
    a string or a comment."""

    _pkg = staticmethod(TestFactoryAndImportsAsTheRegistryFindsThem._pkg)
    _check = staticmethod(TestFactoryAndImportsAsTheRegistryFindsThem._check)
    _agent = TestFactoryAndImportsAsTheRegistryFindsThem._agent
    _put_above_factory = TestFactoryAndImportsAsTheRegistryFindsThem._put_above_factory
    DOMAIN = TestFactoryAndImportsAsTheRegistryFindsThem.DOMAIN

    def _decorate(self, pkg, decorator):
        agent = self._agent(pkg)
        source = agent.read_text()
        at = source.index("def epigenomics_expert(")
        agent.write_text(source[:at] + decorator + "\n" + source[at:])

    def test_a_factory_under_an_unseen_decorator_is_named(self, tmp_path):
        pkg = self._pkg(tmp_path)
        self._put_above_factory(pkg, "from somewhere import register")
        self._decorate(pkg, "@register")
        results = self._check(pkg, "Factory signature")
        assert results and all(r.passed for r in results), [r.message for r in results]
        assert any(
            r.severity == "warning" and "epigenomics_expert()" in r.message
            for r in results
        ), [r.message for r in results]

    def test_a_factory_under_a_wraps_decorator_of_its_module_is_checked(self, tmp_path):
        pkg = self._pkg(tmp_path)
        self._put_above_factory(
            pkg,
            "import functools\n\n\ndef logged(f):\n"
            "    @functools.wraps(f)\n"
            "    def inner(*a, **k):\n        return f(*a, **k)\n\n"
            "    return inner",
        )
        self._decorate(pkg, "@logged")
        results = self._check(pkg, "Factory signature")
        assert results and all(r.passed and r.severity == "error" for r in results), [
            r.message for r in results
        ]

    def test_a_decorated_factory_missing_a_param_still_fails(self, tmp_path):
        pkg = self._pkg(tmp_path)
        self._put_above_factory(pkg, "from somewhere import register")
        self._decorate(pkg, "@register")
        TestFactoryAndImportsAsTheRegistryFindsThem._drop_param(
            None, pkg, self._agent(pkg)
        )
        results = self._check(pkg, "Factory signature")
        assert any(not r.passed and "workspace_path" in r.message for r in results)

    @pytest.mark.parametrize(
        "line",
        [
            "import lobster.agents.transcriptomics.shared_tools",
            "from lobster.agents.transcriptomics import shared_tools",
            "from lobster.agents import transcriptomics",
            "from ..transcriptomics.shared_tools import x",
            "def _late():\n    from lobster.agents.transcriptomics.shared_tools import x",
        ],
        ids=["import", "from-domain", "from-agents", "relative", "in-a-function"],
    )
    def test_every_import_form_of_another_packages_domain_fails(self, tmp_path, line):
        pkg = self._pkg(tmp_path)
        self._put_above_factory(pkg, line)
        results = self._check(pkg, "Import boundaries")
        assert any(
            not r.passed and "lobster.agents.transcriptomics" in r.message
            for r in results
        ), [r.message for r in results]

    @pytest.mark.parametrize(
        "line",
        [
            'NOTE = "from lobster.agents.transcriptomics.shared_tools import x"',
            "# from lobster.agents.transcriptomics.shared_tools import x",
            "from lobster.agents.state import SingleCellExpertState",
            "from lobster.agents.epigenomics.state import EpigenomicsExpertState",
        ],
        ids=["string", "comment", "core-module", "own-domain"],
    )
    def test_text_core_modules_and_own_domains_pass(self, tmp_path, line):
        pkg = self._pkg(tmp_path)
        self._put_above_factory(pkg, line)
        results = self._check(pkg, "Import boundaries")
        assert results and all(r.passed for r in results), [r.message for r in results]


class TestAConfigModuleIsLight:
    """Check 3: a config module that a ``lobster.agents`` entry point names,
    apart from the agent module, imports only the standard library, typing and
    ``lobster.config.agent_registry``, also through the packages Python imports
    first and the package's own modules it imports. An agent module keeps the
    AGENT_CONFIG position rule."""

    CONFIG = (
        "from lobster.config.agent_registry import AgentRegistryConfig\n\n"
        "AGENT_CONFIG = AgentRegistryConfig(\n"
        '    name="probe",\n'
        '    display_name="Probe",\n'
        '    description="p",\n'
        '    factory_function="lobster.agents.dom.agent.probe",\n'
        ")\n"
    )
    AGENT = (
        "from lobster.agents.dom.probe_config import AGENT_CONFIG\n\n"
        "from langgraph.prebuilt import create_react_agent\n\n\n"
        "def probe(data_manager, callback_handler=None, agent_name='probe',\n"
        "          delegation_tools=None, workspace_path=None):\n"
        "    return create_react_agent\n"
    )

    def _pkg(self, tmp_path, config, init="", extra=None, target="dom.probe_config"):
        dom = tmp_path / "lobster" / "agents" / "dom"
        dom.mkdir(parents=True)
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "p"\n'
            '[project.entry-points."lobster.agents"]\n'
            f'probe = "lobster.agents.{target}:AGENT_CONFIG"\n'
        )
        (dom / "probe_config.py").write_text(config)
        (dom / "agent.py").write_text(self.AGENT)
        if init:
            (dom / "__init__.py").write_text(init)
        for name, text in (extra or {}).items():
            (dom / name).write_text(text)
        return validators._check_agent_config_position(tmp_path)

    @staticmethod
    def _about(results, text):
        return [r for r in results if text in r.message]

    def test_a_config_module_that_imports_only_the_registry_passes(self, tmp_path):
        results = self._pkg(
            tmp_path, "import os\nfrom typing import Any\n" + self.CONFIG
        )
        found = self._about(results, "probe_config.py")
        assert found and all(r.passed and r.severity == "error" for r in found), [
            r.message for r in results
        ]

    @pytest.mark.parametrize(
        "heavy",
        [
            "import numpy\n",
            "from langgraph.prebuilt import create_react_agent\n",
            "from lobster.core.runtime.data_manager import DataManagerV2\n",
        ],
        ids=["numpy", "langgraph", "lobster-core"],
    )
    def test_a_config_module_with_a_heavy_import_fails(self, tmp_path, heavy):
        results = self._pkg(tmp_path, self.CONFIG + heavy)
        assert any(not r.passed and "probe_config.py" in r.message for r in results), [
            r.message for r in results
        ]

    def test_a_heavy_import_in_the_domain_package_fails(self, tmp_path):
        results = self._pkg(
            tmp_path,
            self.CONFIG,
            init="from langgraph.prebuilt.chat_agent_executor import AgentState\n",
        )
        assert any(not r.passed and "dom/__init__.py" in r.message for r in results), [
            r.message for r in results
        ]

    def test_a_heavy_module_of_the_package_it_imports_fails(self, tmp_path):
        results = self._pkg(
            tmp_path,
            "from lobster.agents.dom.base import NAME\n" + self.CONFIG,
            extra={"base.py": "import pandas\nNAME = 'probe'\n"},
        )
        assert any(not r.passed and "dom/base.py" in r.message for r in results), [
            r.message for r in results
        ]

    def test_a_light_module_of_the_package_it_imports_passes(self, tmp_path):
        results = self._pkg(
            tmp_path,
            "from .base import NAME\n" + self.CONFIG,
            extra={"base.py": "NAME = 'probe'\n"},
        )
        assert all(r.passed for r in results), [r.message for r in results]

    def test_imports_that_do_not_run_on_load_pass(self, tmp_path):
        results = self._pkg(
            tmp_path,
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    import pandas\n\n"
            "def _later():\n    import numpy\n    return numpy\n\n" + self.CONFIG,
        )
        assert all(r.passed for r in results), [r.message for r in results]

    def test_an_agent_module_named_by_its_entry_point_keeps_the_position_rule(
        self, tmp_path
    ):
        results = self._pkg(tmp_path, self.CONFIG, target="dom.agent")
        assert not self._about(results, "config module"), [r.message for r in results]
        assert all(r.passed and r.severity == "error" for r in results), [
            r.message for r in results
        ]


class TestNoDefectPassesTheReader:
    """Forms that let a broken tool pass checks 5 and 6: an invalid literal on
    what a builder returns, an empty placeholder beside an unrelated doubt, a
    LangChain tool above a later import of another library's ``tool``, a tool
    module named like a test, and metadata assigned again in another function."""

    UTIL = TestNoFalseFailure.UTIL
    PING = TestNeverFailedOnAGuess.PING
    _write = staticmethod(TestWhatTheReaderCannotFollowIsNamed._write)
    _results = TestWhatTheReaderCannotFollowIsNamed._results
    _named_not_failed = staticmethod(
        TestWhatTheReaderCannotFollowIsNamed._named_not_failed
    )
    BUILDER = (
        "from langchain_core.tools import tool\n\n"
        "def _make():\n"
        "    @tool\n"
        "    def ping() -> str:\n"
        '        """p"""\n'
        '        return "x"\n\n'
        "    return ping\n\n"
        "def factory(data_manager):\n"
        "    ls = _make()\n"
        "    ls.metadata = {META}\n"
        "    return [ls]\n"
    )

    @staticmethod
    def _failed(results, name, text=""):
        return [
            r
            for r in results
            if not r.passed and f": {name}" in r.message and text in r.message
        ]

    def test_an_invalid_literal_on_a_builders_result_fails(self, tmp_path):
        results = self._results(
            tmp_path,
            self.BUILDER.replace(
                "{META}", '{"categories": ["ANALYSE"], "provenance": True}'
            ),
        )
        assert self._failed(results, "ls", "ANALYSE"), [r.message for r in results]

    def test_an_incomplete_literal_on_a_builders_result_fails(self, tmp_path):
        results = self._results(
            tmp_path, self.BUILDER.replace("{META}", '{"categories": ["UTILITY"]}')
        )
        assert self._failed(results, "ls", "'provenance' is missing"), [
            r.message for r in results
        ]

    def test_a_methods_result_of_the_builders_name_is_not_failed(self, tmp_path):
        results = self._results(
            tmp_path,
            self.BUILDER.replace("{META}", self.UTIL)
            + "\nclass Spec:\n    def _make(self):\n        return object()\n\n"
            "def describe():\n    spec = Spec()._make()\n"
            '    spec.metadata = {"categories": ["ANALYSE"], "provenance": True}\n',
        )
        assert not self._failed(results, "spec"), [r.message for r in results]

    def test_a_valid_literal_on_a_builders_result_passes(self, tmp_path):
        results = self._results(tmp_path, self.BUILDER.replace("{META}", self.UTIL))
        assert all(r.passed for r in results), [r.message for r in results]
        assert any("metadata complete for 1 tool" in r.message for r in results)

    @pytest.mark.parametrize("placeholder", ["{}", "None"])
    def test_an_empty_placeholder_fails_beside_an_unrelated_doubt(
        self, tmp_path, placeholder
    ):
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n"
            + self.PING
            + self.PING.replace("ping", "pong")
            + f"\nping.metadata = {placeholder}\n"
            + f"for t in (pong,):\n    t.metadata = {self.UTIL}\n",
        )
        assert self._failed(results, "ping"), [r.message for r in results]

    def test_a_langchain_tool_above_a_later_foreign_import_is_read(self, tmp_path):
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n"
            + self.PING
            + "\nfrom smolagents import tool\n",
        )
        assert self._failed(results, "ping", "no ping.metadata"), [
            r.message for r in results
        ]

    def test_a_foreign_tool_above_a_later_langchain_import_is_named(self, tmp_path):
        results = self._results(
            tmp_path,
            "from smolagents import tool\n"
            + self.PING
            + "\nfrom langchain_core.tools import tool\n",
        )
        self._named_not_failed(results, "ping")

    def test_a_tool_module_named_like_a_test_is_read(self, tmp_path):
        self._write(
            tmp_path,
            "from langchain_core.tools import tool\n\n@tool\n"
            'def test_normality(values: list) -> str:\n    """t"""\n    return "x"\n',
            name="test_normality.py",
        )
        results = _check_aquadif_metadata(tmp_path)
        assert self._failed(results, "test_normality", "no test_normality.metadata")

    @pytest.mark.parametrize(
        "later",
        [
            "def _later():\n    ping.metadata = build()\n",
            "def _later():\n    ping.metadata = {UTIL}\n",
            "def _later():\n    t = ping\n    t.metadata = build()\n",
        ],
        ids=["non-literal", "literal", "through-a-local-alias"],
    )
    def test_metadata_assigned_again_in_another_function_is_named(
        self, tmp_path, later
    ):
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n"
            + self.PING
            + f"\nping.metadata = {self.UTIL}\n\n"
            + later.replace("{UTIL}", self.UTIL),
        )
        self._named_not_failed(results, "ping")
        assert not any("metadata complete" in r.message for r in results)

    def test_an_invalid_literal_from_another_function_fails(self, tmp_path):
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n"
            + self.PING
            + "\ndef factory(dm):\n"
            '    ping.metadata = {"categories": ["ANALYSE"], "provenance": True}\n',
        )
        assert self._failed(results, "ping", "ANALYSE"), [r.message for r in results]

    def test_provenance_declared_from_another_function_is_checked(self, tmp_path):
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n"
            + self.PING
            + "\ndef factory(dm):\n"
            '    ping.metadata = {"categories": ["ANALYZE"], "provenance": True}\n',
        )
        self._named_not_failed(
            [r for r in results if r.check == "AQUADIF metadata"], "ping"
        )
        assert any(
            not r.passed
            and r.check == "Provenance calls"
            and ": ping" in r.message
            and "does not call log_tool_usage" in r.message
            for r in results
        ), [r.message for r in results]

    def test_metadata_set_through_a_module_alias_in_another_function_is_named(
        self, tmp_path
    ):
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n"
            + self.PING
            + "\nt = ping\n\n"
            + f"def _setup():\n    t.metadata = {self.UTIL}\n",
        )
        self._named_not_failed(results, "ping")

    def test_a_copy_of_a_builders_result_bound_twice_is_named(self, tmp_path):
        results = self._results(
            tmp_path,
            "from langchain_core.tools import tool\n\n"
            "def _make(dm):\n"
            "    @tool\n"
            "    def ping() -> str:\n"
            '        """p"""\n'
            '        return "x"\n\n'
            "    return ping\n\n"
            "def factory(dm):\n"
            "    ls = _make(dm)\n"
            "    ls = None\n"
            "    t = ls\n"
            f"    t.metadata = {self.UTIL}\n"
            "    return [t]\n",
        )
        self._named_not_failed(results, "ping")
        assert not any("metadata complete" in r.message for r in results)
