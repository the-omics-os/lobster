"""Tests for plugin validation checks."""

import shutil
import textwrap
from pathlib import Path

import pytest

from lobster.scaffold import scaffold_agent
from lobster.scaffold.validators import (
    _check_aquadif_metadata,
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


class TestHollowProvenanceTransition:
    """`ir=None` was a documented bridge: validate-plugin warns before failing."""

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

    def test_only_ir_none_is_a_warning_not_a_failure(self, tmp_path):
        results = self._provenance_results(
            tmp_path, lambda src: src.replace("ir=ir,", "ir=None,")
        )
        assert results and all(r.passed for r in results)
        assert any(r.severity == "warning" and "ir=None" in r.message for r in results)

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
        results = validate_plugin(pkg)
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

    def test_one_tool_passing_ir_none_is_named(self, pkg):
        # A warning until ir=None becomes an error; never a silent pass.
        self._analyze_ir_none(pkg)
        results = validate_plugin(pkg)
        found = self._about(results, "Provenance calls", "analyze_epigenomics")
        assert found and all(r.severity == "warning" for r in found)
        assert "ir=None" in found[0].message
        warnings = [
            r
            for r in results
            if r.check == "Provenance calls" and r.severity == "warning"
        ]
        assert len(warnings) == 1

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

    def test_metadata_on_a_reused_name_built_elsewhere_is_checked(self, tmp_path):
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
        assert any(not r.passed and "ANALYSE" in r.message for r in found)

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
    """A module no check can read or parse is a failure that names it; the validator never crashes."""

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
            (
                "deep.py",
                lambda p: p.write_text("X = " + "+".join(["1"] * 200000) + "\n"),
            ),
            ("gone.py", lambda p: p.symlink_to(p.parent / "nowhere" / "gone.py")),
            ("weird.py", lambda p: (p.mkdir(), (p / "inner.txt").write_text("x"))),
        ],
        ids=["non-text-codec", "too-deep", "broken-symlink", "directory"],
    )
    def test_an_unreadable_module_is_a_failure(self, tmp_path, name, make):
        module = self._plugin(tmp_path)
        make(module / name)
        results = validate_plugin(tmp_path)
        assert any(not r.passed and name in r.message for r in results)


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
