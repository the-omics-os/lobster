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
