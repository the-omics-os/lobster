"""Tools that need an optional part stay bound and refuse when it is missing.

``lobster validate-plugin`` fails a plugin whose tool list depends on optional
imports: a tool that is silently left out cannot tell the model why.
"""

import sys
from pathlib import Path

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error

sys.path.insert(0, str(Path(__file__).parent))
from metadata_agent_tools import agent_tools, call  # noqa: E402

MODULE = "lobster.agents.metadata_assistant.metadata_assistant"
OPTIONAL = ("filter_samples_by", "standardize_tissue_term", "standardize_disease_term")


def _without_optional_parts(monkeypatch):
    for flag in (
        "MICROBIOME_FEATURES_AVAILABLE",
        "HAS_VECTOR_SEARCH",
        "HAS_ONTOLOGY_SERVICE",
    ):
        monkeypatch.setattr(f"{MODULE}.{flag}", False)


def test_the_optional_tools_are_bound_without_their_parts(monkeypatch, tmp_path):
    _without_optional_parts(monkeypatch)
    with agent_tools(DataManagerV2(workspace_path=tmp_path)) as tools:
        assert [name for name in OPTIONAL if name not in tools] == []


def test_filter_samples_by_refuses_with_an_install_hint(monkeypatch, tmp_path):
    _without_optional_parts(monkeypatch)
    dm = DataManagerV2(workspace_path=tmp_path)
    with agent_tools(dm) as tools:
        text, status = call(
            tools["filter_samples_by"],
            workspace_key="samples",
            filter_criteria="16S human fecal",
        )
    reply = parse_tool_error(text)
    assert status == "error" and reply.refused, text
    assert "lobster-metadata" in text
    assert dm.provenance.activities == []


def test_the_plugin_passes_the_optional_import_check():
    from lobster.scaffold.validators import _check_no_import_error_guard

    plugin = Path(__file__).resolve().parents[2]
    failed = [r.message for r in _check_no_import_error_guard(plugin) if not r.passed]
    assert failed == []
