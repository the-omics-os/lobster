"""The metabolomics expert offers no pathway enrichment tool: it never ran,
and its reply text is gone with it."""

from unittest.mock import MagicMock

from lobster.agents.metabolomics.shared_tools import create_shared_tools


def test_the_expert_offers_no_pathway_tool():
    tools = create_shared_tools(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock()
    )
    names = [t.name for t in tools]

    assert "run_pathway_enrichment" not in names
    assert names[0] == "import_metabolomics_data"
    assert len(names) == 10
