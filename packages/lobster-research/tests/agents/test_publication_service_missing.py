"""The publication tools refuse with the load error when their service is absent,
never with a subscription message."""

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from research_agent_tools import agent_tools, call  # noqa: E402


class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "lobster.services.orchestration.publication_processing_service":
            raise ImportError("No module named 'openai'")
        return None


@pytest.fixture
def module_without_service(monkeypatch):
    import lobster.agents.research.research_agent as research

    for name in list(sys.modules):
        if name.startswith(
            "lobster.services.orchestration.publication_processing_service"
        ):
            monkeypatch.delitem(sys.modules, name)
    sys.meta_path.insert(0, _Block())
    monkeypatch.setattr(
        research.component_registry, "get_service", lambda name, required=False: None
    )
    importlib.reload(research)
    yield research
    sys.meta_path.pop(0)
    monkeypatch.undo()  # restore get_service before the reload reads it
    importlib.reload(research)


def test_load_error_is_kept(module_without_service):
    assert "ImportError" in module_without_service.PUBLICATION_PROCESSING_ERROR
    assert "openai" in module_without_service.PUBLICATION_PROCESSING_ERROR


@pytest.mark.parametrize(
    "tool,args",
    [
        ("process_publication_entry", {"entry_id": "pub_queue_1"}),
        ("process_publication_queue", {}),
    ],
)
def test_tools_refuse_with_the_load_error(module_without_service, tool, args):
    from lobster.core.runtime.data_manager import DataManagerV2


    import tempfile

    dm = DataManagerV2(workspace_path=Path(tempfile.mkdtemp()))
    with agent_tools(dm) as tools:
        text, status = call(tools[tool], **args)

    assert status == "error"
    assert "premium" not in text
    assert "publication_processing service did not load" in text
    assert "ImportError" in text


def test_later_tests_see_the_loaded_service():
    """Runs after the tests above: their teardown restores the loaded module."""
    import lobster.agents.research.research_agent as research

    assert research.HAS_PUBLICATION_PROCESSING
    assert research.PUBLICATION_PROCESSING_ERROR is None
