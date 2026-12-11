"""Package test configuration for lobster-proteomics.

Adds repo root to sys.path so shared test fixtures (tests.mock_data)
are importable when running from the repo root with importlib mode.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

# __file__ = .../lobster/packages/lobster-proteomics/tests/conftest.py
# parents[3] = .../lobster/ (repo root)
_repo_root = str(Path(__file__).resolve().parents[3])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)


@pytest.fixture(params=[False, True], ids=["infer_string_off", "infer_string_on"])
def pandas_infer_string(request):
    """Run a test under both pandas string-inference regimes.

    The suite otherwise pins ``pd.options.future.infer_string = False`` so the
    default string fixtures produce ``object`` dtype — which is exactly why the
    ``StringDtype`` / pandas-3 ``str`` corruption paths never got exercised.
    A test that must see both regimes requests this fixture: it runs once with
    the option off (``object``) and once on (``string``/``str``), restoring the
    previous value on teardown so no other test is affected.
    """
    previous = pd.options.future.infer_string
    pd.options.future.infer_string = request.param
    try:
        yield request.param
    finally:
        pd.options.future.infer_string = previous


_AGENT_FACTORIES = {
    "proteomics": ("lobster.agents.proteomics.proteomics_expert", "proteomics_expert"),
    "de": ("lobster.agents.proteomics.de_analysis_expert", "de_analysis_expert"),
    "biomarker": (
        "lobster.agents.proteomics.biomarker_discovery_expert",
        "biomarker_discovery_expert",
    ),
    "peptide": ("lobster.agents.proteomics.peptide_expert", "peptide_expert"),
}


@pytest.fixture
def agent_tools(tmp_path, monkeypatch):
    """Build a proteomics agent on a fresh DataManagerV2 and call its tools as
    tool calls, wrapped in the tool contract the graph applies.

    ``dm, call = agent_tools("peptide", setup)``; ``setup(dm)`` runs before the
    build; ``call(tool, **args)`` returns ``(text, status)``.
    """
    import importlib
    from unittest.mock import MagicMock

    from lobster.config.llm_factory import LLMFactory
    from lobster.core.runtime.data_manager import DataManagerV2
    from lobster.core.tool_contract.apply import apply_tool_contract
    from lobster.testing.contract_mixins import _extract_tools, _invoke

    def build(agent, setup=None):
        module_path, name = _AGENT_FACTORIES[agent]
        module = importlib.import_module(module_path)
        # Where every path to a model ends, as the kit patches it.
        monkeypatch.setattr(LLMFactory, "create_llm", MagicMock(return_value=MagicMock()))
        # The factories build through build_expert, which makes the model.
        from lobster.agents import expert_builder

        assert hasattr(expert_builder, "create_llm")
        monkeypatch.setattr(expert_builder, "create_llm", lambda *a, **k: MagicMock())
        dm = DataManagerV2(workspace_path=tmp_path / f"{agent}_workspace")
        if setup is not None:
            setup(dm)
        graph = getattr(module, name)(
            data_manager=dm,
            callback_handler=MagicMock(),
            agent_name=name,
            delegation_tools=[],
            workspace_path=dm.workspace_path,
        )
        tools = {t.name: apply_tool_contract(t) for t in _extract_tools(graph)}

        def call(tool_name, **args):
            content, status = _invoke(tools[tool_name], args, f"call_{tool_name}")
            return str(content), status

        return dm, call

    return build
