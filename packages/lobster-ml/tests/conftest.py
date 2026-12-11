"""Seeded data and a tool runner for the lobster-ml tests.

``run_tool`` builds an agent with its real factory and a real ``DataManagerV2``,
puts the tool contract on its tools as the graph does, and calls one tool the way
the model does. Only the chat model is a double.
"""

import importlib
import os
from unittest.mock import MagicMock

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.core.runtime.data_manager import DataManagerV2


def make_class_adata(n=120, p=200, informative=5, seed=0, labels=("A", "B")):
    """Features g0..g{informative-1} shift by +1.5 in the second class."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = rng.normal(size=(n, p))
    x[:, :informative] += 1.5 * y[:, None]
    obs = pd.DataFrame(
        {"target": np.array(labels)[y]}, index=[f"s{i}" for i in range(n)]
    )
    return ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(p)]))


def make_survival_adata(n=120, p=6, seed=0, scales=None):
    """g0 raises the hazard (beta 1 per SD); ``scales`` multiplies the columns."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    t_event = rng.exponential(10 / np.exp(x[:, 0]))
    t_cens = rng.uniform(2, 30, n)
    obs = pd.DataFrame(
        {
            "time": np.minimum(t_event, t_cens),
            "event": (t_event <= t_cens).astype(int),
        },
        index=[f"s{i}" for i in range(n)],
    )
    if scales is not None:
        x = x * np.asarray(scales, dtype=float)
    return ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(p)]))


@pytest.fixture
def make_class():
    return make_class_adata


@pytest.fixture
def make_survival():
    return make_survival_adata


@pytest.fixture
def dm(tmp_path):
    return DataManagerV2(workspace_path=tmp_path)


@pytest.fixture
def agent_tools(monkeypatch):
    """``agent_tools(name, dm)`` -> the agent's tools by name, with the tool contract."""
    from lobster.config.llm_factory import LLMFactory
    from lobster.core.tool_contract.apply import apply_tool_contract
    from lobster.testing.contract_mixins import _extract_tools

    monkeypatch.setattr(
        LLMFactory, "create_llm", classmethod(lambda cls, *a, **k: MagicMock())
    )
    for name in [n for n in os.environ if n.startswith("LOBSTER_CODE_TOOL")]:
        monkeypatch.delenv(name)

    def build(agent, data_manager):
        module = importlib.import_module(f"lobster.agents.machine_learning.{agent}")
        graph = getattr(module, agent)(
            data_manager=data_manager,
            callback_handler=None,
            delegation_tools=[],
            workspace_path=data_manager.workspace_path,
        )
        return {t.name: apply_tool_contract(t) for t in _extract_tools(graph)}

    return build


@pytest.fixture
def run_tool(agent_tools):
    """``run_tool(agent, dm, tool, **args)`` -> ``(reply text, status)``."""
    from lobster.testing.contract_mixins import _invoke

    def run(agent, data_manager, tool, **args):
        tools = agent_tools(agent, data_manager)
        content, status = _invoke(tools[tool], args, f"call_{tool}")
        return str(content), status

    return run
