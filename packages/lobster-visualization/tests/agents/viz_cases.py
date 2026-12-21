"""Synthetic cells and a harness that runs the visualization tools as the graph does.

The tools are built by the real factory, wrapped with the graph's error
contract, and save through a real PlotManager into a local figure store. Each
drawn figure is kept so a test can count what was drawn.
"""

from pathlib import Path
from typing import Dict, List

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from lobster.core.figures.store import LocalFigureStore
from lobster.core.plot_manager import PlotManager
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.testing.provenance_replay import RecordingDataManager, factory_tools

MODULE = "lobster.agents.visualization_expert"


def make_cells(n_cells=300, n_genes=1200, seed=0, cluster_key="leiden_res0_5"):
    """Counts in ``raw``, log1p in ``X``, a cluster key that is not ``leiden``."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(2, size=(n_cells, n_genes)).astype(np.float32)
    totals = counts.sum(axis=1)
    detected = (counts > 0).sum(axis=1)
    mito = rng.uniform(0, 10, n_cells)
    obs = pd.DataFrame(
        {
            cluster_key: pd.Categorical([str(i % 4) for i in range(n_cells)]),
            "sample": pd.Categorical([f"s{i % 3}" for i in range(n_cells)]),
            "fine": pd.Categorical([f"c{i % 20}" for i in range(n_cells)]),
            "tiny": pd.Categorical(["a"] * (n_cells - 10) + ["b"] * 10),
            # a continuous measure that takes few distinct values
            "pct_mito_rounded": np.round(mito).astype(float),
            "n_counts": totals,
            "n_genes": detected,
            "gene_detection_rate": detected / n_genes * 100,
            "log10_counts": np.log10(totals + 1),
            "log10_genes": np.log10(detected + 1),
            "percent_mito": mito,
            "percent_ribo": rng.uniform(0, 20, n_cells),
            "percent_hb": np.zeros(n_cells),
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    adata = ad.AnnData(
        X=counts.copy(),
        obs=obs,
        var=pd.DataFrame(index=[f"gene_{i}" for i in range(n_genes)]),
    )
    adata.raw = adata.copy()
    adata.X = np.log1p(counts)
    adata.obsm["X_pca"] = rng.normal(size=(n_cells, 10))
    adata.obsm["X_umap"] = rng.normal(size=(n_cells, 2))
    adata.obsm["X_tsne"] = rng.normal(size=(n_cells, 2))
    ratios = np.sort(rng.uniform(0.01, 0.2, 10))[::-1]
    adata.uns["pca"] = {"variance_ratio": ratios, "variance": ratios * 5}
    return adata


def make_samples():
    """Proteomics-shaped: 12 samples x 50 proteins, a condition column, a DE table."""
    rng = np.random.default_rng(1)
    adata = ad.AnnData(
        X=rng.normal(20, 2, size=(12, 50)),
        obs=pd.DataFrame(
            {"condition": pd.Categorical(["ctrl"] * 6 + ["treated"] * 6)},
            index=[f"S{i}" for i in range(12)],
        ),
        var=pd.DataFrame(index=[f"P{i:05d}" for i in range(50)]),
    )
    adata.uns["differential_expression"] = {
        "results": [{"protein": f"P{i:05d}", "log2fc": 0.1 * i} for i in range(50)]
    }
    return adata


class Harness:
    """The tools, the data manager, the figure store and every figure drawn."""

    def __init__(self, modalities: Dict[str, ad.AnnData], workspace: Path):
        self.dm = RecordingDataManager(modalities, workspace_path=workspace)
        self.store = LocalFigureStore(workspace, session_id="lane-v")
        manager = PlotManager(workspace)
        manager.configure_figure_lifecycle(
            store_provider=lambda: self.store, session_id_provider=lambda: "lane-v"
        )
        self.dm.plot_manager = manager
        self.dm.figure_store = self.store
        self.figures: List[go.Figure] = []
        real = manager.add_plot

        def keep(**kwargs):
            self.figures.append(kwargs["plot"])
            return real(**kwargs)

        manager.add_plot = keep
        from lobster.agents.visualization_expert import visualization_expert

        tools = factory_tools(visualization_expert, MODULE, self.dm)
        self.tools = {name: apply_tool_contract(tool) for name, tool in tools.items()}

    def call(self, name, **args):
        """Invoke a tool with a full tool call; returns the ToolMessage."""
        return self.tools[name].invoke(
            {"type": "tool_call", "name": name, "id": f"lane-v-{name}", "args": args}
        )


def refused(message) -> bool:
    return message.status == "error" and message.content.startswith("Tool error (refused)")


def kv(text: str, key: str) -> str:
    """Value of the first ``key=value`` field in ``text``."""
    for line in text.splitlines():
        for part in line.split():
            if part.startswith(f"{key}="):
                return part.split("=", 1)[1]
    raise AssertionError(f"no {key}= in reply:\n{text}")


def n_points(fig: go.Figure) -> int:
    return sum(len(t.x) for t in fig.data if getattr(t, "x", None) is not None)
