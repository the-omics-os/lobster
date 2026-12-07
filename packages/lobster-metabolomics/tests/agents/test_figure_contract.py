"""D8 figure contract for lobster-metabolomics (W8, step 5.5).

Every case is a valid invocation of a covered tool on a small synthetic
metabolomics matrix stored in the case's own DataManagerV2. The harness fails
when a tool stages, saves or writes a figure, or when the expected science
output is missing.

Network-bound tools (pathway enrichment against a live Enrichr-backed service) are skipped with
a reason and reported by the mixin.
"""

import re

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_mixins import FigureContractTestMixin, FigureToolCase

MODALITY = "metab"


def _store_metabolomics(dm, monkeypatch):
    """Load a 12 sample x 20 metabolite matrix with m/z, QC samples and groups."""
    rng = np.random.default_rng(0)
    x = rng.lognormal(mean=8.0, sigma=0.3, size=(12, 20))
    x[0, 3] = np.nan
    x[5, 7] = np.nan
    obs = pd.DataFrame(
        {
            "sample_type": ["QC"] * 4 + ["sample"] * 8,
            "group": ["a"] * 6 + ["b"] * 6,
            "batch": ["b1", "b2"] * 6,
        },
        index=[f"s{i}" for i in range(12)],
    )
    var = pd.DataFrame(
        {
            "mz": np.linspace(100.0, 500.0, 20),
            "rt": np.linspace(1.0, 12.0, 20),
            "lipid_class": ["PC"] * 10 + ["TG"] * 10,
            "name": [f"M{i}" for i in range(20)],
        },
        index=[f"M{i}" for i in range(20)],
    )
    dm.store_modality(MODALITY, ad.AnnData(X=x, obs=obs, var=var))


def _check(marker):
    """A success marker is present and no failure text appears in the reply."""

    def check(reply, dm):
        text = str(reply)
        low = text.lower()
        first = low.lstrip().splitlines()[0] if low.strip() else ""
        for bad in ("not found", "unavailable", "traceback", "failed to"):
            assert bad not in low, f"reply carries {bad!r}: {text[:400]}"
        # A failure reply leads with the failure; later text may say "are not available".
        assert not re.match(
            r"\s*(❌\s*)?(error|not available)", first
        ), f"reply is an error: {text[:400]}"
        assert marker.lower() in low, f"expected {marker!r}: {text[:400]}"

    return check


def _new_modality(suffix):
    def check(reply, dm):
        names = dm.list_modalities()
        assert any(
            suffix in n for n in names
        ), f"no modality matching {suffix!r}: {names}"

    return check


@pytest.mark.contract
class TestMetabolomicsExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.metabolomics.metabolomics_expert"
    factory_name = "metabolomics_expert"

    figure_contract_skips = {
        "run_pathway_enrichment": "needs a registered pathway_enrichment service",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "assess_metabolomics_quality",
                {"modality_name": MODALITY},
                _store_metabolomics,
                _check("Quality assessment complete"),
            ),
            FigureToolCase(
                "filter_metabolomics_features",
                {"modality_name": MODALITY},
                _store_metabolomics,
                _new_modality("filtered"),
            ),
            FigureToolCase(
                "handle_missing_values",
                {"modality_name": MODALITY},
                _store_metabolomics,
                _new_modality("imputed"),
            ),
            FigureToolCase(
                "normalize_metabolomics",
                {"modality_name": MODALITY},
                _store_metabolomics,
                _new_modality("normalized"),
            ),
            FigureToolCase(
                "correct_batch_effects",
                {"modality_name": MODALITY, "batch_key": "batch"},
                _store_metabolomics,
                _new_modality("batch"),
            ),
            FigureToolCase(
                "run_metabolomics_statistics",
                {"modality_name": MODALITY, "group_column": "group"},
                _store_metabolomics,
                _check("statistic"),
            ),
            FigureToolCase(
                "run_multivariate_analysis",
                {"modality_name": MODALITY},
                _store_metabolomics,
                _check("PCA Results"),
            ),
            FigureToolCase(
                "annotate_metabolites",
                {"modality_name": MODALITY},
                _store_metabolomics,
                _check("annotat"),
            ),
            FigureToolCase(
                "analyze_lipid_classes",
                {"modality_name": MODALITY},
                _store_metabolomics,
                _check("lipid"),
            ),
        ]
