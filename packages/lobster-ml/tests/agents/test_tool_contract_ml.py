"""Complete the existing figure cases with the bound utility tools they did not cover."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_kit import (
    Skip,
    SkipReason,
    ToolCase,
    ToolContractTestMixin,
)

from .test_enrich_recorded import _EnrichmentHTTPContract
from .test_figure_contract import (
    COX,
    MOD,
    TestFeatureSelectionExpertFigureContract as _FeatureFigureContract,
    TestMachineLearningExpertFigureContract as _MLFigureContract,
    TestSurvivalAnalysisExpertFigureContract as _SurvivalFigureContract,
    _store,
    _store_with_cox,
)

FIGURE_CONTRACTS = {
    "machine_learning_expert": _MLFigureContract,
    "feature_selection_expert": _FeatureFigureContract,
    "survival_analysis_expert": _SurvivalFigureContract,
}


def _store_selected(dm, monkeypatch):
    _store(dm, monkeypatch)
    adata = dm.get_modality(MOD)
    adata.var["stability_selected"] = np.arange(adata.n_vars) % 2 == 0
    adata.var["feature_mean_importance"] = np.arange(adata.n_vars, dtype=float)


def _check_ready(reply, dm):
    adata = dm.get_modality(MOD)
    assert MOD in str(reply)
    assert f"{adata.n_obs} samples x {adata.n_vars} features" in str(reply)
    assert np.isfinite(adata.X).all()


def _check_export(reply, dm):
    adata = dm.get_modality(MOD)
    csv_path = dm.exports_dir / "ml_exports" / f"{MOD}_ml_data.csv"
    exported = pd.read_csv(csv_path, index_col=0)
    assert exported.index.tolist() == adata.obs_names.tolist()
    assert exported.columns.tolist() == adata.var_names.tolist()
    np.testing.assert_allclose(exported.values, adata.X)
    assert csv_path.name in str(reply)


def _check_empty_summary(reply, dm):
    assert dm.get_modality(MOD).shape == (80, 12)
    assert str(reply).startswith("No ML preprocessing steps have been performed yet.")


def _check_scvi_status(reply, dm):
    assert dm.get_modality(MOD).shape == (80, 12)
    installed = all(
        importlib.util.find_spec(name) is not None for name in ("torch", "scvi")
    )
    if not installed:
        assert "scVI dependencies not available" in str(reply)
        assert "Installation Instructions" in str(reply)
    else:
        assert "scVI is ready" in str(reply)


def _check_selected(reply, dm):
    adata = dm.get_modality(MOD)
    assert int(adata.var["stability_selected"].sum()) == 6
    assert "stability_selected" in str(reply)
    top = adata.var["feature_mean_importance"].idxmax()
    assert f"1. {top}: {adata.var.loc[top, 'feature_mean_importance']:.4f}" in str(
        reply
    )


def _check_survival_columns(reply, dm):
    adata = dm.get_modality(MOD)
    assert adata.obs["event"].isin([0, 1]).all()
    assert (adata.obs["time"] > 0).all()
    assert f"{adata.n_obs} samples x {adata.n_vars} features" in str(reply)
    assert "time:" in str(reply) and "event:" in str(reply)


def _check_hazard_ratios(reply, dm):
    coef = dm.get_modality(COX).var["cox_coefficient"]
    assert np.isfinite(coef).all()
    top = coef.abs().nlargest(3).index
    for feature in top:
        assert feature in str(reply)
        assert f"{np.exp(coef.loc[feature]):.2f}" in str(reply)


ADDITIONAL_CASES = {
    "machine_learning_expert": [
        ToolCase("check_ml_ready_modalities", {}, _store, _check_ready),
        ToolCase(
            "export_for_ml_framework",
            {"modality_name": MOD, "format": "csv", "include_labels": False},
            _store,
            _check_export,
        ),
        ToolCase("create_ml_analysis_summary", {}, _store, _check_empty_summary),
        ToolCase("check_scvi_availability", {}, _store, _check_scvi_status),
        ToolCase(
            "get_feature_selection_results",
            {"modality_name": MOD},
            _store_selected,
            _check_selected,
        ),
    ],
    "feature_selection_expert": [
        ToolCase(
            "get_feature_selection_results",
            {"modality_name": MOD},
            _store_selected,
            _check_selected,
        ),
    ],
    "survival_analysis_expert": [
        ToolCase(
            "check_survival_data",
            {"modality_name": MOD},
            _store,
            _check_survival_columns,
        ),
        ToolCase(
            "get_hazard_ratios",
            {"modality_name": COX, "top_n": 3},
            _store_with_cox,
            _check_hazard_ratios,
        ),
    ],
}


class _ExpertCoverage(ToolContractTestMixin):
    def __init__(self, agent):
        self.factory_name = agent
        self.agent_module = f"lobster.agents.machine_learning.{agent}"
        self.existing = FIGURE_CONTRACTS[agent]()
        self.tool_contract_skips = {}
        if agent == "machine_learning_expert":
            self.tool_contract_skips["train_scvi_embedding"] = Skip(
                SkipReason.OPTIONAL_DEPENDENCY,
                "Real scVI fitting needs the missing scvi/torch extras; probe the refusal.",
                dependency="scvi",
                setup=_store,
                args={"modality_name": MOD, "save_model": False},
            )

    def tool_cases(self):
        return self.existing.figure_tool_cases() + ADDITIONAL_CASES[self.factory_name]

    def recorded_response_cases(self):
        if self.factory_name == "survival_analysis_expert":
            return []
        return _EnrichmentHTTPContract().recorded_response_cases()


@pytest.mark.parametrize("agent", FIGURE_CONTRACTS)
def test_all_bound_tools_have_cases(agent, tmp_path, record_property):
    contract = _ExpertCoverage(agent)
    contract.test_tool_contract_coverage(tmp_path, record_property)
    with contract._context(tmp_path / "accounted_inventory") as ctx:
        bound = set(ctx.tools) - contract._core_tools(ctx)
    covered = {case.tool_name for case in contract.tool_cases()}
    covered.update(case.tool_name for case in contract.recorded_response_cases())
    accounted = covered | set(contract.tool_contract_skips)
    assert bound <= accounted
    contract._report(
        record_property,
        f"Accounted tool coverage for {agent}: {len(bound & accounted)} of {len(bound)}; "
        f"case-covered {len(bound & covered)}; named skips "
        f"{sorted(contract.tool_contract_skips) or 'none'}.",
    )


@pytest.mark.parametrize("agent", FIGURE_CONTRACTS)
def test_added_tool_cases_assert_on_data(agent, tmp_path):
    contract = _ExpertCoverage(agent)
    problems = []
    for i, case in enumerate(ADDITIONAL_CASES[agent]):
        with contract._context(tmp_path / f"case_{i}", case.setup) as ctx:
            problems += contract._run(ctx, case, f"utility_case_{i}", case.tool_name)
    contract._fail(problems, "Additional utility tool cases")
