"""Executed tool contract for lobster-metabolomics (contract kit).

Every case is a valid call of a bound tool on a small synthetic study table
(log2 scale, 20 metabolites, 4 QC rows without a group, 2 groups, 2 batches)
stored in the case's own DataManagerV2. Each case asserts on the data the tool
wrote, not only on its reply.
"""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
import pytest

from lobster.testing import (
    ChainCase,
    ChainStep,
    ParamEffectCase,
    Skip,
    SkipReason,
    ToolCase,
    ToolContractTestMixin,
    stores,
)

MODALITY = "metab"
BATCH_ARGS = {"modality_name": MODALITY, "batch_key": "batch"}
_SCANPY_MISSING = importlib.util.find_spec("scanpy") is None


STATISTICS_WRITES = (
    "var:p_value",
    "var:fdr",
    "var:test_statistic",
    "var:significant",
    "var:log2_fold_change",
    "var:mean_group",
    "var:mean_reference",
)


def _study():
    rng = np.random.default_rng(0)
    x = np.log2(rng.lognormal(mean=8.0, sigma=0.3, size=(12, 20)))
    x[0, 3] = np.nan
    x[5, 7] = np.nan
    x[4:8, 0] += 2.0  # metabolite M0 is 4-fold higher in group a
    obs = pd.DataFrame(
        {
            "sample_type": ["QC"] * 4 + ["sample"] * 8,
            "group": [None] * 4 + ["a"] * 4 + ["b"] * 4,
            "batch": ["b1", "b2"] * 6,
        },
        index=[f"s{i}" for i in range(12)],
    )
    var = pd.DataFrame(
        {
            "mz": np.linspace(100.0, 500.0, 20),
            "rt": np.linspace(1.0, 12.0, 20),
            "name": [f"M{i}" for i in range(20)],
        },
        index=[f"M{i}" for i in range(20)],
    )
    return ad.AnnData(X=x, obs=obs, var=var)


def _stored(dm, mp):
    stores(MODALITY, _study())(dm, mp)


def _qc_rsd(reply, dm):
    """Quality assessment measures reproducibility on the QC rows."""
    (out,) = [m for m in dm.list_modalities() if m.endswith("_quality_assessed")]
    var = dm.get_modality(out).var
    assert var["qc_rsd"].notna().all(), "qc_rsd missing"
    assert (var["qc_rsd"] < 30).all(), "QC rows of this table are tight"


def _filtered(reply, dm):
    """The prevalence filter removed exactly the two features with a gap."""
    (out,) = [m for m in dm.list_modalities() if m.endswith("_filtered")]
    kept = dm.get_modality(out)
    assert kept.n_vars == 18 and kept.n_obs == 12
    assert "M3" not in kept.var_names and "M7" not in kept.var_names


def _n_vars(dm, reply=None):
    (out,) = [m for m in dm.list_modalities() if m.endswith("_filtered")]
    return dm.get_modality(out).n_vars


def _imputed(reply, dm):
    (out,) = [m for m in dm.list_modalities() if m.endswith("_imputed")]
    done = dm.get_modality(out)
    assert np.isfinite(done.X).all()
    assert "pre_imputation" in done.layers
    assert np.isnan(done.layers["pre_imputation"]).sum() == 2


def _normalized(reply, dm):
    (out,) = [m for m in dm.list_modalities() if m.endswith("_normalized")]
    done = dm.get_modality(out)
    assert done.uns["log_transformed"] is False
    assert "norm_factor" in done.obs
    # the group difference of M0 survives (a is 4-fold higher before scaling)
    x = done.X[:, 0]
    assert x[8:].mean() - x[4:8].mean() < -1.5


def _batch_corrected(reply, dm):
    (out,) = [m for m in dm.list_modalities() if m.endswith("_batch_corrected")]
    done = dm.get_modality(out)
    assert "pre_batch_correction" in done.layers
    assert not np.allclose(done.X, done.layers["pre_batch_correction"])


def _statistics(reply, dm):
    (out,) = [m for m in dm.list_modalities() if m.endswith("_statistics")]
    var = dm.get_modality(out).var
    assert var["p_value"].notna().all() and var["fdr"].notna().all()
    assert abs(var["log2_fold_change"]["M0"] + 2.0) < 0.6


def _pca(reply, dm):
    (out,) = [m for m in dm.list_modalities() if m.endswith("_pca")]
    done = dm.get_modality(out)
    assert done.obsm["X_pca"].shape == (12, 2)
    assert done.varm["PCs"].shape == (20, 2)


def _annotated(reply, dm):
    (out,) = [m for m in dm.list_modalities() if m.endswith("_annotated")]
    var = dm.get_modality(out).var
    assert "annotation_name" in var and "annotation_evidence" in var
    assert set(var["annotation_evidence"]) <= {"", "accurate_mass"}


def _lipid_classes(reply, dm):
    (out,) = [m for m in dm.list_modalities() if m.endswith("_lipid_classified")]
    var = dm.get_modality(out).var
    assert set(var["lipid_class"]) <= {"unclassified", "not_a_lipid"} | {
        "fatty_acid",
        "glycerolipid",
        "lysophospholipid",
        "phospholipid",
        "sphingolipid",
        "sterol",
    }
    assert (var["lipid_class"] == "unclassified").sum() == int(
        (var.get("annotation_class", pd.Series("", index=var.index)) == "").sum()
    )


@pytest.mark.contract
class TestMetabolomicsExpertContract(ToolContractTestMixin):
    agent_module = "lobster.agents.metabolomics.metabolomics_expert"
    factory_name = "metabolomics_expert"

    # ComBat needs scanpy, which this package does not install: without it the
    # tool must refuse and name scanpy (the kit checks the reply).
    tool_contract_skips = (
        {
            "correct_batch_effects": Skip(
                SkipReason.OPTIONAL_DEPENDENCY,
                "ComBat needs scanpy.",
                dependency="scanpy",
                args=BATCH_ARGS,
                setup=_stored,
            )
        }
        if _SCANPY_MISSING
        else {}
    )

    expected_tools = {
        "import_metabolomics_data",
        "assess_metabolomics_quality",
        "filter_metabolomics_features",
        "handle_missing_values",
        "normalize_metabolomics",
        "correct_batch_effects",
        "run_metabolomics_statistics",
        "run_multivariate_analysis",
        "annotate_metabolites",
        "analyze_lipid_classes",
    }

    def tool_cases(self):
        batch = (
            []
            if _SCANPY_MISSING
            else [
                ToolCase("correct_batch_effects", BATCH_ARGS, _stored, _batch_corrected)
            ]
        )
        return batch + [
            ToolCase(
                "import_metabolomics_data",
                {"file_path": "study.csv"},
                _write_table,
                _imported,
            ),
            ToolCase(
                "assess_metabolomics_quality",
                {"modality_name": MODALITY},
                _stored,
                _qc_rsd,
            ),
            ToolCase(
                "filter_metabolomics_features",
                {"modality_name": MODALITY, "min_prevalence": 1.0},
                _stored,
                _filtered,
            ),
            ToolCase(
                "handle_missing_values",
                {"modality_name": MODALITY},
                _stored,
                _imputed,
            ),
            ToolCase(
                "normalize_metabolomics",
                # the table is already on a log2 scale
                {"modality_name": MODALITY, "log_transform": False},
                _stored,
                _normalized,
            ),
            ToolCase(
                "run_metabolomics_statistics",
                {"modality_name": MODALITY, "group_column": "group"},
                _stored,
                _statistics,
                writes=STATISTICS_WRITES,
            ),
            ToolCase(
                "run_multivariate_analysis",
                {"modality_name": MODALITY},
                _stored,
                _pca,
                writes=("obsm:X_pca", "varm:PCs", "uns:pca_variance_ratio"),
            ),
            ToolCase(
                "annotate_metabolites",
                {"modality_name": MODALITY},
                _stored,
                _annotated,
                writes=(
                    "var:annotation_name",
                    "var:annotation_hmdb",
                    "var:annotation_kegg",
                    "var:annotation_class",
                    "var:annotation_msi_level",
                    "var:annotation_ppm_error",
                    "var:annotation_adduct",
                    "var:annotation_evidence",
                    "var:annotation_candidates",
                ),
            ),
            ToolCase(
                "analyze_lipid_classes",
                {"modality_name": MODALITY},
                _stored,
                _lipid_classes,
                writes=("var:lipid_class",),
            ),
        ]

    def chain_cases(self):
        return [
            ChainCase(
                "import to statistics",
                _chain_import,
                [
                    ChainStep(
                        "import_metabolomics_data",
                        {
                            "file_path": "study.csv",
                            "sample_metadata_path": "sheet.csv",
                        },
                    ),
                    ChainStep(
                        "assess_metabolomics_quality", {"modality_name": "study"}
                    ),
                    ChainStep(
                        "filter_metabolomics_features",
                        {"modality_name": "study_quality_assessed"},
                    ),
                    ChainStep(
                        "run_metabolomics_statistics",
                        {
                            "modality_name": "study_quality_assessed_filtered",
                            "group_column": "group",
                        },
                        writes=STATISTICS_WRITES,
                    ),
                ],
            )
        ]

    def param_effect_cases(self):
        return [
            ParamEffectCase(
                "filter_metabolomics_features",
                {"modality_name": MODALITY},
                "min_prevalence",
                (0.5, 1.0),
                _stored,
                _n_vars,
                reply_numbers=lambda dm: [_n_vars(dm)],
            )
        ]


def _write_table(dm, mp) -> None:
    """Setup that writes the study table as a features-by-samples CSV in the
    workspace."""
    if True:
        adata = _study()
        rows = adata.var[["mz", "rt"]].copy()
        rows["name"] = adata.var["name"].astype(str)
        table = pd.concat(
            [rows, pd.DataFrame(adata.X.T, index=rows.index, columns=adata.obs_names)],
            axis=1,
        )
        table.index.name = "feature_id"
        table.to_csv(Path(dm.workspace_path) / "study.csv")
        adata.obs[["sample_type", "group", "batch"]].to_csv(
            Path(dm.workspace_path) / "sheet.csv"
        )


def _imported(reply, dm):
    adata = dm.get_modality("study")
    assert adata.shape == (12, 20), adata.shape
    assert list(adata.obs_names) == [f"s{i}" for i in range(12)]
    assert "mz" in adata.var


def _chain_import(dm, mp):
    _write_table(dm, mp)


def _chain_statistics(reply, dm):
    assert "Statistics:" in reply or "statistical analysis complete" in reply.lower()


def _check(marker):
    """A success marker is present and no failure text appears in the reply."""

    def check(reply, dm):
        text = str(reply)
        low = text.lower()
        first = low.lstrip().splitlines()[0] if low.strip() else ""
        for bad in ("not found", "unavailable", "traceback", "failed to"):
            assert bad not in low, f"reply carries {bad!r}: {text[:400]}"
        # A failure reply leads with the failure; later text may say "are not available".
        assert not re.match(r"\s*(❌\s*)?(error|not available)", first), (
            f"reply is an error: {text[:400]}"
        )
        assert marker.lower() in low, f"expected {marker!r}: {text[:400]}"

    return check


def _new_modality(suffix):
    def check(reply, dm):
        names = dm.list_modalities()
        assert any(suffix in n for n in names), (
            f"no modality matching {suffix!r}: {names}"
        )

    return check
