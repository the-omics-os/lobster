"""Accurate-mass annotation: adduct arithmetic, m/z column, evidence, ion mode."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.services.annotation.metabolomics_annotation_service import (
    MetabolomicsAnnotationService,
)

GLUCOSE = 180.06339


def _adata(var, obs=None):
    n = 4
    return ad.AnnData(
        X=np.random.default_rng(0).lognormal(8, 0.2, (n, len(var))),
        obs=obs if obs is not None else pd.DataFrame(index=[f"s{i}" for i in range(n)]),
        var=var,
    )


def test_negative_adducts_that_add_mass_annotate():
    shifts = {
        "[M-H]-": -1.007276,
        "[M+Cl]-": 34.969402,
        "[M+FA-H]-": 44.998201,
        "[M+CH3COO]-": 59.013851,
    }
    var = pd.DataFrame(
        {"mz": [GLUCOSE + s for s in shifts.values()]}, index=list(shifts)
    )
    out, _, _ = MetabolomicsAnnotationService().annotate_by_mz(
        _adata(var), ppm_tolerance=5, ion_mode="negative"
    )
    assert list(out.var["annotation_name"]) == ["Glucose"] * 4
    assert list(out.var["annotation_adduct"]) == list(shifts)
    assert (out.var["annotation_ppm_error"] < 1).all()


def test_the_metabolights_mass_to_charge_column_is_used():
    var = pd.DataFrame({"mass_to_charge": [GLUCOSE + 1.007276]}, index=["f1"])
    out, stats, ir = MetabolomicsAnnotationService().annotate_by_mz(_adata(var))
    assert out.var["annotation_name"].iloc[0] == "Glucose"
    assert stats["mz_column"] == "mass_to_charge"
    assert ir.parameters["mz_column"] == "mass_to_charge"


def test_an_accurate_mass_match_records_its_evidence_and_all_candidates():
    # Leucine and Isoleucine share one mass: both are candidates
    var = pd.DataFrame({"mz": [131.09463 + 1.007276]}, index=["f1"])
    out, stats, _ = MetabolomicsAnnotationService().annotate_by_mz(_adata(var))
    assert out.var["annotation_evidence"].iloc[0] == "accurate_mass"
    candidates = out.var["annotation_candidates"].iloc[0]
    assert "Leucine" in candidates and "Isoleucine" in candidates
    assert stats["n_ambiguous"] == 1


def test_ion_mode_contradicting_the_data_is_refused(dm, tools):
    obs = pd.DataFrame(
        {"ionization_mode": ["negative"] * 4}, index=[f"s{i}" for i in range(4)]
    )
    var = pd.DataFrame({"mz": [GLUCOSE - 1.007276]}, index=["f1"])
    dm.store_modality("neg", _adata(var, obs))

    reply = tools["annotate_metabolites"].invoke({"modality_name": "neg"})

    assert reply.startswith("Tool error (refused)")
    assert "negative" in reply
    assert "neg_annotated" not in dm.list_modalities()


def test_mixed_ion_modes_are_refused(dm, tools):
    obs = pd.DataFrame(
        {"ionization_mode": ["positive", "negative"] * 2},
        index=[f"s{i}" for i in range(4)],
    )
    dm.store_modality("mixed", _adata(pd.DataFrame({"mz": [181.07]}, index=["f"]), obs))
    reply = tools["annotate_metabolites"].invoke(
        {"modality_name": "mixed", "ion_mode": "positive"}
    )
    assert reply.startswith("Tool error (refused)")


@pytest.mark.parametrize("ion_mode", ["negative"])
def test_ion_mode_matching_the_data_annotates(dm, tools, ion_mode):
    obs = pd.DataFrame(
        {"ionization_mode": ["ESI-"] * 4}, index=[f"s{i}" for i in range(4)]
    )
    var = pd.DataFrame({"mz": [GLUCOSE - 1.007276]}, index=["f1"])
    dm.store_modality("neg", _adata(var, obs))
    reply = tools["annotate_metabolites"].invoke(
        {"modality_name": "neg", "ion_mode": ion_mode}
    )
    assert not reply.startswith("Tool error"), reply
    assert dm.get_modality("neg_annotated").var["annotation_name"].iloc[0] == "Glucose"
