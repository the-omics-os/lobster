"""Lipid classes come from evidence only, and only lipids count."""

import anndata as ad
import numpy as np
import pandas as pd

from lobster.services.annotation.metabolomics_annotation_service import (
    MetabolomicsAnnotationService,
)


def _adata(var):
    return ad.AnnData(
        X=np.random.default_rng(0).lognormal(8, 0.2, (4, len(var))), var=var
    )


def test_unannotated_features_stay_unclassified():
    var = pd.DataFrame(
        {"mz": [250.0, 450.0, 760.0, 900.0, 120.0]},
        index=[f"u{i}" for i in range(5)],
    )
    out, stats, _ = MetabolomicsAnnotationService().classify_lipids(_adata(var))
    assert list(out.var["lipid_class"]) == ["unclassified"] * 5
    assert stats["n_classes"] == 0


def test_non_lipid_compound_classes_are_not_lipid_classes():
    var = pd.DataFrame(
        {
            "annotation_name": ["Glucose", "Alanine", "Glutamate", "Palmitic acid"],
            "annotation_class": ["sugar", "amino_acid", "amino_acid", "fatty_acid"],
        },
        index=["f1", "f2", "f3", "f4"],
    )
    out, stats, _ = MetabolomicsAnnotationService().classify_lipids(_adata(var))
    assert list(out.var["lipid_class"]) == [
        "not_a_lipid",
        "not_a_lipid",
        "not_a_lipid",
        "fatty_acid",
    ]
    assert stats["n_classes"] == 1
    assert stats["class_counts"] == {"fatty_acid": 1}
    assert stats["n_not_lipid"] == 3
