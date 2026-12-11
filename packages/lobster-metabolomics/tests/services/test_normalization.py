"""Normalisation: the PQN reference, honest replies, no double log."""

import anndata as ad
import numpy as np
import pandas as pd

from lobster.services.quality.metabolomics_preprocessing_service import (
    MetabolomicsPreprocessingService,
)


def _study(with_blanks):
    rng = np.random.default_rng(0)
    study = rng.lognormal(10, 0.1, (6, 30))
    study[1] *= 2  # one sample twice as concentrated
    rows, types = [study], ["sample"] * 6
    if with_blanks:
        blanks = np.full((6, 30), 5.0)
        blanks[:, :8] = rng.lognormal(12, 0.1, (6, 8))  # contaminants
        rows.append(blanks)
        types += ["blank"] * 6
    X = np.vstack(rows)
    obs = pd.DataFrame({"sample_type": types}, index=[f"s{i}" for i in range(len(X))])
    return ad.AnnData(X=X, obs=obs)


def test_blank_rows_do_not_shape_the_pqn_reference():
    service = MetabolomicsPreprocessingService()
    alone, _, _ = service.normalize(_study(False), method="pqn", log_transform=False)
    mixed, _, _ = service.normalize(_study(True), method="pqn", log_transform=False)
    np.testing.assert_allclose(
        mixed.obs["norm_factor"].to_numpy()[:6], alone.obs["norm_factor"].to_numpy()
    )


def test_the_reply_says_what_ran_against_the_platform_default(dm, tools):
    adata = _study(False)
    adata.var["ppm"] = np.linspace(0.5, 9.5, 30)  # NMR bins
    dm.store_modality("nmr", adata)
    reply = tools["normalize_metabolomics"].invoke({"modality_name": "nmr"})
    assert "- Log2 transformed: True" in reply
    assert "Platform defaults: pqn (log=False)" not in reply
    assert "NMR default: pqn, log2 False" in reply


def test_logging_log_data_again_is_refused(dm, tools):
    dm.store_modality("m", _study(False))
    tools["normalize_metabolomics"].invoke({"modality_name": "m"})
    assert dm.get_modality("m_normalized").uns["log_transformed"] is True
    reply = tools["normalize_metabolomics"].invoke({"modality_name": "m_normalized"})
    assert reply.startswith("Tool error (refused)"), reply
    assert "log_transform=False" in reply
