"""The proteomics tools name the input space they used, accept a declared one, and
the exported notebook code repeats the space the tool used."""

import anndata as ad
import numpy as np
import pytest

proteomics = pytest.importorskip("lobster.agents.proteomics.proteomics_expert")

from lobster.testing.provenance_replay import (  # noqa: E402
    RecordingDataManager,
    factory_tools,
    replay_ir,
)

RNG = np.random.default_rng(11)


def _samples(log, n_samples=8, n_proteins=30):
    base = RNG.lognormal(mean=18, sigma=1, size=(1, n_proteins))
    X = np.repeat(base, n_samples, axis=0)
    X = X * RNG.lognormal(mean=0, sigma=0.05, size=X.shape)
    X[n_samples // 2 :] *= 3.0
    adata = ad.AnnData(X=np.log2(X) if log else X)
    adata.obs_names = [f"s{i}" for i in range(n_samples)]
    adata.var_names = [f"P{j}" for j in range(n_proteins)]
    adata.obs["batch"] = ["a"] * (n_samples // 2) + ["b"] * (n_samples // 2)
    return adata


def _tools(**modalities):
    dm = RecordingDataManager(modalities)
    return dm, factory_tools(proteomics.proteomics_expert, proteomics.__name__, dm)


def _normalize(source, **args):
    dm, tools = _tools(x=source.copy())
    reply = tools["normalize_proteomics_data"].invoke(
        {
            "modality_name": "x",
            "platform_type": "mass_spec",
            "normalization_method": "median",
            "handle_missing": "keep",
            **args,
        }
    )
    return dm, reply


def test_normalization_names_the_space_and_the_notebook_repeats_it():
    source = _samples(log=True)
    dm, reply = _normalize(source, log_transform=False)
    assert "**Input space:** log, from the values" in reply
    assert "a difference" in reply
    result = dm.get_modality("x_normalized")
    replayed = replay_ir(dm.last_ir("normalize_proteomics_data"), adata=source.copy())
    np.testing.assert_allclose(replayed["adata_norm"].X, result.X)


def test_normalization_refuses_to_log_values_twice_in_plain_words():
    _, reply = _normalize(_samples(log=True), log_transform=True)
    assert "already log2" in reply
    assert "log_transform=False" in reply


def test_normalization_takes_a_declared_space():
    _, reply = _normalize(_samples(log=True), log_transform=False, space="linear")
    assert "**Input space:** linear, given as space=" in reply
    assert "a ratio" in reply


def test_batch_correction_names_the_space_and_the_notebook_repeats_it():
    source = _samples(log=False)
    dm, tools = _tools(x=source.copy())
    reply = tools["correct_batch_effects"].invoke(
        {"modality_name": "x", "batch_column": "batch", "method": "median_centering"}
    )
    assert "**Input space:** linear, from the values" in reply
    assert "a ratio" in reply
    result = dm.get_modality("x_batch_corrected")
    replayed = replay_ir(dm.last_ir("correct_batch_effects"), adata=source.copy())
    np.testing.assert_allclose(replayed["adata_corrected"].X, result.X)


def test_plate_correction_names_the_space():
    source = _samples(log=False)
    source.obs["plate_id"] = source.obs["batch"]
    _, tools = _tools(x=source)
    reply = tools["correct_plate_effects"].invoke(
        {"modality_name": "x", "plate_column": "plate_id", "method": "median_centering"}
    )
    assert "**Input space:** linear, from the values" in reply


def _ptm_pair(ptm_log, protein_log):
    protein = RNG.lognormal(mean=20, sigma=1, size=(5, 3))
    ptm = protein[:, [0, 0, 2]] * RNG.lognormal(mean=-3, sigma=0.3, size=(5, 3))
    ptm_adata = ad.AnnData(X=np.log2(ptm) if ptm_log else ptm)
    ptm_adata.var_names = ["EGFR_Y1068", "EGFR_S1070", "AKT1_S473"]
    protein_adata = ad.AnnData(X=np.log2(protein) if protein_log else protein)
    protein_adata.var_names = ["EGFR", "TP53", "AKT1"]
    return ptm_adata, protein_adata


def test_ptm_normalization_names_the_space():
    ptm_adata, protein_adata = _ptm_pair(False, False)
    _, tools = _tools(ptm=ptm_adata, prot=protein_adata)
    reply = tools["normalize_ptm_to_protein"].invoke(
        {"ptm_modality_name": "ptm", "protein_modality_name": "prot"}
    )
    assert "**Input space:** linear, from the values" in reply
    assert "a ratio" in reply


def test_ptm_normalization_refuses_mixed_spaces_in_plain_words():
    ptm_adata, protein_adata = _ptm_pair(True, False)
    _, tools = _tools(ptm=ptm_adata, prot=protein_adata)
    reply = tools["normalize_ptm_to_protein"].invoke(
        {"ptm_modality_name": "ptm", "protein_modality_name": "prot"}
    )
    assert "same space" in reply
    assert "space=" in reply


def _plates():
    bridge = np.array([800.0, 1500.0, 3000.0, 6000.0, 12000.0])
    rows, plate, is_bridge = [], [], []
    for name, scale in (("p1", 1.0), ("p2", 2.0)):
        for values, flag in ((bridge, True), (bridge, True), (bridge * 0.7, False)):
            rows.append(values * scale)
            plate.append(name)
            is_bridge.append(flag)
    adata = ad.AnnData(X=np.array(rows))
    adata.obs_names = [f"s{i}" for i in range(len(rows))]
    adata.var_names = [f"P{j}" for j in range(5)]
    adata.obs["plate_id"] = plate
    adata.obs["is_bridge"] = is_bridge
    return adata


def test_bridge_normalization_follows_the_parser_record():
    source = _plates()
    source.uns["parser"] = {"log_transformed": True}
    _, tools = _tools(x=source)
    reply = tools["normalize_bridge_samples"].invoke({"modality_name": "x"})
    assert "**Input space:** log, from the parser record" in reply


def test_bridge_normalization_takes_a_declared_space():
    _, tools = _tools(x=_plates())
    reply = tools["normalize_bridge_samples"].invoke(
        {"modality_name": "x", "space": "log"}
    )
    assert "**Input space:** log, given as space=" in reply
