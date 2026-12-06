"""Bridge normalization corrects linear intensities by a ratio, log values by a difference.

Bridge samples run on every plate. A plate effect on linear intensities is a
factor: a plate that reads everything twice as high has bridges twice as high.
The correction there is global_bridge_median / plate_bridge_median, multiplied
in. On log values (Olink NPX, log2 intensities) the same effect is a shift, so
the correction is the difference, added. The exported notebook code does what
the tool did, the removal of the bridge samples included.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

proteomics = pytest.importorskip("lobster.agents.proteomics.proteomics_expert")

from lobster.testing.provenance_replay import (  # noqa: E402
    RecordingDataManager,
    factory_tools,
    replay_ir,
)

BRIDGE = np.array([800.0, 1500.0, 3000.0, 6000.0, 12000.0])
# Two samples measured on both plates; plate p2 reads every protein twice as high
SAMPLES = np.array(
    [
        [500.0, 2000.0, 2500.0, 9000.0, 10000.0],
        [1200.0, 900.0, 4000.0, 3000.0, 20000.0],
    ]
)


def _plates(log=False):
    rows, plate, bridge = [], [], []
    for name, scale in (("p1", 1.0), ("p2", 2.0)):
        for values, is_bridge in (
            (BRIDGE, True),
            (BRIDGE, True),
            *[(s, False) for s in SAMPLES],
        ):
            rows.append(values * scale)
            plate.append(name)
            bridge.append(is_bridge)
    X = np.log2(np.array(rows)) if log else np.array(rows)
    obs = pd.DataFrame(
        {"plate_id": plate, "is_bridge": bridge},
        index=[f"s{i}" for i in range(len(rows))],
    )
    var = pd.DataFrame(index=[f"P{j}" for j in range(X.shape[1])])
    return ad.AnnData(X=X.astype(np.float32), obs=obs, var=var)


def _normalize(adata, **args):
    dm = RecordingDataManager({"x": adata})
    tools = factory_tools(proteomics.proteomics_expert, proteomics.__name__, dm)
    reply = tools["normalize_bridge_samples"].invoke({"modality_name": "x", **args})
    result = dm.get_modality("x_bridge_normalized")
    return result, dm.last_ir("normalize_bridge_samples"), reply


def _same_sample_on_both_plates(result):
    p1 = result.X[(result.obs["plate_id"] == "p1").to_numpy()]
    p2 = result.X[(result.obs["plate_id"] == "p2").to_numpy()]
    return p1, p2


def test_linear_intensities_are_corrected_by_a_ratio():
    result, _, reply = _normalize(_plates())
    p1, p2 = _same_sample_on_both_plates(result)
    np.testing.assert_allclose(p1, p2, rtol=1e-5)
    # Both plates are scaled to the bridges' global median (1.5x plate p1's)
    np.testing.assert_allclose(p1, SAMPLES * 1.5, rtol=1e-5)
    assert "Correction space: linear" in reply


def test_log_values_are_corrected_by_a_difference():
    result, _, reply = _normalize(_plates(log=True))
    p1, p2 = _same_sample_on_both_plates(result)
    np.testing.assert_allclose(p1, p2, atol=1e-4)
    np.testing.assert_allclose(p1, np.log2(SAMPLES) + 0.5, atol=1e-4)
    assert "Correction space: log" in reply


@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("remove_bridges", [True, False])
def test_the_notebook_code_does_what_the_tool_did(log, remove_bridges):
    source = _plates(log=log)
    result, ir, _ = _normalize(source.copy(), remove_bridges=remove_bridges)
    replayed = replay_ir(ir, adata=source.copy())["adata"]
    assert list(replayed.obs_names) == list(result.obs_names)
    np.testing.assert_allclose(replayed.X, result.X, rtol=1e-5)
