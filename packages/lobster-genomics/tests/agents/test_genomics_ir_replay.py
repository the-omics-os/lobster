"""G-30: the IR a provenance tool logs replays to the result the tool stored.

Each case runs the real tool on a recording data manager, renders the IR it
logged and runs it on a copy of the input; the replayed AnnData must carry the
numbers the tool stored (new var and obs columns, obsm arrays).
"""

import importlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from lobster.testing.provenance_replay import (
    RecordingDataManager,
    factory_tools,
    replay_ir,
)

# The cohort builders of the contract kit file, loaded from its path
_data_file = Path(__file__).with_name("test_figure_contract.py")
_spec = importlib.util.spec_from_file_location("genomics_contract_data", _data_file)
data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data)

AGENTS = {
    "genomics_expert": "lobster.agents.genomics.genomics_expert",
    "variant_analysis_expert": "lobster.agents.genomics.variant_analysis_expert",
}


def build(agent, **modalities):
    dm = RecordingDataManager(modalities=modalities)
    module = importlib.import_module(AGENTS[agent])
    return dm, factory_tools(getattr(module, agent), AGENTS[agent], dm)


def close(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.allclose(a, b, equal_nan=True, atol=1e-6)


def same_columns(stored, replayed, columns):
    """The replayed var frame equals the stored one on ``columns``."""
    left, right = stored.var[columns], replayed.var[columns]
    for c in columns:
        if pd.api.types.is_numeric_dtype(left[c]) and pd.api.types.is_numeric_dtype(
            right[c]
        ):
            assert close(left[c].to_numpy(), right[c].to_numpy()), c
        else:
            assert left[c].astype(str).tolist() == right[c].astype(str).tolist(), c


def cohort_input():
    return {"variants": data.cohort()}


@pytest.mark.parametrize(
    "tool,args,input_name,output_name",
    [
        ("run_gwas", {"phenotype": "phenotype"}, "variants", "variants_gwas"),
        ("compute_kinship", {}, "variants", "variants_kinship"),
        ("calculate_pca", {}, "variants_qc", "variants_qc_pca"),
        ("ld_prune", {"threshold": 0.01}, "variants", "variants_ld_pruned"),
    ],
)
def test_service_ir_replays(tool, args, input_name, output_name):
    dm, tools = build("genomics_expert", variants=data.cohort())
    if input_name == "variants_qc":
        data.store_called_qc(dm)
    source = dm.get_modality(input_name).copy()
    reply = tools[tool].invoke({"modality_name": input_name, **args})
    stored = dm.get_modality(output_name)
    ir = dm.last_ir(tool)
    replayed = replay_ir(ir, adata=source.copy())["adata"]

    # The replay writes the columns the tool added, in var or obs
    new_var = [c for c in stored.var if c not in source.var and c != "variant_id"]
    new_obs = [c for c in stored.obs if c not in source.obs]
    pruned = stored.n_vars < source.n_vars
    assert new_var or new_obs or stored.obsm or pruned, reply
    assert list(stored.var_names) == list(replayed.var_names), (tool, "variant set")
    same_columns(stored, replayed, new_var)
    for key in stored.obsm:
        assert close(stored.obsm[key], replayed.obsm[key]), (tool, key)
    new_obs = [c for c in stored.obs if c in replayed.obs and c not in source.obs]
    assert list(stored.obs_names) == list(replayed.obs_names), (tool, "obs names")
    for c in new_obs:
        assert close(stored.obs[c], replayed.obs[c]), (tool, c)


def test_annotation_ir_replays_on_recorded_reply():
    vas = importlib.import_module(
        "lobster.services.analysis.variant_annotation_service"
    )
    dm, tools = build("variant_analysis_expert")
    data.store_annotated(dm)
    source = dm.get_modality("variants").copy()
    body = (data.RECORDED / "vep_region_rs1042522_mane.json").read_text()

    def reply(url, **_):
        return SimpleNamespace(status_code=200, json=lambda: json.loads(body))

    with (
        patch.object(vas.requests, "get", side_effect=reply),
        patch.object(vas.time, "sleep"),
    ):
        tools["predict_consequences"].invoke({"modality_name": "variants"})
        stored = dm.get_modality("variants_consequences")
        replayed = replay_ir(dm.last_ir("predict_consequences"), adata=source.copy())[
            "adata"
        ]

    same_columns(
        stored,
        replayed,
        [
            "gene_symbol",
            "transcript_id",
            "gnomad_af",
            "af_source",
            "af_1kg",
            "consequence",
        ],
    )


def test_prioritize_ir_replays():
    dm, tools = build("variant_analysis_expert")
    data.store_scored(dm)
    source = dm.get_modality("variants").copy()
    tools["prioritize_variants"].invoke(
        {"modality_name": "variables".replace("variables", "variants")}
    )
    stored = dm.get_modality("variants_prioritized")
    replayed = replay_ir(dm.last_ir("prioritize_variants"), adata=source.copy())[
        "adata"
    ]
    assert close(stored.var["priority_score"], replayed.var["priority_score"])


def test_normalize_ir_replays():
    dm, tools = build("variant_analysis_expert")
    data.store_annotated(dm)
    source = dm.get_modality("variants").copy()
    tools["normalize_variants"].invoke(
        {"modality_name": "variables".replace("variables", "variants")}
    )
    stored = dm.get_modality("variants_normalized")
    replayed = replay_ir(dm.last_ir("normalize_variants"), adata=source.copy())["adata"]
    assert close(stored.X, replayed.X)
    assert (
        replayed.var["ALT_normalized"].tolist() == stored.var["ALT_normalized"].tolist()
    )
