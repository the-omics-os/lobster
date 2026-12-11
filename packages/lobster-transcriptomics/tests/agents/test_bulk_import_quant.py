"""Quantifier imports contain gene-level estimated counts, not transcript TPM."""

import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.agents.transcriptomics.de_analysis_expert import de_analysis_expert
from lobster.agents.transcriptomics.transcriptomics_expert import transcriptomics_expert
from lobster.core.notebooks.exporter import NotebookExporter
from lobster.core.notebooks.written_templates import WRITTEN_TEMPLATES, outdated_tool
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.services.analysis.bulk_rnaseq_service import BulkRNASeqService
from lobster.testing.provenance_replay import factory_tools, replay_ir

TRANSCRIPTS = ["TX1.1", "TX2.2", "TX3.1", "TX4.1"]
COUNTS = np.array([[10.5, 20.25, 30, 40], [0.25, 0.5, 2, 4], [10000000.25, 0.5, 5, 8]])
EXPECTED = np.column_stack((COUNTS[:, :2].sum(axis=1), COUNTS[:, 2:]))


def _quantification(tmp_path, source, counts=COUNTS):
    root = tmp_path / source
    for index, values in enumerate(counts):
        folder = root / f"S{index}"
        folder.mkdir(parents=True)
        if source == "salmon":
            frame = pd.DataFrame(
                {"Name": TRANSCRIPTS, "Length": 1000, "EffectiveLength": 900,
                 "TPM": [250000.0] * 4, "NumReads": values}
            )
            filename = "quant.sf"
        else:
            frame = pd.DataFrame(
                {"target_id": TRANSCRIPTS, "length": 1000, "eff_length": 900,
                 "tpm": [250000.0] * 4, "est_counts": values}
            )
            filename = "abundance.tsv"
        frame.to_csv(folder / filename, sep="\t", index=False)
    mapping = tmp_path / "tx2gene.tsv"
    pd.DataFrame(
        {"transcript_id": TRANSCRIPTS, "gene_id": ["GENEA", "GENEA", "GENEB", "GENEC"]}
    ).to_csv(mapping, sep="\t", index=False)
    return root, mapping


def _tool(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    tools = factory_tools(
        transcriptomics_expert, "lobster.agents.transcriptomics.transcriptomics_expert", dm
    )
    return dm, tools["import_bulk_counts"]


@pytest.mark.parametrize("source", ["salmon", "kallisto"])
def test_service_loads_gene_estimates_without_changing_generic_defaults(tmp_path, source):
    root, mapping = _quantification(tmp_path, source)
    service = BulkRNASeqService(results_dir=tmp_path / "results")

    old_units, metadata = service.load_from_quantification_files(root, tool=source)
    assert metadata["value_type"].lower() == "tpm"
    np.testing.assert_array_equal(old_units, np.full((4, 3), 250000.0))
    result, metadata = service.load_from_quantification_files(root, tool=source, tx2gene=mapping)

    assert result.index.tolist() == ["GENEA", "GENEB", "GENEC"]
    assert sorted(result.columns) == ["S0", "S1", "S2"]
    np.testing.assert_array_equal(result[["S0", "S1", "S2"]].to_numpy().T, EXPECTED)
    assert metadata["count_type"] == "estimated"
    assert metadata["n_genes"] == 3 and metadata["n_transcripts"] == 4
    assert metadata["value_type"] == ("NumReads" if source == "salmon" else "est_counts")


@pytest.mark.parametrize("source", ["salmon", "kallisto"])
@pytest.mark.parametrize("autodetect", [False, True])
def test_tool_imports_gene_counts_and_replays(tmp_path, source, autodetect):
    root, mapping = _quantification(tmp_path, source)
    dm, tool = _tool(tmp_path)

    reply = tool.invoke(
        {"modality_name": "bulk", "file_path": str(root),
         "source": "auto" if autodetect else source, "tx2gene": str(mapping)}
    )

    assert parse_tool_error(reply) is None, reply
    result = dm.get_modality("bulk")
    assert result.var_names.tolist() == ["GENEA", "GENEB", "GENEC"]
    assert sorted(result.obs_names) == ["S0", "S1", "S2"]
    ordered = result[["S0", "S1", "S2"]]
    np.testing.assert_array_equal(ordered.X, EXPECTED)
    np.testing.assert_array_equal(ordered.layers["counts"], EXPECTED)
    assert result.uns["count_type"] == "estimated"
    assert "estimated" in reply.lower() and "round" in reply.lower()
    activity = next(a for a in dm.provenance.activities if a["type"] == "import_bulk_counts")
    assert Path(activity["parameters"]["tx2gene"]) == mapping
    ir = AnalysisStep.from_dict(activity["ir"])
    replayed = replay_ir(ir)["adata"]
    replayed = replayed[["S0", "S1", "S2"]]
    np.testing.assert_array_equal(replayed.X, EXPECTED)
    np.testing.assert_array_equal(replayed.layers["counts"], EXPECTED)
    assert replayed.uns["count_type"] == "estimated"


def test_relative_folder_and_tx2gene_are_read_from_the_workspace(tmp_path, monkeypatch):
    """Bare names the workspace tools list are read there, from any working directory."""
    from lobster.core import session_inputs

    dm, tool = _tool(tmp_path)
    root, mapping = _quantification(dm.workspace_path, "salmon")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    reply = tool.invoke(
        {
            "modality_name": "bulk",
            "file_path": "salmon",
            "source": "salmon",
            "tx2gene": "tx2gene.tsv",
        }
    )

    assert parse_tool_error(reply) is None, reply
    assert dm.get_modality("bulk").var_names.tolist() == ["GENEA", "GENEB", "GENEC"]
    activity = next(
        a for a in dm.provenance.activities if a["type"] == "import_bulk_counts"
    )
    assert Path(activity["parameters"]["tx2gene"]) == mapping
    assert session_inputs.is_input(dm.workspace_path, mapping)


def test_existing_csv_admission_and_unapproved_template_rejection_stay():
    csv_hash = "086d0cdb37563ff892bd5233260e028f6ffb499387a7de216c5f0104b12716f8"
    assert csv_hash in WRITTEN_TEMPLATES["import_bulk_counts"][1]
    for operation in ("import_bulk_counts", "convert_gene_identifiers"):
        unapproved = SimpleNamespace(
            operation=operation, code_template="raise RuntimeError('unapproved')"
        )
        assert outdated_tool(unapproved) == operation


def test_directory_import_template_is_admitted_by_notebook_export(tmp_path):
    root, mapping = _quantification(tmp_path, "salmon")
    dm, tool = _tool(tmp_path)
    tool.invoke(
        {"modality_name": "bulk", "file_path": str(root), "source": "salmon", "tx2gene": str(mapping)}
    )
    exporter = NotebookExporter(dm.provenance, dm)
    path = exporter.export("quantification_counts")
    notebook = json.loads(path.read_text())
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )

    assert exporter.outdated_steps == []
    assert "load_from_quantification_files(" in code


@pytest.mark.parametrize("source", ["salmon", "kallisto"])
def test_quantifier_import_requires_mapping_before_writes(tmp_path, source):
    root, _ = _quantification(tmp_path, source)
    dm, tool = _tool(tmp_path)

    reply = tool.invoke({"modality_name": "bulk", "file_path": str(root), "source": source})

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "tx2gene" in refusal.why + refusal.next_step, reply
    assert not dm.list_modalities()
    assert not [a for a in dm.provenance.activities if a["type"] == "import_bulk_counts"]


def test_fractional_estimated_counts_keep_the_integer_only_de_rule(tmp_path):
    source = ad.AnnData(
        X=np.vstack((EXPECTED, EXPECTED)),
        obs=pd.DataFrame(
            {"condition": ["control"] * 3 + ["treated"] * 3},
            index=[f"S{i}" for i in range(6)],
        ),
    )
    source.layers["counts"] = source.X.copy()
    source.uns["count_type"] = "estimated"
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("bulk", source)
    tools = factory_tools(de_analysis_expert, "lobster.agents.transcriptomics.de_analysis_expert", dm)

    reply = tools["run_differential_expression"].invoke(
        {"modality_name": "bulk", "groupby": "condition", "group1": "control",
         "group2": "treated", "save_result": False}
    )

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "estimated" in refusal.why.lower() and "fractional" in refusal.why.lower(), reply
    assert list(dm.list_modalities()) == ["bulk"]
    np.testing.assert_array_equal(dm.get_modality("bulk").layers["counts"], source.X)
    assert not [a for a in dm.provenance.activities if a["type"] == "run_differential_expression"]


@pytest.mark.parametrize("defect", ["missing", "conflicting", "blank", "columns", "negative", "nonfinite"])
def test_invalid_quantification_or_mapping_refuses_without_writes(tmp_path, defect):
    values = COUNTS.copy()
    if defect == "negative":
        values[0, 0] = -0.5
    elif defect == "nonfinite":
        values[0, 0] = np.inf
    root, mapping = _quantification(tmp_path, "salmon", values)
    frame = pd.read_csv(mapping, sep="\t")
    if defect == "missing":
        frame = frame.iloc[:-1]
    elif defect == "conflicting":
        frame.loc[len(frame)] = [TRANSCRIPTS[0], "OTHER"]
    elif defect == "blank":
        frame.loc[0, "gene_id"] = " "
    elif defect == "columns":
        frame["extra"] = 1
    frame.to_csv(mapping, sep="\t", index=False)
    dm, tool = _tool(tmp_path)

    reply = tool.invoke(
        {"modality_name": "bulk", "file_path": str(root), "source": "salmon", "tx2gene": str(mapping)}
    )

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert not dm.list_modalities()
    assert not [a for a in dm.provenance.activities if a["type"] == "import_bulk_counts"]
