"""import_bulk_counts must put samples in obs for a CSV in either layout."""

import numpy as np
import pandas as pd
import pytest

from lobster.agents.transcriptomics.transcriptomics_expert import (
    transcriptomics_expert,
)
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolCallError, ToolRefusal
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.provenance_replay import factory_tools

MODULE = "lobster.agents.transcriptomics.transcriptomics_expert"


@pytest.mark.parametrize("genes_as_rows", [True, False])
def test_csv_import_puts_samples_in_obs(tmp_path, genes_as_rows):
    samples = [f"S{i}" for i in range(1, 7)]
    genes = [f"GENE{i:04d}" for i in range(1_000)]
    counts = pd.DataFrame(
        np.arange(len(genes) * len(samples)).reshape(len(genes), len(samples)),
        index=genes,
        columns=samples,
    )
    path = tmp_path / "counts.csv"
    (counts if genes_as_rows else counts.T).to_csv(path)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    tools = factory_tools(transcriptomics_expert, MODULE, dm)

    tools["import_bulk_counts"].invoke(
        {"modality_name": "bulk", "file_path": str(path)}
    )

    adata = dm.get_modality("bulk")
    assert list(adata.obs_names) == samples
    assert list(adata.var_names) == genes
    np.testing.assert_array_equal(adata.X, counts.T.to_numpy())


def _import(tmp_path, genes, samples, genes_as_rows, **args):
    counts = pd.DataFrame(
        np.arange(len(genes) * len(samples)).reshape(len(genes), len(samples)),
        index=genes,
        columns=samples,
    )
    path = tmp_path / "counts.csv"
    (counts if genes_as_rows else counts.T).to_csv(path)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    tools = factory_tools(transcriptomics_expert, MODULE, dm)
    reply = tools["import_bulk_counts"].invoke(
        {"modality_name": "bulk", "file_path": str(path), **args}
    )
    return dm, counts, reply


def _assert_imported(dm, counts, reply, axis, reason, requested="auto"):
    adata = dm.get_modality("bulk")
    assert list(adata.obs_names) == list(counts.columns)
    assert list(adata.var_names) == list(counts.index)
    np.testing.assert_array_equal(adata.X, counts.T.to_numpy())
    assert f"- Genes axis: {axis} ({reason})" in reply
    activity = [
        a for a in dm.provenance.activities if a["type"] == "import_bulk_counts"
    ][-1]
    for recorded in (activity["parameters"], activity["ir"]["parameters"]):
        assert recorded["genes_axis"] == requested
        assert recorded["genes_axis_used"] == axis


def _assert_refused(dm, reply, rows, columns):
    assert "bulk" not in dm.list_modalities()
    refusal = parse_tool_error(reply)
    assert refusal.refused
    assert refusal.what == "cannot tell which axis of counts.csv holds the genes"
    # The agent sees the labels, so it can choose (or ask) instead of guessing.
    assert f"Rows start: {', '.join(rows[:3])};" in refusal.why
    assert f"Columns start: {', '.join(columns[:3])}." in refusal.why
    assert refusal.next_step.startswith(
        "Pick the axis whose labels are genes, or ask the user"
    )
    assert refusal.valid_values == ("rows", "columns")
    assert "genes_axis='rows' or 'columns'" in reply


def _side(genes_as_rows):
    return "rows" if genes_as_rows else "columns"


SYMBOLS = [f"G{i}" for i in range(10_000)]
SAMPLES = [f"P{i:04d}" for i in range(1_000)]


@pytest.mark.parametrize("genes_as_rows", [True, False])
def test_filtered_genes_by_few_samples_follow_the_shape(tmp_path, genes_as_rows):
    dm, counts, reply = _import(tmp_path, SYMBOLS[:5_000], SAMPLES[:6], genes_as_rows)
    _assert_imported(dm, counts, reply, _side(genes_as_rows), "shape")


@pytest.mark.parametrize("genes_as_rows", [True, False])
def test_a_whole_transcriptome_of_symbols_follows_the_shape(tmp_path, genes_as_rows):
    dm, counts, reply = _import(tmp_path, SYMBOLS, SAMPLES[:50], genes_as_rows)
    _assert_imported(dm, counts, reply, _side(genes_as_rows), "shape")


@pytest.mark.parametrize(
    "n_genes,n_samples",
    [(500, 1_000), (5_000, 50), (8, 40)],
    ids=["panel", "filtered", "small_panel"],
)
@pytest.mark.parametrize("genes_as_rows", [True, False])
def test_symbols_that_shape_cannot_settle_are_refused(
    tmp_path, genes_as_rows, n_genes, n_samples
):
    genes, samples = SYMBOLS[:n_genes], SAMPLES[:n_samples]
    dm, _, reply = _import(tmp_path, genes, samples, genes_as_rows)
    rows, columns = (genes, samples) if genes_as_rows else (samples, genes)
    _assert_refused(dm, reply, rows, columns)


@pytest.mark.parametrize("genes_as_rows", [True, False])
def test_genes_axis_settles_a_refused_layout(tmp_path, genes_as_rows):
    side = _side(genes_as_rows)
    dm, counts, reply = _import(
        tmp_path, SYMBOLS[:500], SAMPLES, genes_as_rows, genes_axis=side
    )
    _assert_imported(dm, counts, reply, side, "given", requested=side)


@pytest.mark.parametrize(
    "n_genes,n_samples,genes_as_rows",
    [(25, 30, False), (30, 120, True), (30, 120, False)],
    ids=["ids_on_columns_30_rows", "panel_ids_on_rows", "panel_ids_on_columns"],
)
def test_gene_ids_decide_the_axis(tmp_path, n_genes, n_samples, genes_as_rows):
    genes = [f"ENSG{i:011d}.4" for i in range(n_genes)]
    dm, counts, reply = _import(tmp_path, genes, SAMPLES[:n_samples], genes_as_rows)
    _assert_imported(dm, counts, reply, _side(genes_as_rows), "Ensembl/RefSeq gene IDs")


def test_an_unknown_genes_axis_is_refused(tmp_path):
    dm, _, reply = _import(tmp_path, ["A", "B"], ["S1"], True, genes_axis="cols")
    assert "bulk" not in dm.list_modalities()
    refusal = parse_tool_error(reply)
    assert refusal.refused
    assert refusal.valid_values == ("auto", "rows", "columns")


def test_the_import_cell_reads_its_input_as_the_tool_did(tmp_path, monkeypatch):
    """Known answer, written by hand: a TSV with genes on rows. The recorded cell,
    run on a copy named .csv, keeps the tab and the transpose the tool used."""
    genes = [f"ENSG{i:011d}" for i in range(3)]
    path = tmp_path / "counts.tsv"
    path.write_text(
        "gene_id\tA\tB\n"
        f"{genes[0]}\t1\t2\n"
        f"{genes[1]}\t3\t4\n"
        f"{genes[2]}\t5\t6\n"
    )
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    irs = {}
    log = dm.log_tool_usage

    def recording(tool_name, *args, **kwargs):
        irs[tool_name] = kwargs.get("ir")
        return log(tool_name, *args, **kwargs)

    monkeypatch.setattr(dm, "log_tool_usage", recording)
    tools = factory_tools(transcriptomics_expert, MODULE, dm)
    tools["import_bulk_counts"].invoke(
        {"modality_name": "bulk", "file_path": str(path)}
    )
    copy = tmp_path / "copy.csv"
    copy.write_bytes(path.read_bytes())
    ir = irs["import_bulk_counts"]
    scope = {"input_data": str(copy)}
    exec("\n".join(ir.imports) + "\n" + ir.render(), scope)  # nosec B102

    adata = scope["adata"]
    assert list(adata.obs_names) == ["A", "B"]
    assert list(adata.var_names) == genes
    expected = np.array([[1, 3, 5], [2, 4, 6]], dtype=np.float32)
    np.testing.assert_array_equal(adata.X, expected)
    np.testing.assert_array_equal(adata.layers["counts"], expected)


@pytest.mark.parametrize("data_type", ["bulk", "single_cell"])
def test_adapter_writes_provenance(tmp_path, data_type):
    import anndata as ad

    from lobster.core.adapters.transcriptomics_adapter import TranscriptomicsAdapter

    counts = pd.DataFrame(
        np.arange(12).reshape(3, 4),
        index=["S1", "S2", "S3"],
        columns=["G1", "G2", "G3", "G4"],
    )
    obs = pd.DataFrame({"group": ["a", "b", "a"]}, index=counts.index)
    adapter = TranscriptomicsAdapter(data_type=data_type)

    adata = adapter.from_source(counts, obs_metadata=obs, transpose=False)

    record = adata.uns["provenance"]["adapter"]
    assert record["adapter"] == "TranscriptomicsAdapter"
    assert record["modality"] == adapter.get_modality_name()
    assert record["source"]["source"] == "DataFrame"
    assert record["source"]["data_type"] == data_type
    # Objects passed as options are named by type, never stored as their repr.
    assert record["processing_params"]["obs_metadata"] == "DataFrame"
    assert "group" not in str(record)
    path = tmp_path / "provenance.h5ad"
    adata.write_h5ad(path)
    assert ad.read_h5ad(path).uns["provenance"]["adapter"]["adapter"] == (
        "TranscriptomicsAdapter"
    )


def _write(tmp_path, table, name="table.csv"):
    path = tmp_path / name
    table.to_csv(path)
    return path


def _ensembl_table(genes_as_rows):
    genes = [f"ENSG{i:011d}" for i in range(30)]
    samples = [f"S{i}" for i in range(4)]
    table = pd.DataFrame(np.arange(120).reshape(30, 4), index=genes, columns=samples)
    return (table if genes_as_rows else table.T), samples, genes


@pytest.mark.parametrize("data_type", ["bulk", "single_cell"])
@pytest.mark.parametrize("genes_as_rows", [True, False])
def test_samples_in_rows_oriented_or_refused(tmp_path, data_type, genes_as_rows):
    from lobster.core.adapters.transcriptomics_adapter import TranscriptomicsAdapter

    table, samples, genes = _ensembl_table(genes_as_rows)
    path = _write(tmp_path, table)

    adata = TranscriptomicsAdapter(data_type=data_type).from_source(path)

    assert list(adata.obs_names) == samples
    assert list(adata.var_names) == genes
    info = adata.uns["transpose_info"]
    assert bool(info["transpose_applied"]) is genes_as_rows
    assert info["orientation_basis"] == "gene_ids"


@pytest.mark.parametrize("data_type", ["bulk", "single_cell"])
@pytest.mark.parametrize(
    "rows, columns",
    [
        ([f"GENE{i}" for i in range(30)], [f"S{i}" for i in range(4)]),
        ([f"ENSG{i:011d}" for i in range(30)], [f"ENSG{i:011d}" for i in range(4)]),
    ],
    ids=["neither", "both"],
)
def test_an_axis_that_cannot_be_told_is_refused(tmp_path, data_type, rows, columns):
    from lobster.core.adapters.transcriptomics_adapter import (
        OrientationRefusal,
        TranscriptomicsAdapter,
    )

    table = pd.DataFrame(
        np.arange(len(rows) * len(columns)).reshape(len(rows), len(columns)),
        index=rows,
        columns=columns,
    )
    path = _write(tmp_path, table)

    with pytest.raises(OrientationRefusal) as refused:
        TranscriptomicsAdapter(data_type=data_type).from_source(path)

    assert isinstance(refused.value, ValueError)
    assert isinstance(refused.value, ToolRefusal)
    assert isinstance(refused.value, ToolCallError)
    refusal = refused.value.reply
    assert refusal.refused
    percentage = 100 if rows[0].startswith("ENSG") else 0
    assert f"{percentage}% of row labels" in refusal.why
    assert f"{percentage}% of column labels" in refusal.why
    message = str(refused.value)
    assert "cannot tell which axis holds genes" in message
    assert "transpose" in message and "load_modality" in message
    assert repr(rows[0]) in message and repr(columns[0]) in message


@pytest.mark.parametrize("transpose", [True, False])
def test_an_explicit_transpose_is_kept_and_recorded(tmp_path, transpose):
    from lobster.core.adapters.transcriptomics_adapter import TranscriptomicsAdapter

    table = pd.DataFrame(
        np.arange(12).reshape(3, 4),
        index=["GENE0", "GENE1", "GENE2"],
        columns=["S0", "S1", "S2", "S3"],
    )
    path = _write(tmp_path, table)

    adata = TranscriptomicsAdapter(data_type="bulk").from_source(
        path, transpose=transpose
    )

    assert adata.shape == ((4, 3) if transpose else (3, 4))
    info = adata.uns["transpose_info"]
    assert bool(info["transpose_applied"]) is transpose
    assert info["orientation_basis"] == "explicit"
    import anndata as ad

    adata.write_h5ad(tmp_path / "oriented.h5ad")
    restored = ad.read_h5ad(tmp_path / "oriented.h5ad").uns["transpose_info"]
    assert bool(restored["transpose_applied"]) is transpose


def test_load_modality_refuses_an_axis_it_cannot_tell(tmp_path):
    # data_expert lives in lobster-research, which this package does not install
    pytest.importorskip("lobster.agents.data_expert.data_expert")
    from lobster.agents.data_expert.data_expert import data_expert

    rows = [f"GENE{i}" for i in range(30)]
    table = pd.DataFrame(
        np.arange(120).reshape(30, 4), index=rows, columns=[f"S{i}" for i in range(4)]
    )
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    path = _write(dm.workspace_path, table)
    tools = factory_tools(data_expert, "lobster.agents.data_expert.data_expert", dm)

    tool = apply_tool_contract(tools["load_modality"])
    args = {
        "modality_name": "bulk",
        "file_path": str(path),
        "adapter": "transcriptomics_bulk",
    }
    before = path.read_bytes()
    reply = tool.invoke(args)

    refusal = parse_tool_error(reply)
    assert refusal is not None and refusal.refused, reply
    assert "cannot tell which axis holds genes" in reply, reply
    assert "transpose=True" in refusal.next_step
    assert "transpose=False" in refusal.next_step
    assert "genes are rows" in refusal.next_step
    assert "genes are columns" in refusal.next_step
    assert "0% of row labels (first 'GENE0')" in refusal.why
    assert "0% of column labels (first 'S0')" in refusal.why
    assert "bulk" not in dm.list_modalities()
    assert path.read_bytes() == before

    retry = tool.invoke({**args, "transpose": True})
    assert parse_tool_error(retry) is None, retry
    loaded = dm.get_modality("bulk")
    assert loaded.obs_names.tolist() == table.columns.tolist()
    assert loaded.var_names.tolist() == table.index.tolist()
    np.testing.assert_array_equal(loaded.X, table.T.to_numpy())


def test_load_modality_service_orients_samples_in_rows(tmp_path):
    from lobster.services.data_management.modality_management_service import (
        ModalityManagementService,
    )

    table, samples, genes = _ensembl_table(genes_as_rows=False)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    path = _write(dm.workspace_path, table)

    adata, _, _ = ModalityManagementService(dm).load_modality(
        modality_name="bulk",
        file_path=str(path),
        adapter="transcriptomics_bulk",
        dataset_type="custom",
        validate=True,
    )

    assert list(adata.obs_names) == samples
    assert bool(adata.uns["transpose_info"]["transpose_applied"]) is False
