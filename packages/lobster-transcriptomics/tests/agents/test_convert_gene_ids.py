"""Gene identifier mapping preserves count totals and aligned feature metadata."""

import ast
import json
import re
import sys
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from lobster.agents.transcriptomics.transcriptomics_expert import transcriptomics_expert
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.tool_contract.protocol import parse_tool_error
from lobster.testing.provenance_replay import factory_tools, replay_ir

MODULE = "lobster.agents.transcriptomics.transcriptomics_expert"


def _array(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _session(
    tmp_path,
    monkeypatch,
    *,
    estimated=False,
    sparse_input=False,
    n_vars=100,
    excess=1,
    load_source=False,
):
    from lobster.core.runtime.data_manager import DataManagerV2

    genes = [f"ENSG{i:011d}.2" for i in range(n_vars)]
    values = np.arange(1, 3 * n_vars + 1, dtype=np.float64).reshape(3, n_vars)
    if estimated:
        values += 0.25
    matrix = sparse.csr_matrix(values) if sparse_input else values
    var = pd.DataFrame(
        {"stable": "coding", "nullable": np.nan, "conflicting": np.arange(n_vars)},
        index=genes,
    )
    adata = ad.AnnData(matrix, obs=pd.DataFrame(index=["s1", "s2", "s3"]), var=var)
    adata.layers["counts"] = matrix.copy()
    adata.layers["other_counts"] = (matrix * 4).astype(np.int64)
    if estimated:
        adata.uns["count_type"] = "estimated"
    adata.raw = adata.copy()
    seen = []

    class MyGene:
        def querymany(self, ids, **kwargs):
            seen.append((list(ids), kwargs))
            return {
                "out": [
                    {"query": gene, "symbol": "SYMA" if i <= excess else f"G{i}"}
                    for i, gene in enumerate(ids)
                ]
            }

    monkeypatch.setitem(sys.modules, "mygene", SimpleNamespace(MyGeneInfo=MyGene))
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    if load_source:
        path = tmp_path / "input.h5ad"
        adata.write_h5ad(path)
        dm.load_modality("bulk", path, adapter="transcriptomics_bulk")
    else:
        dm.modalities["bulk"] = adata
    tool = factory_tools(transcriptomics_expert, MODULE, dm)["convert_gene_identifiers"]
    return dm, tool, seen


def _result(dm, reply):
    match = re.search(r"\*\*New modality created\*\*: '([^']+)'", reply)
    assert match, reply
    return match[1], dm.get_modality(match[1])


@pytest.mark.parametrize("estimated", [False, True])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_duplicate_symbols_are_summed_and_replayed(
    tmp_path, monkeypatch, estimated, sparse_input
):
    dm, tool, _ = _session(
        tmp_path, monkeypatch, estimated=estimated, sparse_input=sparse_input
    )
    before = dm.modalities["bulk"].copy()
    answer = tool.invoke({"modality_name": "bulk"})
    _, result = _result(dm, answer)

    assert parse_tool_error(answer) is None, answer
    assert result.shape == (3, 99)
    assert result.var_names.tolist() == ["SYMA", *(f"G{i}" for i in range(2, 100))]
    assert result.var.iloc[0]["original_id"] == ";".join(before.var_names[:2])
    assert result.var["stable"].tolist() == ["coding"] * 99
    assert result.var["nullable"].isna().all()
    assert "conflicting" not in result.var.columns
    assert "conflicting" in answer
    original = _array(before.X)
    expected = np.column_stack((original[:, :2].sum(axis=1), original[:, 2:]))
    np.testing.assert_array_equal(_array(result.X), expected)
    for name in ("counts", "other_counts"):
        original = _array(before.layers[name])
        expected = np.column_stack((original[:, :2].sum(axis=1), original[:, 2:]))
        np.testing.assert_array_equal(_array(result.layers[name]), expected)
    assert result.raw.var_names.equals(result.var_names)
    assert "conflicting" not in result.raw.var.columns
    assert result.raw.var["nullable"].isna().all()
    assert result.raw.var.iloc[0]["original_id"] == result.var.iloc[0]["original_id"]
    np.testing.assert_array_equal(_array(result.raw.X), _array(result.X))
    if estimated:
        assert result.uns["count_type"] == "estimated"
        assert result.X.dtype == np.float64
    if sparse_input:
        assert sparse.issparse(result.X)
        assert sparse.issparse(result.layers["counts"])
    activity = next(
        a for a in dm.provenance.activities if a["type"] == "convert_gene_identifiers"
    )
    ir = AnalysisStep.from_dict(activity["ir"])
    assert ir.parameters["n_groups_collapsed"] == 1
    assert ir.parameters["n_rows_before"] == 100
    assert ir.parameters["n_rows_after"] == 99
    assert ir.parameters["dropped_var_columns"] == ["conflicting"]
    assert ir.parameters["mapping"][before.var_names[0]] == "SYMA"
    replayed = replay_ir(ir, adata=before.copy())["adata"]
    assert replayed.var_names.equals(result.var_names)
    np.testing.assert_array_equal(_array(replayed.X), _array(result.X))
    np.testing.assert_array_equal(
        _array(replayed.layers["counts"]), _array(result.layers["counts"])
    )
    np.testing.assert_array_equal(_array(replayed.raw.X), _array(result.raw.X))


@pytest.mark.parametrize(
    "problem, reason",
    [
        ("logged", "counts"),
        ("estimated_logged", "counts"),
        ("unlabelled_fractional", "counts"),
        ("normalization_marker", "counts"),
        ("estimated_normalized_layer", "other_counts"),
        ("fractional_layer", "other_counts"),
        ("negative_layer", "other_counts"),
        ("nonfinite_layer", "other_counts"),
        ("varm", "varm"),
        ("varp", "varp"),
        ("raw_features", "raw"),
        ("raw_labels", "raw"),
        ("raw_logged", "raw"),
    ],
)
def test_unsafe_collapses_refuse_before_changes(tmp_path, monkeypatch, problem, reason):
    dm, tool, _ = _session(
        tmp_path,
        monkeypatch,
        estimated=problem in {"estimated_logged", "estimated_normalized_layer"},
    )
    adata = dm.modalities["bulk"]
    if problem == "normalization_marker":
        adata.X = np.zeros(adata.shape)
        adata.layers["counts"] = adata.X.copy()
        adata.raw = adata.copy()
        adata.uns["normalization"] = {"method": "log1p"}
    elif problem in {"logged", "estimated_logged", "unlabelled_fractional"}:
        adata.X = np.log1p(_array(adata.X))
        if problem != "unlabelled_fractional":
            adata.uns["log1p"] = {"base": None}
    elif problem == "estimated_normalized_layer":
        adata.layers["other_counts"] = np.log1p(_array(adata.layers["other_counts"]))
    elif problem.endswith("layer"):
        layer = _array(adata.layers["other_counts"]).astype(np.float64, copy=True)
        layer[0, 0] = {
            "fractional_layer": 0.5,
            "negative_layer": -1,
            "nonfinite_layer": np.inf,
        }[problem]
        adata.layers["other_counts"] = layer
    elif problem == "varm":
        adata.varm["loadings"] = np.ones((adata.n_vars, 2))
    elif problem == "varp":
        adata.varp["similarity"] = sparse.eye(adata.n_vars, format="csr")
    elif problem == "raw_features":
        adata.raw = ad.AnnData(
            np.ones((adata.n_obs, adata.n_vars + 1)),
            obs=adata.obs.copy(),
            var=pd.DataFrame(index=[*adata.var_names, "extra"]),
        )
    elif problem == "raw_labels":
        raw = adata.raw.to_adata()
        raw.var_names = [*raw.var_names[:-1], "extra"]
        adata.raw = raw
    elif problem == "raw_logged":
        raw = adata.raw.to_adata()
        raw.X = np.log1p(_array(raw.X))
        adata.raw = raw
    before = adata.copy()

    answer = tool.invoke({"modality_name": "bulk"})
    refusal = parse_tool_error(answer)

    assert refusal is not None and refusal.refused, answer
    assert reason in refusal.why.lower(), answer
    assert dm.modalities["bulk"] is adata
    assert adata.var_names.equals(before.var_names)
    pd.testing.assert_frame_equal(adata.var, before.var)
    np.testing.assert_array_equal(_array(adata.X), _array(before.X))
    assert not dm.provenance.activities


@pytest.mark.parametrize(
    "n_vars, excess, refused",
    [(100, 1, False), (99, 1, True), (10000, 50, False), (10000, 51, True)],
)
def test_duplicate_excess_limits_keep_first(
    tmp_path, monkeypatch, n_vars, excess, refused
):
    dm, tool, _ = _session(tmp_path, monkeypatch, n_vars=n_vars, excess=excess)
    before = dm.modalities["bulk"]
    answer = tool.invoke({"modality_name": "bulk"})
    failure = parse_tool_error(answer)

    assert (failure is not None and failure.refused) is refused, answer
    if refused:
        assert "source_type" in failure.next_step, answer
        assert all(value in answer for value in ("ensembl", "symbol", "entrez"))
        assert dm.modalities["bulk"] is before
        assert not dm.provenance.activities
    else:
        _, result = _result(dm, answer)
        assert result.n_vars == n_vars - excess


def test_cell_renders_recorded_values_as_literals(tmp_path, monkeypatch):
    dm, tool, _ = _session(tmp_path, monkeypatch)
    tool.invoke({"modality_name": "bulk"})
    activity = next(
        a for a in dm.provenance.activities if a["type"] == "convert_gene_identifiers"
    )
    ir = AnalysisStep.from_dict(activity["ir"])
    hostile = 'x")\n__import__("os").getcwd()  # {{ 7 * 191 }}'
    code = ir.render(n_rows_before=hostile, mapping={hostile: hostile}, species=hostile)
    tree = ast.parse(code)
    assert "1337" not in code
    assert [type(node).__name__ for node in tree.body] == ["If", "Assign"]
    assert ast.literal_eval(tree.body[0].test.comparators[0]) == hostile
    call = tree.body[1].value
    assert ast.literal_eval(call.args[1]) == {hostile: hostile}
    assert {k.arg: ast.literal_eval(k.value) for k in call.keywords}[
        "species"
    ] == hostile


def test_species_argument_preserves_the_human_default(tmp_path, monkeypatch):
    _, tool, seen = _session(tmp_path, monkeypatch, excess=0)
    tool.invoke({"modality_name": "bulk"})
    assert seen[-1][1]["species"] == "human"
    tool.invoke({"modality_name": "bulk", "source_type": "ensembl", "species": "mouse"})
    assert seen[-1][1]["species"] == "mouse"


@pytest.mark.parametrize("overflow", ["integer", "estimated"])
def test_count_sum_overflow_refuses_without_changes(tmp_path, monkeypatch, overflow):
    dm, tool, _ = _session(
        tmp_path, monkeypatch, n_vars=1000, excess=2, estimated=overflow == "estimated"
    )
    adata = dm.modalities["bulk"]
    values = np.zeros(
        adata.shape, dtype=np.int64 if overflow == "integer" else np.float64
    )
    values[:, :3] = np.iinfo(np.int64).max if overflow == "integer" else 1e308
    adata.X = values
    adata.layers["counts"] = values.copy()
    adata.raw = adata.copy()
    before = adata.copy()

    answer = tool.invoke({"modality_name": "bulk"})
    failure = parse_tool_error(answer)

    assert failure is not None and failure.refused, answer
    assert "numeric range" in failure.why or "finite" in failure.why
    assert dm.modalities["bulk"] is adata
    np.testing.assert_array_equal(adata.X, before.X)
    assert adata.var_names.equals(before.var_names)
    assert not dm.provenance.activities


def test_one_to_one_rename_preserves_prepared_data(tmp_path, monkeypatch):
    dm, tool, _ = _session(tmp_path, monkeypatch, excess=0)
    adata = dm.modalities["bulk"]
    adata.X = np.log1p(_array(adata.X))
    adata.uns["log1p"] = {"base": None}
    adata.layers["logged"] = adata.X.copy()
    adata.varm["loadings"] = np.ones((adata.n_vars, 2))
    adata.varp["similarity"] = sparse.eye(adata.n_vars, format="csr")
    adata.raw = ad.AnnData(
        np.ones((adata.n_obs, adata.n_vars + 1)),
        obs=adata.obs.copy(),
        var=pd.DataFrame(index=[*adata.var_names, "extra"]),
    )
    before = adata.copy()
    answer = tool.invoke({"modality_name": "bulk"})
    _, result = _result(dm, answer)

    assert parse_tool_error(answer) is None, answer
    assert result.var_names[0] == "SYMA"
    assert result.n_vars == before.n_vars
    assert result.var["original_id"].tolist() == before.var_names.tolist()
    pd.testing.assert_frame_equal(
        result.var[before.var.columns].reset_index(drop=True),
        before.var.reset_index(drop=True),
    )
    np.testing.assert_array_equal(_array(result.X), _array(before.X))
    for name in ("counts", "other_counts", "logged"):
        np.testing.assert_array_equal(
            _array(result.layers[name]), _array(before.layers[name])
        )
    np.testing.assert_array_equal(result.varm["loadings"], before.varm["loadings"])
    np.testing.assert_array_equal(
        _array(result.varp["similarity"]), _array(before.varp["similarity"])
    )
    assert result.raw.var_names.equals(before.raw.var_names)
    np.testing.assert_array_equal(_array(result.raw.X), _array(before.raw.X))


@pytest.mark.parametrize("collision", [False, True])
def test_conversion_preserves_source_and_names_a_distinct_result(
    tmp_path, monkeypatch, collision
):
    dm, tool, _ = _session(tmp_path, monkeypatch)
    original = dm.get_modality("bulk")
    before = original.copy()
    if collision:
        dm.modalities["bulk_converted"] = original.copy()
    occupied = dm.get_modality("bulk_converted") if collision else None

    reply = tool.invoke({"modality_name": "bulk"})

    name, result = _result(dm, reply)
    assert name == ("bulk_converted_2" if collision else "bulk_converted")
    assert dm.get_modality("bulk") is original
    np.testing.assert_array_equal(original.X, before.X)
    np.testing.assert_array_equal(original.layers["counts"], before.layers["counts"])
    np.testing.assert_array_equal(original.raw.X, before.raw.X)
    pd.testing.assert_frame_equal(original.obs, before.obs)
    pd.testing.assert_frame_equal(original.var, before.var)
    assert result.n_vars == 99
    if collision:
        assert dm.get_modality("bulk_converted") is occupied
        np.testing.assert_array_equal(occupied.X, before.X)
    activity = next(
        a for a in dm.provenance.activities if a["type"] == "convert_gene_identifiers"
    )
    assert activity["parameters"]["modality_name"] == "bulk"
    assert activity["parameters"]["result_modality_name"] == name
    assert [entity["name"] for entity in activity["inputs"]] == ["bulk"]
    assert [entity["name"] for entity in activity["outputs"]] == [name]
    assert activity["stored_modalities"] == [{"name": name, "parent": "bulk"}]


def test_exported_notebook_binds_the_converted_result(tmp_path, monkeypatch):
    from lobster.core.notebooks.exporter import NotebookExporter

    monkeypatch.chdir(tmp_path)
    dm, tool, _ = _session(tmp_path, monkeypatch, load_source=True)
    before = dm.get_modality("bulk").copy()
    source = tmp_path / "input.h5ad"
    reply = tool.invoke({"modality_name": "bulk"})
    name, result = _result(dm, reply)
    expected = result.copy()
    dm.save_modality(name, f"{name}.h5ad")
    exporter = NotebookExporter(dm.provenance, dm)
    notebook = json.loads(exporter.export("converted_result").read_text())
    assert exporter.outdated_steps == []
    namespace = {"input_data": str(source), "output_prefix": str(tmp_path / "replay")}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        exec(compile(code, "<converted-result-notebook>", "exec"), namespace)  # nosec B102 # runs code the test generated itself
        if "parameters" in cell.get("metadata", {}).get("tags", []):
            namespace.update(
                input_data=str(source), output_prefix=str(tmp_path / "replay")
            )
    replayed = namespace["adata"]
    assert name in str(namespace["output_path"])
    saved = ad.read_h5ad(namespace["output_path"])
    assert list(saved.var_names) == list(expected.var_names)
    np.testing.assert_array_equal(_array(saved.X), _array(expected.X))
    assert list(replayed.var_names) == list(expected.var_names)
    np.testing.assert_array_equal(_array(replayed.X), _array(expected.X))
    np.testing.assert_array_equal(
        _array(replayed.layers["counts"]), _array(expected.layers["counts"])
    )
    np.testing.assert_array_equal(_array(dm.get_modality("bulk").X), _array(before.X))
    assert dm.get_modality("bulk").var_names.equals(before.var_names)


def test_missing_mygene_is_a_refusal(tmp_path, monkeypatch):
    dm, tool, seen = _session(tmp_path, monkeypatch)
    before = dm.get_modality("bulk").copy()
    monkeypatch.setitem(sys.modules, "mygene", None)
    answer = tool.invoke({"modality_name": "bulk"})
    failure = parse_tool_error(answer)
    assert failure is not None and failure.refused, answer
    assert "mygene" in failure.why.lower()
    assert "required dependency" in failure.why
    assert "Reinstall lobster-transcriptomics" in failure.next_step
    assert "pip install mygene" in failure.next_step
    assert "[gene-id]" not in failure.next_step
    assert not seen
    assert dm.list_modalities() == ["bulk"]
    np.testing.assert_array_equal(dm.get_modality("bulk").X, before.X)
    np.testing.assert_array_equal(
        dm.get_modality("bulk").layers["counts"], before.layers["counts"]
    )
    pd.testing.assert_frame_equal(dm.get_modality("bulk").var, before.var)
    assert not dm.provenance.activities
