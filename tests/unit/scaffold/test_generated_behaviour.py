"""Run generated tools and child factories, not just their rendered syntax."""

import importlib
import importlib.util
import sys
from unittest.mock import Mock

import anndata as ad
import numpy as np
import pytest

from lobster.agents.graph import _tools_of
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.scaffold import scaffold_agent
from lobster.testing import ToolContractTestMixin
from lobster.testing.contract_doubles import install_fake_models


@pytest.fixture
def generated(tmp_path, monkeypatch):
    package = scaffold_agent(
        name="repair_demo_expert",
        display_name="Repair Demo Expert",
        description="Example matrix operations",
        children=["repair_child_expert"],
        output_dir=tmp_path,
    )
    prefix = "lobster.agents.repair_demo"
    for name in list(sys.modules):
        if name == prefix or name.startswith(prefix + "."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(package))
    yield package
    for name in list(sys.modules):
        if name == prefix or name.startswith(prefix + "."):
            sys.modules.pop(name, None)


def _tools(tmp_path):
    module = importlib.import_module("lobster.agents.repair_demo.shared_tools")
    dm = DataManagerV2(workspace_path=tmp_path / "workspace")
    dm.log_tool_usage = Mock()
    return dm, {
        tool.name: apply_tool_contract(tool) for tool in module.create_shared_tools(dm)
    }


def test_generated_child_imports_and_has_its_own_tools(
    generated, tmp_path, monkeypatch
):
    install_fake_models(monkeypatch)
    parent = importlib.import_module("lobster.agents.repair_demo.repair_demo_expert")
    child = importlib.import_module("lobster.agents.repair_demo.repair_child_expert")
    dm = DataManagerV2(workspace_path=tmp_path / "work")
    parent_tools = _tools_of(parent.repair_demo_expert(dm))
    child_tools = _tools_of(child.repair_child_expert(dm))
    assert parent_tools and child_tools
    assert set(parent_tools).isdisjoint(child_tools)
    assert child.AGENT_CONFIG.supervisor_accessible is False


def test_generated_import_refuses_a_missing_file(generated, tmp_path):
    dm, tools = _tools(tmp_path)
    reply = tools["import_repair_demo_data"].invoke(
        {"file_path": str(tmp_path / "missing.h5ad")}
    )
    assert str(reply).startswith("Tool error (refused):")
    assert dm.list_modalities() == []
    dm.log_tool_usage.assert_not_called()


@pytest.mark.parametrize("reason", ["format", "collision"])
def test_generated_import_refuses_unsupported_inputs_without_logging(
    generated, tmp_path, reason
):
    dm, tools = _tools(tmp_path)
    path = tmp_path / ("example.csv" if reason == "format" else "example.h5ad")
    if reason == "format":
        path.write_text("not an H5AD file")
    else:
        ad.AnnData(np.ones((2, 3))).write_h5ad(path)
        dm.store_modality("example", ad.AnnData(np.zeros((2, 3))))
    reply = tools["import_repair_demo_data"].invoke({"file_path": str(path)})
    assert str(reply).startswith("Tool error (refused):")
    assert dm.list_modalities() == ([] if reason == "format" else ["example"])
    if reason == "collision":
        np.testing.assert_array_equal(dm.get_modality("example").X, np.zeros((2, 3)))
    dm.log_tool_usage.assert_not_called()


@pytest.mark.parametrize("reason", ["method", "empty", "existing"])
def test_generated_summary_refusals_do_not_mutate_or_log(generated, tmp_path, reason):
    dm, tools = _tools(tmp_path)
    values = np.ones((0 if reason == "empty" else 2, 3))
    adata = ad.AnnData(values)
    if reason == "existing":
        adata.var["repair_demo_mean"] = 7.0
    dm.store_modality("example", adata)
    before = dm.get_modality("example").copy()
    args = {"modality_name": "example"}
    if reason == "method":
        args["method"] = "unsupported"
    reply = tools["analyze_repair_demo"].invoke(args)
    assert str(reply).startswith("Tool error (refused):")
    after = dm.get_modality("example")
    np.testing.assert_array_equal(after.X, before.X)
    assert after.var.equals(before.var)
    dm.log_tool_usage.assert_not_called()


def test_generated_tools_record_executable_ir_and_the_agent(generated, tmp_path):
    dm, tools = _tools(tmp_path)
    values = np.arange(12, dtype=float).reshape(4, 3)
    path = tmp_path / "example.h5ad"
    ad.AnnData(values).write_h5ad(path)
    imported = tools["import_repair_demo_data"].invoke(
        {"file_path": str(path), "modality_name": "example"}
    )
    assert not str(imported).startswith("Tool error")
    np.testing.assert_array_equal(dm.get_modality("example").X, values)
    tools["assess_repair_demo_quality"].invoke({"modality_name": "example"})
    tools["analyze_repair_demo"].invoke({"modality_name": "example"})
    assert dm.log_tool_usage.call_count == 3
    for call in dm.log_tool_usage.call_args_list:
        assert call.kwargs["agent"] == "repair_demo_expert"
        ir = call.kwargs["ir"]
        code = ir.render()
        assert "# TODO" not in code
        namespace = {"adata": ad.AnnData(values.copy())}
        exec("\n".join(ir.imports) + "\n" + code, namespace)  # nosec B102 # runs code the test generated itself
        assert isinstance(namespace["adata"], ad.AnnData)
    np.testing.assert_allclose(
        dm.get_modality("example").var["repair_demo_mean"], values.mean(axis=0)
    )


def test_generated_quality_ir_executes_the_recorded_assessment(generated, tmp_path):
    dm, tools = _tools(tmp_path)
    dm.store_modality("example", ad.AnnData(np.ones((4, 3))))
    tools["assess_repair_demo_quality"].invoke({"modality_name": "example"})
    ir = dm.log_tool_usage.call_args.kwargs["ir"]
    code = ir.render()
    assert "# TODO" not in code
    namespace = {"adata": dm.get_modality("example").copy()}
    exec(code, namespace)  # nosec B102 # runs code the test generated itself
    assert namespace["quality_metrics"] == {"n_obs": 4, "n_vars": 3}


def test_generated_quality_records_its_canonical_agent(generated, tmp_path):
    dm, tools = _tools(tmp_path)
    dm.store_modality("example", ad.AnnData(np.ones((4, 3))))
    tools["assess_repair_demo_quality"].invoke({"modality_name": "example"})
    assert dm.log_tool_usage.call_args.kwargs["agent"] == "repair_demo_expert"


def test_generated_contract_requires_tools_and_uses_the_kit(generated):
    spec = importlib.util.spec_from_file_location(
        "repair_generated_contract", generated / "tests/test_contract.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    agent_contract = module.TestRepairDemoExpertContract()
    assert agent_contract.tools_required is True
    assert isinstance(
        module.TestRepairDemoExpertFigureContract(), ToolContractTestMixin
    )
    assert (generated / "tests/test_repair_child_expert_contract.py").is_file()
