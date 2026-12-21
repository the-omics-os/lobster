"""Chemistry tools distinguish invalid inputs from failed computations."""

import hashlib
import json
from unittest.mock import MagicMock

import anndata as ad
import numpy as np
import pytest

from lobster.agents.drug_discovery.cheminformatics_tools import (
    create_cheminformatics_tools,
)
from lobster.core.figures.export_guard import (
    MANAGED_EXPORT_MESSAGE,
    MANAGED_EXPORT_REASON,
)
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract import parse_tool_error
from lobster.core.tool_contract.apply import has_tool_contract


MOL_BLOCK = """ethanol
     RDKit          3D

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.5000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.0000    1.0000    1.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END
"""

TOOL_ARGS = [
    ("calculate_descriptors", {"smiles": "CCO"}),
    ("lipinski_check", {"smiles": "CCO"}),
    ("fingerprint_similarity", {"smiles_list": "CCO,CC"}),
    ("predict_admet", {"smiles": "CCO"}),
    ("prepare_molecule_3d", {"smiles": "CCO"}),
    ("cas_to_smiles", {"cas_numbers": "64-17-5"}),
    ("search_similar_compounds", {"smiles": "CCO"}),
    ("identify_binding_site", {"modality_name": "protein"}),
    ("compare_molecules", {"smiles_a": "CCO", "smiles_b": "CC"}),
]


def _ir(name):
    return AnalysisStep(
        operation=f"chemistry.{name}",
        tool_name=name,
        description="Computed a chemistry result.",
        library="test",
        code_template="result = {}",
        parameters={},
        imports=[],
        parameter_schema={},
    )


@pytest.fixture
def services():
    molecular, admet, pubchem, preparation = [MagicMock() for _ in range(4)]
    results = [
        (
            molecular.calculate_descriptors,
            "calculate_descriptors",
            {"formula": "C2H6O"},
        ),
        (molecular.lipinski_check, "lipinski_check", {"overall_pass": True}),  # nosec B105 # test value, not a credential
        (
            molecular.fingerprint_similarity,
            "fingerprint_similarity",
            {
                "similarity_matrix": [[1.0, 0.5], [0.5, 1.0]],
                "compound_ids": ["compound_0", "compound_1"],
                "n_compounds": 2,
                "mean_similarity": 0.5,
                "min_similarity": 0.5,
                "max_similarity": 0.5,
                "n_bits": 2048,
            },
        ),
        (
            admet.predict_admet,
            "predict_admet",
            {
                "overall_assessment": "acceptable",
                "n_flags": 1,
                "overall_flags": ["limited_bbb_permeability"],
            },
        ),
        (
            molecular.prepare_molecule_3d,
            "prepare_molecule_3d",
            {
                "mol_block": MOL_BLOCK,
                "num_atoms": 3,
                "num_heavy_atoms": 3,
                "n_conformers_generated": 1,
            },
        ),
        (
            preparation.cas_to_smiles,
            "cas_to_smiles",
            {
                "cas_to_smiles": {"64-17-5": "CCO"},
                "n_resolved": 1,
                "n_requested": 1,
            },
        ),
        (
            pubchem.search_by_similarity,
            "search_similar_compounds",
            {
                "n_results": 1,
                "compounds": [{"cid": 702, "molecular_weight": 46.07}],
            },
        ),
        (
            preparation.identify_binding_site,
            "identify_binding_site",
            {
                "center": [0, 0, 0],
                "n_residues": 1,
                "warnings": ["The geometric centre is not a binding pocket."],
            },
        ),
        (
            molecular.compare_molecules,
            "compare_molecules",
            {"tanimoto_similarity": 0.5},
        ),
    ]
    for method, name, stats in results:
        method.return_value = (None, stats, _ir(name))
    return molecular, admet, pubchem, preparation


@pytest.fixture
def manager(tmp_path):
    dm = MagicMock()
    dm.workspace_path = tmp_path
    dm.list_modalities.return_value = ["protein"]
    dm.get_modality.return_value = ad.AnnData(
        X=np.ones((1, 1)), uns={"pdb_content": "synthetic protein"}
    )
    return dm


@pytest.fixture
def tools(manager, services, monkeypatch):
    # Service doubles do not need an installed chemistry library.
    monkeypatch.setattr(
        "lobster.agents.drug_discovery.cheminformatics_tools.require_extra",
        lambda module, extra: None,
    )
    return {t.name: t for t in create_cheminformatics_tools(manager, *services)}


def test_all_failed_cas_requests_fail_before_provenance(tools, services, manager):
    services[3].cas_to_smiles.return_value = (
        None,
        {
            "n_resolved": 0,
            "n_requested": 1,
            "cas_to_smiles": {},
            "errors": {"64-17-5": "HTTP 429"},
        },
        _ir("cas_to_smiles"),
    )
    reply = tools["cas_to_smiles"].invoke({"cas_numbers": "64-17-5"})
    assert reply.startswith("Tool error (failed):")
    manager.log_tool_usage.assert_not_called()


def _call(bound, args):
    return bound.invoke(
        {"type": "tool_call", "id": "chem-call", "name": bound.name, "args": args}
    )


@pytest.mark.parametrize("name,args", TOOL_ARGS)
def test_every_tool_has_error_contract(tools, name, args):
    assert has_tool_contract(tools[name])


@pytest.mark.parametrize("name,args", TOOL_ARGS)
def test_activity_description_is_a_sentence(tools, manager, name, args):
    reply = _call(tools[name], args)
    assert reply.status == "success", reply.content
    call = manager.log_tool_usage.call_args
    description = call.kwargs.get("description")
    assert isinstance(description, str) and description.endswith(".")
    assert call.kwargs["ir"].tool_name == name
    assert len(call.args) == 2


@pytest.mark.parametrize("name,args", TOOL_ARGS[:5] + TOOL_ARGS[8:])
def test_missing_rdkit_is_a_refusal(tools, manager, monkeypatch, name, args):
    import importlib.util

    from lobster.agents.drug_discovery.guards import require_extra

    monkeypatch.setattr(
        "lobster.agents.drug_discovery.cheminformatics_tools.require_extra",
        require_extra,
    )
    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "rdkit" else original(name, *a),
    )
    reply = _call(tools[name], args)
    error = parse_tool_error(reply.content)
    assert reply.status == "error" and error is not None and error.refused
    assert "rdkit" in reply.content.lower() and "[chemistry]" in reply.content
    manager.log_tool_usage.assert_not_called()
    manager.store_modality.assert_not_called()


@pytest.mark.parametrize("threshold", [-1, 0, 101])
def test_similarity_threshold_refuses_before_request(
    tools, services, manager, threshold
):
    reply = _call(
        tools["search_similar_compounds"], {"smiles": "CCO", "threshold": threshold}
    )
    error = parse_tool_error(reply.content)
    assert reply.status == "error" and error is not None and error.refused
    assert "1" in error.why and "100" in error.why
    services[2].search_by_similarity.assert_not_called()
    manager.log_tool_usage.assert_not_called()


@pytest.mark.parametrize("threshold", [1, 85, 100])
def test_similarity_is_analysis_with_pubchem_fingerprint_provenance(
    tools, services, manager, threshold
):
    bound = tools["search_similar_compounds"]
    reply = _call(bound, {"smiles": "CCO", "threshold": threshold})
    assert reply.status == "success"
    assert "PubChem" in reply.content and "fingerprint" in reply.content
    assert "local" in reply.content and "702" in reply.content
    assert bound.metadata == {"categories": ["ANALYZE"], "provenance": True}
    assert bound.tags == ["ANALYZE"]
    assert bound.args["threshold"]["default"] == 85
    services[2].search_by_similarity.assert_called_once_with(
        "CCO", threshold=threshold, limit=20
    )
    assert (
        manager.log_tool_usage.call_args.kwargs["ir"].tool_name
        == "search_similar_compounds"
    )


@pytest.mark.parametrize("as_stats", [True, False])
def test_network_error_is_failure_not_input_refusal(tools, services, manager, as_stats):
    method = services[2].search_by_similarity
    if as_stats:
        method.return_value = (
            None,
            {"error": "PubChem request timed out"},
            _ir("search_similar_compounds"),
        )
    else:
        method.side_effect = ConnectionError("PubChem request timed out")
    reply = _call(tools["search_similar_compounds"], {"smiles": "CCO"})
    error = parse_tool_error(reply.content)
    assert reply.status == "error" and error is not None and error.kind == "failed"
    manager.log_tool_usage.assert_not_called()


@pytest.mark.parametrize("name,args", [TOOL_ARGS[0], TOOL_ARGS[3]])
def test_invalid_smiles_service_error_is_refused(tools, services, manager, name, args):
    from lobster.services.drug_discovery.admet_prediction_service import (
        ADMETPredictionError,
    )
    from lobster.services.drug_discovery.molecular_analysis_service import (
        MolecularAnalysisError,
    )

    method, error_type = (
        (services[1].predict_admet, ADMETPredictionError)
        if name == "predict_admet"
        else (services[0].calculate_descriptors, MolecularAnalysisError)
    )
    method.side_effect = error_type(
        "Invalid SMILES string: 'not-smiles'. Ensure valid chemical notation."
    )
    reply = _call(tools[name], args)
    error = parse_tool_error(reply.content)
    assert reply.status == "error" and error is not None and error.refused
    assert "SMILES" in reply.content
    manager.log_tool_usage.assert_not_called()


def test_analysis_error_is_failure_not_smiles_refusal(tools, services, manager):
    from lobster.services.drug_discovery.molecular_analysis_service import (
        MolecularAnalysisError,
    )

    services[0].calculate_descriptors.side_effect = MolecularAnalysisError(
        "Descriptor computation failed"
    )
    reply = _call(tools["calculate_descriptors"], {"smiles": "CCO"})
    error = parse_tool_error(reply.content)
    assert reply.status == "error" and error is not None and error.kind == "failed"
    manager.log_tool_usage.assert_not_called()


@pytest.mark.parametrize("as_stats", [True, False])
def test_failed_binding_site_is_not_logged(tools, services, manager, as_stats):
    if as_stats:
        services[3].identify_binding_site.return_value = (
            None,
            {"error": "Cannot read structure"},
            _ir("identify_binding_site"),
        )
    else:
        services[3].identify_binding_site.side_effect = RuntimeError(
            "Cannot read structure"
        )
    reply = _call(tools["identify_binding_site"], {"modality_name": "protein"})
    error = parse_tool_error(reply.content)
    assert reply.status == "error" and error is not None and error.kind == "failed"
    manager.log_tool_usage.assert_not_called()


def test_missing_modality_lists_loaded_names(tools, services, manager):
    reply = _call(tools["identify_binding_site"], {"modality_name": "absent"})
    error = parse_tool_error(reply.content)
    assert reply.status == "error" and error is not None and error.refused
    assert error.valid_values == ("protein",)
    services[3].identify_binding_site.assert_not_called()


def test_binding_site_requires_pdb_and_reports_service_warnings(
    tools, manager, services
):
    reply = tools["identify_binding_site"].invoke({"modality_name": "protein"})
    assert services[3].identify_binding_site.return_value[1]["warnings"][0] in reply
    manager.get_modality.return_value.uns.clear()
    manager.log_tool_usage.reset_mock()
    reply = _call(tools["identify_binding_site"], {"modality_name": "protein"})
    error = parse_tool_error(reply.content)
    assert reply.status == "error" and error is not None and error.refused
    assert "PDB" in reply.content
    manager.log_tool_usage.assert_not_called()


def test_admet_caveat_does_not_change_assessment(tools, services):
    reply = tools["predict_admet"].invoke({"smiles": "CCO"})
    assert "Overall: acceptable (1 flag(s))" in reply
    assert "BBB" in reply and "illustrative" in reply
    assert (
        "affect" in reply and "heuristic" in reply and "clinical suitability" in reply
    )
    assert (
        services[1].predict_admet.return_value[1]["overall_assessment"] == "acceptable"
    )


def test_prepare_keeps_modalities_unchanged_and_exports_structure(
    tmp_path, services, monkeypatch
):
    monkeypatch.setattr(
        "lobster.agents.drug_discovery.cheminformatics_tools.require_extra",
        lambda module, extra: None,
    )
    dm = DataManagerV2(workspace_path=tmp_path)
    source = ad.AnnData(X=np.array([[7.0]]), uns={"source": "unchanged"})
    dm.store_modality("protein", source)
    original = source.copy()
    tools = {t.name: t for t in create_cheminformatics_tools(dm, *services)}
    reply = _call(tools["prepare_molecule_3d"], {"smiles": "CCO"})
    assert reply.status == "success", reply.content
    assert dm.list_modalities() == ["protein"]
    np.testing.assert_array_equal(source.X, original.X)
    assert source.uns == original.uns and dm.get_modality("protein") is source
    activity = dm.provenance.activities[-1]
    assert isinstance(activity["description"], str)
    assert activity["ir"]["tool_name"] == "prepare_molecule_3d"
    assert tools["prepare_molecule_3d"].metadata == {
        "categories": ["UTILITY"],
        "provenance": True,
    }
    assert tools["prepare_molecule_3d"].tags == ["UTILITY"]
    digest = hashlib.md5(b"CCO", usedforsecurity=False).hexdigest()[:8]
    assert (tmp_path / "data" / f"molecule_{digest}.sdf").read_text() == MOL_BLOCK


def test_real_preparation_exports_conformer_without_loading_a_modality(tmp_path):
    Chem = pytest.importorskip("rdkit.Chem")
    from lobster.services.drug_discovery.molecular_analysis_service import (
        MolecularAnalysisService,
    )

    dm = DataManagerV2(workspace_path=tmp_path)
    tools = {
        t.name: t
        for t in create_cheminformatics_tools(
            dm, MolecularAnalysisService(), MagicMock(), MagicMock(), MagicMock()
        )
    }
    reply = _call(tools["prepare_molecule_3d"], {"smiles": "CCO", "n_conformers": 2})
    assert reply.status == "success", reply.content
    assert "Conformers generated: 2" in reply.content
    digest = hashlib.md5(b"CCO", usedforsecurity=False).hexdigest()[:8]
    mol_block = (tmp_path / "data" / f"molecule_{digest}.sdf").read_text()
    mol = Chem.MolFromMolBlock(mol_block, removeHs=False)
    assert mol is not None and mol.GetNumAtoms() == 9
    assert mol.GetConformer().Is3D()
    assert dm.list_modalities() == []
    activity = dm.provenance.activities[-1]
    assert activity["ir"]["operation"] == "rdkit.allchem.embed_molecule"
    assert isinstance(activity["description"], str)


def test_missing_molblock_does_not_store_or_log(tools, services, manager):
    services[0].prepare_molecule_3d.return_value[1]["mol_block"] = ""
    reply = _call(tools["prepare_molecule_3d"], {"smiles": "CCO"})
    error = parse_tool_error(reply.content)
    assert reply.status == "error" and error is not None and error.kind == "failed"
    manager.store_modality.assert_not_called()
    manager.log_tool_usage.assert_not_called()


def test_fingerprint_cache_keeps_full_result_and_sentence(tools, manager):
    reply = tools["fingerprint_similarity"].invoke({"smiles_list": "CCO,CC"})
    ref = manager.log_tool_usage.call_args.args[1]["result_ref"]
    payload = json.loads((manager.workspace_path / ref).read_text())["data"]
    assert payload["analysis"]["similarity_matrix"] == [[1.0, 0.5], [0.5, 1.0]]
    assert payload["coverage"] == "all 2x2, unsampled"
    assert payload["parameters"] == {
        "fingerprint": "morgan",
        "radius": 2,
        "n_bits": 2048,
    }
    assert "chem.similarity_heatmap" in reply
    manager.plot_manager.add_plot.assert_not_called()


def test_managed_fingerprint_cache_refuses_without_writes(tools, manager, tmp_path):
    target = tmp_path / "plots" / "saved_figure"
    target.mkdir(parents=True)
    (tmp_path / "metadata").symlink_to(target, target_is_directory=True)
    reply = tools["fingerprint_similarity"].invoke({"smiles_list": "CCO,CC"})
    assert reply == MANAGED_EXPORT_MESSAGE
    assert not list(target.iterdir())
    manager.log_tool_usage.assert_not_called()


def test_managed_sdf_is_skipped_without_modality_changes(tools, manager, tmp_path):
    digest = hashlib.md5(b"CCO", usedforsecurity=False).hexdigest()[:8]
    target = tmp_path / "plots" / "saved_figure" / "saved.sdf"
    target.parent.mkdir(parents=True)
    target.write_text("keep")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / f"molecule_{digest}.sdf").symlink_to(target)
    reply = tools["prepare_molecule_3d"].invoke({"smiles": "CCO"})
    assert reply.endswith(f"Structure file: not written ({MANAGED_EXPORT_REASON})")
    assert target.read_text() == "keep"
    manager.store_modality.assert_not_called()
