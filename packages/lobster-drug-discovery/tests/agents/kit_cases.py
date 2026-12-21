"""Offline contract recipes: real services, public replies and labelled synthetics."""

import ast
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.testing.contract_mixins import _dataset_digests
from lobster.testing.contract_kit import (
    RecordedResponse,
    RecordedResponseCase,
    Skip,
    SkipReason,
    ToolCase,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "recorded"
REPLIES = json.loads((FIXTURES / "kit_replies.json").read_text())
BRAF = "ENSG00000157764"
BRCA1 = "ENSG00000012048"
TUBB = "ENSG00000196230"
ETHANOL = "CCO"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
REFERENCE = "reference"
STRUCTURE = "structure"
SCREEN = "combination_screen"
EVIDENCE = {"genetic_association": 0.8, "known_drug": 0.6}
SCORE_ARGS = {"gene_symbol": "BRAF", "evidence": json.dumps(EVIDENCE)}
SYNERGY_ARGS = {"effect_a": 0.2, "effect_b": 0.3, "effect_ab": 0.8}
MATRIX_ARGS = {
    "modality_name": SCREEN,
    "drug_a_col": "dose_a",
    "drug_b_col": "dose_b",
    "response_col": "response",
}
MATRIX_WRITES = (
    "obs:synergy_score",
    "obs:expected_effect",
    "obs:synergy_classification",
    "obs:synergy_model",
)

# Synthetic PDB geometry: four protein alpha carbons and a water, not a pocket.
MINI_PDB = """\
ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 20.00           C
ATOM      2  CA  GLY A   2      12.000  10.000  10.000  1.00 20.00           C
ATOM      3  CA  SER A   3      14.000  10.500  10.000  1.00 20.00           C
ATOM      4  CA  THR A   4      16.000  11.000  10.000  1.00 20.00           C
HETATM    5  O   HOH A 101      11.000  11.000  10.500  1.00 20.00           O
END
"""


def setup_reference(dm, mp):
    """A loaded sentinel makes a read-only call prove it kept real data."""
    dm.store_modality(
        REFERENCE,
        ad.AnnData(
            X=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            obs=pd.DataFrame({"batch": ["a", "b"]}, index=["sample_1", "sample_2"]),
        ),
    )
    dm._kit_reference_digest = _dataset_digests(dm)[REFERENCE]
    # Keep retry/poll logic intact, but do not spend wall time on recorded replies.
    mp.setattr("time.sleep", lambda seconds: None)


def setup_structure(dm, mp):
    setup_reference(dm, mp)
    dm.store_modality(
        STRUCTURE,
        ad.AnnData(X=np.zeros((1, 1), dtype=np.float32), uns={"pdb_content": MINI_PDB}),
    )


def setup_screen(dm, mp):
    setup_reference(dm, mp)
    obs = pd.DataFrame(
        {
            "dose_a": [0.0, 1.0, 0.0, 1.0],
            "dose_b": [0.0, 0.0, 1.0, 1.0],
            "response": [0.0, 0.2, 0.3, 0.8],
        },
        index=["control", "a_only", "b_only", "combination"],
    )
    dm.store_modality(
        SCREEN, ad.AnnData(X=np.arange(8, dtype=float).reshape(4, 2), obs=obs)
    )


def assert_reference(dm, extra=()):
    assert set(dm.list_modalities()) == {REFERENCE, *extra}
    assert _dataset_digests(dm)[REFERENCE] == dm._kit_reference_digest
    reference = dm.get_modality(REFERENCE)
    np.testing.assert_array_equal(reference.X, [[1, 2], [3, 4]])
    assert reference.obs["batch"].tolist() == ["a", "b"]


def assert_ir(dm, tool_name, parameters, *, index=-1):
    records = [a for a in dm.provenance.activities if a["type"] == tool_name]
    assert records, f"{tool_name} recorded no activity"
    record = records[index]
    assert record["description"] and isinstance(record["description"], str)
    ir = AnalysisStep.from_dict(record["ir"])
    assert ir.operation and ir.output_entities
    for key, value in parameters.items():
        assert key in ir.parameters, f"IR lost {key}: {ir.parameters}"
        assert ir.parameters[key] == value, (key, ir.parameters, value)
    ast.parse(ir.render())
    return record, ir


def number_after(reply, label):
    match = re.search(re.escape(label) + r"\s*([+-]?\d+(?:\.\d+)?)", str(reply))
    assert match, f"No numeric value for {label!r}: {reply}"
    return float(match.group(1))


def checked(tool_name, parameters, *facts, extra=()):
    """Check scientific facts plus the actual logged IR, not a success marker."""

    def check(reply, dm):
        assert_reference(dm, extra)
        assert_ir(dm, tool_name, parameters)
        for fact in facts:
            assert fact in str(reply), f"Missing result {fact!r}: {reply}"

    return check


def response(key, url):
    return RecordedResponse(url, json.dumps(REPLIES[key]))


def public_response(filename, url=r"opentargets\.org/.*/graphql"):
    return RecordedResponse(url, FIXTURES / filename)


def check_score(reply, dm):
    checked("score_drug_target", {"evidence_dict": EVIDENCE})(reply, dm)
    assert number_after(reply, "Overall score:") == pytest.approx(0.39)
    assert "expression_specificity, pathogenicity, literature" in str(reply)


def synergy_check(model="bliss"):
    def check(reply, dm):
        checked("score_drug_synergy", SYNERGY_ARGS)(reply, dm)
        reference = 0.44 if model == "bliss" else 0.3
        label = "Expected:" if model == "bliss" else "HSA reference:"
        assert number_after(reply, label) == pytest.approx(reference)
        assert number_after(reply, "Observed:") == pytest.approx(0.8)
        assert number_after(reply, "Excess effect:") == pytest.approx(0.8 - reference)
        assert "SYNERGISTIC" in str(reply)

    return check


def matrix_check(model="bliss"):
    def check(reply, dm):
        name = f"{SCREEN}_synergy_scored"
        assert_reference(dm, (SCREEN, name))
        original = dm.get_modality(SCREEN)
        result = dm.get_modality(name)
        np.testing.assert_array_equal(result.X, original.X)
        pd.testing.assert_frame_equal(result.obs[original.obs.columns], original.obs)
        added = set(result.obs.columns) - set(original.obs.columns)
        assert added == {key.split(":")[1] for key in MATRIX_WRITES}
        expected = 0.44 if model == "bliss" else 0.3
        np.testing.assert_allclose(
            result.obs["expected_effect"], [np.nan] * 3 + [expected], equal_nan=True
        )
        np.testing.assert_allclose(
            result.obs["synergy_score"], [np.nan] * 3 + [0.8 - expected], equal_nan=True
        )
        assert result.obs["synergy_classification"].tolist() == [
            "",
            "",
            "",
            "synergistic",
        ]
        assert result.obs["synergy_model"].tolist() == [model] * 4
        assert number_after(reply, "Observations:") == 4
        assert number_after(reply, "Combination points:") == 1
        assert number_after(reply, "Mean synergy score:") == pytest.approx(
            0.8 - expected
        )
        assert_ir(
            dm,
            "combination_matrix",
            {
                **{k: v for k, v in MATRIX_ARGS.items() if k != "modality_name"},
                "model": model,
            },
        )

    return check


def check_variant_comparison(reply, dm):
    checked("compare_variant_sequences", {"wt_length": 5, "mutations": ["K2A", "T3S"]})(
        reply, dm
    )
    assert number_after(reply, "Sequence length:") == 5
    assert "MW diff: -57.1 Da" in str(reply)
    assert "MW diff: -14.0 Da" in str(reply)
    assert "Net charge: +1 -> +0 (diff: -1)" in str(reply)


def check_mutation_summary(reply, dm):
    assert_reference(dm)
    assert not dm.provenance.activities
    assert "3 input entries, 2 unique positions" in str(reply)
    assert "Positions 12-12: G12D, G12V" in str(reply)
    assert "WT residue counts in input: G(2), V(1)" in str(reply)


def check_status(reply, dm):
    assert_reference(dm)
    assert str(reply) == f"Drug discovery workspace modalities: {REFERENCE}"
    assert not dm.provenance.activities


def drug_local_cases():
    return [
        ToolCase("score_drug_target", SCORE_ARGS, setup_reference, check_score),
        ToolCase("check_drug_discovery_status", {}, setup_reference, check_status),
        ToolCase("score_drug_synergy", SYNERGY_ARGS, setup_reference, synergy_check()),
        ToolCase(
            "score_drug_synergy",
            {**SYNERGY_ARGS, "model": "hsa"},
            setup_reference,
            synergy_check("hsa"),
            label="single_point_hsa",
        ),
        ToolCase(
            "combination_matrix",
            MATRIX_ARGS,
            setup_screen,
            matrix_check(),
            writes=MATRIX_WRITES,
        ),
        ToolCase(
            "combination_matrix",
            {**MATRIX_ARGS, "model": "hsa"},
            setup_screen,
            matrix_check("hsa"),
            label="matrix_hsa",
            writes=MATRIX_WRITES,
        ),
        ToolCase(
            "compare_variant_sequences",
            {"wt_sequence": "MKTAY", "mutations": "K2A,T3S"},
            setup_reference,
            check_variant_comparison,
        ),
        ToolCase(
            "summarize_mutation_list",
            {"mutations": "V600E,G12D,G12V"},
            setup_reference,
            check_mutation_summary,
        ),
    ]


ESM2 = "facebook/esm2_t6_8M_UR50D"
ESM2_REVISION = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"
PLM_ARGS = {
    "predict_mutation_effect": {"sequence": "MKTAY", "mutations": "K2A"},
    "extract_protein_embedding": {"sequence": "MKTAY"},
}


def missing_plm_dependency():
    return next(
        (
            name
            for name in ("torch", "transformers")
            if importlib.util.find_spec(name) is None
        ),
        "",
    )


def plm_skips():
    """Without torch or transformers both tools must refuse and name the package."""
    dependency = missing_plm_dependency()
    if not dependency:
        return {}
    return {
        name: Skip(
            SkipReason.OPTIONAL_DEPENDENCY,
            f"Protein model requires {dependency}.",
            dependency=dependency,
            args=args,
            setup=setup_reference,
        )
        for name, args in PLM_ARGS.items()
    }


def setup_fill_mask(dm, mp):
    """ESM2 fill-mask stand-in with fixed probabilities, so no model is downloaded."""
    setup_reference(dm, mp)
    masked = []

    def pipeline(task, model=None, **kwargs):
        assert (task, model) == ("fill-mask", ESM2), (task, model)

        def fill_mask(sequence, top_k=5):
            masked.append(sequence)
            return [{"token_str": "K", "score": 0.5}, {"token_str": "A", "score": 0.05}]  # nosec B105 # test value, not a credential

        return fill_mask

    mp.setattr("transformers.pipeline", pipeline)
    dm._kit_masked = masked


def check_mutation_effect(reply, dm):
    checked(
        "predict_mutation_effect",
        {"sequence_length": 5, "mutations": ["K2A"], "model": "esm2"},
    )(reply, dm)
    assert dm._kit_masked == ["M<mask>TAY"]
    # log(0.05 / 0.5) = -2.3026: the mutant is ten times less likely, so deleterious.
    assert "K2A: WT=0.5000, MT=0.0500, log(MT/WT)=-2.3026 [deleterious]" in str(reply)


def setup_esm_embedding(dm, mp):
    """ESM2 tokenizer and model stand-ins: BOS, five residue states and EOS."""
    import torch

    setup_reference(dm, mp)
    # Residue i has state [i, 2i, 0, -i]; BOS and EOS are 100s, which the mean must leave out.
    states = [[100.0] * 4] + [[i, 2 * i, 0.0, -i] for i in range(1, 6)] + [[100.0] * 4]
    hidden = torch.tensor([states])

    class Tokenizer:
        @staticmethod
        def from_pretrained(name, revision=None):
            assert (name, revision) == (ESM2, ESM2_REVISION), (name, revision)
            return lambda sequence, **kwargs: {
                "input_ids": torch.zeros((1, len(sequence) + 2), dtype=torch.long)
            }

    class Model:
        @staticmethod
        def from_pretrained(name, revision=None):
            assert (name, revision) == (ESM2, ESM2_REVISION), (name, revision)
            return lambda input_ids: SimpleNamespace(last_hidden_state=hidden)

    mp.setattr("transformers.AutoTokenizer", Tokenizer)
    mp.setattr("transformers.AutoModel", Model)


def check_embedding(reply, dm):
    checked("extract_protein_embedding", {"sequence_length": 5, "model": "esm2"})(
        reply, dm
    )
    # Mean over residues 1-5 of [i, 2i, 0, -i] is [3, 6, 0, -3].
    assert number_after(reply, "Embedding dimension:") == 4
    assert number_after(reply, "Mean:") == pytest.approx(1.5)
    assert number_after(reply, "Std:") == pytest.approx(3.872983, abs=1e-6)
    assert number_after(reply, "Min:") == pytest.approx(-3.0)
    assert number_after(reply, "Max:") == pytest.approx(6.0)
    assert "First 5 values: [3.0000, 6.0000, 0.0000, -3.0000...]" in str(reply)


def plm_cases():
    """With torch and transformers present the tools run, on stand-in models."""
    if missing_plm_dependency():
        return []
    return [
        ToolCase(
            "predict_mutation_effect",
            PLM_ARGS["predict_mutation_effect"],
            setup_fill_mask,
            check_mutation_effect,
        ),
        ToolCase(
            "extract_protein_embedding",
            PLM_ARGS["extract_protein_embedding"],
            setup_esm_embedding,
            check_embedding,
        ),
    ]


def check_databases(reply, dm):
    assert_reference(dm)
    assert not dm.provenance.activities
    for database in ("ChEMBL", "Open Targets", "PubChem"):
        assert f"{database}: Reachable (HTTP 200)" in str(reply)


def check_rank(reply, dm):
    checked("rank_targets", {"n_targets": 1}, "1. BRAF: 0.818")(reply, dm)
    assert number_after(reply, "Targets ranked:") == 1
    assert "expression_specificity: not measured" in str(reply).replace(" / ", ": ")


def check_candidates(reply, dm):
    assert_reference(dm)
    records = [
        a for a in dm.provenance.activities if a["type"] == "compare_drug_candidates"
    ]
    assert len(records) == 2
    for index, identifier in enumerate(("CHEMBL25", "CHEMBL1229517")):
        assert_ir(
            dm,
            "compare_drug_candidates",
            {"chembl_id": identifier, "target_chembl_id": None},
            index=index,
        )
    text = str(reply)
    assert (
        "CHEMBL25: Best IC50 (nM): 50; 2 comparable; 1 censored bounds; 1 not comparable (ug.mL-1)"
        in text
    )
    assert "CHEMBL1229517: Best IC50 (nM): 20; 1 comparable" in text


def drug_recorded_cases():
    ot = r"opentargets\.org/.*/graphql"
    activity = response("aspirin_activity", r"molecule_chembl_id=CHEMBL25(?:&|$)")
    cases = [
        RecordedResponseCase(
            "search_drug_targets",
            {"query": BRAF, "limit": 1},
            setup_reference,
            checked(
                "search_drug_targets",
                {"ensembl_id": BRAF, "disease_id": None, "limit": 1},
                "Returned 1 of 2928",
                "cardiofaciocutaneous syndrome: 0.877",
                "0.9441994301206501",
            ),
            [response("target_associations", ot)],
        ),
        RecordedResponseCase(
            "rank_targets",
            {"gene_list": BRAF},
            setup_reference,
            check_rank,
            [public_response("opentargets_score_braf.json")],
        ),
        RecordedResponseCase(
            "search_compounds",
            {"query": "aspirin", "limit": 1},
            setup_reference,
            checked(
                "search_compounds",
                {"query": "aspirin", "limit": 1},
                "1 compounds",
                "CHEMBL25: ASPIRIN; phase 4; MW 180.16",
                ASPIRIN,
            ),
            [response("compound_search", r"chembl/.*/molecule/search\.json")],
        ),
        RecordedResponseCase(
            "get_compound_bioactivity",
            {"chembl_id": "CHEMBL25"},
            setup_reference,
            checked(
                "get_compound_bioactivity",
                {"chembl_id": "CHEMBL25", "target_chembl_id": None},
                "4 records; all 4 activities",
                "IC50 = 0.05 uM",
                "IC50 > 1 nM",
                "IC50 = 0.001 ug.mL-1",
            ),
            [activity],
        ),
        RecordedResponseCase(
            "get_target_compounds",
            {"target_chembl_id": "CHEMBL203", "limit": 8},
            setup_reference,
            checked(
                "get_target_compounds",
                {"target_chembl_id": "CHEMBL203", "activity_type": "IC50", "limit": 8},
                "8 unique compounds from 8 measurements",
                "CHEMBL68920: Best IC50: 41.0 nM",
                "CHEMBL69960: Best IC50: 170.0 nM",
            ),
            [
                public_response(
                    "evidence_chembl203_binding_ic50_nm.json",
                    r"chembl/.*/activity\.json",
                )
            ],
        ),
        RecordedResponseCase(
            "get_compound_properties",
            {"identifier": "aspirin"},
            setup_reference,
            checked(
                "get_compound_properties",
                {"identifier": "aspirin", "id_type": "name"},
                "cid: 2244",
                "molecular_formula: C9H8O4",
                "molecular_weight: 180.16",
                "'n_violations': 0",
                "'compliant': True",
            ),
            [response("pubchem_aspirin", r"pubchem\.ncbi\.nlm\.nih\.gov/.*/property/")],
        ),
        RecordedResponseCase(
            "get_drug_indications",
            {"chembl_id": "CHEMBL25"},
            setup_reference,
            checked(
                "get_drug_indications",
                {"chembl_id": "CHEMBL25", "limit": 25},
                "max_clinical_stage: APPROVAL",
                "n_indications: 1",
                "hypertension",
                "Cyclooxygenase inhibitor",
            ),
            [response("indications", ot)],
        ),
        RecordedResponseCase(
            "list_available_databases",
            {},
            setup_reference,
            check_databases,
            [
                response("compound_search", r"ebi\.ac\.uk/chembl/"),
                response("target_associations", ot),
                response("pubchem_aspirin", r"pubchem\.ncbi\.nlm\.nih\.gov/"),
            ],
        ),
        RecordedResponseCase(
            "get_drug_safety_profile",
            {"target_id": BRCA1},
            setup_reference,
            checked(
                "get_drug_safety_profile",
                {"target_id": BRCA1},
                "Risk level: LOW",
                "Safety events: 0",
                "absent evidence",
            ),
            [public_response("opentargets_safety_brca1.json")],
        ),
        RecordedResponseCase(
            "assess_clinical_tractability",
            {"target_id": TUBB},
            setup_reference,
            checked(
                "assess_clinical_tractability",
                {"target_id": TUBB},
                "small molecule: 4/8",
                "antibody: 1/9",
                "Bucket-presence heuristic",
            ),
            [public_response("opentargets_tractability_tubb.json")],
        ),
        RecordedResponseCase(
            "compare_drug_candidates",
            {"candidates": "CHEMBL25,CHEMBL1229517"},
            setup_reference,
            check_candidates,
            [
                activity,
                response(
                    "vemurafenib_activity", r"molecule_chembl_id=CHEMBL1229517(?:&|$)"
                ),
            ],
        ),
        RecordedResponseCase(
            "get_pharmacogenomic_evidence",
            {"chembl_id": "CHEMBL25"},
            setup_reference,
            checked(
                "get_pharmacogenomic_evidence",
                {"chembl_id": "CHEMBL25", "target_chembl_id": None},
                "Total records: 4",
                "Activity types: IC50(4)",
                "Homo sapiens (4 records)",
                "IC50=0.05 uM",
            ),
            [activity],
        ),
    ]
    return cases


def check_descriptors(reply, dm):
    checked("calculate_descriptors", {"smiles": ETHANOL}, "Formula: C2H6O")(reply, dm)
    assert number_after(reply, "MW:") == pytest.approx(46.069)
    assert number_after(reply, "TPSA:") == pytest.approx(20.23)
    assert number_after(reply, "HBD:") == 1
    assert number_after(reply, "HBA:") == 1
    assert number_after(reply, "Heavy atoms:") == 3


def check_lipinski(reply, dm):
    checked(
        "lipinski_check",
        {"smiles": ASPIRIN},
        "PASS (0 violation(s)",
        "molecular_weight: 180.16",
        "hbd: 1",
        "hba: 3",
    )(reply, dm)


def check_similarity(reply, dm):
    checked(
        "fingerprint_similarity",
        {
            "smiles_list": [ETHANOL, ASPIRIN],
            "fingerprint": "morgan",
            "radius": 2,
            "n_bits": 2048,
        },
    )(reply, dm)
    activity = [
        a for a in dm.provenance.activities if a["type"] == "fingerprint_similarity"
    ][-1]
    path = Path(dm.workspace_path) / activity["parameters"]["result_ref"]
    payload = json.loads(path.read_text())["data"]
    assert payload["compound_mapping"] == [
        {"id": f"compound_{i}", "smiles": smiles}
        for i, smiles in enumerate((ETHANOL, ASPIRIN))
    ]
    matrix = np.asarray(payload["analysis"]["similarity_matrix"])
    np.testing.assert_allclose(matrix, [[1.0, 0.1111], [0.1111, 1.0]])
    assert payload["parameters"] == {
        "fingerprint": "morgan",
        "radius": 2,
        "n_bits": 2048,
    }
    assert number_after(reply, "Mean similarity:") == pytest.approx(matrix[0, 1])


def check_admet(reply, dm):
    checked(
        "predict_admet",
        {"smiles": ETHANOL},
        "acceptable (1 flag(s))",
        "oral=likely",
        "Caco-2=high",
        "BBB=limited",
        "CYP alerts=0",
        "route=renal",
        "PAINS=0",
        "Brenk=0",
    )(reply, dm)


def setup_3d(dm, mp):
    setup_reference(dm, mp)
    dm._kit_files_before = {
        p.relative_to(dm.workspace_path)
        for p in Path(dm.workspace_path).rglob("*")
        if p.is_file()
    }


def check_3d(reply, dm):
    from rdkit import Chem

    assert_reference(dm)
    assert_ir(dm, "prepare_molecule_3d", {"smiles": ETHANOL, "n_conformers": 1})
    files = {
        p.relative_to(dm.workspace_path)
        for p in Path(dm.workspace_path).rglob("*")
        if p.is_file()
    } - dm._kit_files_before
    assert len(files) == 1 and next(iter(files)).suffix == ".sdf", files
    path = Path(dm.workspace_path) / next(iter(files))
    molecule = Chem.MolFromMolBlock(path.read_text(), removeHs=False)
    assert molecule is not None and molecule.GetNumConformers() == 1
    assert molecule.GetNumAtoms() == 9
    assert molecule.GetNumHeavyAtoms() == 3
    coordinates = molecule.GetConformer().GetPositions()
    assert np.isfinite(coordinates).all() and np.ptp(coordinates, axis=0).min() > 0
    assert number_after(reply, "Atoms:") == 9
    assert number_after(reply, "Conformers generated:") == 1
    assert np.isfinite(number_after(reply, "Best conformer energy:"))


def check_binding_site(reply, dm):
    checked(
        "identify_binding_site",
        {"center_coords": None, "center_mode": "geometric", "radius": 8.0},
        "Center: [13.0, 10.4, 10.0]",
        "not a binding pocket",
        extra=(STRUCTURE,),
    )(reply, dm)
    assert dm.get_modality(STRUCTURE).uns["pdb_content"] == MINI_PDB
    assert number_after(reply, "Residues found:") == 4
    assert "A:GLY2 (dist=1.1 A)" in str(reply)


def check_comparison(reply, dm):
    checked("compare_molecules", {"smiles_a": ETHANOL, "smiles_b": ASPIRIN})(reply, dm)
    assert number_after(reply, "Tanimoto similarity:") == pytest.approx(0.1111)
    assert re.search(r"molecular_weight\s+46\.069\s+180\.159\s+-134\.090", str(reply))
    assert re.search(r"hba\s+1\s+3\s+-2\.000", str(reply))


def chem_local_cases():
    cases = [
        ToolCase(
            "identify_binding_site",
            {"modality_name": STRUCTURE},
            setup_structure,
            check_binding_site,
        )
    ]
    if importlib.util.find_spec("rdkit") is not None:
        cases += [
            ToolCase(
                "calculate_descriptors",
                {"smiles": ETHANOL},
                setup_reference,
                check_descriptors,
            ),
            ToolCase(
                "lipinski_check", {"smiles": ASPIRIN}, setup_reference, check_lipinski
            ),
            ToolCase(
                "fingerprint_similarity",
                {"smiles_list": f"{ETHANOL},{ASPIRIN}"},
                setup_reference,
                check_similarity,
            ),
            ToolCase(
                "predict_admet", {"smiles": ETHANOL}, setup_reference, check_admet
            ),
            ToolCase("prepare_molecule_3d", {"smiles": ETHANOL}, setup_3d, check_3d),
            ToolCase(
                "compare_molecules",
                {"smiles_a": ETHANOL, "smiles_b": ASPIRIN},
                setup_reference,
                check_comparison,
            ),
        ]
    return cases


def chem_skips():
    if importlib.util.find_spec("rdkit") is not None:
        return {}
    return {
        name: Skip(
            SkipReason.OPTIONAL_DEPENDENCY,
            "Molecular calculation requires rdkit.",
            dependency="rdkit",
            args=args,
            setup=setup_reference,
        )
        for name, args in {
            "calculate_descriptors": {"smiles": ETHANOL},
            "lipinski_check": {"smiles": ASPIRIN},
            "fingerprint_similarity": {"smiles_list": f"{ETHANOL},{ASPIRIN}"},
            "predict_admet": {"smiles": ETHANOL},
            "prepare_molecule_3d": {"smiles": ETHANOL},
            "compare_molecules": {"smiles_a": ETHANOL, "smiles_b": ASPIRIN},
        }.items()
    }


def chem_recorded_cases():
    return [
        RecordedResponseCase(
            "cas_to_smiles",
            {"cas_numbers": "64-17-5"},
            setup_reference,
            checked(
                "cas_to_smiles",
                {"cas_numbers": ["64-17-5"]},
                "1/1 resolved",
                "64-17-5 -> CCO",
            ),
            [
                response(
                    "cas_ethanol",
                    r"pubchem\.ncbi\.nlm\.nih\.gov/.*/name/64-17-5/property/",
                )
            ],
        ),
        RecordedResponseCase(
            "search_similar_compounds",
            {"smiles": ASPIRIN, "threshold": 90, "limit": 1},
            setup_reference,
            checked(
                "search_similar_compounds",
                {"smiles": ASPIRIN, "threshold": 90, "limit": 1},
                ">=90%",
                "1 compounds found",
                "CID=2244: MW=180.16, XLogP=1.2, Lipinski=pass",
                "PubChem's own fingerprint",
            ),
            [
                response("similarity_waiting", r"/compound/similarity/smiles/"),
                response(
                    "pubchem_aspirin", r"/compound/listkey/kit-list-key/property/"
                ),
            ],
        ),
    ]
