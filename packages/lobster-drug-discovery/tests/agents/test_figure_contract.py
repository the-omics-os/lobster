"""D8 figure contract for lobster-drug-discovery (W8, step 5.5).

Chemistry tools need the optional ``chemistry`` extra (rdkit), which the CI
package lane does not install; the network tools need ChEMBL, OpenTargets,
PubChem or the optional protein-model extra. Both groups are skipped with the
dependency named in the reason.
"""

import re

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.testing.contract_mixins import FigureContractTestMixin, FigureToolCase

PDB = "structure"
SYNERGY = "combination_screen"

MINI_PDB = """\
ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 20.00           C
ATOM      2  CA  GLY A   2      12.000  10.000  10.000  1.00 20.00           C
ATOM      3  CA  SER A   3      14.000  10.500  10.000  1.00 20.00           C
ATOM      4  CA  THR A   4      16.000  11.000  10.000  1.00 20.00           C
HETATM    5  O   HOH A 101      11.000  11.000  10.500  1.00 20.00           O
END
"""


def _store_structure(dm, monkeypatch):
    a = ad.AnnData(X=np.zeros((1, 1), dtype="float32"))
    a.uns["pdb_content"] = MINI_PDB
    dm.store_modality(PDB, a)


def _store_screen(dm, monkeypatch):
    rng = np.random.default_rng(0)
    doses = [0.0, 0.1, 1.0, 10.0]
    rows = []
    for da in doses:
        for db in doses:
            rows.append((da, db, float(1.0 - np.exp(-0.05 * da - 0.04 * db))))
    obs = pd.DataFrame(rows, columns=["dose_a", "dose_b", "response"])
    obs["cell_line"] = ["A"] * len(obs)
    dm.store_modality(SYNERGY, ad.AnnData(X=rng.normal(size=(len(obs), 3)), obs=obs))


def _check(marker):
    """A success marker is present and no failure text appears in the reply."""

    def check(reply, dm):
        text = str(reply)
        low = text.lower()
        first = low.lstrip().splitlines()[0] if low.strip() else ""
        for bad in ("not found", "unavailable", "traceback", "failed to"):
            assert bad not in low, f"reply carries {bad!r}: {text[:400]}"
        # A failure reply leads with the failure; later text may say "are not available".
        assert not re.match(
            r"\s*(❌\s*)?(error|not available)", first
        ), f"reply is an error: {text[:400]}"
        assert marker.lower() in low, f"expected {marker!r}: {text[:400]}"

    return check


def _no_setup(dm, monkeypatch):
    return None


@pytest.mark.contract
class TestCheminformaticsExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.drug_discovery.cheminformatics_expert"
    factory_name = "cheminformatics_expert"

    figure_contract_skips = {
        "calculate_descriptors": "needs the chemistry extra (rdkit)",
        "lipinski_check": "needs the chemistry extra (rdkit)",
        "fingerprint_similarity": "needs the chemistry extra (rdkit)",
        "predict_admet": "needs the chemistry extra (rdkit)",
        "prepare_molecule_3d": "needs the chemistry extra (rdkit)",
        "compare_molecules": "needs the chemistry extra (rdkit)",
        "cas_to_smiles": "needs PubChem network access",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "identify_binding_site",
                {"modality_name": PDB},
                _store_structure,
                _check("binding site"),
            ),
        ]


@pytest.mark.contract
class TestClinicalDevExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.drug_discovery.clinical_dev_expert"
    factory_name = "clinical_dev_expert"

    figure_contract_skips = {
        "get_target_disease_evidence": "needs OpenTargets network access",
        "get_drug_safety_profile": "needs OpenTargets network access",
        "assess_clinical_tractability": "needs OpenTargets network access",
        "indication_mapping": "needs ChEMBL network access",
        "compare_drug_candidates": "needs ChEMBL network access",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "score_drug_synergy",
                {"effect_a": 0.2, "effect_ab": 0.7, "effect_b": 0.2},
                _no_setup,
                _check("synergy"),
            ),
            FigureToolCase(
                "combination_matrix",
                {
                    "modality_name": SYNERGY,
                    "drug_a_col": "dose_a",
                    "drug_b_col": "dose_b",
                    "response_col": "response",
                },
                _store_screen,
                _check("combination"),
            ),
        ]


@pytest.mark.contract
class TestDrugDiscoveryExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.drug_discovery.drug_discovery_expert"
    factory_name = "drug_discovery_expert"

    figure_contract_skips = {
        "search_drug_targets": "needs OpenTargets network access",
        "rank_targets": "needs OpenTargets network access",
        "get_compound_bioactivity": "needs ChEMBL network access",
        "get_target_compounds": "needs ChEMBL network access",
        "get_drug_indications": "needs ChEMBL network access",
        "get_compound_properties": "needs PubChem network access",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "score_drug_target",
                {
                    "gene_symbol": "BRAF",
                    "evidence": (
                        '{"genetic_association": 0.8, "known_drug": 0.6, '
                        '"expression": 0.4, "pathway": 0.5}'
                    ),
                },
                _no_setup,
                _check("score"),
            ),
        ]


@pytest.mark.contract
class TestPharmacogenomicsExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.drug_discovery.pharmacogenomics_expert"
    factory_name = "pharmacogenomics_expert"

    figure_contract_skips = {
        "predict_mutation_effect": "needs the optional plm extra (ESM model)",
        "extract_protein_embedding": "needs the optional plm extra (ESM model)",
        "get_variant_drug_interactions": "needs OpenTargets network access",
        "get_pharmacogenomic_evidence": "needs ChEMBL network access",
        "expression_drug_sensitivity": "needs OpenTargets network access",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "compare_variant_sequences",
                {"wt_sequence": "MKTAYIAKQRQISFVKSHFSRQ", "mutations": "K2A,T3S"},
                _no_setup,
                _check("variant sequence"),
            ),
            FigureToolCase(
                "mutation_frequency_analysis",
                {"mutations": "V600E,G12D,G12V"},
                _no_setup,
                _check("mutation"),
            ),
            FigureToolCase(
                "score_variant_impact",
                {"gene_symbol": "BRAF", "variant_id": "V600E"},
                _no_setup,
                _check("composite score"),
            ),
        ]
