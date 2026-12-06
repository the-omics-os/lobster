"""D8 figure contract for lobster-drug-discovery (W8, step 5.5).

Chemistry tools need the optional ``chemistry`` extra (rdkit), which the CI
package lane does not install; the network tools need ChEMBL/OpenTargets. Both
groups are skipped with the dependency named in the reason.
"""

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


def _reply(text):
    def check(reply, dm):
        assert (
            text.lower() in str(reply).lower()
        ), f"expected {text!r}: {str(reply)[:500]}"

    return check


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
        "cas_to_smiles": "needs the chemistry extra (rdkit) for CAS lookup",
    }

    def figure_tool_cases(self):
        return [
            FigureToolCase(
                "identify_binding_site",
                {"modality_name": PDB},
                _store_structure,
                _reply("binding site"),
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
                lambda dm, mp: None,
                _reply("synerg"),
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
                _reply("matrix"),
            ),
        ]


@pytest.mark.contract
class TestDrugDiscoveryExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.drug_discovery.drug_discovery_expert"
    factory_name = "drug_discovery_expert"

    figure_contract_skips = {
        "search_drug_targets": "needs OpenTargets network access",
        "score_drug_target": "needs OpenTargets network access",
        "rank_targets": "needs OpenTargets network access",
        "get_compound_bioactivity": "needs ChEMBL network access",
        "get_target_compounds": "needs ChEMBL network access",
        "get_compound_properties": "needs ChEMBL network access",
        "get_drug_indications": "needs ChEMBL network access",
    }

    def figure_tool_cases(self):
        return []


@pytest.mark.contract
class TestPharmacogenomicsExpertFigureContract(FigureContractTestMixin):
    agent_module = "lobster.agents.drug_discovery.pharmacogenomics_expert"
    factory_name = "pharmacogenomics_expert"

    figure_contract_skips = {
        "predict_mutation_effect": "needs a protein model call",
        "extract_protein_embedding": "needs a protein model call",
        "get_variant_drug_interactions": "needs OpenTargets network access",
        "get_pharmacogenomic_evidence": "needs ChEMBL network access",
        "score_variant_impact": "needs the variant-effect model",
        "expression_drug_sensitivity": "needs the CCLE network service",
        "compare_variant_sequences": "needs a sequence alignment library not in the extra set",
        "mutation_frequency_analysis": "needs the COSMIC network service",
    }

    def figure_tool_cases(self):
        return []
