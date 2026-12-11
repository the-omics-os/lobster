"""Prompt routing follows the implemented tool and input boundaries."""

from lobster.agents.drug_discovery.prompts import (
    create_cheminformatics_expert_prompt,
    create_clinical_dev_expert_prompt,
    create_drug_discovery_expert_prompt,
    create_pharmacogenomics_expert_prompt,
)


def test_chemical_prompt_claims_only_implemented_rules():
    prompt = create_cheminformatics_expert_prompt()
    assert "Ghose" not in prompt
    assert "Veber" not in prompt


def test_binding_site_prompt_uses_loaded_modality_not_pdb_argument():
    prompt = create_cheminformatics_expert_prompt()
    assert "identify_binding_site(pdb_content" not in prompt
    assert "modality_name" in prompt
    assert "geometric" in prompt and "pocket" in prompt


def test_parent_routes_clinical_and_protein_work_directly():
    prompt = create_drug_discovery_expert_prompt()
    assert "Delegate to clinical_dev_expert" not in prompt
    assert "Delegate to pharmacogenomics_expert" not in prompt
    assert "resolve_biomedical_identifier" in prompt
    assert "ENSG" in prompt
    assert "ClinicalTrials.gov" in prompt
    assert "cheminformatics_expert" in prompt


def test_retired_prompt_functions_resolve_to_parent_rules():
    assert create_clinical_dev_expert_prompt() == create_drug_discovery_expert_prompt()
    assert (
        create_pharmacogenomics_expert_prompt() == create_drug_discovery_expert_prompt()
    )
