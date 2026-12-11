"""Decision rules, input boundaries and reporting limitations, not tool catalogs."""

from datetime import date

import pytest

from lobster.agents.drug_discovery.prompts import (
    create_cheminformatics_expert_prompt,
    create_clinical_dev_expert_prompt,
    create_drug_discovery_expert_prompt,
    create_pharmacogenomics_expert_prompt,
)

pytestmark = pytest.mark.unit

PROMPTS = [
    create_drug_discovery_expert_prompt,
    create_cheminformatics_expert_prompt,
    create_clinical_dev_expert_prompt,
    create_pharmacogenomics_expert_prompt,
]


@pytest.mark.parametrize("factory", PROMPTS)
def test_prompts_are_stable_decision_rules(factory):
    text = factory()
    for section in [
        "Identity_And_Role",
        "Decision_Tree",
        "Important_Rules",
        "Response_Format",
    ]:
        assert f"<{section}>" in text
        assert f"</{section}>" in text
    assert "<Your_Tools>" not in text
    assert date.today().isoformat() not in text
    assert "Lobster AI" in text
    assert "not directly to the user" in text
    assert "STATUS: SUCCESS | PARTIAL | FAILED" in text


@pytest.mark.parametrize(
    "term",
    [
        "resolve_biomedical_identifier",
        "ENSG",
        "ambiguous",
        "page",
        "Censored",
        "bounds",
        "ClinicalTrials.gov",
        "NCT",
        "Bliss",
        "HSA",
        "Loewe",
        "single-agent arms",
        "two measured dimensions",
        "unmeasured expression",
        "absent evidence",
        "antibody accessibility",
        "not population frequencies",
        "not variant-specific",
        "cheminformatics_expert",
        "GEO/SRA",
        "supervisor",
    ],
)
def test_parent_carries_scientific_boundaries(term):
    assert term in create_drug_discovery_expert_prompt()


@pytest.mark.parametrize("retired", ["clinical_dev_expert", "pharmacogenomics_expert"])
def test_parent_has_no_retired_handoff(retired):
    assert retired not in create_drug_discovery_expert_prompt()


@pytest.mark.parametrize(
    "term",
    [
        "RDKit",
        "Lipinski",
        "2048",
        "chirality off",
        "PubChem",
        "1–100",
        "heuristic",
        "not an experimental measurement",
        "SDF",
        "not a loaded",
        "modality_name",
        "geometric",
        "not a binding pocket",
        "warnings",
    ],
)
def test_chemical_prompt_carries_method_limits(term):
    assert term in create_cheminformatics_expert_prompt()


def test_retired_prompts_are_parent_aliases():
    assert create_clinical_dev_expert_prompt is create_drug_discovery_expert_prompt
    assert create_pharmacogenomics_expert_prompt is create_drug_discovery_expert_prompt
