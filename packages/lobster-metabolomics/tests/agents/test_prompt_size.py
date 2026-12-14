"""The metabolomics prompt carries decision rules, not a copy of the tool
descriptions the model already receives with every call."""

from lobster.agents.metabolomics.prompts import create_metabolomics_expert_prompt


def test_prompt_is_under_budget_and_has_no_tool_catalogue():
    prompt = create_metabolomics_expert_prompt()
    assert len(prompt) < 5000, len(prompt)
    assert "<Your_Tools>" not in prompt
    assert "<Tool_Selection_Guide>" not in prompt


def test_prompt_keeps_the_decision_rules():
    prompt = create_metabolomics_expert_prompt()
    for rule in [
        "QC -> filter -> impute -> normalize -> batch correct",  # preprocessing order
        "Q2 < 0.5",  # weak PLS-DA/OPLS-DA model
        "MSI Level 2",  # m/z-only annotation limit
        "PQN",  # LC-MS/NMR normalization
        "TIC",  # GC-MS normalization
        "QC-RLSC",  # batch correction preference
        "non-parametric",  # default test
        "machine_learning_expert",  # hand-off
        "STATUS:",  # reply format
    ]:
        assert rule in prompt, rule
