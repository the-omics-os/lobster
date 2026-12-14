"""validate-plugin measures what each expert sends the model on every call
(system prompt plus tool descriptions) and warns above a budget."""

from pathlib import Path

from lobster.scaffold import scaffold_agent, validators
from lobster.scaffold.validators import validate_plugin

REPO = Path(__file__).resolve().parents[3]
METABOLOMICS = REPO / "packages" / "lobster-metabolomics"


def _prompt_size(results):
    return [r for r in results if r.check == "Prompt size"]


def test_an_installed_package_reports_its_measured_size():
    found = _prompt_size(validate_plugin(METABOLOMICS))
    assert len(found) == 1, found
    assert found[0].passed
    assert found[0].severity == "error"  # under budget: a plain pass
    assert "metabolomics_expert:" in found[0].message
    assert "characters" in found[0].message and "budget" in found[0].message


def test_over_budget_is_a_warning_not_a_failure(monkeypatch):
    monkeypatch.setattr(validators, "PROMPT_BUDGET_CHARS", 100)
    found = _prompt_size(validators._check_prompt_size(METABOLOMICS))
    assert len(found) == 1, found
    assert found[0].passed
    assert found[0].severity == "warning"
    assert "over the budget" in found[0].message


def test_a_package_that_is_not_installed_is_not_measured(tmp_path):
    pkg = scaffold_agent(
        name="epigenomics_expert",
        display_name="E",
        description="d",
        tier="free",
        output_dir=tmp_path,
    )
    found = _prompt_size(validate_plugin(pkg))
    assert len(found) == 1, found
    assert found[0].passed
    assert found[0].severity == "warning"
    assert "not measured" in found[0].message
