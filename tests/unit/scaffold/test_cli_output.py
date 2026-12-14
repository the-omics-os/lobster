"""What `lobster scaffold agent` and `lobster validate-plugin` print."""

import re

from typer.testing import CliRunner

from lobster.cli_internal.commands.light.scaffold_commands import scaffold_app
from lobster.cli_internal.commands.light.validate_commands import validate_app
from lobster.scaffold import scaffold_agent
from lobster.scaffold.validators import validate_plugin

# scaffold_app has one command, so Typer runs it without the "agent" word
ARGS = ["--name", "epigenomics_expert", "--display-name", "E"]


def test_a_package_outside_the_folder_is_shown_by_its_absolute_path(
    tmp_path, monkeypatch
):
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    there.mkdir()
    monkeypatch.chdir(here)
    done = CliRunner().invoke(
        scaffold_app, ARGS + ["--description", "d", "-o", str(there)]
    )
    assert done.exit_code == 0, done.output
    assert ".//" not in done.output
    assert f"lobster validate-plugin {there / 'lobster-epigenomics'}" in done.output


def test_a_package_inside_the_folder_is_shown_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    done = CliRunner().invoke(scaffold_app, ARGS + ["--description", "d", "-o", "out"])
    assert done.exit_code == 0, done.output
    assert "lobster validate-plugin ./out/lobster-epigenomics" in done.output


def test_the_next_steps_name_the_cases_the_contract_test_defines(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    done = CliRunner().invoke(scaffold_app, ARGS + ["--description", "d", "-o", "out"])
    assert done.exit_code == 0, done.output
    contract = tmp_path / "out" / "lobster-epigenomics" / "tests" / "test_contract.py"
    named = re.findall(r"(\w+)\(\) in \S+/tests/test_contract\.py", done.output)
    assert named, done.output
    assert all(f"def {m}(" in contract.read_text() for m in named), named


def test_the_summary_counts_checks_not_results(tmp_path):
    pkg = scaffold_agent(
        name="epigenomics_expert",
        display_name="E",
        description="d",
        tier="free",
        output_dir=tmp_path,
    )
    checks = {r.check for r in validate_plugin(pkg)}
    done = CliRunner().invoke(validate_app, [str(pkg)])
    assert done.exit_code == 0, done.output
    assert f"All {len(checks)} checks passed" in done.output, done.output


def test_a_package_without_entry_points_still_counts_every_check(tmp_path):
    pkg = scaffold_agent(
        name="epigenomics_expert",
        display_name="E",
        description="d",
        tier="free",
        output_dir=tmp_path,
    )
    checks = {r.check for r in validate_plugin(pkg)}
    pyproject = pkg / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text().replace(
            '[project.entry-points."lobster.agents"]',
            '[project.entry-points."lobster.unused"]',
        )
    )
    done = CliRunner().invoke(validate_app, [str(pkg)])
    assert done.exit_code == 1, done.output
    assert f"1 check(s) failed, {len(checks) - 1} passed." in done.output, done.output
