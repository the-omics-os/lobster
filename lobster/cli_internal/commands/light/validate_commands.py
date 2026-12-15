"""Validate-plugin command for checking plugin package compliance."""

from pathlib import Path

import typer

from lobster.i18n import h, t

validate_app = typer.Typer(
    name="validate-plugin",
    help=t("light.validate.help"),
    invoke_without_command=True,
)


@validate_app.callback(invoke_without_command=True)
def validate_plugin_cmd(
    plugin_dir: Path = typer.Argument(
        ..., help=h("Path to plugin package directory"), exists=True
    ),
):
    """Validate a plugin package for Lobster AI contract compliance.

    Runs 10 checks (see lobster.scaffold.validators):
    1. PEP 420 compliance (no __init__.py at namespace boundaries)
    2. Entry points (lobster.agents group in pyproject.toml)
    3. AGENT_CONFIG position (before heavy imports)
    4. Factory signature (the factory AGENT_CONFIG names has the standard parameters)
    5. AQUADIF metadata (each tool has valid categories and provenance)
    6. Provenance calls (each provenance tool calls log_tool_usage with ir=)
    7. Import boundaries (no import of another package's agents)
    8. No ImportError discovery or optional-import guards that remove tools
    9. Figure contract (D8 declarations, including executed kit recipes)
    10. Prompt size (system prompt + tool descriptions per expert; a warning)

    Example:
        lobster validate-plugin ./lobster-epigenomics/
    """
    from lobster.scaffold.validators import validate_plugin

    results = validate_plugin(plugin_dir)

    if not results:
        typer.echo(h("No checks could be performed. Is this a valid plugin directory?"))
        raise typer.Exit(1)

    # The summary counts checks, not results (a check gives one result per module
    # or tool): a check fails when any of its results fails. "Files read" is a note
    # on what no check opened, not a check.
    checks, failing, warning = set(), set(), set()

    for result in results:
        if not result.passed:
            icon = "✗"
        elif result.severity == "warning":
            icon = "!"
        else:
            icon = "✓"
        typer.echo(f"  {icon} [{result.check}] {result.message}")
        if result.check == "Files read":
            continue
        checks.add(result.check)
        if not result.passed:
            failing.add(result.check)
        elif result.severity == "warning":
            warning.add(result.check)

    failed = len(failing)
    passed = len(checks) - failed
    warned = len(warning - failing)

    typer.echo("")
    if failed == 0:
        suffix = h(" ({count} with warnings)").format(count=warned) if warned else ""
        typer.echo(
            h("All {count} checks passed{suffix}.").format(count=passed, suffix=suffix)
        )
    else:
        typer.echo(
            h("{failed} check(s) failed, {passed} passed.").format(
                failed=failed, passed=passed
            )
        )
        raise typer.Exit(1)
