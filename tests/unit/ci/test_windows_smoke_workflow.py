"""The Windows smoke workflow: when it runs, where it runs, and the tests it names."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = yaml.safe_load(
    (ROOT / ".github" / "workflows" / "windows-tui-smoke.yml").read_text()
)
JOB = WORKFLOW["jobs"]["windows-tui-smoke"]


def test_it_runs_on_every_pull_request_to_main_release_tags_weekly_and_by_hand():
    on = WORKFLOW.get("on", WORKFLOW.get(True))  # YAML 1.1 reads a bare `on` as True
    assert set(on) == {"pull_request", "push", "schedule", "workflow_dispatch"}
    # No path filter: Windows breaks have come from engine code, not only the TUI.
    assert on["pull_request"] == {"branches": ["main"]}
    assert on["push"] == {"tags": ["v*.*.*"]}
    assert len(on["schedule"]) == 1


def test_it_runs_on_the_free_standard_runner_of_the_public_repository_only():
    assert JOB["runs-on"] == "windows-latest"
    assert JOB["if"] == (
        "github.repository == 'the-omics-os/lobster'"
        " || github.event_name == 'workflow_dispatch'"
    )


def test_a_newer_push_cancels_only_an_older_pull_request_run():
    assert WORKFLOW["concurrency"] == {
        "group": "${{ github.workflow }}-${{ github.ref }}",
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }


def test_no_checkout_keeps_the_token():
    checkouts = [
        step
        for step in JOB["steps"]
        if step.get("uses", "").startswith("actions/checkout@")
    ]
    assert checkouts
    for step in checkouts:
        assert step.get("with", {}).get("persist-credentials") is False


def test_every_test_it_names_exists():
    named = [
        arg
        for step in JOB["steps"]
        if "pytest" in step.get("run", "")
        for arg in shlex.split(step["run"].replace("\\\n", " "))
        if "::" in arg
    ]
    assert len(named) >= 8
    for node in named:
        path, name = node.split("::")[0], node.split("::")[-1]
        source = (ROOT / path).read_text()
        assert re.search(rf"^\s*def {re.escape(name)}\(", source, re.M), node
