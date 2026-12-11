"""Providers write no provenance: the tool that calls them records its own step.

A provider's own log had no IR and no outputs, so one search showed up twice in
the run record under names the tools do not have.
"""

import ast
from pathlib import Path

import lobster.tools.providers as providers

PROVIDERS = Path(providers.__file__).parent


def test_no_provider_calls_log_tool_usage():
    offenders = []
    for path in sorted(PROVIDERS.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", "") == "log_tool_usage"
            ):
                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == [], f"provider logs provenance: {offenders}"
