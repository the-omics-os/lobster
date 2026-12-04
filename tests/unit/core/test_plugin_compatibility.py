"""check_plugin_compatibility evaluates a plugin's whole lobster-ai requirement.

The scaffold writes ``lobster-ai~=1.3``; an upper bound such as ``<2`` must hold
too, another package whose name starts with ``lobster-ai`` is not lobster-ai, and
a requirement under an extra does not apply to a plain install.
"""

import importlib.metadata

import pytest

from lobster.core import component_registry


def _check(monkeypatch, requirement, current="1.3.6"):
    monkeypatch.setattr(
        importlib.metadata, "requires", lambda name: [requirement, "anndata>=0.10"]
    )
    monkeypatch.setattr("lobster.version.__version__", current)
    return component_registry.check_plugin_compatibility("lobster-plugin")


@pytest.mark.parametrize(
    "requirement, current",
    [
        ("lobster-ai~=9.0", "1.3.6"),
        ("lobster-ai>=1.3.5,<2", "2.0.0"),
        ("lobster-ai>=9.0", "1.3.6"),
        ("lobster-ai[full]~=1.4", "1.3.6"),
    ],
    ids=["compatible-release", "upper-bound", "minimum", "with-extras"],
)
def test_a_requirement_the_installed_version_misses_is_incompatible(
    monkeypatch, requirement, current
):
    ok, message = _check(monkeypatch, requirement, current)
    assert ok is False, message
    assert current in message


@pytest.mark.parametrize(
    "requirement, current",
    [
        ("lobster-ai~=1.3", "1.3.6"),
        ("lobster-ai>=1.3.5,<2", "1.3.601"),
        ("lobster-ai~=1.3", "1.3.7.dev1"),
        ("lobster-ai", "1.3.6"),
    ],
    ids=["compatible-release", "range", "a-development-build", "no-version"],
)
def test_a_requirement_the_installed_version_meets_is_compatible(
    monkeypatch, requirement, current
):
    assert _check(monkeypatch, requirement, current) == (True, "Compatible")


@pytest.mark.parametrize(
    "requirement",
    [
        "lobster-ai-tui>=9.0",
        'lobster-ai>=9.0; extra == "dev"',
        "another-package >= not-a-version",
    ],
    ids=["another-package", "only-under-an-extra", "another-package-unparsable"],
)
def test_a_requirement_that_does_not_apply_is_passed_over(monkeypatch, requirement):
    ok, message = _check(monkeypatch, requirement)
    assert ok is True, message


def test_an_unparsable_lobster_ai_requirement_is_named_and_does_not_block(
    monkeypatch, caplog
):
    with caplog.at_level("WARNING", logger=component_registry.__name__):
        ok, message = _check(monkeypatch, "lobster-ai >= not-a-version")
    assert ok is True  # a metadata quirk must not stop the plugin from loading
    expected = (
        "the lobster-ai requirement cannot be parsed: 'lobster-ai >= not-a-version'"
    )
    assert expected in message
    assert any(expected in r.getMessage() for r in caplog.records)
