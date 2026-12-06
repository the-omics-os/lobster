"""The Ollama install check returns a status for any `ollama --version` output."""

from types import SimpleNamespace

import pytest

from lobster.config import provider_setup


@pytest.mark.parametrize(
    "stdout,expected",
    [
        ("ollama version is 0.5.7\n", (True, "0.5.7")),
        (" \n", (True, None)),
        ("", (True, None)),
    ],
)
def test_installed_ollama_with_any_version_output(monkeypatch, stdout, expected):
    monkeypatch.setattr(
        provider_setup.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout=stdout),
    )
    assert provider_setup.check_ollama_installation() == expected
