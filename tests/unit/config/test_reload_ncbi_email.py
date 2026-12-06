"""Reloading a workspace's credentials refreshes the NCBI contact address too."""

import os

import pytest

from lobster.config.settings import settings


@pytest.fixture
def clean(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith(("LOBSTER_", "NCBI_")) or name.endswith("_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("lobster.config.global_config.CONFIG_DIR", tmp_path / "global")
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    settings.reload_credentials(tmp_path / "nowhere")


def _project(root, name, env_text):
    ws = root / name / ".lobster_workspace"
    ws.mkdir(parents=True)
    if env_text is not None:
        (ws / ".env").write_text(env_text)
    return ws


def test_the_ncbi_email_follows_the_workspace(clean):
    a = _project(clean, "a", "NCBI_EMAIL=a@example.org\n")
    b = _project(clean, "b", "NCBI_EMAIL=b@example.org\n")
    settings.reload_credentials(a)
    assert settings.NCBI_EMAIL == "a@example.org"
    settings.reload_credentials(b)
    assert settings.NCBI_EMAIL == "b@example.org"
    settings.reload_credentials(clean / "c")
    assert settings.NCBI_EMAIL == ""
