"""The questionary wizard asks again for a blank key, as the Go and classic ones do.

It took a blank key and went on; init then said "✓ Setup complete" with no key.
The stand-in below keeps asking until ``validate`` accepts, as questionary does.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from lobster.ui.bridge.questionary_fallback import run_questionary_init
from lobster.ui.wizard.manifest import CredentialField, ProviderDef, WizardManifest


def _questionary(answers, refused):
    module = ModuleType("questionary")
    module.Choice = lambda title, **kwargs: SimpleNamespace(title=title, **kwargs)

    def asked(prompt, validate=None, **kwargs):
        def ask():
            for answer in answers[prompt]:
                verdict = validate(answer) if validate else True
                if verdict is True:
                    return answer
                refused.append((prompt, answer, verdict))
            raise AssertionError(f"no answer accepted for {prompt!r}")

        return SimpleNamespace(ask=ask)

    module.select = lambda prompt, **kwargs: SimpleNamespace(
        ask=lambda: answers["provider"]
    )
    module.password = module.text = asked
    module.checkbox = lambda *a, **k: SimpleNamespace(ask=lambda: None)  # stop here
    return module


@pytest.mark.parametrize(
    "provider,fields",
    [
        ("anthropic", [CredentialField(key="api_key", label="Claude API key")]),
        (
            "azure",
            [
                CredentialField(key="endpoint", label="Azure endpoint", secret=False),
                CredentialField(key="credential", label="Azure credential"),
            ],
        ),
    ],
)
def test_a_blank_key_is_asked_again(monkeypatch, provider, fields):
    answers = {"provider": provider}
    for i, cred in enumerate(fields):
        answers[f"Enter your {cred.label}:"] = ["", "   ", f"value-{i}"]
    refused = []
    monkeypatch.setitem(sys.modules, "questionary", _questionary(answers, refused))
    manifest = WizardManifest(
        providers=[
            ProviderDef(name=provider, display_name=provider, credentials=fields)
        ]
    )
    result = run_questionary_init(manifest)
    assert result["api_key"] == "value-0"
    if len(fields) == 2:
        assert result["api_key_secondary"] == "value-1"
    assert len(refused) == 2 * len(fields)
    assert all(isinstance(verdict, str) and verdict for *_, verdict in refused)


def test_a_blank_omics_os_key_is_asked_again(monkeypatch):
    answers = {"provider": "omics-os", "Enter your Omics-OS API key:": ["", "omk_1"]}
    refused = []
    questionary = _questionary(answers, refused)
    questionary.select = lambda prompt, **kwargs: SimpleNamespace(
        ask=lambda: "yes" if "account" in prompt else "omics-os"
    )
    monkeypatch.setitem(sys.modules, "questionary", questionary)
    manifest = WizardManifest(
        providers=[
            ProviderDef(
                name="omics-os",
                display_name="Omics-OS Cloud",
                model_selection="managed",
            )
        ]
    )
    result = run_questionary_init(manifest)
    assert result["api_key"] == "omk_1"
    assert len(refused) == 1
