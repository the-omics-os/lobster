"""A config that still names a retired model stops with what to use instead, not a traceback."""

import pytest

from lobster.cli_internal.startup_diagnostics import classify_startup_exception
from lobster.config.providers.registry import ProviderRegistry
from lobster.config.providers.retired import RetiredModelError
from lobster.core.config_resolver import ConfigurationError

CASES = [
    ("gemini", "gemini-4-argon", "gemini-4-carbon"),
    (
        "bedrock",
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        "us.anthropic.claude-sonnet-5-5",
    ),
    (
        "nebius",
        "nvidia/nemotron-3-super-120b-a12b",
        "nvidia/Nemotron-3-Ultra-550b-a55b",
    ),
    (
        "nebius",
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B",
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
    ),
    ("openrouter", "google/gemini-2.5-pro-preview", "google/gemini-4-neon"),
    ("openrouter", "mistralai/mistral-large", "mistralai/mistral-large-4-0"),
]


@pytest.mark.parametrize("provider,model,replacement", CASES)
def test_creating_a_retired_model_names_its_replacement(provider, model, replacement):
    with pytest.raises(RetiredModelError) as caught:
        ProviderRegistry.get(provider).create_chat_model(model)
    message = str(caught.value)
    assert model in message and replacement in message
    assert f"lobster chat --model {replacement}" in message


def test_startup_shows_the_message_without_a_traceback():
    with pytest.raises(RetiredModelError) as caught:
        ProviderRegistry.get("gemini").create_chat_model("gemini-4-argon")
    assert isinstance(caught.value, ConfigurationError)
    diagnostic = classify_startup_exception(caught.value, provider_override="gemini")
    assert diagnostic.detail_lines == (str(caught.value),)
    assert "Traceback" not in "\n".join(diagnostic.detail_lines)


def test_the_message_has_a_chinese_line(monkeypatch):
    import lobster.i18n as i18n

    monkeypatch.setattr(i18n, "_LANG", "zh")
    with pytest.raises(RetiredModelError) as caught:
        ProviderRegistry.get("gemini").create_chat_model("gemini-4-argon")
    message = str(caught.value)
    assert "gemini-4-carbon" in message
    assert any("一" <= ch <= "鿿" for ch in message)
