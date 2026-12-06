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


# AWS retires a model with all of its inference profiles (model-lifecycle page, read
# 2026-12-06). The catalog offers Sonnet 5.5 only as us. and global.
SONNET_4_PROFILES = [
    ("anthropic.claude-sonnet-4-20250514-v1:0", "global.anthropic.claude-sonnet-5-5"),
    ("us.anthropic.claude-sonnet-4-20250514-v1:0", "us.anthropic.claude-sonnet-5-5"),
    (
        "global.anthropic.claude-sonnet-4-20250514-v1:0",
        "global.anthropic.claude-sonnet-5-5",
    ),
    (
        "eu.anthropic.claude-sonnet-4-20250514-v1:0",
        "global.anthropic.claude-sonnet-5-5",
    ),
    (
        "apac.anthropic.claude-sonnet-4-20250514-v1:0",
        "global.anthropic.claude-sonnet-5-5",
    ),
]


@pytest.mark.parametrize("model,replacement", SONNET_4_PROFILES)
def test_every_bedrock_profile_of_sonnet_4_is_refused(model, replacement):
    with pytest.raises(RetiredModelError) as caught:
        ProviderRegistry.get("bedrock").create_chat_model(model)
    assert f"lobster chat --model {replacement}" in str(caught.value)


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


@pytest.mark.no_auto_config
def test_a_per_agent_model_override_that_is_retired_names_the_replacement(
    tmp_path, monkeypatch
):
    from lobster.config import global_config
    from lobster.config.llm_factory import create_llm
    from lobster.config.workspace_config import WorkspaceProviderConfig
    from lobster.core.config_resolver import ConfigResolver

    monkeypatch.setattr(global_config, "CONFIG_DIR", tmp_path / "xdg" / "lobster")
    monkeypatch.delenv("LOBSTER_LLM_PROVIDER", raising=False)
    WorkspaceProviderConfig(
        global_provider="gemini", per_agent_models={"data_expert": "gemini-4-argon"}
    ).save(tmp_path)
    ConfigResolver.reset_instance()
    try:
        with pytest.raises(RetiredModelError, match="gemini-4-carbon") as caught:
            create_llm("data_expert", {}, workspace_path=tmp_path)
    finally:
        ConfigResolver.reset_instance()
    # A model set for one agent is changed with `lobster config models`.
    assert "lobster config models" in str(caught.value)


def test_an_agent_on_a_retired_model_stops_the_start_instead_of_vanishing(monkeypatch):
    from types import SimpleNamespace

    import lobster.agents.graph as graph

    def factory(**_):
        ProviderRegistry.get("gemini").create_chat_model("gemini-4-argon")

    monkeypatch.setattr(graph, "import_agent_factory", lambda _path: factory)
    config = SimpleNamespace(
        name="data_expert",
        display_name="Data Expert",
        description="",
        factory_function="unused.factory",
        child_agents=[],
    )
    with pytest.raises(RetiredModelError, match="gemini-4-carbon"):
        graph._create_agents_single_pass(
            {"data_expert": config}, {}, None, None, None, "free", None, None, None
        )


# The in-region ID (no prefix), eu. and apac. keep requests in one geography.
@pytest.mark.parametrize("prefix", ["", "eu.", "apac."])
def test_a_switch_to_global_warns_that_it_is_not_pinned_to_a_region(prefix):
    with pytest.raises(RetiredModelError) as caught:
        ProviderRegistry.get("bedrock").create_chat_model(
            f"{prefix}anthropic.claude-sonnet-4-20250514-v1:0"
        )
    message = str(caught.value)
    assert "global.anthropic.claude-sonnet-5-5" in message
    assert "global. profile, which is not pinned to a region" in message


@pytest.mark.parametrize("prefix", ["us.", "global."])
def test_a_replacement_in_the_same_geography_has_no_warning(prefix):
    with pytest.raises(RetiredModelError) as caught:
        ProviderRegistry.get("bedrock").create_chat_model(
            f"{prefix}anthropic.claude-sonnet-4-20250514-v1:0"
        )
    assert "pinned" not in str(caught.value)


def test_the_region_warning_has_a_chinese_line(monkeypatch):
    import lobster.i18n as i18n

    monkeypatch.setattr(i18n, "_LANG", "zh")
    with pytest.raises(RetiredModelError) as caught:
        ProviderRegistry.get("bedrock").create_chat_model(
            "eu.anthropic.claude-sonnet-4-20250514-v1:0"
        )
    assert "global." in str(caught.value) and "数据驻留" in str(caught.value)
