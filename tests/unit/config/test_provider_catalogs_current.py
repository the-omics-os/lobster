"""Static provider catalogs: current defaults, no retired IDs, a price for every default.

Vendor facts (read 2026-11-27, and 2026-12-06 for the retirements below) come from each
vendor's own pages; the catalog modules cite them. These tests pin only what a stale
catalog gets wrong: a default that the vendor shut down, a retired model still offered,
a shutdown date the user is not told, a missing price or context.
"""

import json
from pathlib import Path

import pytest

import lobster.i18n as i18n
from lobster.config.providers import ollama_cloud_provider
from lobster.config.providers.registry import ProviderRegistry
from lobster.pricing import get_rates

# Engine providers whose models are priced from a market price list.
MARKET = ("anthropic", "azure", "bedrock", "gemini", "nebius", "openai", "openrouter")
STATIC = MARKET + ("ollama-cloud", "trustedrouter")

EXPECTED_DEFAULTS = {
    "ollama-cloud": "glm-5.3",
    "openai": "gpt-6.2-sol",
    "gemini": "gemini-4-neon",
    "azure": "gpt-6.2-sol",
    "openrouter": "anthropic/claude-sonnet-5.5",
    "trustedrouter": "anthropic/claude-sonnet-5.5",
}

# Retired or shut down by the vendor before 2026-11-27 (each vendor's deprecation page).
RETIRED = {
    "anthropic": {
        "claude-sonnet-4-20250514",
        "claude-opus-4-20250514",
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
    },
    "openai": {"o1", "o1-mini", "o3-mini"},
    "gemini": {"gemini-3-pro-preview"},
    "azure": {"deepseek-r1", "cohere-command-r-plus", "mistral-large"},
    "openrouter": {
        "anthropic/claude-sonnet-4-5",
        "anthropic/claude-3-5-haiku",
        "openai/o1",
        "openai/o3-mini",
        "deepseek/deepseek-r1",
        "google/gemini-2.0-flash-001",
        "x-ai/grok-2-1212",
        "cohere/command-r-plus",
        "nvidia/llama-3.1-nemotron-70b-instruct",
    },
    "nebius": {
        "MiniMaxAI/MiniMax-M2.5",
        "NousResearch/Hermes-4-70B",
        "nvidia/Cosmos3-Super-Reasoner",
        "nvidia/Nemotron-3-Nano-Omni",
        "Qwen/Qwen3-32B",
        "Qwen/Qwen3-Next-80B-A3B-Thinking",
        "zai-org/GLM-5.1",
        "deepseek-ai/DeepSeek-V4-Pro",
        "Qwen/Qwen3.5-397B-A17B",
        "Qwen/Qwen3-235B-A22B-Instruct-2507",
        "moonshotai/Kimi-K2.6",
        "moonshotai/Kimi-K2.7-Code",
    },
}

# Shut down by 2026-12-06, or before the end of December 2026 (vendor pages read 2026-12-06).
# Each provider names a replacement for them in RETIRED_MODELS.
REMOVED_DEC_2026 = {
    # AWS retires a model with every inference profile.
    "bedrock": {
        f"{prefix}anthropic.claude-sonnet-4-20250514-v1:0"
        for prefix in ("", "us.", "global.", "eu.", "apac.")
    },
    "gemini": {"gemini-4-argon"},
    "nebius": {
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B",
        "nvidia/nemotron-3-super-120b-a12b",
    },
    "openrouter": {"google/gemini-2.5-pro-preview", "mistralai/mistral-large"},
}

# Shutdowns announced for 2027: the catalog tells the user the date (read 2026-12-06).
SHUTDOWN_DATES = {
    ("openai", "gpt-4o"): "2027-01-14",
    ("openai", "gpt-4o-mini"): "2027-01-14",
    ("openrouter", "openai/gpt-4o"): "2027-01-14",
    ("openrouter", "openai/gpt-4o-mini"): "2027-01-14",
    ("azure", "gpt-4o"): "2027-01-14",
    ("azure", "phi-4"): "2027-01-17",
    ("bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"): "2027-04-08",
    ("bedrock", "global.anthropic.claude-sonnet-4-5-20250929-v1:0"): "2027-04-08",
    ("bedrock", "us.anthropic.claude-opus-4-5-20251101-v1:0"): "2027-05-23",
    ("bedrock", "global.anthropic.claude-opus-4-5-20251101-v1:0"): "2027-05-23",
}

# Listed without tool calling, which Lobster's agents need (OpenRouter model list, 2026-11-27).
WITHOUT_TOOLS = {"openrouter": {"microsoft/phi-4"}}

# Ollama Cloud models with completion + tools in https://ollama.com/api/tags on 2026-11-27.
OLLAMA_CLOUD_TOOL_MODELS = {
    "beam",
    "deepseek-v4-pro:0813",
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash:1017",
    "gemma4:31b",
    "glm-5.2",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-oss:120b",
    "gpt-oss:20b",
    "hy4",
    "inkling-2-small",
    "kimi-k2.6",
    "kimi-k2.7-code",
    "kimi-k3",
    "kimi-k3.1-pro",
    "mimo-v2.6-flash",
    "mimo-v2.6-pro",
    "minimax-m3",
    "minimax-m3.1-flash",
    "mistral-large-4",
    "muse-spark-open",
    "nemotron-3-super",
    "nemotron-3-ultra",
}


def _static(name):
    provider = ProviderRegistry.get(name)
    if hasattr(provider, "KNOWN_MODELS"):
        return provider, list(provider.KNOWN_MODELS)
    return provider, provider.static_models()


@pytest.mark.parametrize("name", STATIC)
def test_default_is_offered_and_priced(name):
    provider, models = _static(name)
    by_name = {m.name: m for m in models}
    default = provider.get_default_model()
    assert default in by_name, (name, default)
    model = by_name[default]
    assert model.is_default, (name, default)
    assert model.input_cost_per_million and model.output_cost_per_million, default
    assert [m.name for m in models if m.is_default] == [default], name


@pytest.mark.parametrize("name,expected", sorted(EXPECTED_DEFAULTS.items()))
def test_default_is_the_current_vendor_model(name, expected):
    assert ProviderRegistry.get(name).get_default_model() == expected


@pytest.mark.parametrize("name", sorted(RETIRED))
def test_no_retired_model_is_offered(name):
    _, models = _static(name)
    assert not RETIRED[name] & {m.name for m in models}


@pytest.mark.parametrize("name", sorted(REMOVED_DEC_2026))
def test_no_model_shut_down_by_december_2026_is_offered(name):
    _, models = _static(name)
    assert not REMOVED_DEC_2026[name] & {m.name for m in models}


@pytest.mark.parametrize("name", sorted(REMOVED_DEC_2026))
def test_each_removed_model_names_an_offered_replacement(name):
    provider, models = _static(name)
    retired = getattr(provider, "RETIRED_MODELS", {})
    assert REMOVED_DEC_2026[name] == set(retired)
    offered = {m.name for m in models}
    for model, (_vendor, _date, replacement) in retired.items():
        assert replacement in offered, (model, replacement)


@pytest.mark.parametrize("key", sorted(SHUTDOWN_DATES))
def test_an_announced_shutdown_is_in_the_description(key):
    name, model_id = key
    _, models = _static(name)
    assert SHUTDOWN_DATES[key] in {m.name: m.description for m in models}[model_id]


def test_each_shutdown_description_has_a_chinese_line():
    phrases = json.loads(
        (Path(i18n.__file__).parent / "phrases.zh.json").read_text(encoding="utf-8")
    )
    descriptions = {
        m.description
        for name, model_id in SHUTDOWN_DATES
        for m in _static(name)[1]
        if m.name == model_id
    }
    assert sorted(d for d in descriptions if d not in phrases) == []


@pytest.mark.parametrize("name", sorted(WITHOUT_TOOLS))
def test_no_model_without_tool_calling_is_offered(name):
    _, models = _static(name)
    assert not WITHOUT_TOOLS[name] & {m.name for m in models}


@pytest.mark.parametrize("name", [n for n in MARKET if n != "nebius"])
def test_market_default_has_a_cache_rate(name):
    # Without a rate the cache cost falls back to pricing_identity_unknown.
    default = ProviderRegistry.get(name).get_default_model()
    assert get_rates(name, default) is not None, (name, default)


def test_ollama_cloud_fallback_covers_the_hosted_tool_models():
    pricing, context = ollama_cloud_provider._PRICING, ollama_cloud_provider._CONTEXT
    assert OLLAMA_CLOUD_TOOL_MODELS <= set(pricing)
    assert set(pricing) == set(context)
    assert ollama_cloud_provider._DEFAULT_MODEL in pricing
    fallback = {
        m.name for m in ollama_cloud_provider.OllamaCloudProvider.static_models()
    }
    assert OLLAMA_CLOUD_TOOL_MODELS <= fallback


def test_openai_context_windows_match_the_vendor():
    # 272K is OpenAI's long-context price threshold, not the window (1,050,000).
    _, models = _static("openai")
    for model in models:
        if model.name.startswith(("gpt-6", "gpt-5")):
            assert model.context_window == 1_050_000, model.name


def test_nebius_context_windows_match_the_catalog_pages():
    # 8000 was a placeholder; the supervisor's budget is taken from this window.
    _, models = _static("nebius")
    windows = {m.name: m.context_window for m in models}
    assert windows["zai-org/GLM-5.2"] == 432_000
    assert windows["MiniMaxAI/MiniMax-M3"] == 1_048_576


def test_every_nebius_model_has_a_price_lookup():
    _, models = _static("nebius")
    assert [m.name for m in models if get_rates("nebius", m.name) is None] == []


def test_model_help_examples_are_offered_models():
    from lobster.cli import app
    from lobster.cli_internal.command_registry import build_manifest

    offered = {m.name for name in STATIC for m in _static(name)[1]}
    examples = {
        example.strip()
        for command in build_manifest(app)["commands"]
        for arg in command["args"]
        if arg["name"] == "model" and "(e.g.," in (arg.get("help") or "")
        for example in arg["help"].split("(e.g.,")[1].split(")")[0].split(",")
    }
    assert examples and examples <= offered, sorted(examples - offered)
