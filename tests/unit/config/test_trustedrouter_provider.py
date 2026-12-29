"""Tests for the TrustedRouter provider."""

import io
import json
from types import SimpleNamespace

import httpx
import pytest
import typer
from rich.console import Console

pytest.importorskip("langchain_openai", reason="langchain_openai not installed")

from lobster.config.providers import trustedrouter_provider
from lobster.config.providers.trustedrouter_provider import TrustedRouterProvider

KEY = "sk-tr-test-key"


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(TrustedRouterProvider, "_models_cache", None)


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", KEY)
    return TrustedRouterProvider()


def answers(monkeypatch, payload, status=200):
    """Answer ``httpx.get`` with *payload*; returns the requests that were made."""
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status, json=payload)

    def get(url, **kwargs):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            return client.get(url, **kwargs)

    monkeypatch.setattr(httpx, "get", get)
    return seen


def row(model_id="vendor/model", **fields):
    return {
        "id": model_id,
        "name": "Vendor: Model",
        "description": "",
        "context_length": 1000,
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        **fields,
    }


# ---- the live list ------------------------------------------------------------


def test_the_public_list_is_fetched_once_and_without_the_key(provider, monkeypatch):
    seen = answers(monkeypatch, {"data": [row()]})

    models = provider.list_models()

    assert provider.list_models() is models
    assert [str(r.url) for r in seen] == [
        "https://api.trustedrouter.com/v1/models?output_modalities=text&view=compact"
    ]
    assert "authorization" not in seen[0].headers
    assert KEY not in str(seen[0].headers)
    [model] = models
    assert (model.name, model.display_name) == ("vendor/model", "Vendor: Model")
    assert (model.provider, model.context_window) == ("trustedrouter", 1000)
    assert (model.input_cost_per_million, model.output_cost_per_million) == (1.0, 2.0)


def test_an_entry_of_an_unknown_shape_does_not_cost_the_list(provider, monkeypatch):
    answers(
        monkeypatch,
        {
            "data": [
                None,
                "text",
                {},
                {"id": 7},
                {"id": "vendor/bare"},
                row("vendor/nulls", name=None, context_length=None, pricing=None),
                row("vendor/odd", context_length="1M", pricing=["free"]),
                row("vendor/alias", pricing={"prompt": "-1", "completion": "-1"}),
                row("anthropic/claude-sonnet-5.5"),
            ]
        },
    )

    models = {m.name: m for m in provider.list_models()}

    assert list(models) == [
        "vendor/bare",
        "vendor/nulls",
        "vendor/odd",
        "vendor/alias",
        "anthropic/claude-sonnet-5.5",
    ]
    for name in list(models)[:3]:
        assert models[name].display_name, name
        assert models[name].context_window is None, name
        assert models[name].input_cost_per_million is None, name
    # A router alias has no price of its own: unknown, not free and not negative.
    assert models["vendor/alias"].input_cost_per_million is None
    assert [m.name for m in models.values() if m.is_default] == [
        provider.get_default_model()
    ]


@pytest.mark.parametrize(
    "payload,status",
    [({"error": "down"}, 503), ({"data": []}, 200), ({"data": None}, 200), ([], 200)],
)
def test_without_a_usable_list_the_curated_models_are_offered(
    provider, monkeypatch, payload, status
):
    seen = answers(monkeypatch, payload, status)

    assert provider.list_models() == provider.static_models()
    provider.list_models()
    assert len(seen) == 1  # kept for the process, like the live list


def test_a_live_model_is_priced_and_a_curated_price_is_kept(provider, monkeypatch):
    from lobster.config import settings

    monkeypatch.setattr(settings, "_MODEL_PRICING_CACHE", {"kept/model": {"x": 1}})
    answers(monkeypatch, {"data": [row("new/model"), row("kept/model")]})

    provider.list_models()

    table = settings.get_model_pricing()
    assert table["new/model"]["output_per_million"] == 2.0
    assert table["kept/model"] == {"x": 1}


def test_validate_model_uses_the_list_only_once_it_is_loaded(provider, monkeypatch):
    assert provider.validate_model("any/model") is True
    assert provider.validate_model("") is False
    answers(monkeypatch, {"data": [row()]})
    provider.list_models()
    assert provider.validate_model("vendor/model") is True
    assert provider.validate_model("any/model") is False


# ---- requests -----------------------------------------------------------------


def test_a_chat_request_goes_to_trustedrouter_with_the_title(provider):
    seen = []

    def handler(request):
        seen.append(request)
        message = {"role": "assistant", "content": "hi"}
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "z-ai/glm-5.3",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    llm = provider.create_chat_model(
        "z-ai/glm-5.3",
        temperature=0.5,
        max_tokens=64,
        disable_streaming=True,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    assert llm.invoke("hello").content == "hi"
    [request] = seen
    assert str(request.url) == "https://api.trustedrouter.com/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["x-title"] == "Lobster AI"
    assert "http-referer" not in request.headers
    body = json.loads(request.content)
    assert body["model"] == "z-ai/glm-5.3"
    assert body["temperature"] == 0.5


def test_another_providers_key_is_never_used(monkeypatch):
    monkeypatch.delenv("TRUSTEDROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-other")
    provider = TrustedRouterProvider()

    assert provider.is_configured() is False
    with pytest.raises(ValueError, match="TRUSTEDROUTER_API_KEY"):
        provider.create_chat_model("z-ai/glm-5.3")
    seen = answers(monkeypatch, {})
    assert provider.verify_connection() == (False, "TRUSTEDROUTER_API_KEY not set")
    assert seen == []


@pytest.mark.parametrize(
    "status,payload,ok,text",
    [
        (200, {"data": {"limit_remaining": 8.75}}, True, "$8.7500 of its limit left"),
        (200, {"data": {"limit_remaining": None}}, True, "key valid"),
        (200, {"data": {"limit_remaining": 0}}, False, "spending limit"),
        (401, {"error": {}}, False, "Invalid API key"),
        (500, {"error": {}}, False, "TrustedRouter verification failed"),
        (200, {}, False, "TrustedRouter verification failed"),
    ],
)
def test_the_key_is_checked_without_a_model_call(
    provider, monkeypatch, status, payload, ok, text
):
    seen = answers(monkeypatch, payload, status)

    valid, message = provider.verify_connection()

    assert valid is ok
    assert text in message
    assert KEY not in message
    [request] = seen
    assert (request.method, str(request.url)) == (
        "GET",
        "https://api.trustedrouter.com/v1/key",
    )
    assert request.headers["authorization"] == f"Bearer {KEY}"


# ---- setup --------------------------------------------------------------------


def test_the_help_names_the_key_and_the_default_model(provider):
    text = provider.get_configuration_help()
    assert "TRUSTEDROUTER_API_KEY" in text
    assert "https://trustedrouter.com/console/api-keys" in text
    assert provider.get_default_model() in text


def test_openrouter_still_prices_an_id_both_list():
    """With no active provider the merged table keeps the price it had before."""
    from lobster.config.providers.registry import ProviderRegistry

    model = "anthropic/claude-sonnet-5.5"
    price = {
        name: ProviderRegistry.get_all_models_with_pricing(name)[model]
        for name in ("openrouter", "trustedrouter")
    }
    assert price["openrouter"] != price["trustedrouter"]
    assert ProviderRegistry.get_all_models_with_pricing()[model] == price["openrouter"]


def test_the_wizard_answer_is_saved(tmp_path):
    from lobster.ui.bridge.init_adapter import apply_tui_init_result

    workspace = tmp_path / ".lobster_workspace"
    apply_tui_init_result(
        {"provider": "trustedrouter", "api_key": KEY, "model_id": "z-ai/glm-5.3"},
        workspace_path=workspace,
        env_path=tmp_path / ".env",
    )

    assert f"TRUSTEDROUTER_API_KEY={KEY}" in (tmp_path / ".env").read_text()
    saved = json.loads((workspace / "provider_config.json").read_text())
    assert saved["global_provider"] == "trustedrouter"
    assert saved["trustedrouter_model"] == "z-ai/glm-5.3"


def test_the_wizard_offers_the_curated_models_without_the_network(monkeypatch):
    from lobster.config.providers.ollama_cloud_provider import OllamaCloudProvider
    from lobster.ui.wizard.manifest import build_init_manifest

    monkeypatch.setattr(OllamaCloudProvider, "list_models", lambda self: [])
    monkeypatch.setattr(
        TrustedRouterProvider, "list_models", lambda self: pytest.fail("network")
    )

    manifest = build_init_manifest(detect_ollama=False)

    [entry] = [p for p in manifest.providers if p.name == "trustedrouter"]
    assert [c.key for c in entry.credentials] == ["TRUSTEDROUTER_API_KEY"]
    assert [m.name for m in entry.models] == [
        m.name for m in trustedrouter_provider._FALLBACK_MODELS
    ]


@pytest.fixture
def init(tmp_path, monkeypatch):
    """Run ``lobster init --non-interactive`` with TrustedRouter's flag."""
    import inspect

    from lobster.cli_internal.commands.heavy import init_commands

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOBSTER_WORKSPACE", str(tmp_path / ".lobster_workspace"))
    monkeypatch.delenv("TRUSTEDROUTER_API_KEY", raising=False)
    output = io.StringIO()
    monkeypatch.setattr(init_commands, "console", Console(file=output, width=200))

    def run(**options):
        kwargs = {}
        for name, param in inspect.signature(
            init_commands.init_impl
        ).parameters.items():
            default = param.default
            if isinstance(default, typer.models.OptionInfo):
                default = default.default
            kwargs[name] = None if default is inspect.Parameter.empty else default
        kwargs.update(
            non_interactive=True, force=True, skip_extras=True, skip_ssl_test=True
        )
        with pytest.raises(typer.Exit) as stopped:
            init_commands.init_impl(**{**kwargs, **options})
        env = tmp_path / ".env"
        return SimpleNamespace(
            code=stopped.value.exit_code,
            text=output.getvalue(),
            env=env.read_text() if env.exists() else "",
        )

    return run


def test_the_init_flag_configures_the_provider(init, tmp_path):
    result = init(trustedrouter_key=f" {KEY} ")

    assert result.code == 0, result.text
    assert f"TRUSTEDROUTER_API_KEY={KEY}\n" in result.env + "\n"
    saved = (tmp_path / ".lobster_workspace" / "provider_config.json").read_text()
    assert json.loads(saved)["global_provider"] == "trustedrouter"


def test_an_empty_init_flag_is_refused(init):
    result = init(trustedrouter_key="  ")
    assert result.code == 1
    assert "TrustedRouter API key cannot be empty" in result.text


def test_an_earlier_provider_flag_wins_and_is_named(init):
    result = init(trustedrouter_key=KEY, openrouter_key="sk-or-other")
    assert result.code == 0, result.text
    assert "Using OpenRouter" in result.text
    assert "OPENROUTER_API_KEY=sk-or-other" in result.env
    assert "TRUSTEDROUTER_API_KEY" not in result.env
