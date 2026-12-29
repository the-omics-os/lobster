import io
import json
import re
import subprocess  # nosec B404 # test inspects subprocess call arguments
import time
from pathlib import Path

import pytest
import typer
from rich.console import Console

from lobster.cli_internal.commands.heavy.init_commands import init_impl
from lobster.ui.bridge.go_tui_bridge import BridgeError, run_init_wizard


def test_init_force_go_skips_reconfirm_and_uses_go_wizard(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOBSTER_WORKSPACE", raising=False)
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=test\n", encoding="utf-8")
    # TTY guard: pretend stdin is a terminal so the interactive path proceeds
    monkeypatch.setattr(
        "sys.stdin", type("FakeTTY", (), {"isatty": lambda self: True})()
    )

    seen = {}

    def _unexpected_confirm(*args, **kwargs):
        raise AssertionError("Confirm.ask should not be called for --force")

    def _fake_run_init_wizard(
        binary_path, *, theme="lobster-dark", timeout=300, lamin_default=None, **_
    ):
        seen["binary_path"] = binary_path
        seen["theme"] = theme
        seen["timeout"] = timeout
        return {
            "provider": "anthropic",
            "api_key": "sk-ant-test",
            "api_key_secondary": "",
            "profile": "production",
            "agents": [],
            "ncbi_key": "",
            "cloud_key": "",
            "ollama_model": "",
            "cancelled": False,
        }

    def _fake_apply(result, workspace_path, env_path, global_config=False):
        seen["result"] = result
        seen["workspace_path"] = workspace_path
        seen["env_path"] = env_path
        seen["global_config"] = global_config

    monkeypatch.setattr(
        "lobster.cli_internal.commands.heavy.init_commands.Confirm.ask",
        _unexpected_confirm,
    )
    monkeypatch.setattr(
        "lobster.ui.bridge.binary_finder.find_tui_binary",
        lambda: "/fake/lobster-tui",
    )
    monkeypatch.setattr(
        "lobster.ui.bridge.go_tui_bridge.run_init_wizard",
        _fake_run_init_wizard,
    )
    monkeypatch.setattr(
        "lobster.ui.bridge.init_adapter.apply_tui_init_result",
        _fake_apply,
    )

    with pytest.raises(typer.Exit) as exc_info:
        init_impl(
            global_config=False,
            force=True,
            non_interactive=False,
            anthropic_key=None,
            bedrock_access_key=None,
            bedrock_secret_key=None,
            use_ollama=False,
            ollama_model=None,
            gemini_key=None,
            openai_key=None,
            profile=None,
            ncbi_key=None,
            cloud_key=None,
            cloud_endpoint=None,
            skip_ssl_test=False,
            ssl_verify=None,
            ssl_cert_path=None,
            agents=None,
            preset=None,
            auto_agents=False,
            agents_description=None,
            skip_docling=False,
            install_docling=False,
            install_vector_search=False,
            skip_extras=True,
            ui_mode="go",
        )

    assert exc_info.value.exit_code == 0
    assert seen["binary_path"] == "/fake/lobster-tui"
    assert seen["workspace_path"] == tmp_path / ".lobster_workspace"
    assert seen["env_path"] == tmp_path / ".env"
    assert seen["result"]["provider"] == "anthropic"
    assert len(list(tmp_path.glob(".env.backup.*"))) == 1


def test_init_go_cancel_exits_without_classic_fallback(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOBSTER_WORKSPACE", raising=False)
    monkeypatch.setattr(
        "sys.stdin", type("FakeTTY", (), {"isatty": lambda self: True})()
    )

    seen = {}

    def _fake_run_init_wizard(
        binary_path, *, theme="lobster-dark", timeout=300, lamin_default=None, **rest
    ):
        seen.update(rest)
        return {"cancelled": True}

    def _unexpected_classic_fallback(*args, **kwargs):
        raise AssertionError("classic init should not run after Go cancel")

    monkeypatch.setattr(
        "lobster.ui.bridge.binary_finder.find_tui_binary",
        lambda: "/fake/lobster-tui",
    )
    monkeypatch.setattr(
        "lobster.ui.bridge.go_tui_bridge.run_init_wizard",
        _fake_run_init_wizard,
    )
    monkeypatch.setattr(
        "lobster.cli_internal.commands.heavy.init_commands._perform_agent_selection_interactive",
        _unexpected_classic_fallback,
    )

    with pytest.raises(typer.Exit) as exc_info:
        init_impl(
            global_config=False,
            force=False,
            non_interactive=False,
            anthropic_key=None,
            bedrock_access_key=None,
            bedrock_secret_key=None,
            use_ollama=False,
            ollama_model=None,
            gemini_key=None,
            openai_key=None,
            profile=None,
            ncbi_key=None,
            cloud_key=None,
            cloud_endpoint=None,
            skip_ssl_test=False,
            ssl_verify=None,
            ssl_cert_path=None,
            agents=None,
            preset=None,
            auto_agents=False,
            agents_description=None,
            skip_docling=False,
            install_docling=False,
            install_vector_search=False,
            skip_extras=True,
            ui_mode="go",
        )

    assert exc_info.value.exit_code == 1  # esc: a cancel, not an interrupt
    from lobster.ui.wizard.manifest import model_catalog

    # The wizard offers the models `lobster config` offers.
    assert seen["model_catalog"] is model_catalog


def test_run_init_wizard_reads_result_file_without_capture(monkeypatch, tmp_path):
    seen = {}

    def _fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        result_path = Path(cmd[cmd.index("--result-file") + 1])
        result_path.write_text(
            json.dumps({"provider": "anthropic", "cancelled": False}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("lobster.ui.bridge.go_tui_bridge.subprocess.run", _fake_run)

    payload = run_init_wizard("/fake/lobster-tui")

    assert payload == {"provider": "anthropic", "cancelled": False}
    assert "--result-file" in seen["cmd"]
    assert seen["kwargs"]["text"] is True
    assert "capture_output" not in seen["kwargs"]


def test_run_init_wizard_returns_cancelled_payload_from_result_file(monkeypatch):
    def _fake_run(cmd, **kwargs):
        result_path = Path(cmd[cmd.index("--result-file") + 1])
        result_path.write_text(json.dumps({"cancelled": True}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr("lobster.ui.bridge.go_tui_bridge.subprocess.run", _fake_run)

    payload = run_init_wizard("/fake/lobster-tui")

    assert payload == {"cancelled": True}


def test_run_init_wizard_raises_when_result_missing(monkeypatch):
    def _fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr("lobster.ui.bridge.go_tui_bridge.subprocess.run", _fake_run)

    with pytest.raises(BridgeError, match="exit code 1"):
        run_init_wizard("/fake/lobster-tui")


def _run_auto_init():
    return init_impl(
        global_config=False,
        force=False,
        non_interactive=False,
        anthropic_key=None,
        bedrock_access_key=None,
        bedrock_secret_key=None,
        use_ollama=False,
        ollama_model=None,
        gemini_key=None,
        openai_key=None,
        profile=None,
        ncbi_key=None,
        cloud_key=None,
        cloud_endpoint=None,
        skip_ssl_test=False,
        ssl_verify=None,
        ssl_cert_path=None,
        agents=None,
        preset=None,
        auto_agents=False,
        agents_description=None,
        skip_docling=False,
        install_docling=False,
        install_vector_search=False,
        skip_extras=True,
        ui_mode="auto",
    )


@pytest.mark.parametrize("signal_code", [130, -2])
def test_run_init_wizard_maps_sigint_exit_to_cancelled(monkeypatch, signal_code):
    monkeypatch.setattr(
        "lobster.ui.bridge.go_tui_bridge.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, signal_code),
    )

    assert run_init_wizard("/fake/lobster-tui") == {
        "cancelled": True,
        "interrupted": True,
    }


def test_init_ctrl_c_in_go_wizard_cancels_without_fallback(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOBSTER_WORKSPACE", raising=False)
    monkeypatch.setattr(
        "sys.stdin", type("FakeTTY", (), {"isatty": lambda self: True})()
    )
    # Other tests purge CLI modules, so patch the globals init_impl really uses;
    # the shared console may also hold a stream closed by an earlier test.
    out = io.StringIO()
    monkeypatch.setitem(init_impl.__globals__, "console", Console(file=out, width=200))

    def _interrupted(binary_path, **kwargs):
        raise KeyboardInterrupt

    def _no_fallback(*args, **kwargs):
        raise AssertionError("no second wizard after Ctrl+C")

    monkeypatch.setattr(
        "lobster.ui.bridge.binary_finder.find_tui_binary", lambda: "/fake/lobster-tui"
    )
    monkeypatch.setattr("lobster.ui.bridge.go_tui_bridge.run_init_wizard", _interrupted)
    monkeypatch.setattr(
        "lobster.ui.bridge.questionary_fallback.run_questionary_init", _no_fallback
    )
    monkeypatch.setattr(
        "lobster.cli_internal.commands.heavy.init_commands._ask_language", _no_fallback
    )

    try:
        _run_auto_init()
    except typer.Exit as exit_:
        assert exit_.exit_code == 130  # interrupted
    except KeyboardInterrupt:
        pytest.fail("KeyboardInterrupt escaped lobster init")
    else:
        pytest.fail("init did not exit")

    assert "falling back" not in out.getvalue()
    assert "cancelled" in out.getvalue().lower()
    assert not (tmp_path / ".env").exists()


def test_init_ctrl_c_after_go_wizard_is_not_reported_as_cancelled(
    monkeypatch, tmp_path
):
    """Files may already be written: it says how to finish, not "cancelled"."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOBSTER_WORKSPACE", raising=False)
    monkeypatch.setattr(
        "sys.stdin", type("FakeTTY", (), {"isatty": lambda self: True})()
    )
    out = io.StringIO()
    monkeypatch.setitem(init_impl.__globals__, "console", Console(file=out, width=200))

    def _interrupted_after_wizard(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "lobster.ui.bridge.binary_finder.find_tui_binary", lambda: "/fake/lobster-tui"
    )
    monkeypatch.setattr(
        "lobster.ui.bridge.go_tui_bridge.run_init_wizard",
        lambda binary_path, **kwargs: {"provider": "anthropic", "api_key": "k"},
    )
    monkeypatch.setitem(
        init_impl.__globals__,
        "_postprocess_tui_init_result",
        _interrupted_after_wizard,
    )

    try:
        with pytest.raises(typer.Exit) as exc:
            _run_auto_init()
    except KeyboardInterrupt:  # would also stop pytest itself
        pytest.fail("the Ctrl-C escaped init")
    assert exc.value.exit_code == 130  # interrupted
    said = " ".join(out.getvalue().split())
    assert "cancelled" not in said.lower()
    assert (
        "Interrupted while saving the setup; run lobster init --force to finish it."
        in said
    )


def _result_written(cmd, provider="ollama-cloud"):
    Path(cmd[cmd.index("--result-file") + 1]).write_text(
        json.dumps({"provider": provider}), encoding="utf-8"
    )
    return subprocess.CompletedProcess(cmd, 0)


def test_run_init_wizard_hands_the_model_catalog_to_the_wizard(monkeypatch):
    catalog = {
        "ollama-cloud": [
            {"name": "glm-5.3", "description": "Hosted model", "is_default": True}
        ]
    }
    seen = {}

    def _fake_run(cmd, **kwargs):
        path = Path(kwargs["env"]["LOBSTER_INIT_MODELS_FILE"])
        deadline = time.monotonic() + 5  # written in the background
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        seen["catalog"] = json.loads(path.read_text(encoding="utf-8"))
        seen["path"] = path
        return _result_written(cmd)

    monkeypatch.setattr("lobster.ui.bridge.go_tui_bridge.subprocess.run", _fake_run)

    assert run_init_wizard("/fake/lobster-tui", model_catalog=lambda: catalog) == {
        "provider": "ollama-cloud"
    }
    assert seen["catalog"] == catalog
    assert not seen["path"].parent.exists()


def test_run_init_wizard_without_a_catalog_names_no_file(monkeypatch):
    monkeypatch.setenv("LOBSTER_INIT_MODELS_FILE", "/from/the/shell.json")
    seen = {}

    def _fake_run(cmd, **kwargs):
        seen["env"] = kwargs["env"]
        return _result_written(cmd, "anthropic")

    monkeypatch.setattr("lobster.ui.bridge.go_tui_bridge.subprocess.run", _fake_run)

    run_init_wizard("/fake/lobster-tui")
    assert "LOBSTER_INIT_MODELS_FILE" not in seen["env"]


def test_run_init_wizard_keeps_going_when_the_catalog_fails(monkeypatch):
    seen = {}

    def _broken():
        raise RuntimeError("no network")

    def _fake_run(cmd, **kwargs):
        path = Path(kwargs["env"]["LOBSTER_INIT_MODELS_FILE"])
        time.sleep(0.2)
        seen["written"] = path.exists()
        return _result_written(cmd)

    monkeypatch.setattr("lobster.ui.bridge.go_tui_bridge.subprocess.run", _fake_run)

    assert run_init_wizard("/fake/lobster-tui", model_catalog=_broken) == {
        "provider": "ollama-cloud"
    }
    assert seen["written"] is False


def test_model_catalog_lists_what_lobster_config_lists(monkeypatch):
    from lobster.config.providers import ollama_cloud_provider
    from lobster.config.providers.anthropic_provider import AnthropicProvider
    from lobster.config.providers.ollama_cloud_provider import OllamaCloudProvider
    from lobster.ui.wizard.manifest import model_catalog

    default = ollama_cloud_provider._DEFAULT_MODEL
    live = [
        OllamaCloudProvider._model_info(default),
        OllamaCloudProvider._model_info("kimi-k3"),
    ]
    monkeypatch.setattr(OllamaCloudProvider, "list_models", lambda self: live)

    catalog = model_catalog()

    assert [m["name"] for m in catalog["ollama-cloud"]] == [default, "kimi-k3"]
    assert [m["is_default"] for m in catalog["ollama-cloud"]] == [True, False]
    assert [m["name"] for m in catalog["anthropic"]] == [
        m.name for m in AnthropicProvider.KNOWN_MODELS
    ]
    assert "ollama" not in catalog  # local models come from detection
    json.dumps(catalog)


def test_model_catalog_offers_openrouters_curated_models(monkeypatch):
    """OpenRouter has no KNOWN_MODELS; its curated, offline list is offered."""
    from lobster.config.providers.ollama_cloud_provider import OllamaCloudProvider
    from lobster.config.providers.openrouter_provider import OpenRouterProvider
    from lobster.ui.wizard.manifest import model_catalog

    monkeypatch.setattr(OllamaCloudProvider, "list_models", lambda self: [])
    monkeypatch.setattr(
        OpenRouterProvider, "list_models", lambda self: pytest.fail("network")
    )

    catalog = model_catalog()

    curated = OpenRouterProvider().static_models()
    assert [m["name"] for m in catalog["openrouter"]] == [m.name for m in curated]
    assert [m["name"] for m in catalog["openrouter"] if m["is_default"]] == [
        OpenRouterProvider().get_default_model()
    ]


def test_go_fallback_offers_each_providers_python_default():
    """Without the Python list, the Go wizard offers one model per provider: the
    provider's own default, as Python names it."""
    from lobster.config.providers.registry import get_provider

    wizard = (
        Path(__file__).resolve().parents[3]
        / "lobster-tui/internal/initwizard/wizard.go"
    ).read_text()
    names = dict(re.findall(r'(provider\w+)\s*=\s*"([^"]+)"', wizard))
    body = wizard[wizard.index("func providerModels()") :]
    body = body[: body.index("\n}\n")]
    blocks = re.findall(r"(provider\w+): \{(.*?)\n\t\t\},", body, re.S)
    assert {names[const] for const, _ in blocks} == {
        "anthropic",
        "bedrock",
        "openai",
        "gemini",
        "azure",
        "openrouter",
        "ollama-cloud",
        "nebius",
        "trustedrouter",
    }
    for const, block in blocks:
        provider = names[const]
        offered = re.findall(r'Name: "([^"]+)"', block)
        assert offered == [get_provider(provider).get_default_model()], provider
        assert "IsDefault: true" in block, provider


def test_the_model_catalog_prints_nothing_over_the_wizard(monkeypatch):
    """Offline, the Ollama Cloud fallback warned from the catalog thread while the
    wizard owned the terminal, and the warning stood above the wizard."""
    import logging

    seen = []

    class _Keep(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    def _warns():
        logging.getLogger("lobster.config.providers.x").warning("catalog fallback")
        return {"ollama-cloud": []}

    def _fake_run(cmd, **kwargs):
        path = Path(kwargs["env"]["LOBSTER_INIT_MODELS_FILE"])
        deadline = time.monotonic() + 5  # written in the background
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        seen.append("written" if path.exists() else "not written")
        logging.getLogger("lobster.x").warning("from the main thread")
        return _result_written(cmd)

    monkeypatch.setattr("lobster.ui.bridge.go_tui_bridge.subprocess.run", _fake_run)
    keep = _Keep(level=logging.DEBUG)
    logging.getLogger().addHandler(keep)
    try:
        run_init_wizard("/fake/lobster-tui", model_catalog=_warns)
    finally:
        logging.getLogger().removeHandler(keep)
    assert seen == ["written", "from the main thread"]
