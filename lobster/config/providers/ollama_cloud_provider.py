"""Direct Ollama Cloud inference and lazy hosted model discovery."""

import logging
import os
import threading
import time
from dataclasses import replace
from typing import Any, ClassVar, Optional

from lobster.config.providers.base_provider import ILLMProvider, ModelInfo
from lobster.config.providers.request_bounds import (
    chat_openai_kwargs,
    with_request_bounds,
)
from lobster.config.providers.stream_usage_hint import with_stream_usage_hint

logger = logging.getLogger(__name__)
_BASE_URL = "https://ollama.com/v1"
_SHOW_URL = "https://ollama.com/api/show"
# One budget, in seconds, for all context lookups of a discovery run.
_SHOW_DEADLINE = 5.0
_DEFAULT_MODEL = "glm-5.3"
# USD / million tokens, standard (peak) input/output rates read 2026-11-27 from
# https://ollama.com/pricing ; cached-input and off-peak discounts are not estimated.
# Tag variants (:0813, :1017, :31b) take the price row of their library model.
_PRICING = {
    "beam": (0.125, 0.4),
    "deepseek-v4-pro:0813": (1.32, 3.96),
    "deepseek-v4.1-flash": (0.3, 1.2),
    "deepseek-v4.1-flash:1017": (0.3, 1.2),
    "gemma4:31b": (0.14, 0.4),
    "glm-5.2": (1.4, 4.4),
    "glm-5.3": (1.4, 4.4),
    "glm-5.3-flash": (0.15, 0.5),
    "gpt-oss:120b": (0.15, 0.6),
    "gpt-oss:20b": (0.07, 0.3),
    "hy4": (0.834, 2.501),
    "inkling-2-small": (0.3, 1.0),
    "kimi-k2.6": (0.95, 4.0),
    "kimi-k2.7-code": (0.95, 4.0),
    "kimi-k3": (3.0, 15.0),
    "kimi-k3.1-pro": (2.0, 10.0),
    "mimo-v2.6-flash": (0.14, 0.28),
    "mimo-v2.6-pro": (0.435, 0.87),
    "minimax-m3": (0.6, 2.4),
    "minimax-m3.1-flash": (0.15, 0.6),
    "mistral-large-4": (0.7, 2.1),
    "muse-spark-open": (1.25, 4.25),
    "nemotron-3-super": (0.015, 0.6),
    "nemotron-3-ultra": (0.1, 3.0),
}
# Context windows: POST https://ollama.com/api/show, model_info.*.context_length.
_CONTEXT = {
    "beam": 1_048_576,
    "deepseek-v4-pro:0813": 1_048_576,
    "deepseek-v4.1-flash": 1_048_576,
    "deepseek-v4.1-flash:1017": 1_048_576,
    "gemma4:31b": 262_144,
    "glm-5.2": 1_048_576,
    "glm-5.3": 1_048_576,
    "glm-5.3-flash": 1_048_576,
    "gpt-oss:120b": 131_072,
    "gpt-oss:20b": 131_072,
    "hy4": 1_048_576,
    "inkling-2-small": 1_048_576,
    "kimi-k2.6": 262_144,
    "kimi-k2.7-code": 262_144,
    "kimi-k3": 1_048_576,
    "kimi-k3.1-pro": 1_048_576,
    "mimo-v2.6-flash": 1_048_576,
    "mimo-v2.6-pro": 1_048_576,
    "minimax-m3": 512_000,
    "minimax-m3.1-flash": 1_000_000,
    "mistral-large-4": 1_048_576,
    "muse-spark-open": 1_048_576,
    "nemotron-3-super": 262_144,
    "nemotron-3-ultra": 262_144,
}


def _default_first(names) -> list[str]:
    return sorted(names, key=lambda n: (n != _DEFAULT_MODEL, n))


def _show_contexts(names) -> dict[str, int]:
    """Context windows that /api/show reports; a model it cannot answer for is left out."""
    import requests

    contexts = {}
    deadline = time.monotonic() + _SHOW_DEADLINE
    for name in sorted(names):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            response = requests.post(
                _SHOW_URL,
                json={"model": name},
                timeout=remaining,
                allow_redirects=False,
            )
            info = response.json() if response.status_code == 200 else None
        except (requests.RequestException, ValueError):
            continue
        info = info.get("model_info") if isinstance(info, dict) else None
        if not isinstance(info, dict):
            continue
        for key, ctx in info.items():
            if key.endswith(".context_length") and type(ctx) is int:
                if 0 < ctx <= 10_000_000:
                    contexts[name] = ctx
                break
    return contexts


class OllamaCloudProvider(ILLMProvider):
    """Ollama's hosted service; no local daemon or model pull required."""

    _default_context_window = 8192
    _models_cache: ClassVar[Optional[list[ModelInfo]]] = None
    _cache_lock: ClassVar[threading.Lock] = threading.Lock()

    @property
    def name(self) -> str:
        return "ollama-cloud"

    @property
    def display_name(self) -> str:
        return "Ollama Cloud"

    def is_configured(self) -> bool:
        return bool(os.environ.get("OLLAMA_API_KEY", "").strip())

    def is_available(self) -> bool:
        return self.is_configured()

    def check_dependencies(self) -> None:
        try:
            import langchain_openai  # noqa: F401
        except ImportError as exc:
            from lobster.core.component_registry import get_install_command

            raise ImportError(
                "Ollama Cloud support is not installed. "
                f"Install with: {get_install_command('openai', is_extra=True)}"
            ) from exc

    def get_default_model(self) -> str:
        return _DEFAULT_MODEL

    @staticmethod
    def _model_info(name: str, context: Optional[int] = None) -> ModelInfo:
        prices = _PRICING.get(name, (None, None))
        return ModelInfo(
            name=name,
            display_name=name,
            description="Hosted completion and tool-calling model"
            + (" (pricing unknown)" if prices[0] is None else ""),
            provider="ollama-cloud",
            context_window=context or _CONTEXT.get(name, 8192),
            is_default=name == _DEFAULT_MODEL,
            input_cost_per_million=prices[0],
            output_cost_per_million=prices[1],
        )

    @classmethod
    def static_models(cls) -> list[ModelInfo]:
        """Pricing initialization must not trigger discovery or network requests."""
        return [cls._model_info(name) for name in _default_first(_PRICING)]

    def _fetch_models(self) -> list[ModelInfo]:
        import requests

        response = requests.get(
            "https://ollama.com/api/tags", timeout=5, allow_redirects=False
        )
        if response.status_code != 200:
            raise ValueError("Hosted catalog unavailable")
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            raise ValueError("Invalid hosted catalog")
        names = set()
        for item in payload["models"]:
            if not isinstance(item, dict):
                continue
            name, caps = item.get("name"), item.get("capabilities")
            if (
                isinstance(name, str)
                and name.strip()
                and len(name) <= 256
                and not any(c.isspace() or ord(c) < 32 for c in name)
                and isinstance(caps, list)
                and "completion" in caps
                and "tools" in caps
            ):
                names.add(name)
        if not names:
            raise ValueError("No usable hosted models")
        contexts = _show_contexts(names - set(_CONTEXT))
        return [
            self._model_info(name, contexts.get(name)) for name in _default_first(names)
        ]

    def list_models(self) -> list[ModelInfo]:
        with self._cache_lock:
            if self.__class__._models_cache is None:
                try:
                    models = self._fetch_models()
                except Exception:
                    logger.warning(
                        "Ollama Cloud discovery unavailable; using fallback catalog"
                    )
                    models = self.static_models()
                self.__class__._models_cache = models
            return [replace(model) for model in self.__class__._models_cache]

    def create_chat_model(
        self,
        model_id: str,
        temperature: float = 1.0,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> Any:
        self.check_dependencies()
        from langchain_openai import ChatOpenAI

        api_key = kwargs.pop("api_key", None) or os.environ.get("OLLAMA_API_KEY", "")
        if not api_key.strip():
            raise ValueError("Set OLLAMA_API_KEY to use Ollama Cloud")
        # langchain-openai asks for streamed usage only on the default OpenAI base URL;
        # a custom one would return none, and the run would be costed as 0 tokens.
        kwargs.setdefault("stream_usage", True)
        llm = ChatOpenAI(
            model=model_id,
            api_key=api_key.strip(),
            base_url=_BASE_URL,
            temperature=temperature,
            max_tokens=max_tokens,
            **chat_openai_kwargs(kwargs),
        )
        return with_stream_usage_hint(with_request_bounds(llm))

    def get_configuration_help(self) -> str:
        return "Get an API key at https://ollama.com/settings/keys and set OLLAMA_API_KEY. Default model: glm-5.3. No local Ollama installation required."


from lobster.config.providers.registry import ProviderRegistry

ProviderRegistry.register(OllamaCloudProvider())
