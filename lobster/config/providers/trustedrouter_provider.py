"""
TrustedRouter provider implementation.

TrustedRouter is an OpenAI-compatible gateway to models from many vendors.
Uses the OpenAI API protocol — no new LangChain packages required.

API key setup: https://trustedrouter.com/console/api-keys
Model catalog:  https://trustedrouter.com/models

Architecture:
    - Implements ILLMProvider interface
    - Uses ChatOpenAI with base_url override (OpenAI-compatible API)
    - Lazy live catalog fetched from api.trustedrouter.com/v1/models on first
      list_models() call. The list is public, so the key is not sent with it
    - Class-level in-process cache — fetched once, never re-fetched
    - Curated fallback catalog used when network is unavailable

Model naming convention: "vendor/model-name" (e.g., "anthropic/claude-sonnet-5.5")

Example:
    >>> provider = TrustedRouterProvider()
    >>> if provider.is_configured():
    ...     models = provider.list_models()  # fetches live catalog on first call
    ...     llm = provider.create_chat_model("anthropic/claude-sonnet-5.5")
"""

import logging
import os
from typing import Any, ClassVar, List, Optional, Tuple

from lobster.config.providers.base_provider import ILLMProvider, ModelInfo
from lobster.config.providers.request_bounds import (
    chat_openai_kwargs,
    with_request_bounds,
)
from lobster.config.providers.stream_usage_hint import with_stream_usage_hint

logger = logging.getLogger(__name__)

# TrustedRouter API constants
_BASE_URL = "https://api.trustedrouter.com/v1"
_DEFAULT_HEADERS = {"X-Title": "Lobster AI"}
_ENV_VAR = "TRUSTEDROUTER_API_KEY"
_KEYS_URL = "https://trustedrouter.com/console/api-keys"
_DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"
# Text models only, without the long descriptions.
_CATALOG_PARAMS = {"output_modalities": "text", "view": "compact"}
_CATALOG_TIMEOUT = 15.0  # seconds; the list is several hundred kilobytes


# Curated fallback catalog, used when the live catalog fetch fails or httpx is unavailable.
# IDs, prices and context windows from https://api.trustedrouter.com/v1/models, read 2026-12-28.
_FALLBACK_MODELS: List[ModelInfo] = [
    ModelInfo(
        name="anthropic/claude-sonnet-5.5",
        display_name="Claude Sonnet 5.5",
        description="Default - best balance of capability, speed and cost",
        provider="trustedrouter",
        context_window=1000000,
        is_default=True,
        input_cost_per_million=2.11,
        output_cost_per_million=10.55,
    ),
    ModelInfo(
        name="anthropic/claude-opus-5.5",
        display_name="Claude Opus 5.5",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1000000,
        is_default=False,
        input_cost_per_million=4.22,
        output_cost_per_million=21.1,
    ),
    ModelInfo(
        name="anthropic/claude-haiku-5.5",
        display_name="Claude Haiku 5.5",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1000000,
        is_default=False,
        input_cost_per_million=0.1055,
        output_cost_per_million=0.5275,
    ),
    ModelInfo(
        name="anthropic/claude-fable-5.2",
        display_name="Claude Fable 5.2",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1000000,
        is_default=False,
        input_cost_per_million=8.44,
        output_cost_per_million=42.2,
    ),
    ModelInfo(
        name="openai/gpt-6.2-sol",
        display_name="GPT-6.2 Sol",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1050000,
        is_default=False,
        input_cost_per_million=2.11,
        output_cost_per_million=10.55,
    ),
    ModelInfo(
        name="openai/gpt-6.2-astra",
        display_name="GPT-6.2 Astra",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1050000,
        is_default=False,
        input_cost_per_million=8.44,
        output_cost_per_million=42.2,
    ),
    ModelInfo(
        name="openai/gpt-6.1-terra",
        display_name="GPT-6.1 Terra",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1050000,
        is_default=False,
        input_cost_per_million=1.055,
        output_cost_per_million=5.275,
    ),
    ModelInfo(
        name="openai/gpt-6-luna",
        display_name="GPT-6 Luna",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1050000,
        is_default=False,
        input_cost_per_million=0.1055,
        output_cost_per_million=0.5275,
    ),
    ModelInfo(
        name="google/gemini-4-neon",
        display_name="Gemini 4 Neon",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=3.165,
        output_cost_per_million=15.825,
    ),
    ModelInfo(
        name="google/gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=1.5825,
        output_cost_per_million=7.9125,
    ),
    ModelInfo(
        name="deepseek/deepseek-v4.1-flash",
        display_name="DeepSeek V4.1 Flash",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=0.01055,
        output_cost_per_million=0.2532,
    ),
    ModelInfo(
        name="deepseek/deepseek-v4-pro",
        display_name="DeepSeek V4 Pro 0423",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=0.15825,
        output_cost_per_million=0.633,
    ),
    ModelInfo(
        name="moonshotai/kimi-k3.1-pro",
        display_name="Kimi K3.1 Pro",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=0.2532,
        output_cost_per_million=4.1567,
    ),
    ModelInfo(
        name="z-ai/glm-5.3",
        display_name="GLM 5.3",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=0.1899,
        output_cost_per_million=1.477,
    ),
    ModelInfo(
        name="qwen/qwen3.8-flash",
        display_name="Qwen3.8 Flash",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=1000000,
        is_default=False,
        input_cost_per_million=0.119215,
        output_cost_per_million=0.40301,
    ),
    ModelInfo(
        name="x-ai/grok-4.7",
        display_name="Grok 4.7",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=500000,
        is_default=False,
        input_cost_per_million=2.11,
        output_cost_per_million=6.33,
    ),
    ModelInfo(
        name="meta-llama/llama-4-maverick",
        display_name="Llama 4 Maverick",
        description="Via TrustedRouter",
        provider="trustedrouter",
        context_window=524288,
        is_default=False,
        input_cost_per_million=0.5275,
        output_cost_per_million=1.5825,
    ),
]


def _per_million(price: Any) -> Optional[float]:
    """USD per token, as the API sends it, to USD per million tokens.

    ``None`` unless positive: a router alias has no price of its own (the API sends
    -1), and an unknown price must not count as free.
    """
    try:
        value = float(price) * 1_000_000
    except (TypeError, ValueError):
        return None
    return round(value, 6) if value > 0 else None


class TrustedRouterProvider(ILLMProvider):
    """
    TrustedRouter provider — models from many vendors behind one API key.

    TrustedRouter accepts requests in OpenAI API format and routes them to the
    model's host. Model names use the "vendor/model-name" format:
        - "anthropic/claude-sonnet-5.5"
        - "openai/gpt-6.2-sol"
        - "z-ai/glm-5.3"

    Usage:
        >>> provider = TrustedRouterProvider()
        >>> if not provider.is_configured():
        ...     print("Set TRUSTEDROUTER_API_KEY in .env")
        >>> models = provider.list_models()  # fetches live catalog on first call
        >>> llm = provider.create_chat_model("anthropic/claude-sonnet-5.5")
    """

    # Class-level in-process cache for live model catalog
    _models_cache: ClassVar[Optional[List[ModelInfo]]] = None

    @property
    def name(self) -> str:
        return "trustedrouter"

    @property
    def display_name(self) -> str:
        return "TrustedRouter"

    def check_dependencies(self) -> None:
        try:
            import langchain_openai  # noqa: F401
        except ImportError:
            from lobster.core.component_registry import get_install_command

            cmd = get_install_command("openai", is_extra=True)
            raise ImportError(
                f"langchain-openai package not installed. Install with: {cmd}"
            )

    def is_configured(self) -> bool:
        """Check if TRUSTEDROUTER_API_KEY is present and non-empty."""
        api_key = os.environ.get(_ENV_VAR)
        return bool(api_key and api_key.strip())

    def is_available(self) -> bool:
        """Check if TrustedRouter is accessible (equals is_configured for cloud providers)."""
        return self.is_configured()

    def get_default_model(self) -> str:
        """Get the recommended default model."""
        return _DEFAULT_MODEL

    def static_models(self) -> List[ModelInfo]:
        """Curated catalog with pricing. Never touches the network.

        Used for import-time pricing; ``list_models()`` fetches the live catalog
        on first explicit use.
        """
        return list(_FALLBACK_MODELS)

    def list_models(self) -> List[ModelInfo]:
        """
        List available models from TrustedRouter.

        On first call, fetches the live catalog from api.trustedrouter.com/v1/models
        and caches it in the class for the process lifetime. The list is public: the
        request carries no key. On network failure, on an answer that is not a model
        list, or if httpx is unavailable, returns the curated fallback catalog.
        """
        if TrustedRouterProvider._models_cache is not None:
            return TrustedRouterProvider._models_cache

        try:
            import httpx

            response = httpx.get(
                f"{_BASE_URL}/models",
                params=_CATALOG_PARAMS,
                timeout=_CATALOG_TIMEOUT,
            )
            response.raise_for_status()
            parsed = [self._parse_model(m) for m in response.json()["data"]]
            models = [m for m in parsed if m is not None]
            if not models:
                raise ValueError("no models in the answer")
            TrustedRouterProvider._models_cache = models
            logger.debug(f"Fetched {len(models)} models from TrustedRouter API")
            self._merge_live_pricing(models)
            return models

        except ImportError:
            logger.debug("httpx not available, using TrustedRouter fallback catalog")
        except Exception as e:
            logger.debug(
                f"TrustedRouter model fetch failed ({e}), using fallback catalog"
            )

        TrustedRouterProvider._models_cache = list(_FALLBACK_MODELS)
        return TrustedRouterProvider._models_cache

    @staticmethod
    def _merge_live_pricing(models: List[ModelInfo]) -> None:
        """Price live-catalog models in the shared pricing table (best effort)."""
        try:
            from lobster.config.settings import register_model_pricing

            register_model_pricing(models)
        except Exception as e:  # pricing must never break model listing
            logger.debug(f"Could not merge live TrustedRouter pricing ({e})")

    @staticmethod
    def _parse_model(data: Any) -> Optional[ModelInfo]:
        """Parse one entry of the API response; ``None`` when it names no model.

        Anything else that is missing or has another shape is left out, so one odd
        entry does not cost the user the whole list.
        """
        model_id = data.get("id") if isinstance(data, dict) else None
        if not isinstance(model_id, str) or not model_id:
            return None
        pricing = data.get("pricing")
        if not isinstance(pricing, dict):
            pricing = {}
        context = data.get("context_length")

        return ModelInfo(
            name=model_id,
            display_name=str(data.get("name") or model_id),
            description=str(data.get("description") or ""),
            provider="trustedrouter",
            context_window=context if type(context) is int and context > 0 else None,
            is_default=model_id == _DEFAULT_MODEL,
            input_cost_per_million=_per_million(pricing.get("prompt")),
            output_cost_per_million=_per_million(pricing.get("completion")),
        )

    def validate_model(self, model_id: str) -> bool:
        """
        Check if a model ID is valid.

        If the live catalog has been fetched, checks against it.
        Without cache, accepts any non-empty string (TrustedRouter validates at inference).
        """
        if not model_id:
            return False
        if TrustedRouterProvider._models_cache is not None:
            return model_id in [m.name for m in TrustedRouterProvider._models_cache]
        logger.debug(
            f"TrustedRouter model '{model_id}' not validated against catalog (cache not loaded)"
        )
        return True

    def create_chat_model(
        self,
        model_id: str,
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> Any:
        """
        Create a ChatOpenAI instance routed through TrustedRouter.

        Uses the OpenAI-compatible API with TrustedRouter's base URL and an
        X-Title header that names Lobster AI.
        """
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            from lobster.core.component_registry import get_install_command

            raise ImportError(
                "langchain-openai package not installed. "
                f"Install with: {get_install_command('langchain-openai')}"
            )

        api_key = kwargs.pop("api_key", None) or os.environ.get(_ENV_VAR)
        if not api_key:
            raise ValueError(
                f"{_ENV_VAR} not found in environment. "
                f"Set it with: export {_ENV_VAR}=sk-tr-..."
            )

        # langchain-openai asks for streamed usage only on the default OpenAI base URL;
        # a custom one would return none, and the run would be costed as 0 tokens.
        kwargs.setdefault("stream_usage", True)
        llm = ChatOpenAI(
            model=model_id,
            api_key=api_key,
            base_url=_BASE_URL,
            default_headers=_DEFAULT_HEADERS,
            temperature=temperature,
            max_tokens=max_tokens,
            **chat_openai_kwargs(kwargs),
        )
        return with_stream_usage_hint(with_request_bounds(llm))

    def verify_connection(self, model_id: Optional[str] = None) -> Tuple[bool, str]:
        """
        Verify using TrustedRouter's /key endpoint (no inference cost).

        Calls GET /v1/key to validate the key and check what is left of its limit.
        Falls back to inference call if httpx is unavailable.
        """
        api_key = os.environ.get(_ENV_VAR)
        if not api_key:
            return False, f"{_ENV_VAR} not set"

        try:
            import httpx

            response = httpx.get(
                f"{_BASE_URL}/key",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=5.0,
            )
            if response.status_code == 401:
                return (
                    False,
                    f"Invalid API key — check your {_ENV_VAR} at {_KEYS_URL}",
                )
            response.raise_for_status()

            remaining = response.json()["data"].get("limit_remaining")
            if remaining is not None and remaining <= 0:
                return False, (
                    "This API key has reached its spending limit. "
                    f"Raise the limit at {_KEYS_URL}"
                )
            left = "" if remaining is None else f" (${remaining:.4f} of its limit left)"
            return True, f"✓ TrustedRouter key valid{left}"

        except ImportError:
            # httpx not available; fall back to tiny inference call
            return super().verify_connection(model_id)
        except Exception as e:
            return False, f"TrustedRouter verification failed: {e}"

    def get_configuration_help(self) -> str:
        fallback_names = ", ".join(m.name for m in _FALLBACK_MODELS[:5])
        return (
            "Configure TrustedRouter:\n\n"
            f"1. Get API key from: {_KEYS_URL}\n"
            "2. Set environment variable:\n"
            f"   export {_ENV_VAR}=sk-tr-...\n\n"
            "Or add to .env file:\n"
            f"   {_ENV_VAR}=sk-tr-...\n\n"
            f"Default model: {_DEFAULT_MODEL}\n"
            "Model format: vendor/model-name (e.g., anthropic/claude-sonnet-5.5)\n"
            f"Popular models: {fallback_names}\n"
            "Browse all models at: https://trustedrouter.com/models\n"
        )


# Auto-register provider with registry
from lobster.config.providers.registry import ProviderRegistry

ProviderRegistry.register(TrustedRouterProvider())
