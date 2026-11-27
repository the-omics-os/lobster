"""
OpenRouter provider implementation.

OpenRouter is a unified API gateway for 600+ LLM models across providers.
Uses the OpenAI API protocol — no new LangChain packages required.

API key setup: https://openrouter.ai/keys
Model catalog:  https://openrouter.ai/models

Architecture:
    - Implements ILLMProvider interface
    - Uses ChatOpenAI with base_url override (OpenAI-compatible API)
    - Lazy live catalog fetched from openrouter.ai/api/v1/models on first list_models() call
    - Class-level in-process cache — fetched once, never re-fetched
    - Curated fallback catalog used when network is unavailable
    - Hardcoded Lobster AI branding headers for OpenRouter leaderboard

Model naming convention: "provider/model-name" (e.g., "anthropic/claude-sonnet-5.5")

Example:
    >>> provider = OpenRouterProvider()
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

# OpenRouter API constants
_BASE_URL = "https://openrouter.ai/api/v1"
_DEFAULT_HEADERS = {
    "HTTP-Referer": "https://lobsterbio.com",
    "X-Title": "Lobster AI",
}
_ENV_VAR = "OPENROUTER_API_KEY"
_DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"
_CATALOG_TIMEOUT = 5.0  # seconds


# Curated fallback catalog, used when the live catalog fetch fails or httpx is unavailable.
# IDs, prices and context windows from https://openrouter.ai/api/v1/models, read 2026-11-27.
_FALLBACK_MODELS: List[ModelInfo] = [
    ModelInfo(
        name="anthropic/claude-sonnet-5.5",
        display_name="Claude Sonnet 5.5",
        description="Default - best balance of capability, speed and cost",
        provider="openrouter",
        context_window=1000000,
        is_default=True,
        input_cost_per_million=2.0,
        output_cost_per_million=10.0,
    ),
    ModelInfo(
        name="anthropic/claude-opus-5.5",
        display_name="Claude Opus 5.5",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1000000,
        is_default=False,
        input_cost_per_million=4.0,
        output_cost_per_million=20.0,
    ),
    ModelInfo(
        name="anthropic/claude-haiku-5.5",
        display_name="Claude Haiku 5.5",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1000000,
        is_default=False,
        input_cost_per_million=0.1,
        output_cost_per_million=0.5,
    ),
    ModelInfo(
        name="anthropic/claude-fable-5.2",
        display_name="Claude Fable 5.2",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1000000,
        is_default=False,
        input_cost_per_million=8.0,
        output_cost_per_million=40.0,
    ),
    ModelInfo(
        name="openai/gpt-6.2-sol",
        display_name="GPT-6.2 Sol",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1050000,
        is_default=False,
        input_cost_per_million=2.0,
        output_cost_per_million=10.0,
    ),
    ModelInfo(
        name="openai/gpt-6.2-astra",
        display_name="GPT-6.2 Astra",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1050000,
        is_default=False,
        input_cost_per_million=8.0,
        output_cost_per_million=40.0,
    ),
    ModelInfo(
        name="openai/gpt-6.1-terra",
        display_name="GPT-6.1 Terra",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1050000,
        is_default=False,
        input_cost_per_million=1.0,
        output_cost_per_million=5.0,
    ),
    ModelInfo(
        name="openai/gpt-6-luna",
        display_name="GPT-6 Luna",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1050000,
        is_default=False,
        input_cost_per_million=0.1,
        output_cost_per_million=0.5,
    ),
    ModelInfo(
        name="google/gemini-4-neon",
        display_name="Gemini 4 Neon",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=3.0,
        output_cost_per_million=15.0,
    ),
    ModelInfo(
        name="google/gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=1.5,
        output_cost_per_million=7.5,
    ),
    ModelInfo(
        name="deepseek/deepseek-v4.1-flash",
        display_name="DeepSeek V4.1 Flash",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=0.0507,
        output_cost_per_million=0.2028,
    ),
    ModelInfo(
        name="deepseek/deepseek-v4-pro",
        display_name="DeepSeek V4 Pro 0423",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=0.74543,
        output_cost_per_million=1.5007,
    ),
    ModelInfo(
        name="moonshotai/kimi-k3.1-pro",
        display_name="Kimi K3.1 Pro",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=0.2403,
        output_cost_per_million=8.4023,
    ),
    ModelInfo(
        name="z-ai/glm-5.3",
        display_name="GLM 5.3",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=0.0699,
        output_cost_per_million=1.4,
    ),
    ModelInfo(
        name="qwen/qwen3.8-flash",
        display_name="Qwen3.8 Flash",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1000000,
        is_default=False,
        input_cost_per_million=0.15,
        output_cost_per_million=0.47,
    ),
    ModelInfo(
        name="mistralai/mistral-large-4-0",
        display_name="Mistral Large 4",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=0.7,
        output_cost_per_million=2.1,
    ),
    ModelInfo(
        name="x-ai/grok-4.7",
        display_name="Grok 4.7",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=500000,
        is_default=False,
        input_cost_per_million=2.0,
        output_cost_per_million=6.0,
    ),
    ModelInfo(
        name="meta-llama/llama-4-maverick",
        display_name="Llama 4 Maverick",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=524288,
        is_default=False,
        input_cost_per_million=0.35,
        output_cost_per_million=1.0,
    ),
    ModelInfo(
        name="openai/gpt-4o",
        display_name="GPT-4o",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=128000,
        is_default=False,
        input_cost_per_million=2.5,
        output_cost_per_million=10.0,
    ),
    ModelInfo(
        name="openai/gpt-4o-mini",
        display_name="GPT-4o-mini",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=128000,
        is_default=False,
        input_cost_per_million=0.15,
        output_cost_per_million=0.6,
    ),
    ModelInfo(
        name="meta-llama/llama-3.3-70b-instruct",
        display_name="Llama 3.3 70B Instruct",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=131072,
        is_default=False,
        input_cost_per_million=0.59,
        output_cost_per_million=0.79,
    ),
    ModelInfo(
        name="meta-llama/llama-3.1-8b-instruct",
        display_name="Llama 3.1 8B Instruct",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=131072,
        is_default=False,
        input_cost_per_million=0.05,
        output_cost_per_million=0.08,
    ),
    ModelInfo(
        name="deepseek/deepseek-chat-v3-0324",
        display_name="DeepSeek V3 0324",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=163840,
        is_default=False,
        input_cost_per_million=0.25,
        output_cost_per_million=1.0,
    ),
    ModelInfo(
        name="google/gemini-2.5-pro-preview",
        display_name="Gemini 2.5 Pro Preview 06-05",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=1048576,
        is_default=False,
        input_cost_per_million=1.25,
        output_cost_per_million=10.0,
    ),
    ModelInfo(
        name="mistralai/mistral-large",
        display_name="Mistral Large",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=128000,
        is_default=False,
        input_cost_per_million=2.0,
        output_cost_per_million=6.0,
    ),
    ModelInfo(
        name="mistralai/mistral-nemo",
        display_name="Mistral Nemo",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=131072,
        is_default=False,
        input_cost_per_million=0.029,
        output_cost_per_million=0.03,
    ),
    ModelInfo(
        name="qwen/qwen-2.5-72b-instruct",
        display_name="Qwen2.5 72B Instruct",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=32768,
        is_default=False,
        input_cost_per_million=0.36,
        output_cost_per_million=0.4,
    ),
    ModelInfo(
        name="microsoft/phi-4",
        display_name="Phi 4",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=16384,
        is_default=False,
        input_cost_per_million=0.07,
        output_cost_per_million=0.14,
    ),
    ModelInfo(
        name="amazon/nova-pro-v1",
        display_name="Nova Pro 1.0",
        description="Via OpenRouter",
        provider="openrouter",
        context_window=300000,
        is_default=False,
        input_cost_per_million=0.8,
        output_cost_per_million=3.2,
    ),
]


class OpenRouterProvider(ILLMProvider):
    """
    OpenRouter provider — unified API gateway to 600+ LLM models.

    OpenRouter accepts requests in OpenAI API format and routes them to the
    appropriate upstream model. A single OPENROUTER_API_KEY gives access to
    models from Anthropic, OpenAI, Meta, Google, Mistral, DeepSeek, and more.

    Model names use the "provider/model-name" format:
        - "anthropic/claude-sonnet-5.5"
        - "openai/gpt-4o"
        - "meta-llama/llama-3.3-70b-instruct"

    Features:
        - Live model catalog fetched from openrouter.ai/api/v1/models (lazy, cached)
        - 20-model curated fallback catalog for offline use
        - Hardcoded Lobster AI branding headers (https://openrouter.ai/leaderboard)
        - No new dependencies — uses ChatOpenAI with base_url override

    Usage:
        >>> provider = OpenRouterProvider()
        >>> if not provider.is_configured():
        ...     print("Set OPENROUTER_API_KEY in .env")
        >>> models = provider.list_models()  # fetches live catalog on first call
        >>> llm = provider.create_chat_model("anthropic/claude-sonnet-5.5")
    """

    # Class-level in-process cache for live model catalog
    _models_cache: ClassVar[Optional[List[ModelInfo]]] = None

    @property
    def name(self) -> str:
        return "openrouter"

    @property
    def display_name(self) -> str:
        return "OpenRouter (600+ models)"

    def check_dependencies(self) -> None:
        try:
            import langchain_openai  # noqa: F401
        except ImportError:
            from lobster.core.component_registry import get_install_command

            cmd = get_install_command("openrouter", is_extra=True)
            raise ImportError(
                f"langchain-openai package not installed. Install with: {cmd}"
            )

    def is_configured(self) -> bool:
        """Check if OPENROUTER_API_KEY is present and non-empty."""
        api_key = os.environ.get(_ENV_VAR)
        return bool(api_key and api_key.strip())

    def is_available(self) -> bool:
        """Check if OpenRouter is accessible (equals is_configured for cloud providers)."""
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
        List available models from OpenRouter.

        On first call, fetches the live catalog from openrouter.ai/api/v1/models
        and caches it in the class for the process lifetime. On network failure
        or if httpx is unavailable, returns the curated fallback catalog.
        """
        if OpenRouterProvider._models_cache is not None:
            return OpenRouterProvider._models_cache

        try:
            import httpx

            api_key = os.environ.get(_ENV_VAR, "")
            response = httpx.get(
                f"{_BASE_URL}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=_CATALOG_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json().get("data", [])
            models = [self._parse_model(m) for m in data if m.get("id")]
            OpenRouterProvider._models_cache = models
            logger.debug(f"Fetched {len(models)} models from OpenRouter API")
            self._merge_live_pricing(models)
            return models

        except ImportError:
            logger.debug("httpx not available, using OpenRouter fallback catalog")
        except Exception as e:
            logger.debug(f"OpenRouter model fetch failed ({e}), using fallback catalog")

        OpenRouterProvider._models_cache = list(_FALLBACK_MODELS)
        return OpenRouterProvider._models_cache

    @staticmethod
    def _merge_live_pricing(models: List[ModelInfo]) -> None:
        """Price live-catalog models in the shared pricing table (best effort)."""
        try:
            from lobster.config.settings import register_model_pricing

            register_model_pricing(models)
        except Exception as e:  # pricing must never break model listing
            logger.debug(f"Could not merge live OpenRouter pricing ({e})")

    def _parse_model(self, data: dict) -> ModelInfo:
        """Parse a single model entry from the OpenRouter API response."""
        pricing = data.get("pricing", {})
        input_cost = None
        output_cost = None
        try:
            prompt_price = float(pricing.get("prompt", 0))
            completion_price = float(pricing.get("completion", 0))
            # Only set cost when > 0: free models have pricing="0" and should have
            # input_cost_per_million=None to match the get_all_models_with_pricing() filter
            if prompt_price > 0:
                input_cost = prompt_price * 1_000_000
            if completion_price > 0:
                output_cost = completion_price * 1_000_000
        except (ValueError, TypeError):
            pass

        return ModelInfo(
            name=data["id"],
            display_name=data.get("name", data["id"]),
            description=data.get("description", ""),
            provider="openrouter",
            context_window=data.get("context_length"),
            is_default=data["id"] == _DEFAULT_MODEL,
            input_cost_per_million=input_cost,
            output_cost_per_million=output_cost,
        )

    def validate_model(self, model_id: str) -> bool:
        """
        Check if a model ID is valid.

        If the live catalog has been fetched, checks against it.
        Without cache, accepts any non-empty string (OpenRouter validates at inference).
        """
        if not model_id:
            return False
        if OpenRouterProvider._models_cache is not None:
            return model_id in [m.name for m in OpenRouterProvider._models_cache]
        logger.debug(
            f"OpenRouter model '{model_id}' not validated against catalog (cache not loaded)"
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
        Create a ChatOpenAI instance routed through OpenRouter.

        Uses the OpenAI-compatible API with OpenRouter's base URL and
        hardcoded Lobster AI branding headers.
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
                f"Set it with: export {_ENV_VAR}=sk-or-..."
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
        Verify using OpenRouter's /auth/key endpoint (no inference cost).

        Calls GET /api/v1/auth/key to validate the key and check credit balance.
        Falls back to inference call if httpx is unavailable.
        """
        api_key = os.environ.get(_ENV_VAR)
        if not api_key:
            return False, f"{_ENV_VAR} not set"

        try:
            import httpx

            response = httpx.get(
                f"{_BASE_URL}/auth/key",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=5.0,
            )
            if response.status_code == 401:
                return (
                    False,
                    "Invalid API key — check your OPENROUTER_API_KEY at https://openrouter.ai/keys",
                )
            response.raise_for_status()
            data = response.json().get("data", {})

            limit = data.get("limit")
            limit_remaining = data.get("limit_remaining")

            if (
                limit is not None
                and limit_remaining is not None
                and limit_remaining <= 0
            ):
                return False, (
                    f"Insufficient credits: ${limit_remaining:.4f} remaining of ${limit:.2f} limit. "
                    "Add credits at https://openrouter.ai/credits"
                )

            usage = data.get("usage", 0)
            msg = f"✓ OpenRouter key valid (${usage:.4f} used"
            if limit is not None and limit_remaining is not None:
                msg += f", ${limit_remaining:.4f} remaining"
            elif data.get("is_free_tier"):
                msg += ", free tier"
            msg += ")"
            return True, msg

        except ImportError:
            # httpx not available; fall back to tiny inference call
            return super().verify_connection(model_id)
        except Exception as e:
            return False, f"OpenRouter verification failed: {e}"

    def get_configuration_help(self) -> str:
        fallback_names = ", ".join(m.name for m in _FALLBACK_MODELS[:5])
        return (
            "Configure OpenRouter:\n\n"
            "1. Get API key from: https://openrouter.ai/keys\n"
            "2. Set environment variable:\n"
            "   export OPENROUTER_API_KEY=sk-or-...\n\n"
            "Or add to .env file:\n"
            "   OPENROUTER_API_KEY=sk-or-...\n\n"
            f"Default model: {_DEFAULT_MODEL}\n"
            "Model format: provider/model-name (e.g., anthropic/claude-sonnet-5.5)\n"
            f"Popular models: {fallback_names} (and 600+ more)\n"
            "Browse all models at: https://openrouter.ai/models\n"
        )


# Auto-register provider with registry
from lobster.config.providers.registry import ProviderRegistry

ProviderRegistry.register(OpenRouterProvider())
