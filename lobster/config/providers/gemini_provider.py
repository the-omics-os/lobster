"""
Google Gemini provider implementation.

This module provides Google Gemini integration for Lobster's LLM system,
enabling access to Gemini 3.0 models via Google's Developer API.

Architecture:
    - Implements ILLMProvider interface for consistency
    - Uses static model catalog (Gemini 3 Pro + Flash)
    - Creates ChatGoogleGenerativeAI instances via LangChain

Example:
    >>> from lobster.config.providers.gemini_provider import GeminiProvider
    >>> provider = GeminiProvider()
    >>> if provider.is_configured():
    ...     models = provider.list_models()
    ...     llm = provider.create_chat_model("gemini-4-neon")
"""

import logging
import os
from typing import Any, List, Optional

from lobster.config.providers.base_provider import ILLMProvider, ModelInfo
from lobster.config.providers.retired import refuse_retired

logger = logging.getLogger(__name__)


class GeminiProvider(ILLMProvider):
    """
    Google Gemini provider for Gemini 3.0 models.

    Provides access to Gemini models through Google's Developer API.
    Requires GOOGLE_API_KEY environment variable.

    Features:
        - Static model catalog with Gemini 3.0 models
        - Automatic model validation
        - ChatGoogleGenerativeAI integration
        - Temperature enforcement for Gemini 3+ (requires 1.0)

    Configuration:
        GOOGLE_API_KEY: Google API key (primary)
        GEMINI_API_KEY: Fallback API key (langchain compatibility)

    Usage:
        >>> provider = GeminiProvider()
        >>> if not provider.is_configured():
        ...     print("Set GOOGLE_API_KEY in .env")
        >>> models = provider.list_models()
        >>> llm = provider.create_chat_model(models[0].name)
    """

    _default_context_window = 1_000_000

    # Models and standard paid-tier prices, read 2026-11-27: https://ai.google.dev/gemini-api/
    # docs/models and /docs/pricing. Gemini 4 Carbon and Argon list $2/$10 until 2026-11-30 and Gemini 3.8 Flash
    # $0.75/$3.75 until 2026-12-31; the prices below are the rates after those dates.
    # gemini-3-pro-preview shut down 2026-03-09: https://ai.google.dev/gemini-api/docs/deprecations
    # Retired (Gemini deprecations page, read 2026-12-06): requests route to gemini-4-carbon
    # from 2026-12-15; a config naming it stops with the replacement.
    RETIRED_MODELS = {"gemini-4-argon": ("Google", "2026-12-15", "gemini-4-carbon")}

    KNOWN_MODELS = [
        ModelInfo(
            name="gemini-4-neon",
            display_name="Gemini 4 Neon",
            description="Default - best balance of capability, speed and cost",
            provider="gemini",
            context_window=1048576,
            is_default=True,
            input_cost_per_million=3.0,
            output_cost_per_million=15.0,
        ),
        ModelInfo(
            name="gemini-4-carbon",
            display_name="Gemini 4 Carbon",
            description="Most capable model for demanding reasoning and long agentic work",
            provider="gemini",
            context_window=1048576,
            is_default=False,
            input_cost_per_million=4.0,
            output_cost_per_million=20.0,
        ),
        ModelInfo(
            name="gemini-4-hydrogen",
            display_name="Gemini 4 Hydrogen",
            description="Lower-cost option for everyday work",
            provider="gemini",
            context_window=1048576,
            is_default=False,
            input_cost_per_million=1.5,
            output_cost_per_million=7.5,
        ),
        ModelInfo(
            name="gemini-3.8-flash",
            display_name="Gemini 3.8 Flash",
            description="Previous generation",
            provider="gemini",
            context_window=1048576,
            is_default=False,
            input_cost_per_million=1.5,
            output_cost_per_million=7.5,
        ),
        ModelInfo(
            name="gemini-3.5-flash-lite",
            display_name="Gemini 3.5 Flash-Lite",
            description="Fast and low-cost",
            provider="gemini",
            context_window=1048576,
            is_default=False,
            input_cost_per_million=0.3,
            output_cost_per_million=2.5,
        ),
        ModelInfo(
            name="gemini-3.1-pro-preview",
            display_name="Gemini 3.1 Pro",
            description="Preview model; may change without notice",
            provider="gemini",
            context_window=1048576,
            is_default=False,
            input_cost_per_million=2.0,
            output_cost_per_million=12.0,
        ),
        ModelInfo(
            name="gemini-3-flash-preview",
            display_name="Gemini 3 Flash",
            description="Preview model; may change without notice",
            provider="gemini",
            context_window=1048576,
            is_default=False,
            input_cost_per_million=0.5,
            output_cost_per_million=3.0,
        ),
    ]

    @property
    def name(self) -> str:
        """
        Provider identifier.

        Returns:
            str: "gemini"
        """
        return "gemini"

    @property
    def display_name(self) -> str:
        """
        Human-friendly provider name.

        Returns:
            str: "Google Gemini"
        """
        return "Google Gemini"

    def check_dependencies(self) -> None:
        try:
            import langchain_google_genai  # noqa: F401
        except ImportError:
            from lobster.core.component_registry import get_install_command

            cmd = get_install_command("gemini", is_extra=True)
            raise ImportError(
                f"langchain-google-genai package not installed. Install with: {cmd}"
            )

    def is_configured(self) -> bool:
        """
        Check if Google API key is present.

        Checks for GOOGLE_API_KEY (primary) or GEMINI_API_KEY (fallback).
        Does NOT validate the key (use is_available() for that).

        Returns:
            bool: True if API key is set

        Example:
            >>> provider = GeminiProvider()
            >>> if not provider.is_configured():
            ...     print("Set GOOGLE_API_KEY=... in .env")
        """
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        return bool(api_key and api_key.strip())

    def is_available(self) -> bool:
        """
        Check if Gemini API is accessible.

        For cloud providers like Gemini, availability equals configuration
        (no local service to health-check). Actual key validation happens
        at first API call.

        Returns:
            bool: True if configured (cloud always available if configured)

        Note:
            Unlike Ollama, we don't ping the API here to avoid unnecessary
            latency and API charges. Invalid keys fail gracefully at runtime.
        """
        return self.is_configured()

    def list_models(self) -> List[ModelInfo]:
        """
        List all available Gemini models.

        Returns static catalog of Gemini models.
        Models are ordered by capability (most capable first).

        Returns:
            List[ModelInfo]: Available Gemini models

        Example:
            >>> provider = GeminiProvider()
            >>> for model in provider.list_models():
            ...     print(f"{model.display_name}: {model.description}")
        """
        return self.KNOWN_MODELS.copy()

    def get_default_model(self) -> str:
        """
        Get the recommended default model.

        Returns:
            str: "gemini-4-neon" (Gemini 4 Neon)

        Example:
            >>> provider = GeminiProvider()
            >>> model_id = provider.get_default_model()
            >>> llm = provider.create_chat_model(model_id)
        """
        for model in self.KNOWN_MODELS:
            if model.is_default:
                return model.name
        return self.KNOWN_MODELS[0].name  # Fallback to first model

    def create_chat_model(
        self,
        model_id: str,
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> Any:
        """
        Create a ChatGoogleGenerativeAI instance.

        Instantiates a LangChain ChatGoogleGenerativeAI model with the specified
        parameters. Uses GOOGLE_API_KEY from environment.

        Args:
            model_id: Model identifier (must be valid Gemini model)
            temperature: Sampling temperature (None = model default)
                WARNING: Gemini 3.0+ requires temperature=1.0 (lower values
                can cause infinite loops per Google documentation)
            max_tokens: Maximum tokens in response (default 4096)
            **kwargs: Additional ChatGoogleGenerativeAI parameters
                - api_key: Override API key

        Returns:
            ChatGoogleGenerativeAI: Configured LangChain chat model

        Raises:
            ImportError: If langchain-google-genai not installed
            ValueError: If API key not found

        Example:
            >>> provider = GeminiProvider()
            >>> llm = provider.create_chat_model(
            ...     "gemini-4-neon",
            ...     temperature=1.0,
            ...     max_tokens=8192
            ... )
            >>> response = llm.invoke("Hello!")

        Notes:
            - Reads GOOGLE_API_KEY from environment by default
            - Override with api_key kwarg if needed
            - Temperature is enforced to 1.0 for Gemini 3+ models
        """
        refuse_retired(self.RETIRED_MODELS, model_id)
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            from lobster.core.component_registry import get_install_command

            cmd = get_install_command("gemini", is_extra=True)
            raise ImportError(
                f"langchain-google-genai package not installed. " f"Install with: {cmd}"
            )

        # Get API key (prefer kwarg, fallback to environment)
        api_key = (
            kwargs.pop("api_key", None)
            or os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
        )
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY not found in environment or kwargs. "
                "Set it with: export GOOGLE_API_KEY=your-key-here"
            )

        # CRITICAL: Gemini 3+ requires temperature=1.0 (lower values cause infinite loops)
        if "gemini-3" in model_id and temperature is not None and temperature != 1.0:
            logger.warning(
                f"Gemini 3.0+ models require temperature=1.0 (you set {temperature}). "
                f"Lower values can cause infinite loops. Overriding to 1.0."
            )
            temperature = 1.0

        # Create ChatGoogleGenerativeAI instance
        # Note: Do NOT use **kwargs here - Google client doesn't support parameters
        # like max_retries that LangChain might try to pass
        return ChatGoogleGenerativeAI(
            model=model_id,
            google_api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens if max_tokens else None,
            include_thoughts=True,  # Enable thought signature handling for reasoning/function calling
        )

    def get_configuration_help(self) -> str:
        """
        Get help text for configuring Gemini provider.

        Returns:
            str: Configuration instructions for the user

        Example:
            >>> provider = GeminiProvider()
            >>> if not provider.is_configured():
            ...     print(provider.get_configuration_help())
        """
        return (
            "Configure Google Gemini:\n\n"
            "1. Get API key from: https://aistudio.google.com/apikey\n"
            "2. Set environment variable:\n"
            "   export GOOGLE_API_KEY=your-key-here\n\n"
            "Or add to .env file:\n"
            "   GOOGLE_API_KEY=your-key-here\n\n"
            f"Default model: {self.get_default_model()}\n"
            f"Available models: {', '.join(self.get_model_names())}\n\n"
            "Note: Gemini 3.0+ models require temperature=1.0."
        )


# Auto-register provider with registry
from lobster.config.providers.registry import ProviderRegistry

ProviderRegistry.register(GeminiProvider())
