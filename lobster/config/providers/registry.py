"""
Provider registry for LLM provider management.

This module provides a singleton registry for discovering and accessing
LLM providers. All providers must be registered here to be usable.

Usage:
    >>> from lobster.config.providers import ProviderRegistry, get_provider
    >>>
    >>> # Register a provider (done automatically on import)
    >>> ProviderRegistry.register(AnthropicProvider())
    >>>
    >>> # Get a specific provider
    >>> provider = get_provider("anthropic")
    >>>
    >>> # List available providers
    >>> for p in ProviderRegistry.get_available_providers():
    ...     print(f"{p.name} is ready")
"""

import logging
from typing import Dict, List, Optional

from lobster.config.providers.base_provider import ILLMProvider

logger = logging.getLogger(__name__)


class ProviderRegistry:
    """
    Singleton registry for LLM providers.

    This class manages all registered LLM providers and provides methods
    for discovery and access. Providers are registered at import time.

    Thread Safety:
        This class is designed for single-threaded initialization with
        thread-safe reads. All providers should be registered during
        module import, before any concurrent access.

    Example:
        >>> ProviderRegistry.register(AnthropicProvider())
        >>> ProviderRegistry.register(BedrockProvider())
        >>>
        >>> provider = ProviderRegistry.get("anthropic")
        >>> if provider and provider.is_available():
        ...     llm = provider.create_chat_model(provider.get_default_model())
    """

    _providers: Dict[str, ILLMProvider] = {}
    _initialized: bool = False

    # Built-in provider modules and their provider class names. Their order, not
    # the order modules happened to be imported in, decides which provider wins
    # a model id two providers list (get_all_models_with_pricing).
    _PROVIDER_SPECS = (
        ("lobster.config.providers.anthropic_provider", "AnthropicProvider"),
        ("lobster.config.providers.bedrock_provider", "BedrockProvider"),
        ("lobster.config.providers.ollama_provider", "OllamaProvider"),
        ("lobster.config.providers.gemini_provider", "GeminiProvider"),
        ("lobster.config.providers.azure_provider", "AzureProvider"),
        ("lobster.config.providers.openai_provider", "OpenAIProvider"),
        ("lobster.config.providers.trustedrouter_provider", "TrustedRouterProvider"),
        ("lobster.config.providers.openrouter_provider", "OpenRouterProvider"),
        ("lobster.config.providers.omics_os_provider", "OmicsOSProvider"),
        ("lobster.config.providers.nebius_provider", "NebiusProvider"),
        ("lobster.config.providers.ollama_cloud_provider", "OllamaCloudProvider"),
    )

    @classmethod
    def register(cls, provider: ILLMProvider) -> None:
        """
        Register a provider in the registry.

        Args:
            provider: Provider instance implementing ILLMProvider

        Example:
            >>> ProviderRegistry.register(AnthropicProvider())
        """
        cls._providers[provider.name] = provider
        logger.debug(f"Registered provider: {provider.name}")

    @classmethod
    def unregister(cls, name: str) -> None:
        """
        Remove a provider from the registry.

        Args:
            name: Provider name to remove
        """
        if name in cls._providers:
            del cls._providers[name]
            logger.debug(f"Unregistered provider: {name}")

    @classmethod
    def get(cls, name: str) -> Optional[ILLMProvider]:
        """
        Get a provider by name.

        Args:
            name: Provider name (e.g., "anthropic", "bedrock", "ollama")

        Returns:
            Optional[ILLMProvider]: Provider instance or None if not found

        Example:
            >>> provider = ProviderRegistry.get("anthropic")
            >>> if provider:
            ...     print(f"Found {provider.display_name}")
        """
        cls._ensure_initialized()
        return cls._providers.get(name)

    @classmethod
    def get_all(cls) -> List[ILLMProvider]:
        """
        Get all registered providers.

        Returns:
            List[ILLMProvider]: All registered providers
        """
        cls._ensure_initialized()
        return list(cls._providers.values())

    @classmethod
    def get_configured_providers(cls) -> List[ILLMProvider]:
        """
        Get all providers that have valid configuration.

        Returns:
            List[ILLMProvider]: Providers with is_configured() == True

        Example:
            >>> configured = ProviderRegistry.get_configured_providers()
            >>> print(f"{len(configured)} providers configured")
        """
        cls._ensure_initialized()
        return [p for p in cls._providers.values() if p.is_configured()]

    @classmethod
    def get_available_providers(cls) -> List[ILLMProvider]:
        """
        Get all providers that are accessible and ready.

        This performs health checks, so may be slower than get_configured_providers().

        Returns:
            List[ILLMProvider]: Providers with is_available() == True
        """
        cls._ensure_initialized()
        return [p for p in cls._providers.values() if p.is_available()]

    @classmethod
    def get_provider_names(cls) -> List[str]:
        """
        Get list of all registered provider names.

        Returns:
            List[str]: Provider names (for tab completion)
        """
        cls._ensure_initialized()
        return list(cls._providers.keys())

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """
        Check if a provider is registered.

        Args:
            name: Provider name

        Returns:
            bool: True if provider is registered
        """
        cls._ensure_initialized()
        return name in cls._providers

    @classmethod
    def _ensure_initialized(cls) -> None:
        """
        Ensure providers are initialized (lazy loading).

        This triggers import of concrete providers if not already done.
        If modules are already imported (e.g., after a reset()), it
        explicitly re-registers the provider instances.
        """
        if cls._initialized:
            return

        import sys

        for module_path, class_name in cls._PROVIDER_SPECS:
            try:
                if module_path in sys.modules:
                    # Module already imported — re-register from cached module
                    mod = sys.modules[module_path]
                    provider_cls = getattr(mod, class_name, None)
                    if provider_cls is not None:
                        cls.register(provider_cls())
                else:
                    # First import — module-level register() call will fire
                    __import__(module_path)
            except ImportError:
                logger.debug(f"{class_name} not available")

        cls._initialized = True

    @classmethod
    def reset(cls) -> None:
        """
        Reset registry (for testing).

        Warning: This clears all registered providers!
        """
        cls._providers.clear()
        cls._initialized = False

    @classmethod
    def get_all_models_with_pricing(
        cls, provider: Optional[str] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Generate unified pricing dictionary from all registered providers.

        This is the single source of truth for model pricing, collecting
        pricing data from each provider's ModelInfo definitions.

        Args:
            provider: Only this provider's catalog (so a model id that two providers
                list at different prices keeps its own price); None merges all, the
                later provider in ``_PROVIDER_SPECS`` winning an id (providers not
                listed there come last).

        Returns:
            Dict mapping model names to pricing info:
            {
                "gemini-4-neon": {
                    "input_per_million": 3.00,
                    "output_per_million": 15.00,
                    "display_name": "Gemini 4 Neon"
                },
                ...
            }

        Note:
            - Models with pricing=None or pricing=0.0 are excluded (e.g., Ollama)
            - This method triggers provider initialization if not already done

        Example:
            >>> pricing = ProviderRegistry.get_all_models_with_pricing()
            >>> cost_info = pricing.get("gemini-4-neon")
            >>> if cost_info:
            ...     print(f"Input: ${cost_info['input_per_million']}/M tokens")
        """
        cls._ensure_initialized()

        pricing_dict: Dict[str, Dict[str, float]] = {}
        only = provider  # the loop below reuses the name

        rank = {path: i for i, (path, _) in enumerate(cls._PROVIDER_SPECS)}
        ordered = sorted(
            cls._providers.values(),
            key=lambda p: rank.get(type(p).__module__, len(rank)),
        )
        for provider in ordered:
            # Skip local providers (Ollama) - they have no cost and require network calls
            # to list models. Cloud providers have static KNOWN_MODELS catalogs.
            if provider.name == "ollama":
                continue
            if only is not None and provider.name != only:
                continue

            try:
                # Pricing is read at settings import time, so it must never need
                # the network: use a static catalog. Providers with a live
                # catalog expose a static fallback via ``static_models()``.
                if hasattr(provider, "KNOWN_MODELS"):
                    models = provider.KNOWN_MODELS
                elif callable(getattr(provider, "static_models", None)):
                    models = provider.static_models()
                else:
                    models = provider.list_models()

                for model in models:
                    # Only include models with defined pricing
                    if (
                        model.input_cost_per_million is not None
                        and model.input_cost_per_million > 0
                    ):
                        pricing_dict[model.name] = {
                            "input_per_million": model.input_cost_per_million,
                            "output_per_million": model.output_cost_per_million or 0.0,
                            "display_name": model.display_name,
                        }
            except Exception as e:
                # Log but don't fail - some providers may not be available
                logger.debug(f"Could not get models from {provider.name}: {e}")

        return pricing_dict


def get_provider(name: str) -> Optional[ILLMProvider]:
    """
    Convenience function to get a provider by name.

    Args:
        name: Provider name (e.g., "anthropic", "bedrock", "ollama")

    Returns:
        Optional[ILLMProvider]: Provider instance or None

    Example:
        >>> provider = get_provider("anthropic")
        >>> if provider and provider.is_available():
        ...     llm = provider.create_chat_model("claude-sonnet-4-20250514")
    """
    return ProviderRegistry.get(name)
