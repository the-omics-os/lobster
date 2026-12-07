"""
Base provider interface for LLM providers.

This module defines the abstract interface that all LLM providers must implement,
enabling a clean, extensible architecture for supporting multiple providers.

Example:
    >>> class MyProvider(ILLMProvider):
    ...     @property
    ...     def name(self) -> str:
    ...         return "my_provider"
    ...
    ...     def is_configured(self) -> bool:
    ...         return bool(os.environ.get("MY_API_KEY"))
    ...     # ... implement other methods
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    """
    Unified model information across all providers.

    Attributes:
        name: Model identifier (e.g., "claude-sonnet-4-20250514")
        display_name: Human-friendly name (e.g., "Claude Sonnet 4")
        description: Model description with capabilities
        provider: Provider name (any entry in VALID_PROVIDERS)
        context_window: Maximum context window size (tokens)
        is_default: Whether this is the provider's default model
        input_cost_per_million: Cost per million input tokens (USD)
        output_cost_per_million: Cost per million output tokens (USD)
    """

    name: str
    display_name: str
    description: str
    provider: str
    context_window: Optional[int] = None
    is_default: bool = False
    input_cost_per_million: Optional[float] = None
    output_cost_per_million: Optional[float] = None


def _catalog_default(models: List[ModelInfo]) -> str:
    """Return the catalog's default model, or the first model when none is marked."""
    for model in models:
        if model.is_default:
            return model.name
    return models[0].name


class ILLMProvider(ABC):
    """
    Abstract interface for LLM providers.

    All LLM providers (Anthropic, Bedrock, Ollama, OpenAI, etc.) must implement
    this interface to be usable by Lobster's configuration system.

    The interface ensures:
    - Consistent model discovery across providers
    - Uniform health checking
    - Standardized model instantiation
    - Easy extensibility for new providers

    Example implementation:
        >>> class AnthropicProvider(ILLMProvider):
        ...     @property
        ...     def name(self) -> str:
        ...         return "anthropic"
        ...
        ...     def is_configured(self) -> bool:
        ...         return bool(os.environ.get("ANTHROPIC_API_KEY"))
        ...
        ...     def create_chat_model(self, model_id: str, **kwargs):
        ...         from langchain_anthropic import ChatAnthropic
        ...         return ChatAnthropic(model=model_id, **kwargs)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Provider identifier (lowercase, no spaces).

        Used as the key in ProviderRegistry and configuration files.

        Returns:
            str: Provider name (e.g., "anthropic", "bedrock", "ollama")
        """
        pass

    @property
    def display_name(self) -> str:
        """
        Human-friendly provider name for UI display.

        Returns:
            str: Display name (e.g., "Anthropic Direct API")
        """
        return self.name.title()

    @abstractmethod
    def is_configured(self) -> bool:
        """
        Check if provider has valid credentials/configuration.

        This checks for the presence of required configuration (API keys,
        endpoints, etc.) but does NOT verify they are valid.

        Returns:
            bool: True if required configuration is present

        Example:
            >>> provider = AnthropicProvider()
            >>> if not provider.is_configured():
            ...     print("Set ANTHROPIC_API_KEY in .env")
        """
        pass

    def check_dependencies(self) -> None:
        """Verify required packages are importable.

        Raises ImportError with an install command if a required package
        is missing.  Called during startup validation so the error
        surfaces *before* the UI renders.  Default implementation is a
        no-op — providers with optional deps override this.
        """

    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if provider service is accessible (health check).

        This performs an actual connectivity test to verify the provider
        is reachable and credentials are valid.

        Returns:
            bool: True if provider is accessible and working

        Note:
            This may involve network calls. Use sparingly (cache results).
        """
        pass

    @abstractmethod
    def list_models(self) -> List[ModelInfo]:
        """
        List available models for this provider.

        For cloud providers (Anthropic, Bedrock), this returns a static catalog.
        For local providers (Ollama), this dynamically queries available models.

        Returns:
            List[ModelInfo]: Available models, sorted by capability (best first)

        Example:
            >>> for model in provider.list_models():
            ...     print(f"{model.name}: {model.description}")
        """
        pass

    @abstractmethod
    def get_default_model(self) -> str:
        """
        Get the recommended default model for this provider.

        Returns:
            str: Default model identifier

        Example:
            >>> model_id = provider.get_default_model()
            >>> llm = provider.create_chat_model(model_id)
        """
        pass

    @abstractmethod
    def create_chat_model(
        self,
        model_id: str,
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> Any:
        """
        Create a LangChain chat model instance.

        Args:
            model_id: Model identifier (provider-specific format)
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens in response
            **kwargs: Provider-specific parameters

        Returns:
            BaseChatModel: LangChain chat model instance

        Raises:
            ImportError: If required LangChain package not installed
            ValueError: If model_id is invalid for this provider

        Example:
            >>> llm = provider.create_chat_model(
            ...     "claude-sonnet-4-20250514",
            ...     temperature=0.7,
            ...     max_tokens=8192
            ... )
        """
        pass

    # Default context window for unknown models (subclasses should override)
    _default_context_window: int = 200_000

    def validate_model(self, model_id: str) -> bool:
        """
        Check if a model ID is valid for this provider.

        The default implementation accepts any non-empty string — the provider
        API validates model IDs, not us. Subclasses (e.g., Ollama) may override
        to check locally installed models.

        Args:
            model_id: Model identifier to validate

        Returns:
            bool: True if model_id is a non-empty string
        """
        return bool(model_id)

    def get_model_info(self, model_id: str) -> ModelInfo:
        """
        Get detailed information about a specific model.

        If the model is not in the known catalog, returns a ModelInfo with
        the provider's default context window. Never returns None — this
        ensures resolve_context_window() always gets a real value.

        Args:
            model_id: Model identifier

        Returns:
            ModelInfo: Model information (from catalog or synthesized default)
        """
        for model in self.list_models():
            if model.name == model_id:
                return model
        # Unknown model — return sensible defaults
        return ModelInfo(
            name=model_id,
            display_name=model_id,
            description=f"Unknown model (not in {self.name} catalog)",
            provider=self.name,
            context_window=self._default_context_window,
        )

    def get_model_names(self) -> List[str]:
        """
        Get list of model names (for tab completion).

        Returns:
            List[str]: Model identifiers
        """
        return [model.name for model in self.list_models()]

    def verify_connection(self, model_id: Optional[str] = None) -> Tuple[bool, str]:
        """
        Verify the provider connection with a minimal inference call.

        Makes a single token inference call to validate:
        - API key is valid
        - The target model is accessible
        - Account has sufficient credits

        Args:
            model_id: Model to test (uses get_default_model() if None)

        Returns:
            (success, message) — message is user-friendly success/error text

        Note:
            This makes a real API call. Use only during setup flows, not hot paths.
            Costs ~1 token (~$0.000003 for most models).
        """
        target_model = model_id or self.get_default_model()
        try:
            llm = self.create_chat_model(target_model, max_tokens=1)
            llm.invoke("Hi")
            return (
                True,
                f"✓ {self.display_name} connection verified (model: {target_model})",
            )
        except Exception as e:
            return False, f"{self.display_name} connection failed: {e}"

    def get_configuration_help(self) -> str:
        """
        Get help text for configuring this provider.

        Returns:
            str: Configuration instructions for the user
        """
        return (
            f"Configure {self.display_name} by setting required environment variables."
        )
