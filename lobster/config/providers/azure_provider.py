"""
Azure AI provider implementation.

Provides access to models in Azure AI Foundry including OpenAI GPT-4o,
DeepSeek R1, Cohere, Phi, and Mistral via customer-managed Azure resources.
Enables enterprise customers to use their own Azure credentials.

Architecture:
    - Implements ILLMProvider interface
    - Uses AzureAIChatCompletionsModel from langchain-azure-ai
    - Requires AZURE_AI_CREDENTIAL + AZURE_AI_ENDPOINT

Reference: https://docs.langchain.com → Azure AI section
GitHub: https://github.com/langchain-ai/langchain-azure

Example:
    >>> from lobster.config.providers.azure_provider import AzureProvider
    >>> provider = AzureProvider()
    >>> if provider.is_configured():
    ...     llm = provider.create_chat_model("gpt-4o")
"""

import logging
import os
from typing import Any, List, Optional

from lobster.config.providers.base_provider import ILLMProvider, ModelInfo

logger = logging.getLogger(__name__)


class AzureProvider(ILLMProvider):
    """
    Azure AI provider for enterprise deployments.

    Enables customers to use Azure AI Foundry models with Lobster.
    Supports GPT-4o, DeepSeek R1, Cohere, Phi, Mistral, and more.
    Requires Azure-specific configuration (endpoint + API key/credential).

    Environment Variables:
        AZURE_AI_ENDPOINT: Azure AI Foundry endpoint URL
        AZURE_AI_CREDENTIAL: Azure API key or credential
        AZURE_AI_API_VERSION: API version (default: 2024-05-01-preview)

    Note:
        Unlike pure Azure OpenAI, Azure AI Foundry supports multiple
        model providers. Model names are standard (e.g., "gpt-4o")
        rather than custom deployment names.

    Usage:
        >>> provider = AzureProvider()
        >>> if provider.is_configured():
        ...     llm = provider.create_chat_model("gpt-4o")
    """

    _default_context_window = 128_000

    # Microsoft Foundry models, read 2026-11-27: learn.microsoft.com/en-us/azure/foundry/foundry-models/
    # concepts/models-sold-directly-by-azure; Global Standard prices from the Azure Retail Prices
    # API (prices.azure.com, eastus2). Retired IDs: learn.microsoft.com/en-us/azure/foundry/openai/
    # concepts/retired-models. gpt-35-turbo is version 0125 (Regional Standard meters only);
    # phi-4's context window is carried over from the January 2025 catalog.
    # Retirement dates in descriptions: Azure retirement schedule, read 2026-12-06.
    KNOWN_MODELS = [
        ModelInfo(
            name="gpt-6.2-sol",
            display_name="GPT-6.2 Sol (Azure AI)",
            description="Default - best balance of capability, speed and cost",
            provider="azure",
            context_window=1050000,
            is_default=True,
            input_cost_per_million=2.0,
            output_cost_per_million=10.0,
        ),
        ModelInfo(
            name="gpt-6.2-astra",
            display_name="GPT-6.2 Astra (Azure AI)",
            description="Most capable model for demanding reasoning and long agentic work",
            provider="azure",
            context_window=1050000,
            is_default=False,
            input_cost_per_million=8.0,
            output_cost_per_million=40.0,
        ),
        ModelInfo(
            name="gpt-6.1-sol",
            display_name="GPT-6.1 Sol (Azure AI)",
            description="Previous generation",
            provider="azure",
            context_window=1050000,
            is_default=False,
            input_cost_per_million=2.0,
            output_cost_per_million=10.0,
        ),
        ModelInfo(
            name="gpt-6.1-terra",
            display_name="GPT-6.1 Terra (Azure AI)",
            description="Lower-cost option for everyday work",
            provider="azure",
            context_window=1050000,
            is_default=False,
            input_cost_per_million=1.0,
            output_cost_per_million=5.0,
        ),
        ModelInfo(
            name="gpt-6-luna",
            display_name="GPT-6 Luna (Azure AI)",
            description="Fast and low-cost",
            provider="azure",
            context_window=1050000,
            is_default=False,
            input_cost_per_million=0.1,
            output_cost_per_million=0.5,
        ),
        ModelInfo(
            name="gpt-6-sol",
            display_name="GPT-6 Sol (Azure AI)",
            description="Previous generation",
            provider="azure",
            context_window=1050000,
            is_default=False,
            input_cost_per_million=2.0,
            output_cost_per_million=10.0,
        ),
        ModelInfo(
            name="gpt-6-astra",
            display_name="GPT-6 Astra (Azure AI)",
            description="Previous generation",
            provider="azure",
            context_window=1050000,
            is_default=False,
            input_cost_per_million=10.0,
            output_cost_per_million=50.0,
        ),
        ModelInfo(
            name="gpt-5.5",
            display_name="GPT-5.5 (Azure AI)",
            description="Previous generation",
            provider="azure",
            context_window=1050000,
            is_default=False,
            input_cost_per_million=5.0,
            output_cost_per_million=30.0,
        ),
        ModelInfo(
            name="DeepSeek-V4-Pro",
            display_name="DeepSeek V4 Pro (Azure AI)",
            description="Lower-cost option for everyday work",
            provider="azure",
            context_window=1000000,
            is_default=False,
            input_cost_per_million=1.74,
            output_cost_per_million=3.48,
        ),
        ModelInfo(
            name="gpt-4o",
            display_name="GPT-4o (Azure AI)",
            description="Deprecated by the vendor; retires 2027-01-14 (version 2024-05-13) or 2027-04-14",
            provider="azure",
            context_window=128000,
            is_default=False,
            input_cost_per_million=2.5,
            output_cost_per_million=10.0,
        ),
        ModelInfo(
            name="gpt-4-turbo",
            display_name="GPT-4 Turbo (Azure AI)",
            description="Previous generation",
            provider="azure",
            context_window=128000,
            is_default=False,
            input_cost_per_million=10.0,
            output_cost_per_million=30.0,
        ),
        ModelInfo(
            name="gpt-35-turbo",
            display_name="GPT-3.5 Turbo (Azure AI)",
            description="Previous generation",
            provider="azure",
            context_window=16385,
            is_default=False,
            input_cost_per_million=0.55,
            output_cost_per_million=1.65,
        ),
        ModelInfo(
            name="phi-4",
            display_name="Phi-4 (Azure AI)",
            description="Previous generation; retires 2027-01-17",
            provider="azure",
            context_window=16384,
            is_default=False,
            input_cost_per_million=0.125,
            output_cost_per_million=0.5,
        ),
    ]

    @property
    def name(self) -> str:
        """
        Provider identifier.

        Returns:
            str: "azure"
        """
        return "azure"

    @property
    def display_name(self) -> str:
        """
        Human-friendly provider name.

        Returns:
            str: "Azure AI"
        """
        return "Azure AI"

    def check_dependencies(self) -> None:
        try:
            import langchain_azure_ai  # noqa: F401
        except ImportError:
            from lobster.core.component_registry import get_install_command

            cmd = get_install_command("azure", is_extra=True)
            raise ImportError(
                f"langchain-azure-ai package not installed. Install with: {cmd}"
            )

    def is_configured(self) -> bool:
        """
        Check if Azure AI credentials are present.

        Requires BOTH endpoint and credential to be set.
        Supports both new (AZURE_AI_*) and legacy (AZURE_OPENAI_*) env vars.

        Returns:
            bool: True if required configuration is present

        Example:
            >>> provider = AzureProvider()
            >>> if not provider.is_configured():
            ...     print("Set AZURE_AI_CREDENTIAL and AZURE_AI_ENDPOINT in .env")
        """
        # Check new langchain-azure-ai env vars first
        credential = os.environ.get("AZURE_AI_CREDENTIAL")
        endpoint = os.environ.get("AZURE_AI_ENDPOINT")

        # Fall back to legacy Azure OpenAI env vars for backwards compatibility
        if not credential:
            credential = os.environ.get("AZURE_OPENAI_API_KEY")
        if not endpoint:
            endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")

        return bool(credential and credential.strip() and endpoint and endpoint.strip())

    def is_available(self) -> bool:
        """
        Check if Azure AI is accessible.

        For cloud providers like Azure, availability equals configuration
        (no local service to health-check). Actual credential validation
        happens at first API call.

        Returns:
            bool: True if configured (cloud always available if configured)

        Note:
            Unlike Ollama, we don't ping the API here to avoid unnecessary
            latency and API charges. Invalid credentials fail gracefully at runtime.
        """
        return self.is_configured()

    def list_models(self) -> List[ModelInfo]:
        """
        List Azure AI Foundry supported models.

        Returns static catalog of models available through Azure AI Foundry
        including OpenAI GPT, DeepSeek, Cohere, Phi, and Mistral models.
        Models are ordered by capability (most capable first).

        Returns:
            List[ModelInfo]: Available models with pricing information

        Example:
            >>> provider = AzureProvider()
            >>> for model in provider.list_models():
            ...     print(f"{model.display_name}: ${model.input_cost_per_million}/M tokens")
        """
        return self.KNOWN_MODELS.copy()

    def get_default_model(self) -> str:
        """
        Get the recommended default model.

        Returns:
            str: "gpt-4o" (GPT-4o is the recommended default for Azure AI)

        Example:
            >>> provider = AzureProvider()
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
        Create an AzureAIChatCompletionsModel instance.

        Instantiates a LangChain AzureAIChatCompletionsModel with the specified
        parameters. Uses AZURE_AI_CREDENTIAL and AZURE_AI_ENDPOINT from environment.

        Args:
            model_id: Model name (e.g., "gpt-6.2-sol", "DeepSeek-V4-Pro")
            temperature: Sampling temperature (None = model default)
            max_tokens: Maximum tokens in response (default 4096)
            **kwargs: Additional AzureAIChatCompletionsModel parameters

        Returns:
            AzureAIChatCompletionsModel: Configured LangChain chat model

        Raises:
            ImportError: If langchain-azure-ai not installed
            ValueError: If credentials not configured

        Environment Variables:
            AZURE_AI_ENDPOINT: Required - Azure AI Foundry endpoint
            AZURE_AI_CREDENTIAL: Required - Azure API key
            AZURE_AI_API_VERSION: Optional (default: 2024-05-01-preview)

        Example:
            >>> provider = AzureProvider()
            >>> llm = provider.create_chat_model(
            ...     "gpt-4o",
            ...     temperature=0.7
            ... )
            >>> response = llm.invoke("Hello!")

        Notes:
            - Reads AZURE_AI_CREDENTIAL from environment by default
            - Override with credential kwarg if needed
            - Also supports legacy AZURE_OPENAI_* env vars
        """
        try:
            from langchain_azure_ai.chat_models import AzureAIChatCompletionsModel
        except ImportError:
            from lobster.core.component_registry import get_install_command

            cmd = get_install_command("azure", is_extra=True)
            raise ImportError(
                f"langchain-azure-ai package not installed. " f"Install with: {cmd}"
            )

        # Get configuration (support both new and legacy env vars)
        credential = kwargs.pop("credential", None) or os.environ.get(
            "AZURE_AI_CREDENTIAL"
        )
        if not credential:
            credential = os.environ.get("AZURE_OPENAI_API_KEY")

        endpoint = kwargs.pop("endpoint", None) or os.environ.get("AZURE_AI_ENDPOINT")
        if not endpoint:
            endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")

        api_version = kwargs.pop("api_version", None) or os.environ.get(
            "AZURE_AI_API_VERSION", "2024-05-01-preview"
        )

        if not credential:
            raise ValueError(
                "Azure AI credential not found. "
                "Set with: export AZURE_AI_CREDENTIAL=your-key\n"
                "Or legacy: export AZURE_OPENAI_API_KEY=your-key"
            )

        if not endpoint:
            raise ValueError(
                "Azure AI endpoint not found. "
                "Set with: export AZURE_AI_ENDPOINT=https://your-endpoint\n"
                "Or legacy: export AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/"
            )

        logger.debug(
            f"Creating AzureAIChatCompletionsModel: model={model_id}, "
            f"endpoint={endpoint[:50]}..."
        )

        # Build model kwargs
        model_kwargs = {
            "model_name": model_id,
            "api_version": api_version,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "endpoint": endpoint,
            "credential": credential,
        }

        # Merge any additional kwargs
        model_kwargs.update(kwargs)

        return AzureAIChatCompletionsModel(**model_kwargs)

    def get_configuration_help(self) -> str:
        """
        Get help text for configuring Azure AI provider.

        Returns:
            str: Configuration instructions for the user

        Example:
            >>> provider = AzureProvider()
            >>> if not provider.is_configured():
            ...     print(provider.get_configuration_help())
        """
        return (
            "Configure Azure AI:\n\n"
            "1. Access Azure AI Foundry in Azure Portal\n"
            "2. Deploy a model (e.g., gpt-6.2-sol, DeepSeek-V4-Pro) to your project\n"
            "3. Get endpoint URL and API key from deployment details\n"
            "4. Set environment variables:\n\n"
            "   export AZURE_AI_ENDPOINT=https://your-endpoint.inference.ai.azure.com/\n"
            "   export AZURE_AI_CREDENTIAL=your-api-key\n"
            "   export AZURE_AI_API_VERSION=2024-05-01-preview  # Optional\n\n"
            "Or add to .env file:\n"
            "   AZURE_AI_ENDPOINT=https://...\n"
            "   AZURE_AI_CREDENTIAL=...\n\n"
            "Legacy Azure OpenAI env vars also supported:\n"
            "   AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY\n\n"
            f"Default model: {self.get_default_model()}\n"
            f"Available models: {', '.join(self.get_model_names())}"
        )


# Auto-register provider with registry
from lobster.config.providers.registry import ProviderRegistry

ProviderRegistry.register(AzureProvider())
