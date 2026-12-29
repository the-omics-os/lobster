"""
Provider setup utilities for LLM configuration.

This module contains pure logic for detecting, validating, and configuring
LLM providers (Anthropic, Bedrock, Ollama). It is separated from CLI
presentation logic for better testability and reusability.
"""

import subprocess  # nosec B404 # used only to query the local ollama CLI with fixed arguments
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from lobster.config.constants import VALID_PROVIDERS

DEFAULT_OLLAMA_MODEL = "gpt-oss:20b"


@dataclass
class OllamaStatus:
    """Status of Ollama installation and server."""

    installed: bool
    version: Optional[str] = None
    running: bool = False
    models: List[str] = None

    def __post_init__(self):
        if self.models is None:
            self.models = []


@dataclass
class ProviderConfig:
    """Configuration for a specific LLM provider."""

    provider_type: str  # "anthropic", "bedrock", "ollama"
    env_vars: Dict[str, str]
    success: bool = True
    message: Optional[str] = None


# =============================================================================
# Ollama Detection & Checking
# =============================================================================


def check_ollama_installation() -> Tuple[bool, Optional[str]]:
    """
    Check if Ollama is installed on the system.

    Returns:
        Tuple of (installed: bool, version: Optional[str])
    """
    try:
        result = subprocess.run(  # nosec B603 B607 # fixed argv, PATH lookup intended
            ["ollama", "--version"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            # Parse version from output (e.g., "ollama version 0.1.23")
            words = (result.stdout or "").split()
            return True, words[-1] if words else None
        return False, None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False, None


def check_ollama_server() -> bool:
    """
    Check if Ollama server is running.

    Returns:
        bool: True if server is accessible, False otherwise
    """
    try:
        result = subprocess.run(  # nosec B603 B607 # fixed argv, PATH lookup intended
            ["ollama", "list"], capture_output=True, text=True, timeout=5
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def get_ollama_models() -> List[str]:
    """
    Get list of available Ollama models.

    Returns:
        List[str]: List of model names, or empty list if none available
    """
    try:
        result = subprocess.run(  # nosec B603 B607 # fixed argv, PATH lookup intended
            ["ollama", "list"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            # Parse model names from output
            lines = [
                line.strip()
                for line in result.stdout.split("\n")
                if line.strip() and not line.startswith("NAME")
            ]
            # Extract first column (model name)
            models = [line.split()[0] for line in lines if line.split()]
            return models
        return []
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []


def get_ollama_status() -> OllamaStatus:
    """
    Get comprehensive Ollama status.

    Returns:
        OllamaStatus: Complete status including installation, server, and models
    """
    installed, version = check_ollama_installation()

    if not installed:
        return OllamaStatus(installed=False)

    running = check_ollama_server()
    models = get_ollama_models() if running else []

    return OllamaStatus(
        installed=installed, version=version, running=running, models=models
    )


# =============================================================================
# Provider Configuration
# =============================================================================


def create_anthropic_config(api_key: str) -> ProviderConfig:
    """
    Create configuration for Anthropic Direct API.

    Args:
        api_key: Anthropic API key

    Returns:
        ProviderConfig with environment variables
    """
    if not api_key or not api_key.strip():
        return ProviderConfig(
            provider_type="anthropic",
            env_vars={},
            success=False,
            message="API key cannot be empty",
        )

    return ProviderConfig(
        provider_type="anthropic",
        env_vars={
            "LOBSTER_LLM_PROVIDER": "anthropic",
            "ANTHROPIC_API_KEY": api_key.strip(),
        },
        success=True,
    )


def create_bedrock_config(access_key: str, secret_key: str) -> ProviderConfig:
    """
    Create configuration for AWS Bedrock.

    Args:
        access_key: AWS access key
        secret_key: AWS secret key

    Returns:
        ProviderConfig with environment variables
    """
    if (
        not access_key
        or not access_key.strip()
        or not secret_key
        or not secret_key.strip()
    ):
        return ProviderConfig(
            provider_type="bedrock",
            env_vars={},
            success=False,
            message="AWS credentials cannot be empty",
        )

    return ProviderConfig(
        provider_type="bedrock",
        env_vars={
            "LOBSTER_LLM_PROVIDER": "bedrock",
            "AWS_BEDROCK_ACCESS_KEY": access_key.strip(),
            "AWS_BEDROCK_SECRET_ACCESS_KEY": secret_key.strip(),
        },
        success=True,
    )


def create_ollama_config(
    model_name: Optional[str] = None, custom_url: Optional[str] = None
) -> ProviderConfig:
    """
    Create configuration for Ollama (local LLM).

    Args:
        model_name: Optional model name (default: auto-selected from available models)
        custom_url: Optional custom Ollama server URL

    Returns:
        ProviderConfig with environment variables
    """
    env_vars = {"LOBSTER_LLM_PROVIDER": "ollama"}

    if model_name:
        env_vars["OLLAMA_DEFAULT_MODEL"] = model_name.strip()

    if custom_url:
        env_vars["OLLAMA_BASE_URL"] = custom_url.strip()

    return ProviderConfig(provider_type="ollama", env_vars=env_vars, success=True)


def create_gemini_config(api_key: str) -> ProviderConfig:
    """
    Create configuration for Google Gemini.

    Args:
        api_key: Google API key

    Returns:
        ProviderConfig with environment variables
    """
    if not api_key or not api_key.strip():
        return ProviderConfig(
            provider_type="gemini",
            env_vars={},
            success=False,
            message="API key cannot be empty",
        )

    return ProviderConfig(
        provider_type="gemini",
        env_vars={
            "LOBSTER_LLM_PROVIDER": "gemini",
            "GOOGLE_API_KEY": api_key.strip(),
        },
        success=True,
    )


def create_openai_config(api_key: str) -> ProviderConfig:
    """
    Create configuration for OpenAI.

    Args:
        api_key: OpenAI API key

    Returns:
        ProviderConfig with environment variables
    """
    if not api_key or not api_key.strip():
        return ProviderConfig(
            provider_type="openai",
            env_vars={},
            success=False,
            message="API key cannot be empty",
        )

    return ProviderConfig(
        provider_type="openai",
        env_vars={
            "LOBSTER_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": api_key.strip(),
        },
        success=True,
    )


def create_openrouter_config(api_key: str) -> ProviderConfig:
    """
    Create configuration for OpenRouter.

    OpenRouter gives access to 600+ models via a single API key.
    Browse models at: https://openrouter.ai/models

    Args:
        api_key: OpenRouter API key (format: sk-or-...)

    Returns:
        ProviderConfig with environment variables
    """
    if not api_key or not api_key.strip():
        return ProviderConfig(
            provider_type="openrouter",
            env_vars={},
            success=False,
            message="API key cannot be empty",
        )

    return ProviderConfig(
        provider_type="openrouter",
        env_vars={
            "LOBSTER_LLM_PROVIDER": "openrouter",
            "OPENROUTER_API_KEY": api_key.strip(),
        },
        success=True,
    )


def create_nebius_config(api_key: str) -> ProviderConfig:
    """
    Create configuration for Nebius AI Studio.

    Nebius AI Studio (Token Factory) hosts open-weight models via an
    OpenAI-compatible API. Browse models at: https://nebius.com

    Args:
        api_key: Nebius API key

    Returns:
        ProviderConfig with environment variables
    """
    if not api_key or not api_key.strip():
        return ProviderConfig(
            provider_type="nebius",
            env_vars={},
            success=False,
            message="API key cannot be empty",
        )

    return ProviderConfig(
        provider_type="nebius",
        env_vars={
            "LOBSTER_LLM_PROVIDER": "nebius",
            "NEBIUS_API_KEY": api_key.strip(),
        },
        success=True,
    )


def create_trustedrouter_config(api_key: str) -> ProviderConfig:
    """
    Create configuration for TrustedRouter.

    TrustedRouter gives access to models from many vendors via a single API key.
    Browse models at: https://trustedrouter.com/models

    Args:
        api_key: TrustedRouter API key (format: sk-tr-...)

    Returns:
        ProviderConfig with environment variables
    """
    if not api_key or not api_key.strip():
        return ProviderConfig(
            provider_type="trustedrouter",
            env_vars={},
            success=False,
            message="API key cannot be empty",
        )

    return ProviderConfig(
        provider_type="trustedrouter",
        env_vars={
            "LOBSTER_LLM_PROVIDER": "trustedrouter",
            "TRUSTEDROUTER_API_KEY": api_key.strip(),
        },
        success=True,
    )


def create_ollama_cloud_config(api_key: str) -> ProviderConfig:
    """
    Create configuration for Ollama Cloud.

    Ollama Cloud hosts open-weight models via an
    OpenAI-compatible API. Browse models at: https://ollama.com/settings/keys

    Args:
        api_key: Ollama Cloud API key

    Returns:
        ProviderConfig with environment variables
    """
    if not api_key or not api_key.strip():
        return ProviderConfig(
            provider_type="ollama-cloud",
            env_vars={},
            success=False,
            message="API key cannot be empty",
        )

    return ProviderConfig(
        provider_type="ollama-cloud",
        env_vars={
            "LOBSTER_LLM_PROVIDER": "ollama-cloud",
            "OLLAMA_API_KEY": api_key.strip(),
        },
        success=True,
    )


def create_omics_os_config(api_key: str) -> ProviderConfig:
    """
    Create configuration for Omics-OS Cloud gateway.

    Args:
        api_key: Omics-OS API key (format: omk_...)

    Returns:
        ProviderConfig with environment variables
    """
    if not api_key or not api_key.strip():
        return ProviderConfig(
            provider_type="omics-os",
            env_vars={},
            success=False,
            message="API key cannot be empty",
        )

    return ProviderConfig(
        provider_type="omics-os",
        env_vars={
            "LOBSTER_LLM_PROVIDER": "omics-os",
            "OMICS_OS_API_KEY": api_key.strip(),
        },
        success=True,
    )


def create_azure_config(endpoint: str, credential: str) -> ProviderConfig:
    """
    Create configuration for Azure AI.

    Args:
        endpoint: Azure AI Foundry endpoint URL
        credential: Azure API key or credential

    Returns:
        ProviderConfig with environment variables
    """
    if not endpoint or not endpoint.strip():
        return ProviderConfig(
            provider_type="azure",
            env_vars={},
            success=False,
            message="Endpoint URL cannot be empty",
        )

    if not credential or not credential.strip():
        return ProviderConfig(
            provider_type="azure",
            env_vars={},
            success=False,
            message="API credential cannot be empty",
        )

    return ProviderConfig(
        provider_type="azure",
        env_vars={
            "LOBSTER_LLM_PROVIDER": "azure",
            "AZURE_AI_ENDPOINT": endpoint.strip(),
            "AZURE_AI_CREDENTIAL": credential.strip(),
        },
        success=True,
    )


# =============================================================================
# Installation Instructions
# =============================================================================


def get_ollama_install_instructions() -> Dict[str, str]:
    """
    Get platform-specific Ollama installation instructions.

    Returns:
        Dict with platform keys and installation command values
    """
    return {
        "macos_linux": "curl -fsSL https://ollama.com/install.sh | sh",
        "windows": "Download from https://ollama.com/download",
        "general": "Visit https://ollama.com for installation instructions",
    }


def get_recommended_models() -> List[Dict[str, str]]:
    """
    Get list of recommended Ollama models with descriptions.

    Returns:
        List of dicts with model info (name, ram_required, description)
    """
    return [
        {
            "name": "qwen3:8b",
            "ram_required": "8-12GB",
            "description": "Fast local default with low hardware requirements",
        },
        {
            "name": "qwen3:14b",
            "ram_required": "12-20GB",
            "description": "Stronger reasoning while still practical on a workstation",
        },
        {
            "name": "gpt-oss:20b",
            "ram_required": "16-24GB",
            "description": "Best Lobster default for tool use and balanced quality",
        },
        {
            "name": "qwen3:30b-a3b",
            "ram_required": "24-32GB",
            "description": "Highest-quality local option from the curated set",
        },
    ]


# =============================================================================
# Validation
# =============================================================================


def validate_provider_choice(
    has_anthropic: bool,
    has_bedrock: bool,
    has_ollama: bool,
    has_gemini: bool = False,
    has_openai: bool = False,
    has_openrouter: bool = False,
    has_nebius: bool = False,
    has_azure: bool = False,
    has_ollama_cloud: bool = False,
    has_trustedrouter: bool = False,
) -> Tuple[bool, Optional[str]]:
    """
    Validate that at least one provider is configured.

    Args:
        has_anthropic: Whether Anthropic API key is provided
        has_bedrock: Whether Bedrock credentials are provided
        has_ollama: Whether Ollama is selected
        has_gemini: Whether Gemini API key is provided
        has_openai: Whether OpenAI API key is provided
        has_openrouter: Whether OpenRouter API key is provided
        has_nebius: Whether Nebius API key is provided
        has_azure: Whether Azure AI credentials are provided
        has_trustedrouter: Whether TrustedRouter API key is provided

    Returns:
        Tuple of (valid: bool, error_message: Optional[str])
    """
    if (
        not has_anthropic
        and not has_bedrock
        and not has_ollama
        and not has_gemini
        and not has_openai
        and not has_openrouter
        and not has_nebius
        and not has_ollama_cloud
        and not has_trustedrouter
        and not has_azure
    ):
        return (
            False,
            f"No provider specified. You must provide one of: {', '.join(VALID_PROVIDERS)}",
        )

    return True, None


def get_provider_priority_warning(
    has_anthropic: bool,
    has_bedrock: bool,
    has_ollama: bool,
    has_gemini: bool = False,
    has_openai: bool = False,
    has_openrouter: bool = False,
    has_nebius: bool = False,
    has_azure: bool = False,
    has_ollama_cloud: bool = False,
    has_trustedrouter: bool = False,
) -> Optional[str]:
    """
    Get warning message if multiple providers are configured.

    The order below mirrors the non-interactive dispatch chain in
    ``init_impl`` — the provider named here is the one that actually wins.

    Args:
        has_anthropic: Whether Anthropic is configured
        has_bedrock: Whether Bedrock is configured
        has_ollama: Whether Ollama is configured
        has_gemini: Whether Gemini is configured
        has_openai: Whether OpenAI is configured
        has_openrouter: Whether OpenRouter is configured
        has_nebius: Whether Nebius is configured
        has_azure: Whether Azure AI is configured
        has_trustedrouter: Whether TrustedRouter is configured

    Returns:
        Optional warning message if multiple providers detected
    """
    providers_count = sum(
        [
            has_anthropic,
            has_bedrock,
            has_ollama,
            has_gemini,
            has_openai,
            has_openrouter,
            has_nebius,
            has_azure,
            has_ollama_cloud,
            has_trustedrouter,
        ]
    )

    if providers_count <= 1:
        return None

    # Return priority order message
    if has_anthropic:
        return "Multiple providers specified. Using Claude API (highest priority)."
    elif has_bedrock:
        return "Multiple providers specified. Using AWS Bedrock (second priority)."
    elif has_ollama:
        return "Multiple providers specified. Using Ollama (third priority)."
    elif has_gemini:
        return "Multiple providers specified. Using Gemini (fourth priority)."
    elif has_openai:
        return "Multiple providers specified. Using OpenAI (fifth priority)."
    elif has_openrouter:
        return "Multiple providers specified. Using OpenRouter (sixth priority)."
    elif has_nebius:
        return (
            "Multiple providers specified. Using Nebius AI Studio (seventh priority)."
        )
    elif has_azure:
        return "Multiple providers specified. Using Azure AI (eighth priority)."

    if has_ollama_cloud:
        return "Multiple providers specified. Using Ollama Cloud."

    return None
