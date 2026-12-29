"""
Workspace-scoped provider and model configuration with Pydantic validation.

This module provides configuration management for workspace-specific LLM provider
and model preferences, separate from global .env settings.

Storage Location: .lobster_workspace/provider_config.json

Priority Resolution (highest to lowest):
1. Runtime overrides (CLI flags like --provider)
2. Workspace config (.lobster_workspace/provider_config.json)
3. Global user config (~/.config/lobster/providers.json)
4. Environment variables (.env file)
5. Auto-detection (Ollama running, API keys present)
6. Hardcoded defaults

Example:
    >>> from lobster.config.workspace_config import WorkspaceProviderConfig
    >>> from pathlib import Path
    >>>
    >>> # Load config from workspace
    >>> config = WorkspaceProviderConfig.load(Path(".lobster_workspace"))
    >>>
    >>> # Modify and save
    >>> config.global_provider = "ollama"
    >>> config.ollama_model = "llama3:70b-instruct"
    >>> config.save(Path(".lobster_workspace"))
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional

from pydantic import Field

from lobster.config.base_config import ProviderConfigBase

logger = logging.getLogger(__name__)

# Configuration file name
CONFIG_FILE_NAME = "provider_config.json"


class WorkspaceProviderConfig(ProviderConfigBase):
    """
    Workspace-scoped provider and model configuration.

    Attributes:
        global_provider: LLM provider for all agents (any entry in VALID_PROVIDERS)
        anthropic_model: Anthropic model to use (e.g., "claude-sonnet-4-20250514")
        bedrock_model: Bedrock model ID to use (e.g., "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
        ollama_model: Ollama model to use (e.g., "llama3:70b-instruct")
        ollama_host: Ollama server URL (default: http://localhost:11434)
        per_agent_providers: Provider override per agent (e.g., {"supervisor": "ollama"})
        per_agent_models: Model override per agent (e.g., {"supervisor": "llama3:70b"})
        profile: Agent configuration profile (development | production | performance | max | hybrid)

    Example:
        >>> config = WorkspaceProviderConfig(
        ...     global_provider="anthropic",
        ...     anthropic_model="claude-sonnet-4-20250514",
        ...     profile="production"
        ... )
        >>> # Or for Ollama:
        >>> config.global_provider = "ollama"
        >>> config.ollama_model = "llama3:70b-instruct"
    """

    @property
    def provider_field_name(self) -> str:
        return "global_provider"

    @property
    def model_field_suffix(self) -> str:
        return "_model"

    global_provider: Optional[str] = Field(
        None,
        description="Global LLM provider (bedrock | anthropic | ollama | gemini | azure | openai | openrouter | nebius | trustedrouter)",
    )

    # Per-provider model settings
    anthropic_model: Optional[str] = Field(
        None,
        description="Anthropic model (e.g., 'claude-sonnet-5-5', 'claude-opus-5-5')",
    )

    bedrock_model: Optional[str] = Field(
        None,
        description="Bedrock model ID (e.g., 'us.anthropic.claude-sonnet-4-5-20250929-v1:0')",
    )

    ollama_model: Optional[str] = Field(
        None, description="Ollama model (e.g., 'llama3:70b-instruct', 'mixtral:8x7b')"
    )

    gemini_model: Optional[str] = Field(
        None,
        description="Gemini model (e.g., 'gemini-4-neon', 'gemini-4-hydrogen')",
    )

    azure_model: Optional[str] = Field(
        None,
        description="Azure AI model (e.g., 'gpt-6.2-sol', 'DeepSeek-V4-Pro', 'phi-4')",
    )

    openai_model: Optional[str] = Field(
        None, description="OpenAI model (e.g., 'gpt-6.2-sol', 'gpt-6-luna')"
    )

    openrouter_model: Optional[str] = Field(
        None,
        description="OpenRouter model (e.g., 'anthropic/claude-sonnet-5.5', 'openai/gpt-6.2-sol')",
    )

    ollama_cloud_model: Optional[str] = Field(
        default=None, description="Ollama Cloud model"
    )

    nebius_model: Optional[str] = Field(
        None,
        description="Nebius model (e.g., 'Qwen/Qwen3-30B-A3B-Instruct-2507', 'deepseek-ai/DeepSeek-V4-Pro')",
    )

    trustedrouter_model: Optional[str] = Field(
        None,
        description="TrustedRouter model (e.g., 'anthropic/claude-sonnet-5.5', 'z-ai/glm-5.3')",
    )

    ollama_host: str = Field("http://localhost:11434", description="Ollama server URL")

    model_context_windows: Dict[str, int] = Field(
        default_factory=dict,
        description="Context window overrides for arbitrary models (e.g., {'my-custom-model': 32000})",
    )

    per_agent_providers: Dict[str, str] = Field(
        default_factory=dict,
        description="Per-agent provider overrides (e.g., {'supervisor': 'ollama'})",
    )

    per_agent_models: Dict[str, str] = Field(
        default_factory=dict,
        description="Per-agent model overrides (e.g., {'supervisor': 'llama3:70b'})",
    )

    profile: str = Field(
        "production",
        description="Agent configuration profile (development | production | performance | max | hybrid)",
    )

    lang: Optional[str] = Field(
        None,
        description="Local UI language (en, zh). Empty means English. Does not change agent selection.",
    )

    typed_questions: Optional[bool] = Field(
        None,
        description="Typed questions (the ask_user tool) in chat; None: the global "
        "setting, else on. See lobster.config.typed_questions.",
    )

    def save(self, workspace_path: Path) -> None:
        """
        Save configuration to workspace with atomic write.

        Args:
            workspace_path: Path to workspace directory

        Raises:
            IOError: If write operation fails

        Example:
            >>> config = WorkspaceProviderConfig(global_provider="ollama")
            >>> config.save(Path(".lobster_workspace"))
        """
        config_path = workspace_path / CONFIG_FILE_NAME

        # Ensure workspace directory exists
        workspace_path.mkdir(parents=True, exist_ok=True)

        try:
            # Write with indentation for human readability
            config_path.write_text(self.model_dump_json(indent=2))
            logger.info(f"Saved workspace config to {config_path}")
        except Exception as e:
            logger.error(f"Failed to save workspace config: {e}")
            raise

        # The shared resolver keeps the file it read; the next read must see this one.
        from lobster.core.config_resolver import ConfigResolver

        ConfigResolver.reset_instance()

    @classmethod
    def load(cls, workspace_path: Path) -> "WorkspaceProviderConfig":
        """
        Load configuration from workspace with graceful error handling.

        Handles:
        - Missing file: Returns default configuration
        - Corrupted JSON: Logs warning, returns defaults
        - Invalid schema: Logs validation errors, returns defaults

        Args:
            workspace_path: Path to workspace directory

        Returns:
            WorkspaceProviderConfig: Loaded or default configuration

        Example:
            >>> config = WorkspaceProviderConfig.load(Path(".lobster_workspace"))
            >>> if config.global_provider:
            ...     print(f"Using provider: {config.global_provider}")
        """
        config_path = workspace_path / CONFIG_FILE_NAME

        # File doesn't exist - return defaults
        if not config_path.exists():
            logger.debug(f"No workspace config found at {config_path}, using defaults")
            return cls()

        try:
            # Parse JSON
            data = json.loads(config_path.read_text(encoding="utf-8-sig"))
            config = cls(**data)
            logger.info(f"Loaded workspace config from {config_path}")
            return config

        except json.JSONDecodeError as e:
            logger.warning(
                f"Corrupted config file at {config_path}: {e}. Using defaults."
            )
            return cls()

        except Exception as e:
            # Catch Pydantic validation errors and other exceptions
            logger.warning(
                f"Invalid config schema at {config_path}: {e}. Using defaults."
            )
            return cls()

    @classmethod
    def exists(cls, workspace_path: Path) -> bool:
        """
        Check if workspace configuration file exists.

        Args:
            workspace_path: Path to workspace directory

        Returns:
            bool: True if configuration file exists

        Example:
            >>> if WorkspaceProviderConfig.exists(Path(".lobster_workspace")):
            ...     config = WorkspaceProviderConfig.load(Path(".lobster_workspace"))
        """
        config_path = workspace_path / CONFIG_FILE_NAME
        return config_path.exists()

    def reset(self) -> None:
        """
        Reset configuration to defaults (clears all overrides).

        Example:
            >>> config = WorkspaceProviderConfig.load(workspace)
            >>> config.reset()
            >>> config.save(workspace)  # Saves defaults
        """
        self.global_provider = None
        self.anthropic_model = None
        self.bedrock_model = None
        self.ollama_model = None
        self.gemini_model = None
        self.azure_model = None
        self.openai_model = None
        self.openrouter_model = None
        self.nebius_model = None
        self.ollama_cloud_model = None
        self.trustedrouter_model = None
        self.ollama_host = "http://localhost:11434"
        self.model_context_windows = {}
        self.per_agent_providers = {}
        self.per_agent_models = {}
        self.profile = "production"
        logger.info("Reset workspace config to defaults")
