"""
Global user-level provider configuration (cross-project defaults).

This module provides user-level configuration management that applies across
all Lobster workspaces unless overridden by workspace-specific settings.

Storage Location (platform-specific):
- Linux and macOS: $XDG_CONFIG_HOME/lobster/providers.json
  (~/.config/lobster/providers.json when XDG_CONFIG_HOME is unset)
- Windows: %APPDATA%\\lobster\\providers.json

Priority Hierarchy:
1. Runtime overrides (CLI flags)
2. Workspace config (.lobster_workspace/provider_config.json)
3. Global user config (platform-specific path) ← This module
4. Environment variables (.env file)
5. Auto-detection
6. Defaults

Example:
    >>> from lobster.config.global_config import GlobalProviderConfig
    >>>
    >>> # Load user-level config
    >>> config = GlobalProviderConfig.load()
    >>>
    >>> # Set defaults for all projects
    >>> config.default_provider = "ollama"
    >>> config.ollama_default_model = "mixtral:8x7b-instruct"
    >>> config.save()
"""

import json
import logging
import os
import platform
from pathlib import Path
from typing import Dict, Optional

from pydantic import Field, field_validator

from lobster.config.base_config import ProviderConfigBase

logger = logging.getLogger(__name__)

# Configuration file location (cross-platform)
# Unix (Linux/macOS): ~/.config/lobster/ (CLI convention - consistent across Unix)
# Windows: %APPDATA%\lobster\ (Windows convention)
if platform.system() == "Windows":
    CONFIG_DIR = Path(os.environ.get("APPDATA") or Path.home()) / "lobster"
else:
    # Unix: Use XDG_CONFIG_HOME or fallback to ~/.config (same for Linux and macOS)
    CONFIG_DIR = (
        Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "lobster"
    )


def pending_install_path() -> Path:
    """Where ``lobster init`` leaves a uv tool reinstall it could not run.

    Windows locks the running tool, so init prints the command and exits; the
    Windows installer runs the command from this file after init.
    """
    return CONFIG_DIR / "pending_install.json"


CONFIG_FILE_NAME = "providers.json"
CREDENTIALS_FILE_NAME = "credentials.env"

# Secure file permissions for credentials (owner read/write only)
CREDENTIALS_FILE_MODE = 0o600

# Legacy config location - no longer used, kept for migration only
LEGACY_CONFIG_DIR = None  # Migration removed since we're keeping ~/.config/ on Unix


def get_global_credentials_path() -> Path:
    """
    Get the path to the global credentials file.

    Returns:
        Path: Path to ~/.config/lobster/credentials.env

    Example:
        >>> path = get_global_credentials_path()
        >>> print(f"Credentials location: {path}")
    """
    return CONFIG_DIR / CREDENTIALS_FILE_NAME


def global_credentials_exist() -> bool:
    """
    Check if global credentials file exists.

    Returns:
        bool: True if credentials.env exists

    Example:
        >>> if global_credentials_exist():
        ...     load_dotenv(get_global_credentials_path())
    """
    return get_global_credentials_path().exists()


def _open_private_file(path: Path, *, binary: bool = False, exclusive: bool = False):
    """Open a secret file at 0600 before truncating or writing any contents.

    Existing files are tightened before rewrite. Permission failures propagate;
    this is not an atomic replacement or a rollback of an earlier configuration.
    """
    flags = os.O_WRONLY | os.O_CREAT
    if exclusive:
        flags |= os.O_EXCL
    fd = os.open(path, flags, CREDENTIALS_FILE_MODE)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, CREDENTIALS_FILE_MODE)
        else:
            os.chmod(path, CREDENTIALS_FILE_MODE)
        os.ftruncate(fd, 0)
        return os.fdopen(
            fd, "wb" if binary else "w", encoding=None if binary else "utf-8"
        )
    except BaseException:
        os.close(fd)
        raise


def save_global_credentials(env_vars: dict, append: bool = False) -> Path:
    """
    Save credentials to global credentials.env with secure permissions.

    Creates ~/.config/lobster/ directory if needed.
    Sets file permissions to 0o600 (owner read/write only).

    Args:
        env_vars: Dictionary of environment variable names to values
                  e.g., {"GOOGLE_API_KEY": "xxx", "ANTHROPIC_API_KEY": "yyy"}
        append: If True, append to existing file. If False, overwrite.

    Returns:
        Path: Path to the saved credentials file

    Raises:
        IOError: If write operation fails

    Example:
        >>> save_global_credentials({"GOOGLE_API_KEY": "my-api-key"})
        >>> # Creates ~/.config/lobster/credentials.env with mode 0o600
    """
    credentials_path = get_global_credentials_path()

    # Ensure config directory exists
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    # Build content
    lines = []
    if append and credentials_path.exists():
        # Read existing content, filter out keys we're updating
        existing_content = credentials_path.read_text()
        for line in existing_content.splitlines():
            # Keep lines that aren't being overwritten
            key = line.split("=")[0].strip() if "=" in line else None
            if key not in env_vars:
                lines.append(line)
        # Add a blank line separator if we have existing content
        if lines and not lines[-1].strip() == "":
            lines.append("")

    # Add header for new credentials if starting fresh
    if not append or not credentials_path.exists():
        lines.append("# Lobster AI Global Credentials")
        lines.append("# Generated by 'lobster init --global'")
        lines.append("# WARNING: Keep this file secure - contains API keys")
        lines.append("")

    # Add new credentials
    for key, value in env_vars.items():
        if value:  # Only write non-empty values
            lines.append(f"{key}={value}")

    # Write with newline at end
    content = "\n".join(lines)
    if not content.endswith("\n"):
        content += "\n"

    with _open_private_file(credentials_path) as stream:
        stream.write(content)
    logger.info(f"Saved global credentials to {credentials_path} (mode: 0o600)")

    return credentials_path


def check_credentials_permissions() -> tuple[bool, str]:
    """
    Check if global credentials file has secure permissions.

    Returns:
        tuple[bool, str]: (is_secure, message)
            - is_secure: True if permissions are 0o600 or more restrictive
            - message: Description of the check result

    Example:
        >>> is_secure, msg = check_credentials_permissions()
        >>> if not is_secure:
        ...     print(f"Warning: {msg}")
    """
    credentials_path = get_global_credentials_path()

    if not credentials_path.exists():
        return True, "No credentials file exists"

    try:
        mode = credentials_path.stat().st_mode & 0o777
        if mode <= CREDENTIALS_FILE_MODE:
            return True, f"Credentials file has secure permissions ({oct(mode)})"
        else:
            return False, (
                f"Credentials file has overly permissive permissions ({oct(mode)}). "
                f"Recommended: {oct(CREDENTIALS_FILE_MODE)}. "
                f"Run: chmod 600 {credentials_path}"
            )
    except Exception as e:
        return True, f"Could not check permissions: {e}"


class GlobalProviderConfig(ProviderConfigBase):
    """
    Global user-level defaults for LLM providers and models.

    These settings apply across all Lobster projects unless overridden
    by workspace-specific configurations.

    Attributes:
        default_provider: Default LLM provider (any entry in VALID_PROVIDERS)
        default_profile: Default agent configuration profile
        anthropic_default_model: Default Anthropic model for all projects
        bedrock_default_model: Default Bedrock model for all projects
        ollama_default_model: Default Ollama model for all projects
        gemini_default_model: Default Gemini model for all projects
        azure_default_model: Default Azure AI model for all projects
        ollama_default_host: Default Ollama server URL

    Example:
        >>> config = GlobalProviderConfig(
        ...     default_provider="anthropic",
        ...     anthropic_default_model="claude-sonnet-4-20250514",
        ...     default_profile="production"
        ... )
        >>> config.save()
    """

    @property
    def provider_field_name(self) -> str:
        return "default_provider"

    @property
    def model_field_suffix(self) -> str:
        return "_default_model"

    default_provider: Optional[str] = Field(
        None,
        description="Default LLM provider (bedrock | anthropic | ollama | gemini | azure | openai | openrouter | nebius | trustedrouter)",
    )

    default_profile: str = Field(
        "production", description="Default agent configuration profile"
    )

    # Per-provider default models
    anthropic_default_model: Optional[str] = Field(
        None, description="Default Anthropic model (e.g., 'claude-sonnet-5-5')"
    )

    bedrock_default_model: Optional[str] = Field(
        None,
        description="Default Bedrock model ID (e.g., 'us.anthropic.claude-sonnet-4-5-20250929-v1:0')",
    )

    ollama_default_model: Optional[str] = Field(
        None, description="Default Ollama model (e.g., 'llama3:70b-instruct')"
    )

    gemini_default_model: Optional[str] = Field(
        None, description="Default Gemini model (e.g., 'gemini-4-neon')"
    )

    azure_default_model: Optional[str] = Field(
        None,
        description="Default Azure AI model (e.g., 'gpt-6.2-sol', 'DeepSeek-V4-Pro', 'phi-4')",
    )

    openai_default_model: Optional[str] = Field(
        None, description="Default OpenAI model (e.g., 'gpt-6.2-sol')"
    )

    openrouter_default_model: Optional[str] = Field(
        None,
        description="Default OpenRouter model (e.g., 'anthropic/claude-sonnet-5.5', 'openai/gpt-6.2-sol')",
    )

    ollama_cloud_default_model: Optional[str] = Field(
        default=None, description="Ollama Cloud model"
    )

    nebius_default_model: Optional[str] = Field(
        None,
        description="Default Nebius model (e.g., 'Qwen/Qwen3-30B-A3B-Instruct-2507')",
    )

    trustedrouter_default_model: Optional[str] = Field(
        None,
        description="Default TrustedRouter model (e.g., 'anthropic/claude-sonnet-5.5')",
    )

    ollama_default_host: str = Field(
        "http://localhost:11434", description="Default Ollama server URL"
    )

    lang: Optional[str] = Field(
        None,
        description="UI language (en, zh) for all workspaces. A workspace lang wins.",
    )

    lamin_enabled: Optional[bool] = Field(
        None,
        description="LaminDB catalog for workspaces without their own LOBSTER_LAMIN "
        "(None: off).",
    )

    typed_questions: Optional[bool] = Field(
        None,
        description="Typed questions (the ask_user tool) for workspaces without "
        "their own setting (None: on).",
    )

    @field_validator("lamin_enabled", mode="before")
    @classmethod
    def _lamin_flag(cls, value):
        # The catalog ignores a value it cannot read; so does this model, rather
        # than dropping the whole file.
        from lobster.core.catalog.factory import parse_flag

        return parse_flag(value)

    model_context_windows: Dict[str, int] = Field(
        default_factory=dict,
        description="Context window overrides for arbitrary models (e.g., {'us.meta.llama3-1-70b-instruct-v1:0': 128000})",
    )

    def save(self) -> None:
        """
        Save global configuration to user config directory.

        Creates ~/.config/lobster/ directory if it doesn't exist.

        Raises:
            IOError: If write operation fails

        Example:
            >>> config = GlobalProviderConfig.load()
            >>> config.default_provider = "ollama"
            >>> config.save()
        """
        config_path = CONFIG_DIR / CONFIG_FILE_NAME

        # Ensure config directory exists
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)

        try:
            # Write with indentation for human readability
            config_path.write_text(self.model_dump_json(indent=2))
            logger.info(f"Saved global config to {config_path}")
        except Exception as e:
            # Callers (lobster init) tell the user; this is for the debug log.
            logger.debug(f"Failed to save global config: {e}")
            raise

    @classmethod
    def load(cls) -> "GlobalProviderConfig":
        """
        Load global configuration with graceful error handling.

        Handles:
        - Missing file: Returns default configuration
        - Corrupted JSON: Logs warning, returns defaults
        - Invalid schema: Logs validation errors, returns defaults

        Returns:
            GlobalProviderConfig: Loaded or default configuration

        Example:
            >>> config = GlobalProviderConfig.load()
            >>> if config.default_provider:
            ...     print(f"Global default: {config.default_provider}")
        """
        config_path = CONFIG_DIR / CONFIG_FILE_NAME

        # File doesn't exist - return defaults
        if not config_path.exists():
            logger.debug(f"No global config found at {config_path}, using defaults")
            return cls()

        try:
            # Parse JSON
            data = json.loads(config_path.read_text(encoding="utf-8-sig"))
            config = cls(**data)
            logger.info(f"Loaded global config from {config_path}")
            return config

        except json.JSONDecodeError as e:
            logger.warning(
                f"Corrupted global config file at {config_path}: {e}. Using defaults."
            )
            return cls()

        except Exception as e:
            # Catch Pydantic validation errors and other exceptions
            logger.warning(
                f"Invalid global config schema at {config_path}: {e}. Using defaults."
            )
            return cls()

    @classmethod
    def exists(cls) -> bool:
        """
        Check if global configuration file exists.

        Returns:
            bool: True if configuration file exists

        Example:
            >>> if GlobalProviderConfig.exists():
            ...     config = GlobalProviderConfig.load()
            ... else:
            ...     print("No global config - using defaults")
        """
        config_path = CONFIG_DIR / CONFIG_FILE_NAME
        return config_path.exists()

    def reset(self) -> None:
        """
        Reset configuration to defaults.

        Example:
            >>> config = GlobalProviderConfig.load()
            >>> config.reset()
            >>> config.save()  # Saves defaults
        """
        self.default_provider = None
        self.default_profile = "production"
        self.anthropic_default_model = None
        self.bedrock_default_model = None
        self.ollama_default_model = None
        self.gemini_default_model = None
        self.azure_default_model = None
        self.openrouter_default_model = None
        self.nebius_default_model = None
        self.ollama_cloud_default_model = None
        self.trustedrouter_default_model = None
        self.ollama_default_host = "http://localhost:11434"
        self.lamin_enabled = None
        self.typed_questions = None
        self.model_context_windows = {}
        logger.info("Reset global config to defaults")

    @classmethod
    def get_config_path(cls) -> Path:
        """
        Get the path to the global configuration file.

        Returns:
            Path: Path to ~/.config/lobster/providers.json

        Example:
            >>> path = GlobalProviderConfig.get_config_path()
            >>> print(f"Config location: {path}")
        """
        return CONFIG_DIR / CONFIG_FILE_NAME
