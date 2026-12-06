"""Whether the supervisor asks the user with typed questions (the ask_user tool).

First setting found wins: ``LOBSTER_TYPED_QUESTIONS``, the workspace's
``provider_config.json``, the global ``providers.json``; unset means on. Off:
the supervisor gets no ask_user, get_dashboard_schema or get_question_reference,
and asks in plain text in its reply. The tool's instructions are sent with every
request of a chat, so off saves those tokens.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from lobster.i18n import h

logger = logging.getLogger(__name__)

ENV_VAR = "LOBSTER_TYPED_QUESTIONS"
CONFIG_KEY = "typed_questions"

# Where the setting came from, as typed_questions_setting() names it.
FROM_ENV, FROM_WORKSPACE, FROM_GLOBAL, FROM_DEFAULT = (
    "environment variable",
    "workspace config",
    "global user config",
    "default",
)


def typed_questions_on(
    workspace_path: Optional[Path],
    *,
    environ: Optional[Mapping[str, str]] = None,
    global_config_path: Optional[Path] = None,
) -> bool:
    """True unless a setting turns typed questions off; never raises."""
    try:
        return typed_questions_setting(
            workspace_path, environ=environ, global_config_path=global_config_path
        )[0]
    except Exception:  # a setting that cannot be read means on
        logger.debug("typed-questions setting unreadable; on", exc_info=True)
        return True


def typed_questions_setting(
    workspace_path: Optional[Path],
    *,
    environ: Optional[Mapping[str, str]] = None,
    global_config_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    """The setting in force and where it came from (one of the FROM_ names)."""
    from lobster.core.catalog.factory import parse_flag

    env = os.environ if environ is None else environ
    flag = parse_flag(env.get(ENV_VAR))
    if flag is not None:
        return flag, FROM_ENV
    if workspace_path is not None:
        from lobster.config.workspace_config import CONFIG_FILE_NAME

        flag = parse_flag(_read(Path(workspace_path) / CONFIG_FILE_NAME))
        if flag is not None:
            return flag, FROM_WORKSPACE
    if global_config_path is None:
        from lobster.config.global_config import CONFIG_DIR, CONFIG_FILE_NAME

        global_config_path = CONFIG_DIR / CONFIG_FILE_NAME
    flag = parse_flag(_read(Path(global_config_path)))
    if flag is not None:
        return flag, FROM_GLOBAL
    return True, FROM_DEFAULT


def init_question() -> Tuple[str, str]:
    """Title and text of the init question; its default answer is Yes."""
    return h("Typed questions"), h(
        "When Lobster needs a decision from you, it can show an interactive "
        "on-screen component in the terminal (a slider, options or a plate of "
        "samples), so you can answer in one step instead of going back and forth. "
        "This uses about 1,700 more tokens per request. If you turn it off, "
        "Lobster asks in plain text. Change it any time: "
        "`lobster config typed-questions on` or `off`."
    )


def init_prompt() -> str:
    return h("Use typed questions? (experimental)")


def setting_line(workspace_path: Optional[Path]) -> str:
    """The setting in force as a line, e.g. 'Typed questions: on (default).'"""
    on, source = typed_questions_setting(workspace_path)
    return h("Typed questions: {state} ({where}).").format(
        state=h("on") if on else h("off"),
        where=h(source) + (f" {ENV_VAR}" if source == FROM_ENV else ""),
    )


def override_note(
    workspace_path: Optional[Path], *, global_config: bool
) -> Optional[str]:
    """After an answer is saved: the line saying it does not apply here, or None."""
    on, source = typed_questions_setting(workspace_path)
    if source != FROM_ENV and not (global_config and source == FROM_WORKSPACE):
        return None
    return h("Typed questions stay {state} here, because {where} sets it.").format(
        state=h("on") if on else h("off"),
        where=h(source) + (f" {ENV_VAR}" if source == FROM_ENV else ""),
    )


def init_default(workspace_path: Optional[Path], *, global_config: bool) -> bool:
    """The answer the init question starts at: the saved setting (shell ignored)."""
    if global_config:
        from lobster.config.global_config import GlobalProviderConfig

        saved = GlobalProviderConfig.load().typed_questions
        return True if saved is None else saved
    return typed_questions_setting(workspace_path, environ={})[0]


def save_typed_questions(
    value: bool, workspace_path: Optional[Path], *, global_config: bool
) -> Path:
    """Write the setting into the workspace's or the global config; returns the file."""
    if global_config:
        from lobster.config.global_config import GlobalProviderConfig

        config = GlobalProviderConfig.load()
        config.typed_questions = value
        config.save()
        return GlobalProviderConfig.get_config_path()
    from lobster.config.workspace_config import (
        CONFIG_FILE_NAME,
        WorkspaceProviderConfig,
    )

    workspace = Path(workspace_path)
    config = WorkspaceProviderConfig.load(workspace)
    config.typed_questions = value
    workspace.mkdir(parents=True, exist_ok=True)
    config.save(workspace)
    return workspace / CONFIG_FILE_NAME


def _read(path: Path) -> Any:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data.get(CONFIG_KEY) if isinstance(data, dict) else None
    except Exception:
        logger.debug("Typed questions: could not read %s", path, exc_info=True)
        return None
