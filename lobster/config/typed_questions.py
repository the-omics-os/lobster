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
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

ENV_VAR = "LOBSTER_TYPED_QUESTIONS"
CONFIG_KEY = "typed_questions"


def typed_questions_on(
    workspace_path: Optional[Path],
    *,
    environ: Optional[Mapping[str, str]] = None,
    global_config_path: Optional[Path] = None,
) -> bool:
    """True unless a setting turns typed questions off; never raises."""
    from lobster.core.catalog.factory import parse_flag

    env = os.environ if environ is None else environ
    flag = parse_flag(env.get(ENV_VAR))
    if flag is None and workspace_path is not None:
        from lobster.config.workspace_config import CONFIG_FILE_NAME

        flag = parse_flag(_read(Path(workspace_path) / CONFIG_FILE_NAME))
    if flag is None:
        if global_config_path is None:
            from lobster.config.global_config import CONFIG_DIR, CONFIG_FILE_NAME

            global_config_path = CONFIG_DIR / CONFIG_FILE_NAME
        flag = parse_flag(_read(Path(global_config_path)))
    return True if flag is None else flag


def _read(path: Path) -> Any:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data.get(CONFIG_KEY) if isinstance(data, dict) else None
    except Exception:
        logger.debug("Typed questions: could not read %s", path, exc_info=True)
        return None
