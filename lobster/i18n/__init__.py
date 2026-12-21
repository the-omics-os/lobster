"""Local UI language catalogs.

English (``en.json``) is the complete catalog. Other files are overlays.
A missing key or an unknown language returns English. This module uses only
the standard library so ``lobster/cli.py`` can load it before Typer builds help.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping, MutableSequence, Optional

_DIR = Path(__file__).resolve().parent
_LANG = "en"
# Where the current language came from: default, flag, env, workspace,
# global or explicit (set in code, e.g. the init language screen).
_SOURCE = "default"
_EXPLICIT_SOURCES = frozenset({"flag", "env", "explicit"})
_CACHE: dict[str, dict[str, str]] = {}

# Easy-Mandarin overlay. Aliases all select ``zh``.
_ALIASES = {
    "en": "en",
    "english": "en",
    "zh": "zh",
    "zh-cn": "zh",
    "zh-hans": "zh",
    "cn": "zh",
    "chinese": "zh",
    "mandarin": "zh",
}


def catalog_dir() -> Path:
    return _DIR


def current_lang() -> str:
    return _LANG


def lang_source() -> str:
    """Return where the current language came from."""
    return _SOURCE


def language_was_explicit() -> bool:
    """True when the user chose the language for this run (flag, env or prompt)."""
    return _SOURCE in _EXPLICIT_SOURCES


def canonicalize(lang: Optional[str]) -> str:
    if not lang:
        return "en"
    key = lang.strip().lower().replace("_", "-")
    return _ALIASES.get(key, key)


def _load(code: str) -> dict[str, str]:
    if code in _CACHE:
        return _CACHE[code]
    path = _DIR / f"{code}.json"
    if not path.is_file():
        _CACHE[code] = {}
        return _CACHE[code]
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    _CACHE[code] = {str(k): str(v) for k, v in data.items()}
    return _CACHE[code]


def known_overlay(code: str) -> bool:
    return bool(re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]+)*", code)) and (
        code == "en" or (_DIR / f"{code}.json").is_file()
    )


def consume_lang_flag(argv: Optional[MutableSequence[str]]) -> Optional[str]:
    """Remove ``--lang`` from argv. The last occurrence wins."""
    if not argv or len(argv) < 2:
        return None
    found: Optional[str] = None
    kept = [argv[0]]
    i = 1
    while i < len(argv):
        item = argv[i]
        if item == "--":
            kept.extend(argv[i:])
            break
        if item == "--lang" and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            found = argv[i + 1]
            i += 2
            continue
        if item.startswith("--lang="):
            found = item.split("=", 1)[1]
            i += 1
            continue
        kept.append(item)
        i += 1
    if found is not None:
        argv[:] = kept
    return found


def read_workspace_lang(workspace: Optional[Path] = None) -> Optional[str]:
    """Read ``lang`` from provider_config.json. Does not open config.toml.

    A file that cannot be read (no access, not UTF-8, not JSON) or a current
    folder that is gone gives no language: every command reads this at start.
    """
    try:
        root = workspace if workspace is not None else Path.cwd()
        path = root / "provider_config.json"
        if not path.is_file():
            path = root / ".lobster_workspace" / "provider_config.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("lang")
    if isinstance(value, str) and value.strip():
        return value
    return None


def _global_config_dir(environ: Optional[Mapping[str, str]] = None) -> Path:
    """User-wide config folder. Mirrors ``lobster.config.global_config.CONFIG_DIR``."""
    env = os.environ if environ is None else environ
    if os.name == "nt":
        return Path(env.get("APPDATA") or Path.home()) / "lobster"
    return Path(env.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "lobster"


def read_global_lang(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Read ``lang`` from the user-wide providers.json, if any."""
    path = _global_config_dir(environ) / "providers.json"
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):  # no access, not UTF-8, not JSON
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("lang")
    if isinstance(value, str) and value.strip():
        return value
    return None


def _expanded(raw: str) -> Path:
    """``~user/x`` for a user this system does not know stays as typed."""
    try:
        return Path(raw).expanduser()
    except RuntimeError:
        return Path(raw)


def _workspace_of(selected: Optional[Path]) -> Optional[Path]:
    """The workspace the command will use, by the workspace resolver's rules: a
    project folder names its own workspace, and with none named, the project
    holding the current folder. None: the current folder, as before."""
    from lobster.core.runtime.workspace import (
        WORKSPACE_FOLDER_NAME,
        _named_workspace,
        find_project_root,
    )

    if selected is not None:
        return _named_workspace(selected)
    try:
        root = find_project_root()
    except OSError:  # the current folder is gone
        return None
    return None if root is None else root / WORKSPACE_FOLDER_NAME


def resolve_lang(
    argv: Optional[MutableSequence[str]] = None,
    environ: Optional[Mapping[str, str]] = None,
    workspace: Optional[Path] = None,
) -> str:
    """Pick a language and make it current.

    First source wins: ``--lang``, ``LOBSTER_LANG``, the workspace, the user-wide
    config, then English.
    """
    global _LANG, _SOURCE
    env = os.environ if environ is None else environ
    # Read workspace selection without consuming its actual CLI arguments.
    selected_workspace = workspace
    if selected_workspace is None and argv:
        for i, item in enumerate(argv[1:], 1):
            if item == "--":
                break
            if item in ("--workspace", "-w") and i + 1 < len(argv):
                selected_workspace = _expanded(argv[i + 1])
            elif item.startswith("--workspace="):
                selected_workspace = _expanded(item.split("=", 1)[1])
    if selected_workspace is None and env.get("LOBSTER_WORKSPACE"):
        selected_workspace = _expanded(env["LOBSTER_WORKSPACE"])
    source = "flag"
    chosen = consume_lang_flag(argv)
    if not chosen:
        source, chosen = "env", env.get("LOBSTER_LANG")
    if not chosen:
        source, chosen = "workspace", read_workspace_lang(
            _workspace_of(selected_workspace)
        )
    if not chosen:
        source, chosen = "global", read_global_lang(env)
    if not chosen:
        source = "default"
    code = canonicalize(chosen)
    if not known_overlay(code):
        code = "en"
    _LANG, _SOURCE = code, source
    return _LANG


def _apply(lang: Optional[str]) -> str:
    global _LANG
    code = canonicalize(lang)
    if not known_overlay(code):
        code = "en"
    _LANG = code
    return _LANG


def set_lang(lang: Optional[str]) -> str:
    """Set the process language as the user's explicit choice.

    Unknown codes fall back to English.
    """
    global _SOURCE
    _SOURCE = "explicit"
    return _apply(lang)


@contextmanager
def use_lang(lang: Optional[str]) -> Iterator[str]:
    """Temporarily switch the process language, then restore it.

    Machine-readable output (JSON) renders under ``use_lang("en")`` so keys,
    labels and enum-like values never depend on the UI language.
    """
    global _LANG, _SOURCE
    previous, previous_source = _LANG, _SOURCE
    try:
        yield _apply(lang)
    finally:
        _LANG, _SOURCE = previous, previous_source


def write_workspace_lang(workspace: Path, lang: str) -> str:
    """Store ``lang`` in provider_config.json without dropping other keys."""
    code = canonicalize(lang)
    if not known_overlay(code):
        code = "en"
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / "provider_config.json"
    data: dict = {}
    if path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("provider_config.json must contain a JSON object")
        data = loaded
    data["lang"] = code
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=workspace,
            prefix=".provider-config-",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(data, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return set_lang(code)


_PHRASES: Optional[dict[str, str]] = None


def _phrases() -> dict[str, str]:
    global _PHRASES
    if _PHRASES is None:
        path = _DIR / "phrases.zh.json"
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            _PHRASES = loaded if isinstance(loaded, dict) else {}
        else:
            _PHRASES = {}
    return _PHRASES


def h(english: str) -> str:
    """Translate one English UI sentence. Unknown sentences stay English."""
    if _LANG != "zh":
        return english
    return _phrases().get(english, english)


def reply_language_instruction() -> str:
    """One supervisor sentence. Empty unless the UI language is Chinese."""
    if _LANG != "zh":
        return ""
    return (
        "Reply to the user in easy Simplified Chinese. "
        "Keep tool names, file paths, gene symbols, accessions, and code in English."
    )


def t(key: str, **variables: object) -> str:
    """Return the active translation, or English, or the key if both lack it."""
    text = _load(_LANG).get(key)
    if text is None:
        text = _load("en").get(key, key)
    if variables:
        try:
            return text.format(**variables)
        except (IndexError, KeyError, ValueError) as exc:
            warnings.warn(f"i18n: unformatted template for {key!r}: {exc}", stacklevel=2)
            return text
    return text
