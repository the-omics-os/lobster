"""The catalog's warnings, also for those who cannot read the log.

The Go TUI holds Python's terminal output back for its whole session, logging
included, so it listens here and shows each warning itself.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, List

_listeners: List[Callable[[str], None]] = []


def warn(logger: logging.Logger, message: str, *args: Any) -> None:
    """``logger.warning(message, *args)``, also told to every listener."""
    logger.warning(message, *args)
    if not _listeners:
        return
    text = message % args if args else message
    for listener in list(_listeners):
        try:
            listener(text)
        except Exception:  # a listener never breaks the catalog
            logger.debug("Catalog: a warning listener failed", exc_info=True)


def listen(listener: Callable[[str], None]) -> Callable[[], None]:
    """Tell ``listener`` every catalog warning from now on; returns what stops it."""
    _listeners.append(listener)

    def stop() -> None:
        if listener in _listeners:
            _listeners.remove(listener)

    return stop
