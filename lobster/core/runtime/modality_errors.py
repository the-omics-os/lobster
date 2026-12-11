"""Errors the data manager raises about one modality, and the name a store returns.

Standard library only, so tools and test kits import these without importing
the data manager. Each error is a ``ValueError``: existing ``except ValueError``
handlers keep catching them.
"""

from typing import Iterable, Optional, Tuple


class ModalityError(ValueError):
    """A data-manager refusal or miss that names one modality."""

    reason: str = "modality"

    def __init__(
        self,
        message: str = "",
        *,
        modality_name: str = "",
        reason: Optional[str] = None,
    ):
        super().__init__(message)
        self.modality_name = modality_name
        if reason is not None:
            self.reason = reason


class ModalityStoreRefused(ModalityError):
    """``store_modality(..., replace=False)`` under a name that exists."""

    reason = "exists"


class ModalityNotFound(ModalityError):
    """No modality has this name. ``loaded``: the names known when it was raised."""

    reason = "not_found"

    def __init__(
        self,
        message: str = "",
        *,
        modality_name: str = "",
        reason: Optional[str] = None,
        loaded: Iterable[str] = (),
    ):
        super().__init__(message, modality_name=modality_name, reason=reason)
        self.loaded: Tuple[str, ...] = tuple(loaded)


class RecordedInputError(ModalityError):
    """A save would overwrite a file this session loaded (a recorded input)."""

    reason = "recorded_input"


class StoredName(str):
    """The name ``store_modality`` stored under; ``replaced`` is True when it
    replaced a modality of that name. Compares, hashes and serializes as the name."""

    def __new__(cls, name: str, replaced: bool = False):
        stored = super().__new__(cls, name)
        stored.replaced = replaced
        return stored
