"""Models a vendor has retired: a config that still names one stops with the replacement."""

from typing import Mapping, Tuple

from lobster.core.config_resolver import ConfigurationError
from lobster.i18n import t

# model id -> (vendor, end date, replacement the same provider offers)
Retirements = Mapping[str, Tuple[str, str, str]]


class RetiredModelError(ConfigurationError):
    """The configured model is retired; the message names what to use instead."""


def refuse_retired(retired: Retirements, model_id: str) -> None:
    """Raise RetiredModelError when *model_id* is one of the provider's retired models."""
    if model_id not in retired:
        return
    vendor, date, replacement = retired[model_id]
    message = t(
        "config.model_retired",
        model=model_id,
        vendor=vendor,
        date=date,
        replacement=replacement,
    )
    if replacement.startswith("global.") and not model_id.startswith("global."):
        # Bedrock: the source kept requests in one geography (in-region, us., eu.,
        # apac.); someone who chose it for data residency learns this before switching.
        message += " " + t("config.model_retired_no_region")
    raise RetiredModelError(message, help_text=message)
