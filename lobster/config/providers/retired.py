"""Models a vendor has retired: a config that still names one stops with the replacement."""

from typing import Mapping, Tuple

from lobster.core.config_resolver import ConfigurationError
from lobster.i18n import t

# model id -> (vendor, end date, replacement the same provider offers)
Retirements = Mapping[str, Tuple[str, str, str]]

# Bedrock inference-profile prefixes that keep requests in one geography.
REGIONAL_PROFILES = ("eu.", "apac.")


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
    region = model_id.split(".", 1)[0] + "."
    if region in REGIONAL_PROFILES and replacement.startswith("global."):
        # Someone who picked eu. or apac. for data residency learns it before switching.
        message += " " + t("config.model_retired_no_region", region=region)
    raise RetiredModelError(message, help_text=message)
