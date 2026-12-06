"""Characterization of the two provider helpers that carry copies.

Cluster A: DBAASP, IEDB and Peptipedia override ``_make_request`` to pass their
config values to the base implementation.
Cluster B: PubMed and bioRxiv/medRxiv map ``AccessionResolver`` output onto the
legacy dataset-accession dict.
"""

from unittest.mock import patch

import pytest

from lobster.tools.providers.biomolecule_provider import BaseBiomoleculeProvider
from lobster.tools.providers.biorxiv_medrxiv_provider import BioRxivMedRxivProvider
from lobster.tools.providers.dbaasp_provider import DBAASPProvider, DBAASPProviderConfig
from lobster.tools.providers.iedb_provider import IEDBProvider, IEDBProviderConfig
from lobster.tools.providers.peptipedia_provider import (
    PeptipediaProvider,
    PeptipediaProviderConfig,
)
from lobster.tools.providers.pubmed_provider import PubMedProvider


CONFIGURED = [
    (
        DBAASPProvider,
        DBAASPProviderConfig(
            max_retry=2, sleep_time=0.75, timeout=11
        ),
    ),
    (
        IEDBProvider,
        IEDBProviderConfig(max_retry=4, sleep_time=1.25, timeout=12),
    ),
    (
        PeptipediaProvider,
        PeptipediaProviderConfig(max_retry=5, sleep_time=1.5, timeout=13),
    ),
]


@pytest.mark.parametrize("provider_class,config", CONFIGURED)
def test_make_request_passes_config_values_to_the_base(provider_class, config):
    """Each provider hands its own retry, sleep and timeout values to the base."""
    provider = provider_class(config=config)

    with patch.object(
        BaseBiomoleculeProvider, "_make_request", return_value={"ok": True}
    ) as base:
        result = provider._make_request("https://example.org/x", {"q": "v"})

    assert result == {"ok": True}
    base.assert_called_once_with(
        "https://example.org/x",
        params={"q": "v"},
        max_retry=config.max_retry,
        sleep_time=config.sleep_time,
        timeout=config.timeout,
    )


@pytest.mark.parametrize("provider_class,config", CONFIGURED)
def test_providers_are_still_base_biomolecule_providers(provider_class, config):
    assert isinstance(provider_class(config=config), BaseBiomoleculeProvider)


DATASET_TEXT = (
    "Data are in GSE123456 and GSM654321, reads in SRR111111 and SRR111112, "
    "array data in E-MTAB-9999, bioprojects PRJEB12345 and PRJNA777777, "
    "platform GPL24676."
)


def _expected(platforms: bool):
    accessions = {
        "GEO": ["GSE123456", "GSM654321"],
        "SRA": ["SRR111111", "SRR111112"],
        "ArrayExpress": ["E-MTAB-9999"],
        "ENA": ["PRJEB12345"],
    }
    if platforms:
        accessions["Platforms"] = ["GPL24676"]
    return accessions


def test_pubmed_dataset_accessions_keep_the_platforms_key():
    provider = PubMedProvider.__new__(PubMedProvider)

    assert provider._extract_dataset_accessions(DATASET_TEXT) == _expected(True)


def test_biorxiv_dataset_accessions_have_no_platforms_key():
    provider = BioRxivMedRxivProvider.__new__(BioRxivMedRxivProvider)

    result = provider._extract_dataset_accessions(DATASET_TEXT)

    assert result == _expected(False)
    assert "Platforms" not in result
