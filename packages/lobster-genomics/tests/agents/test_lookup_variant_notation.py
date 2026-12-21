"""lookup_variant refuses a genomic position it cannot send to Ensembl as given,
before any request, and names the accepted forms."""

import pytest

from lobster.agents.genomics.variant_analysis_expert import variant_analysis_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.protocol import REFUSED_PREFIX
from lobster.testing.provenance_replay import factory_tools

MODULE = "lobster.agents.genomics.variant_analysis_expert"


@pytest.mark.parametrize(
    "notation,notation_type",
    [
        ("17:43094464", "id"),  # a position with no allele
        ("17:43094464:A:G", "id"),  # coordinates sent as an identifier
        ("17:43094464-43094464", "region"),  # a region with no allele
        ("17:g.43094464", "hgvs"),  # HGVS with no change
    ],
)
def test_position_without_a_usable_allele_refuses(
    tmp_path, monkeypatch, notation, notation_type
):
    from lobster.services.data_access.ensembl_service import EnsemblService

    def no_network(*args, **kwargs):
        raise AssertionError("Ensembl was called")

    monkeypatch.setattr(EnsemblService, "get_variant_consequences", no_network)
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    tool = factory_tools(variant_analysis_expert, MODULE, dm)["lookup_variant"]

    reply = tool.invoke({"notation": notation, "notation_type": notation_type})

    assert reply.startswith(REFUSED_PREFIX), reply
    assert 'notation_type="hgvs"' in reply and 'notation_type="region"' in reply
