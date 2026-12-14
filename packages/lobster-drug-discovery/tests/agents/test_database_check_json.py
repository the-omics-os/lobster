"""list_available_databases asks ChEMBL for JSON: ChEMBL answers XML otherwise.

The fake server below behaves like the real ones (checked against the live
services): ChEMBL returns XML unless the path ends in .json or the query has format=json; Open
Targets and PubChem return JSON.
"""

import httpx

from lobster.agents.drug_discovery.drug_discovery_expert import drug_discovery_expert
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.testing.provenance_replay import factory_tools

MODULE = "lobster.agents.drug_discovery.drug_discovery_expert"


def _like_the_real_servers(request: httpx.Request) -> httpx.Response:
    if "chembl" in request.url.host or "/chembl/" in request.url.path:
        if request.url.path.endswith(".json") or (
            request.url.params.get("format") == "json"
        ):
            return httpx.Response(200, json={"chembl_db_version": "ChEMBL_37"})
        return httpx.Response(
            200,
            text="<?xml version='1.0'?><response></response>",
            headers={"content-type": "application/xml"},
        )
    if "opentargets" in request.url.host:
        return httpx.Response(200, json={"data": {"__typename": "Query"}})
    return httpx.Response(200, json={"PropertyTable": {"Properties": []}})


def test_all_three_databases_reachable(tmp_path, monkeypatch):
    import lobster.agents.drug_discovery.shared_tools as shared

    real_client = httpx.Client
    monkeypatch.setattr(
        shared.httpx,
        "Client",
        lambda **kw: real_client(
            transport=httpx.MockTransport(_like_the_real_servers), **kw
        ),
    )
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    tool = factory_tools(drug_discovery_expert, MODULE, dm)["list_available_databases"]

    reply = tool.invoke({})

    for name in ("ChEMBL", "Open Targets", "PubChem"):
        assert f"{name}: Reachable (HTTP 200)" in reply, reply
