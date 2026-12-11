"""What the Open Targets druggability score is made of.

The bodies under ``tests/fixtures/recorded/`` are real Open Targets replies for
BRAF (``ENSG00000157764``), BRCA1 (``ENSG00000012048``) and TUBB
(``ENSG00000196230``), trimmed to three association rows.

Two things are checked here. First, that a component the score reports is
computed from the reply it claims to read: Open Targets writes the modality of
a tractability bucket as ``SM``, ``AB``, ``PR`` or ``OC``, and a comparison
against spelled-out names can never match, so the known-drug component was 0
for every target in the platform. Second, that a component which is not
measured says so instead of passing a constant off as evidence.

The weights themselves are not settled here. They are a scientific choice, and
the composite keeps today's arithmetic until that choice is made.
"""

import json
from pathlib import Path

import pytest

from lobster.services.drug_discovery.opentargets_service import OpenTargetsService

RECORDED = Path(__file__).resolve().parents[1] / "fixtures" / "recorded"


def recorded(name):
    """The GraphQL envelope of a recorded reply."""
    return json.loads((RECORDED / name).read_text())


@pytest.fixture
def service(monkeypatch):
    """The service with its one HTTP call replaced by a recorded body."""
    service = OpenTargetsService()
    served = {}

    def post_graphql(query, variables):
        return served["body"]["data"], None

    monkeypatch.setattr(service, "_post_graphql", post_graphql)
    service.serve = served.__setitem__
    return service


def test_known_drug_component_sees_an_approved_drug(service):
    """BRAF carries ('SM', 'Approved Drug') = true; vemurafenib is approved."""
    service.serve("body", recorded("opentargets_score_braf.json"))

    _, stats, _ = service.score_target("ENSG00000157764")

    buckets = [
        entry
        for entry in recorded("opentargets_score_braf.json")["data"]["target"][
            "tractability"
        ]
        if entry["value"]
    ]
    assert ("SM", "Approved Drug") in [(b["modality"], b["label"]) for b in buckets]
    assert stats["component_scores"]["known_drug"] == 1.0, (
        "BRAF has an approved small-molecule drug in the reply, so the "
        "known-drug component cannot be 0"
    )


def test_modalities_are_named_not_coded(service):
    """A reply a person reads says 'small molecule', not 'SM'."""
    service.serve("body", recorded("opentargets_tractability_tubb.json"))

    _, stats, _ = service.assess_tractability("ENSG00000196230")

    assert set(stats["modality_verdicts"]) <= {
        "small molecule",
        "antibody",
        "protac",
        "other clinical modality",
    }, f"raw Open Targets codes reached the user: {sorted(stats['modality_verdicts'])}"


def test_an_unmeasured_component_says_so(service):
    """No expression source is wired, so 0.5 is not an expression finding."""
    service.serve("body", recorded("opentargets_score_braf.json"))

    _, stats, _ = service.score_target("ENSG00000157764")

    basis = stats["component_basis"]
    assert "not measured" in basis["expression_specificity"].lower()
    assert "disease" in basis["literature"].lower(), (
        "the literature component counts associated diseases; the reply has to "
        "say that rather than call it literature evidence"
    )


def test_absent_safety_data_is_not_called_safe(service):
    """BRCA1 has no curated liability. That is missing data, not a clean record."""
    service.serve("body", recorded("opentargets_score_brca1.json"))

    _, stats, _ = service.score_target("ENSG00000012048")

    assert stats["n_safety_liabilities"] == 0
    assert "no curated" in stats["component_basis"]["pathogenicity"].lower(), (
        "a pathogenicity score of 1.0 from an empty list has to be marked as "
        "absent evidence"
    )


def test_scoring_ir_replays_the_scored_dimensions(monkeypatch):
    from lobster.testing.provenance_replay import replay_ir

    import httpx
    from types import SimpleNamespace

    body = recorded("opentargets_score_braf.json")
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *args, **kwargs: SimpleNamespace(
            json=lambda: body, raise_for_status=lambda: None
        ),
    )
    monkeypatch.setattr(
        OpenTargetsService, "_post_graphql", lambda *args: (body["data"], None)
    )
    _, stats, ir = OpenTargetsService().score_target("ENSG00000157764")
    scope = replay_ir(ir)
    assert scope["stats"]["component_scores"] == stats["component_scores"]
    assert scope["stats"]["component_basis"] == stats["component_basis"]


def test_the_composite_still_adds_up(service):
    """The weights are unchanged, so the composite is the weighted sum."""
    service.serve("body", recorded("opentargets_score_braf.json"))

    _, stats, _ = service.score_target("ENSG00000157764")

    expected = sum(
        stats["component_scores"][name] * weight
        for name, weight in stats["weights"].items()
    )
    assert stats["druggability_score"] == pytest.approx(
        round(min(max(expected, 0.0), 1.0), 4)
    )
