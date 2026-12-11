"""Potency is only a ranking once the values share a unit.

The bodies under ``tests/fixtures/recorded/`` are real ChEMBL ``/activity``
replies, trimmed to eight records: the IC50 records of target ``CHEMBL369``,
which mix ``nM``, ``ug.mL-1`` and ``mg kg-1``, and the records of methotrexate
(``CHEMBL34259``), which mix ``nM`` and ``ug.mL-1`` and include a ``>`` record.

ChEMBL holds tens of thousands of IC50 records in mass concentration, so a
ranking on the raw number puts a weak micromolar compound above a strong
nanomolar one, and a dose in ``mg kg-1`` above both. Converting mass
concentration needs a molecular weight the activity endpoint does not carry,
so those records cannot join the ranking; they are reported, not silently
ordered.

A censored record (``>`` or ``<``) is a bound: ``> 500 ug.mL-1`` says the
compound is weaker than 500, so it cannot be anyone's best measurement.

How to summarise the comparable records -- the lowest value, or a median with
a spread -- is a separate question, and the lowest value is kept here.
"""

import json
from pathlib import Path

import pytest

from lobster.services.drug_discovery.chembl_service import (
    ChEMBLService,
    activity_in_nanomolar,
)

RECORDED = Path(__file__).resolve().parents[1] / "fixtures" / "recorded"


def recorded(name):
    return json.loads((RECORDED / name).read_text())


@pytest.fixture
def service(monkeypatch):
    """The service with its HTTP GET replaced by one recorded body."""
    service = ChEMBLService()
    served = {}

    def get_json(url, params=None, **kwargs):
        return served["body"], None

    monkeypatch.setattr(service, "_get_json", get_json)
    service.serve = served.__setitem__
    return service


def test_nanomolar_outranks_mass_concentration(service):
    """CHEMBL415997 at 2.9 ug.mL-1 is not more potent than 800 nM."""
    service.serve("body", recorded("chembl_activity_target_chembl369.json"))

    _, stats, _ = service.get_target_compounds("CHEMBL369", activity_type="IC50")

    ranked = [c["molecule_chembl_id"] for c in stats["compounds"]]
    assert ranked[:3] == ["CHEMBL1202758", "CHEMBL1202763", "CHEMBL1202755"], (
        f"ranked on the raw number across units: {ranked}"
    )
    assert [c["best_value_nM"] for c in stats["compounds"][:3]] == [
        800.0,
        1000.0,
        8000.0,
    ]


def test_a_dose_is_not_a_potency(service):
    """CHEMBL1202758 has 800 nM and 100 mg kg-1; the dose is not its best value."""
    service.serve("body", recorded("chembl_activity_target_chembl369.json"))

    _, stats, _ = service.get_target_compounds("CHEMBL369", activity_type="IC50")

    best = next(
        c for c in stats["compounds"] if c["molecule_chembl_id"] == "CHEMBL1202758"
    )
    assert best["best_value_nM"] == 800.0
    assert best["best_units"] == "nM"


def test_records_that_cannot_be_compared_are_reported(service):
    """Mass concentration needs a molecular weight, so it is listed, not ranked."""
    service.serve("body", recorded("chembl_activity_target_chembl369.json"))

    _, stats, _ = service.get_target_compounds("CHEMBL369", activity_type="IC50")

    assert stats["n_not_comparable"] >= 1
    assert "ug.mL-1" in stats["units_not_comparable"]
    assert "CHEMBL415997" not in [c["molecule_chembl_id"] for c in stats["compounds"]]


def test_a_censored_record_is_a_bound_not_a_best_value(service):
    """'> 20000 nM' means weaker than 20000, so it ranks nothing."""
    service.serve("body", recorded("chembl_activity_target_chembl369.json"))

    _, stats, _ = service.get_target_compounds("CHEMBL369", activity_type="IC50")

    assert stats["n_censored"] == 3
    ranked = [c["molecule_chembl_id"] for c in stats["compounds"]]
    assert "CHEMBL290133" not in ranked
    assert "CHEMBL56418" not in ranked


def test_the_best_ic50_of_a_drug_is_in_the_unit_it_claims(service):
    """Methotrexate's lowest IC50 number is 0.00005 ug.mL-1, which is not nM."""
    service.serve("body", recorded("chembl_activity_methotrexate.json"))

    _, stats, _ = service.get_bioactivity("CHEMBL34259")

    summary = stats["potency_summary"]["IC50"]
    assert summary["best_value_nM"] is None, (
        "every IC50 record for this compound is in mass concentration or "
        "censored, so there is no nanomolar best value to report"
    )
    assert summary["n_censored"] == 1
    assert "ug.mL-1" in summary["units_not_comparable"]


@pytest.mark.parametrize(
    "value,relation", [("nan", "="), ("inf", "="), ("-1", "="), ("5", ""), ("5", "~")]
)
def test_invalid_or_uncertain_measurement_is_not_ranked(value, relation):
    reading = activity_in_nanomolar(
        {"standard_value": value, "standard_units": "nM", "standard_relation": relation}
    )
    assert not reading["comparable"]


def test_target_compound_ir_replays_the_converted_ranking(monkeypatch):
    from types import SimpleNamespace

    import httpx
    from lobster.testing.provenance_replay import replay_ir

    body = recorded("chembl_activity_target_chembl369.json")
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *args, **kwargs: SimpleNamespace(
            json=lambda: body, raise_for_status=lambda: None
        ),
    )
    monkeypatch.setattr(
        ChEMBLService, "_get_json", lambda *args, **kwargs: (body, None)
    )
    _, stats, ir = ChEMBLService().get_target_compounds("CHEMBL369")
    scope = replay_ir(ir)
    assert scope["stats"]["compounds"] == stats["compounds"]


def test_a_micromolar_measurement_is_converted():
    reading = activity_in_nanomolar(
        {"standard_value": "2", "standard_units": "uM", "standard_relation": "="}
    )
    assert reading["comparable"]
    assert reading["value_nM"] == 2000


def test_a_nanomolar_only_compound_still_summarises(service):
    """The ID50 records are all nM, so they do rank."""
    service.serve("body", recorded("chembl_activity_methotrexate.json"))

    _, stats, _ = service.get_bioactivity("CHEMBL34259")

    summary = stats["potency_summary"]["ID50"]
    assert summary["best_value_nM"] == 2.7
    assert summary["n_comparable"] == 3
