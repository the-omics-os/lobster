"""Recorded identifier, curation and registry recipes using the real services."""

import json

import numpy as np
from .kit_cases import BRAF, FIXTURES, assert_ir, assert_reference, setup_reference

from lobster.testing.contract_kit import RecordedResponse, RecordedResponseCase

CURATION_WRITES = tuple(
    f"obs:{name}"
    for name in (
        "target_chembl_id",
        "molecule_chembl_id",
        "standard_type",
        "median_nM",
        "q25_nM",
        "q75_nM",
        "iqr_nM",
        "n",
    )
)
CURATION_ARGS = {"target_chembl_id": "CHEMBL203", "limit": 8}
REGISTRY_ARGS = {"condition": "melanoma", "intervention": "vemurafenib", "limit": 2}


def resolution_check(*, complete=False):
    def check(reply, dm):
        assert_reference(dm)
        result = json.loads(reply)
        assert result["total_count"] == 7
        assert result["has_more"] is (not complete)
        assert result["ambiguous"] is (not complete)
        assert result["ensembl_id"] == (BRAF if complete else None)
        assert result["candidates"][0] == {"ensembl_id": BRAF, "symbol": "BRAF"}
        assert len(result["candidates"]) == (7 if complete else 5)
        assert_ir(
            dm,
            "resolve_biomedical_identifier",
            {"arguments": {"gene_symbol": "BRAF", "limit": 20 if complete else 5}},
        )

    return check


def curation_check(*, synthetic=False):
    def check(reply, dm):
        name = "curated_bioactivity_CHEMBL203"
        assert_reference(dm, (name,))
        result = json.loads(reply)
        assert result["stored_as"] == name
        assert result["n_excluded"] == 0
        assert result["n_records"] == (5 if synthetic else 8)
        assert result["total_count"] == (5 if synthetic else 18381)
        assert result["has_more"] is (not synthetic)
        assert result["filters"] == {
            "target_chembl_id": "CHEMBL203",
            "standard_type": "IC50",
            "standard_units": "nM",
            "standard_relation": "=",
            "assay_type": "B",
        }
        assert "this page only" in result["coverage"]
        table = dm.get_modality(name)
        assert table.n_obs == (2 if synthetic else 8) and table.n_vars == 0
        assert set(table.obs.columns) == {
            key.removeprefix("obs:") for key in CURATION_WRITES
        }
        assert table.obs["target_chembl_id"].eq("CHEMBL203").all()
        assert table.obs["standard_type"].eq("IC50").all()
        assert table.obs["molecule_chembl_id"].is_unique
        if synthetic:
            expected = {
                "CHEMBL25": [30, 20, 40, 20, 3],
                "CHEMBL1229517": [10, 7.5, 12.5, 5, 2],
            }
            for molecule, values in expected.items():
                row = table.obs.loc[f"CHEMBL203_{molecule}"]
                np.testing.assert_allclose(
                    row[["median_nM", "q25_nM", "q75_nM", "iqr_nM", "n"]].to_numpy(
                        dtype=float
                    ),
                    values,
                )
        else:
            assert table.obs.loc["CHEMBL203_CHEMBL68920", "median_nM"] == 41
            assert table.obs.loc["CHEMBL203_CHEMBL69960", "median_nM"] == 170
            np.testing.assert_array_equal(table.obs["iqr_nM"], 0)
            np.testing.assert_array_equal(table.obs["n"], 1)
        for summary in result["summaries"]:
            stored = table.obs.loc[f"CHEMBL203_{summary['molecule_chembl_id']}"]
            for key, value in summary.items():
                assert stored[key] == value
        assert_ir(
            dm,
            "curate_target_bioactivity",
            {
                "arguments": {
                    "target_chembl_id": "CHEMBL203",
                    "activity_type": "IC50",
                    "limit": 5 if synthetic else 8,
                    "offset": 0,
                }
            },
        )

    return check


def check_registry(reply, dm):
    assert_reference(dm, ("trial_registry",))
    result = json.loads(reply)
    assert result["source"] == "ClinicalTrials.gov v2"
    assert result["n_studies"] == 2 and result["total_count"] == 92
    assert result["next_page_token"]
    expected = json.loads((FIXTURES / "kit_registry.json").read_text())
    assert result["next_page_token"] == expected["nextPageToken"]
    table = dm.get_modality(result["stored_as"])
    assert table.n_vars == 0 and table.n_obs == 2
    assert table.obs_names.tolist() == ["NCT02303951", "NCT02145910"]
    assert set(table.obs.columns) == {
        "nct_id",
        "status",
        "phases",
        "conditions",
        "interventions",
    }
    assert table.obs["status"].tolist() == ["TERMINATED", "WITHDRAWN"]
    for stored, study, protocol in zip(
        table.obs.to_dict("records"),
        result["studies"],
        expected["studies"],
        strict=True,
    ):
        protocol = protocol["protocolSection"]
        assert (
            stored["nct_id"]
            == study["nct_id"]
            == protocol["identificationModule"]["nctId"]
        )
        for key, module, field in (
            ("phases", "designModule", "phases"),
            ("conditions", "conditionsModule", "conditions"),
            ("interventions", "armsInterventionsModule", "interventions"),
        ):
            assert json.loads(stored[key]) == study[key] == protocol[module][field]
    assert_ir(
        dm, "search_trial_registry", {"arguments": {**REGISTRY_ARGS, "page_token": ""}}  # nosec B105 # test value, not a credential
    )


def evidence_recorded_cases():
    return [
        RecordedResponseCase(
            "resolve_biomedical_identifier",
            {"gene_symbol": "BRAF", "limit": 5},
            setup_reference,
            resolution_check(),
            [
                RecordedResponse(
                    r"opentargets\.org/.*/graphql",
                    FIXTURES / "evidence_opentargets_search_braf.json",
                )
            ],
        ),
        RecordedResponseCase(
            "resolve_biomedical_identifier",
            {"gene_symbol": "BRAF"},
            setup_reference,
            resolution_check(complete=True),
            [
                RecordedResponse(
                    r"opentargets\.org/.*/graphql",
                    FIXTURES / "evidence_opentargets_search_braf_complete.json",
                )
            ],
            label="complete_exact_symbol",
        ),
        RecordedResponseCase(
            "curate_target_bioactivity",
            CURATION_ARGS,
            setup_reference,
            curation_check(),
            [
                RecordedResponse(
                    r"chembl/.*/activity(?:\.json)?\?",
                    FIXTURES / "evidence_chembl203_binding_ic50_nm.json",
                )
            ],
            writes=CURATION_WRITES,
        ),
        RecordedResponseCase(
            "curate_target_bioactivity",
            {"target_chembl_id": "CHEMBL203", "limit": 5},
            setup_reference,
            curation_check(synthetic=True),
            [
                RecordedResponse(
                    r"chembl/.*/activity(?:\.json)?\?",
                    FIXTURES / "kit_binding_replicates.json",
                )
            ],
            writes=CURATION_WRITES,
            label="synthetic_binding_replicates",
        ),
        RecordedResponseCase(
            "search_trial_registry",
            REGISTRY_ARGS,
            setup_reference,
            check_registry,
            [
                RecordedResponse(
                    r"clinicaltrials\.gov/api/v2/studies",
                    FIXTURES / "kit_registry.json",
                )
            ],
        ),
    ]
