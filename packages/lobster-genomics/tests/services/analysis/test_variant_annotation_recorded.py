"""G-04..06, G-09, G-15, G-16, G-27..29, G-31, G-32 on recorded Ensembl VEP replies.

``requests.get`` never leaves the process: every call is answered from
``tests/fixtures/recorded/`` (public Ensembl REST bodies), by a status or by a
cut body.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import lobster.services.analysis.variant_annotation_service as vas

RECORDED = Path(__file__).resolve().parents[2] / "fixtures" / "recorded"


def _recorded(name):
    """The status and body of one recorded Ensembl reply (all were 200)."""
    return 200, (RECORDED / name).read_text()


def _reply(status, body):
    return SimpleNamespace(status_code=status, json=lambda: json.loads(body))


def _get_router(routes):
    """``routes``: ``(url substring, status, body)``; a 503 for any other URL."""

    def get(url, **_):
        for needle, status, body in routes:
            if needle in url:
                return _reply(status, body)
        return _reply(503, "[]")

    return get


def mini(var=None, n=4):
    """A 3-sample modality of ``n`` variants on chr17, build stated as GRCh38."""
    columns = {
        "CHROM": ["17"] * n,
        "POS": [7676154 + i for i in range(n)],
        "REF": ["G"] * n,
        "ALT": ["C"] * n,
    }
    columns.update(var or {})
    index = [f"v{i}" for i in range(n)]
    x = np.arange(3 * n, dtype=float).reshape(3, n) % 3
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame(index=["a", "b", "c"]),
        var=pd.DataFrame(columns, index=index),
    )
    adata.layers["GT"] = x.copy()
    adata.uns["genome_build"] = "GRCh38"
    return adata


TP53_STATUS, TP53_BODY = _recorded("vep_region_rs1042522_mane.json")
BRCA1_STATUS, BRCA1_BODY = _recorded("vep_id_rs80357906_mane.json")
BAD_STATUS, BAD_BODY = _recorded("vep_region_bad.json")


@pytest.fixture
def no_sleep():
    with patch.object(vas.time, "sleep"):
        yield


def test_clinvar_terms_exact():
    """G-04 / D-06: exact ClinVar terms; a conflicting or multi-term record scores no points."""
    terms = [
        "Pathogenic",
        "Conflicting classifications of pathogenicity",
        "Conflicting interpretations of pathogenicity",
        "Pathogenic/Likely pathogenic",
        "Uncertain significance",
        "Likely benign",
        "Benign",
        "uncertain_significance,benign,likely_benign,pathogenic",
        "drug_response",
    ]
    var = {
        "consequence": ["intergenic_variant"] * len(terms),
        "gnomad_af": [0.2] * len(terms),
        "clinvar_significance": terms,
    }
    out, stats, _ = vas.VariantAnnotationService().prioritize_variants(
        mini(var, n=len(terms))
    )
    score = dict(zip(terms, out.var["priority_score"]))
    assert score["Pathogenic"] == pytest.approx(0.31)
    assert score["Pathogenic/Likely pathogenic"] == pytest.approx(0.31)
    assert score["Conflicting classifications of pathogenicity"] == pytest.approx(0.01)
    assert score["Conflicting interpretations of pathogenicity"] == pytest.approx(0.01)
    assert score[
        "uncertain_significance,benign,likely_benign,pathogenic"
    ] == pytest.approx(0.01)
    assert score["Uncertain significance"] == pytest.approx(0.11)
    assert score["Likely benign"] == pytest.approx(0.01)
    assert score["Benign"] == pytest.approx(0.01)
    assert score["drug_response"] == pytest.approx(0.01)
    assert stats["clinvar_class_counts"] == {
        "pathogenic": 2,
        "conflicting": 3,
        "vus": 1,
        "benign": 2,
        "other": 1,
    }


def test_sift_polyphen_reach_score(no_sleep):
    """G-05: the parser writes VEP's prediction terms and the scorer reads them."""
    body = json.loads(TP53_BODY)
    tc = next(t for t in body[0]["transcript_consequences"] if t.get("mane_select"))
    tc["sift_prediction"], tc["sift_score"] = "deleterious", 0.0
    tc["polyphen_prediction"], tc["polyphen_score"] = "probably_damaging", 0.999
    with patch.object(vas.requests, "get", return_value=_reply(200, json.dumps(body))):
        annotated, _, _ = vas.VariantAnnotationService().annotate_variants(
            mini(n=1), use_cache=False, retry_attempts=1
        )
    assert annotated.var.loc["v0", "sift_prediction"] == "deleterious"
    assert annotated.var.loc["v0", "polyphen_prediction"] == "probably_damaging"
    scored, _, _ = vas.VariantAnnotationService().prioritize_variants(annotated)
    # missense 0.3 + rarity 0 (AF 0.63) + SIFT 0.05 + PolyPhen 0.05
    assert scored.var.loc["v0", "priority_score"] == pytest.approx(0.4)


def test_population_af_written(no_sleep):
    """G-06: a population key VEP returns is written as ``af_<population>``."""
    with patch.object(vas.requests, "get", return_value=_reply(TP53_STATUS, TP53_BODY)):
        annotated, stats, _ = vas.VariantAnnotationService().annotate_variants(
            mini(n=1), population="gnomadg_afr", use_cache=False, retry_attempts=1
        )
    assert annotated.var.loc["v0", "af_gnomadg_afr"] == pytest.approx(0.3866)
    assert stats["population"] == "gnomadg_afr"
    with pytest.raises(vas.VariantAnnotationError, match="population"):
        vas.VariantAnnotationService().annotate_variants(mini(n=1), population="XYZ")


def test_gnomad_af_is_gnomad(no_sleep):
    """G-28: gnomAD genomes feed gnomad_af; 1000 Genomes goes to af_1kg; the source is named."""
    with patch.object(vas.requests, "get", return_value=_reply(TP53_STATUS, TP53_BODY)):
        annotated, _, _ = vas.VariantAnnotationService().annotate_variants(
            mini(n=1), use_cache=False, retry_attempts=1
        )
    row = annotated.var.loc["v0"]
    assert row["gnomad_af"] == pytest.approx(0.6268)
    assert row["af_1kg"] == pytest.approx(0.5429)
    assert row["af_source"] == "gnomadg"


def test_failed_lookup_is_reported(no_sleep):
    """G-09: each variant carries its lookup status; the stats count them."""
    routes = [
        ("17:7676154", TP53_STATUS, TP53_BODY),
        ("17:7676156", BAD_STATUS, BAD_BODY),
        ("17:7676157", 200, "[]"),
    ]
    with patch.object(vas.requests, "get", side_effect=_get_router(routes)):
        annotated, stats, _ = vas.VariantAnnotationService().annotate_variants(
            mini(n=4), use_cache=False, retry_attempts=2
        )
    assert list(annotated.var["annotation_status"]) == [
        "ok",
        "http_503",
        "ok",
        "not_found",
    ]
    assert stats["status_counts"] == {"ok": 2, "http_503": 1, "not_found": 1}
    assert stats["n_variants_annotated"] == 2
    assert stats["n_variants_unannotated"] == 2


def test_all_failed_raises(no_sleep):
    """G-09: nothing annotated is an error, not an empty success."""
    with patch.object(vas.requests, "get", return_value=_reply(503, "[]")):
        with pytest.raises(vas.VariantAnnotationError, match="http_503 for 2 of 2"):
            vas.VariantAnnotationService().annotate_variants(
                mini(n=2), use_cache=False, retry_attempts=1
            )


def test_missing_af_scores_zero():
    """G-15: a missing AF adds nothing and is marked unavailable."""
    var = {
        "consequence": ["intergenic_variant", "intergenic_variant"],
        "gnomad_af": [None, 0.2],
    }
    out, stats, _ = vas.VariantAnnotationService().prioritize_variants(mini(var, n=2))
    assert list(out.var["af_available"]) == [False, True]
    assert out.var.loc["v0", "priority_score"] == pytest.approx(
        out.var.loc["v1", "priority_score"]
    )
    assert stats["n_af_missing"] == 1


def test_mane_select_chosen(no_sleep):
    """G-16: MANE Select wins over the first transcript in the list."""
    body = json.loads(BRCA1_BODY)
    entries = body[0]["transcript_consequences"]
    assert entries[0]["transcript_id"] == "ENST00000352993"
    reordered = [entries[1], entries[2], entries[0]] + entries[3:]
    nmd_first = [entries[2], entries[1], entries[0]] + entries[3:]
    for order in (reordered, nmd_first):
        body[0]["transcript_consequences"] = order
        with patch.object(
            vas.requests, "get", return_value=_reply(200, json.dumps(body))
        ):
            annotated, _, _ = vas.VariantAnnotationService().annotate_variants(
                mini(n=1), use_cache=False, retry_attempts=1
            )
        row = annotated.var.loc["v0"]
        assert row["transcript_id"] == "ENST00000357654"
        assert row["consequence"] == "frameshift_variant"
        assert row["biotype"] == "protein_coding"


def test_without_mane_or_canonical_the_most_severe_is_chosen(no_sleep):
    """No MANE Select or canonical flag: the first transcript of the highest impact wins."""
    body = json.loads(BRCA1_BODY)
    entries = body[0]["transcript_consequences"]
    for tc in entries:
        tc.pop("mane_select", None)
        tc.pop("canonical", None)
    body[0]["transcript_consequences"] = [entries[2]] + entries[:2] + entries[3:]
    with patch.object(vas.requests, "get", return_value=_reply(200, json.dumps(body))):
        annotated, stats, _ = vas.VariantAnnotationService().annotate_variants(
            mini(n=1), use_cache=False, retry_attempts=1
        )
    row = annotated.var.loc["v0"]
    assert row["transcript_id"] == "ENST00000352993", stats
    assert row["consequence"] == "frameshift_variant"


def test_mane_request_sent(no_sleep):
    with patch.object(
        vas.requests, "get", return_value=_reply(TP53_STATUS, TP53_BODY)
    ) as get:
        vas.VariantAnnotationService().annotate_variants(
            mini(n=1), use_cache=False, retry_attempts=1
        )
    url = get.call_args.args[0]
    assert "mane=1" in url and "canonical=1" in url


def test_cache_key_has_build(no_sleep):
    """G-27: a cached answer is reused only for the same build."""
    service = vas.VariantAnnotationService()
    with patch.object(
        vas.requests, "get", return_value=_reply(TP53_STATUS, TP53_BODY)
    ) as get:
        service.annotate_variants(mini(n=1), genome_build="GRCh38", retry_attempts=1)
        service.annotate_variants(mini(n=1), genome_build="GRCh38", retry_attempts=1)
        assert get.call_count == 1
        data37 = mini(n=1)
        data37.uns["genome_build"] = "GRCh37"
        service.annotate_variants(data37, genome_build="GRCh37", retry_attempts=1)
        assert get.call_count == 2
        assert "grch37.rest.ensembl.org" in get.call_args.args[0]


def test_build_from_data_or_refused(no_sleep):
    """G-17 / GD-08: the build comes from the data; a passed build must agree."""
    service = vas.VariantAnnotationService()
    with patch.object(
        vas.requests, "get", return_value=_reply(TP53_STATUS, TP53_BODY)
    ) as get:
        _, stats, _ = service.annotate_variants(mini(n=1), retry_attempts=1)
    assert stats["genome_build"] == "hg38"
    assert "rest.ensembl.org/vep" in get.call_args.args[0]

    stated = mini(n=1)
    stated.uns["genome_build"] = "GRCh37"
    with pytest.raises(vas.VariantAnnotationError, match="differ between"):
        service.annotate_variants(stated, genome_build="GRCh38")

    unstated = mini(n=1)
    del unstated.uns["genome_build"]
    with pytest.raises(vas.VariantAnnotationError, match="no genome build"):
        service.annotate_variants(unstated)
    with patch.object(vas.requests, "get", return_value=_reply(TP53_STATUS, TP53_BODY)):
        _, stats, _ = service.annotate_variants(
            unstated, genome_build="GRCh37", retry_attempts=1
        )
    assert stats["genome_build"] == "hg19"


def test_no_clinvar_counts_zero(no_sleep):
    """G-29: a body without ClinVar gives zero class counts, no error."""
    body = json.loads(BAD_BODY)
    with patch.object(vas.requests, "get", return_value=_reply(200, json.dumps(body))):
        annotated, stats, _ = vas.VariantAnnotationService().annotate_variants(
            mini(n=1), use_cache=False, retry_attempts=1
        )
    assert pd.isna(annotated.var.loc["v0", "clinvar_significance"])
    assert stats["clinvar_class_counts"] == {}
    scored, stats, _ = vas.VariantAnnotationService().prioritize_variants(annotated)
    assert stats["n_high_priority"] == 0


def test_cut_body_is_not_a_crash(no_sleep):
    """A cut body is reported as a failed lookup of that variant."""
    with patch.object(vas.requests, "get", side_effect=[_reply(200, TP53_BODY[:200])]):
        with pytest.raises(
            vas.VariantAnnotationError, match="http_200 for 1 of 1|unreadable"
        ):
            vas.VariantAnnotationService().annotate_variants(
                mini(n=1), use_cache=False, retry_attempts=1
            )


def test_split_does_not_copy_gt():
    """G-31: a collapsed multiallelic row is refused, not copied to two rows."""
    adata = mini(n=2)
    adata.var.loc["v0", "ALT"] = "C,T"
    with pytest.raises(vas.VariantAnnotationError, match="ALT 'C,T'"):
        vas.VariantAnnotationService().normalize_variants(adata)


def test_genebe_refused_and_not_imported():
    """G-32 / GD-11: one source; the genebe client is gone."""
    assert vas.VariantAnnotationService.ANNOTATION_SOURCES == ["ensembl_vep"]
    assert not hasattr(vas, "HAS_GENEBE") and not hasattr(vas, "gnb")
    with pytest.raises(vas.VariantAnnotationError, match="genebe"):
        vas.VariantAnnotationService().annotate_variants(
            mini(n=1), annotation_source="genebe"
        )
    assert not hasattr(vas.VariantAnnotationService, "query_population_frequencies")
    assert not hasattr(vas.VariantAnnotationService, "query_clinical_databases")
