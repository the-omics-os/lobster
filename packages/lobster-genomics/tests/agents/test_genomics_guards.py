"""Genomics guards refuse with the four parts and store nothing; warnings are reply lines."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

pytest.importorskip("sgkit")

from lobster.agents.genomics.genomics_expert import genomics_expert  # noqa: E402
from lobster.agents.genomics.variant_analysis_expert import (  # noqa: E402
    variant_analysis_expert as va_variant_analysis_expert,
)
from lobster.core.runtime.data_manager import DataManagerV2  # noqa: E402
from lobster.testing.provenance_replay import factory_tools  # noqa: E402

REFUSED = "Tool error (refused): "


def cohort(n=200, m=40, seed=11):
    rng = np.random.default_rng(seed)
    g = rng.binomial(2, 0.3, size=(n, m)).astype(float)
    adata = AnnData(X=g.copy())
    adata.obs_names = [f"s{i}" for i in range(n)]
    adata.var = pd.DataFrame(
        {"CHROM": ["22"] * m, "POS": 1000 * (np.arange(m) + 1)},
        index=[f"v{j}" for j in range(m)],
    )
    adata.obs["age"] = rng.normal(50, 10, n)
    adata.obs["height"] = 170 + 3 * g[:, 0] + rng.normal(0, 3, n)
    adata.obs["plink_pheno"] = np.where(g[:, 0] > 0, 2.0, 1.0)
    adata.obs["case"] = (g[:, 0] > 0).astype(float)
    adata.obs["rare_case"] = 0.0
    adata.obs.iloc[:5, adata.obs.columns.get_loc("rare_case")] = 1.0
    adata.obs["empty"] = np.nan
    adata.layers["GT"] = g
    return adata


@pytest.fixture
def tools(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("g", cohort())
    return dm, factory_tools(
        genomics_expert, "lobster.agents.genomics.genomics_expert", dm
    )


def refused(dm, reply, *parts):
    assert reply.startswith(REFUSED), reply
    for label in ("Why: ", "Next step: "):
        assert label in reply
    for part in parts:
        assert part in reply
    assert "g_gwas" not in dm.list_modalities()


def gwas(tools, **kwargs):
    dm, t = tools
    return t["run_gwas"].invoke({"modality_name": "g", **kwargs})


def test_gd01_plink_codes_refused_then_recoded(tools):
    dm, _ = tools
    reply = gwas(tools, phenotype="plink_pheno", model="logistic")
    refused(
        dm,
        reply,
        "PLINK codes",
        'phenotype_coding="plink"',
        "Valid values: plink, numeric",
    )
    reply = gwas(
        tools, phenotype="plink_pheno", model="logistic", phenotype_coding="plink"
    )
    assert "GWAS completed" in reply
    out = dm.get_modality("g_gwas")
    # v0 defines the trait: complete separation, no estimate
    assert np.isnan(out.var.loc["v0", "gwas_or"])
    assert out.var["gwas_or"].iloc[1:].notna().all()


def test_gd02_logistic_needs_binary(tools):
    dm, _ = tools
    reply = gwas(tools, phenotype="height", model="logistic")
    refused(dm, reply, 'model="logistic"', "Valid values: linear, logistic")


def test_gd03_no_complete_sample(tools):
    dm, _ = tools
    reply = gwas(tools, phenotype="height", covariates="empty")
    refused(dm, reply, "no sample has a value")


def test_gd03_unknown_column(tools):
    dm, _ = tools
    reply = gwas(tools, phenotype="weight")
    refused(dm, reply, "['weight']", "Valid values:")


def test_gd03_dropped_samples_reported(tools):
    dm, _ = tools
    dm.get_modality("g").obs.iloc[:7, 1] = np.nan  # height of s0..s6
    reply = gwas(tools, phenotype="height")
    assert "Samples used: 193 (7 left out" in reply
    assert dm.get_modality("g_gwas").var["gwas_n"].max() == 193


def test_gd04_imbalance_warning(tools):
    reply = gwas(tools, phenotype="rare_case", model="logistic")
    assert "case fraction 2.5%" in reply
    assert "regenie, SAIGE" in reply


def test_gd05_truncated_input_warning(tools):
    dm, _ = tools
    dm.get_modality("g").uns["truncated"] = True
    reply = gwas(tools, phenotype="height")
    assert "Do not call these results genome-wide" in reply


def test_pca_refuses_uncalled_genotypes_with_next_step(tools):
    """PCA refuses a modality with an uncalled genotype: no new modality, the source
    unchanged, and the reply names the next step. A fully called modality still runs."""
    dm, t = tools
    partial = dm.get_modality("g").copy()
    partial.X[0, 0] = -1
    partial.layers["GT"][0, 0] = -1
    dm.store_modality("gm", partial)
    before = np.array(dm.get_modality("gm").layers["GT"], copy=True)

    reply = t["calculate_pca"].invoke({"modality_name": "gm"})
    assert reply.startswith(REFUSED), reply
    assert "'gm' has 1 uncalled genotypes in 1 variants" in reply, reply
    assert "Why: " in reply and "Next step: " in reply
    assert "fully called modality" in reply and "can remove most of them" in reply
    assert "gm_pca" not in dm.list_modalities()
    np.testing.assert_array_equal(dm.get_modality("gm").layers["GT"], before)

    ok = t["calculate_pca"].invoke({"modality_name": "g"})
    assert "PCA completed: 'g_pca'" in ok, ok
    assert "g_pca" in dm.list_modalities()


def test_gd06_multiallelic_split_reported(tmp_path):
    """GD-06: the load reply says how many multiallelic sites became biallelic rows."""
    vcf = tmp_path / "multi.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh38\n"
        "##contig=<ID=22,length=50818468>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n"
        "22\t16050001\trs1\tA\tC,T\t60\tPASS\t.\tGT\t0/1\t2/2\n"
        "22\t16050002\trs2\tC\tG\t60\tPASS\t.\tGT\t0/0\t0/1\n"
    )
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    t = factory_tools(genomics_expert, "lobster.agents.genomics.genomics_expert", dm)
    reply = t["load_vcf"].invoke({"file_path": str(vcf), "modality_name": "m"})
    assert "1 multiallelic sites split into 2 biallelic rows" in reply, reply


def test_unknown_modality_refused(tools):
    dm, t = tools
    reply = t["run_gwas"].invoke({"modality_name": "nope", "phenotype": "height"})
    assert reply.startswith(REFUSED)
    assert "Valid values: g" in reply


# ===== variant_analysis_expert: GD-08..GD-13 on recorded Ensembl replies =====

import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

from lobster.services.analysis import variant_annotation_service as vas  # noqa: E402

RECORDED = Path(__file__).resolve().parents[1] / "fixtures" / "recorded"
VEP_STATUS, VEP_BODY = 200, (RECORDED / "vep_region_rs1042522_mane.json").read_text()


def vep_reply(status=VEP_STATUS, body=VEP_BODY):
    return SimpleNamespace(status_code=status, json=lambda: json.loads(body))


def variant_adata(n=3, build="GRCh38"):
    adata = AnnData(X=np.zeros((3, n), dtype=float))
    adata.var = pd.DataFrame(
        {"CHROM": ["17"] * n, "POS": 7676154 + np.arange(n), "REF": "G", "ALT": "C"},
        index=[f"v{i}" for i in range(n)],
    )
    if build:
        adata.uns["genome_build"] = build
    return adata


@pytest.fixture
def vtools(tmp_path):
    dm = DataManagerV2(workspace_path=tmp_path / "ws")
    dm.store_modality("v", variant_adata())
    return dm, factory_tools(
        va_variant_analysis_expert,
        "lobster.agents.genomics.variant_analysis_expert",
        dm,
    )


def vrefused(dm, reply, *parts):
    assert reply.startswith(REFUSED), reply
    for label in ("Why: ", "Next step: "):
        assert label in reply
    for part in parts:
        assert part in reply
    assert [m for m in dm.list_modalities() if m.endswith("_consequences")] == []


def test_gd08_build_mismatch_refused(vtools):
    dm, t = vtools
    dm.store_modality("v37", variant_adata(build="GRCh37"))
    reply = t["predict_consequences"].invoke(
        {"modality_name": "v37", "genome_build": "GRCh38"}
    )
    vrefused(
        dm,
        reply,
        "GRCh37",
        "positions differ between builds",
        "Valid values: GRCh37, GRCh38",
    )


def test_gd08_no_build_stated_refused(vtools):
    dm, t = vtools
    dm.store_modality("v0", variant_adata(build=None))
    with patch.object(vas.requests, "get") as get:
        reply = t["predict_consequences"].invoke({"modality_name": "v0"})
    assert get.call_count == 0
    vrefused(dm, reply, "states no genome build", "Valid values: GRCh37, GRCh38")
    with (
        patch.object(vas.requests, "get", return_value=vep_reply()),
        patch.object(vas.time, "sleep"),
    ):
        t["predict_consequences"].invoke(
            {"modality_name": "v0", "genome_build": "GRCh38"}
        )
    assert "v0_consequences" in dm.list_modalities()


def test_gd08_build_from_file_used(vtools):
    dm, t = vtools
    dm.store_modality("v37", variant_adata(build="GRCh37"))
    with (
        patch.object(vas.requests, "get", return_value=vep_reply()) as get,
        patch.object(vas.time, "sleep"),
    ):
        reply = t["predict_consequences"].invoke({"modality_name": "v37"})
    assert "grch37.rest.ensembl.org" in get.call_args.args[0]
    assert "Genome build: hg19" in reply


def test_gd09_unknown_population_refused(vtools):
    dm, t = vtools
    reply = t["predict_consequences"].invoke(
        {"modality_name": "v", "population": "martians"}
    )
    vrefused(
        dm,
        reply,
        "martians",
        "gnomade_<pop>, gnomadg_<pop>",
        "Valid values: afr, amr, eas, eur, sas, gnomade_<pop>, gnomadg_<pop>",
    )


def test_gd10_all_failed_refused(vtools):
    dm, t = vtools
    with (
        patch.object(vas.requests, "get", return_value=vep_reply(503, "[]")),
        patch.object(vas.time, "sleep"),
    ):
        reply = t["predict_consequences"].invoke({"modality_name": "v"})
    vrefused(dm, reply, "0 of 3", "http_503", "Retry later")


def test_gd10_partial_failures_counted(vtools):
    dm, t = vtools
    calls = iter([vep_reply(), vep_reply(503, "[]"), vep_reply()])
    with (
        patch.object(vas.requests, "get", side_effect=lambda *a, **k: next(calls)),
        patch.object(vas.time, "sleep"),
    ):
        reply = t["predict_consequences"].invoke({"modality_name": "v"})
    assert "Variants annotated: 2 (66.7%)" in reply
    assert "Lookup failures: http_503: 1" in reply
    assert (
        dm.get_modality("v_consequences").var.loc["v1", "annotation_status"]
        == "http_503"
    )


def test_gd11_genebe_refused(vtools):
    dm, t = vtools
    reply = t["predict_consequences"].invoke(
        {"modality_name": "v", "annotation_source": "genebe"}
    )
    vrefused(dm, reply, "genebe", "Valid values: ensembl_vep")


def test_gd12_large_annotation_warns(vtools):
    dm, t = vtools
    dm.store_modality("big", variant_adata(n=1001))
    with (
        patch.object(vas.requests, "get", return_value=vep_reply()),
        patch.object(vas.time, "sleep"),
    ):
        reply = t["predict_consequences"].invoke({"modality_name": "big"})
    assert "1,001 variants were annotated one request each (above 1,000)" in reply
    assert "clump_results" in reply


def test_gd13_research_note_on_prioritize_and_lookup(vtools):
    dm, t = vtools
    with (
        patch.object(vas.requests, "get", return_value=vep_reply()),
        patch.object(vas.time, "sleep"),
    ):
        t["predict_consequences"].invoke({"modality_name": "v"})
    reply = t["prioritize_variants"].invoke({"modality_name": "v_consequences"})
    assert "Research prioritization, not a diagnosis or an ACMG class." in reply

    entry = json.loads(VEP_BODY)[0]
    with patch(
        "lobster.services.data_access.ensembl_service.EnsemblService.get_variant_consequences",
        return_value=[entry],
    ):
        reply = t["lookup_variant"].invoke(
            {"notation": "17:7676154-7676154:1/C", "notation_type": "region"}
        )
    assert "## Comprehensive Variant Report" in reply
    assert "Research prioritization, not a diagnosis or an ACMG class." in reply
    with patch(
        "lobster.services.data_access.ensembl_service.EnsemblService.get_variant_consequences",
        return_value=[],
    ):
        reply = t["lookup_variant"].invoke({"notation": "rs0"})
    assert reply.startswith(REFUSED)
    assert "Valid values: id, hgvs, region" in reply


def test_lookup_variant_without_clinvar_still_replies(vtools):
    """A variant with no ClinVar significance gets the same report, not an empty reply."""
    dm, t = vtools
    entry = json.loads(VEP_BODY)[0]
    for cv in entry.get("colocated_variants", []):
        cv.pop("clin_sig", None)
    with patch(
        "lobster.services.data_access.ensembl_service.EnsemblService.get_variant_consequences",
        return_value=[entry],
    ):
        reply = t["lookup_variant"].invoke(
            {"notation": "17:7676154-7676154:1/C", "notation_type": "region"}
        )
    assert isinstance(reply, str) and "## Comprehensive Variant Report" in reply
    assert "Clinical Significance" not in reply
    assert "Research prioritization, not a diagnosis or an ACMG class." in reply


def test_r2_r3_query_tools_removed_and_source_named(vtools):
    """G-20: no query tool re-annotates in silence; the reply names the source."""
    dm, t = vtools
    assert not {"query_population_frequencies", "query_clinical_databases"} & set(t)
    with (
        patch.object(vas.requests, "get", return_value=vep_reply()) as get,
        patch.object(vas.time, "sleep"),
    ):
        reply = t["predict_consequences"].invoke({"modality_name": "v"})
    assert get.call_count == 3
    assert "Annotation source: ensembl_vep (Ensembl VEP REST)" in reply
    var = dm.get_modality("v_consequences").var
    assert var.loc["v0", "gnomad_af"] == pytest.approx(0.6268)
    assert var.loc["v0", "af_source"] == "gnomadg"
    assert "ClinVar Classes:" in reply and "conflicting" in reply


def test_g11_lookup_variant_logs_nothing(tmp_path):
    from lobster.testing.provenance_replay import RecordingDataManager

    dm = RecordingDataManager(workspace_path=tmp_path)
    tools = factory_tools(
        va_variant_analysis_expert,
        "lobster.agents.genomics.variant_analysis_expert",
        dm,
    )
    with patch(
        "lobster.services.data_access.ensembl_service.EnsemblService.get_variant_consequences",
        return_value=[json.loads(VEP_BODY)[0]],
    ):
        tools["lookup_variant"].invoke({"notation": "rs1042522"})
    assert dm.calls == []
