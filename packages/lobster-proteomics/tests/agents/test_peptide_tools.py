"""Peptide expert tools called as graph tool calls on a real DataManagerV2.

Covers the lane P defects of the peptide tools: refusals instead of silent
fallbacks or no-ops (P-06, P-30, P-31, P-32, P-34, section E), provenance that
says what ran (P-10, P-11, P-15) and replies that call a heuristic a heuristic
(P-16).
"""

import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.core.tool_contract.protocol import REFUSED_PREFIX
from lobster.services.peptidomics.peptide_property_service import (
    PeptidePropertyService,
)

SEQS = {
    "magainin2": "GIGKFLHSAKKFGKAFVGEIMNS",
    "melittin": "GIGAVLKVLTTGLPALISWIKRKRQQ",
    "tat": "GRKKRRQRRRPPQ",
    "polyE": "EEEEEEEEEEEE",
}


def _store(dm):
    obs = pd.DataFrame({"sequence": list(SEQS.values())}, index=list(SEQS))
    obs["length"] = obs["sequence"].str.len()
    dm.store_modality("pep", ad.AnnData(X=np.zeros((len(SEQS), 0)), obs=obs))
    names = ["a", "b", "c"]
    dm.store_modality(
        "noseq",
        ad.AnnData(X=np.zeros((3, 0)), obs=pd.DataFrame({"name": names}, index=names)),
    )


def _activities(dm, tool_name):
    return [a for a in dm.provenance.activities if a.get("type") == tool_name]


def _refused(text, status):
    assert status == "error", text
    assert text.startswith(REFUSED_PREFIX), text


@pytest.mark.parametrize(
    "tool_name", ["calculate_peptide_properties", "predict_peptide_activity"]
)
def test_properties_refuse_without_peptides_library(agent_tools, monkeypatch, tool_name):
    """P-06 / G-11: without the peptides library the tools refuse and name it."""
    dm, call = agent_tools("peptide", _store)
    monkeypatch.setitem(sys.modules, "peptides", None)
    text, status = call(tool_name, modality_name="pep")
    _refused(text, status)
    assert "peptides" in text
    assert [m for m in dm.list_modalities() if m.startswith("pep_")] == []


def test_properties_ir_matches_method(monkeypatch):
    """P-11: the IR names the library that computed the values."""
    source = ad.AnnData(obs=pd.DataFrame({"sequence": list(SEQS.values())}))
    _, stats, ir = PeptidePropertyService().calculate_properties(source)
    assert (stats["method"], ir.library) == ("peptides_pypi", "peptides")
    monkeypatch.setitem(sys.modules, "peptides", None)
    _, stats, ir = PeptidePropertyService().calculate_properties(source)
    assert stats["method"] == "builtin"
    assert ir.library != "peptides"


def test_export_report_logs_ir(agent_tools):
    """P-10: both report formats leave an AnalysisStep that redoes the export."""
    dm, call = agent_tools("peptide", _store)
    for fmt in ("markdown", "csv"):
        text, status = call("export_peptide_report", modality_name="pep", output_format=fmt)
        assert status == "success", text
    acts = _activities(dm, "export_peptide_report")
    assert len(acts) == 2
    assert all(a.get("ir") for a in acts), acts


def test_export_refuses_unknown_format(agent_tools):
    """P-32: a pdf request is refused, not answered with markdown."""
    dm, call = agent_tools("peptide", _store)
    text, status = call("export_peptide_report", modality_name="pep", output_format="pdf")
    _refused(text, status)
    assert "output_format" in text
    assert "# Peptide Analysis Report" not in text


def test_digest_logs_every_parameter(agent_tools):
    """P-15: the logged parameters are the ones the digestion used.

    The default missed_cleavages stays 0 (D-05 waits for review); the log and
    the reply now show it.
    """
    dm, call = agent_tools("peptide", _store)
    text, status = call(
        "simulate_enzymatic_digestion", modality_name="pep", min_length=5, max_length=40
    )
    assert status == "success", text
    params = _activities(dm, "simulate_enzymatic_digestion")[-1]["parameters"]
    logged = {k: str(params.get(k)) for k in ("enzyme", "missed_cleavages", "min_length", "max_length")}
    assert logged == {
        "enzyme": "trypsin",
        "missed_cleavages": "0",
        "min_length": "5",
        "max_length": "40",
    }
    assert "missed_cleavages=0" in text


def test_activity_reply_says_heuristic_ranking(agent_tools):
    """P-16: the reply says the score is a heuristic ranking and names the 0.5 cut."""
    dm, call = agent_tools("peptide", _store)
    text, status = call("predict_peptide_activity", modality_name="pep")
    assert status == "success", text
    assert "heuristic ranking" in text
    assert "score > 0.5" in text


def test_filter_refuses_unusable_criterion(agent_tools):
    """P-30: a bound with no column to apply to refuses and names the column."""
    dm, call = agent_tools("peptide", _store)
    text, status = call("filter_peptides", modality_name="noseq", min_length=5)
    _refused(text, status)
    assert "length" in text
    assert "noseq_filtered" not in dm.list_modalities()


def test_filter_refuses_unknown_activity_column(agent_tools):
    """P-30: an activity bound on a missing column is not skipped silently."""
    dm, call = agent_tools("peptide", _store)
    text, status = call(
        "filter_peptides",
        modality_name="pep",
        min_activity_score=0.4,
        activity_column="peptide_antimicrobial_score",
    )
    _refused(text, status)
    assert "peptide_antimicrobial_score" in text


def test_filter_applies_and_counts(agent_tools):
    dm, call = agent_tools("peptide", _store)
    text, status = call("filter_peptides", modality_name="pep", min_length=14)
    assert status == "success", text
    out = dm.get_modality("pep_filtered")
    assert sorted(out.obs_names) == ["magainin2", "melittin"]
    assert "before=4" in text and "after=2" in text


def test_import_with_no_peptides_refuses(agent_tools):
    """P-31: a file with no valid sequence is refused, not stored empty."""

    def setup(dm):
        (dm.workspace_path / "notes.txt").write_text("meeting at 10\nbring the samples\n")

    dm, call = agent_tools("peptide", setup)
    text, status = call("import_peptide_sequences", file_path="notes.txt", modality_name="junk")
    _refused(text, status)
    assert "junk" not in dm.list_modalities()


def test_import_flags_protein_length_sequences(agent_tools):
    """P-31: sequences longer than 50 residues are named as proteins in the reply."""
    fragment = "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVK"

    def setup(dm):
        (dm.workspace_path / "prot.fa").write_text(f">alb\n{fragment}\n>mag\n{SEQS['magainin2']}\n")

    dm, call = agent_tools("peptide", setup)
    text, status = call("import_peptide_sequences", file_path="prot.fa", modality_name="lib")
    assert status == "success", text
    assert "longer_than_50=1" in text
    assert "alb" in text


AMP_FASTA = (
    ">LL-37 human cathelicidin\nLLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES\n"
    ">Magainin 2 frog\nGIGKFLHSAKKFGKAFVGEIMNS\n"
    ">Magainin 1 frog\nGIGKWLHSAKKFGKAFVGEIMNS\n"
    ">sp|P0C8A2|IND_BOVIN Indolicidin\nILPWKWPWWPWRR\n"
)


def test_import_keeps_fasta_headers(agent_tools):
    """Two headers that share a first word stay two peptides, and every full
    header is kept in obs."""

    def setup(dm):
        (dm.workspace_path / "amps.fa").write_text(AMP_FASTA)

    dm, call = agent_tools("peptide", setup)
    text, status = call(
        "import_peptide_sequences", file_path="amps.fa", modality_name="amps"
    )
    assert status == "success", text
    adata = dm.get_modality("amps")
    assert adata.obs_names.is_unique
    assert "Magainin 1 frog" in adata.obs_names and "Magainin 2 frog" in adata.obs_names
    assert adata.obs.loc["Magainin 1 frog", "sequence"] == "GIGKWLHSAKKFGKAFVGEIMNS"
    assert adata.obs["header"].tolist() == [
        "LL-37 human cathelicidin",
        "Magainin 2 frog",
        "Magainin 1 frog",
        "sp|P0C8A2|IND_BOVIN Indolicidin",
    ]
    assert "full FASTA headers" in text


def test_import_unique_first_words_keep_short_names(agent_tools):
    """When the first words differ they stay the names, as before."""

    def setup(dm):
        (dm.workspace_path / "two.fa").write_text(
            f">mag Magainin 2\n{SEQS['magainin2']}\n>tat HIV TAT\n{SEQS['tat']}\n"
        )

    dm, call = agent_tools("peptide", setup)
    text, status = call(
        "import_peptide_sequences", file_path="two.fa", modality_name="two"
    )
    assert status == "success", text
    adata = dm.get_modality("two")
    assert adata.obs_names.tolist() == ["mag", "tat"]
    assert adata.obs["header"].tolist() == ["mag Magainin 2", "tat HIV TAT"]


def test_import_names_repeated_fasta_headers(agent_tools):
    """Identical headers import as duplicate labels (later tools resolve them by
    position), and the reply names them."""

    def setup(dm):
        (dm.workspace_path / "dup.fa").write_text(
            f">pep 1\n{SEQS['magainin2']}\n>pep 1\n{SEQS['tat']}\n"
        )

    dm, call = agent_tools("peptide", setup)
    text, status = call(
        "import_peptide_sequences", file_path="dup.fa", modality_name="dup"
    )
    assert status == "success", text
    assert "repeated_headers=1" in text and "pep 1" in text
    assert dm.get_modality("dup").obs["header"].tolist() == ["pep 1", "pep 1"]


def test_import_refuses_existing_name(agent_tools):
    """P-34: importing onto a loaded modality name refuses and leaves it as it was."""

    def setup(dm):
        _store(dm)
        (dm.workspace_path / "lib.fa").write_text(f">x\n{SEQS['tat']}\n")

    dm, call = agent_tools("peptide", setup)
    text, status = call("import_peptide_sequences", file_path="lib.fa", modality_name="pep")
    _refused(text, status)
    assert dm.get_modality("pep").n_obs == len(SEQS)


@pytest.mark.parametrize(
    "tool_name, args, valid",
    [
        ("predict_peptide_activity", {"activity_type": "antiviral"}, "cell_penetrating"),
        ("simulate_enzymatic_digestion", {"enzyme": "papain"}, "chymotrypsin"),
        ("generate_peptide_variants", {"variant_type": "shuffle"}, "alanine_scan"),
        ("annotate_peptide_activity", {"database": "uniprot"}, "peptipedia"),
    ],
)
def test_unknown_option_refuses_with_valid_values(agent_tools, tool_name, args, valid):
    """Section E: an unknown option is a refusal that lists the valid values."""
    dm, call = agent_tools("peptide", _store)
    text, status = call(tool_name, modality_name="pep", **args)
    _refused(text, status)
    assert valid in text


@pytest.mark.parametrize(
    "tool_name",
    [
        "calculate_peptide_properties",
        "predict_peptide_activity",
        "simulate_enzymatic_digestion",
        "annotate_peptide_activity",
    ],
)
def test_missing_sequence_column_refuses(agent_tools, tool_name):
    """Section E: a modality without sequences is refused by name."""
    dm, call = agent_tools("peptide", _store)
    text, status = call(tool_name, modality_name="noseq")
    _refused(text, status)
    assert "sequence" in text


def test_annotation_fails_when_every_lookup_fails(agent_tools, monkeypatch):
    """Section E: a database that cannot be reached is a failure, not 'annotated=0'."""
    from lobster.tools.providers import dbaasp_provider

    def unreachable(self, *args, **kwargs):
        raise ConnectionError("DBAASP unreachable")

    monkeypatch.setattr(dbaasp_provider.DBAASPProvider, "search_sequences", unreachable)
    dm, call = agent_tools("peptide", _store)
    text, status = call("annotate_peptide_activity", modality_name="pep")
    assert status == "error", text
    assert "lookups in dbaasp failed" in text
    assert "pep_annotated" not in dm.list_modalities()
