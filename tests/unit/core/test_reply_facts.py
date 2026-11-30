"""A reply's catalog records and saved-file paths are checked against what tools reported.

Asked to load a file and save it under a new name, Lobster saved and recorded it,
and the save's reply ended with the catalog's own line. The final reply replaced
that line with a catalog record that does not exist
(``Transform(id='ywHYMrjdP7GQ0000', ...)``). The check collects what this
session's tools reported; a reply that names a record or a saved path no tool
reported ends with a correction that names the reported ones.
"""

from lobster.core.governance.reply_facts import ReplyFacts

SAVED = (
    "## Saved Modality: pbmc_hv\n\n"
    "**File**: {root}/.lobster_workspace/data/pbmc_hv.h5ad\n"
    "**Shape**: 4232 obs × 30000 vars\n"
    "**Catalog**: recorded as `.lobster_workspace/data/pbmc_hv.h5ad`, version 1.\n"
)
HANDOFF = (
    "I loaded the file and saved it to data/pbmc_hv.h5ad.\n\n"
    "Saved modality 'pbmc_hv' to .lobster_workspace/data/pbmc_hv.h5ad, as asked. "
    "**Catalog**: recorded as `.lobster_workspace/data/pbmc_hv.h5ad`, version 1."
)
INVENTED = (
    "Successfully loaded and saved!\n"
    "**Catalog registration**: `Transform(id='ywHYMrjdP7GQ0000', name='Load data', "
    "type='notebook', created_by_id='CU2N1G2G')`"
)


CATALOG = "**Catalog**: recorded as `.lobster_workspace/data/pbmc_hv.h5ad`, version 1."


def _facts(tmp_path, *outputs, user="Load data/pbmc.h5ad and save it as pbmc_hv."):
    facts = ReplyFacts(tmp_path)
    facts.start_turn(user)
    for name, text in outputs:
        facts.add_tool_output(name, text.format(root=tmp_path))
        if name == "save_modality":
            # the save behind the tool's reply reports itself, as the service does
            facts.add_save(".lobster_workspace/data/pbmc_hv.h5ad", CATALOG)
    return facts


def test_an_invented_catalog_record_is_corrected(tmp_path):
    note = _facts(tmp_path, ("save_modality", SAVED)).correction(INVENTED)
    assert "ywHYMrjdP7GQ0000" in note
    assert "**Catalog**: recorded as `.lobster_workspace/data/pbmc_hv.h5ad`" in note


def test_a_record_a_tool_reported_is_not_corrected(tmp_path):
    facts = _facts(
        tmp_path,
        ("lamin_search", "VZANlUih4mt9AdyH0000  .lobster_workspace/data/x.h5ad v1"),
    )
    assert facts.correction("The artifact is `VZANlUih4mt9AdyH0000`.") == ""


def test_a_record_the_user_named_is_not_corrected(tmp_path):
    facts = _facts(tmp_path, user="Load artifact VZANlUih4mt9AdyH0000.")
    assert facts.correction("Loaded `VZANlUih4mt9AdyH0000`.") == ""


def test_a_record_from_an_earlier_turn_is_not_corrected(tmp_path):
    facts = _facts(tmp_path, ("lamin_search", "VZANlUih4mt9AdyH0000"))
    facts.start_turn("And its size?")
    assert facts.correction("`VZANlUih4mt9AdyH0000` is 64 MB.") == ""


def test_a_shortened_saved_path_is_corrected(tmp_path):
    note = _facts(tmp_path, ("save_modality", SAVED)).correction(
        "**Saved to**: `data/pbmc_hv.h5ad`"
    )
    assert "`.lobster_workspace/data/pbmc_hv.h5ad`" in note
    assert "`data/pbmc_hv.h5ad`" in note


def test_the_reported_path_absolute_or_relative_is_not_corrected(tmp_path):
    facts = _facts(tmp_path, ("save_modality", SAVED))
    assert facts.correction("Saved to `.lobster_workspace/data/pbmc_hv.h5ad`.") == ""
    absolute = f"{tmp_path}/.lobster_workspace/data/pbmc_hv.h5ad"
    assert facts.correction(f"Saved to {absolute}.") == ""


def test_a_handoff_reply_is_not_a_report_but_the_save_is(tmp_path):
    # A handoff reply is the expert's own words; the save reports itself.
    facts = _facts(tmp_path, ("handoff_to_data_expert_agent", HANDOFF))
    assert facts.correction("Saved to .lobster_workspace/data/pbmc_hv.h5ad.") != ""
    facts.add_save(".lobster_workspace/data/pbmc_hv.h5ad", CATALOG)
    assert facts.correction("Saved to .lobster_workspace/data/pbmc_hv.h5ad.") == ""
    assert "`.lobster_workspace/data/pbmc_hv.h5ad`" in facts.correction(
        "Saved to data/pbmc_hv.h5ad."
    )
    assert "**Catalog**: recorded as" in facts.correction(INVENTED)


def test_the_catalog_lines_are_this_turns(tmp_path):
    facts = _facts(tmp_path, ("save_modality", SAVED))
    facts.start_turn("Thanks. Anything else?")
    note = facts.correction(INVENTED)
    assert "ywHYMrjdP7GQ0000" in note and "**Catalog**:" not in note


def test_ordinary_replies_and_biology_ids_are_left_alone(tmp_path):
    facts = _facts(tmp_path)
    for reply in (
        "Clustering found 12 clusters; see the UMAP.",
        "MT-ND1 is ENSG00000198888; mouse mt-Nd1 is ENSMUSG00000064341.",
        "GSM8123456 and GSE350789 hold the counts.",
        "Loaded data/pbmc.h5ad as modality pbmc.",
        "Saved it as modality pbmc_hv.",
    ):
        assert facts.correction(reply) == "", reply
