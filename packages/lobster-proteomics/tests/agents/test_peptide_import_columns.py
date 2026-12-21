"""import_peptide_sequences reads sequences only from a column that holds them.

A table reads its sequences from a column named for them, or from its only column.
A table with several columns and none named for sequences is refused: reading its
first column would turn protein ids such as Q5TF21 into the peptide QTF. Marks
inside a sequence are dropped as before.
"""

from lobster.core.tool_contract.protocol import REFUSED_PREFIX


def _import(agent_tools, file_name, text):
    """Import ``text`` as ``file_name``; the modality is named after the file."""
    name = file_name.split(".")[0]

    def setup(dm):
        (dm.workspace_path / file_name).write_text(text)

    dm, call = agent_tools("peptide", setup)
    reply, status = call(
        "import_peptide_sequences", file_path=file_name, modality_name=name
    )
    return dm, reply, status


def test_only_a_named_or_single_column_is_read_as_sequences(agent_tools):
    dm, reply, status = _import(
        agent_tools,
        "proteins.csv",
        "protein_id,intensity\nQ5TF21,1.5\nP04637,2.0\nO15350,0.7\n",
    )
    assert status == "error", reply
    assert reply.startswith(REFUSED_PREFIX), reply
    assert "protein_id" in reply and "intensity" in reply
    assert "peptide_sequence" in reply
    assert "proteins" not in dm.list_modalities()

    dm, reply, status = _import(
        agent_tools, "one.csv", "x\nGIGKFLHSAKKF\nILPWKWPWWPWRR\n"
    )
    assert status == "success", reply
    assert list(dm.get_modality("one").obs["sequence"]) == [
        "GIGKFLHSAKKF",
        "ILPWKWPWWPWRR",
    ]

    dm, reply, status = _import(
        agent_tools,
        "marked.csv",
        "name,sequence\nm1,PEPT[+80]IDE\nm2,gigk-flh\n",
    )
    assert status == "success", reply
    assert list(dm.get_modality("marked").obs["sequence"]) == ["PEPTIDE", "GIGKFLH"]
