"""The text protocol of a tool error reply and the exceptions that render it."""

import ast
import pickle  # nosec B403 # round-trips an object the test created
from pathlib import Path

import pytest

from lobster.core.tool_contract import protocol
from lobster.core.tool_contract.errors import (
    ToolFailure,
    ToolRefusal,
    render_tool_error,
    require_modality,
    tool_error_from,
)
from lobster.core.tool_contract.protocol import (
    FAILED,
    FAILURE_NEXT_STEP,
    REFUSED,
    ToolErrorReply,
    parse_tool_error,
    render_tool_error_text,
)

PACKAGE = Path(protocol.__file__).parent


def test_render_and_parse_round_trip():
    text = render_tool_error_text(
        REFUSED,
        "cannot cluster modality 'pbmc_x'",
        "no modality named 'pbmc_x' is loaded.",
        "Call the tool again with one of the loaded modalities.",
        ["pbmc_raw", "pbmc_filtered"],
    )
    assert text == (
        "Tool error (refused): cannot cluster modality 'pbmc_x'\n"
        "Why: no modality named 'pbmc_x' is loaded.\n"
        "Next step: Call the tool again with one of the loaded modalities.\n"
        "Valid values: pbmc_raw, pbmc_filtered"
    )
    reply = parse_tool_error(text)
    assert reply == ToolErrorReply(
        REFUSED,
        "cannot cluster modality 'pbmc_x'",
        "no modality named 'pbmc_x' is loaded.",
        "Call the tool again with one of the loaded modalities.",
        ("pbmc_raw", "pbmc_filtered"),
    )
    assert reply.render() == text


def test_prefixes_are_the_public_constants():
    assert protocol.REFUSED_PREFIX == "Tool error (refused): "
    assert protocol.FAILED_PREFIX == "Tool error (failed): "
    assert protocol.WHY_LABEL == "Why: "
    assert protocol.NEXT_STEP_LABEL == "Next step: "
    assert protocol.VALID_VALUES_LABEL == "Valid values: "
    failed = render_tool_error_text(FAILED, "x did not finish", "KeyError: 'a'", "n")
    assert failed.startswith(protocol.FAILED_PREFIX)
    assert parse_tool_error(failed).kind == FAILED


def test_fields_become_one_line_and_long_lists_are_counted():
    text = render_tool_error_text(
        REFUSED, "what\nsplit", "why  with\tspace", "next", [f"m{i}" for i in range(25)]
    )
    lines = text.split("\n")
    assert lines[0] == "Tool error (refused): what split"
    assert lines[1] == "Why: why with space"
    assert lines[3].endswith("m19, and 5 more")
    assert parse_tool_error(text).valid_values == tuple(f"m{i}" for i in range(20))


@pytest.mark.parametrize(
    "content",
    [
        "Error: modality not found",
        "Tool error (refused): x\nNext step: y",  # no Why
        "Tool error (refused): x\nWhy: y",  # no Next step
        "Tool error (refused): x\nWhy: y\nNext step: z\nTraceback (most recent call last):",
        "Tool error (refused): x\nWhy: y\nWhy: again\nNext step: z",
        "Tool error (refused): \nWhy: y\nNext step: z",
        "Tool error (maybe): x\nWhy: y\nNext step: z",
        None,
        42,
    ],
)
def test_parse_refuses_anything_but_the_one_shape(content):
    assert parse_tool_error(content) is None


def test_parse_reads_content_blocks():
    text = render_tool_error_text(REFUSED, "w", "y", "n")
    blocks = [{"type": "text", "text": text}]
    assert parse_tool_error(blocks).what == "w"


def test_render_refuses_empty_fields_and_unknown_kinds():
    with pytest.raises(ValueError, match="why"):
        render_tool_error_text(REFUSED, "w", "  ", "n")
    with pytest.raises(ValueError, match="kind"):
        render_tool_error_text("oops", "w", "y", "n")


def _imports(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module or ""


def test_protocol_module_imports_only_the_standard_library():
    import sys

    roots = {name.split(".")[0] for name in _imports(PACKAGE / "protocol.py")}
    assert roots <= set(sys.stdlib_module_names) | {"__future__"}, roots
    init = set(_imports(PACKAGE / "__init__.py"))
    assert init == {"lobster.core.tool_contract.protocol"}, init


def test_no_module_level_getattr_or_star_import_in_the_package():
    for path in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in tree.body:
            assert not (
                isinstance(node, ast.FunctionDef) and node.name == "__getattr__"
            ), path.name
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert all(a.name != "*" for a in node.names), path.name


def test_refusal_and_failure_render_the_protocol():
    refusal = ToolRefusal("w", "y", "n", valid_values=["a"])
    assert refusal.text == render_tool_error_text(REFUSED, "w", "y", "n", ["a"])
    assert render_tool_error(refusal) == refusal.text
    assert refusal.reply.refused

    failure = ToolFailure.from_exception(
        ValueError('bad value\n  File "x.py", line 3'),
        what="cluster_cells did not finish",
    )
    reply = parse_tool_error(failure.text)
    assert reply.kind == FAILED
    assert reply.why == "ValueError: bad value"
    assert reply.next_step == FAILURE_NEXT_STEP
    assert ToolFailure.from_exception(KeyError("leiden"), what="w").why == (
        "KeyError: 'leiden'"
    )

    long = ToolFailure.from_exception(ValueError("x" * 1000), what="w")
    assert len(long.why) < 330 and long.why.endswith("...")
    assert render_tool_error(RuntimeError("boom")).startswith(protocol.FAILED_PREFIX)


def test_errors_survive_pickling():
    for error in (ToolRefusal("w", "y", "n", ["a"]), ToolFailure("w", "y")):
        copy = pickle.loads(pickle.dumps(error))  # nosec B301 # round-trips an object the test created
        assert type(copy) is type(error)
        assert copy.text == error.text


class _DataManager:
    def __init__(self, names):
        self.modalities = {name: f"adata:{name}" for name in names}

    def list_modalities(self):
        return list(self.modalities)

    def get_modality(self, name):
        return self.modalities[name]


def test_require_modality_returns_or_refuses_with_the_loaded_names():
    dm = _DataManager(["b_set", "a_set"])
    assert require_modality(dm, "a_set") == "adata:a_set"
    with pytest.raises(ToolRefusal) as caught:
        require_modality(dm, "nope")
    reply = caught.value.reply
    assert reply.what == "cannot use modality 'nope'"
    assert reply.valid_values == ("a_set", "b_set")

    with pytest.raises(ToolRefusal) as caught:
        require_modality(_DataManager([]), "nope", what="cannot plot 'nope'")
    assert caught.value.what == "cannot plot 'nope'"
    assert "Load or import" in caught.value.next_step


def test_tool_error_from_maps_data_manager_refusals_by_duck_typing():
    class StoreRefused(ValueError):
        def __init__(self, name):
            super().__init__(f"modality '{name}' exists")
            self.modality_name = name
            self.loaded_names = ["x", "y"]

    mapped = tool_error_from(StoreRefused("x"), what="cannot store 'x'")
    assert isinstance(mapped, ToolRefusal)
    assert mapped.why == "modality 'x' exists"
    assert mapped.valid_values == ("x", "y")

    assert tool_error_from(ValueError("plain"), what="w") is None
    refusal = ToolRefusal("w", "y", "n")
    assert tool_error_from(refusal, what="other") is refusal


def test_tool_error_from_shows_the_data_manager_message_not_its_reason_code():
    from lobster.core.runtime.modality_errors import (
        ModalityNotFound,
        RecordedInputError,
    )

    missing = tool_error_from(
        ModalityNotFound("Modality 'x' not found", modality_name="x", loaded=["a"]),
        what="cannot use 'x'",
    )
    assert missing.why == "Modality 'x' not found"
    assert missing.valid_values == ("a",)

    loaded = tool_error_from(
        RecordedInputError(
            "data/x.h5ad is a file this session loaded", modality_name="x"
        ),
        what="cannot save 'x'",
    )
    assert loaded.why == "data/x.h5ad is a file this session loaded"
