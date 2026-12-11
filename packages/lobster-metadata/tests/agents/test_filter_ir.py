"""Composite metadata IR renders each child with that child's parameters."""

import ast
import sys
from pathlib import Path

import pytest

from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.services.data_access.workspace_content_service import (
    ContentType,
    MetadataContent,
    WorkspaceContentService,
)

sys.path.insert(0, str(Path(__file__).parent))
from metadata_agent_tools import agent_tools, call  # noqa: E402


@pytest.mark.parametrize("notes", ["Synthetic sample", "{{ 7 * 7 }}"])
def test_composite_filter_ir_keeps_child_parameters_and_literal_text(tmp_path, notes):
    dm = DataManagerV2(workspace_path=tmp_path)
    records = [
        {
            "run_accession": f"SRR123456{i}",
            "assay_type": "16s sequencing",
            "organism": "Homo sapiens",
            "sample_type": "fecal",
            "notes": notes,
        }
        for i in (1, 2)
    ]
    WorkspaceContentService(dm).write_content(
        MetadataContent(
            identifier="synthetic_samples",
            content_type="samples",
            data={"samples": records},
            source="contract_fixture",
            cached_at="2026-12-01T00:00:00",
        ),
        ContentType.METADATA,
    )
    with agent_tools(dm) as tools:
        text, status = call(
            tools["filter_samples_by"],
            workspace_key="synthetic_samples",
            filter_criteria="16S human fecal",
        )
    assert status == "success" and "**Filtered Samples**: 2" in text, text
    assert len(dm.provenance.activities) == 1
    ir = AnalysisStep.from_dict(dm.provenance.activities[0]["ir"])
    code = ir.render()
    ast.parse(code)
    assert "strict = True" in code
    assert "allowed_hosts = ['Human']" in code
    assert "sample_types = ['fecal']" in code
    assert notes in code
    if notes.startswith("{{"):
        assert "'notes': '{{ 7 * 7 }}'" in code


def _filter_code(tmp_path, notes):
    """The composite filter cell for two samples whose notes are ``notes``."""
    dm = DataManagerV2(workspace_path=tmp_path)
    records = [
        {
            "run_accession": f"SRR123456{i}",
            "assay_type": "16s sequencing",
            "organism": "Homo sapiens",
            "sample_type": "fecal",
            "notes": notes,
        }
        for i in (1, 2)
    ]
    WorkspaceContentService(dm).write_content(
        MetadataContent(
            identifier="synthetic_samples",
            content_type="samples",
            data={"samples": records},
            source="contract_fixture",
            cached_at="2026-12-01T00:00:00",
        ),
        ContentType.METADATA,
    )
    with agent_tools(dm) as tools:
        text, status = call(
            tools["filter_samples_by"],
            workspace_key="synthetic_samples",
            filter_criteria="16S human fecal",
        )
    assert status == "success", text
    return AnalysisStep.from_dict(dm.provenance.activities[0]["ir"]).render()


def _calls_and_imports(code):
    tree = ast.parse(code)
    calls = sorted(ast.dump(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call))
    imports = sorted(
        ast.dump(n)
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
    )
    return calls, imports


def test_hostile_text_in_a_childs_data_stays_literal_in_the_composite_cell(tmp_path):
    hostile = "x'\");\n__import__('os').getcwd()#){{ 7 * 191 }}{% if 1 %}y{% endif %}"
    plain = _filter_code(tmp_path / "plain", "Synthetic sample")
    code = _filter_code(tmp_path / "hostile", hostile)
    # The child's render puts the text in as a value and the composite inserts
    # the child's cell as a value: nothing is evaluated a second time.
    assert "1337" not in code
    assert repr(hostile) in code
    assert not any(
        isinstance(n, ast.Name) and n.id == "__import__"
        for n in ast.walk(ast.parse(code))
    )
    assert _calls_and_imports(code) == _calls_and_imports(plain)
