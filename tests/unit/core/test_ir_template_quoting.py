"""A value an IR code_template puts inside a string or a comment cannot break the code.

A template that writes ``"... {{ name }} ..."`` by hand renders a notebook that does
not parse once the value holds a quote or a newline (a file name, a dataset title).
Such a value goes through the ``repr`` filter (or ``tojson``) instead. Every literal
``code_template=`` in the engine and its packages is rendered with a hostile value for
each variable it places inside a string or a comment, and must still parse.
"""

import ast
import io
import tokenize
from pathlib import Path

import pytest
from jinja2 import meta

from lobster.core.provenance.analysis_ir import _JINJA_ENV

ROOT = Path(__file__).resolve().parents[3]
HOSTILE = "a'b\"c{d}e\\f\ng#h;i import os"


def _templates():
    found = []
    for base in [ROOT / "lobster", *sorted((ROOT / "packages").glob("*/lobster"))]:
        for path in sorted(base.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.keyword)
                    and node.arg == "code_template"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                    and "{{" in node.value.value
                ):
                    where = f"{path.relative_to(ROOT)}:{node.value.lineno}"
                    found.append(pytest.param(node.value.value, id=where))
    return found


def _quoted(template, names):
    """The variables the template renders inside a string or a comment."""
    sentinels = {name: f"_qv_{i}_" for i, name in enumerate(sorted(names))}
    code = _JINJA_ENV.from_string(template).render(**sentinels)
    texts = [
        token.string
        for token in tokenize.generate_tokens(io.StringIO(code).readline)
        if token.type
        in (tokenize.STRING, tokenize.COMMENT, getattr(tokenize, "FSTRING_MIDDLE", -1))
    ]
    return {
        name
        for name, sentinel in sentinels.items()
        if any(sentinel in text for text in texts)
    }


TEMPLATES = _templates()


def test_the_sweep_finds_the_templates():
    assert len(TEMPLATES) > 50


@pytest.mark.parametrize("template", TEMPLATES)
def test_a_quoted_value_cannot_break_the_rendered_code(template):
    names = meta.find_undeclared_variables(_JINJA_ENV.parse(template))
    quoted = _quoted(template, names)
    values = {name: f"_qv_{name}" for name in names}
    values.update({name: HOSTILE for name in quoted})
    code = _JINJA_ENV.from_string(template).render(**values)
    try:
        ast.parse(code)
    except SyntaxError as exc:
        pytest.fail(
            f"{sorted(quoted)} rendered raw: line {exc.lineno}: {exc.text!r}",
            pytrace=False,
        )
