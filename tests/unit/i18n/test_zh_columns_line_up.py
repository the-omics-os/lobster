"""Translated list rows keep the column their English row lines up on.

A real terminal walk (step 8.5) of the Chinese provider list showed the
Ollama row's "--" one column right of the others: "（本地）" is four wide
characters, eight columns, and the padding after it was not shortened.
"""

import json
import re
from pathlib import Path

import pytest
from rich.cells import cell_len

CATALOG = Path(__file__).parents[3] / "lobster" / "i18n" / "phrases.zh.json"
# Two spaces or more before the separator: the row is padded to a column.
ALIGNED = re.compile(r"^(\S.*?\S {2,})(--|—) ")


def _rows():
    phrases = json.loads(CATALOG.read_text(encoding="utf-8"))
    for english, chinese in phrases.items():
        match = ALIGNED.match(english)
        if match and f" {match.group(2)} " in chinese:
            yield english, chinese, match.group(2)


@pytest.mark.parametrize("english,chinese,sep", list(_rows()))
def test_the_separator_stays_in_its_column(english, chinese, sep):
    column = cell_len(english[: english.index(f" {sep} ")])
    assert cell_len(chinese[: chinese.index(f" {sep} ")]) == column, chinese
