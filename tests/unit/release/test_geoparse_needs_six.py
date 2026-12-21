"""lobster-ai declares six because GEOparse imports it without declaring it.

python-dateutil used to bring six in. From 3.0 it does not, so an unlocked install
of lobster-ai had GEOparse without six, and every GEO path failed on import.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _names(requirements):
    return {re.split(r"[\s<>=!~;\[]", r, maxsplit=1)[0].lower() for r in requirements}


def test_core_declares_six_while_it_depends_on_geoparse():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    names = _names(project["dependencies"])
    assert "geoparse" in names
    assert "six" in names
