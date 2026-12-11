"""Lets the tests here import their shared helpers (``viz_cases``)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
