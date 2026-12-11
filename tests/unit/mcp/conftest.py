"""Fixtures shared across the MCP tests.

They are defined in the test modules that introduced them; importing them here
makes them available to every test module in this folder without each module
importing a fixture and then naming it as an argument (ruff F811).
"""

from tests.unit.mcp.test_answer import server  # noqa: F401
from tests.unit.mcp.test_run import data, engine  # noqa: F401
