"""The server extra must not resolve to a fastapi/opentelemetry-api pair that fails every request.

opentelemetry-api 1.46.0 made get_logger()'s arguments keyword-only. fastapi 0.165.1
(which requires opentelemetry-api) passes them by position in its request telemetry,
so with both installed every request to `lobster serve` fails with a TypeError before
any route runs. To drop the opentelemetry-api cap, raise the fastapi floor to a release
that calls get_logger() by keyword; this test then still passes.
"""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[3]


def _allows(requirements, name, version):
    return all(
        req.specifier.contains(version, prereleases=True)
        for req in requirements
        if canonicalize_name(req.name) == name
    )


def test_the_server_extra_excludes_fastapi_0_165_1_with_opentelemetry_api_1_46_0():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    server = [
        Requirement(r) for r in pyproject["project"]["optional-dependencies"]["server"]
    ]

    assert not (
        _allows(server, "fastapi", "0.165.1")
        and _allows(server, "opentelemetry-api", "1.46.0")
    ), "the server extra allows fastapi 0.165.1 with opentelemetry-api 1.46.0"
