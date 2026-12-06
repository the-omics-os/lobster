"""Test files mark scientific validation tests with ``validation``; under
--strict-markers an unregistered marker stops their collection."""


def test_the_validation_marker_is_registered(pytestconfig):
    names = [line.split(":")[0].strip() for line in pytestconfig.getini("markers")]
    assert "validation" in names
