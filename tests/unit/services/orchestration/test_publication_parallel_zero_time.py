"""A parallel publication run that takes no measurable time still returns its result.

The completion log line divided by the elapsed time without the guard the result
uses, so a run the clock measured as 0 s raised ZeroDivisionError.
"""

import contextlib
import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lobster.services.orchestration import publication_processing_service as pps


@contextlib.contextmanager
def _progress(*_):
    yield MagicMock()


@pytest.mark.parametrize("show_progress", [False, True])
def test_a_zero_second_run_returns_its_result(monkeypatch, show_progress):
    monkeypatch.setattr(pps, "time", SimpleNamespace(time=lambda: 100.0))
    progress_module = importlib.import_module(
        "lobster.ui.components.parallel_workers_progress"
    )
    monkeypatch.setattr(progress_module, "parallel_workers_progress", _progress)
    service = object.__new__(pps.PublicationProcessingService)
    service.data_manager = MagicMock()
    service._batch_elink_cache = {}
    service._suppress_provider_logs = True

    # ids that are not plain names are refused before any work
    result = service.process_entries_parallel(
        ["a/b", "c/d"], max_workers=2, show_progress=show_progress
    )

    assert result.total_entries == 2
    assert result.failed == 2
    assert result.total_time == 0
    assert result.entries_per_minute == 0
