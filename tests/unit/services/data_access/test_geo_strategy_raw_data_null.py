"""A null-like raw_data_available does not count as raw data in the single-cell rule.

data_availability already ignores "NA"; SingleCellWithRawDataRule read the value
raw, so the string "NA" was truthy and chose SAMPLES_FIRST.
"""

import pytest

from lobster.services.data_access.geo.strategy import (
    DataAvailability,
    PipelineContext,
    PipelineType,
    SingleCellWithRawDataRule,
)


def _context(raw_value):
    return PipelineContext(
        geo_id="GSE1",
        strategy_config={
            "summary_file_name": "GSE1_summary.txt",
            "raw_data_available": raw_value,
        },
        metadata={},
    )


@pytest.mark.parametrize("raw_value", ["NA", "null", "", "None"])
def test_null_raw_data_does_not_pick_samples_first(raw_value):
    context = _context(raw_value)
    assert context.data_availability == DataAvailability.MINIMAL
    assert SingleCellWithRawDataRule().evaluate(context) is None


def test_raw_data_still_picks_samples_first():
    assert SingleCellWithRawDataRule().evaluate(_context(True)) == (
        PipelineType.SAMPLES_FIRST
    )
