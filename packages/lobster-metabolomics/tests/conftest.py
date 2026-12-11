"""Shared fixtures: the metabolomics tools on a real data manager."""

import pytest

from lobster.agents.metabolomics.shared_tools import create_shared_tools
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.services.analysis.metabolomics_analysis_service import (
    MetabolomicsAnalysisService,
)
from lobster.services.annotation.metabolomics_annotation_service import (
    MetabolomicsAnnotationService,
)
from lobster.services.quality.metabolomics_preprocessing_service import (
    MetabolomicsPreprocessingService,
)
from lobster.services.quality.metabolomics_quality_service import (
    MetabolomicsQualityService,
)


@pytest.fixture
def dm(tmp_path):
    return DataManagerV2(workspace_path=tmp_path)


@pytest.fixture
def tools(dm):
    """The bound tools by name, each with the error reply the graph gives it."""
    built = create_shared_tools(
        dm,
        MetabolomicsQualityService(),
        MetabolomicsPreprocessingService(),
        MetabolomicsAnalysisService(),
        MetabolomicsAnnotationService(),
    )
    return {t.name: apply_tool_contract(t) for t in built}
