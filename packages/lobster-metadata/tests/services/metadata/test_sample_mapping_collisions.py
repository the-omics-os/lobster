"""Sample mapping must not invent pairs from a name prefix or a number alone, and
must read sample ids from a metadata_store key when asked to."""

from unittest.mock import MagicMock

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.services.metadata.sample_mapping_service import SampleMappingService


def _dm(source, target):
    dm = MagicMock()
    dm.list_modalities.return_value = ["src", "tgt"]
    dm.metadata_store = {}
    dm.get_modality.side_effect = {
        "src": ad.AnnData(X=np.zeros((len(source), 1)), obs=pd.DataFrame(index=source)),
        "tgt": ad.AnnData(X=np.zeros((len(target), 1)), obs=pd.DataFrame(index=target)),
    }.get
    return dm


@pytest.mark.parametrize(
    "source,target",
    [
        # stripping "Treatment[-_]?" / "Control[-_]?" and "[-_]?\d+" empties
        # both names
        (["Treatment_1"], ["Control_7"]),
        # the number suffix alone is not an identity
        (["run_1"], ["donor_1"]),
    ],
)
def test_names_stripped_to_nothing_never_match_by_pattern(source, target):
    service = SampleMappingService(_dm(source, target))

    result = service.map_samples_by_id("src", "tgt", strategies=["pattern"])

    assert [(m.source_id, m.target_id) for m in result.fuzzy_matches] == []
    assert [u.sample_id for u in result.unmapped] == source


def test_a_target_is_never_given_to_two_sources_by_pattern():
    service = SampleMappingService(
        _dm(["Sample_10", "sample_10x_1"], ["sample_10", "Control_7"])
    )

    result = service.map_samples_by_id("src", "tgt", strategies=["pattern"])

    targets = [m.target_id for m in result.fuzzy_matches]
    assert len(targets) == len(set(targets))
    assert "Control_7" not in targets


def test_metadata_store_tables_are_mapped_without_a_loaded_modality():
    dm = _dm([], [])
    dm.list_modalities.return_value = []
    service = SampleMappingService(dm)
    import pandas as pd

    source = pd.DataFrame({"c": ["x", "y"]}, index=["s1", "s2"])
    target = pd.DataFrame({"c": ["x", "y"]}, index=["s1", "s2"])

    result = service.map_samples_by_id(
        "meta_a",
        "meta_b",
        strategies=["exact"],
        source_samples=source,
        target_samples=target,
    )

    assert [m.source_id for m in result.exact_matches] == ["s1", "s2"]
    assert result.summary["mapping_rate"] == 1.0


def test_an_unknown_modality_name_is_still_refused():
    with pytest.raises(ValueError, match="Source dataset 'nope' not found"):
        SampleMappingService(_dm(["a"], ["b"])).map_samples_by_id("nope", "tgt")
