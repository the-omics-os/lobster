"""An adapter whose schema validation finds errors reports them, in both modes.

The pseudobulk and protein-structure adapters formatted the errors with methods
``ValidationResult`` does not have, so a failed validation surfaced as an
AttributeError (or a TypeError for ``is_valid()``) instead of the validation errors.
"""

import logging

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from lobster.core import ValidationError
from lobster.core.adapters.protein_structure_adapter import ProteinStructureAdapter
from lobster.core.adapters.pseudobulk_adapter import PseudobulkAdapter
from lobster.core.interfaces.validator import ValidationResult


def _failing(*args, **kwargs):
    return ValidationResult(errors=["synthetic schema error"])


def _pseudobulk():
    return ad.AnnData(
        X=np.ones((4, 3), dtype=np.float32),
        obs=pd.DataFrame(index=[f"p{i}" for i in range(4)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(3)]),
    )


def test_non_strict_pseudobulk_logs_the_errors_and_carries_on(monkeypatch, caplog):
    adapter = PseudobulkAdapter(strict_validation=False)
    monkeypatch.setattr(adapter, "validate", _failing)

    with caplog.at_level(logging.WARNING):
        result = adapter.from_source(_pseudobulk(), validate_schema=True)

    assert result.n_obs == 4
    assert "synthetic schema error" in caplog.text


def test_strict_pseudobulk_raises_the_validation_error(monkeypatch):
    adapter = PseudobulkAdapter(strict_validation=True)
    monkeypatch.setattr(adapter, "validate", _failing)

    with pytest.raises(ValidationError, match="synthetic schema error"):
        adapter.from_source(_pseudobulk(), validate_schema=True)


def test_strict_protein_structure_raises_the_validation_error(monkeypatch):
    adapter = ProteinStructureAdapter(strict_validation=True)
    monkeypatch.setattr(adapter.validator, "validate", _failing)

    with pytest.raises(ValueError, match="synthetic schema error"):
        adapter.validate(_pseudobulk(), strict=True)
