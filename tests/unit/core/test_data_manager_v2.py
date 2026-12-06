"""
Comprehensive unit tests for DataManagerV2.

This module provides thorough testing of the DataManagerV2 class, covering all major
functionality areas including initialization, modality management, backend/adapter
registration, quality assessment, workspace management, plot handling, ML integration,
legacy compatibility, and error handling patterns.

Test coverage target: 95%+ with meaningful tests, not just line coverage.
"""

import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, Mock, call, mock_open, patch

import anndata as ad
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from pytest_mock import MockerFixture

from lobster.core.data_manager_v2 import DataManagerV2
from lobster.core.interfaces.adapter import IModalityAdapter
from lobster.core.interfaces.backend import IDataBackend
from lobster.core.interfaces.validator import ValidationResult
from lobster.core.provenance import ProvenanceTracker
from tests.mock_data.base import MEDIUM_DATASET_CONFIG, SMALL_DATASET_CONFIG
from tests.mock_data.factories import (
    BulkRNASeqDataFactory,
    MultiModalDataFactory,
    ProteomicsDataFactory,
    SingleCellDataFactory,
)

# ===============================================================================
# Test Fixtures
# ===============================================================================


@pytest.fixture
def temp_workspace():
    """Create a temporary workspace directory for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def mock_adapter():
    """Create a mock adapter that implements IModalityAdapter interface."""
    adapter = Mock(spec=IModalityAdapter)
    adapter.get_modality_name.return_value = "test_modality"
    adapter.get_supported_formats.return_value = ["csv", "h5ad"]
    adapter.get_schema.return_value = {
        "required_obs": ["sample_id"],
        "required_var": ["gene_ids"],
        "optional_obs": ["batch", "condition"],
        "optional_var": ["gene_names"],
        "layers": ["counts"],
        "obsm": ["X_pca"],
        "uns": ["processing_info"],
    }

    # Mock validation result
    validation_result = Mock(spec=ValidationResult)
    validation_result.has_errors = False
    validation_result.has_warnings = False
    validation_result.errors = []
    validation_result.warnings = []
    adapter.validate.return_value = validation_result

    return adapter


@pytest.fixture
def mock_backend():
    """Create a mock backend that implements IDataBackend interface."""
    backend = Mock(spec=IDataBackend)
    backend.get_storage_info.return_value = {
        "backend_type": "test_backend",
        "supports_multimodal": False,
        "compression": True,
    }
    backend.save.return_value = None
    backend.load.return_value = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
    backend.exists.return_value = True
    return backend


@pytest.fixture
def mock_provenance():
    """Create a mock provenance tracker."""
    provenance = Mock(spec=ProvenanceTracker)
    provenance.activities = []  # List of activity dicts, not dict
    provenance.entities = {}
    provenance.agents = {}
    provenance.create_entity.return_value = "test_entity_id"
    provenance.to_dict.return_value = {"test": "provenance"}
    provenance.add_to_anndata.side_effect = lambda x: x  # Return unchanged
    return provenance


# ===============================================================================
# Core Initialization & Setup Tests
# ===============================================================================


@pytest.mark.unit
class TestDataManagerV2Initialization:
    """Test DataManagerV2 initialization and setup functionality."""

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_init_default_parameters(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test initialization with default parameters."""
        # Test with minimal parameters
        dm = DataManagerV2(auto_scan=False)

        assert dm.default_backend == "h5ad"
        assert dm.enable_provenance is True
        assert dm.console is None
        assert isinstance(dm.workspace_path, Path)
        assert dm.workspace_path.name == ".lobster_workspace"

        # Check core storage structures
        assert isinstance(dm.modalities, dict)
        assert len(dm.modalities) == 0
        assert isinstance(dm.metadata_store, dict)
        # tool_usage_history moved to provenance.tool_history
        assert isinstance(dm.latest_plots, list)

        # Check legacy compatibility attributes
        assert dm.current_dataset is None
        assert dm.current_data is None
        assert isinstance(dm.current_metadata, dict)
        assert dm.adata is None

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_init_custom_parameters(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test initialization with custom parameters."""
        custom_console = Mock()

        dm = DataManagerV2(
            default_backend="mudata",
            workspace_path=temp_workspace,
            enable_provenance=False,
            console=custom_console,
            auto_scan=False,
        )

        assert dm.default_backend == "mudata"
        assert dm.workspace_path == temp_workspace
        assert dm.enable_provenance is False
        assert dm.console is custom_console
        assert dm.provenance is None  # Disabled

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_workspace_setup(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test workspace directory structure creation."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)

        # Check that workspace directories are created
        assert dm.workspace_path.exists()
        assert dm.data_dir.exists()
        assert dm.exports_dir.exists()
        assert dm.cache_dir.exists()

        assert dm.data_dir == temp_workspace / "data"
        assert dm.exports_dir == temp_workspace / "exports"
        assert dm.cache_dir == temp_workspace / "cache"

    @patch("lobster.core.runtime.data_manager.MUDATA_BACKEND_AVAILABLE", True)
    def test_default_backends_registration(self, temp_workspace):
        """Test that default backends are registered properly."""
        with (
            patch("lobster.core.runtime.data_manager.H5ADBackend") as mock_h5ad,
            patch("lobster.core.runtime.data_manager.MuDataBackend") as mock_mudata,
            patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter"),
            patch("lobster.core.runtime.data_manager.ProteomicsAdapter"),
        ):
            dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)

            # Check that backends were instantiated and registered
            assert "h5ad" in dm.backends
            assert "mudata" in dm.backends
            mock_h5ad.assert_called_once()
            mock_mudata.assert_called_once()

    @patch("lobster.core.runtime.data_manager.MUDATA_BACKEND_AVAILABLE", False)
    def test_default_backends_registration_without_mudata(self, temp_workspace):
        """Test backend registration when MuData is not available."""
        with (
            patch("lobster.core.runtime.data_manager.H5ADBackend") as mock_h5ad,
            patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter"),
            patch("lobster.core.runtime.data_manager.ProteomicsAdapter"),
        ):
            dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)

            assert "h5ad" in dm.backends
            assert "mudata" not in dm.backends
            mock_h5ad.assert_called_once()

    def test_default_adapters_registration(self, temp_workspace):
        """Test that default adapters are registered properly."""
        # Default adapters are constructed by the shared adapter factory, which
        # imports the adapter classes from their own modules.
        with (
            patch(
                "lobster.core.adapters.transcriptomics_adapter.TranscriptomicsAdapter"
            ) as mock_transcriptomics,
            patch(
                "lobster.core.adapters.proteomics_adapter.ProteomicsAdapter"
            ) as mock_proteomics,
            patch("lobster.core.runtime.data_manager.H5ADBackend"),
        ):
            dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)

            # Check expected adapters are registered
            expected_adapters = [
                "transcriptomics_single_cell",
                "transcriptomics_bulk",
                "proteomics_ms",
                "proteomics_affinity",
            ]

            for adapter_name in expected_adapters:
                assert adapter_name in dm.adapters

            # Check that adapter classes were instantiated
            assert mock_transcriptomics.call_count == 2  # single_cell + bulk
            assert mock_proteomics.call_count == 2  # ms + affinity

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_provenance_initialization(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test provenance tracker initialization."""
        # With provenance enabled
        dm_with_prov = DataManagerV2(
            workspace_path=temp_workspace, enable_provenance=True, auto_scan=False
        )
        assert dm_with_prov.provenance is not None
        assert isinstance(dm_with_prov.provenance, ProvenanceTracker)

        # With provenance disabled
        dm_without_prov = DataManagerV2(
            workspace_path=temp_workspace, enable_provenance=False, auto_scan=False
        )
        assert dm_without_prov.provenance is None


# ===============================================================================
# Backend & Adapter Management Tests
# ===============================================================================


@pytest.mark.unit
class TestBackendAdapterManagement:
    """Test backend and adapter registration and retrieval."""

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_register_backend_success(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_backend,
    ):
        """Test successful backend registration."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        initial_count = len(dm.backends)

        dm.register_backend("test_backend", mock_backend)

        assert len(dm.backends) == initial_count + 1
        assert "test_backend" in dm.backends
        assert dm.backends["test_backend"] is mock_backend

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_register_backend_duplicate_name(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_backend,
    ):
        """Test that registering duplicate backend name raises error."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        dm.register_backend("test_backend", mock_backend)

        with pytest.raises(
            ValueError, match="Backend 'test_backend' already registered"
        ):
            dm.register_backend("test_backend", mock_backend)

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_register_adapter_success(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_adapter,
    ):
        """Test successful adapter registration."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        initial_count = len(dm.adapters)

        dm.register_adapter("test_adapter", mock_adapter)

        assert len(dm.adapters) == initial_count + 1
        assert "test_adapter" in dm.adapters
        assert dm.adapters["test_adapter"] is mock_adapter

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_register_adapter_duplicate_name(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_adapter,
    ):
        """Test that registering duplicate adapter name raises error."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        dm.register_adapter("test_adapter", mock_adapter)

        with pytest.raises(
            ValueError, match="Adapter 'test_adapter' already registered"
        ):
            dm.register_adapter("test_adapter", mock_adapter)

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_get_backend_info(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_backend,
    ):
        """Test getting backend information."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        dm.register_backend("test_backend", mock_backend)

        info = dm.get_backend_info()

        assert isinstance(info, dict)
        assert "test_backend" in info
        mock_backend.get_storage_info.assert_called_once()

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_get_adapter_info(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_adapter,
    ):
        """Test getting adapter information."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        dm.register_adapter("test_adapter", mock_adapter)

        info = dm.get_adapter_info()

        assert isinstance(info, dict)
        assert "test_adapter" in info
        assert "modality_name" in info["test_adapter"]
        assert "supported_formats" in info["test_adapter"]
        assert "schema" in info["test_adapter"]

        mock_adapter.get_modality_name.assert_called_once()
        mock_adapter.get_supported_formats.assert_called_once()
        mock_adapter.get_schema.assert_called_once()


# ===============================================================================
# Modality Management Lifecycle Tests
# ===============================================================================


@pytest.mark.unit
class TestModalityManagement:
    """Test modality lifecycle management (add/get/list/delete)."""

    def test_load_modality_success(self, temp_workspace, mock_adapter):
        """Test successful modality loading."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_adapter("test_adapter", mock_adapter)

        # Create test data
        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        mock_adapter.from_source.return_value = test_data

        # Load modality
        adata = dm.load_modality(
            name="test_modality",
            source="/path/to/data.csv",
            adapter="test_adapter",
            validate=True,
        )

        assert adata is test_data
        assert "test_modality" in dm.modalities
        assert dm.modalities["test_modality"] is test_data

        # Check that adapter methods were called
        mock_adapter.from_source.assert_called_once()
        mock_adapter.validate.assert_called_once()

    def test_load_modality_unregistered_adapter(self, temp_workspace):
        """Test loading modality with unregistered adapter raises error."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        with pytest.raises(ValueError, match="Adapter 'nonexistent' not registered"):
            dm.load_modality(
                name="test_modality", source="/path/to/data.csv", adapter="nonexistent"
            )

    def test_load_modality_validation_failure(self, temp_workspace, mock_adapter):
        """Test modality loading with failed validation."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_adapter("test_adapter", mock_adapter)

        # Setup validation failure
        validation_result = Mock(spec=ValidationResult)
        validation_result.has_errors = True
        validation_result.errors = ["Missing required field"]
        mock_adapter.validate.return_value = validation_result
        mock_adapter.from_source.return_value = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )

        with pytest.raises(
            ValueError, match="Validation failed for modality 'test_modality'"
        ):
            dm.load_modality(
                name="test_modality",
                source="/path/to/data.csv",
                adapter="test_adapter",
                validate=True,
            )

    def test_load_modality_validation_warnings(self, temp_workspace, mock_adapter):
        """Test modality loading with validation warnings (should succeed)."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_adapter("test_adapter", mock_adapter)

        # Setup validation warnings
        validation_result = Mock(spec=ValidationResult)
        validation_result.has_errors = False
        validation_result.has_warnings = True
        validation_result.warnings = ["Optional field missing"]
        mock_adapter.validate.return_value = validation_result
        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        mock_adapter.from_source.return_value = test_data

        # Should succeed despite warnings
        adata = dm.load_modality(
            name="test_modality",
            source="/path/to/data.csv",
            adapter="test_adapter",
            validate=True,
        )

        assert adata is test_data
        assert "test_modality" in dm.modalities

    def test_load_modality_skip_validation(self, temp_workspace, mock_adapter):
        """Test modality loading with validation disabled."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_adapter("test_adapter", mock_adapter)

        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        mock_adapter.from_source.return_value = test_data

        adata = dm.load_modality(
            name="test_modality",
            source="/path/to/data.csv",
            adapter="test_adapter",
            validate=False,
        )

        assert adata is test_data
        mock_adapter.validate.assert_not_called()

    def test_load_modality_with_anndata_source(self, temp_workspace, mock_adapter):
        """Test loading modality when source is already AnnData."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_adapter("test_adapter", mock_adapter)

        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)

        adata = dm.load_modality(
            name="test_modality",
            source=test_data,  # Already AnnData
            adapter="test_adapter",
            validate=False,
        )

        assert adata is test_data
        mock_adapter.from_source.assert_not_called()  # Should not process if already AnnData

    def test_get_modality_success(self, temp_workspace):
        """Test successful modality retrieval."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test_modality"] = test_data

        retrieved = dm.get_modality("test_modality")
        assert retrieved is test_data

    def test_get_modality_not_found(self, temp_workspace):
        """Test getting non-existent modality raises error."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        with pytest.raises(ValueError, match="Modality 'nonexistent' not found"):
            dm.get_modality("nonexistent")

    def test_list_modalities(self, temp_workspace):
        """Test listing loaded modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Initially empty
        assert dm.list_modalities() == []

        # Add some modalities
        dm.modalities["mod1"] = Mock()
        dm.modalities["mod2"] = Mock()

        modalities = dm.list_modalities()
        assert sorted(modalities) == ["mod1", "mod2"]

    def test_remove_modality_success(self, temp_workspace):
        """Test successful modality removal."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.modalities["test_modality"] = Mock()

        dm.remove_modality("test_modality")

        assert "test_modality" not in dm.modalities

    def test_remove_modality_not_found(self, temp_workspace):
        """Test removing non-existent modality raises error."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        with pytest.raises(ValueError, match="Modality 'nonexistent' not found"):
            dm.remove_modality("nonexistent")

    def test_save_modality_success(self, temp_workspace, mock_backend):
        """Test successful modality saving."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_backend("test_backend", mock_backend)

        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test_modality"] = test_data

        result_path = dm.save_modality(
            name="test_modality", path="test_file.h5ad", backend="test_backend"
        )

        assert result_path is not None
        mock_backend.save.assert_called_once()

    def test_save_modality_not_loaded(self, temp_workspace):
        """Test saving non-existent modality raises error."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        with pytest.raises(ValueError, match="Modality 'nonexistent' not loaded"):
            dm.save_modality("nonexistent", "test.h5ad")

    def test_save_modality_unregistered_backend(self, temp_workspace):
        """Test saving with unregistered backend raises error."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.modalities["test_modality"] = Mock()

        with pytest.raises(ValueError, match="Backend 'nonexistent' not registered"):
            dm.save_modality("test_modality", "test.h5ad", backend="nonexistent")

    def test_save_modality_relative_path(self, temp_workspace, mock_backend):
        """Test saving modality with relative path passes relative path to backend."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_backend("test_backend", mock_backend)
        dm.modalities["test_modality"] = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )

        result = dm.save_modality(
            "test_modality", "relative_path.h5ad", backend="test_backend"
        )

        # Backend receives a relative path (relative to data_dir)
        call_args = mock_backend.save.call_args
        saved_path = Path(call_args[0][1])
        assert not saved_path.is_absolute()
        assert str(saved_path) == "relative_path.h5ad"

        # Return value is still the absolute resolved path
        assert str(result).startswith(str(dm.data_dir))

    def test_save_modality_absolute_data_dir_path(self, temp_workspace, mock_backend):
        """Test absolute path under data_dir is relativized for backend."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_backend("test_backend", mock_backend)
        dm.modalities["test_modality"] = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )

        abs_path = dm.data_dir / "test_file.h5ad"
        dm.save_modality("test_modality", str(abs_path), backend="test_backend")

        call_args = mock_backend.save.call_args
        saved_path = Path(call_args[0][1])
        assert not saved_path.is_absolute()
        assert str(saved_path) == "test_file.h5ad"

    def test_save_modality_absolute_workspace_path(self, temp_workspace, mock_backend):
        """Test absolute path under workspace_path (not data_dir) is relativized."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_backend("test_backend", mock_backend)
        dm.modalities["test_modality"] = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )

        # custom_code_execution_service saves to workspace_path / "{name}.h5ad"
        abs_path = dm.workspace_path / "test_modality.h5ad"
        dm.save_modality("test_modality", str(abs_path), backend="test_backend")

        call_args = mock_backend.save.call_args
        saved_path = Path(call_args[0][1])
        assert not saved_path.is_absolute()
        assert str(saved_path) == "test_modality.h5ad"

    def test_save_modality_temp_path_stays_absolute(self, temp_workspace, mock_backend):
        """Test absolute path outside workspace is passed through as-is."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_backend("test_backend", mock_backend)
        dm.modalities["test_modality"] = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )

        # Notebook execution uses /tmp/ paths
        tmp_path = Path(tempfile.mkdtemp()) / "input.h5ad"
        dm.save_modality("test_modality", str(tmp_path), backend="test_backend")

        call_args = mock_backend.save.call_args
        saved_path = Path(call_args[0][1])
        assert saved_path.is_absolute()
        assert str(saved_path) == str(tmp_path)

    def test_save_modality_validation_runs_for_all_backends(
        self, temp_workspace, mock_backend
    ):
        """Test that H5AD validation runs regardless of backend name."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_backend("s3", mock_backend)

        adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test_modality"] = adata

        with patch(
            "lobster.core.runtime.data_manager.validate_for_h5ad"
        ) as mock_validate:
            mock_validate.return_value = []
            dm.save_modality("test_modality", "test.h5ad", backend="s3")
            mock_validate.assert_called_once()

    def test_is_backed_returns_false_for_normal_modality(self, temp_workspace):
        """Test is_backed returns False for in-memory modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test"] = adata
        assert dm.is_backed("test") is False

    def test_is_backed_returns_false_for_missing_modality(self, temp_workspace):
        """Test is_backed returns False for non-existent modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        assert dm.is_backed("nonexistent") is False

    def test_is_backed_returns_true_for_backed_modality(self, temp_workspace):
        """Test is_backed returns True for backed-mode AnnData."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_adata = MagicMock()
        mock_adata.isbacked = True
        dm.modalities["backed_test"] = mock_adata
        assert dm.is_backed("backed_test") is True

    def test_materialize_modality_noop_for_in_memory(self, temp_workspace):
        """Test materialize_modality is a no-op for in-memory modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test"] = adata
        result = dm.materialize_modality("test")
        assert result is adata

    def test_materialize_modality_converts_backed(self, temp_workspace):
        """Test materialize_modality converts backed AnnData to in-memory."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backed = MagicMock()
        mock_backed.isbacked = True
        mock_in_memory = MagicMock()
        mock_in_memory.isbacked = False
        mock_backed.to_memory.return_value = mock_in_memory
        dm.modalities["backed_test"] = mock_backed

        result = dm.materialize_modality("backed_test")
        mock_backed.to_memory.assert_called_once()
        assert dm.modalities["backed_test"] is mock_in_memory
        assert "backed_test" in dm._modality_dirty
        assert result is mock_in_memory

    def test_materialize_modality_raises_for_missing(self, temp_workspace):
        """Test materialize_modality raises ValueError for missing modality."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        with pytest.raises(ValueError, match="not found"):
            dm.materialize_modality("nonexistent")

    def test_save_modality_materializes_backed(self, temp_workspace):
        """Test save_modality auto-materializes backed AnnData before saving."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        dm.backends["h5ad"] = mock_backend

        mock_backed = MagicMock()
        mock_backed.isbacked = True
        mock_in_memory = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        mock_backed.to_memory.return_value = mock_in_memory
        dm.modalities["backed_test"] = mock_backed

        with patch(
            "lobster.core.runtime.data_manager.validate_for_h5ad"
        ) as mock_validate:
            mock_validate.return_value = []
            dm.save_modality("backed_test", "test.h5ad")

        mock_backed.to_memory.assert_called_once()
        mock_backend.save.assert_called_once()


class TestBackedModeHelpers:
    """Test module-level backed-mode helper functions."""

    def test_should_use_backed_mode_small_file(self, temp_workspace):
        """Files under 1GB threshold should not use backed mode."""
        from lobster.core.runtime.data_manager import _should_use_backed_mode

        small_file = temp_workspace / "small.h5ad"
        small_file.write_bytes(b"x" * 1024)  # 1KB
        assert _should_use_backed_mode(small_file) is False

    def test_should_use_backed_mode_missing_file(self, temp_workspace):
        """Missing files should return False."""
        from lobster.core.runtime.data_manager import _should_use_backed_mode

        assert _should_use_backed_mode(temp_workspace / "nope.h5ad") is False

    def test_should_use_backed_mode_large_file(self, temp_workspace):
        """Files at or above 1GB threshold should use backed mode."""
        from lobster.core.runtime.data_manager import (
            BACKED_MODE_THRESHOLD_BYTES,
            _should_use_backed_mode,
        )

        with patch("pathlib.Path.stat") as mock_stat:
            mock_stat.return_value = MagicMock(
                st_size=BACKED_MODE_THRESHOLD_BYTES
            )
            assert _should_use_backed_mode(temp_workspace / "big.h5ad") is True

    def test_backed_mode_off_by_default(self, temp_workspace):
        """DataManagerV2 backed_mode defaults to False."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        assert dm.backed_mode is False

    def test_backed_mode_enabled_via_constructor(self, temp_workspace):
        """DataManagerV2 backed_mode=True enables backed loading."""
        dm = DataManagerV2(workspace_path=temp_workspace, backed_mode=True)
        assert dm.backed_mode is True

    def test_backed_mode_enabled_via_env_var(self, temp_workspace):
        """LOBSTER_BACKED_MODE=1 env var enables backed loading."""
        with patch.dict(os.environ, {"LOBSTER_BACKED_MODE": "1"}):
            dm = DataManagerV2(workspace_path=temp_workspace)
            assert dm.backed_mode is True

    def test_read_h5ad_smart_respects_flag_off(self, temp_workspace):
        """Large file loads fully when backed_mode_enabled=False."""
        from lobster.core.runtime.data_manager import _read_h5ad_smart

        adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        h5ad_path = temp_workspace / "data.h5ad"
        adata.write_h5ad(h5ad_path)

        with patch("lobster.core.runtime.data_manager._should_use_backed_mode", return_value=True):
            loaded = _read_h5ad_smart(h5ad_path, backed_mode_enabled=False)
        assert not getattr(loaded, "isbacked", False)

    def test_read_h5ad_smart_small_file(self, temp_workspace):
        """Small files load without backed mode."""
        from lobster.core.runtime.data_manager import _read_h5ad_smart

        adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        h5ad_path = temp_workspace / "small.h5ad"
        adata.write_h5ad(h5ad_path)

        loaded = _read_h5ad_smart(h5ad_path)
        assert not getattr(loaded, "isbacked", False)
        assert loaded.n_obs == adata.n_obs

    def test_read_h5ad_smart_force_backed(self, temp_workspace):
        """force_backed=True loads even small files in backed mode."""
        from lobster.core.runtime.data_manager import _read_h5ad_smart

        adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        h5ad_path = temp_workspace / "small.h5ad"
        adata.write_h5ad(h5ad_path)

        loaded = _read_h5ad_smart(h5ad_path, force_backed=True)
        assert loaded.isbacked
        assert loaded.n_obs == adata.n_obs
        loaded.file.close()


class TestBackedModeP1Fixes:
    """Tests for Codex-identified P1 issues: dirty autosave, handle leaks."""

    def test_auto_save_does_not_skip_dirty_backed_modality(self, temp_workspace):
        """Dirty backed modality must NOT be skipped during auto_save_state."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        dm.backends["h5ad"] = mock_backend

        mock_backed = MagicMock()
        mock_backed.isbacked = True
        mock_in_memory = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        mock_backed.to_memory.return_value = mock_in_memory
        dm.modalities["dirty_backed"] = mock_backed
        dm._modality_dirty.add("dirty_backed")
        dm._modality_sources["dirty_backed"] = temp_workspace / "dirty_backed.h5ad"

        with patch(
            "lobster.core.runtime.data_manager.validate_for_h5ad"
        ) as mock_validate:
            mock_validate.return_value = []
            saved = dm.auto_save_state()

        mock_backed.to_memory.assert_called_once()
        mock_backend.save.assert_called_once()
        assert any("dirty_backed" in s for s in saved)

    def test_auto_save_skips_clean_backed_with_source(self, temp_workspace):
        """Clean backed modality with existing source IS skipped."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        dm.backends["h5ad"] = mock_backend

        source_file = temp_workspace / "modalities" / "clean.h5ad"
        source_file.parent.mkdir(parents=True, exist_ok=True)
        source_file.write_bytes(b"fake")

        mock_backed = MagicMock()
        mock_backed.isbacked = True
        dm.modalities["clean"] = mock_backed
        dm._modality_sources["clean"] = source_file

        dm.auto_save_state()
        mock_backend.save.assert_not_called()

    def test_auto_save_does_not_skip_backed_without_source(self, temp_workspace):
        """Backed modality with NO source tracking must NOT be skipped."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        dm.backends["h5ad"] = mock_backend

        mock_backed = MagicMock()
        mock_backed.isbacked = True
        mock_in_memory = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        mock_backed.to_memory.return_value = mock_in_memory
        dm.modalities["no_source"] = mock_backed

        with patch(
            "lobster.core.runtime.data_manager.validate_for_h5ad"
        ) as mock_validate:
            mock_validate.return_value = []
            dm.auto_save_state()

        mock_backed.to_memory.assert_called_once()

    def test_clear_closes_backed_handles(self, temp_workspace):
        """clear() must close HDF5 file handles on backed modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_file = MagicMock()
        mock_backed = MagicMock()
        mock_backed.isbacked = True
        mock_backed.file = mock_file
        dm.modalities["backed"] = mock_backed

        dm.clear()
        mock_file.close.assert_called_once()
        assert len(dm.modalities) == 0

    def test_clear_workspace_closes_backed_handles(self, temp_workspace):
        """clear_workspace() must close HDF5 file handles."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_file = MagicMock()
        mock_backed = MagicMock()
        mock_backed.isbacked = True
        mock_backed.file = mock_file
        dm.modalities["backed"] = mock_backed

        dm.clear_workspace(confirm=True)
        mock_file.close.assert_called_once()

    def test_remove_modality_closes_backed_handle(self, temp_workspace):
        """remove_modality() must close HDF5 file handle."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_file = MagicMock()
        mock_backed = MagicMock()
        mock_backed.isbacked = True
        mock_backed.file = mock_file
        dm.modalities["backed"] = mock_backed

        dm.remove_modality("backed")
        mock_file.close.assert_called_once()

    def test_load_workspace_sets_modality_sources(self, temp_workspace):
        """load_workspace must populate _modality_sources for backed tracking."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        ws_dir = temp_workspace / "test_ws"
        ws_dir.mkdir(parents=True)

        adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        h5ad_path = ws_dir / "my_data.h5ad"
        adata.write_h5ad(h5ad_path)

        dm.load_workspace(workspace_name="test_ws")
        assert "my_data" in dm._modality_sources
        assert dm._modality_sources["my_data"] == h5ad_path


class TestModalityBackendIntegration:
    """Test WorkspaceModalityBackend wiring + LRU eviction in DataManagerV2."""

    def test_get_modality_without_backend_uses_dict(self, temp_workspace):
        """Without backend, get_modality uses plain dict path."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test"] = adata
        assert dm.get_modality("test") is adata

    def test_set_modality_backend(self, temp_workspace):
        """set_modality_backend attaches backend and converts to OrderedDict."""
        from collections import OrderedDict

        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        dm.set_modality_backend(mock_backend, cache_cap=4)
        assert dm._modality_backend is mock_backend
        assert dm._modality_cache_cap == 4
        assert isinstance(dm.modalities, OrderedDict)

    def test_get_modality_delegates_to_backend_on_miss(self, temp_workspace):
        """Cache miss delegates to backend.materialize_anndata()."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        expected_adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        mock_backend.exists.return_value = True
        mock_backend.materialize_anndata.return_value = expected_adata
        dm.set_modality_backend(mock_backend, cache_cap=4)

        result = dm.get_modality("new_mod")
        mock_backend.materialize_anndata.assert_called_once_with("new_mod")
        assert result is expected_adata
        assert "new_mod" in dm.modalities

    def test_get_modality_cache_hit_no_backend_call(self, temp_workspace):
        """Cache hit returns from dict without calling backend."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        dm.set_modality_backend(mock_backend, cache_cap=4)

        cached_adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["cached"] = cached_adata

        result = dm.get_modality("cached")
        mock_backend.materialize_anndata.assert_not_called()
        assert result is cached_adata

    def test_lru_eviction(self, temp_workspace):
        """When cache exceeds cap, LRU modality is evicted."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.exists.return_value = True
        mock_backend.materialize_anndata.side_effect = lambda name: (
            SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        )
        dm.set_modality_backend(mock_backend, cache_cap=2)

        dm.get_modality("mod_a")
        dm.get_modality("mod_b")
        assert len(dm.modalities) == 2

        dm.get_modality("mod_c")
        assert len(dm.modalities) == 2
        assert "mod_a" not in dm.modalities
        assert "mod_b" in dm.modalities
        assert "mod_c" in dm.modalities

    def test_lru_access_refreshes_position(self, temp_workspace):
        """Accessing a modality moves it to end (most recent)."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.exists.return_value = True
        mock_backend.materialize_anndata.side_effect = lambda name: (
            SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        )
        dm.set_modality_backend(mock_backend, cache_cap=2)

        dm.get_modality("mod_a")
        dm.get_modality("mod_b")
        dm.get_modality("mod_a")  # refresh mod_a

        dm.get_modality("mod_c")  # should evict mod_b (LRU), not mod_a
        assert "mod_a" in dm.modalities
        assert "mod_b" not in dm.modalities
        assert "mod_c" in dm.modalities

    def test_backend_missing_modality_raises(self, temp_workspace):
        """Backend reports modality doesn't exist -> ValueError."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.exists.return_value = False
        dm.set_modality_backend(mock_backend)

        with pytest.raises(ValueError, match="not found"):
            dm.get_modality("nonexistent")

    def test_lru_eviction_flushes_dirty(self, temp_workspace):
        """Dirty modalities are flushed to backend before LRU eviction."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.exists.return_value = True
        mock_backend.materialize_anndata.side_effect = lambda name: (
            SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        )
        dm.set_modality_backend(mock_backend, cache_cap=2)

        dm.get_modality("mod_a")
        dm._modality_dirty.add("mod_a")

        dm.get_modality("mod_b")
        dm.get_modality("mod_c")  # evicts mod_a (LRU + dirty)

        mock_backend.ingest_anndata.assert_called_once()
        call_args = mock_backend.ingest_anndata.call_args
        assert call_args[0][0] == "mod_a"
        assert "mod_a" not in dm._modality_dirty

    def test_lru_eviction_keeps_on_flush_failure(self, temp_workspace):
        """If flush fails, dirty modality stays in cache (no data loss)."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.exists.return_value = True
        mock_backend.materialize_anndata.side_effect = lambda name: (
            SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        )
        mock_backend.ingest_anndata.side_effect = IOError("disk full")
        dm.set_modality_backend(mock_backend, cache_cap=2)

        dm.get_modality("mod_a")
        dm._modality_dirty.add("mod_a")

        dm.get_modality("mod_b")
        dm.get_modality("mod_c")  # tries to evict mod_a, flush fails

        assert "mod_a" in dm.modalities  # kept due to flush failure
        assert len(dm.modalities) == 3  # cap exceeded but safe

    # -- Fix #2: list_modalities returns backend + cache union --

    def test_list_modalities_union_with_backend(self, temp_workspace):
        """list_modalities() returns union of cache + backend names."""
        from lobster.core.backends.modality_backend import ModalityRecord

        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.list_modalities.return_value = [
            ModalityRecord(name="cold_mod", n_obs=100, n_vars=50, storage_size_bytes=1024),
            ModalityRecord(name="cached_mod", n_obs=50, n_vars=25, storage_size_bytes=512),
        ]
        dm.set_modality_backend(mock_backend)
        dm.modalities["cached_mod"] = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)

        names = dm.list_modalities()
        assert "cold_mod" in names
        assert "cached_mod" in names
        assert len(names) == 2

    def test_list_modalities_no_backend_returns_cache_only(self, temp_workspace):
        """Without backend, list_modalities() returns only cache keys."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.modalities["only_cached"] = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        assert dm.list_modalities() == ["only_cached"]

    def test_list_modality_records_hot_and_cold(self, temp_workspace):
        """list_modality_records() returns hot (cached) and cold (backend-only) entries."""
        from lobster.core.backends.modality_backend import ModalityRecord

        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.list_modalities.return_value = [
            ModalityRecord(name="cold_mod", n_obs=200, n_vars=100, storage_size_bytes=2048),
        ]
        dm.set_modality_backend(mock_backend)
        dm.modalities["hot_mod"] = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)

        records = dm.list_modality_records()
        hot = [r for r in records if r["data_status"] == "hot"]
        cold = [r for r in records if r["data_status"] == "cold"]
        assert len(hot) == 1
        assert hot[0]["name"] == "hot_mod"
        assert len(cold) == 1
        assert cold[0]["name"] == "cold_mod"
        assert cold[0]["n_obs"] == 200

    # -- Fix #3: ensure_in_memory auto-marks dirty --

    def test_ensure_in_memory_marks_dirty(self, temp_workspace):
        """ensure_in_memory() auto-marks modality as dirty (write intent)."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        adata = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test"] = adata
        assert "test" not in dm._modality_dirty

        dm.ensure_in_memory("test")
        assert "test" in dm._modality_dirty

    # -- Fix #4: get_modality auto-materializes backed --

    def test_get_modality_auto_materializes_backed(self, temp_workspace):
        """get_modality() auto-materializes backed AnnData on cache hit."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_adata = MagicMock()
        mock_adata.isbacked = True
        materialized = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        mock_adata.to_memory.return_value = materialized
        mock_adata.file = MagicMock()
        dm.modalities["backed_mod"] = mock_adata

        result = dm.get_modality("backed_mod")
        mock_adata.to_memory.assert_called_once()
        assert result is materialized
        assert dm.modalities["backed_mod"] is materialized
        assert "backed_mod" in dm._modality_dirty

    # -- Fix #5: remove_modality calls backend.remove --

    def test_remove_modality_calls_backend_remove(self, temp_workspace):
        """remove_modality() removes from both cache and backend."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.exists.return_value = True
        dm.set_modality_backend(mock_backend)

        dm.modalities["doomed"] = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm._modality_dirty.add("doomed")
        dm._modality_sources["doomed"] = Path("/some/path")

        dm.remove_modality("doomed")
        assert "doomed" not in dm.modalities
        assert "doomed" not in dm._modality_dirty
        assert "doomed" not in dm._modality_sources
        mock_backend.remove.assert_called_once_with("doomed")

    def test_remove_cold_modality_from_backend(self, temp_workspace):
        """remove_modality() can remove backend-only (cold) modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.exists.return_value = True
        dm.set_modality_backend(mock_backend)

        dm.remove_modality("cold_only")
        mock_backend.remove.assert_called_once_with("cold_only")

    def test_remove_modality_no_backend_raises_for_missing(self, temp_workspace):
        """Without backend, removing non-cached modality raises ValueError."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        with pytest.raises(ValueError, match="not found"):
            dm.remove_modality("nonexistent")

    def test_remove_modality_backend_failure_propagates(self, temp_workspace):
        """If backend.remove() fails, error propagates — no silent zombie."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.exists.return_value = True
        mock_backend.remove.side_effect = IOError("permission denied")
        dm.set_modality_backend(mock_backend)
        dm.modalities["protected"] = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)

        with pytest.raises(IOError, match="permission denied"):
            dm.remove_modality("protected")
        assert "protected" in dm.modalities  # cache untouched on backend failure

    # -- Fix #3 extra: ensure_in_memory handles cold modalities --

    def test_ensure_in_memory_loads_cold_modality(self, temp_workspace):
        """ensure_in_memory() loads cold backend-only modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        expected = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        mock_backend.exists.return_value = True
        mock_backend.materialize_anndata.return_value = expected
        dm.set_modality_backend(mock_backend, cache_cap=4)

        result = dm.ensure_in_memory("cold_mod")
        assert result is expected
        assert "cold_mod" in dm.modalities
        assert "cold_mod" in dm._modality_dirty

    def test_ensure_in_memory_raises_for_missing(self, temp_workspace):
        """ensure_in_memory() raises for non-existent modality."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        mock_backend = MagicMock()
        mock_backend.exists.return_value = False
        dm.set_modality_backend(mock_backend)

        with pytest.raises(ValueError, match="not found"):
            dm.ensure_in_memory("ghost")


# ===============================================================================
# Quality & Validation Tests
# ===============================================================================


@pytest.mark.unit
class TestQualityValidation:
    """Test data quality assessment and validation functionality."""

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_get_quality_metrics_single_modality(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_adapter,
    ):
        """Test getting quality metrics for a single modality."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        # Clear existing adapters and register new ones
        dm.adapters.clear()
        dm.register_adapter("transcriptomics_single_cell", mock_adapter)

        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test_single_cell"] = test_data

        mock_adapter.get_quality_metrics.return_value = {
            "n_cells": 100,
            "n_genes": 500,
            "mean_genes_per_cell": 250,
        }

        metrics = dm.get_quality_metrics("test_single_cell")

        assert isinstance(metrics, dict)
        assert "n_cells" in metrics
        mock_adapter.get_quality_metrics.assert_called_once_with(test_data)

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_get_quality_metrics_all_modalities(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_adapter,
    ):
        """Test getting quality metrics for all modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        # Clear existing adapters and register new ones
        dm.adapters.clear()
        dm.register_adapter("transcriptomics_single_cell", mock_adapter)

        dm.modalities["transcriptomics_single_cell_mod1"] = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )
        dm.modalities["transcriptomics_single_cell_mod2"] = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )

        mock_adapter.get_quality_metrics.return_value = {"test": "metrics"}

        # Mock BaseAdapter import to avoid abstract class instantiation
        with patch(
            "lobster.core.runtime.data_manager.BaseAdapter"
        ) as mock_base_adapter:
            mock_base_instance = Mock()
            mock_base_adapter.return_value = mock_base_instance
            mock_base_instance.get_quality_metrics.return_value = {"basic": "metrics"}

            metrics = dm.get_quality_metrics()

            assert isinstance(metrics, dict)
            assert "transcriptomics_single_cell_mod1" in metrics
            assert "transcriptomics_single_cell_mod2" in metrics
            assert mock_adapter.get_quality_metrics.call_count == 2

    def test_get_quality_metrics_modality_not_found(self, temp_workspace):
        """Test getting quality metrics for non-existent modality."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        with pytest.raises(ValueError, match="Modality 'nonexistent' not found"):
            dm.get_quality_metrics("nonexistent")

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_get_quality_metrics_no_matching_adapter(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test getting quality metrics when no adapter matches."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        dm.modalities["unknown_type"] = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )

        with patch(
            "lobster.core.runtime.data_manager.BaseAdapter"
        ) as mock_base_adapter:
            mock_base_instance = Mock()
            mock_base_adapter.return_value = mock_base_instance
            mock_base_instance.get_quality_metrics.return_value = {"basic": "metrics"}

            metrics = dm.get_quality_metrics("unknown_type")

            assert metrics == {"basic": "metrics"}
            mock_base_adapter.assert_called_once()

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_validate_modalities_success(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_adapter,
    ):
        """Test validating all modalities successfully."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        # Clear existing adapters and register new ones
        dm.adapters.clear()
        dm.register_adapter("transcriptomics_single_cell", mock_adapter)

        dm.modalities["transcriptomics_single_cell_test"] = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )

        validation_result = Mock(spec=ValidationResult)
        validation_result.has_errors = False
        mock_adapter.validate.return_value = validation_result

        # Mock BaseAdapter import to avoid abstract class instantiation
        with patch(
            "lobster.core.runtime.data_manager.BaseAdapter"
        ) as mock_base_adapter:
            mock_base_instance = Mock()
            mock_base_adapter.return_value = mock_base_instance
            mock_base_instance._validate_basic_structure.return_value = Mock(
                spec=ValidationResult
            )

            results = dm.validate_modalities(strict=False)

            assert isinstance(results, dict)
            assert "transcriptomics_single_cell_test" in results
            assert results["transcriptomics_single_cell_test"] is validation_result
            mock_adapter.validate.assert_called_once()

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_validate_modalities_with_base_adapter_fallback(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test validation fallback to base adapter when no specific adapter found."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        dm.modalities["unknown_type"] = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )

        with patch(
            "lobster.core.runtime.data_manager.BaseAdapter"
        ) as mock_base_adapter:
            mock_base_instance = Mock()
            mock_base_adapter.return_value = mock_base_instance
            mock_base_instance._validate_basic_structure.return_value = Mock(
                spec=ValidationResult
            )

            results = dm.validate_modalities()

            assert "unknown_type" in results
            mock_base_adapter.assert_called_once()

    def test_match_modality_to_adapter_single_cell(self, temp_workspace):
        """Test modality name matching for single-cell data."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Test various single-cell naming patterns
        single_cell_names = [
            "single_cell_experiment",
            "sc_rnaseq_data",
            "10x_genomics_data",
            "scrna_seq_analysis",
        ]

        for name in single_cell_names:
            adapter = dm._match_modality_to_adapter(name)
            assert adapter == "transcriptomics_single_cell"

    def test_match_modality_to_adapter_bulk(self, temp_workspace):
        """Test modality name matching for bulk RNA-seq data."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        bulk_names = ["bulk_rnaseq", "bulk_transcriptomics", "rna_bulk_analysis"]

        for name in bulk_names:
            adapter = dm._match_modality_to_adapter(name)
            assert adapter == "transcriptomics_bulk"

    def test_match_modality_to_adapter_proteomics(self, temp_workspace):
        """Test modality name matching for proteomics data."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Mass spec proteomics
        ms_names = ["ms_proteomics", "mass_spec_data", "mass_spectrometry"]
        for name in ms_names:
            adapter = dm._match_modality_to_adapter(name)
            assert adapter == "proteomics_ms"

        # Affinity proteomics
        affinity_names = ["affinity_proteomics", "antibody_array", "western_blot"]
        for name in affinity_names:
            adapter = dm._match_modality_to_adapter(name)
            assert adapter == "proteomics_affinity"

    def test_match_modality_to_adapter_geo_datasets(self, temp_workspace):
        """Test modality name matching for GEO datasets."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # GEO single-cell
        geo_sc = dm._match_modality_to_adapter("geo_gse123456_single_cell")
        assert geo_sc == "transcriptomics_single_cell"

        # GEO bulk (default)
        geo_bulk = dm._match_modality_to_adapter("geo_gse789012")
        assert geo_bulk == "transcriptomics_bulk"

    def test_match_modality_to_adapter_no_match(self, temp_workspace):
        """Test modality name matching returns None for unknown patterns."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        adapter = dm._match_modality_to_adapter("completely_unknown_data_type")
        assert adapter is None


# ===============================================================================
# Workspace Management Tests
# ===============================================================================


@pytest.mark.unit
class TestWorkspaceManagement:
    """Test workspace management functionality."""

    def test_get_workspace_status(self, temp_workspace):
        """Test getting comprehensive workspace status."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        dm.modalities["test_mod"] = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)

        status = dm.get_workspace_status()

        assert isinstance(status, dict)
        assert status["workspace_path"] == str(temp_workspace)
        assert status["modalities_loaded"] == 1
        assert "test_mod" in status["modality_names"]
        assert "registered_backends" in status
        assert "registered_adapters" in status
        assert "directories" in status
        assert "modality_details" in status

    def test_get_workspace_status_with_provenance(
        self, temp_workspace, mock_provenance
    ):
        """Test workspace status includes provenance information."""
        with patch(
            "lobster.core.runtime.data_manager.ProvenanceTracker",
            return_value=mock_provenance,
        ):
            dm = DataManagerV2(workspace_path=temp_workspace, enable_provenance=True)

            status = dm.get_workspace_status()

            assert "provenance" in status
            assert status["provenance"]["n_activities"] == 0
            assert status["provenance"]["n_entities"] == 0
            assert status["provenance"]["n_agents"] == 0

    def test_clear_workspace_without_confirmation(self, temp_workspace):
        """Test workspace clearing requires confirmation."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.modalities["test_mod"] = Mock()

        with pytest.raises(
            ValueError, match="Must set confirm=True to clear workspace"
        ):
            dm.clear_workspace(confirm=False)

    def test_clear_workspace_with_confirmation(self, temp_workspace, mock_provenance):
        """Test successful workspace clearing with confirmation."""
        with patch(
            "lobster.core.runtime.data_manager.ProvenanceTracker",
            return_value=mock_provenance,
        ):
            dm = DataManagerV2(workspace_path=temp_workspace, enable_provenance=True)
            dm.modalities["test_mod"] = Mock()

            dm.clear_workspace(confirm=True)

            assert len(dm.modalities) == 0
            # Check that new provenance tracker was created
            assert dm.provenance is not None

    def test_list_workspace_files(self, temp_workspace):
        """Test listing workspace files by category."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Create some test files
        (dm.data_dir / "test_data.h5ad").write_text("test data")
        (dm.exports_dir / "test_export.zip").write_text("test export")
        (dm.cache_dir / "test_cache.tmp").write_text("test cache")

        files = dm.list_workspace_files()

        assert isinstance(files, dict)
        assert "data" in files
        assert "exports" in files
        assert "cache" in files

        assert len(files["data"]) == 1
        assert files["data"][0]["name"] == "test_data.h5ad"
        assert "size" in files["data"][0]
        assert "modified" in files["data"][0]

    def test_has_data(self, temp_workspace):
        """Test has_data method."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Initially no data
        assert dm.has_data() is False

        # Add modality
        dm.modalities["test_mod"] = Mock()
        assert dm.has_data() is True

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_auto_save_state(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad_class,
        temp_workspace,
        mock_backend,
    ):
        """Test automatic state saving."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        # Clear existing backends and register new ones
        dm.backends.clear()
        dm.register_backend("h5ad", mock_backend)

        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test_mod"] = test_data
        # tool_usage_history has been removed - provenance is tracked differently

        with patch.object(dm, "save_modality") as mock_save:
            mock_save.return_value = "/path/to/saved.h5ad"

            saved_items = dm.auto_save_state()

            assert len(saved_items) >= 1
            mock_save.assert_called()

    def test_auto_save_state_no_data(self, temp_workspace):
        """Test auto save with no data returns empty list."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        saved_items = dm.auto_save_state()

        assert isinstance(saved_items, list)
        # May contain processing log but no modality saves

    @patch("lobster.core.runtime.data_manager.MUDATA_AVAILABLE", True)
    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_to_mudata_success(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test successful conversion to MuData object."""
        with patch("lobster.core.runtime.data_manager.mudata") as mock_mudata:
            mock_mdata = Mock()
            mock_mudata.MuData.return_value = mock_mdata

            # Disable provenance to avoid Mock iteration issues
            dm = DataManagerV2(
                workspace_path=temp_workspace, auto_scan=False, enable_provenance=False
            )
            dm.modalities["rna"] = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
            dm.modalities["protein"] = ProteomicsDataFactory(
                config=SMALL_DATASET_CONFIG
            )

            result = dm.to_mudata()

            assert result is mock_mdata
            mock_mudata.MuData.assert_called_once()

    @patch("lobster.core.runtime.data_manager.MUDATA_AVAILABLE", False)
    def test_to_mudata_not_available(self, temp_workspace):
        """Test MuData conversion when MuData not available."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.modalities["test"] = Mock()

        with pytest.raises(ImportError, match="MuData is not available"):
            dm.to_mudata()

    def test_to_mudata_no_modalities(self, temp_workspace):
        """Test MuData conversion with no modalities loaded."""
        with patch("lobster.core.runtime.data_manager.MUDATA_AVAILABLE", True):
            dm = DataManagerV2(workspace_path=temp_workspace)

            with pytest.raises(ValueError, match="No modalities loaded"):
                dm.to_mudata()

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_to_mudata_specific_modalities(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test MuData conversion with specific modalities."""
        with (
            patch("lobster.core.runtime.data_manager.MUDATA_AVAILABLE", True),
            patch("lobster.core.runtime.data_manager.mudata") as mock_mudata,
        ):
            mock_mdata = Mock()
            mock_mudata.MuData.return_value = mock_mdata

            # Disable provenance to avoid Mock iteration issues
            dm = DataManagerV2(
                workspace_path=temp_workspace, auto_scan=False, enable_provenance=False
            )
            dm.modalities["rna"] = Mock()
            dm.modalities["protein"] = Mock()
            dm.modalities["other"] = Mock()

            result = dm.to_mudata(modalities=["rna", "protein"])

            # Check that only specified modalities were included
            call_args = mock_mudata.MuData.call_args[0][0]
            assert set(call_args.keys()) == {"rna", "protein"}

    def test_to_mudata_missing_modalities(self, temp_workspace):
        """Test MuData conversion with non-existent modalities."""
        with patch("lobster.core.runtime.data_manager.MUDATA_AVAILABLE", True):
            dm = DataManagerV2(workspace_path=temp_workspace)
            dm.modalities["rna"] = Mock()

            with pytest.raises(
                ValueError, match="Modalities not found: \\['nonexistent'\\]"
            ):
                dm.to_mudata(modalities=["rna", "nonexistent"])


# ===============================================================================
# Plot Management Tests
# ===============================================================================


@pytest.mark.unit
# ===============================================================================
# Plot Management Tests - REMOVED
# ===============================================================================
# Plot management tests have been replaced with comprehensive isolated tests in:
#   - tests/unit/core/test_plot_manager.py (37 tests)
#
# The plot methods have been extracted to PlotManager. To test plot functionality,
# use the isolated PlotManager tests instead of DataManagerV2 integration tests.
#
# Removed 11 tests from TestPlotManagement class.


@pytest.mark.unit
class TestLegacyCompatibility:
    """Test legacy compatibility features."""

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_set_data_dataframe(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_adapter,
    ):
        """Test legacy set_data method with DataFrame."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        # Clear existing adapters and register new ones
        dm.adapters.clear()
        dm.register_adapter("transcriptomics_single_cell", mock_adapter)

        # Create test DataFrame (high gene count -> single cell)
        test_df = pd.DataFrame(
            np.random.randint(0, 100, (50, 6000)),  # 6000 genes -> single cell
            index=[f"Cell_{i}" for i in range(50)],
            columns=[f"Gene_{i}" for i in range(6000)],
        )

        mock_adapter.from_source.return_value = SingleCellDataFactory(
            config=SMALL_DATASET_CONFIG
        )

        result = dm.set_data(test_df, metadata={"experiment": "test"})

        assert result is test_df
        assert len(dm.modalities) > 0
        assert dm.current_dataset is not None
        mock_adapter.from_source.assert_called_once()

    def test_set_data_empty_dataframe(self, temp_workspace):
        """Test set_data with empty DataFrame raises error."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        empty_df = pd.DataFrame()

        with pytest.raises(ValueError, match="DataFrame is empty"):
            dm.set_data(empty_df)

    def test_set_data_invalid_input(self, temp_workspace):
        """Test set_data with invalid input raises error."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        with pytest.raises(ValueError, match="Data must be a pandas DataFrame"):
            dm.set_data("not a dataframe")

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_set_data_different_modality_types(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_adapter,
    ):
        """Test set_data detects different modality types."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        # Clear existing adapters and register new ones
        dm.adapters.clear()

        # Set up mock adapter with proper validation results
        validation_result = Mock()
        validation_result.has_errors = False
        validation_result.has_warnings = False
        validation_result.errors = []
        validation_result.warnings = []
        mock_adapter.validate.return_value = validation_result

        # Register different adapters
        dm.register_adapter("transcriptomics_single_cell", mock_adapter)
        dm.register_adapter("transcriptomics_bulk", mock_adapter)
        dm.register_adapter("proteomics_ms", mock_adapter)

        # Create proper mock AnnData objects with required attributes
        def create_mock_adata(n_obs, n_vars):
            mock_adata = Mock()
            mock_adata.shape = (n_obs, n_vars)
            mock_adata.n_obs = n_obs
            mock_adata.n_vars = n_vars
            mock_adata.obs = pd.DataFrame(index=range(n_obs))
            mock_adata.var = pd.DataFrame(index=range(n_vars))
            mock_adata.layers = {}
            mock_adata.obsm = {}
            mock_adata.uns = {}
            return mock_adata

        # Test bulk RNA-seq (medium gene count)
        bulk_df = pd.DataFrame(np.random.randint(0, 1000, (24, 1500)))
        mock_adapter.from_source.return_value = create_mock_adata(24, 1500)
        dm.set_data(bulk_df)
        assert "legacy_bulk" in dm.modalities

        # Clear and test proteomics (low feature count)
        dm.modalities.clear()
        proteomics_df = pd.DataFrame(np.random.randn(48, 300))
        mock_adapter.from_source.return_value = create_mock_adata(48, 300)
        dm.set_data(proteomics_df)
        assert "legacy_proteomics" in dm.modalities

    def test_log_tool_usage(self, temp_workspace):
        """Test logging tool usage for reproducibility via provenance."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        dm.log_tool_usage(
            tool_name="test_tool",
            parameters={"param1": "value1", "param2": 42},
            description="Test tool execution",
        )

        # Tool usage now tracked in provenance.activities
        assert len(dm.provenance.activities) == 1
        entry = dm.provenance.activities[0]
        assert entry["type"] == "test_tool"  # "type" key instead of "tool"
        assert entry["parameters"]["param1"] == "value1"
        assert entry["description"] == "Test tool execution"
        assert "timestamp" in entry

    def test_save_processed_data_no_modalities(self, temp_workspace):
        """Test save_processed_data with no modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        result = dm.save_processed_data("test_step")

        assert result is None

    @patch("lobster.utils.file_naming.BioinformaticsFileNaming")
    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_save_processed_data_success(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad_class,
        mock_naming,
        temp_workspace,
        mock_backend,
    ):
        """Test successful processed data saving."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        # Clear existing backends and register new ones
        dm.backends.clear()
        dm.register_backend("h5ad", mock_backend)

        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test_modality"] = test_data

        mock_naming.generate_filename.return_value = "processed_data.h5ad"
        mock_naming.generate_metadata_filename.return_value = (
            "processed_data_metadata.json"
        )
        mock_naming.suggest_next_step.return_value = "clustering"

        with patch.object(dm, "save_modality") as mock_save:
            mock_save.return_value = "/path/to/saved.h5ad"

            result = dm.save_processed_data(
                processing_step="filtered", data_source="GEO", dataset_id="GSE123456"
            )

            assert result is not None
            mock_save.assert_called_once()

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_get_data_summary_current_dataset(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_adapter,
    ):
        """Test data summary for current dataset."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        # Clear existing adapters and register new ones
        dm.adapters.clear()
        dm.register_adapter("transcriptomics_single_cell", mock_adapter)

        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["current_mod"] = test_data
        dm.current_dataset = "current_mod"

        mock_adapter.get_quality_metrics.return_value = {"test": "metrics"}

        summary = dm.get_data_summary()

        assert summary["status"] == "Modality loaded"
        assert summary["modality_name"] == "current_mod"
        assert "shape" in summary
        assert "quality_metrics" in summary

    def test_get_data_summary_all_modalities(self, temp_workspace):
        """Test data summary for all modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        dm.modalities["mod1"] = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["mod2"] = BulkRNASeqDataFactory(config=SMALL_DATASET_CONFIG)

        summary = dm.get_data_summary()

        assert "modalities" in summary
        assert "mod1" in summary["modalities"]
        assert "mod2" in summary["modalities"]
        assert "total_obs" in summary
        assert "total_vars" in summary

    def test_get_data_summary_no_data(self, temp_workspace):
        """Test data summary with no data loaded."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        summary = dm.get_data_summary()

        assert summary["status"] == "No modalities loaded"

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_safe_helper_methods(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test various _get_safe_* helper methods handle edge cases."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)

        # Test with normal AnnData
        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)

        # Test shape
        shape = dm._get_safe_shape(test_data)
        assert isinstance(shape, tuple)
        assert len(shape) == 2

        # Test memory usage
        memory = dm._get_safe_memory_usage(test_data.X)
        assert isinstance(memory, str)
        assert "MB" in memory

        # Test data type info
        dtype_info = dm._get_safe_data_type_info(test_data.X)
        assert isinstance(dtype_info, str)

        # Test with mock objects - fix the expectations
        mock_adata = Mock()
        mock_adata.shape = (100, 50)
        mock_adata.X = None
        assert dm._get_safe_shape(mock_adata) == (100, 50)
        assert dm._get_safe_memory_usage(None) == "N/A (No data matrix)"
        assert dm._get_safe_data_type_info(None) == "None"

    def test_is_sparse_matrix(self, temp_workspace):
        """Test sparse matrix detection."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Test with dense array
        dense_array = np.array([[1, 2], [3, 4]])
        assert dm._is_sparse_matrix(dense_array) is False

        # Test with mock sparse matrix
        mock_sparse = Mock()
        mock_sparse.nnz = 5  # Has nnz attribute (characteristic of sparse matrices)
        assert dm._is_sparse_matrix(mock_sparse) is True


# ===============================================================================
# Machine Learning Integration Tests - REMOVED
# ===============================================================================
# ML integration tests have been replaced with comprehensive isolated tests in:
#   - packages/lobster-ml/tests/services/ml/test_ml_preparation_service.py
#
# The ML methods have been extracted to MLPreparationService. To test ML functionality,
# use the isolated service tests instead of DataManagerV2 integration tests.
#
# Removed 14 tests:
#   - test_check_ml_readiness_* (4 tests)
#   - test_prepare_ml_features_* (3 tests)
#   - test_create_ml_splits_* (2 tests)
#   - test_export_for_ml_framework_* (3 tests)
#   - test_get_ml_summary_* (2 tests)
#   - test_detect_modality_type (1 test)

# ===============================================================================
# Export & Documentation Tests
# ===============================================================================


@pytest.mark.unit
class TestExportDocumentation:
    """Test export and documentation functionality."""

    def test_get_technical_summary(self, temp_workspace):
        """Test generation of technical summary."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Add some data and history
        dm.modalities["test_mod"] = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.processing_log.append("Test processing step")

        # Use provenance system for tool tracking
        dm.log_tool_usage(
            tool_name="test_tool",
            parameters={"param1": "value1"},
            description="Test tool usage",
        )

        summary = dm.get_technical_summary()

        assert isinstance(summary, str)
        assert "DataManagerV2 Technical Summary" in summary
        assert "Loaded Modalities" in summary
        assert "Processing Log" in summary
        assert (
            "Provenance-Tracked Activities" in summary
        )  # Updated to match new implementation

    def test_get_technical_summary_empty(self, temp_workspace):
        """Test technical summary with no data."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        summary = dm.get_technical_summary()

        assert isinstance(summary, str)
        assert "DataManagerV2 Technical Summary" in summary

    @patch("zipfile.ZipFile")
    @pytest.mark.skip(
        reason="References removed plot facades - tested in test_plot_manager.py"
    )
    @patch("tempfile.TemporaryDirectory")
    @patch("lobster.core.runtime.data_manager._ensure_plotly")
    def test_create_data_package(
        self, mock_ensure_plotly, mock_temp_dir, mock_zipfile, temp_workspace
    ):
        """Test comprehensive data package creation."""
        # Mock the _ensure_plotly function to return mock go and pio modules
        mock_go = Mock()
        mock_pio = Mock()
        mock_ensure_plotly.return_value = (mock_go, mock_pio)

        # Setup mocks
        mock_temp_path = temp_workspace / "temp"
        mock_temp_path.mkdir()
        mock_temp_dir.return_value.__enter__.return_value = str(mock_temp_path)

        mock_zip = Mock()
        mock_zipfile.return_value.__enter__.return_value = mock_zip

        dm = DataManagerV2(workspace_path=temp_workspace)

        # Add test data and plots
        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        dm.modalities["test_mod"] = test_data

        fig = go.Figure()
        dm.plot_manager.add_plot(plot=fig, title="Test Plot")

        with (
            patch.object(test_data, "write_h5ad"),
            patch("pandas.DataFrame.to_csv"),
        ):
            zip_path = dm.create_data_package()

            assert isinstance(zip_path, str)
            assert zip_path.endswith(".zip")
            mock_zipfile.assert_called_once()

    def test_create_data_package_no_data_no_plots(self, temp_workspace):
        """Test data package creation with no data or plots."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        with pytest.raises(ValueError, match="No data or plots to export"):
            dm.create_data_package()

    def test_export_provenance_success(self, temp_workspace, mock_provenance):
        """Test successful provenance export."""
        with patch(
            "lobster.core.runtime.data_manager.ProvenanceTracker",
            return_value=mock_provenance,
        ):
            dm = DataManagerV2(workspace_path=temp_workspace, enable_provenance=True)

            export_path = dm.export_provenance("provenance.json")

            assert isinstance(export_path, str)
            assert export_path.endswith("provenance.json")
            mock_provenance.to_dict.assert_called_once()

    def test_export_provenance_disabled(self, temp_workspace):
        """Test provenance export when provenance is disabled."""
        dm = DataManagerV2(workspace_path=temp_workspace, enable_provenance=False)

        with pytest.raises(ValueError, match="Provenance tracking is disabled"):
            dm.export_provenance("provenance.json")

    def test_store_and_retrieve_metadata(self, temp_workspace):
        """Test metadata storage and retrieval."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        test_metadata = {
            "dataset_id": "GSE123456",
            "title": "Test Dataset",
            "organism": "Homo sapiens",
        }

        # Store metadata
        dm.store_metadata("test_dataset", test_metadata, {"validated": True})

        # Retrieve metadata
        retrieved = dm.get_stored_metadata("test_dataset")

        assert retrieved is not None
        assert retrieved["metadata"] == test_metadata
        assert retrieved["validation_result"]["validated"] is True
        assert "fetch_timestamp" in retrieved

    def test_get_stored_metadata_not_found(self, temp_workspace):
        """Test retrieving non-existent metadata."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        result = dm.get_stored_metadata("nonexistent")
        assert result is None

    def test_list_stored_datasets(self, temp_workspace):
        """Test listing stored datasets."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Initially empty
        assert dm.list_stored_datasets() == []

        # Add metadata
        dm.store_metadata("dataset1", {"test": "data1"})
        dm.store_metadata("dataset2", {"test": "data2"})

        datasets = dm.list_stored_datasets()
        assert sorted(datasets) == ["dataset1", "dataset2"]


# ===============================================================================
# Error Handling Tests
# ===============================================================================


@pytest.mark.unit
class TestErrorHandling:
    """Test error handling patterns and edge cases."""

    def test_initialization_with_invalid_workspace(self):
        """Test initialization with invalid workspace path."""
        # Test with path that cannot be created (requires permission)
        with patch("pathlib.Path.mkdir", side_effect=PermissionError("Access denied")):
            with pytest.raises(PermissionError):
                DataManagerV2(workspace_path="/root/invalid_path")

    def test_load_modality_with_adapter_exception(self, temp_workspace, mock_adapter):
        """Test modality loading when adapter raises exception."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_adapter("failing_adapter", mock_adapter)

        mock_adapter.from_source.side_effect = ValueError("Adapter failed")

        with pytest.raises(ValueError, match="Adapter failed"):
            dm.load_modality("test_mod", "source", "failing_adapter")

    def test_save_modality_with_backend_exception(self, temp_workspace, mock_backend):
        """Test modality saving when backend raises exception."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_backend("failing_backend", mock_backend)
        dm.modalities["test_mod"] = Mock()

        mock_backend.save.side_effect = IOError("Save failed")

        with pytest.raises(IOError, match="Save failed"):
            dm.save_modality("test_mod", "test.h5ad", "failing_backend")

    def test_workspace_operations_with_permission_errors(self, temp_workspace):
        """Test workspace operations handle permission errors gracefully."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Test auto_save_state with permission error
        with patch.object(
            dm, "save_modality", side_effect=PermissionError("Access denied")
        ):
            dm.modalities["test_mod"] = Mock()

            # Should not raise exception, just log error
            saved_items = dm.auto_save_state()
            # May still return items if processing log was saved

    @pytest.mark.skip(
        reason="Plot facades removed - error handling tested in test_plot_manager.py"
    )
    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_plot_operations_with_invalid_data(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test plot operations handle invalid data gracefully."""
        # SKIPPED: add_plot facade removed, error handling tested in test_plot_manager.py
        pass

    def test_quality_metrics_with_corrupted_data(self, temp_workspace, mock_adapter):
        """Test quality metrics calculation with corrupted data."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_adapter("test_adapter", mock_adapter)
        dm.modalities["corrupted_mod"] = Mock()  # Corrupted/invalid data

        mock_adapter.get_quality_metrics.side_effect = Exception("Data corrupted")

        # Should handle gracefully by falling back to base adapter
        with patch("lobster.core.runtime.data_manager.BaseAdapter") as mock_base:
            mock_base_instance = Mock()
            mock_base.return_value = mock_base_instance
            mock_base_instance.get_quality_metrics.return_value = {"basic": "metrics"}

            metrics = dm.get_quality_metrics("corrupted_mod")

            # Should fall back to base adapter
            mock_base.assert_called_once()

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_memory_handling_large_datasets(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test memory handling for large datasets."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)

        # Test memory usage calculation with proper mock that has nbytes attribute
        large_mock = Mock()
        large_mock.nbytes = 10**10  # 10GB

        memory_str = dm._get_safe_memory_usage(large_mock)
        # The function should handle the mock gracefully
        assert "MB" in memory_str or "Error calculating memory" in memory_str

    def test_concurrent_access_patterns(self, temp_workspace):
        """Test handling of concurrent access to modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Simulate concurrent modification
        dm.modalities["test_mod"] = Mock()

        # Test that operations are atomic at the Python level
        # (Real threading tests would require more complex setup)
        modalities_before = list(dm.modalities.keys())
        dm.remove_modality("test_mod")
        modalities_after = list(dm.modalities.keys())

        assert len(modalities_before) == 1
        assert len(modalities_after) == 0

    def test_cleanup_on_exceptions(self, temp_workspace):
        """Test proper cleanup when exceptions occur."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Test that failed operations don't leave partial state
        with pytest.raises(ValueError):
            dm.load_modality("test", "source", "nonexistent_adapter")

        # Should not have created partial modality
        assert "test" not in dm.modalities

    def test_validation_edge_cases(self, temp_workspace, mock_adapter):
        """Test validation with edge case data."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_adapter("test_adapter", mock_adapter)

        # Test with validation result that has both errors and warnings
        validation_result = Mock(spec=ValidationResult)
        validation_result.has_errors = True
        validation_result.has_warnings = True
        validation_result.errors = ["Critical error"]
        validation_result.warnings = ["Minor warning"]
        mock_adapter.validate.return_value = validation_result
        mock_adapter.from_source.return_value = Mock()

        with pytest.raises(ValueError, match="Validation failed.*Critical error"):
            dm.load_modality("test", "source", "test_adapter", validate=True)

    def test_file_system_edge_cases(self, temp_workspace):
        """Test file system edge cases."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Test with workspace files that are not regular files
        (dm.data_dir / "test_dir").mkdir()  # Create directory instead of file

        files = dm.list_workspace_files()

        # Should only list regular files, not directories
        assert all(
            not any(f["name"] == "test_dir" for f in category_files)
            for category_files in files.values()
        )

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_resource_cleanup_on_clear_workspace(
        self,
        mock_proteomics,
        mock_transcriptomics,
        mock_h5ad,
        temp_workspace,
        mock_provenance,
    ):
        """Test proper resource cleanup when clearing workspace."""
        with patch(
            "lobster.core.runtime.data_manager.ProvenanceTracker",
            return_value=mock_provenance,
        ):
            dm = DataManagerV2(
                workspace_path=temp_workspace, enable_provenance=True, auto_scan=False
            )

            # Add various resources
            dm.modalities["test_mod"] = Mock()
            dm.latest_plots.append({"id": "plot1", "figure": Mock()})

            # Add activity to provenance (manual since using mock)
            mock_provenance.activities.append({"type": "test", "agent": "test"})

            dm.clear_workspace(confirm=True)

            # Check all resources are properly cleared/reset
            assert len(dm.modalities) == 0
            # Plots persist through clear_workspace, so check they're still there
            assert len(dm.latest_plots) == 1
            assert dm.provenance is not None  # New provenance tracker created


# ===============================================================================
# GEO Metadata Storage Tests
# ===============================================================================


@pytest.mark.unit
class TestGEOMetadataStorage:
    """Test GEO metadata storage helper methods."""

    def test_store_geo_metadata_basic(self, temp_workspace):
        """Test basic GEO metadata storage with required fields."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        test_metadata = {
            "title": "Test Dataset",
            "summary": "Test summary",
            "samples": ["GSM123", "GSM124"],
        }

        entry = dm._store_geo_metadata(
            geo_id="GSE12345",
            metadata=test_metadata,
            stored_by="test_function",
        )

        # Verify entry structure
        assert isinstance(entry, dict)
        assert "metadata" in entry
        assert "fetch_timestamp" in entry
        assert "stored_by" in entry
        assert entry["metadata"] == test_metadata
        assert entry["stored_by"] == "test_function"

        # Verify stored in metadata_store
        assert "GSE12345" in dm.metadata_store
        assert dm.metadata_store["GSE12345"]["metadata"] == test_metadata

    def test_store_geo_metadata_with_optional_fields(self, temp_workspace):
        """Test GEO metadata storage with optional fields."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        test_metadata = {"title": "Test Dataset"}
        modality_detection = {"modality": "single_cell", "confidence": 0.95}
        strategy_config = {"raw_data_available": True}
        validation_info = {"validated": True}

        entry = dm._store_geo_metadata(
            geo_id="GSE12345",
            metadata=test_metadata,
            stored_by="test_function",
            modality_detection=modality_detection,
            strategy_config=strategy_config,
            validation_result=validation_info,
        )

        # Verify all optional fields are stored
        assert entry["modality_detection"] == modality_detection
        assert entry["strategy_config"] == strategy_config
        assert entry["validation_result"] == validation_info

    def test_store_geo_metadata_overwrites_existing(self, temp_workspace):
        """Test that storing metadata overwrites existing entry."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Store initial metadata
        dm._store_geo_metadata(
            geo_id="GSE12345",
            metadata={"old": "data"},
            stored_by="first_function",
        )

        # Store updated metadata
        new_metadata = {"new": "data"}
        entry = dm._store_geo_metadata(
            geo_id="GSE12345",
            metadata=new_metadata,
            stored_by="second_function",
        )

        # Verify metadata was updated
        assert dm.metadata_store["GSE12345"]["metadata"] == new_metadata
        assert dm.metadata_store["GSE12345"]["stored_by"] == "second_function"

    def test_get_geo_metadata_success(self, temp_workspace):
        """Test successful GEO metadata retrieval."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Store metadata first
        test_metadata = {"title": "Test Dataset"}
        dm._store_geo_metadata(
            geo_id="GSE12345",
            metadata=test_metadata,
            stored_by="test_function",
        )

        # Retrieve metadata
        retrieved = dm._get_geo_metadata("GSE12345")

        assert retrieved is not None
        assert retrieved["metadata"] == test_metadata
        assert retrieved["stored_by"] == "test_function"

    def test_get_geo_metadata_not_found(self, temp_workspace):
        """Test retrieving non-existent GEO metadata returns None."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        result = dm._get_geo_metadata("GSE_NONEXISTENT")

        assert result is None

    def test_get_geo_metadata_malformed_structure(self, temp_workspace):
        """Test retrieving malformed metadata structure."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Store malformed entry (missing 'metadata' key)
        dm.metadata_store["GSE12345"] = {
            "title": "Test Dataset",  # Wrong structure - no "metadata" wrapper
            "stored_by": "test_function",
        }

        result = dm._get_geo_metadata("GSE12345")

        # Should return None and log warning
        assert result is None

    def test_get_geo_metadata_non_dict_entry(self, temp_workspace):
        """Test retrieving non-dictionary metadata entry."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Store non-dict entry
        dm.metadata_store["GSE12345"] = "invalid_string"

        result = dm._get_geo_metadata("GSE12345")

        # Should return None and log warning
        assert result is None

    def test_metadata_storage_with_concatenation_decision(self, temp_workspace):
        """Test storing metadata with concatenation decision."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Store initial metadata
        dm._store_geo_metadata(
            geo_id="geo_gse12345",
            metadata={"title": "Test"},
            stored_by="initial_storage",
        )

        # Retrieve and add concatenation decision
        entry = dm._get_geo_metadata("geo_gse12345")
        assert entry is not None

        concatenation_info = {
            "join_strategy": "inner",
            "auto_detected": True,
        }
        entry["concatenation_decision"] = concatenation_info
        dm.metadata_store["geo_gse12345"] = entry

        # Verify concatenation decision was added
        retrieved = dm._get_geo_metadata("geo_gse12345")
        assert retrieved["concatenation_decision"] == concatenation_info

    def test_metadata_store_preserves_metadata_copy(self, temp_workspace):
        """Test that metadata is copied, not referenced."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        original_metadata = {"title": "Original"}
        dm._store_geo_metadata(
            geo_id="GSE12345",
            metadata=original_metadata,
            stored_by="test",
        )

        # Modify original
        original_metadata["title"] = "Modified"

        # Verify stored metadata is unchanged
        retrieved = dm._get_geo_metadata("GSE12345")
        assert retrieved["metadata"]["title"] == "Original"

    def test_gse282425_regression_storage_retrieval_consistency(self, temp_workspace):
        """
        CRITICAL REGRESSION TEST: GSE282425 KeyError: 'metadata' bug.

        Original bug: geo_service.py line ~1705 stored flat metadata structure,
        while line ~880 expected nested structure with "metadata" wrapper.

        This test simulates:
        1. _check_platform_compatibility storing metadata (line ~1713-1724)
        2. download_with_strategy retrieving metadata (line ~879-886)

        If this test fails, the GSE282425 bug has regressed.
        """
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)

        # === PHASE 1: Storage (simulates geo_service.py ~1713-1724) ===
        raw_metadata = {
            "title": "GSE282425 Dataset",
            "platform": "GPL24676",
            "samples": ["GSM100", "GSM101"],
            "series_type": "Expression profiling by high throughput sequencing",
        }

        modality_detection_info = {
            "modality": "single_cell_rna_seq",
            "confidence": 0.95,
            "detected_signals": ["single cell", "scRNA-seq"],
            "timestamp": "2025-01-01T00:00:00",
        }

        # This uses the FIXED code path - helper method ensures nested structure
        dm._store_geo_metadata(
            geo_id="GSE282425",
            metadata=raw_metadata,
            stored_by="_check_platform_compatibility",
            modality_detection=modality_detection_info,
        )

        # === PHASE 2: Retrieval (simulates geo_service.py ~879-886) ===
        stored_metadata_info = dm._get_geo_metadata("GSE282425")

        # CRITICAL: Verify nested structure exists (this was the bug)
        assert stored_metadata_info is not None, "Metadata not found in store"
        assert "metadata" in stored_metadata_info, (
            "REGRESSION: Missing 'metadata' key - GSE282425 bug has returned! "
            "The helper method should wrap metadata in nested structure."
        )

        # Verify retrieval works without KeyError
        cached_metadata = stored_metadata_info["metadata"]
        assert cached_metadata == raw_metadata
        assert cached_metadata["title"] == "GSE282425 Dataset"
        assert cached_metadata["platform"] == "GPL24676"

        # Verify modality detection is preserved
        assert "modality_detection" in stored_metadata_info
        assert (
            stored_metadata_info["modality_detection"]["modality"]
            == "single_cell_rna_seq"
        )

    def test_concurrent_metadata_updates_thread_safety(self, temp_workspace):
        """Test that concurrent metadata updates maintain consistency."""
        from concurrent.futures import ThreadPoolExecutor

        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)

        # Initial storage
        dm._store_geo_metadata(
            geo_id="GSE12345",
            metadata={"title": "Original"},
            stored_by="initial",
        )

        def update_metadata(update_id):
            """Simulate concurrent update."""
            entry = dm._get_geo_metadata("GSE12345")
            if entry:
                entry["update_timestamp"] = f"update_{update_id}"
                dm.metadata_store["GSE12345"] = entry
            return update_id

        # Execute concurrent updates
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(update_metadata, i) for i in range(10)]
            results = [f.result() for f in futures]

        # Verify metadata structure is still valid after concurrent updates
        entry = dm._get_geo_metadata("GSE12345")
        assert entry is not None, "Entry lost during concurrent updates"
        assert "metadata" in entry, "Nested structure corrupted by concurrent updates"
        assert entry["metadata"]["title"] == "Original"
        assert "update_timestamp" in entry  # At least one update succeeded


# ===============================================================================
# Integration and Stress Tests
# ===============================================================================


@pytest.mark.unit
class TestIntegrationScenarios:
    """Test integration scenarios and stress conditions."""

    @pytest.mark.skip(reason="References removed facades - use isolated service tests")
    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_full_workflow_single_cell_analysis(
        self,
        mock_proteomics_class,
        mock_transcriptomics_class,
        mock_h5ad_class,
        temp_workspace,
        mock_adapter,
        mock_backend,
    ):
        """Test complete single-cell analysis workflow."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)
        # Clear existing adapters/backends and register new ones
        dm.adapters.clear()
        dm.backends.clear()
        dm.register_adapter("transcriptomics_single_cell", mock_adapter)
        dm.register_backend("h5ad", mock_backend)

        # Load data
        test_data = SingleCellDataFactory(config=MEDIUM_DATASET_CONFIG)
        mock_adapter.from_source.return_value = test_data

        adata = dm.load_modality(
            "sc_data", "path/to/data.h5ad", "transcriptomics_single_cell"
        )

        # Check quality
        mock_adapter.get_quality_metrics.return_value = {
            "n_cells": 1000,
            "n_genes": 2000,
        }
        metrics = dm.get_quality_metrics("sc_data")

        # Log processing steps
        dm.log_tool_usage("quality_control", {"min_genes": 200})
        dm.log_tool_usage("normalization", {"method": "log1p"})

        # Create plots
        fig = go.Figure()
        dm.plot_manager.add_plot(fig, "QC Plot", "quality_service")

        # Save processed data
        dm.save_modality("sc_data", "processed_data.h5ad")

        # Validate workflow completion
        assert len(dm.modalities) == 1
        assert len(dm.provenance.activities) == 4  # load, QC, normalize, save
        assert len(dm.latest_plots) == 1
        mock_backend.save.assert_called_once()

    def test_multi_modal_data_integration(self, temp_workspace):
        """Test integration of multiple data modalities."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Load different modalities
        rna_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        protein_data = ProteomicsDataFactory(config=SMALL_DATASET_CONFIG)

        dm.modalities["rna"] = rna_data
        dm.modalities["protein"] = protein_data

        # Test workspace status
        status = dm.get_workspace_status()
        assert status["modalities_loaded"] == 2
        assert "rna" in status["modality_names"]
        assert "protein" in status["modality_names"]

        # Test quality assessment across modalities
        with patch.object(dm, "_match_modality_to_adapter") as mock_match:
            mock_match.return_value = None  # Force fallback to base adapter

            with patch("lobster.core.runtime.data_manager.BaseAdapter") as mock_base:
                mock_base_instance = Mock()
                mock_base.return_value = mock_base_instance
                mock_base_instance.get_quality_metrics.return_value = {
                    "basic": "metrics"
                }

                all_metrics = dm.get_quality_metrics()

                assert "rna" in all_metrics
                assert "protein" in all_metrics

    def test_large_dataset_handling(self, temp_workspace):
        """Test handling of large datasets (memory efficiency)."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Create mock large dataset
        large_data = Mock()
        large_data.shape = (50000, 20000)  # 50k cells, 20k genes
        large_data.X = Mock()
        large_data.X.nbytes = 4 * 50000 * 20000  # 4 bytes per float32
        large_data.obs = pd.DataFrame(index=range(50000))
        large_data.var = pd.DataFrame(index=range(20000))
        large_data.layers = {}
        large_data.obsm = {}
        large_data.uns = {}

        dm.modalities["large_dataset"] = large_data

        # Test that memory calculations work
        summary = dm.get_data_summary()
        assert "large_dataset" in summary["modalities"]

        # Test workspace status with large data
        status = dm.get_workspace_status()
        assert status["modality_details"]["large_dataset"]["shape"] == (50000, 20000)

    def test_error_recovery_scenarios(self, temp_workspace, mock_adapter, mock_backend):
        """Test error recovery in complex workflows."""
        dm = DataManagerV2(workspace_path=temp_workspace)
        dm.register_adapter("test_adapter", mock_adapter)
        dm.register_backend("test_backend", mock_backend)

        # Successful operation
        test_data = SingleCellDataFactory(config=SMALL_DATASET_CONFIG)
        mock_adapter.from_source.return_value = test_data
        dm.load_modality("good_data", "source", "test_adapter")

        # Failed operation should not affect existing data
        mock_adapter.from_source.side_effect = ValueError("Load failed")

        with pytest.raises(ValueError):
            dm.load_modality("bad_data", "source", "test_adapter")

        # Verify existing data is unaffected
        assert "good_data" in dm.modalities
        assert "bad_data" not in dm.modalities
        assert len(dm.modalities) == 1

    @pytest.mark.skip(reason="References removed facades - use isolated service tests")
    def test_concurrent_operation_simulation(self, temp_workspace):
        """Test simulation of concurrent operations."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Simulate multiple operations happening in sequence
        # (Real concurrency testing would require threading)

        operations = [
            lambda: dm.modalities.update({"mod1": Mock()}),
            lambda: dm.log_tool_usage("tool1", {}),
            lambda: dm.plot_manager.add_plot(go.Figure(), "Plot 1"),
            lambda: dm.modalities.update({"mod2": Mock()}),
            lambda: dm.log_tool_usage("tool2", {}),
        ]

        # Execute operations
        for op in operations:
            op()

        # Verify state consistency
        assert len(dm.modalities) == 2
        # tool_usage_history has been removed - provenance is tracked differently
        assert len(dm.latest_plots) == 1

    @patch("lobster.core.runtime.data_manager.H5ADBackend")
    @patch("lobster.core.runtime.data_manager.TranscriptomicsAdapter")
    @patch("lobster.core.runtime.data_manager.ProteomicsAdapter")
    def test_memory_pressure_handling(
        self, mock_proteomics, mock_transcriptomics, mock_h5ad, temp_workspace
    ):
        """Test behavior under memory pressure simulation."""
        dm = DataManagerV2(workspace_path=temp_workspace, auto_scan=False)

        # Add multiple datasets to simulate memory usage
        for i in range(5):
            mock_data = Mock()
            mock_data.shape = (1000, 2000)
            mock_data.X = Mock()
            mock_data.X.nbytes = 8 * 1000 * 2000  # 8 bytes per value
            # Add required attributes for AnnData objects
            mock_data.obs = pd.DataFrame(index=range(1000))
            mock_data.var = pd.DataFrame(index=range(2000))
            mock_data.layers = {}
            mock_data.obsm = {}
            mock_data.uns = {}
            dm.modalities[f"dataset_{i}"] = mock_data

        # Test that operations still work
        status = dm.get_workspace_status()
        assert status["modalities_loaded"] == 5

        # Test selective cleanup
        dm.remove_modality("dataset_0")
        assert "dataset_0" not in dm.modalities
        assert len(dm.modalities) == 4

    @pytest.mark.skip(reason="References removed facades - use isolated service tests")
    def test_long_running_session_simulation(self, temp_workspace):
        """Test behavior in long-running sessions."""
        dm = DataManagerV2(workspace_path=temp_workspace)

        # Simulate long session with many operations
        for i in range(100):
            dm.log_tool_usage(f"tool_{i}", {"param": i})

            if i % 10 == 0:  # Add plot every 10 operations
                fig = go.Figure()
                dm.plot_manager.add_plot(fig, f"Plot {i // 10}")

        # Test that history is maintained appropriately
        assert len(dm.provenance.activities) == 100
        assert len(dm.latest_plots) == 10

        # Test summary generation with extensive history
        summary = dm.get_technical_summary()
        assert "Provenance-Tracked Activities" in summary
        assert isinstance(summary, str)
        assert len(summary) > 1000  # Should be substantial


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
