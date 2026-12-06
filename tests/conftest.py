"""
Comprehensive pytest configuration and fixtures for Lobster AI testing framework.

This module provides all core fixtures, mock configurations, and test utilities
needed for testing the multi-agent bioinformatics analysis platform.

Fixture Dependency Map:
=======================

Core Environment Fixtures:
├── test_config (session-scoped base configuration)
├── temp_workspace (function-scoped isolated workspace)
│   ├── isolated_environment (complete environment isolation)
│   │   └── mock_agent_environment (agent testing with mocked LLMs)
│   ├── mock_data_manager_v2 (mocked data manager)
│   └── mock_agent_client (mocked agent client)

Data Generation Fixtures:
├── synthetic_single_cell_data (scRNA-seq test data)
├── synthetic_bulk_rnaseq_data (bulk RNA-seq test data)
├── synthetic_proteomics_data (proteomics test data)
└── mock_geo_response (GEO API response data)

Dataset Management Fixtures:
├── dataset_manager (session-scoped real dataset access)
└── datasets_dir (root directory for test datasets)

Mock Service Fixtures:
├── mock_llm_responses (mocked LLM API responses)
├── mock_geo_service (mocked GEO data service)
└── mock_external_apis (mocked external HTTP APIs)

Performance & Utilities:
├── benchmark_config (performance testing configuration)
└── test_data_registry (registry of test data descriptions)

Cleanup Fixtures:
└── cleanup_test_artifacts (session-scoped automatic cleanup)
"""

import json
import logging
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Generator
from unittest.mock import Mock

import anndata as ad
import numpy as np
import pandas as pd

pd.options.future.infer_string = False

import pytest
import responses
from faker import Faker
from pytest_mock import MockerFixture

# Suppress warnings during testing
logging.getLogger("scanpy").setLevel(logging.ERROR)
logging.getLogger("anndata").setLevel(logging.ERROR)
logging.getLogger("matplotlib").setLevel(logging.ERROR)
logging.getLogger("docling_core.transforms").setLevel(logging.ERROR)

# Initialize faker for generating test data
fake = Faker()
Faker.seed(42)  # For reproducible test data

# Test constants
TEST_WORKSPACE_PREFIX = "lobster_test_"
DEFAULT_TEST_TIMEOUT = 300
MOCK_API_BASE_URL = "https://api.mock-lobster.test"

# Configure pytest plugins
pytest_plugins = [
    "pytest_mock",
    # "pytest_benchmark",  # Optional: uncomment if pytest-benchmark is installed
    # "pytest_html",  # Optional: uncomment if pytest-html is installed
]


# ==============================================================================
# Pytest Configuration Hooks
# ==============================================================================


@pytest.fixture(params=[False, True], ids=["infer_string_off", "infer_string_on"])
def pandas_infer_string(request):
    """Run a test under both pandas string-inference regimes.

    This module pins ``pd.options.future.infer_string = False`` at import so the
    4800+ existing string fixtures keep producing ``object`` dtype — which is
    also why the ``StringDtype`` / pandas-3 ``str`` corruption paths were never
    exercised. A test that must see both regimes requests this fixture: it runs
    once with the option off (``object``) and once on (``string``/``str``),
    restoring the previous value on teardown so no other test is affected.
    """
    previous = pd.options.future.infer_string
    pd.options.future.infer_string = request.param
    try:
        yield request.param
    finally:
        pd.options.future.infer_string = previous


def pytest_addoption(parser):
    """Register test-suite command-line switches."""
    parser.addoption(
        "--runreal",
        action="store_true",
        default=False,
        help="run tests marked real_api against external services",
    )


def pytest_configure(config):
    """Configure pytest with custom markers and settings.

    NOTE: Most markers are defined in pyproject.toml [tool.pytest.ini_options].
    Only dynamic/test-framework-internal markers are registered here to avoid
    duplicate registration warnings under --strict-markers.
    """
    # no_auto_config is a framework-internal marker used by auto_mock_provider_config
    # and is not part of pyproject.toml's public marker list.
    config.addinivalue_line(
        "markers", "no_auto_config: skip automatic provider configuration for this test"
    )
    config.addinivalue_line(
        "markers", "prod_validation: resource-heavy local stress tests (opt-in)"
    )
    config.addinivalue_line(
        "markers", "nexus_e2e: resource-heavy local end-to-end stress tests (opt-in)"
    )


def pytest_collection_modifyitems(config, items):
    """Automatically mark tests based on their location."""
    run_real_api = config.getoption("--runreal") or os.getenv(
        "LOBSTER_RUN_REAL_API", ""
    ).lower() in {"1", "true", "yes"}
    skip_real_api = pytest.mark.skip(
        reason=(
            "real_api test skipped by default; pass --runreal or set "
            "LOBSTER_RUN_REAL_API=1"
        )
    )

    for item in items:
        # Auto-mark based on test path
        if "unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        elif "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        elif "system" in str(item.fspath):
            item.add_marker(pytest.mark.system)
        elif "performance" in str(item.fspath):
            item.add_marker(pytest.mark.performance)

        if "real_api" in item.keywords and not run_real_api:
            item.add_marker(skip_real_api)


# ==============================================================================
# Core Infrastructure Fixtures
# ==============================================================================


@pytest.fixture(scope="session")
def test_config() -> Dict[str, Any]:
    """Global test configuration shared across all tests.

    Provides consistent configuration values for test execution including
    workspace prefixes, timeouts, and synthetic data generation parameters.

    Returns:
        Dict[str, Any]: Configuration dictionary with the following keys:
            - workspace_prefix: Prefix for temporary test workspaces
            - timeout: Default test timeout in seconds (300s)
            - mock_api_url: Base URL for mocked API endpoints
            - enable_logging: Whether to enable logging during tests
            - cleanup_workspaces: Whether to cleanup workspaces after tests
            - synthetic_data_seed: Random seed for reproducible synthetic data (42)
            - default_cell_count: Default number of cells for scRNA-seq data (1000)
            - default_gene_count: Default number of genes/features (2000)

    Example:
        >>> def test_workspace_setup(test_config):
        ...     assert test_config["synthetic_data_seed"] == 42
        ...     assert test_config["default_cell_count"] == 1000
    """
    return {
        "workspace_prefix": TEST_WORKSPACE_PREFIX,
        "timeout": DEFAULT_TEST_TIMEOUT,
        "mock_api_url": MOCK_API_BASE_URL,
        "enable_logging": False,
        "cleanup_workspaces": True,
        "synthetic_data_seed": 42,
        "default_cell_count": 1000,
        "default_gene_count": 2000,
    }


@pytest.fixture(scope="function")
def temp_workspace(test_config: Dict[str, Any]) -> Generator[Path, None, None]:
    """Create isolated temporary workspace for each test.

    Creates a temporary directory with standard Lobster workspace structure
    (data/, exports/, cache/) and automatically cleans it up after the test.

    Args:
        test_config: Global test configuration fixture

    Yields:
        Path: Path to temporary workspace directory

    Example:
        >>> def test_file_operations(temp_workspace):
        ...     data_file = temp_workspace / "data" / "test.h5ad"
        ...     data_file.write_text("test data")
        ...     assert data_file.exists()
    """
    workspace_path = Path(tempfile.mkdtemp(prefix=test_config["workspace_prefix"]))

    # Create standard workspace structure
    (workspace_path / "data").mkdir(exist_ok=True)
    (workspace_path / "exports").mkdir(exist_ok=True)
    (workspace_path / "cache").mkdir(exist_ok=True)

    try:
        yield workspace_path
    finally:
        # Cleanup workspace after test
        if test_config["cleanup_workspaces"] and workspace_path.exists():
            shutil.rmtree(workspace_path, ignore_errors=True)


@pytest.fixture(scope="function")
def isolated_environment(
    temp_workspace: Path, monkeypatch
) -> Generator[Path, None, None]:
    """Create completely isolated environment for testing.

    Provides full environment isolation by:
    - Setting temp_workspace as current working directory
    - Mocking all required API keys (OpenAI, AWS Bedrock, NCBI, Anthropic)
    - Ensuring no real API calls or file system pollution

    Args:
        temp_workspace: Temporary workspace path fixture
        monkeypatch: Pytest monkeypatch fixture for environment modification

    Yields:
        Path: Path to isolated workspace (same as temp_workspace)

    Example:
        >>> def test_with_isolation(isolated_environment):
        ...     # All API keys are mocked, safe to test API code
        ...     assert os.getenv("ANTHROPIC_API_KEY") == "test-anthropic-key"
        ...     # Working directory is isolated
        ...     assert Path.cwd() == isolated_environment
    """
    # Set temporary workspace as working directory
    original_cwd = os.getcwd()
    monkeypatch.chdir(temp_workspace)

    # Mock environment variables
    test_env = {
        "LOBSTER_WORKSPACE": str(temp_workspace),
        "AWS_BEDROCK_ACCESS_KEY": "test-aws-access-key",
        "AWS_BEDROCK_SECRET_ACCESS_KEY": "test-aws-secret-key",  # nosec B105 # Fake test credential.
        "NCBI_API_KEY": "test-ncbi-key",
        "ANTHROPIC_API_KEY": "test-anthropic-key",
    }

    for key, value in test_env.items():
        monkeypatch.setenv(key, value)

    yield temp_workspace

    # Restore original working directory
    os.chdir(original_cwd)


@pytest.fixture(scope="function")
def mock_agent_environment(
    isolated_environment: Path, mocker: MockerFixture
) -> Dict[str, Any]:
    """Complete agent testing environment with mocked LLMs and settings.

    This fixture provides a unified environment for testing all agents with:
    - Mocked settings that return test API keys
    - Mocked LLM creation to prevent real API calls
    - Mocked ConfigResolver for provider resolution
    - Isolated workspace and environment variables
    - Mocked agent configurator for consistent agent behavior

    Args:
        isolated_environment: Isolated environment fixture
        mocker: Pytest-mock fixture for patching

    Returns:
        Dict[str, Any]: Environment dictionary containing:
            - workspace: Path to isolated workspace
            - settings: Mocked settings instance
            - llm: Mocked LLM instance
            - agent_config: Mocked agent configurator
            - config_resolver: Mocked ConfigResolver instance

    Example:
        >>> def test_agent(mock_agent_environment):
        ...     workspace = mock_agent_environment["workspace"]
        ...     llm = mock_agent_environment["llm"]
        ...     # Test agent logic without real API calls
        ...     assert workspace.exists()
    """
    # Mock the settings to ensure they use our test environment
    mock_settings = mocker.patch("lobster.config.settings.get_settings")
    mock_settings_instance = Mock()
    mock_settings_instance.AWS_BEDROCK_ACCESS_KEY = "test-aws-access-key"
    mock_settings_instance.AWS_BEDROCK_SECRET_ACCESS_KEY = "test-aws-secret-key"  # nosec B105 # Fake credential on a mocked settings object.
    mock_settings_instance.ANTHROPIC_API_KEY = "test-anthropic-key"
    mock_settings_instance.NCBI_API_KEY = "test-ncbi-key"
    mock_settings_instance.llm_provider = "anthropic"
    mock_settings.return_value = mock_settings_instance

    # Mock ConfigResolver.get_instance() to return a mock with proper methods
    mock_resolver_instance = Mock()
    mock_resolver_instance.resolve_provider.return_value = ("anthropic", "env")
    mock_resolver_instance.resolve_model.return_value = ("claude-sonnet-4", "default")

    mock_get_instance = mocker.patch(
        "lobster.core.config_resolver.ConfigResolver.get_instance"
    )
    mock_get_instance.return_value = mock_resolver_instance

    from lobster.config import llm_factory

    original_create_llm = llm_factory.create_llm
    # Mock LLM creation to prevent any real API calls
    mock_llm = Mock()
    mock_llm.with_config.return_value = mock_llm
    mock_create_llm = mocker.patch("lobster.config.llm_factory.create_llm")
    mock_create_llm.return_value = mock_llm

    try:
        yield {
            "workspace": isolated_environment,
            "settings": mock_settings_instance,
            "llm": mock_llm,
            "config_resolver": mock_resolver_instance,
        }
    finally:
        _restore_llm_import_aliases(mock_create_llm, original_create_llm)


def _restore_llm_import_aliases(mocked, original):
    """Undo exact aliases imported during a mock fixture, without importing code.

    Restoring only the source attribute leaves `from ... import create_llm`
    references in freshly imported consumers pointing at an expired test mock.
    Do not overwrite unrelated replacements or pre-load consumers to hide this.
    """
    for name, module in tuple(sys.modules.items()):
        if name.startswith("lobster.") and isinstance(module, ModuleType):
            for attribute, value in tuple(vars(module).items()):
                if value is mocked:
                    setattr(module, attribute, original)


@pytest.fixture(
    scope="function", autouse=False
)  # Apply explicitly or via directory-level conftest
def auto_mock_provider_config(
    request, monkeypatch, mocker: MockerFixture
) -> Dict[str, Any]:
    """Mock provider configuration to prevent real API calls during tests.

    This fixture patches ConfigResolver and LLMFactory so tests never hit
    real API endpoints. It is NOT autouse globally — it is activated for all
    unit tests via tests/unit/conftest.py, and can be applied explicitly to
    individual tests outside that directory.

    Tests can opt-out using @pytest.mark.no_auto_config marker.

    Args:
        request: Pytest request fixture (for checking markers)
        monkeypatch: Pytest monkeypatch fixture
        mocker: Pytest-mock fixture for patching

    Returns:
        Dict[str, Any]: Provider configuration containing:
            - provider: Provider name ("anthropic")
            - model: Model name ("claude-sonnet-4")
            - config_resolver: Mocked ConfigResolver instance
            - llm: Mocked LLM instance
    """
    # Skip if test is marked with no_auto_config
    if "no_auto_config" in request.keywords:
        yield {}
        return
    # Set environment variable to enable provider
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("LOBSTER_LLM_PROVIDER", "anthropic")

    # Mock ConfigResolver.get_instance() to return a mock with proper methods
    mock_resolver_instance = Mock()
    mock_resolver_instance.resolve_provider.return_value = ("anthropic", "env")
    mock_resolver_instance.resolve_model.return_value = ("claude-sonnet-4", "default")
    mock_resolver_instance.resolve_profile.return_value = ("production", "default")
    mock_resolver_instance.is_configured.return_value = True

    mock_get_instance = mocker.patch(
        "lobster.core.config_resolver.ConfigResolver.get_instance"
    )
    mock_get_instance.return_value = mock_resolver_instance

    from lobster.config import llm_factory

    original_create_llm = llm_factory.create_llm
    # Mock LLM creation to prevent any real API calls
    mock_llm = Mock()
    mock_llm.with_config.return_value = mock_llm
    mock_llm.invoke.return_value = Mock(content="Mock LLM response")
    mock_create_llm = mocker.patch("lobster.config.llm_factory.create_llm")
    mock_create_llm.return_value = mock_llm

    # Also mock LLMFactory.create_llm directly
    mock_factory_create = mocker.patch(
        "lobster.config.llm_factory.LLMFactory.create_llm"
    )
    mock_factory_create.return_value = mock_llm

    try:
        yield {
            "provider": "anthropic",
            "model": "claude-sonnet-4",
            "config_resolver": mock_resolver_instance,
            "llm": mock_llm,
        }
    finally:
        _restore_llm_import_aliases(mock_create_llm, original_create_llm)


@pytest.fixture(scope="function")
def mock_provider_config(auto_mock_provider_config) -> Dict[str, Any]:
    """Legacy fixture that delegates to auto_mock_provider_config.

    This fixture exists for backward compatibility with tests that
    explicitly request mock_provider_config. It simply returns the
    auto-configured mocks from auto_mock_provider_config.

    Args:
        auto_mock_provider_config: Auto-configured provider mocks

    Returns:
        Dict[str, Any]: Provider configuration (same as auto_mock_provider_config)

    Example:
        >>> def test_agent_creation(mock_provider_config, mock_data_manager):
        ...     # Provider is configured, agent creation will succeed
        ...     agent = data_expert(mock_data_manager)
        ...     assert agent is not None
    """
    return auto_mock_provider_config


@pytest.fixture(scope="session", autouse=True)
def configure_ssl_for_tests():
    """Configure SSL certificate handling for test environment.

    Disables SSL verification for external API calls during testing to prevent
    CERTIFICATE_VERIFY_FAILED errors when hitting NCBI/PubMed/GEO APIs.

    This fixture:
    - Runs automatically for all tests (autouse=True)
    - Only affects test environment (not production code)
    - Restores default SSL context after test session

    Applies to tests marked with @pytest.mark.real_api that make actual
    network calls to external services.

    Note: This is test-only configuration. Production code should use proper
    SSL certificate validation via certifi or system certificates.

    Yields:
        None: SSL context is modified, then restored after tests

    Example:
        This runs automatically, no explicit usage needed:
        >>> @pytest.mark.real_api
        ... def test_pubmed_api():
        ...     # SSL verification is disabled for this test
        ...     # No CERTIFICATE_VERIFY_FAILED errors
        ...     pass
    """
    import ssl

    # Save the original SSL context factory
    original_https_context = ssl._create_default_https_context

    # Set unverified context for test environment
    ssl._create_default_https_context = ssl._create_unverified_context

    yield

    # Restore original SSL context after tests
    ssl._create_default_https_context = original_https_context


@pytest.fixture(scope="session")
def dataset_manager():
    """
    Provide DatasetManager instance for all tests.

    This fixture gives tests access to all configured datasets via
    hierarchical paths and tag-based queries.

    Usage:
        def test_example(dataset_manager):
            # Path-based access
            path = dataset_manager.get('single_cell/clustering/10x_chromium/GSE132044')

            # Metadata retrieval
            metadata = dataset_manager.get_metadata('single_cell/clustering/10x_chromium/GSE132044')

            # Tag-based queries
            transpose_tests = dataset_manager.list_by_tag('transpose_correctness')

            # Type-based queries
            bulk_datasets = dataset_manager.list_by_type('bulk_rnaseq')
    """
    from tests.fixtures.datasets.dataset_manager import get_dataset_manager

    return get_dataset_manager()


@pytest.fixture
def datasets_dir(dataset_manager) -> Path:
    """Root directory containing all test datasets.

    Provided for backward compatibility with tests that need direct path access.
    Use dataset_manager fixture for hierarchical and tag-based dataset access.

    Args:
        dataset_manager: Dataset manager fixture

    Returns:
        Path: Root directory path to test datasets

    Example:
        >>> def test_dataset_path(datasets_dir):
        ...     assert datasets_dir.exists()
        ...     assert (datasets_dir / "single_cell").exists()
    """
    return dataset_manager.datasets_dir


# ==============================================================================
# Mock Data Generation Fixtures
# ==============================================================================


@pytest.fixture(scope="function")
def synthetic_single_cell_data(test_config: Dict[str, Any]) -> ad.AnnData:
    """Generate realistic synthetic single-cell RNA-seq data.

    Creates an AnnData object with realistic single-cell RNA-seq characteristics:
    - Negative binomial count distribution (simulates biological variation)
    - 70% sparsity (typical for scRNA-seq)
    - Cell type annotations and batch metadata
    - QC metrics (total_counts, n_genes_by_counts, pct_counts_mt)

    Args:
        test_config: Global test configuration with data generation parameters

    Returns:
        ad.AnnData: Synthetic scRNA-seq dataset with:
            - X: Sparse count matrix (default: 1000 cells x 2000 genes)
            - obs: Cell metadata (cell_type, batch, QC metrics)
            - var: Gene metadata (gene_ids, chromosome, feature_types)

    Example:
        >>> def test_clustering(synthetic_single_cell_data):
        ...     adata = synthetic_single_cell_data
        ...     assert adata.shape == (1000, 2000)
        ...     assert "cell_type" in adata.obs.columns
        ...     assert adata.X.min() >= 0  # Non-negative counts
    """
    n_obs = test_config["default_cell_count"]
    n_vars = test_config["default_gene_count"]

    # Set random seed for reproducibility
    np.random.seed(test_config["synthetic_data_seed"])

    # Generate count matrix with negative binomial distribution
    # Simulate realistic single-cell count distributions
    X = np.random.negative_binomial(n=5, p=0.3, size=(n_obs, n_vars)).astype(np.float32)

    # Add some zeros to make it realistic (sparse)
    zero_mask = np.random.random((n_obs, n_vars)) < 0.7
    X[zero_mask] = 0

    # Create gene names
    var_names = [f"Gene_{i:04d}" for i in range(n_vars)]

    # Create cell barcodes
    obs_names = [f"Cell_{fake.uuid4()[:8]}" for _ in range(n_obs)]

    # Create AnnData object
    adata = ad.AnnData(
        X=X, var=pd.DataFrame(index=var_names), obs=pd.DataFrame(index=obs_names)
    )

    # Add realistic metadata
    adata.var["gene_ids"] = [f"ENSG{i:011d}" for i in range(n_vars)]
    adata.var["feature_types"] = ["Gene Expression"] * n_vars
    adata.var["chromosome"] = np.random.choice(
        [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"], size=n_vars
    )

    # Add cell metadata
    adata.obs["total_counts"] = np.array(X.sum(axis=1))
    adata.obs["n_genes_by_counts"] = np.array((X > 0).sum(axis=1))
    adata.obs["pct_counts_mt"] = np.random.uniform(
        0, 30, n_obs
    )  # Mitochondrial gene percentage
    adata.obs["pct_counts_ribo"] = np.random.uniform(
        0, 50, n_obs
    )  # Ribosomal gene percentage

    # Add simulated cell types
    cell_types = ["T_cell", "B_cell", "NK_cell", "Monocyte", "Dendritic_cell"]
    adata.obs["cell_type"] = np.random.choice(cell_types, size=n_obs)

    # Add batch information
    adata.obs["batch"] = np.random.choice(["Batch1", "Batch2", "Batch3"], size=n_obs)

    return adata


@pytest.fixture(scope="function")
def synthetic_bulk_rnaseq_data(test_config: Dict[str, Any]) -> ad.AnnData:
    """Generate realistic synthetic bulk RNA-seq data.

    Creates an AnnData object with typical bulk RNA-seq experiment structure:
    - Higher counts than single-cell (negative binomial n=20)
    - Balanced experimental design (12 treatment, 12 control)
    - Batch effects (2 batches)
    - Biological covariates (sex, age)

    Args:
        test_config: Global test configuration with data generation parameters

    Returns:
        ad.AnnData: Synthetic bulk RNA-seq dataset with:
            - X: Count matrix (24 samples x 2000 genes)
            - obs: Sample metadata (condition, batch, sex, age)
            - var: Gene metadata (gene_ids, gene_name, biotype)

    Example:
        >>> def test_differential_expression(synthetic_bulk_rnaseq_data):
        ...     adata = synthetic_bulk_rnaseq_data
        ...     assert adata.shape == (24, 2000)
        ...     assert adata.obs["condition"].value_counts()["Treatment"] == 12
        ...     assert "protein_coding" in adata.var["biotype"].values
    """
    n_obs = 24  # Typical sample count for bulk RNA-seq
    n_vars = test_config["default_gene_count"]

    np.random.seed(test_config["synthetic_data_seed"])

    # Generate count matrix with higher counts than single-cell
    X = np.random.negative_binomial(n=20, p=0.1, size=(n_obs, n_vars)).astype(
        np.float32
    )

    # Create sample and gene names
    obs_names = [f"Sample_{i:02d}" for i in range(n_obs)]
    var_names = [f"Gene_{i:04d}" for i in range(n_vars)]

    adata = ad.AnnData(
        X=X, obs=pd.DataFrame(index=obs_names), var=pd.DataFrame(index=var_names)
    )

    # Add realistic bulk RNA-seq metadata
    adata.var["gene_ids"] = [f"ENSG{i:011d}" for i in range(n_vars)]
    adata.var["gene_name"] = [f"GENE{i}" for i in range(n_vars)]
    adata.var["biotype"] = np.random.choice(
        ["protein_coding", "lncRNA", "miRNA", "pseudogene"],
        size=n_vars,
        p=[0.7, 0.15, 0.05, 0.1],
    )

    # Add sample metadata
    adata.obs["condition"] = ["Treatment"] * 12 + ["Control"] * 12
    adata.obs["batch"] = (["Batch1"] * 6 + ["Batch2"] * 6) * 2
    adata.obs["sex"] = np.random.choice(["M", "F"], size=n_obs)
    adata.obs["age"] = np.random.randint(20, 80, size=n_obs)

    return adata


@pytest.fixture(scope="function")
def synthetic_proteomics_data(test_config: Dict[str, Any]) -> ad.AnnData:
    """Generate realistic synthetic proteomics data.

    Creates an AnnData object with typical proteomics characteristics:
    - Log-normal intensity distribution (mass spec output)
    - 20% missing values (common in proteomics)
    - Three-condition experimental design (Disease/Healthy/Control)
    - Multiple tissue types and batch structure

    Args:
        test_config: Global test configuration with data generation parameters

    Returns:
        ad.AnnData: Synthetic proteomics dataset with:
            - X: Intensity matrix with NaN values (48 samples x 500 proteins)
            - obs: Sample metadata (condition, tissue, batch)
            - var: Protein metadata (protein_ids, protein_names, molecular_weight)

    Example:
        >>> def test_proteomics_normalization(synthetic_proteomics_data):
        ...     adata = synthetic_proteomics_data
        ...     assert adata.shape == (48, 500)
        ...     assert adata.obs["condition"].nunique() == 3
        ...     # Check for missing values (realistic for proteomics)
        ...     assert np.isnan(adata.X).sum() > 0
    """
    n_obs = 48  # Typical proteomics sample count
    n_vars = 500  # Typical protein count

    np.random.seed(test_config["synthetic_data_seed"])

    # Generate intensity matrix with log-normal distribution
    X = np.random.lognormal(mean=10, sigma=2, size=(n_obs, n_vars)).astype(np.float32)

    # Add missing values (common in proteomics)
    missing_mask = np.random.random((n_obs, n_vars)) < 0.2
    X[missing_mask] = np.nan

    obs_names = [f"Sample_{i:03d}" for i in range(n_obs)]
    var_names = [f"Protein_{i:03d}" for i in range(n_vars)]

    adata = ad.AnnData(
        X=X, obs=pd.DataFrame(index=obs_names), var=pd.DataFrame(index=var_names)
    )

    # Add protein metadata
    adata.var["protein_ids"] = [f"P{i:05d}" for i in range(n_vars)]
    adata.var["protein_names"] = [f"PROT{i}" for i in range(n_vars)]
    adata.var["molecular_weight"] = np.random.uniform(10, 200, n_vars)

    # Add sample metadata
    adata.obs["condition"] = ["Disease"] * 16 + ["Healthy"] * 16 + ["Control"] * 16
    adata.obs["tissue"] = np.random.choice(["Brain", "Liver", "Kidney"], size=n_obs)
    adata.obs["batch"] = np.random.choice(
        ["Batch1", "Batch2", "Batch3", "Batch4"], size=n_obs
    )

    return adata


@pytest.fixture(scope="function")
def mock_geo_response() -> Dict[str, Any]:
    """Generate mock GEO dataset response.

    Provides realistic GEO dataset metadata structure for testing GEO
    data provider and download functionality without making real API calls.

    Returns:
        Dict[str, Any]: Mock GEO response with structure:
            - gse_id: GEO series ID
            - title: Dataset title
            - summary: Dataset description
            - organism: Source organism
            - platform: Sequencing/array platform
            - samples: List of sample metadata dictionaries
            - supplementary_files: List of downloadable file names

    Example:
        >>> def test_geo_parser(mock_geo_response):
        ...     assert mock_geo_response["gse_id"] == "GSE123456"
        ...     assert len(mock_geo_response["samples"]) == 2
        ...     assert "matrix.mtx.gz" in mock_geo_response["supplementary_files"][0]
    """
    return {
        "gse_id": "GSE123456",
        "title": "Test Single-Cell RNA-seq Dataset",
        "summary": "This is a synthetic dataset for testing purposes",
        "organism": "Homo sapiens",
        "platform": "GPL24676",
        "samples": [
            {
                "gsm_id": "GSM1234567",
                "title": "Sample 1",
                "characteristics": {
                    "cell type": "T cell",
                    "tissue": "PBMC",
                    "treatment": "Control",
                },
            },
            {
                "gsm_id": "GSM1234568",
                "title": "Sample 2",
                "characteristics": {
                    "cell type": "B cell",
                    "tissue": "PBMC",
                    "treatment": "Treatment",
                },
            },
        ],
        "supplementary_files": [
            "GSE123456_matrix.mtx.gz",
            "GSE123456_features.tsv.gz",
            "GSE123456_barcodes.tsv.gz",
        ],
    }


# ==============================================================================
# Core Component Mocks
# ==============================================================================


@pytest.fixture(scope="function")
def mock_data_manager_v2(temp_workspace: Path) -> Mock:
    """Mock DataManagerV2 with realistic behavior.

    Provides a fully mocked DataManagerV2 instance with working methods
    for testing agents and services without real data persistence.

    Args:
        temp_workspace: Temporary workspace path fixture

    Returns:
        Mock: Mocked DataManagerV2 with functional methods:
            - modalities: Dict of loaded datasets
            - metadata_store: Dict of dataset metadata
            - latest_plots: List of generated plot data
            - tool_usage_history: List of tool usage records
            - list_modalities(): Returns available dataset names
            - get_modality(name): Returns dataset by name
            - add_modality(name, data): Adds new dataset
            - remove_modality(name): Removes dataset
            - save_modality(): Persists dataset (mocked)
            - load_modality(): Loads dataset (mocked)
            - export_workspace(): Exports workspace (mocked)

    Example:
        >>> def test_data_operations(mock_data_manager_v2, synthetic_single_cell_data):
        ...     mock_data_manager_v2.add_modality("test_data", synthetic_single_cell_data)
        ...     assert "test_data" in mock_data_manager_v2.list_modalities()
        ...     data = mock_data_manager_v2.get_modality("test_data")
        ...     assert data is not None
    """
    mock_dm = Mock()

    # Mock basic properties
    mock_dm.workspace_path = temp_workspace
    mock_dm.modalities = {}
    mock_dm.metadata_store = {}
    mock_dm.latest_plots = []
    mock_dm.tool_usage_history = []

    # Mock methods
    mock_dm.list_modalities.return_value = list(mock_dm.modalities.keys())
    mock_dm.get_modality.side_effect = lambda name: mock_dm.modalities.get(name)
    mock_dm.add_modality.side_effect = lambda name, data: mock_dm.modalities.update(
        {name: data}
    )
    mock_dm.remove_modality.side_effect = lambda name: mock_dm.modalities.pop(
        name, None
    )

    # Mock file operations
    mock_dm.save_modality.return_value = True
    mock_dm.load_modality.return_value = True
    mock_dm.export_workspace.return_value = temp_workspace / "export.zip"

    return mock_dm


@pytest.fixture(scope="function")
def mock_agent_client(temp_workspace: Path) -> Mock:
    """Mock AgentClient for testing agent interactions.

    Provides a mocked AgentClient for testing CLI commands and client
    behavior without running the full LangGraph agent system.

    Args:
        temp_workspace: Temporary workspace path fixture

    Returns:
        Mock: Mocked AgentClient with methods:
            - session_id: Unique test session identifier
            - workspace_path: Path to workspace
            - query(user_input, stream): Execute query (returns mock response)
            - get_status(): Get session status (returns mock status)

    Example:
        >>> def test_client_query(mock_agent_client):
        ...     response = mock_agent_client.query("analyze my data")
        ...     assert response["success"] is True
        ...     assert "Mock response" in response["response"]
    """
    mock_client = Mock()

    # Mock basic properties
    mock_client.session_id = f"test_session_{fake.uuid4()[:8]}"
    mock_client.workspace_path = temp_workspace

    # Mock query method with realistic responses
    def mock_query(user_input: str, stream: bool = False):
        return {
            "success": True,
            "response": f"Mock response to: {user_input[:50]}...",
            "agent_used": "supervisor_agent",
            "execution_time": 1.23,
            "tools_used": ["list_available_modalities"],
        }

    mock_client.query.side_effect = mock_query

    # Mock status method
    mock_client.get_status.return_value = {
        "session_id": mock_client.session_id,
        "workspace_path": str(temp_workspace),
        "active_modalities": 0,
        "total_interactions": 0,
        "last_activity": datetime.now().isoformat(),
    }

    return mock_client


@pytest.fixture(scope="function")
def mock_llm_responses(mocker: MockerFixture) -> Mock:
    """Mock LLM API responses for consistent agent testing.

    Mocks Anthropic (direct) and AWS Bedrock API calls to prevent real API usage
    during testing. Returns consistent, predictable responses for each agent.

    Args:
        mocker: Pytest-mock fixture for patching

    Returns:
        Mock: Mocked Anthropic client with predefined agent responses

    Example:
        >>> def test_llm_integration(mock_llm_responses):
        ...     # LLM calls are automatically mocked
        ...     # Test code that would normally call OpenAI/Bedrock
        ...     assert mock_llm_responses.called
    """
    mock_responses = {
        "supervisor": "I understand your request. Let me delegate this to the appropriate expert agent.",
        "data_expert": "I can help you load and analyze your dataset. Let me check the data format.",
        "singlecell_expert": "I'll perform single-cell RNA-seq analysis including QC, normalization, and clustering.",
        "research_agent": "I can search for relevant datasets and literature for your research question.",
    }

    # Mock Anthropic API calls
    mock_anthropic = mocker.patch("langchain_anthropic.ChatAnthropic")
    mock_anthropic_instance = mock_anthropic.return_value
    mock_anthropic_instance.invoke.return_value = Mock(
        content=mock_responses["supervisor"]
    )

    # Mock AWS Bedrock calls
    mock_bedrock = mocker.patch("boto3.client")
    mock_bedrock.return_value.invoke_model.return_value = {
        "body": Mock(
            read=lambda: json.dumps(
                {"content": [{"text": mock_responses["supervisor"]}]}
            ).encode()
        )
    }

    return mock_anthropic_instance


# ==============================================================================
# External Service Mocks
# ==============================================================================


@pytest.fixture(scope="function")
def mock_geo_service(mocker: MockerFixture) -> Mock:
    """Mock GEO service for testing data download.

    Provides a fully mocked GEO data service to test download workflows
    without making real network requests to NCBI GEO servers.

    Args:
        mocker: Pytest-mock fixture for patching

    Returns:
        Mock: Mocked GEOService with methods:
            - download_gse(): Returns success status and mock download info
            - get_gse_metadata(): Returns mock GEO metadata

    Example:
        >>> def test_geo_download(mock_geo_service):
        ...     result = mock_geo_service.download_gse("GSE123456")
        ...     assert result["success"] is True
        ...     assert result["gse_id"] == "GSE123456"
    """
    mock_service = Mock()

    # Mock successful download
    mock_service.download_gse.return_value = {
        "success": True,
        "gse_id": "GSE123456",
        "files_downloaded": 3,
        "local_path": "/mock/path/GSE123456",
    }

    # Mock GEO metadata fetch
    mock_service.get_gse_metadata.return_value = {
        "gse_id": "GSE123456",
        "title": "Test Dataset",
        "organism": "Homo sapiens",
        "sample_count": 24,
        "platform": "GPL24676",
    }

    return mock_service


@pytest.fixture(scope="function")
def mock_external_apis() -> Generator[responses.RequestsMock, None, None]:
    """Mock external API calls using responses library.

    Provides mocked HTTP responses for external APIs including NCBI, PubMed,
    and GEO services. Uses the `responses` library to intercept HTTP requests.

    Yields:
        RequestsMock: Active responses mock context with pre-configured endpoints:
            - NCBI E-utilities search endpoint
            - PubMed fetch endpoint

    Example:
        >>> def test_pubmed_search(mock_external_apis):
        ...     # HTTP calls to NCBI are automatically mocked
        ...     import requests
        ...     response = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi")
        ...     assert response.status_code == 200
    """
    with responses.RequestsMock() as rsps:
        # Mock NCBI/GEO API
        rsps.add(
            responses.GET,
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            json={"esearchresult": {"idlist": ["123456"], "count": "1"}},
            status=200,
        )

        # Mock PubMed API
        rsps.add(
            responses.GET,
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            xml='<?xml version="1.0"?><PubmedArticle></PubmedArticle>',
            status=200,
        )

        yield rsps


# ==============================================================================
# Performance Testing Fixtures
# ==============================================================================


@pytest.fixture(scope="function")
def benchmark_config() -> Dict[str, Any]:
    """Configuration for performance benchmarking.

    Provides standardized configuration for pytest-benchmark performance tests
    to ensure consistent and reproducible benchmark measurements.

    Returns:
        Dict[str, Any]: Benchmark configuration with:
            - min_rounds: Minimum number of test rounds (3)
            - max_time: Maximum benchmark time in seconds (10.0)
            - timer: Timer function to use ("time.perf_counter")
            - disable_gc: Whether to disable GC during benchmarks (True)
            - warmup: Whether to run warmup rounds (True)

    Example:
        >>> def test_performance(benchmark, benchmark_config):
        ...     result = benchmark.pedantic(
        ...         my_function,
        ...         rounds=benchmark_config["min_rounds"],
        ...         warmup_rounds=1 if benchmark_config["warmup"] else 0
        ...     )
    """
    return {
        "min_rounds": 3,
        "max_time": 10.0,
        "timer": "time.perf_counter",
        "disable_gc": True,
        "warmup": True,
    }


# ==============================================================================
# Test Utilities
# ==============================================================================


@pytest.fixture(scope="session")
def test_data_registry() -> Dict[str, str]:
    """Registry of test data files and their descriptions.

    Provides a catalog of available test datasets with human-readable
    descriptions for documentation and test discovery.

    Returns:
        Dict[str, str]: Registry mapping dataset keys to descriptions

    Example:
        >>> def test_registry_access(test_data_registry):
        ...     assert "small_single_cell" in test_data_registry
        ...     description = test_data_registry["small_single_cell"]
        ...     assert "100 cells" in description
    """
    return {
        "small_single_cell": "Small single-cell dataset (100 cells, 500 genes)",
        "medium_single_cell": "Medium single-cell dataset (1000 cells, 2000 genes)",
        "large_single_cell": "Large single-cell dataset (10000 cells, 5000 genes)",
        "bulk_rnaseq": "Bulk RNA-seq dataset (24 samples, 2000 genes)",
        "proteomics": "Proteomics dataset (48 samples, 500 proteins)",
        "multimodal": "Multi-modal dataset (single-cell + proteomics)",
    }


def create_mock_file(file_path: Path, content: str = "") -> Path:
    """Utility function to create mock files for testing."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content)
    return file_path


def assert_adata_equal(
    adata1: ad.AnnData, adata2: ad.AnnData, check_dtype: bool = True
) -> None:
    """Assert that two AnnData objects are equal."""
    assert adata1.shape == adata2.shape, "Shape mismatch"

    # Check data matrix
    if hasattr(adata1.X, "toarray"):
        assert np.allclose(adata1.X.toarray(), adata2.X.toarray(), equal_nan=True)
    else:
        assert np.allclose(adata1.X, adata2.X, equal_nan=True)

    # Check obs and var
    pd.testing.assert_frame_equal(adata1.obs, adata2.obs)
    pd.testing.assert_frame_equal(adata1.var, adata2.var)


# ==============================================================================
# Cleanup and Finalization
# ==============================================================================


@pytest.fixture(scope="session", autouse=True)
def cleanup_test_artifacts() -> Generator[None, None, None]:
    """Cleanup test artifacts at the end of test session.

    Automatically removes all temporary test workspaces created during
    the test session. This fixture runs automatically (autouse=True) and
    ensures no test artifacts are left in the system temp directory.

    Yields:
        None: Allows tests to run, then performs cleanup

    Example:
        This fixture runs automatically, no explicit usage needed:
        >>> def test_something(temp_workspace):
        ...     # temp_workspace will be cleaned up after session
        ...     pass
    """
    yield

    # Under xdist another worker may still be using its lobster_test_* folder;
    # temp_workspace removes its own.
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return

    # Cleanup any remaining temporary files
    temp_dir = Path(tempfile.gettempdir())
    for path in temp_dir.glob(f"{TEST_WORKSPACE_PREFIX}*"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


# ==============================================================================
# SRA Sample Metadata Fixtures (for metadata_assistant testing)
# ==============================================================================


@pytest.fixture
def production_sra_samples():
    """
    Load actual production SRA sample file (247 samples, 814KB).

    This fixture provides real SRA metadata from PRJNA891765 for regression
    testing of the metadata harmonization pipeline.

    Returns:
        Dict[str, Any]: Production SRA sample data structure

    Example:
        >>> def test_with_production_data(production_sra_samples):
        ...     assert production_sra_samples['data']['sample_count'] == 247
        ...     samples = production_sra_samples['data']['samples']
        ...     assert len(samples) == 247
    """
    fixture_path = Path(__file__).parent / "fixtures" / "sra_prjna891765_samples.json"
    with open(fixture_path) as f:
        return json.load(f)


@pytest.fixture
def minimal_sra_samples():
    """
    Load minimal test fixture (5 samples).

    This fixture provides a small representative subset of SRA samples
    for fast unit tests that don't require the full 247-sample dataset.

    Returns:
        Dict[str, Any]: Minimal SRA sample data structure

    Example:
        >>> def test_basic_functionality(minimal_sra_samples):
        ...     samples = minimal_sra_samples['data']['samples']
        ...     assert len(samples) == 5
    """
    fixture_path = (
        Path(__file__).parent / "fixtures" / "sra_prjna891765_samples_minimal.json"
    )
    with open(fixture_path) as f:
        return json.load(f)


@pytest.fixture
def malformed_sra_samples():
    """
    Load malformed test data for edge case testing.

    This fixture provides SRA samples with various validation issues:
    - Missing required fields
    - Invalid field types
    - No download URLs
    - Invalid library_layout values

    Returns:
        Dict[str, Any]: Malformed SRA sample data structure

    Example:
        >>> def test_error_handling(malformed_sra_samples):
        ...     samples = malformed_sra_samples['data']['samples']
        ...     # Samples include validation errors
        ...     assert len(samples) > 0
    """
    fixture_path = Path(__file__).parent / "fixtures" / "sra_malformed_samples.json"
    with open(fixture_path) as f:
        return json.load(f)


@pytest.fixture(autouse=True)
def _engine_log_level_baseline():
    """Start every test with the engine's own ``lobster`` logger level.

    Importing ``lobster.cli`` builds the console manager, which lowers the
    ``lobster`` namespace logger to the CLI level (WARNING by default) for the
    rest of the process. Tests that capture engine INFO records via
    ``caplog.at_level(logging.INFO)`` (root only) would otherwise depend on
    whether an earlier test happened to import the CLI.
    """
    from lobster.utils.logger import _resolve_level, get_logger

    engine_logger = get_logger("lobster")
    previous = engine_logger.level
    engine_logger.setLevel(_resolve_level())
    try:
        yield
    finally:
        engine_logger.setLevel(previous)


@pytest.fixture(autouse=True)
def _root_log_levels_restored():
    """Leave the root logger and its handlers at the levels the test found.

    ``lobster.ui.setup_logging`` (run by ``chat_impl`` and the client start-up)
    sets root and every root handler to the CLI level, WARNING by default.
    During a test those handlers include pytest's ``caplog`` handler, which
    pytest keeps for the whole process and never resets. A test that ran the
    CLI in-process left every later ``caplog`` test in that worker without
    INFO records.
    """
    root = logging.getLogger()
    level = root.level
    handler_levels = [(handler, handler.level) for handler in root.handlers]
    try:
        yield
    finally:
        root.setLevel(level)
        for handler, handler_level in handler_levels:
            handler.setLevel(handler_level)


@pytest.fixture(autouse=True)
def _console_files_follow_the_process_streams():
    """Leave the shared Rich consoles following ``sys.stdout`` and ``sys.stderr``.

    Code under test assigns ``console.file`` or calls ``restore_terminal_output``
    with pytest's per-test capture file, and Rich keeps that file after the test
    ends. The next test that prints through the shared manager then fails with
    "I/O operation on closed file". ``_file`` is None while a console follows the
    process streams. The manager is not created here, only reset if a test built it.
    """
    yield
    module = sys.modules.get("lobster.ui.console_manager")
    manager = getattr(module, "_console_manager", None)
    if manager is not None:
        for console in (manager._console, manager._error_console):
            console._file = None


HOSTED_SERVICES = ("omics-os.com", "ollama.com")


@pytest.fixture(autouse=True)
def no_hosted_service_lookups(request, monkeypatch):
    """No test reaches the Omics-OS or Ollama hosted services: a placeholder key
    arrives there as a rejected login. The lookup fails, and the test fails at
    teardown even when the code under test catches that error. real_api tests may
    reach them. Yields the blocked host names."""
    reached = []
    if request.node.get_closest_marker("real_api"):
        yield reached
        return
    import socket

    lookup = socket.getaddrinfo

    def guarded(host, *args, **kwargs):
        name = (host.decode() if isinstance(host, bytes) else str(host)).rstrip(".")
        if any(name == d or name.endswith("." + d) for d in HOSTED_SERVICES):
            reached.append(name)
            raise socket.gaierror(f"tests may not reach the hosted service {name}")
        return lookup(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", guarded)
    yield reached
    if reached:
        pytest.fail(
            f"test looked up {sorted(set(reached))}: mock the request or mark the "
            "test real_api",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def no_hosted_model_catalog_network(request, monkeypatch):
    """Model pickers list the hosted Ollama catalog over the network; tests get
    the static catalog. Tests of discovery clear the cache and fake requests."""
    if request.node.get_closest_marker("real_api"):
        return
    from lobster.config.providers.ollama_cloud_provider import OllamaCloudProvider

    monkeypatch.setattr(
        OllamaCloudProvider, "_models_cache", OllamaCloudProvider.static_models()
    )


@pytest.fixture(autouse=True)
def isolated_config_dir(request, tmp_path_factory, monkeypatch):
    """No test writes the user's own config folder (the project list first of
    all: every init_project registers its folder there). A test that sets its own
    CONFIG_DIR still does so after this one. A real_api test keeps the user's
    folder: it may need the provider set there. The session guard still runs,
    so a real_api test that writes the user's config fails the run."""
    if request.node.get_closest_marker("real_api"):
        return
    from lobster.config import global_config

    monkeypatch.setattr(
        global_config, "CONFIG_DIR", tmp_path_factory.mktemp("config") / "lobster"
    )


def _user_files(folder: Path) -> dict:
    """Size, modification and status-change times, and inode of every file below
    ``folder``. A process can set the modification time back but not the
    status-change time; the inode tells a replaced file where that time is
    counted in whole seconds. A folder that is missing or empty holds none:
    importing lobster.cli makes ~/.lobster empty."""
    found = {}
    for root, _dirs, names in os.walk(folder):
        for name in names:
            try:
                stat = os.stat(os.path.join(root, name))
            except OSError:
                continue
            key = os.path.relpath(os.path.join(root, name), folder)
            found[key] = (
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
                stat.st_ino,
            )
    return found


def _user_folders():
    from lobster.config import global_config

    return [global_config.CONFIG_DIR, Path.home() / ".lobster"]


def pytest_sessionstart(session):
    session.config._user_files_before = {
        folder: _user_files(folder) for folder in _user_folders()
    }


def pytest_sessionfinish(session, exitstatus):
    """Fail the run when it changed a file in the user's own Lobster folders.

    A lobster command run by hand during the tests changes them too: a lobster
    session in another terminal that writes its history fails the run. The
    message names the file."""
    for folder, before in getattr(session.config, "_user_files_before", {}).items():
        after = _user_files(folder)
        changed = sorted(
            name
            for name in set(before) | set(after)
            if before.get(name) != after.get(name)
        )
        if changed:
            sys.stderr.write(
                f"\nThe tests changed the user's folder {folder}: "
                f"{', '.join(changed)}\n"
            )
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
