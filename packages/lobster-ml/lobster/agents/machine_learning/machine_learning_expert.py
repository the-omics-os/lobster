"""
Machine Learning Expert Agent for ML model training with biological data.

This agent focuses on preparing biological data for machine learning tasks,
providing ML-specific tools and workflows for transcriptomics and proteomics data
using the modular DataManagerV2 system.
"""

from lobster.agents.machine_learning.config import ML_EXPERT_CONFIG

# Agent configuration for entry point discovery (must be at top, before heavy imports)
from lobster.core.utils.dtype_guards import is_text_dtype

AGENT_CONFIG = ML_EXPERT_CONFIG

# === Heavy imports below ===
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from lobster.agents.machine_learning.prompts import create_ml_expert_prompt
from lobster.agents.machine_learning.shared_tools import (
    create_feature_selection_tools,
    with_tool_contract,
)
from lobster.agents.machine_learning.state import MachineLearningExpertState
from lobster.services.ml.feature_selection_service import _fit_rows_line
from lobster.services.ml.ml_preparation_service import (
    FEATURE_SELECTIONS,
    ML_NOTEBOOK_BINDINGS,
    SCANPY_MISSING,
    MLPreparationService,
)

from lobster.agents.expert_builder import build_expert
from lobster.config.inference_context import BoundModelFactory, InferenceContext
from lobster.core.export_scope import (
    WORKSPACE_EXPORT_MESSAGE,
    WorkspaceExportError,
    assert_inside_workspace,
    outside_workspace,
)
from lobster.core.figures.errors import ManagedPathError
from lobster.core.figures.export_dirs import assert_dirs_allowed
from lobster.core.figures.export_guard import (
    MANAGED_EXPORT_MESSAGE,
    assert_export_allowed,
    export_refused,
)
from lobster.core.provenance.analysis_ir import AnalysisStep, create_summary_ir
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.errors import ToolRefusal, require_modality
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


# The split IR resolves its input and registers its outputs through the
# notebook bindings in ML_NOTEBOOK_BINDINGS (see ml_preparation_service).


def _ml_split_ir(
    modality_name: str,
    test_size: float,
    validation_size: float,
    stratify_by: Optional[str],
    random_state: int,
    split_id: str,
    save_result: bool = False,
) -> AnalysisStep:
    """IR for create_ml_splits: the same seeded scikit-learn splits.

    With the recorded ``random_state`` the notebook assigns every sample to the
    same train/test/validation set as the tool did. The split modalities are
    registered under the tool's names and tagged with ``split_id``, so later
    steps find exactly the split they used.
    """
    return AnalysisStep(
        operation="sklearn.model_selection.train_test_split",
        tool_name="create_ml_splits",
        description=(
            f"Train/test/validation split of '{modality_name}' (test={test_size}, "
            f"val={validation_size}, stratify={stratify_by}, seed={random_state})"
        ),
        library="sklearn",
        code_template=(
            "import numpy as np\n"
            "from sklearn.model_selection import train_test_split\n"
            "\n"
            + ML_NOTEBOOK_BINDINGS
            + "adata = lobster_input({{ modality_name | repr }})\n"
            "indices = np.arange(adata.n_obs)\n"
            "{% if stratify_by %}"
            "stratify_labels = adata.obs[{{ stratify_by | repr }}].values\n"
            "{% else %}"
            "stratify_labels = None\n"
            "{% endif %}"
            "train_val_idx, test_idx = train_test_split(\n"
            "    indices,\n"
            "    test_size={{ test_size | repr }},\n"
            "    random_state={{ random_state | repr }},\n"
            "    stratify=stratify_labels,\n"
            ")\n"
            "{% if validation_size > 0 %}"
            "train_idx, val_idx = train_test_split(\n"
            "    train_val_idx,\n"
            "    test_size={{ validation_size | repr }},\n"
            "    random_state={{ random_state | repr }},\n"
            "    stratify=(\n"
            "        stratify_labels[train_val_idx] if stratify_labels is not None else None\n"
            "    ),\n"
            ")\n"
            "{% else %}"
            "train_idx, val_idx = train_val_idx, np.array([], dtype=int)\n"
            "{% endif %}"
            "adata.obs['ml_split'] = 'unassigned'\n"
            "adata.obs.loc[adata.obs_names[train_idx], 'ml_split'] = 'train'\n"
            "adata.obs.loc[adata.obs_names[test_idx], 'ml_split'] = 'test'\n"
            "if len(val_idx) > 0:\n"
            "    adata.obs.loc[adata.obs_names[val_idx], 'ml_split'] = 'validation'\n"
            "adata.uns['ml_split_id'] = {{ split_id | repr }}\n"
            "lobster_register({{ modality_name | repr }}, adata)\n"
            "adata_validation = None\n"
            "for split_name, split_idx in (\n"
            "    ('train', train_idx), ('test', test_idx), ('validation', val_idx)\n"
            "):\n"
            "    if len(split_idx) == 0:\n"
            "        continue\n"
            "    split_view = adata[split_idx, :].copy()\n"
            "    split_view.uns['ml_split_source'] = {\n"
            "        'modality': {{ modality_name | repr }} + '_' + split_name,\n"
            "        'parent': {{ modality_name | repr }},\n"
            "        'split': split_name,\n"
            "        'split_id': {{ split_id | repr }},\n"
            "    }\n"
            "    lobster_register({{ modality_name | repr }} + '_' + split_name, split_view)\n"
            "    globals()['adata_' + split_name] = split_view\n"
            "{% if save_result %}"
            "    # Persist each split itself, never the complete parent adata.\n"
            "    split_path = f\"{output_prefix}_\" + {{ modality_name | repr }} + '_' + split_name + '.h5ad'\n"
            "    split_view.write_h5ad(split_path, compression='gzip')\n"
            "{% endif %}"
            "lobster_last_output = adata"
        ),
        imports=[],
        parameters={
            "modality_name": modality_name,
            "test_size": test_size,
            "validation_size": validation_size,
            "stratify_by": stratify_by,
            "random_state": random_state,
            "split_id": split_id,
            "save_result": save_result,
        },
        parameter_schema={},
        input_entities=["adata"],
        output_entities=["adata", "adata_train", "adata_test", "adata_validation"],
    )


def create_feature_selection_results_tool(data_manager: DataManagerV2):
    """Read back the selection stored on a modality (the parent's selection tool)."""

    @tool
    def get_feature_selection_results(modality_name: str) -> str:
        """Get feature selection results from a processed modality."""
        if modality_name not in data_manager.list_modalities():
            return f"Modality '{modality_name}' not found."

        adata = data_manager.get_modality(modality_name)

        response = f"Feature selection results for '{modality_name}':\n\n"

        # Check for selection results in var
        selection_cols = [
            col
            for col in adata.var.columns
            if "select" in col.lower() or "importance" in col.lower()
        ]

        if not selection_cols:
            return f"No feature selection results found in '{modality_name}'. Run selection first."

        for col in selection_cols:
            response += f"- {col}: {adata.var[col].dtype}\n"

        # Show top features if importance available
        if "feature_mean_importance" in adata.var.columns:
            top_features = adata.var.nlargest(10, "feature_mean_importance")
            response += "\n**Top 10 Features by Importance**:\n"
            for i, (feat, row) in enumerate(top_features.iterrows(), 1):
                response += f"  {i}. {feat}: {row['feature_mean_importance']:.4f}\n"

        return response

    get_feature_selection_results.metadata = {
        "categories": ["UTILITY"],
        "provenance": False,
    }
    get_feature_selection_results.tags = ["UTILITY"]
    return get_feature_selection_results


def _cv_model_factory(model_class: str):
    """A fresh, unfitted classifier per fold, named by its CV_MODEL_CLASSES entry."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    builders = {
        "LogisticRegression": lambda: LogisticRegression(max_iter=1000),
        "RandomForestClassifier": lambda: RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
        "GradientBoostingClassifier": lambda: GradientBoostingClassifier(
            random_state=42
        ),
        "SVC": lambda: SVC(probability=True, random_state=42),
    }
    if model_class == "XGBClassifier":
        from xgboost import XGBClassifier  # the xgboost extra, checked by the caller

        return lambda: XGBClassifier(n_estimators=100, random_state=42)
    return builders[model_class]


@contextmanager
def _scvi_refusals():
    """The scVI service's input refusals keep their message."""
    try:
        yield
    except ValueError as error:
        raise ToolRefusal(
            "cannot train a scVI embedding",
            str(error),
            "Pass layer='counts' or the layer that holds raw counts.",
        ) from error


def _split_binding(modality_name: str, adata) -> Optional[Dict[str, str]]:
    """The create_ml_splits split ``adata`` is, read from its own tag, else None.

    The tag (``uns['ml_split_source']``) is written when the split is created,
    so it identifies the split even after its parent has been split again.
    """
    source = adata.uns.get("ml_split_source")
    if not isinstance(source, dict) or source.get("modality") != modality_name:
        return None
    if not source.get("split_id") or not source.get("split"):
        return None
    return {
        "modality": modality_name,
        "split": str(source["split"]),
        "split_id": str(source["split_id"]),
    }


class MachineLearningError(Exception):
    """Base exception for machine learning operations."""

    pass


class ModalityNotFoundError(MachineLearningError):
    """Raised when requested modality doesn't exist."""

    pass


class DataPreparationError(MachineLearningError):
    """Raised when data preparation fails."""

    pass


def machine_learning_expert(
    data_manager: DataManagerV2,
    callback_handler=None,
    agent_name: Optional[str] = None,
    delegation_tools: List = None,
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
):
    """
    Create machine learning expert agent using DataManagerV2.

    Args:
        data_manager: DataManagerV2 instance for data access
        callback_handler: Optional callback for LLM events
        agent_name: Name for this agent instance
        delegation_tools: List of delegation tools for child agent handoffs
        workspace_path: Optional workspace path for LLM configuration
    """
    agent_name = agent_name or AGENT_CONFIG.name

    # Store ML-specific results and metadata
    ml_results = {"summary": "", "details": {}}

    # Stateless service behind prepare_ml_features (returns provenance IR)
    ml_prep_service = MLPreparationService()

    # -------------------------
    # DATA STATUS AND INSPECTION TOOLS
    # -------------------------
    @tool
    def check_ml_ready_modalities(modality_type: str = "all") -> str:
        """
        Check which modalities are ready for machine learning tasks.

        Args:
            modality_type: Filter by type ("transcriptomics", "proteomics", "all")

        Returns:
            str: Summary of ML-ready modalities with their characteristics
        """
        modalities = data_manager.list_modalities()
        if not modalities:
            return "No modalities loaded. Please ask the data expert to load biological datasets first."

        ml_ready_modalities = []

        ml_service = MLPreparationService()
        for mod_name in modalities:
            adata = data_manager.get_modality(mod_name)
            mod_type = ml_service._detect_modality_type(mod_name)

            # Check if modality matches requested type
            if modality_type != "all":
                if modality_type == "transcriptomics" and "rna" not in mod_type.lower():
                    continue
                elif (
                    modality_type == "proteomics"
                    and "proteomics" not in mod_type.lower()
                ):
                    continue

            # Assess ML readiness
            ml_info = {
                "name": mod_name,
                "type": mod_type,
                "shape": adata.shape,
                "has_labels": any(
                    col in adata.obs.columns
                    for col in [
                        "condition",
                        "cell_type",
                        "treatment",
                        "group",
                        "label",
                        "class",
                    ]
                ),
                "normalized": "normalized" in mod_name or adata.X.max() <= 100,
                "filtered": "filtered" in mod_name,
                "clustered": any(
                    c in adata.obs.columns
                    for c in ["leiden", "louvain", "seurat_clusters", "cluster"]
                )
                or any(
                    c.startswith(("leiden_", "louvain_", "RNA_snn_res"))
                    for c in adata.obs.columns
                ),
            }

            # Check for batch information
            ml_info["has_batch"] = any(
                col in adata.obs.columns for col in ["batch", "sample", "donor"]
            )

            # Check data sparsity
            if hasattr(adata.X, "nnz"):
                ml_info["sparsity"] = 1 - (
                    adata.X.nnz / (adata.X.shape[0] * adata.X.shape[1])
                )
            else:
                ml_info["sparsity"] = np.mean(adata.X == 0) if adata.X.size > 0 else 0

            ml_ready_modalities.append(ml_info)

        # Format response
        response = f"Found {len(ml_ready_modalities)} modalities suitable for ML:\n\n"

        for info in ml_ready_modalities:
            response += f"**{info['name']}** ({info['type']}):\n"
            response += (
                f"  - Shape: {info['shape'][0]} samples x {info['shape'][1]} features\n"
            )
            response += (
                f"  - Labels available: {'Yes' if info['has_labels'] else 'No'}\n"
            )
            response += f"  - Normalized: {'Yes' if info['normalized'] else 'No'}\n"
            response += f"  - Filtered: {'Yes' if info['filtered'] else 'No'}\n"
            response += f"  - Sparsity: {info['sparsity']:.1%}\n"

            if info["has_batch"]:
                response += "  - Batch info: Yes (consider batch correction)\n"

            # ML recommendations
            if info["shape"][0] < 50:
                response += "  - Warning: Small sample size - consider regularization\n"
            elif info["shape"][0] > 10000:
                response += "  - Note: Large dataset - suitable for deep learning\n"

            response += "\n"

        ml_results["details"]["ml_ready_check"] = response
        return response

    check_ml_ready_modalities.metadata = {
        "categories": ["UTILITY"],
        "provenance": False,
    }
    check_ml_ready_modalities.tags = ["UTILITY"]

    @tool
    def prepare_ml_features(
        modality_name: str,
        feature_selection: Literal[
            "highly_variable", "pca", "all", "marker_genes"
        ] = "highly_variable",
        n_features: int = 2000,
        scale: bool = True,
        handle_zeros: str = "keep",
        save_result: bool = True,
    ) -> str:
        """
        Prepare features from biological data for machine learning.

        Args:
            modality_name: Name of the modality to process
            feature_selection: Method for feature selection
                              ("highly_variable", "pca", "all", "marker_genes")
            n_features: Number of features to select
            scale: Whether to scale features (z-score normalization)
            handle_zeros: How to handle zero values ("keep", "remove", "impute")
            save_result: Whether to save the prepared modality

        Returns:
            str: Summary of feature preparation
        """
        adata = require_modality(data_manager, modality_name)
        logger.info(f"Preparing ML features from '{modality_name}': {adata.shape}")
        if feature_selection not in FEATURE_SELECTIONS:
            raise ToolRefusal(
                f"cannot prepare features with feature_selection='{feature_selection}'",
                "that selection does not exist.",
                "Call the tool again with one of the valid values.",
                FEATURE_SELECTIONS,
            )
        if feature_selection == "marker_genes" and "rank_genes_groups" not in adata.uns:
            raise ToolRefusal(
                "cannot select marker genes",
                f"'{modality_name}' has no uns['rank_genes_groups'].",
                "Run differential expression first, or use highly_variable.",
                FEATURE_SELECTIONS,
            )
        if (
            feature_selection == "highly_variable"
            and "highly_variable" not in adata.var.columns
        ):
            try:
                import scanpy  # noqa: F401 - availability probe
            except ImportError:
                raise ToolRefusal(
                    "cannot select highly variable genes",
                    SCANPY_MISSING,
                    "Install lobster-ml[singlecell], or call again with "
                    "feature_selection='pca' or 'all'.",
                    ("pca", "all"),
                ) from None

        # A modality made by create_ml_splits carries its split tag; the IR
        # then replays on exactly that split rather than the current adata.
        split_binding = _split_binding(modality_name, adata)

        adata_ml, _, ir = ml_prep_service.select_ml_features(
            adata,
            modality_name=modality_name,
            feature_selection=feature_selection,
            n_features=n_features,
            scale=scale,
            handle_zeros=handle_zeros,
            split_binding=split_binding,
        )

        # Save as new modality
        ml_modality_name = data_manager.unloaded_name(f"{modality_name}_ml_features")
        data_manager.store_modality(
            name=ml_modality_name,
            adata=adata_ml,
            parent_name=modality_name,
            step_summary=f"Prepared ML features: {adata_ml.shape[1]} features",
        )

        if save_result:
            save_path = f"{ml_modality_name}.h5ad"
            data_manager.save_modality(ml_modality_name, save_path)

        # Log the operation
        data_manager.log_tool_usage(
            tool_name="prepare_ml_features",
            parameters={
                "modality_name": modality_name,
                "feature_selection": feature_selection,
                "n_features": n_features,
                "scale": scale,
                "handle_zeros": handle_zeros,
            },
            description=f"Prepared ML features: {adata_ml.shape}",
            ir=ir,
            agent=agent_name,
        )

        # Calculate sparsity
        if hasattr(adata_ml.X, "nnz"):
            sparsity = 1.0 - (adata_ml.X.nnz / (adata_ml.shape[0] * adata_ml.shape[1]))
        else:
            sparsity = np.mean(adata_ml.X == 0)

        response = f"""Successfully prepared features for machine learning from '{modality_name}'!

**Feature Preparation Results:**
- Original shape: {adata.shape[0]} samples x {adata.shape[1]} features
- ML-ready shape: {adata_ml.shape[0]} samples x {adata_ml.shape[1]} features
- Feature selection: {feature_selection}
- Features scaled: {"Yes" if scale else "No"}
- Zero handling: {handle_zeros}

**Feature Statistics:**
- Sparsity: {sparsity:.1%} zeros
- Value range: [{np.min(adata_ml.X):.2f}, {np.max(adata_ml.X):.2f}]

**New modality created**: '{ml_modality_name}'"""

        if save_result:
            response += f"\n**Saved to**: {data_manager.shown_path(save_path)}"

        response += "\n\n" + _fit_rows_line(modality_name, adata)
        response += (
            "\n\nNext steps: create train/test splits or export for ML frameworks."
        )

        ml_results["details"]["feature_preparation"] = response
        return response

    prepare_ml_features.metadata = {"categories": ["PREPROCESS"], "provenance": True}
    prepare_ml_features.tags = ["PREPROCESS"]

    @tool
    def create_ml_splits(
        modality_name: str,
        test_size: float = 0.2,
        validation_size: float = 0.1,
        stratify_by: Optional[str] = None,
        random_state: int = 42,
        save_result: bool = True,
    ) -> str:
        """
        Create train/test/validation splits for machine learning.

        Args:
            modality_name: Name of the modality to split
            test_size: Proportion of data for testing (0-1)
            validation_size: Proportion of training data for validation (0-1)
            stratify_by: Column name for stratified splitting (e.g., 'cell_type', 'condition')
            random_state: Random seed for reproducibility
            save_result: Whether to save the splits

        Returns:
            str: Summary of data splitting
        """
        adata = require_modality(data_manager, modality_name)

        if stratify_by and stratify_by not in adata.obs.columns:
            available_cols = list(adata.obs.columns)
            return (
                f"Stratification column '{stratify_by}' not found.\n\n"
                f"Available columns: {available_cols}"
            )

        if save_result:
            # The split names are fixed (the notebook export finds the split
            # files by them): refused before anything, the input included,
            # changes in memory.
            splits = [f"{modality_name}_train", f"{modality_name}_test"]
            if validation_size > 0:
                splits.append(f"{modality_name}_validation")
            for split in splits:
                data_manager.assert_save_target(split)

        from sklearn.model_selection import train_test_split

        n_samples = adata.n_obs
        indices = np.arange(n_samples)
        stratify_labels = adata.obs[stratify_by].values if stratify_by else None

        # First split: train+val vs test
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_labels,
        )

        # Second split: train vs val
        if validation_size > 0:
            stratify_labels_tv = (
                stratify_labels[train_val_idx] if stratify_labels is not None else None
            )
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=validation_size,
                random_state=random_state,
                stratify=stratify_labels_tv,
            )
        else:
            train_idx = train_val_idx
            val_idx = np.array([])

        # Create split annotations
        adata.obs["ml_split"] = "unassigned"
        adata.obs.loc[adata.obs_names[train_idx], "ml_split"] = "train"
        adata.obs.loc[adata.obs_names[test_idx], "ml_split"] = "test"
        if len(val_idx) > 0:
            adata.obs.loc[adata.obs_names[val_idx], "ml_split"] = "validation"

        # Tag this split generation, so each split modality can later be
        # matched to exactly the split cell that produced it.
        split_id = uuid.uuid4().hex
        adata.uns["ml_split_id"] = split_id

        def tagged(split_idx, split_name):
            view = adata[split_idx, :].copy()
            view.uns["ml_split_source"] = {
                "modality": f"{modality_name}_{split_name}",
                "parent": modality_name,
                "split": split_name,
                "split_id": split_id,
            }
            return view

        # Create separate modalities for each split
        adata_train = tagged(train_idx, "train")
        adata_test = tagged(test_idx, "test")

        train_modality = f"{modality_name}_train"
        test_modality = f"{modality_name}_test"
        data_manager.store_modality(
            name=train_modality,
            adata=adata_train,
            parent_name=modality_name,
            step_summary=f"Train split: {len(train_idx)} samples",
        )
        data_manager.store_modality(
            name=test_modality,
            adata=adata_test,
            parent_name=modality_name,
            step_summary=f"Test split: {len(test_idx)} samples",
        )

        if len(val_idx) > 0:
            adata_val = tagged(val_idx, "validation")
            val_modality = f"{modality_name}_validation"
            data_manager.store_modality(
                name=val_modality,
                adata=adata_val,
                parent_name=modality_name,
                step_summary=f"Validation split: {len(val_idx)} samples",
            )

        data_manager.store_modality(
            name=modality_name,
            adata=adata,
            step_summary="Added ML split info",
        )

        if save_result:
            data_manager.save_modality(train_modality, f"{train_modality}.h5ad")
            data_manager.save_modality(test_modality, f"{test_modality}.h5ad")
            if len(val_idx) > 0:
                data_manager.save_modality(val_modality, f"{val_modality}.h5ad")

        data_manager.log_tool_usage(
            tool_name="create_ml_splits",
            parameters={
                "modality_name": modality_name,
                "test_size": test_size,
                "validation_size": validation_size,
                "stratify_by": stratify_by,
                "random_state": random_state,
            },
            description=f"Created ML splits: train={len(train_idx)}, test={len(test_idx)}, val={len(val_idx)}",
            ir=_ml_split_ir(
                modality_name,
                test_size,
                validation_size,
                stratify_by,
                random_state,
                split_id,
                save_result=save_result,
            ),
            agent=agent_name,
        )

        split_stats = {
            "train": len(train_idx),
            "test": len(test_idx),
            "validation": len(val_idx) if len(val_idx) > 0 else 0,
        }

        response = f"""Successfully created ML data splits for '{modality_name}'!

**Split Statistics:**
- Training set: {split_stats["train"]} samples ({split_stats["train"] / n_samples * 100:.1f}%)
- Test set: {split_stats["test"]} samples ({split_stats["test"] / n_samples * 100:.1f}%)"""

        if split_stats["validation"] > 0:
            response += f"\n- Validation set: {split_stats['validation']} samples ({split_stats['validation'] / n_samples * 100:.1f}%)"

        if stratify_by:
            response += f"\n- Stratified by: {stratify_by}"

        response += "\n\n**New modalities created**:"
        response += f"\n- '{train_modality}' (training data)"
        response += f"\n- '{test_modality}' (test data)"
        if split_stats["validation"] > 0:
            response += f"\n- '{val_modality}' (validation data)"

        ml_results["details"]["data_splitting"] = response
        return response

    create_ml_splits.metadata = {"categories": ["PREPROCESS"], "provenance": True}
    create_ml_splits.tags = ["PREPROCESS"]

    @tool
    def export_for_ml_framework(
        modality_name: str,
        format: str = "numpy",
        include_labels: bool = True,
        label_column: Optional[str] = None,
        output_dir: str = "ml_exports",
    ) -> str:
        """
        Export biological data in formats suitable for ML frameworks.

        Args:
            modality_name: Name of the modality to export
            format: Export format ("numpy", "csv", "pytorch", "tensorflow")
            include_labels: Whether to export labels/targets
            label_column: Column name containing labels
            output_dir: Directory for exported files

        Returns:
            str: Summary of exported files
        """
        try:
            adata = require_modality(data_manager, modality_name)

            import os

            export_path = data_manager.exports_dir / output_dir
            # Figures are saved only through the trusted save step: check the
            # (unresolved) directory and every file this export can write before
            # anything is created, and again at each write.
            _ml_names = [
                f"{modality_name}_{suffix}"
                for suffix in (
                    "label_mapping.json",
                    "features.npy",
                    "labels.npy",
                    "feature_names.npy",
                    "sample_names.npy",
                    "ml_data.csv",
                    "features.pt",
                    "labels.pt",
                    "metadata.pt",
                    "tf_data.npz",
                )
            ]
            # The folder and every file stay inside the workspace (or a listed
            # export root): an absolute or '..' folder, or a modality name leading out.
            if outside_workspace(
                data_manager.workspace_path,
                export_path,
                *(export_path / name for name in _ml_names),
            ):
                return WORKSPACE_EXPORT_MESSAGE
            if export_refused(
                data_manager.workspace_path,
                export_path,
                *(export_path / name for name in _ml_names),
            ):
                return MANAGED_EXPORT_MESSAGE

            def _ml_target(name):
                target = export_path / name
                assert_inside_workspace(data_manager.workspace_path, target)
                assert_export_allowed(data_manager.workspace_path, target)
                return target

            export_path.mkdir(exist_ok=True)

            # Get features (X matrix)
            if hasattr(adata.X, "toarray"):
                X = adata.X.toarray()
            else:
                X = adata.X.copy()

            # Get labels if requested
            y = None
            if include_labels and label_column:
                if label_column not in adata.obs.columns:
                    _label_candidates = {
                        "condition",
                        "cell_type",
                        "treatment",
                        "group",
                        "leiden",
                        "louvain",
                        "seurat_clusters",
                    }
                    potential_labels = [
                        col for col in adata.obs.columns if col in _label_candidates
                    ]
                    if potential_labels:
                        label_column = potential_labels[0]
                        logger.info(f"Using '{label_column}' as label column")
                    else:
                        include_labels = False
                        logger.warning("No suitable label column found")

                if include_labels:
                    labels = adata.obs[label_column]
                    if is_text_dtype(labels) or labels.dtype.name == "category":
                        from sklearn.preprocessing import LabelEncoder

                        le = LabelEncoder()
                        y = le.fit_transform(labels)

                        label_mapping = dict(
                            zip(le.classes_, le.transform(le.classes_))
                        )
                        import json

                        with open(
                            _ml_target(f"{modality_name}_label_mapping.json"), "w"
                        ) as f:
                            json.dump(
                                {str(k): int(v) for k, v in label_mapping.items()},
                                f,
                                indent=2,
                            )
                    else:
                        y = labels.values

            exported_files = []

            if format == "numpy":
                np.save(_ml_target(f"{modality_name}_features.npy"), X)
                exported_files.append(f"{modality_name}_features.npy")

                if y is not None:
                    np.save(_ml_target(f"{modality_name}_labels.npy"), y)
                    exported_files.append(f"{modality_name}_labels.npy")

                np.save(
                    _ml_target(f"{modality_name}_feature_names.npy"),
                    adata.var_names.values,
                )
                exported_files.append(f"{modality_name}_feature_names.npy")

                np.save(
                    _ml_target(f"{modality_name}_sample_names.npy"),
                    adata.obs_names.values,
                )
                exported_files.append(f"{modality_name}_sample_names.npy")

            elif format == "csv":
                feature_df = pd.DataFrame(
                    X, index=adata.obs_names, columns=adata.var_names
                )

                if y is not None:
                    feature_df["_label"] = y

                csv_path = _ml_target(f"{modality_name}_ml_data.csv")
                feature_df.to_csv(csv_path)
                exported_files.append(f"{modality_name}_ml_data.csv")

            elif format == "pytorch":
                try:
                    import torch

                    X_tensor = torch.FloatTensor(X)
                    torch.save(X_tensor, _ml_target(f"{modality_name}_features.pt"))
                    exported_files.append(f"{modality_name}_features.pt")

                    if y is not None:
                        y_tensor = torch.LongTensor(y)
                        torch.save(y_tensor, _ml_target(f"{modality_name}_labels.pt"))
                        exported_files.append(f"{modality_name}_labels.pt")

                    metadata = {
                        "shape": list(X.shape),
                        "feature_names": adata.var_names.tolist(),
                        "sample_names": adata.obs_names.tolist(),
                        "label_column": label_column if y is not None else None,
                    }
                    torch.save(metadata, _ml_target(f"{modality_name}_metadata.pt"))
                    exported_files.append(f"{modality_name}_metadata.pt")

                except ImportError:
                    return "PyTorch not installed. Please install torch to export in PyTorch format."

            elif format == "tensorflow":
                try:
                    save_dict = {"features": X}
                    if y is not None:
                        save_dict["labels"] = y
                    save_dict["feature_names"] = adata.var_names.values
                    save_dict["sample_names"] = adata.obs_names.values

                    np.savez_compressed(
                        _ml_target(f"{modality_name}_tf_data.npz"), **save_dict
                    )
                    exported_files.append(f"{modality_name}_tf_data.npz")

                except (ManagedPathError, WorkspaceExportError):
                    raise  # the fixed refusal below, not the TensorFlow error text

            export_parameters = {
                "modality_name": modality_name,
                "format": format,
                "include_labels": include_labels,
                "label_column": label_column,
                "output_dir": output_dir,
            }
            data_manager.log_tool_usage(
                tool_name="export_for_ml_framework",
                parameters=export_parameters,
                description=f"Exported {len(exported_files)} files for {format}",
                ir=AnalysisStep(
                    operation="ml.export_for_ml_framework",
                    tool_name="export_for_ml_framework",
                    description=f"Export of '{modality_name}' for {format} (not replayed)",
                    library="lobster",
                    code_template="# export_for_ml_framework: files written to the workspace, not replayed",
                    imports=[],
                    parameters=dict(export_parameters),
                    parameter_schema={},
                    exportable=False,
                    replayable=False,
                ),
                agent=agent_name,
            )

            response = f"""Successfully exported '{modality_name}' for {format}!

**Export Summary:**
- Data shape: {X.shape[0]} samples x {X.shape[1]} features
- Format: {format}
- Labels included: {"Yes" if y is not None else "No"}"""

            if y is not None:
                response += f"\n- Label column: {label_column}"
                response += f"\n- Number of classes: {len(np.unique(y))}"

            response += f"\n\n**Exported files ({len(exported_files)}):**"
            for file in exported_files:
                file_path = export_path / file
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                response += f"\n- {file} ({size_mb:.1f} MB)"

            response += f"\n\n**Export directory**: {export_path}"

            ml_results["details"]["ml_export"] = response
            return response

        except WorkspaceExportError:
            # A late write-time refusal outside the workspace: the fixed message.
            return WORKSPACE_EXPORT_MESSAGE
        except ManagedPathError:
            # A late write-time refusal: the fixed message, no error log.
            return MANAGED_EXPORT_MESSAGE

    export_for_ml_framework.metadata = {"categories": ["UTILITY"], "provenance": True}
    export_for_ml_framework.tags = ["UTILITY"]

    @tool
    def create_ml_analysis_summary() -> str:
        """Create a comprehensive summary of all ML preprocessing steps performed."""
        summarised = list(ml_results["details"])
        if not summarised:
            data_manager.log_tool_usage(
                tool_name="create_ml_analysis_summary",
                parameters={},
                description="Summarised 0 earlier steps",
                ir=create_summary_ir("create_ml_analysis_summary", summarised),
                agent=agent_name,
            )
            return "No ML preprocessing steps have been performed yet. Run some ML tools first."

        summary = "# Machine Learning Data Preparation Summary\n\n"

        for step, details in ml_results["details"].items():
            summary += f"## {step.replace('_', ' ').title()}\n"
            summary += f"{details}\n\n"

        modalities = data_manager.list_modalities()
        if modalities:
            ml_modalities = [
                mod
                for mod in modalities
                if "ml_features" in mod.lower()
                or "train" in mod.lower()
                or "test" in mod.lower()
            ]

            summarised += ml_modalities
            summary += "## Current ML-Ready Modalities\n"
            summary += f"ML-prepared modalities ({len(ml_modalities)}): {', '.join(ml_modalities)}\n\n"

            summary += "### ML Modality Details:\n"
            for mod_name in ml_modalities:
                try:
                    adata = data_manager.get_modality(mod_name)
                    summary += f"- **{mod_name}**: {adata.n_obs} samples x {adata.n_vars} features\n"

                    key_cols = [
                        col
                        for col in adata.obs.columns
                        if col.lower()
                        in [
                            "ml_split",
                            "condition",
                            "cell_type",
                            "treatment",
                            "group",
                        ]
                    ]
                    if key_cols:
                        summary += f"  - ML annotations: {', '.join(key_cols)}\n"
                except Exception:
                    summary += f"- **{mod_name}**: Error accessing modality\n"

        ml_results["summary"] = summary
        logger.info(
            f"Created ML analysis summary with {len(ml_results['details'])} processing steps"
        )
        data_manager.log_tool_usage(
            tool_name="create_ml_analysis_summary",
            parameters={},
            description=f"Summarised {len(ml_results['details'])} earlier steps",
            ir=create_summary_ir("create_ml_analysis_summary", summarised),
            agent=agent_name,
        )
        return summary

    create_ml_analysis_summary.metadata = {
        "categories": ["SYNTHESIZE"],
        "provenance": True,
    }
    create_ml_analysis_summary.tags = ["SYNTHESIZE"]

    # -------------------------
    # DEEP LEARNING EMBEDDING TOOLS (scVI Integration)
    # -------------------------
    @tool
    def check_scvi_availability() -> str:
        """
        Check if scVI dependencies are available and provide installation instructions.

        Returns:
            str: Status message with availability and installation guidance
        """
        from lobster.services.analysis.scvi_embedding_service import (
            ScviEmbeddingService,
        )

        service = ScviEmbeddingService()
        availability_info = service.check_availability()

        if availability_info["ready_for_scvi"]:
            device = availability_info["hardware_recommendation"]["device"]
            info = availability_info["hardware_recommendation"]["info"]

            return f"""scVI is ready for deep learning embeddings!

**Hardware Configuration:**
- Compute device: {device.upper()}
- Hardware info: {info}

**Available Features:**
- Deep learning-based dimensionality reduction
- Batch correction with scVI models
- State-of-the-art single-cell embeddings
- GPU acceleration (if available)

You can now use `train_scvi_embedding()` to create deep learning embeddings."""
        else:
            hardware_rec = availability_info["hardware_recommendation"]
            missing = []
            if not availability_info["torch_available"]:
                missing.append("PyTorch")
            if not availability_info["scvi_available"]:
                missing.append("scVI")

            return f"""scVI dependencies not available

**Missing Dependencies:** {", ".join(missing)}

**Installation Instructions:**
{hardware_rec["command"]}

**Hardware Detected:** {hardware_rec["info"]}

After installation, restart your session and run this tool again."""

    check_scvi_availability.metadata = {"categories": ["UTILITY"], "provenance": False}
    check_scvi_availability.tags = ["UTILITY"]

    @tool
    def train_scvi_embedding(
        modality_name: str,
        n_latent: int = 10,
        n_layers: int = 2,
        n_hidden: int = 128,
        max_epochs: int = 400,
        batch_key: Optional[str] = None,
        use_gpu: bool = True,
        save_model: bool = True,
        batch_size: int = 128,
        early_stopping_patience: int = 10,
        dropout_rate: float = 0.1,
        gene_likelihood: str = "zinb",
        layer: Optional[str] = None,
    ) -> str:
        """
        Train scVI model for deep learning-based embedding and dimensionality reduction.

        scVI models raw counts. The data it trains on must hold non-negative
        integers; pass ``layer`` when the counts are in a layer.

        Args:
            modality_name: Name of the modality to process
            n_latent: Number of latent dimensions (embedding size, default: 10)
            n_layers: Number of hidden layers in the neural network (default: 2)
            n_hidden: Number of hidden units per layer (default: 128)
            max_epochs: Maximum training epochs (default: 400)
            batch_key: Column name for batch correction (optional)
            use_gpu: Whether to use GPU if available (default: True)
            save_model: Whether to save the trained model (default: True)
            batch_size: Training batch size (default: 128)
            early_stopping_patience: Epochs to wait before early stopping (default: 10)
            dropout_rate: Dropout rate for regularization (default: 0.1)
            gene_likelihood: Gene expression likelihood ("nb", "zinb", "poisson", default: "zinb")
            layer: Layer holding the raw counts to train on (None: X). Refused when
                the matrix holds negative or non-integer values

        Returns:
            str: Summary of scVI training results with embedding information
        """
        try:
            from lobster.services.analysis.scvi_embedding_service import (
                SCVI_SAVED_FILES,
                ScviEmbeddingService,
            )

            service = ScviEmbeddingService()
            if not service.check_availability()["ready_for_scvi"]:
                missing = [
                    name
                    for key, name in (
                        ("torch_available", "torch"),
                        ("scvi_available", "scvi-tools"),
                    )
                    if not service.check_availability().get(key, False)
                ]
                raise ToolRefusal(
                    "cannot train a scVI embedding",
                    f"{', '.join(missing) or 'the scVI dependencies'} are not installed.",
                    "Install lobster-ml[ml], then call the tool again.",
                )

            adata = require_modality(data_manager, modality_name)

            if batch_key and batch_key not in adata.obs.columns:
                raise ToolRefusal(
                    f"cannot correct for batch '{batch_key}'",
                    f"obs has no column '{batch_key}'.",
                    "Call the tool again with one of the obs columns, or without batch_key.",
                    list(adata.obs.columns),
                )

            model_save_path = None
            if save_model:
                if data_manager.workspace_path:
                    workspace = Path(data_manager.workspace_path)
                    models_dir = workspace / "models"
                    model_dir = models_dir / f"{modality_name}_scvi_model"
                    # The model folder carries the modality name: refuse a managed
                    # figure target (the folder, its creation and the files the native
                    # save writes in it) before anything is created or trained.
                    assert_inside_workspace(workspace, models_dir)
                    assert_inside_workspace(workspace, model_dir)
                    assert_export_allowed(workspace, models_dir)
                    assert_export_allowed(workspace, model_dir)
                    assert_dirs_allowed(workspace, model_dir)
                    for name in SCVI_SAVED_FILES:
                        assert_inside_workspace(workspace, model_dir / name)
                        assert_export_allowed(workspace, model_dir / name)
                    models_dir.mkdir(exist_ok=True)
                    model_save_path = str(model_dir)
                else:
                    model_save_path = f"{modality_name}_scvi_model"

            logger.info(f"Training scVI embedding for '{modality_name}': {adata.shape}")

            model_kwargs = {
                "n_layers": n_layers,
                "n_hidden": n_hidden,
                "n_latent": n_latent,
                "dropout_rate": dropout_rate,
            }
            train_kwargs = {
                "batch_size": batch_size,
                "early_stopping_patience": early_stopping_patience,
            }

            with _scvi_refusals():
                result = service.train_scvi_embedding(
                    adata=adata,
                    batch_key=batch_key,
                    layer=layer,
                    gene_likelihood=gene_likelihood,
                    max_epochs=max_epochs,
                    force_cpu=not use_gpu,
                    save_path=model_save_path,
                    train_kwargs=train_kwargs,
                    workspace_path=data_manager.workspace_path,
                    **model_kwargs,
                )

            # Handle error case (returns 2-tuple with None, error_info)
            if len(result) == 2:
                model, training_info = result
                error_type = training_info.get("error_type", "unknown_error")
                error_msg = training_info.get("error", "Training failed")
                return f"scVI training failed: {error_type} - {error_msg}"

            # Success case (returns 3-tuple: adata, stats, ir)
            adata, training_info, ir = result

            data_manager.modalities[modality_name] = adata

            data_manager.log_tool_usage(
                tool_name="train_scvi_embedding",
                parameters={
                    "modality_name": modality_name,
                    "n_latent": n_latent,
                    "max_epochs": max_epochs,
                    "batch_key": batch_key,
                    "device": training_info.get("device"),
                },
                description=f"Trained scVI model with {n_latent} latent dimensions",
                ir=ir,
                agent=agent_name,
            )

            response = f"""Successfully trained scVI embedding for '{modality_name}'!

**Deep Learning Model:**
- Architecture: scVI (single-cell Variational Inference)
- Latent dimensions: {training_info["n_latent"]}
- Hidden layers: {n_layers} x {n_hidden} units
- Training device: {training_info["device"].upper()}

**Training Results:**
- Dataset: {training_info["n_cells"]:,} cells x {training_info["n_genes"]:,} genes
- Embedding shape: {training_info["embedding_shape"]}
- Embeddings stored in: obsm['X_scvi']"""

            if batch_key:
                response += f"\n- Batch correction: Yes (using '{batch_key}')"

            if training_info["model_saved"]:
                response += "\n- Model saved: Yes"

            response += """

**Next Steps:**
The scVI embeddings are now available in modality.obsm['X_scvi'] and can be used for:
- Clustering with custom embeddings (set use_rep='X_scvi')
- Visualization (UMAP/t-SNE on scVI space)
- Batch-corrected downstream analysis"""

            ml_results["details"]["scvi_training"] = response
            return response

        except WorkspaceExportError:
            # The model folder is outside the workspace: nothing was saved.
            return WORKSPACE_EXPORT_MESSAGE
        except ManagedPathError:
            # The model folder is inside the managed figure folder: nothing was saved.
            return MANAGED_EXPORT_MESSAGE
        except ImportError as error:
            # The service names what is missing
            raise ToolRefusal(
                "cannot train a scVI embedding",
                str(error),
                "Install the named library, then call the tool again.",
            ) from error

    train_scvi_embedding.metadata = {"categories": ["ANALYZE"], "provenance": True}
    train_scvi_embedding.tags = ["ANALYZE"]

    @tool
    def cross_validate_classifier(
        modality_name: str,
        target_column: str,
        model_class: str = "LogisticRegression",
        n_splits: int = 5,
        feature_space_key: Optional[str] = None,
    ) -> str:
        """
        Estimate how well a classifier generalises: stratified k-fold cross-validation.

        Each fold trains on the rest of the data and scores the held-out rows, so
        the metrics are out-of-fold estimates, not the fit on all rows.

        Args:
            modality_name: Modality with features in X and the target in obs
            target_column: Column in obs with the class labels
            model_class: Classifier built fresh for every fold; one of
                LogisticRegression, RandomForestClassifier, XGBClassifier, SVC,
                GradientBoostingClassifier
            n_splits: Number of folds; every class needs at least this many rows
            feature_space_key: Use adata.obsm[key] instead of X (e.g. 'X_scvi')

        Returns:
            str: Fold count, model class and out-of-fold AUC
        """
        from lobster.services.quality.cross_validation_service import (
            CV_MODEL_CLASSES,
            CrossValidationService,
        )

        adata = require_modality(data_manager, modality_name)
        if model_class not in CV_MODEL_CLASSES:
            raise ToolRefusal(
                f"cannot cross-validate {model_class!r}",
                f"{model_class!r} is not a classifier the notebook cell can build.",
                f"Use one of: {', '.join(CV_MODEL_CLASSES)}.",
            )
        if target_column not in adata.obs.columns:
            raise ToolRefusal(
                "cannot cross-validate",
                f"target column {target_column!r} is not in obs.",
                f"Use a column of obs: {list(adata.obs.columns)[:10]}.",
            )
        class_sizes = adata.obs[target_column].value_counts()
        if class_sizes.min() < n_splits:
            raise ToolRefusal(
                "cannot cross-validate",
                f"the smallest class has {int(class_sizes.min())} rows; "
                f"{n_splits} folds need at least {n_splits} per class.",
                "Lower n_splits, or use a target with more rows per class.",
            )

        service = CrossValidationService()
        adata_out, stats, ir = service.stratified_kfold_cv(
            adata=adata,
            target_column=target_column,
            model_factory=_cv_model_factory(model_class),
            n_splits=n_splits,
            model_class=model_class,
            feature_space_key=feature_space_key,
        )
        data_manager.store_modality(
            name=modality_name,
            adata=adata_out,
            step_summary=f"{n_splits}-fold cross-validation of {model_class}",
        )
        data_manager.log_tool_usage(
            tool_name="cross_validate_classifier",
            parameters={
                "modality_name": modality_name,
                "target_column": target_column,
                "model_class": model_class,
                "n_splits": n_splits,
            },
            description=f"{n_splits}-fold cross-validation of {model_class}",
            ir=ir,
        )

        auc = stats["metrics"].get("roc_auc")
        auc_text = (
            f"AUC {auc['mean']:.3f} ± {auc['std']:.3f}" if auc else "AUC not computed"
        )
        return (
            f"Cross-validated {model_class} on '{target_column}': {n_splits} folds.\n"
            f"Out-of-fold {auc_text}.\n"
            f"Stored in adata.uns['cross_validation_{model_class}'] of '{modality_name}'."
        )

    cross_validate_classifier.metadata = {"categories": ["ANALYZE"], "provenance": True}
    cross_validate_classifier.tags = ["ANALYZE"]

    # -------------------------
    # TOOL REGISTRY
    # -------------------------
    # Feature selection is part of this agent (ST-1): the selection tools run on *_train
    fs_tools = create_feature_selection_tools(data_manager, agent_name=agent_name)
    base_tools = (
        [
            check_ml_ready_modalities,
            prepare_ml_features,
            create_ml_splits,
            export_for_ml_framework,
            create_ml_analysis_summary,
            check_scvi_availability,
            train_scvi_embedding,
            cross_validate_classifier,
        ]
        + fs_tools
        + [create_feature_selection_results_tool(data_manager)]
    )

    return build_expert(
        AGENT_CONFIG.name,
        data_manager,
        with_tool_contract(base_tools),
        create_ml_expert_prompt(),
        agent_name=agent_name,
        state_schema=MachineLearningExpertState,
        callback_handler=callback_handler,
        delegation_tools=delegation_tools,
        workspace_path=workspace_path,
        provider_override=provider_override,
        model_override=model_override,
        inference_context=inference_context,
        model_factory=model_factory,
        code_tool_default=AGENT_CONFIG.code_tool_default,
    )
