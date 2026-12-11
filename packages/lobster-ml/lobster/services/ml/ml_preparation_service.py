"""
ML Preparation Service for machine learning workflow support.

This service provides stateless ML data preparation operations including:
- ML readiness assessment
- Feature engineering (selection, normalization, scaling)
- Train/validation/test splits (stratified)
- Framework-specific export (sklearn, pytorch, tensorflow)
- ML workflow summaries

All methods return 3-tuples: (result, stats, AnalysisStep) for provenance tracking.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from lobster.core.utils.dtype_guards import is_text_dtype
from lobster.core.provenance.analysis_ir import AnalysisStep, ParameterSpec

if TYPE_CHECKING:
    from anndata import AnnData

logger = logging.getLogger(__name__)

#: The feature selections select_ml_features computes.
FEATURE_SELECTIONS = ("highly_variable", "pca", "all", "marker_genes")

SCANPY_MISSING = (
    "feature_selection='highly_variable' needs scanpy, which is not installed. "
    "Install lobster-ml[singlecell], or use feature_selection='pca' or 'all'."
)

# Exported notebooks pass one ``adata`` from cell to cell, but ML steps work on
# named modalities (a dataset, its splits, their features). ML IR cells keep
# them in ``lobster_modalities``. Each ML cell first checks whether a non-ML
# cell has rebound ``adata`` since the last ML cell; if so it starts a new
# epoch, and every name registered in an earlier epoch is refused (it may or
# may not still mean the same data) until an ML cell registers it again.
# The exporter's input-load cell resets this stopgap once per notebook run.
# Only the first input can bind an unregistered name to loaded ``adata``;
# later inputs must already have been produced/registered by this run.
ML_NOTEBOOK_BINDINGS = (
    "lobster_modalities = globals().setdefault('lobster_modalities', {})\n"
    "lobster_registered = globals().setdefault('lobster_registered', {})\n"
    "lobster_epoch = globals().get('lobster_epoch', 0)\n"
    "if 'lobster_last_output' in globals() and lobster_last_output is not adata:\n"
    "    lobster_epoch += 1  # a non-ML cell rebound adata\n"
    "def lobster_register(name, value):\n"
    "    lobster_modalities[name] = value\n"
    "    lobster_registered[name] = lobster_epoch\n"
    "def lobster_lookup(name):\n"
    "    known = lobster_modalities.get(name)\n"
    "    if known is None or known is adata:\n"
    "        return known\n"
    "    if lobster_registered.get(name, -1) < lobster_epoch:\n"
    "        raise ValueError(\n"
    "            f'Ambiguous input {name!r}: a non-ML step changed adata after this '\n"
    "            'modality was registered, so replay cannot tell which data it used.'\n"
    "        )\n"
    "    return known\n"
    "def lobster_input(name):\n"
    "    known = lobster_lookup(name)\n"
    "    if known is None and lobster_modalities:\n"
    "        raise ValueError(\n"
    "            f'Unregistered ML input {name!r}: this notebook did not load or '\n"
    "            'produce that modality; refusing to reuse the current adata.'\n"
    "        )\n"
    "    value = adata if known is None else known\n"
    "    lobster_register(name, value)\n"
    "    return value\n"
)


def _top_highly_variable(var: pd.DataFrame, n_features: int) -> Tuple[np.ndarray, int]:
    """Positions of at most ``n_features`` highly variable genes, and how many
    tied genes were dropped to get there.

    scanpy keeps every gene tied at its dispersion cutoff, so it can flag more
    genes than asked for. Ties among the genes scanpy flags are broken by
    normalised dispersion, then gene name; scanpy's own cutoff can depend on
    input order.
    """
    positions = np.where(var["highly_variable"].to_numpy())[0]
    n_trimmed = max(len(positions) - n_features, 0)
    if n_trimmed:
        dispersion = var["dispersions_norm"].to_numpy()[positions]
        names = var.index.to_numpy()[positions].astype(str)
        order = np.lexsort((names, -dispersion))
        positions = np.sort(positions[order[:n_features]])
    return positions, n_trimmed


class MLPreparationService:
    """
    Stateless service for ML data preparation workflows.

    This service operates on AnnData objects and returns processed results
    without maintaining internal state. All methods follow the 3-tuple pattern:
    (result, stats, AnalysisStep) for consistency with Lobster's service architecture.
    """

    def __init__(self):
        """Initialize MLPreparationService (stateless)."""
        pass

    # =========================================================================
    # PUBLIC API: ML Readiness Assessment
    # =========================================================================

    def check_ml_readiness(
        self, adata: "AnnData", modality_name: str
    ) -> Tuple[Dict[str, Any], Dict[str, Any], AnalysisStep]:
        """
        Check if data is ready for machine learning workflows.

        Args:
            adata: AnnData object to assess
            modality_name: Name of the modality for context

        Returns:
            Tuple of (readiness_report, stats, AnalysisStep)
        """
        # Basic data structure checks
        checks = {
            "has_expression_data": adata.X is not None,
            "sufficient_samples": adata.n_obs >= 10,
            "sufficient_features": adata.n_vars >= 50,
            "no_missing_values": not np.any(
                pd.isna(adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X)
            ),
            "has_metadata": len(adata.obs.columns) > 0,
            "numeric_data": True,  # Assume true for now
        }

        # Advanced checks based on modality type
        modality_type = self._detect_modality_type(modality_name)

        if modality_type in ["single_cell_rna_seq", "bulk_rna_seq"]:
            # Transcriptomics-specific checks
            checks.update(
                {
                    "gene_symbols_available": "gene_symbols" in adata.var.columns
                    or is_text_dtype(adata.var.index),
                    "count_data": (
                        np.all(adata.X >= 0) if hasattr(adata.X, "__iter__") else True
                    ),
                    "reasonable_gene_count": 500 <= adata.n_vars <= 50000,
                }
            )
        elif "proteomics" in modality_type:
            # Proteomics-specific checks
            checks.update(
                {
                    "protein_identifiers": len(adata.var.index) > 0,
                    "reasonable_protein_count": 10 <= adata.n_vars <= 10000,
                    "positive_values": (
                        np.all(adata.X >= 0) if hasattr(adata.X, "__iter__") else True
                    ),
                }
            )

        # Calculate overall readiness score
        passed_checks = sum(checks.values())
        total_checks = len(checks)
        readiness_score = passed_checks / total_checks

        # Determine readiness level
        if readiness_score >= 0.9:
            readiness_level = "excellent"
        elif readiness_score >= 0.75:
            readiness_level = "good"
        elif readiness_score >= 0.5:
            readiness_level = "fair"
        else:
            readiness_level = "poor"

        # Compile results
        result = {
            "modality_type": modality_type,
            "shape": adata.shape,
            "readiness_score": readiness_score,
            "readiness_level": readiness_level,
            "checks": checks,
            "recommendations": self._generate_ml_recommendations(checks, modality_type),
        }

        stats = {
            "modality_name": modality_name,
            "readiness_score": readiness_score,
            "readiness_level": readiness_level,
            "passed_checks": passed_checks,
            "total_checks": total_checks,
            "timestamp": datetime.now().isoformat(),
        }

        ir = self._create_readiness_ir(modality_name, readiness_score, readiness_level)

        logger.info(
            f"ML readiness check for {modality_name}: {readiness_level} "
            f"({readiness_score:.2%})"
        )

        return result, stats, ir

    # =========================================================================
    # PUBLIC API: Feature Preparation
    # =========================================================================

    def prepare_ml_features(
        self,
        adata: "AnnData",
        modality_name: str,
        feature_selection: str = "variance",
        n_features: int = 2000,
        normalization: str = "log1p",
        scaling: str = "standard",
    ) -> Tuple["AnnData", Dict[str, Any], AnalysisStep]:
        """
        Prepare ML-ready feature matrices from biological data.

        Args:
            adata: AnnData object to process
            modality_name: Name of the modality
            feature_selection: Method ('variance', 'correlation', 'chi2', 'mutual_info')
            n_features: Number of features to select
            normalization: Method ('log1p', 'cpm', 'none')
            scaling: Method ('standard', 'minmax', 'robust', 'none')

        Returns:
            Tuple of (processed_adata, stats, AnalysisStep)
        """
        try:
            from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
        except ImportError:
            raise ImportError(
                "scikit-learn is required for ML feature preparation. "
                "Install with: pip install scikit-learn"
            )

        # Import anndata for creating new object
        try:
            import anndata as ad
        except ImportError:
            raise ImportError("anndata is required. Install with: pip install anndata")

        # Try to import scanpy
        try:
            import scanpy as sc

            scanpy_available = True
        except ImportError:
            scanpy_available = False
            logger.warning("Scanpy not available - using basic processing")

        adata_copy = adata.copy()
        processing_steps = []

        # Step 1: Normalization
        if normalization == "log1p":
            if scanpy_available:
                sc.pp.normalize_total(adata_copy, target_sum=1e4)
                sc.pp.log1p(adata_copy)
            else:
                X = (
                    adata_copy.X.toarray()
                    if hasattr(adata_copy.X, "toarray")
                    else adata_copy.X
                )
                X = np.log1p(X / np.sum(X, axis=1, keepdims=True) * 1e4)
                adata_copy.X = X
            processing_steps.append(f"Applied {normalization} normalization")
        elif normalization == "cpm":
            if scanpy_available:
                sc.pp.normalize_total(adata_copy, target_sum=1e6)
            else:
                X = (
                    adata_copy.X.toarray()
                    if hasattr(adata_copy.X, "toarray")
                    else adata_copy.X
                )
                X = X / np.sum(X, axis=1, keepdims=True) * 1e6
                adata_copy.X = X
            processing_steps.append("Applied CPM normalization")

        # Step 2: Feature Selection
        X = adata_copy.X.toarray() if hasattr(adata_copy.X, "toarray") else adata_copy.X

        n_tied_features_trimmed = 0
        if feature_selection == "variance" and scanpy_available:
            sc.pp.highly_variable_genes(
                adata_copy, n_top_genes=min(n_features, adata_copy.n_vars)
            )
            selected_indices, n_tied_features_trimmed = _top_highly_variable(
                adata_copy.var, n_features
            )
        elif feature_selection == "variance":
            variances = np.var(X, axis=0)
            selected_indices = np.argsort(variances)[-n_features:]
        else:
            variances = np.var(X, axis=0)
            selected_indices = np.argsort(variances)[-n_features:]

        X_selected = X[:, selected_indices]
        selected_feature_names = adata_copy.var_names[selected_indices]
        processing_steps.append(
            f"Selected {len(selected_indices)} features using {feature_selection}"
        )
        if n_tied_features_trimmed:
            processing_steps.append(
                f"Left out {n_tied_features_trimmed} of the genes tied at the highly "
                "variable cutoff, by dispersion and then gene name"
            )

        # Step 3: Scaling
        if scaling == "standard":
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_selected)
            processing_steps.append("Applied standard scaling")
        elif scaling == "minmax":
            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X_selected)
            processing_steps.append("Applied min-max scaling")
        elif scaling == "robust":
            scaler = RobustScaler()
            X_scaled = scaler.fit_transform(X_selected)
            processing_steps.append("Applied robust scaling")
        else:
            X_scaled = X_selected
            scaler = None

        # Create new AnnData with processed features
        adata_processed = ad.AnnData(
            X=X_scaled,
            obs=adata_copy.obs.copy(),
            var=pd.DataFrame(index=selected_feature_names),
        )

        # Add processing metadata
        adata_processed.uns["ml_processing"] = {
            "source_modality": modality_name,
            "feature_selection": feature_selection,
            "n_features_selected": len(selected_indices),
            "normalization": normalization,
            "scaling": scaling,
            "processing_steps": processing_steps,
            "selected_indices": selected_indices.tolist(),
            "original_feature_names": list(adata.var_names),
            "timestamp": datetime.now().isoformat(),
        }

        stats = {
            "source_modality": modality_name,
            "original_shape": adata.shape,
            "processed_shape": adata_processed.shape,
            "n_features_selected": len(selected_indices),
            "n_tied_features_trimmed": n_tied_features_trimmed,
            "processing_steps": processing_steps,
            "timestamp": datetime.now().isoformat(),
        }

        ir = self._create_feature_prep_ir(
            modality_name,
            feature_selection,
            n_features,
            normalization,
            scaling,
        )

        logger.info(
            f"ML feature preparation: {modality_name} "
            f"{adata.shape} -> {adata_processed.shape}"
        )

        return adata_processed, stats, ir

    # =========================================================================
    # PUBLIC API: Train/Validation/Test Splits
    # =========================================================================

    def create_ml_splits(
        self,
        adata: "AnnData",
        modality_name: str,
        target_column: Optional[str] = None,
        test_size: float = 0.2,
        validation_size: float = 0.1,
        stratify: bool = True,
        random_state: int = 42,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], AnalysisStep]:
        """
        Create stratified train/validation/test splits for ML workflows.

        Args:
            adata: AnnData object to split
            modality_name: Name of the modality
            target_column: Column in obs for stratification (None = random)
            test_size: Proportion for test set
            validation_size: Proportion for validation set
            stratify: Whether to stratify by target_column
            random_state: Random seed

        Returns:
            Tuple of (split_metadata, stats, AnalysisStep)
        """
        try:
            from sklearn.model_selection import train_test_split
        except ImportError:
            raise ImportError(
                "scikit-learn required for ML splits. Install with: pip install scikit-learn"
            )

        n_samples = adata.n_obs
        sample_indices = np.arange(n_samples)

        # Prepare target and stratification
        if target_column and target_column in adata.obs.columns:
            target = adata.obs[target_column].values
            if stratify:
                unique_classes, counts = np.unique(target, return_counts=True)
                min_class_count = np.min(counts)
                min_required = max(2, int(1 / min(test_size, validation_size)))

                if min_class_count < min_required:
                    logger.warning(
                        f"Insufficient samples for stratification. "
                        f"Min class: {min_class_count}, need: {min_required}"
                    )
                    stratify = False
                    target = None
        else:
            target = None
            stratify = False

        # Create train/temp split
        if stratify and target is not None:
            train_idx, temp_idx = train_test_split(
                sample_indices,
                test_size=test_size + validation_size,
                stratify=target,
                random_state=random_state,
            )
            temp_target = target[temp_idx]
        else:
            train_idx, temp_idx = train_test_split(
                sample_indices,
                test_size=test_size + validation_size,
                random_state=random_state,
            )
            temp_target = None

        # Create validation/test split
        if len(temp_idx) > 1 and validation_size > 0:
            val_test_ratio = test_size / (test_size + validation_size)

            if stratify and temp_target is not None:
                val_idx, test_idx = train_test_split(
                    temp_idx,
                    test_size=val_test_ratio,
                    stratify=temp_target,
                    random_state=random_state,
                )
            else:
                val_idx, test_idx = train_test_split(
                    temp_idx, test_size=val_test_ratio, random_state=random_state
                )
        else:
            test_idx = temp_idx
            val_idx = np.array([])

        # Create split metadata
        splits = {
            "train": {
                "indices": train_idx.tolist(),
                "size": len(train_idx),
                "proportion": len(train_idx) / n_samples,
            },
            "validation": (
                {
                    "indices": val_idx.tolist(),
                    "size": len(val_idx),
                    "proportion": len(val_idx) / n_samples,
                }
                if len(val_idx) > 0
                else None
            ),
            "test": {
                "indices": test_idx.tolist(),
                "size": len(test_idx),
                "proportion": len(test_idx) / n_samples,
            },
        }

        # Add target distribution
        if target is not None:
            for split_name, split_info in splits.items():
                if split_info is not None:
                    split_indices = split_info["indices"]
                    split_target = target[split_indices]
                    unique, counts = np.unique(split_target, return_counts=True)
                    split_info["target_distribution"] = dict(
                        zip(unique, counts.tolist())
                    )

        result = {
            "modality": modality_name,
            "target_column": target_column,
            "stratified": stratify,
            "test_size": test_size,
            "validation_size": validation_size,
            "random_state": random_state,
            "n_samples": n_samples,
            "splits": splits,
            "timestamp": datetime.now().isoformat(),
        }

        stats = {
            "modality_name": modality_name,
            "train_size": len(train_idx),
            "validation_size": len(val_idx),
            "test_size": len(test_idx),
            "stratified": stratify,
            "timestamp": datetime.now().isoformat(),
        }

        ir = self._create_splits_ir(
            modality_name,
            target_column,
            test_size,
            validation_size,
            stratify,
            random_state,
        )

        logger.info(
            f"ML splits created for {modality_name}: "
            f"train({len(train_idx)}) / val({len(val_idx)}) / test({len(test_idx)})"
        )

        return result, stats, ir

    # =========================================================================
    # PUBLIC API: Framework Export
    # =========================================================================

    def export_for_ml_framework(
        self,
        adata: "AnnData",
        modality_name: str,
        output_dir: Path,
        framework: str = "sklearn",
        split: Optional[str] = None,
        target_column: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], AnalysisStep]:
        """
        Export data in formats suitable for ML frameworks.

        Args:
            adata: AnnData object to export
            modality_name: Name of the modality
            output_dir: Directory to save exports
            framework: Target framework ('sklearn', 'pytorch', 'tensorflow', 'xgboost')
            split: Specific split ('train', 'validation', 'test', or None for all)
            target_column: Target column for supervised learning

        Returns:
            Tuple of (export_info, stats, AnalysisStep)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Get data matrix
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X

        # Get target
        y = None
        if target_column and target_column in adata.obs.columns:
            y = adata.obs[target_column].values

        # Get splits
        splits_info = adata.uns.get("ml_splits", {})
        splits = splits_info.get("splits", {})

        result = {
            "modality": modality_name,
            "framework": framework,
            "shape": X.shape,
            "has_target": y is not None,
            "target_column": target_column,
            "export_timestamp": datetime.now().isoformat(),
            "files": {},
        }

        # Framework-specific export
        if framework == "sklearn":
            if split is None:
                np.save(output_dir / f"{modality_name}_X.npy", X)
                result["files"]["features"] = str(output_dir / f"{modality_name}_X.npy")
                if y is not None:
                    np.save(output_dir / f"{modality_name}_y.npy", y)
                    result["files"]["target"] = str(
                        output_dir / f"{modality_name}_y.npy"
                    )
            else:
                if split in splits:
                    indices = splits[split]["indices"]
                    X_split = X[indices]
                    np.save(output_dir / f"{modality_name}_{split}_X.npy", X_split)
                    result["files"][f"{split}_features"] = str(
                        output_dir / f"{modality_name}_{split}_X.npy"
                    )
                    if y is not None:
                        y_split = y[indices]
                        np.save(output_dir / f"{modality_name}_{split}_y.npy", y_split)
                        result["files"][f"{split}_target"] = str(
                            output_dir / f"{modality_name}_{split}_y.npy"
                        )

        elif framework == "pytorch":
            try:
                import torch

                if split is None:
                    X_tensor = torch.FloatTensor(X)
                    torch.save(X_tensor, output_dir / f"{modality_name}_X.pt")
                    result["files"]["features"] = str(
                        output_dir / f"{modality_name}_X.pt"
                    )
                    if y is not None:
                        y_tensor = (
                            torch.LongTensor(y)
                            if y.dtype.kind in ["i", "u"]
                            else torch.FloatTensor(y)
                        )
                        torch.save(y_tensor, output_dir / f"{modality_name}_y.pt")
                        result["files"]["target"] = str(
                            output_dir / f"{modality_name}_y.pt"
                        )
                else:
                    if split in splits:
                        indices = splits[split]["indices"]
                        X_split = X[indices]
                        X_tensor = torch.FloatTensor(X_split)
                        torch.save(
                            X_tensor, output_dir / f"{modality_name}_{split}_X.pt"
                        )
                        result["files"][f"{split}_features"] = str(
                            output_dir / f"{modality_name}_{split}_X.pt"
                        )
                        if y is not None:
                            y_split = y[indices]
                            y_tensor = (
                                torch.LongTensor(y_split)
                                if y_split.dtype.kind in ["i", "u"]
                                else torch.FloatTensor(y_split)
                            )
                            torch.save(
                                y_tensor, output_dir / f"{modality_name}_{split}_y.pt"
                            )
                            result["files"][f"{split}_target"] = str(
                                output_dir / f"{modality_name}_{split}_y.pt"
                            )
            except ImportError as error:
                raise ImportError(
                    f"framework='pytorch' needs torch, which is not installed "
                    f"({error}). Install lobster-ml[ml], or export with "
                    "framework='sklearn'."
                ) from error

        # Export metadata
        metadata = {
            "feature_names": list(adata.var_names),
            "sample_names": list(adata.obs_names),
            "shape": X.shape,
            "modality_metadata": dict(adata.obs.dtypes.astype(str)),
            "processing_info": adata.uns.get("ml_processing", {}),
            "splits_info": splits_info,
        }

        metadata_path = output_dir / f"{modality_name}_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        result["files"]["metadata"] = str(metadata_path)

        stats = {
            "modality_name": modality_name,
            "framework": framework,
            "files_created": len(result["files"]),
            "output_dir": str(output_dir),
            "timestamp": datetime.now().isoformat(),
        }

        ir = self._create_export_ir(modality_name, framework, split, target_column)

        logger.info(
            f"ML export completed: {modality_name} -> {framework} "
            f"({len(result['files'])} files)"
        )

        return result, stats, ir

    # =========================================================================
    # PUBLIC API: ML Summary
    # =========================================================================

    def get_ml_summary(
        self, adata: "AnnData", modality_name: str
    ) -> Tuple[Dict[str, Any], Dict[str, Any], None]:
        """
        Get comprehensive ML workflow summary.

        Args:
            adata: AnnData object to summarize
            modality_name: Name of the modality

        Returns:
            Tuple of (summary, stats, None) - No IR for query operations
        """
        summary = {
            "modality_name": modality_name,
            "modality_type": self._detect_modality_type(modality_name),
            "shape": adata.shape,
            "data_type": str(adata.X.dtype) if hasattr(adata.X, "dtype") else "unknown",
        }

        # Feature processing info
        if "ml_processing" in adata.uns:
            processing_info = adata.uns["ml_processing"]
            summary["feature_processing"] = {
                "processed": True,
                "source_modality": processing_info.get("source_modality"),
                "n_features_selected": processing_info.get("n_features_selected"),
                "processing_steps": processing_info.get("processing_steps", []),
            }
        else:
            summary["feature_processing"] = {"processed": False}

        # Splits info
        if "ml_splits" in adata.uns:
            splits_info = adata.uns["ml_splits"]
            splits = splits_info.get("splits", {})
            summary["splits"] = {
                "created": True,
                "stratified": splits_info.get("stratified", False),
                "target_column": splits_info.get("target_column"),
                "train_size": splits.get("train", {}).get("size", 0),
                "validation_size": (
                    splits.get("validation", {}).get("size", 0)
                    if splits.get("validation")
                    else 0
                ),
                "test_size": splits.get("test", {}).get("size", 0),
            }
        else:
            summary["splits"] = {"created": False}

        # Metadata columns
        categorical_columns = []
        numerical_columns = []
        for col in adata.obs.columns:
            if adata.obs[col].dtype.kind in ["O", "S"]:
                categorical_columns.append(col)
            elif adata.obs[col].dtype.kind in ["i", "u", "f"]:
                numerical_columns.append(col)

        summary["metadata"] = {
            "categorical_columns": categorical_columns,
            "numerical_columns": numerical_columns,
            "total_metadata_columns": len(adata.obs.columns),
        }

        stats = {
            "modality_name": modality_name,
            "has_processing": "ml_processing" in adata.uns,
            "has_splits": "ml_splits" in adata.uns,
            "timestamp": datetime.now().isoformat(),
        }

        logger.info(f"ML summary generated for {modality_name}")

        return summary, stats, None  # No IR for query operations

    # =========================================================================
    # HELPER METHODS
    # =========================================================================

    def _detect_modality_type(self, modality_name: str) -> str:
        """Detect modality type from name."""
        name_lower = modality_name.lower()

        if (
            "transcriptomics" in name_lower
            or "rna" in name_lower
            or "geo" in name_lower
        ):
            if "single_cell" in name_lower or "sc" in name_lower:
                return "single_cell_rna_seq"
            else:
                return "bulk_rna_seq"
        elif "proteomics" in name_lower or "protein" in name_lower:
            if "ms" in name_lower or "mass" in name_lower:
                return "mass_spectrometry_proteomics"
            else:
                return "affinity_proteomics"

        return "unknown"

    def _generate_ml_recommendations(
        self, checks: Dict[str, bool], modality_type: str
    ) -> List[str]:
        """Generate ML-specific recommendations."""
        recommendations = []

        if not checks.get("sufficient_samples", True):
            recommendations.append(
                "Consider data augmentation or collecting more samples (minimum 10 recommended)"
            )

        if not checks.get("sufficient_features", True):
            recommendations.append(
                "Feature count is low - consider feature selection strategies"
            )

        if not checks.get("no_missing_values", True):
            recommendations.append(
                "Handle missing values through imputation or removal"
            )

        if not checks.get("has_metadata", True):
            recommendations.append("Add sample metadata for supervised learning tasks")

        if modality_type in ["single_cell_rna_seq", "bulk_rna_seq"]:
            if not checks.get("reasonable_gene_count", True):
                recommendations.append(
                    "Gene count outside typical range - verify data quality"
                )
            if not checks.get("count_data", True):
                recommendations.append(
                    "Negative values detected - ensure proper preprocessing for count data"
                )

        if len(recommendations) == 0:
            recommendations.append("Data appears ML-ready!")

        return recommendations

    # =========================================================================
    # PROVENANCE IR GENERATION
    # =========================================================================

    def _create_readiness_ir(
        self, modality_name: str, readiness_score: float, readiness_level: str
    ) -> AnalysisStep:
        """Create IR for ML readiness check."""
        parameter_schema = {
            "modality_name": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=modality_name,
                required=True,
                description="Name of the modality to assess",
            ),
        }

        code_template = """# ML Readiness Assessment
import numpy as np
import pandas as pd

modality_name = {{ modality_name | string | repr }}

# Basic data structure checks
checks = {
    "has_expression_data": adata.X is not None,
    "sufficient_samples": adata.n_obs >= 10,
    "sufficient_features": adata.n_vars >= 50,
    "no_missing_values": not np.any(
        pd.isna(adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X)
    ),
    "has_metadata": len(adata.obs.columns) > 0,
    "numeric_data": True,
}

# Detect modality type for specific checks
modality_type = "unknown"
name_lower = modality_name.lower()
if "transcriptomics" in name_lower or "rna" in name_lower or "geo" in name_lower:
    if "single_cell" in name_lower or "sc" in name_lower:
        modality_type = "single_cell_rna_seq"
    else:
        modality_type = "bulk_rna_seq"
elif "proteomics" in name_lower or "protein" in name_lower:
    modality_type = "mass_spectrometry_proteomics"

# Modality-specific checks
if modality_type in ["single_cell_rna_seq", "bulk_rna_seq"]:
    checks.update({
        "gene_symbols_available": "gene_symbols" in adata.var.columns or adata.var.index.dtype.kind in "OSU",
        "count_data": np.all(adata.X >= 0) if hasattr(adata.X, "__iter__") else True,
        "reasonable_gene_count": 500 <= adata.n_vars <= 50000,
    })
elif "proteomics" in modality_type:
    checks.update({
        "protein_identifiers": len(adata.var.index) > 0,
        "reasonable_protein_count": 10 <= adata.n_vars <= 10000,
        "positive_values": np.all(adata.X >= 0) if hasattr(adata.X, "__iter__") else True,
    })

# Calculate readiness score
passed_checks = sum(checks.values())
total_checks = len(checks)
readiness_score = passed_checks / total_checks

# Determine readiness level
if readiness_score >= 0.9:
    readiness_level = "excellent"
elif readiness_score >= 0.75:
    readiness_level = "good"
elif readiness_score >= 0.5:
    readiness_level = "fair"
else:
    readiness_level = "poor"

# Generate recommendations
recommendations = []
if not checks.get("sufficient_samples", True):
    recommendations.append("Consider data augmentation or collecting more samples (minimum 10 recommended)")
if not checks.get("sufficient_features", True):
    recommendations.append("Feature count is low - consider feature selection strategies")
if not checks.get("no_missing_values", True):
    recommendations.append("Handle missing values through imputation or removal")
if not checks.get("has_metadata", True):
    recommendations.append("Add sample metadata for supervised learning tasks")
if len(recommendations) == 0:
    recommendations.append("Data appears ML-ready!")

# Store readiness report
readiness_report = {
    "modality_type": modality_type,
    "shape": adata.shape,
    "readiness_score": readiness_score,
    "readiness_level": readiness_level,
    "checks": checks,
    "recommendations": recommendations,
}

print(f"ML Readiness: {readiness_level} ({readiness_score:.2%})")
print(f"Passed {passed_checks}/{total_checks} checks")
print(f"Recommendations: {recommendations}")
"""

        return AnalysisStep(
            operation="ml_preparation.check_ml_readiness",
            tool_name="MLPreparationService.check_ml_readiness",
            description=f"ML readiness check for {modality_name}: {readiness_level}",
            library="lobster",
            imports=[
                "import numpy as np",
                "import pandas as pd",
            ],
            code_template=code_template,
            parameters={
                "modality_name": modality_name,
                "readiness_score": readiness_score,
                "readiness_level": readiness_level,
            },
            parameter_schema=parameter_schema,
            input_entities=[modality_name],
            output_entities=["readiness_report"],
            execution_context={
                "operation_type": "ml_readiness",
                "timestamp": datetime.now().isoformat(),
            },
        )

    # =========================================================================
    # PUBLIC API: Agent feature preparation (selection, zero handling, scaling)
    # =========================================================================

    def select_ml_features(
        self,
        adata: "AnnData",
        modality_name: str,
        feature_selection: str = "highly_variable",
        n_features: int = 2000,
        scale: bool = True,
        handle_zeros: str = "keep",
        split_binding: Optional[Dict[str, str]] = None,
    ) -> Tuple["AnnData", Dict[str, Any], AnalysisStep]:
        """
        Select, clean and scale features for ML, as the ML expert's
        ``prepare_ml_features`` tool does.

        Args:
            adata: AnnData object to process (not modified)
            modality_name: Name of the source modality (recorded in uns)
            feature_selection: "highly_variable", "pca", "all" or "marker_genes"
            n_features: Number of features to select
            scale: Z-score each feature (scanpy ``pp.scale``)
            handle_zeros: "keep", "remove" (drop features >=90% zeros) or
                "impute" (replace zeros with the feature's non-zero mean)
            split_binding: For a split made by create_ml_splits, its tag
                ({"modality", "split", "split_id"}). Only affects the IR: the
                notebook passes one ``adata`` along, so the IR takes this exact
                split from the notebook's ``lobster_modalities`` and refuses
                to run if it is not there.

        Returns:
            Tuple of (ml_ready_adata, stats, AnalysisStep). The IR calls this
            method again, so a notebook reproduces the same feature matrix.
        """
        import anndata

        adata_ml = adata.copy()
        n_tied_features_trimmed = 0

        if feature_selection not in FEATURE_SELECTIONS:
            raise ValueError(
                f"Unknown feature_selection '{feature_selection}'. "
                f"Use one of: {', '.join(FEATURE_SELECTIONS)}."
            )

        if feature_selection == "highly_variable":
            if "highly_variable" in adata_ml.var.columns:
                keep = adata_ml.var.highly_variable
            else:
                try:
                    import scanpy as sc
                except ImportError:
                    raise ImportError(SCANPY_MISSING) from None
                sc.pp.highly_variable_genes(adata_ml, n_top_genes=n_features)
                keep, n_tied_features_trimmed = _top_highly_variable(
                    adata_ml.var, n_features
                )
            adata_ml = adata_ml[:, keep]

        elif feature_selection == "pca":
            n_comps = min(n_features, adata_ml.shape[1] - 1)
            if "X_pca" in adata_ml.obsm:
                pca_data = adata_ml.obsm["X_pca"][:, :n_features]
            else:
                try:
                    import scanpy as sc

                    sc.pp.pca(adata_ml, n_comps=n_comps)
                    pca_data = adata_ml.obsm["X_pca"][:, :n_features]
                except ImportError:
                    # Without scanpy: the same zero-centred PCA from scikit-learn.
                    from sklearn.decomposition import PCA

                    X = (
                        adata_ml.X.toarray()
                        if hasattr(adata_ml.X, "toarray")
                        else adata_ml.X
                    )
                    pca_data = PCA(n_components=n_comps, random_state=0).fit_transform(
                        np.asarray(X, dtype=float)
                    )
            adata_ml = anndata.AnnData(
                X=pca_data,
                obs=adata_ml.obs.copy(),
                var=pd.DataFrame(
                    index=[f"PC{i + 1}" for i in range(pca_data.shape[1])]
                ),
            )

        elif feature_selection == "marker_genes":
            if "rank_genes_groups" not in adata_ml.uns:
                raise ValueError(
                    "feature_selection='marker_genes' needs uns['rank_genes_groups'] "
                    "from a differential expression run."
                )
            else:
                marker_genes = []
                groups_key = adata_ml.uns["rank_genes_groups"]["params"]["groupby"]
                for group in adata_ml.obs[groups_key].unique():
                    genes = adata_ml.uns["rank_genes_groups"]["names"][group][
                        : n_features // 10
                    ]
                    marker_genes.extend(genes)
                # Sorted so the selected features do not depend on set ordering.
                marker_genes = sorted(set(marker_genes))[:n_features]
                available_markers = [g for g in marker_genes if g in adata_ml.var_names]
                if not available_markers:
                    raise ValueError(
                        "None of the marker genes in uns['rank_genes_groups'] is in "
                        "this modality's features."
                    )
                adata_ml = adata_ml[:, available_markers]

        if handle_zeros == "remove":
            from scipy.sparse import issparse

            if hasattr(adata_ml.X, "nnz"):
                X_csc = adata_ml.X.tocsc() if issparse(adata_ml.X) else adata_ml.X
                non_zeros_per_col = np.diff(X_csc.indptr)
                zero_prop = 1.0 - (non_zeros_per_col / adata_ml.shape[0])
            else:
                zero_prop = np.mean(adata_ml.X == 0, axis=0)
                if hasattr(zero_prop, "A1"):
                    zero_prop = zero_prop.A1
            adata_ml = adata_ml[:, zero_prop < 0.9]

        elif handle_zeros == "impute":
            X_dense = (
                adata_ml.X.toarray()
                if hasattr(adata_ml.X, "toarray")
                else adata_ml.X.copy()
            )
            for j in range(X_dense.shape[1]):
                col = X_dense[:, j]
                if np.any(col == 0):
                    non_zero_mean = np.mean(col[col != 0]) if np.any(col != 0) else 0
                    col[col == 0] = non_zero_mean
                    X_dense[:, j] = col
            adata_ml.X = X_dense

        if scale:
            try:
                import scanpy as sc

                sc.pp.scale(adata_ml, zero_center=True)
            except ImportError:
                X_dense = (
                    adata_ml.X.toarray()
                    if hasattr(adata_ml.X, "toarray")
                    else adata_ml.X.copy()
                )
                X_dense = (X_dense - np.mean(X_dense, axis=0)) / (
                    np.std(X_dense, axis=0) + 1e-8
                )
                adata_ml.X = X_dense

        if adata_ml.is_view:  # feature subsetting returns a view
            adata_ml = adata_ml.copy()
        # Derived features are not the split they came from: drop the
        # inherited split tag so it cannot vouch for them later.
        adata_ml.uns.pop("ml_split_source", None)
        adata_ml.uns["ml_preprocessing"] = {
            "source_modality": modality_name,
            "feature_selection": feature_selection,
            "n_features_selected": adata_ml.shape[1],
            "scaled": scale,
            "zero_handling": handle_zeros,
            "original_shape": list(adata.shape),  # a tuple cannot be written to h5ad
        }

        stats = {
            "source_modality": modality_name,
            "original_shape": adata.shape,
            "processed_shape": adata_ml.shape,
            "n_features_selected": int(adata_ml.shape[1]),
            "n_tied_features_trimmed": n_tied_features_trimmed,
        }

        params = {
            "modality_name": modality_name,
            "feature_selection": feature_selection,
            "n_features": n_features,
            "scale": scale,
            "handle_zeros": handle_zeros,
        }
        registry = ML_NOTEBOOK_BINDINGS
        split_prelude = "adata = lobster_input({{ modality_name | repr }})\n"
        if split_binding:
            split_prelude = (
                "# This step ran on one split from create_ml_splits. Take exactly\n"
                "# that split, so replay never prepares features on other samples.\n"
                "split_view = lobster_lookup({{ split_modality | repr }})\n"
                "split_tag = adata.uns.get('ml_split_source', {})\n"
                "if split_view is None and not lobster_modalities and split_tag.get('modality') == {{ split_modality | repr }}:\n"
                "    split_view = adata  # the split itself was loaded as input\n"
                "if split_view is None or (\n"
                "    split_view.uns.get('ml_split_source', {}).get('split_id')\n"
                "    != {{ split_id | repr }}\n"
                "):\n"
                "    raise ValueError(\n"
                "        'Feature preparation needs split ' + {{ split_modality | repr }}\n"
                "        + ' from its create_ml_splits step, which this notebook did not produce.'\n"
                "    )\n"
                "lobster_register({{ split_modality | repr }}, split_view)\n"
                "adata = split_view\n"
            )
        ir_parameters = {
            **params,
            "split_modality": split_binding["modality"] if split_binding else None,
            "split_id": split_binding["split_id"] if split_binding else None,
            "output_modality": f"{modality_name}_ml_features",
        }
        ir = AnalysisStep(
            operation="lobster.ml.select_ml_features",
            tool_name="prepare_ml_features",
            description=(
                f"Prepare ML features ({feature_selection}, n={n_features}, "
                f"scale={scale}, zeros={handle_zeros})"
            ),
            library="lobster",
            code_template=(
                "from lobster.services.ml.ml_preparation_service import MLPreparationService\n"
                "\n"
                + registry
                + split_prelude
                + "adata, ml_feature_stats, _ = MLPreparationService().select_ml_features(\n"
                "    adata,\n"
                + "".join(f"    {k}={{{{ {k} | repr }}}},\n" for k in params)
                + ")\n"
                + "lobster_register({{ output_modality | repr }}, adata)\n"
                + "lobster_last_output = adata"
            ),
            imports=[],
            parameters=ir_parameters,
            parameter_schema={},
            input_entities=["adata"],
            output_entities=["adata"],
        )
        return adata_ml, stats, ir

    def _create_feature_prep_ir(
        self,
        modality_name: str,
        feature_selection: str,
        n_features: int,
        normalization: str,
        scaling: str,
    ) -> AnalysisStep:
        """Create IR for feature preparation."""
        parameter_schema = {
            "modality_name": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=modality_name,
                required=True,
                description="Name of the modality",
            ),
            "feature_selection": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=feature_selection,
                required=False,
                validation_rule="feature_selection in ['variance', 'correlation', 'chi2', 'mutual_info']",
                description="Feature selection method",
            ),
            "n_features": ParameterSpec(
                param_type="int",
                papermill_injectable=True,
                default_value=n_features,
                required=False,
                validation_rule="n_features > 0",
                description="Number of features to select",
            ),
            "normalization": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=normalization,
                required=False,
                validation_rule="normalization in ['log1p', 'cpm', 'none']",
                description="Normalization method",
            ),
            "scaling": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=scaling,
                required=False,
                validation_rule="scaling in ['standard', 'minmax', 'robust', 'none']",
                description="Scaling method",
            ),
        }

        code_template = """# ML Feature Preparation Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import numpy as np
import pandas as pd
import anndata as ad

modality_name = {{ modality_name | string | repr }}
feature_selection = {{ feature_selection | string | repr }}
n_features = {{ n_features }}
normalization = {{ normalization | string | repr }}
scaling = {{ scaling | string | repr }}

# Try to import scanpy for advanced normalization
try:
    import scanpy as sc
    scanpy_available = True
except ImportError:
    scanpy_available = False
    print("Scanpy not available - using basic processing")

adata_copy = adata.copy()
processing_steps = []

# Step 1: Normalization
if normalization == "log1p":
    if scanpy_available:
        sc.pp.normalize_total(adata_copy, target_sum=1e4)
        sc.pp.log1p(adata_copy)
    else:
        X = adata_copy.X.toarray() if hasattr(adata_copy.X, "toarray") else adata_copy.X
        X = np.log1p(X / np.sum(X, axis=1, keepdims=True) * 1e4)
        adata_copy.X = X
    processing_steps.append(f"Applied {normalization} normalization")
    print(f"Applied {normalization} normalization")
elif normalization == "cpm":
    if scanpy_available:
        sc.pp.normalize_total(adata_copy, target_sum=1e6)
    else:
        X = adata_copy.X.toarray() if hasattr(adata_copy.X, "toarray") else adata_copy.X
        X = X / np.sum(X, axis=1, keepdims=True) * 1e6
        adata_copy.X = X
    processing_steps.append("Applied CPM normalization")
    print("Applied CPM normalization")

# Step 2: Feature Selection
X = adata_copy.X.toarray() if hasattr(adata_copy.X, "toarray") else adata_copy.X

if feature_selection == "variance" and scanpy_available:
    sc.pp.highly_variable_genes(
        adata_copy, n_top_genes=min(n_features, adata_copy.n_vars)
    )
    selected_indices = np.where(adata_copy.var["highly_variable"].to_numpy())[0]
    # scanpy keeps every gene tied at its cutoff: drop the extras by dispersion, then name
    if len(selected_indices) > n_features:
        dispersion = adata_copy.var["dispersions_norm"].to_numpy()[selected_indices]
        names = adata_copy.var_names.to_numpy()[selected_indices].astype(str)
        order = np.lexsort((names, -dispersion))
        selected_indices = np.sort(selected_indices[order[:n_features]])
elif feature_selection == "variance":
    variances = np.var(X, axis=0)
    selected_indices = np.argsort(variances)[-n_features:]
else:
    # Default to variance-based selection
    variances = np.var(X, axis=0)
    selected_indices = np.argsort(variances)[-n_features:]

X_selected = X[:, selected_indices]
selected_feature_names = adata_copy.var_names[selected_indices]
processing_steps.append(f"Selected {len(selected_indices)} features using {feature_selection}")
print(f"Selected {len(selected_indices)} features using {feature_selection}")

# Step 3: Scaling
if scaling == "standard":
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)
    processing_steps.append("Applied standard scaling")
    print("Applied standard scaling")
elif scaling == "minmax":
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_selected)
    processing_steps.append("Applied min-max scaling")
    print("Applied min-max scaling")
elif scaling == "robust":
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_selected)
    processing_steps.append("Applied robust scaling")
    print("Applied robust scaling")
else:
    X_scaled = X_selected
    scaler = None

# Create new AnnData with processed features
adata_processed = ad.AnnData(
    X=X_scaled,
    obs=adata_copy.obs.copy(),
    var=pd.DataFrame(index=selected_feature_names),
)

# Add processing metadata
adata_processed.uns["ml_processing"] = {
    "source_modality": modality_name,
    "feature_selection": feature_selection,
    "n_features_selected": len(selected_indices),
    "normalization": normalization,
    "scaling": scaling,
    "processing_steps": processing_steps,
    "selected_indices": selected_indices.tolist(),
}

print(f"ML feature preparation complete: {adata.shape} -> {adata_processed.shape}")
"""

        return AnalysisStep(
            operation="ml_preparation.prepare_ml_features",
            tool_name="MLPreparationService.prepare_ml_features",
            description=f"ML feature preparation: {modality_name}",
            library="lobster",
            imports=[
                "from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler",
                "import numpy as np",
                "import pandas as pd",
                "import anndata as ad",
            ],
            code_template=code_template,
            parameters={
                "modality_name": modality_name,
                "feature_selection": feature_selection,
                "n_features": n_features,
                "normalization": normalization,
                "scaling": scaling,
            },
            parameter_schema=parameter_schema,
            input_entities=[modality_name],
            output_entities=[f"{modality_name}_ml_features"],
            execution_context={
                "operation_type": "feature_preparation",
                "timestamp": datetime.now().isoformat(),
            },
        )

    def _create_splits_ir(
        self,
        modality_name: str,
        target_column: Optional[str],
        test_size: float,
        validation_size: float,
        stratify: bool,
        random_state: int,
    ) -> AnalysisStep:
        """Create IR for ML splits."""
        parameter_schema = {
            "modality_name": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=modality_name,
                required=True,
                description="Name of the modality",
            ),
            "target_column": ParameterSpec(
                param_type="Optional[str]",
                papermill_injectable=True,
                default_value=target_column,
                required=False,
                validation_rule="target_column is None or target_column in adata.obs.columns",
                description="Column in obs for stratification (None = random)",
            ),
            "test_size": ParameterSpec(
                param_type="float",
                papermill_injectable=True,
                default_value=test_size,
                required=False,
                validation_rule="0 < test_size < 1",
                description="Proportion for test set",
            ),
            "validation_size": ParameterSpec(
                param_type="float",
                papermill_injectable=True,
                default_value=validation_size,
                required=False,
                validation_rule="0 <= validation_size < 1",
                description="Proportion for validation set",
            ),
            "stratify": ParameterSpec(
                param_type="bool",
                papermill_injectable=True,
                default_value=stratify,
                required=False,
                description="Whether to stratify by target_column",
            ),
            "random_state": ParameterSpec(
                param_type="int",
                papermill_injectable=True,
                default_value=random_state,
                required=False,
                description="Random seed for reproducibility",
            ),
        }

        code_template = """# Create Train/Validation/Test Splits
from sklearn.model_selection import train_test_split
import numpy as np

modality_name = {{ modality_name | string | repr }}
target_column = {{ (target_column | string | repr) if target_column else 'None' }}
test_size = {{ test_size }}
validation_size = {{ validation_size }}
stratify = {{ stratify }}
random_state = {{ random_state }}

n_samples = adata.n_obs
sample_indices = np.arange(n_samples)

# Prepare target and stratification
target = None
stratify_enabled = stratify
if target_column and target_column in adata.obs.columns:
    target = adata.obs[target_column].values
    if stratify:
        unique_classes, counts = np.unique(target, return_counts=True)
        min_class_count = np.min(counts)
        min_required = max(2, int(1 / min(test_size, validation_size)))

        if min_class_count < min_required:
            print(f"Warning: Insufficient samples for stratification. Min class: {min_class_count}, need: {min_required}")
            stratify_enabled = False
            target = None
else:
    stratify_enabled = False

# Create train/temp split
if stratify_enabled and target is not None:
    train_idx, temp_idx = train_test_split(
        sample_indices,
        test_size=test_size + validation_size,
        stratify=target,
        random_state=random_state,
    )
    temp_target = target[temp_idx]
else:
    train_idx, temp_idx = train_test_split(
        sample_indices,
        test_size=test_size + validation_size,
        random_state=random_state,
    )
    temp_target = None

# Create validation/test split
if len(temp_idx) > 1 and validation_size > 0:
    val_test_ratio = test_size / (test_size + validation_size)

    if stratify_enabled and temp_target is not None:
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=val_test_ratio,
            stratify=temp_target,
            random_state=random_state,
        )
    else:
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=val_test_ratio, random_state=random_state
        )
else:
    test_idx = temp_idx
    val_idx = np.array([])

# Create split metadata
splits = {
    "train": {
        "indices": train_idx.tolist(),
        "size": len(train_idx),
        "proportion": len(train_idx) / n_samples,
    },
    "validation": (
        {
            "indices": val_idx.tolist(),
            "size": len(val_idx),
            "proportion": len(val_idx) / n_samples,
        }
        if len(val_idx) > 0
        else None
    ),
    "test": {
        "indices": test_idx.tolist(),
        "size": len(test_idx),
        "proportion": len(test_idx) / n_samples,
    },
}

# Add target distribution
if target is not None:
    for split_name, split_info in splits.items():
        if split_info is not None:
            split_indices = split_info["indices"]
            split_target = target[split_indices]
            unique, counts = np.unique(split_target, return_counts=True)
            split_info["target_distribution"] = dict(zip(unique, counts.tolist()))

# Store in adata.uns
adata.uns["ml_splits"] = {
    "modality": modality_name,
    "target_column": target_column,
    "stratified": stratify_enabled,
    "test_size": test_size,
    "validation_size": validation_size,
    "random_state": random_state,
    "n_samples": n_samples,
    "splits": splits,
}

print(f"ML splits created: train({len(train_idx)}) / val({len(val_idx)}) / test({len(test_idx)})")
"""

        return AnalysisStep(
            operation="ml_preparation.create_ml_splits",
            tool_name="MLPreparationService.create_ml_splits",
            description=f"Create ML splits for {modality_name}",
            library="lobster",
            imports=[
                "from sklearn.model_selection import train_test_split",
                "import numpy as np",
            ],
            code_template=code_template,
            parameters={
                "modality_name": modality_name,
                "target_column": target_column,
                "test_size": test_size,
                "validation_size": validation_size,
                "stratify": stratify,
                "random_state": random_state,
            },
            parameter_schema=parameter_schema,
            input_entities=[modality_name],
            output_entities=["ml_splits"],
            execution_context={
                "operation_type": "ml_splits",
                "timestamp": datetime.now().isoformat(),
            },
        )

    def _create_export_ir(
        self,
        modality_name: str,
        framework: str,
        split: Optional[str],
        target_column: Optional[str],
    ) -> AnalysisStep:
        """Create IR for framework export."""
        parameter_schema = {
            "modality_name": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=modality_name,
                required=True,
                description="Name of the modality",
            ),
            "framework": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=framework,
                required=False,
                validation_rule="framework in ['sklearn', 'pytorch', 'tensorflow', 'xgboost']",
                description="Target ML framework",
            ),
            "split": ParameterSpec(
                param_type="Optional[str]",
                papermill_injectable=True,
                default_value=split,
                required=False,
                validation_rule="split is None or split in ['train', 'validation', 'test']",
                description="Specific split to export (None for all)",
            ),
            "target_column": ParameterSpec(
                param_type="Optional[str]",
                papermill_injectable=True,
                default_value=target_column,
                required=False,
                description="Target column for supervised learning",
            ),
            "output_dir": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value="exports/ml_exports",
                required=False,
                description="Directory to save exports",
            ),
        }

        code_template = """# Export Data for ML Framework
import numpy as np
import json
from pathlib import Path

modality_name = {{ modality_name | string | repr }}
framework = {{ framework | string | repr }}
split = {{ (split | string | repr) if split else 'None' }}
target_column = {{ (target_column | string | repr) if target_column else 'None' }}
output_dir = Path({{ output_dir | string | repr }})

output_dir.mkdir(parents=True, exist_ok=True)

# Get data matrix
X = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X

# Get target
y = None
if target_column and target_column in adata.obs.columns:
    y = adata.obs[target_column].values

# Get splits
splits_info = adata.uns.get("ml_splits", {})
splits = splits_info.get("splits", {})

export_files = {}

# Framework-specific export
if framework == "sklearn":
    if split is None:
        # Export full dataset
        np.save(output_dir / f"{modality_name}_X.npy", X)
        export_files["features"] = str(output_dir / f"{modality_name}_X.npy")
        if y is not None:
            np.save(output_dir / f"{modality_name}_y.npy", y)
            export_files["target"] = str(output_dir / f"{modality_name}_y.npy")
    else:
        # Export specific split
        if split in splits:
            indices = splits[split]["indices"]
            X_split = X[indices]
            np.save(output_dir / f"{modality_name}_{split}_X.npy", X_split)
            export_files[f"{split}_features"] = str(output_dir / f"{modality_name}_{split}_X.npy")
            if y is not None:
                y_split = y[indices]
                np.save(output_dir / f"{modality_name}_{split}_y.npy", y_split)
                export_files[f"{split}_target"] = str(output_dir / f"{modality_name}_{split}_y.npy")

elif framework == "pytorch":
    try:
        import torch

        if split is None:
            X_tensor = torch.FloatTensor(X)
            torch.save(X_tensor, output_dir / f"{modality_name}_X.pt")
            export_files["features"] = str(output_dir / f"{modality_name}_X.pt")
            if y is not None:
                y_tensor = torch.LongTensor(y) if y.dtype.kind in ["i", "u"] else torch.FloatTensor(y)
                torch.save(y_tensor, output_dir / f"{modality_name}_y.pt")
                export_files["target"] = str(output_dir / f"{modality_name}_y.pt")
        else:
            if split in splits:
                indices = splits[split]["indices"]
                X_split = X[indices]
                X_tensor = torch.FloatTensor(X_split)
                torch.save(X_tensor, output_dir / f"{modality_name}_{split}_X.pt")
                export_files[f"{split}_features"] = str(output_dir / f"{modality_name}_{split}_X.pt")
                if y is not None:
                    y_split = y[indices]
                    y_tensor = torch.LongTensor(y_split) if y_split.dtype.kind in ["i", "u"] else torch.FloatTensor(y_split)
                    torch.save(y_tensor, output_dir / f"{modality_name}_{split}_y.pt")
                    export_files[f"{split}_target"] = str(output_dir / f"{modality_name}_{split}_y.pt")
    except ImportError:
        print("PyTorch not available, falling back to NumPy export")
        framework = "sklearn"

# Export metadata
metadata = {
    "feature_names": list(adata.var_names),
    "sample_names": list(adata.obs_names),
    "shape": X.shape,
    "modality_metadata": dict(adata.obs.dtypes.astype(str)),
    "processing_info": adata.uns.get("ml_processing", {}),
    "splits_info": splits_info,
}

metadata_path = output_dir / f"{modality_name}_metadata.json"
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=2, default=str)
export_files["metadata"] = str(metadata_path)

print(f"ML export completed: {modality_name} -> {framework} ({len(export_files)} files)")
print(f"Output directory: {output_dir}")
"""

        return AnalysisStep(
            operation="ml_preparation.export_for_ml_framework",
            tool_name="MLPreparationService.export_for_ml_framework",
            description=f"Export {modality_name} for {framework}",
            library="lobster",
            imports=[
                "import numpy as np",
                "import json",
                "from pathlib import Path",
            ],
            code_template=code_template,
            parameters={
                "modality_name": modality_name,
                "framework": framework,
                "split": split,
                "target_column": target_column,
                "output_dir": "exports/ml_exports",
            },
            parameter_schema=parameter_schema,
            input_entities=[modality_name],
            output_entities=["ml_export_files"],
            execution_context={
                "operation_type": "ml_export",
                "timestamp": datetime.now().isoformat(),
            },
        )
