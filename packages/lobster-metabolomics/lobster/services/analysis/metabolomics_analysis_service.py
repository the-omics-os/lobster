"""
Metabolomics analysis service for univariate statistics, multivariate analysis,
and fold change computation.

This service implements statistical analysis methods for metabolomics data including
t-tests, ANOVA, Kruskal-Wallis with FDR correction, PCA, PLS-DA with VIP scores,
OPLS-DA (custom NIPALS implementation), and fold change calculations.

All methods return 3-tuples (AnnData, Dict, AnalysisStep) for provenance tracking and
reproducible notebook export via /pipeline export.
"""

from math import comb
from typing import Any, Dict, List, Optional, Tuple

import anndata
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelBinarizer, StandardScaler

from lobster.core.provenance.analysis_ir import AnalysisStep, ParameterSpec
from lobster.core.tool_contract.errors import ToolRefusal
from lobster.services.analysis.mann_whitney import mann_whitney
from lobster.utils.logger import get_logger

logger = get_logger(__name__)


class MetabolomicsAnalysisError(Exception):
    """Base exception for metabolomics analysis operations."""

    pass


def check_fold_change_threshold(fold_change_threshold: Any) -> None:
    """Raise unless the threshold is a finite fold change above 1."""
    if (
        isinstance(fold_change_threshold, bool)
        or not isinstance(fold_change_threshold, (int, float))
        or not np.isfinite(fold_change_threshold)
        or fold_change_threshold <= 1
    ):
        raise MetabolomicsAnalysisError(
            f"fold_change_threshold must be a finite number greater than 1 "
            f"(a fold change, e.g. 1.5 or 2), got {fold_change_threshold!r}"
        )


#: Fewest rows per group for a test or a cross-validated model
MIN_ROWS_PER_GROUP = 3

#: Most folds of the cross-validation behind Q2
MAX_CV_FOLDS = 7

#: obs['sample_type'] labels that are not study samples
NON_STUDY_LABELS = ("qc", "blank")

#: Values of a data_scale argument
DATA_SCALES = ("log", "raw")


def check_data_scale(adata: anndata.AnnData, data_scale: str) -> None:
    """Refuse a data scale that is unknown or that the data contradicts.

    Data counts as raw-looking when it has no log flag from an earlier step,
    no negative value and a maximum above 1000.
    """
    if data_scale not in DATA_SCALES:
        raise ToolRefusal(
            f"cannot use data_scale '{data_scale}'",
            "data_scale says whether X holds log values or raw intensities.",
            "Call the tool again with a valid data_scale.",
            valid_values=DATA_SCALES,
        )
    if data_scale != "log" or adata.uns.get("log_transformed") is True:
        return
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    finite = X[np.isfinite(X)]
    if finite.size and finite.min() >= 0 and finite.max() > 1000:
        raise ToolRefusal(
            "cannot compute log fold changes on this data",
            f"the values look like raw intensities (range {finite.min():.3g} to "
            f"{finite.max():.3g}) and no earlier step log-transformed them, so a "
            "difference of means would not be a log2 fold change.",
            "Normalize with log_transform=True first, or pass data_scale='raw'.",
        )


def grouped_rows(
    adata: anndata.AnnData, group_column: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Mask of rows that carry a group label, and those labels as strings."""
    if group_column not in adata.obs.columns:
        raise ToolRefusal(
            "cannot compare groups",
            f"obs has no column '{group_column}'.",
            "Pass the obs column that holds the study groups as group_column.",
            valid_values=list(adata.obs.columns),
        )
    values = adata.obs[group_column]
    text = values.astype(str).str.strip()
    has_group = (values.notna() & ~text.isin(["", "nan", "None", "NaN"])).to_numpy()
    return has_group, text.to_numpy()[has_group]


def refuse_unfit_groups(
    adata: anndata.AnnData, has_group: np.ndarray, labels: np.ndarray, group_column: str
) -> None:
    """Refuse fewer than 2 groups, a group below the minimum size, or QC and
    blank rows inside the compared groups."""
    counts = pd.Series(labels).value_counts()
    if len(counts) < 2:
        raise ToolRefusal(
            "cannot compare groups",
            f"obs['{group_column}'] holds {len(counts)} group(s) on the rows "
            "that carry a label; a comparison needs at least 2.",
            "Pass a group_column with at least two study groups.",
        )
    small = counts[counts < MIN_ROWS_PER_GROUP]
    if len(small):
        raise ToolRefusal(
            "cannot compare these groups",
            f"each group needs at least {MIN_ROWS_PER_GROUP} rows; "
            + ", ".join(f"'{g}' has {n}" for g, n in small.items())
            + ".",
            "Add samples, merge groups, or use PCA for an unsupervised overview.",
        )
    if "sample_type" in adata.obs.columns:
        kind = adata.obs["sample_type"].astype(str).str.strip().str.lower()
        inside = has_group & kind.isin(NON_STUDY_LABELS).to_numpy()
        if inside.any():
            raise ToolRefusal(
                "cannot compare these groups",
                f"{int(inside.sum())} QC or blank rows (obs['sample_type']) carry "
                f"a group in obs['{group_column}'] and would be compared as study "
                "samples.",
                "Remove QC and blank rows, or pass a group_column that labels "
                "study samples only.",
            )


def stratified_folds(
    labels: np.ndarray, random_state: int
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Stratified, shuffled folds: as many as the smallest class allows, at most 7."""
    n_splits = int(min(MAX_CV_FOLDS, pd.Series(labels).value_counts().min()))
    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    return list(splitter.split(np.zeros((len(labels), 1)), labels))


class MetabolomicsAnalysisService:
    """
    Stateless analysis service for metabolomics data.

    Provides univariate statistics, multivariate analysis (PCA, PLS-DA, OPLS-DA),
    and fold change computation for metabolomics datasets.
    """

    def __init__(self):
        """Initialize the metabolomics analysis service (stateless)."""
        logger.debug("Initializing stateless MetabolomicsAnalysisService")

    # =========================================================================
    # IR creation helpers
    # =========================================================================

    def _create_ir_univariate(
        self,
        group_column: str,
        method: str,
        fdr_method: str,
    ) -> AnalysisStep:
        """Create IR for univariate statistics."""
        return AnalysisStep(
            operation="metabolomics.analysis.run_univariate_statistics",
            tool_name="run_metabolomics_statistics",
            description="Run univariate statistics with FDR correction",
            library="scipy/statsmodels",
            code_template="""# Metabolomics univariate statistics
from lobster.services.analysis.metabolomics_analysis_service import MetabolomicsAnalysisService

service = MetabolomicsAnalysisService()
adata_stats, stats, _ = service.run_univariate_statistics(
    adata,
    group_column={{ group_column | tojson }},
    method={{ method | tojson }},
    fdr_method={{ fdr_method | tojson }}
)
print(f"Tested {stats['n_tested']} features: {stats['n_significant_fdr']} significant (FDR < 0.05)")""",
            imports=[
                "from lobster.services.analysis.metabolomics_analysis_service import MetabolomicsAnalysisService"
            ],
            parameters={
                "group_column": group_column,
                "method": method,
                "fdr_method": fdr_method,
            },
            parameter_schema={
                "group_column": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="condition",
                    required=True,
                    description="Column in obs containing group labels",
                ),
                "method": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="auto",
                    required=False,
                    validation_rule="method in ['auto', 'ttest', 'wilcoxon', 'anova', 'kruskal']",
                    description="Statistical test method",
                ),
                "fdr_method": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="fdr_bh",
                    required=False,
                    description="FDR correction method",
                ),
            },
            input_entities=["adata"],
            output_entities=["adata_stats"],
        )

    def _create_ir_pca(self, n_components: int) -> AnalysisStep:
        """Create IR for PCA."""
        return AnalysisStep(
            operation="metabolomics.analysis.run_pca",
            tool_name="run_multivariate_analysis",
            description="Run PCA on metabolomics data",
            library="sklearn",
            code_template="""# PCA analysis
from lobster.services.analysis.metabolomics_analysis_service import MetabolomicsAnalysisService

service = MetabolomicsAnalysisService()
adata_pca, stats, _ = service.run_pca(adata, n_components={{ n_components }})
print(f"PCA: {stats['total_variance_explained']:.1f}% variance explained by {stats['n_components']} components")""",
            imports=[
                "from lobster.services.analysis.metabolomics_analysis_service import MetabolomicsAnalysisService"
            ],
            parameters={"n_components": n_components},
            parameter_schema={
                "n_components": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=10,
                    required=False,
                    validation_rule="n_components > 0",
                    description="Number of PCA components",
                ),
            },
            input_entities=["adata"],
            output_entities=["adata_pca"],
        )

    def _create_ir_pls_da(
        self,
        group_column: str,
        n_components: int,
        permutation_test: bool,
        n_permutations: int,
        random_state: int = 0,
    ) -> AnalysisStep:
        """Create IR for PLS-DA."""
        return AnalysisStep(
            operation="metabolomics.analysis.run_pls_da",
            tool_name="run_multivariate_analysis",
            description="Run PLS-DA with VIP scores and optional permutation test",
            library="sklearn",
            code_template="""# PLS-DA analysis
from lobster.services.analysis.metabolomics_analysis_service import MetabolomicsAnalysisService

service = MetabolomicsAnalysisService()
adata_plsda, stats, _ = service.run_pls_da(
    adata,
    group_column={{ group_column | tojson }},
    n_components={{ n_components }},
    permutation_test={{ permutation_test | tojson }},
    n_permutations={{ n_permutations }},
    random_state={{ random_state }}
)
print(f"PLS-DA: R2={stats['r2']:.3f}, Q2={stats['q2']:.3f}, VIP>1: {stats['vip_gt_1_count']}")""",
            imports=[
                "from lobster.services.analysis.metabolomics_analysis_service import MetabolomicsAnalysisService"
            ],
            parameters={
                "group_column": group_column,
                "n_components": n_components,
                "permutation_test": permutation_test,
                "n_permutations": n_permutations,
                "random_state": random_state,
                "cv_scheme": "stratified shuffled k-fold",
                "permutation_statistic": "q2",
            },
            parameter_schema={
                "group_column": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="condition",
                    required=True,
                    description="Column in obs containing group labels",
                ),
                "n_components": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=2,
                    required=False,
                    description="Number of PLS components",
                ),
                "permutation_test": ParameterSpec(
                    param_type="bool",
                    papermill_injectable=True,
                    default_value=True,
                    required=False,
                    description="Run permutation test for model validation",
                ),
                "n_permutations": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=100,
                    required=False,
                    description="Number of permutations",
                ),
            },
            input_entities=["adata"],
            output_entities=["adata_plsda"],
        )

    def _create_ir_opls_da(
        self,
        group_column: str,
        n_orthogonal: int,
        n_predictive: int,
        permutation_test: bool,
        n_permutations: int,
        random_state: int = 0,
    ) -> AnalysisStep:
        """Create IR for OPLS-DA."""
        return AnalysisStep(
            operation="metabolomics.analysis.run_opls_da",
            tool_name="run_multivariate_analysis",
            description="Run OPLS-DA separating predictive from orthogonal variation",
            library="sklearn/numpy",
            code_template="""# OPLS-DA analysis
from lobster.services.analysis.metabolomics_analysis_service import MetabolomicsAnalysisService

service = MetabolomicsAnalysisService()
adata_oplsda, stats, _ = service.run_opls_da(
    adata,
    group_column={{ group_column | tojson }},
    n_orthogonal={{ n_orthogonal }},
    n_predictive={{ n_predictive }},
    permutation_test={{ permutation_test | tojson }},
    n_permutations={{ n_permutations }},
    random_state={{ random_state }}
)
print(f"OPLS-DA: R2={stats['r2']:.3f}, Q2={stats['q2']:.3f}")""",
            imports=[
                "from lobster.services.analysis.metabolomics_analysis_service import MetabolomicsAnalysisService"
            ],
            parameters={
                "group_column": group_column,
                "n_orthogonal": n_orthogonal,
                "n_predictive": n_predictive,
                "permutation_test": permutation_test,
                "n_permutations": n_permutations,
                "random_state": random_state,
                "cv_scheme": "stratified shuffled k-fold",
                "permutation_statistic": "q2",
            },
            parameter_schema={
                "group_column": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="condition",
                    required=True,
                    description="Column in obs containing group labels",
                ),
                "n_orthogonal": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=1,
                    required=False,
                    description="Number of orthogonal components",
                ),
                "n_predictive": ParameterSpec(
                    param_type="int",
                    papermill_injectable=True,
                    default_value=1,
                    required=False,
                    description="Number of predictive components",
                ),
            },
            input_entities=["adata"],
            output_entities=["adata_oplsda"],
        )

    def _create_ir_fold_changes(
        self,
        group_column: str,
        reference_group: Optional[str],
        log_space: bool,
        fold_change_threshold: float,
    ) -> AnalysisStep:
        """Create IR for fold change calculation."""
        return AnalysisStep(
            operation="metabolomics.analysis.calculate_fold_changes",
            tool_name="run_metabolomics_statistics",
            description="Calculate log2 fold changes between groups",
            library="numpy",
            code_template="""# Fold change calculation
from lobster.services.analysis.metabolomics_analysis_service import MetabolomicsAnalysisService

service = MetabolomicsAnalysisService()
adata_fc, stats, _ = service.calculate_fold_changes(
    adata,
    group_column={{ group_column | tojson }},
    reference_group={{ reference_group | tojson }},
    log_space={{ log_space | tojson }},
    fold_change_threshold={{ fold_change_threshold }}
)
print(f"FC: {stats['n_upregulated']} up, {stats['n_downregulated']} down (vs {stats['reference']})")""",
            imports=[
                "from lobster.services.analysis.metabolomics_analysis_service import MetabolomicsAnalysisService"
            ],
            parameters={
                "group_column": group_column,
                "reference_group": reference_group,
                "log_space": log_space,
                "fold_change_threshold": fold_change_threshold,
            },
            parameter_schema={
                "group_column": ParameterSpec(
                    param_type="str",
                    papermill_injectable=True,
                    default_value="condition",
                    required=True,
                    description="Column in obs with group labels",
                ),
                "reference_group": ParameterSpec(
                    param_type="Optional[str]",
                    papermill_injectable=True,
                    default_value=None,
                    required=False,
                    description="Reference group (default: first alphabetically)",
                ),
                "log_space": ParameterSpec(
                    param_type="bool",
                    papermill_injectable=True,
                    default_value=True,
                    required=False,
                    description="Whether data is already log-transformed",
                ),
                "fold_change_threshold": ParameterSpec(
                    param_type="float",
                    papermill_injectable=True,
                    default_value=2.0,
                    required=False,
                    validation_rule="fold_change_threshold > 1",
                    description="Fold change for up/down: |log2FC| > log2(threshold)",
                ),
            },
            input_entities=["adata"],
            output_entities=["adata_fc"],
        )

    # =========================================================================
    # Public methods
    # =========================================================================

    def run_univariate_statistics(
        self,
        adata: anndata.AnnData,
        group_column: str,
        method: str = "auto",
        fdr_method: str = "fdr_bh",
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Run univariate statistical tests with FDR correction.

        Args:
            adata: AnnData object with metabolomics data
            group_column: Column in obs containing group labels
            method: Statistical test:
                - "auto": Wilcoxon/Kruskal-Wallis (non-parametric, default for metabolomics)
                - "ttest": Independent t-test (2 groups)
                - "wilcoxon": Mann-Whitney U test (2 groups)
                - "anova": One-way ANOVA (3+ groups)
                - "kruskal": Kruskal-Wallis test (3+ groups)
            fdr_method: Method for multipletests (default "fdr_bh")

        Returns:
            Tuple of (AnnData with stats in var, stats dict, AnalysisStep)
        """
        try:
            logger.info(f"Starting univariate statistics: method={method}")

            methods = ("auto", "ttest", "wilcoxon", "anova", "kruskal")
            if method not in methods:
                raise ToolRefusal(
                    f"cannot run the test '{method}'",
                    "the method is not one this tool runs.",
                    "Call the tool again with one of the valid methods.",
                    valid_values=methods,
                )
            has_group, groups = grouped_rows(adata, group_column)
            refuse_unfit_groups(adata, has_group, groups, group_column)

            adata_stats = adata.copy()

            if hasattr(adata_stats.X, "toarray"):
                X = adata_stats.X.toarray().astype(np.float64)
            else:
                X = np.array(adata_stats.X, dtype=np.float64)
            # Rows without a group (often QC or blanks) are left out of the tests
            X = X[has_group]

            unique_groups = sorted(set(groups))
            n_groups = len(unique_groups)

            # Auto-select method
            if method == "auto":
                if n_groups == 2:
                    method = "wilcoxon"
                else:
                    method = "kruskal"
                logger.info(f"Auto-selected method: {method} for {n_groups} groups")

            if method in ("ttest", "wilcoxon") and n_groups != 2:
                raise ToolRefusal(
                    f"cannot run {method}",
                    f"{method} compares exactly 2 groups; obs['{group_column}'] "
                    f"holds {n_groups}.",
                    "Use method='anova' or 'kruskal', or method='auto'.",
                )

            min_possible_p = None
            if method == "wilcoxon":
                n1, n2 = (int((groups == g).sum()) for g in unique_groups)
                # Exact two-sided Mann-Whitney: the most extreme ranking
                min_possible_p = min(1.0, 2 / comb(n1 + n2, n1))

            # Run tests per feature
            p_values = np.full(adata_stats.n_vars, np.nan)
            test_statistics = np.full(adata_stats.n_vars, np.nan)

            for j in range(adata_stats.n_vars):
                feature_data = X[:, j]
                group_data = []
                for g in unique_groups:
                    g_vals = feature_data[groups == g]
                    g_vals = g_vals[~np.isnan(g_vals)]
                    group_data.append(g_vals)

                # Need at least 2 observations per group
                if any(len(gd) < 2 for gd in group_data):
                    continue

                try:
                    if method == "ttest":
                        stat, pval = scipy_stats.ttest_ind(
                            group_data[0], group_data[1], equal_var=False
                        )
                    elif method == "wilcoxon":
                        stat = scipy_stats.mannwhitneyu(
                            group_data[0], group_data[1], alternative="two-sided"
                        ).statistic
                        # scipy's default approximates whenever a value ties
                        _, p = mann_whitney(
                            group_data[0][:, None], group_data[1][:, None]
                        )
                        pval = p[0]
                    elif method == "anova":
                        stat, pval = scipy_stats.f_oneway(*group_data)
                    elif method == "kruskal":
                        stat, pval = scipy_stats.kruskal(*group_data)
                    else:
                        raise MetabolomicsAnalysisError(f"Unknown method: {method}")

                    p_values[j] = pval
                    test_statistics[j] = stat
                except Exception:  # nosec B112 # an unscorable feature is skipped
                    continue

            # FDR correction
            from statsmodels.stats.multitest import multipletests

            valid_mask = ~np.isnan(p_values)
            fdr_values = np.full(adata_stats.n_vars, np.nan)
            if valid_mask.sum() > 0:
                _, fdr_corrected, _, _ = multipletests(
                    p_values[valid_mask], method=fdr_method
                )
                fdr_values[valid_mask] = fdr_corrected

            # Store results in var
            adata_stats.var["p_value"] = p_values
            adata_stats.var["fdr"] = fdr_values
            adata_stats.var["test_statistic"] = test_statistics
            adata_stats.var["significant"] = fdr_values < 0.05

            n_tested = int(valid_mask.sum())
            n_sig_raw = int((p_values[valid_mask] < 0.05).sum()) if n_tested > 0 else 0
            n_sig_fdr = (
                int((fdr_values[valid_mask] < 0.05).sum()) if n_tested > 0 else 0
            )

            stats = {
                "n_tested": n_tested,
                "n_significant_raw": n_sig_raw,
                "n_significant_fdr": n_sig_fdr,
                "method_used": method,
                "fdr_method": fdr_method,
                "groups": unique_groups,
                "n_groups": n_groups,
                "group_sizes": {
                    str(g): int((groups == g).sum()) for g in unique_groups
                },
                "n_without_group": int((~has_group).sum()),
                "min_possible_p": min_possible_p,
                "analysis_type": "metabolomics_univariate_statistics",
            }

            logger.info(
                f"Univariate statistics complete: {n_tested} tested, "
                f"{n_sig_fdr} significant (FDR < 0.05)"
            )

            ir = self._create_ir_univariate(group_column, method, fdr_method)
            return adata_stats, stats, ir

        except ToolRefusal:
            raise
        except Exception as e:
            logger.exception(f"Error in univariate statistics: {e}")
            raise MetabolomicsAnalysisError(f"Univariate statistics failed: {str(e)}")

    def run_pca(
        self,
        adata: anndata.AnnData,
        n_components: int = 10,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Run PCA on metabolomics data.

        Args:
            adata: AnnData object with metabolomics data (imputed recommended)
            n_components: Number of PCA components to compute

        Returns:
            Tuple of (AnnData with PCA results, stats dict, AnalysisStep)
        """
        try:
            logger.info(f"Starting PCA with {n_components} components")
            # The input is only read; the returned copy is taken last.
            if hasattr(adata.X, "toarray"):
                # Cast the sparse values first so densifying needs one buffer.
                X = adata.X.astype(np.float64, copy=False).toarray()
            else:
                X = np.array(adata.X, dtype=np.float64)

            # Impute NaN for PCA (mean imputation as fallback)
            from sklearn.impute import SimpleImputer

            if np.isnan(X).any():
                imputer = SimpleImputer(strategy="mean")
                X = imputer.fit_transform(X)

            # Scale (X is a private float64 array)
            scaler = StandardScaler(copy=False)
            X_scaled = scaler.fit_transform(X)

            # PCA (X_scaled is not reused)
            n_comp = min(n_components, min(X_scaled.shape) - 1)
            pca = PCA(n_components=n_comp, copy=False)
            scores = pca.fit_transform(X_scaled)

            del X, X_scaled
            adata_pca = adata.copy()

            # Store results
            adata_pca.obsm["X_pca"] = scores
            adata_pca.varm["PCs"] = pca.components_.T
            adata_pca.uns["pca_variance_ratio"] = pca.explained_variance_ratio_.tolist()

            variance_per_component = [
                float(v * 100) for v in pca.explained_variance_ratio_
            ]
            total_var = float(pca.explained_variance_ratio_.sum() * 100)

            stats = {
                "n_components": n_comp,
                "variance_explained": variance_per_component,
                "total_variance_explained": total_var,
                "analysis_type": "metabolomics_pca",
            }

            logger.info(
                f"PCA complete: {total_var:.1f}% variance explained by {n_comp} components"
            )

            ir = self._create_ir_pca(n_components)
            return adata_pca, stats, ir

        except ToolRefusal:
            raise
        except Exception as e:
            logger.exception(f"Error in PCA: {e}")
            raise MetabolomicsAnalysisError(f"PCA failed: {str(e)}")

    def run_pls_da(
        self,
        adata: anndata.AnnData,
        group_column: str,
        n_components: int = 2,
        permutation_test: bool = True,
        n_permutations: int = 100,
        random_state: int = 0,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Run PLS-DA using sklearn PLSRegression with VIP scores.

        Q2 is cross-validated on stratified, shuffled folds (as many as the
        smallest class allows, at most 7). The permutation test refits and
        re-cross-validates every permuted labelling on the same fold scheme and
        compares Q2. Rows without a group are left out.

        Args:
            adata: AnnData object with metabolomics data
            group_column: Column in obs containing group labels
            n_components: Number of PLS components
            permutation_test: Whether to run permutation test for model validation
            n_permutations: Number of permutations for validation
            random_state: Seed of the folds and the permutations

        Returns:
            Tuple of (AnnData with PLS-DA results, stats dict, AnalysisStep)
        """
        try:
            logger.info(f"Starting PLS-DA: {n_components} components")

            has_group, y_labels = grouped_rows(adata, group_column)
            refuse_unfit_groups(adata, has_group, y_labels, group_column)

            adata_plsda = adata.copy()

            if hasattr(adata_plsda.X, "toarray"):
                X = adata_plsda.X.toarray().astype(np.float64)
            else:
                X = np.array(adata_plsda.X, dtype=np.float64)
            X = X[has_group]

            # Impute NaN for PLS-DA
            from sklearn.impute import SimpleImputer

            if np.isnan(X).any():
                imputer = SimpleImputer(strategy="mean")
                X = imputer.fit_transform(X)

            # Encode class labels
            lb = LabelBinarizer()
            lb.fit(y_labels)

            def encode(labels):
                Y = lb.transform(labels).astype(float)
                return np.hstack([1 - Y, Y]) if Y.shape[1] == 1 else Y

            Y = encode(y_labels)

            # Fit PLS
            n_comp = min(n_components, min(X.shape) - 1, Y.shape[1])
            pls = PLSRegression(n_components=n_comp, scale=True)
            pls.fit(X, Y)

            # Scores
            T = pls.x_scores_

            # VIP scores
            W = pls.x_weights_
            Q = pls.y_loadings_
            p = X.shape[1]

            # SS = diag(T'T * Q'Q) for each component
            SS = np.diag(T.T @ T @ Q.T @ Q)
            with np.errstate(divide="ignore", invalid="ignore"):
                vip = np.sqrt(p * np.sum(SS * W**2, axis=1) / np.sum(SS))
            vip = np.nan_to_num(vip, nan=0.0)

            from sklearn.model_selection import cross_val_predict

            def cv_q2(labels):
                Y_l = encode(labels)
                Y_cv = cross_val_predict(
                    PLSRegression(n_components=n_comp, scale=True),
                    X,
                    Y_l,
                    cv=stratified_folds(labels, random_state),
                )
                ss_tot_l = np.sum((Y_l - Y_l.mean(axis=0)) ** 2)
                return float(1 - np.sum((Y_l - Y_cv) ** 2) / ss_tot_l)

            ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2)
            ss_res = np.sum((Y - pls.predict(X)) ** 2)
            r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
            q2 = cv_q2(y_labels)
            n_folds = len(stratified_folds(y_labels, random_state))

            # Store results (rows without a group get no scores)
            scores = np.full((adata_plsda.n_obs, T.shape[1]), np.nan)
            scores[has_group] = T
            adata_plsda.obsm["X_plsda"] = scores
            adata_plsda.var["vip_score"] = vip
            adata_plsda.uns["plsda_r2"] = r2
            adata_plsda.uns["plsda_q2"] = q2

            # Permutation test of the cross-validated Q2, same fold scheme
            permutation_p_value = None
            if permutation_test:
                rng = np.random.RandomState(random_state)
                n_better = sum(
                    cv_q2(rng.permutation(y_labels)) >= q2
                    for _ in range(n_permutations)
                )
                permutation_p_value = float((n_better + 1) / (n_permutations + 1))
                adata_plsda.uns["plsda_permutation_p"] = permutation_p_value

            vip_gt_1 = int((vip > 1.0).sum())

            stats = {
                "n_components": n_comp,
                "r2": r2,
                "q2": q2,
                "vip_gt_1_count": vip_gt_1,
                "permutation_p_value": permutation_p_value,
                "permutation_statistic": "q2",
                "cv_folds": n_folds,
                "cv_scheme": "stratified shuffled k-fold",
                "random_state": random_state,
                "n_without_group": int((~has_group).sum()),
                "analysis_type": "metabolomics_pls_da",
            }

            logger.info(f"PLS-DA complete: R2={r2:.3f}, Q2={q2:.3f}, VIP>1: {vip_gt_1}")

            ir = self._create_ir_pls_da(
                group_column,
                n_components,
                permutation_test,
                n_permutations,
                random_state,
            )
            return adata_plsda, stats, ir

        except ToolRefusal:
            raise
        except Exception as e:
            logger.exception(f"Error in PLS-DA: {e}")
            raise MetabolomicsAnalysisError(f"PLS-DA failed: {str(e)}")

    def run_opls_da(
        self,
        adata: anndata.AnnData,
        group_column: str,
        n_orthogonal: int = 1,
        n_predictive: int = 1,
        permutation_test: bool = True,
        n_permutations: int = 100,
        random_state: int = 0,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Run OPLS-DA separating predictive from orthogonal variation.

        Q2 and the permutation test use the PLS-DA scheme: stratified, shuffled
        folds, and every permuted labelling re-cross-validated and compared on
        Q2. Rows without a group are left out.

        Custom NIPALS-based implementation (~100 lines). Separates biological
        variation (predictive) from systematic noise (orthogonal).

        Args:
            adata: AnnData object with metabolomics data
            group_column: Column in obs containing group labels
            n_orthogonal: Number of orthogonal components (default 1)
            n_predictive: Number of predictive components (default 1)
            permutation_test: Run permutation test for validation
            n_permutations: Number of permutations
            random_state: Seed of the folds and the permutations

        Returns:
            Tuple of (AnnData with OPLS-DA results, stats dict, AnalysisStep)
        """
        try:
            logger.info(
                f"Starting OPLS-DA: {n_predictive} predictive, {n_orthogonal} orthogonal"
            )

            has_group, y_labels = grouped_rows(adata, group_column)
            refuse_unfit_groups(adata, has_group, y_labels, group_column)

            adata_opls = adata.copy()

            if hasattr(adata_opls.X, "toarray"):
                X_raw = adata_opls.X.toarray().astype(np.float64)
            else:
                X_raw = np.array(adata_opls.X, dtype=np.float64)
            X_raw = X_raw[has_group]

            # Impute NaN
            from sklearn.impute import SimpleImputer

            if np.isnan(X_raw).any():
                imputer = SimpleImputer(strategy="mean")
                X_raw = imputer.fit_transform(X_raw)

            folds = stratified_folds(y_labels, random_state)
            result = self._opls_da_nipals(
                X_raw, y_labels, n_orthogonal, n_predictive, folds
            )

            def full_rows(scores):
                out = np.full((adata_opls.n_obs, scores.shape[1]), np.nan)
                out[has_group] = scores
                return out

            # Store results (rows without a group get no scores)
            adata_opls.obsm["X_oplsda_pred"] = full_rows(result["predictive_scores"])
            if result["orthogonal_scores"] is not None:
                adata_opls.obsm["X_oplsda_orth"] = full_rows(
                    result["orthogonal_scores"]
                )

            r2 = result["r2"]
            q2 = result["q2"]

            # Warn about overfitting
            if q2 < 0.5:
                logger.warning(
                    f"Q2 = {q2:.3f} < 0.5: model may have poor predictive ability"
                )
            if r2 - q2 > 0.3:
                logger.warning(
                    f"R2-Q2 gap = {r2 - q2:.3f} > 0.3: potential overfitting"
                )

            adata_opls.uns["oplsda_r2"] = r2
            adata_opls.uns["oplsda_q2"] = q2

            # Permutation test of the cross-validated Q2, same fold scheme
            permutation_p_value = None
            if permutation_test:
                rng = np.random.RandomState(random_state)
                n_better = 0
                for _ in range(n_permutations):
                    y_perm = rng.permutation(y_labels)
                    result_perm = self._opls_da_nipals(
                        X_raw,
                        y_perm,
                        n_orthogonal,
                        n_predictive,
                        stratified_folds(y_perm, random_state),
                    )
                    if result_perm["q2"] >= q2:
                        n_better += 1
                permutation_p_value = float((n_better + 1) / (n_permutations + 1))
                adata_opls.uns["oplsda_permutation_p"] = permutation_p_value

            stats = {
                "r2": r2,
                "q2": q2,
                "n_orthogonal": n_orthogonal,
                "n_predictive": n_predictive,
                "permutation_p_value": permutation_p_value,
                "permutation_statistic": "q2",
                "cv_folds": len(folds),
                "cv_scheme": "stratified shuffled k-fold",
                "random_state": random_state,
                "n_without_group": int((~has_group).sum()),
                "analysis_type": "metabolomics_opls_da",
            }

            logger.info(f"OPLS-DA complete: R2={r2:.3f}, Q2={q2:.3f}")

            ir = self._create_ir_opls_da(
                group_column,
                n_orthogonal,
                n_predictive,
                permutation_test,
                n_permutations,
                random_state,
            )
            return adata_opls, stats, ir

        except ToolRefusal:
            raise
        except Exception as e:
            logger.exception(f"Error in OPLS-DA: {e}")
            raise MetabolomicsAnalysisError(f"OPLS-DA failed: {str(e)}")

    def calculate_fold_changes(
        self,
        adata: anndata.AnnData,
        group_column: str,
        reference_group: Optional[str] = None,
        log_space: Optional[bool] = None,
        fold_change_threshold: float = 2.0,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Calculate log2 fold changes of every other group against a reference.

        Args:
            adata: AnnData object with metabolomics data
            group_column: Column in obs containing group labels
            reference_group: Group every other group is compared with; the first
                group by name when not given
            log_space: Whether data is already log-transformed; ``None`` keeps
                the earlier behaviour (log data) and refuses data that looks raw
            fold_change_threshold: A feature is up when log2FC > log2(threshold)
                and down when log2FC < -log2(threshold) (default 2-fold)

        Returns:
            Tuple of (AnnData with fold changes in var, stats dict, AnalysisStep)
        """
        check_fold_change_threshold(fold_change_threshold)
        try:
            logger.info("Starting fold change calculation")

            has_group, labels = grouped_rows(adata, group_column)
            refuse_unfit_groups(adata, has_group, labels, group_column)
            if log_space is None:
                check_data_scale(adata, "log")
                log_space = True

            adata_fc = adata.copy()

            if hasattr(adata_fc.X, "toarray"):
                X = adata_fc.X.toarray().astype(np.float64)
            else:
                X = np.array(adata_fc.X, dtype=np.float64)

            unique_groups = sorted(set(labels))

            # Select reference group
            if reference_group is None:
                reference_group = unique_groups[0]
            elif reference_group not in unique_groups:
                raise ToolRefusal(
                    f"cannot use reference group '{reference_group}'",
                    f"obs['{group_column}'] does not hold it.",
                    "Pass one of the groups as reference_group.",
                    valid_values=unique_groups,
                )

            ref_rows = has_group & (
                adata_fc.obs[group_column].astype(str).to_numpy() == reference_group
            )
            ref_means = np.nanmean(X[ref_rows], axis=0)

            # Every other group is compared with the reference
            comparisons = [g for g in unique_groups if g != reference_group]
            n_up = n_down = 0
            for group in comparisons:
                rows = has_group & (
                    adata_fc.obs[group_column].astype(str).to_numpy() == group
                )
                comp_means = np.nanmean(X[rows], axis=0)
                if log_space:
                    # Data is log-transformed: difference = log ratio
                    log2_fc = comp_means - ref_means
                else:
                    # Raw intensity: ratio, then log2
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratio = np.where(ref_means > 0, comp_means / ref_means, np.nan)
                        log2_fc = np.log2(np.where(ratio > 0, ratio, np.nan))
                suffix = "" if len(comparisons) == 1 else f"_{group}"
                adata_fc.var[f"log2_fold_change{suffix}"] = log2_fc
                adata_fc.var[f"mean_group{suffix}"] = comp_means
                adata_fc.var[f"mean_reference{suffix}"] = ref_means
                cut = np.log2(fold_change_threshold)
                n_up += int(np.nansum(log2_fc > cut))
                n_down += int(np.nansum(log2_fc < -cut))

            stats = {
                "reference": reference_group,
                "comparison": comparisons[0],
                "comparisons": [f"{g} vs {reference_group}" for g in comparisons],
                "groups_not_compared": [],
                "log_space": bool(log_space),
                "n_upregulated": n_up,
                "n_downregulated": n_down,
                "n_without_group": int((~has_group).sum()),
                "analysis_type": "metabolomics_fold_change",
            }

            logger.info(
                f"Fold change complete: {n_up} up, {n_down} down "
                f"(against {reference_group})"
            )

            ir = self._create_ir_fold_changes(
                group_column, reference_group, bool(log_space), fold_change_threshold
            )
            return adata_fc, stats, ir

        except ToolRefusal:
            raise
        except Exception as e:
            logger.exception(f"Error in fold change calculation: {e}")
            raise MetabolomicsAnalysisError(f"Fold change failed: {str(e)}")

    # =========================================================================
    # Private helpers
    # =========================================================================

    def _opls_da_nipals(
        self,
        X_raw: np.ndarray,
        y_labels: np.ndarray,
        n_orthogonal: int,
        n_predictive: int,
        folds: List[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, Any]:
        """
        OPLS-DA via NIPALS algorithm.

        Separates predictive from orthogonal variation in X with respect to Y;
        Q2 is cross-validated over ``folds``.
        """
        # Encode Y
        lb = LabelBinarizer()
        Y = lb.fit_transform(y_labels).astype(float)
        if Y.shape[1] == 1:
            Y = np.hstack([1 - Y, Y])

        # Center and scale
        scaler_x = StandardScaler()
        scaler_y = StandardScaler()
        X_scaled = scaler_x.fit_transform(X_raw)
        Y_scaled = scaler_y.fit_transform(Y)

        # Extract orthogonal components via NIPALS
        X_filtered = X_scaled.copy()
        orthogonal_scores_list = []
        orthogonal_loadings_list = []

        for _ in range(n_orthogonal):
            # PLS weight vector
            w = X_filtered.T @ Y_scaled
            w = w[:, 0]
            w_norm = np.linalg.norm(w)
            if w_norm < 1e-10:
                break
            w = w / w_norm

            # Predictive score
            t = X_filtered @ w

            # Predictive loading
            t_dot = t.T @ t
            if abs(t_dot) < 1e-10:
                break
            p = X_filtered.T @ t / t_dot

            # Orthogonal weight
            w_dot = w.T @ w
            w_orth = p - (w.T @ p / w_dot) * w if abs(w_dot) > 1e-10 else p
            w_orth_norm = np.linalg.norm(w_orth)
            if w_orth_norm < 1e-10:
                break
            w_orth = w_orth / w_orth_norm

            # Orthogonal score and loading
            t_orth = X_filtered @ w_orth
            t_orth_dot = t_orth.T @ t_orth
            if abs(t_orth_dot) < 1e-10:
                break
            p_orth = X_filtered.T @ t_orth / t_orth_dot

            # Remove orthogonal variation
            X_filtered = X_filtered - np.outer(t_orth, p_orth)
            orthogonal_scores_list.append(t_orth)
            orthogonal_loadings_list.append(p_orth)

        # Final predictive PLS on filtered X
        n_pred = min(n_predictive, min(X_filtered.shape) - 1, Y_scaled.shape[1])
        pls = PLSRegression(n_components=n_pred, scale=False)
        pls.fit(X_filtered, Y_scaled)

        predictive_scores = pls.x_scores_
        orthogonal_scores = (
            np.column_stack(orthogonal_scores_list) if orthogonal_scores_list else None
        )

        # R2
        Y_pred = pls.predict(X_filtered)
        ss_tot = np.sum((Y_scaled - Y_scaled.mean(axis=0)) ** 2)
        ss_res = np.sum((Y_scaled - Y_pred) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        # Q2 via cross-validation over the given folds
        press = 0.0
        for train_idx, test_idx in folds:
            X_train = scaler_x.transform(X_raw[train_idx])
            X_test = scaler_x.transform(X_raw[test_idx])
            y_train = y_labels[train_idx]
            y_test_labels = y_labels[test_idx]

            Y_train = lb.transform(y_train).astype(float)
            if Y_train.shape[1] == 1:
                Y_train = np.hstack([1 - Y_train, Y_train])
            Y_test = lb.transform(y_test_labels).astype(float)
            if Y_test.shape[1] == 1:
                Y_test = np.hstack([1 - Y_test, Y_test])

            Y_train_scaled = scaler_y.transform(Y_train)
            Y_test_scaled = scaler_y.transform(Y_test)

            # Remove orthogonal from train and test
            X_train_f = X_train.copy()
            X_test_f = X_test.copy()
            for p_orth in orthogonal_loadings_list:
                t_orth_train = X_train_f @ (p_orth / (p_orth.T @ p_orth + 1e-10))
                X_train_f = X_train_f - np.outer(t_orth_train, p_orth)
                t_orth_test = X_test_f @ (p_orth / (p_orth.T @ p_orth + 1e-10))
                X_test_f = X_test_f - np.outer(t_orth_test, p_orth)

            try:
                pls_cv = PLSRegression(n_components=n_pred, scale=False)
                pls_cv.fit(X_train_f, Y_train_scaled)
                Y_pred_test = pls_cv.predict(X_test_f)
                press += np.sum((Y_test_scaled - Y_pred_test) ** 2)
            except Exception:
                press += np.sum(Y_test_scaled**2)

        q2 = float(1 - press / ss_tot) if ss_tot > 0 else 0.0

        return {
            "predictive_scores": predictive_scores,
            "orthogonal_scores": orthogonal_scores,
            "r2": r2,
            "q2": q2,
            "model": pls,
            "X_filtered": X_filtered,
        }
