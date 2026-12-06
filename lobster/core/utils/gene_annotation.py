"""
Unified gene annotation for QC metrics (mitochondrial and ribosomal genes).

Provides the runtime callables and, built from their source, an equivalent string
for notebook export via the AnalysisStep helper_code mechanism, so runtime and
exported notebooks use the same annotation logic.

Genes are matched on their symbols: the index, or, when the index holds Ensembl ids,
a symbol column such as var["feature_name"] (CELLxGENE). The cascade:
  1. Human HGNC (MT-, RPS/RPL)
  2. Mouse MGI / rat RGD (mt- / Mt-, Rps/Rpl)
  3. Alt delimiters / generic lowercase (MT., rps/rpl)
  4. Ensembl ids of the mitochondrial genome, matched exactly / compact regex (RP[SL]\\d+)
  5. Generic fallback (mito/mitochondr, ribosom)
"""

import inspect
import re
import warnings

import numpy as np

# The genes of the mitochondrial genome by Ensembl id, 37 per species, as Ensembl's
# REST API lists them (overlap/region/<species>/MT?feature=gene). An id prefix is not
# enough: ENSG00000198* also holds hundreds of nuclear genes (IRAK4, NOL8, ...).
_MT_GENOME_IDS = frozenset(
    {
        # human GRCh38
        "ENSG00000198695", "ENSG00000198712", "ENSG00000198727", "ENSG00000198763",
        "ENSG00000198786", "ENSG00000198804", "ENSG00000198840", "ENSG00000198886",
        "ENSG00000198888", "ENSG00000198899", "ENSG00000198938", "ENSG00000209082",
        "ENSG00000210049", "ENSG00000210077", "ENSG00000210082", "ENSG00000210100",
        "ENSG00000210107", "ENSG00000210112", "ENSG00000210117", "ENSG00000210127",
        "ENSG00000210135", "ENSG00000210140", "ENSG00000210144", "ENSG00000210151",
        "ENSG00000210154", "ENSG00000210156", "ENSG00000210164", "ENSG00000210174",
        "ENSG00000210176", "ENSG00000210184", "ENSG00000210191", "ENSG00000210194",
        "ENSG00000210195", "ENSG00000210196", "ENSG00000211459", "ENSG00000212907",
        "ENSG00000228253",
        # mouse GRCm39
        "ENSMUSG00000064336", "ENSMUSG00000064337", "ENSMUSG00000064338", "ENSMUSG00000064339",
        "ENSMUSG00000064340", "ENSMUSG00000064341", "ENSMUSG00000064342", "ENSMUSG00000064343",
        "ENSMUSG00000064344", "ENSMUSG00000064345", "ENSMUSG00000064346", "ENSMUSG00000064347",
        "ENSMUSG00000064348", "ENSMUSG00000064349", "ENSMUSG00000064350", "ENSMUSG00000064351",
        "ENSMUSG00000064352", "ENSMUSG00000064353", "ENSMUSG00000064354", "ENSMUSG00000064355",
        "ENSMUSG00000064356", "ENSMUSG00000064357", "ENSMUSG00000064358", "ENSMUSG00000064359",
        "ENSMUSG00000064360", "ENSMUSG00000064361", "ENSMUSG00000064363", "ENSMUSG00000064364",
        "ENSMUSG00000064365", "ENSMUSG00000064366", "ENSMUSG00000064367", "ENSMUSG00000064368",
        "ENSMUSG00000064369", "ENSMUSG00000064370", "ENSMUSG00000064371", "ENSMUSG00000064372",
        "ENSMUSG00000065947",
    }
)  # fmt: skip
# var columns that hold gene symbols when the index holds Ensembl ids
_SYMBOL_COLUMNS = (
    "gene_symbols",
    "gene_symbol",
    "feature_name",
    "gene_name",
    "gene_names",
    "symbol",
)
_ENSEMBL_ID = re.compile(r"^ENS[A-Z]*G\d{11}(\.\d+)?$")


def annotate_qc_genes(adata):
    """
    Annotate mitochondrial and ribosomal genes in adata.var using a 5-pattern cascade.

    Sets adata.var['mt'] (bool) and adata.var['ribo'] (bool).
    Idempotent: keeps a column that already flags a gene (a column that flags none
    is detected again).

    Args:
        adata: AnnData object with gene names in var_names (or, for Ensembl ids,
            symbols in a var column such as 'feature_name').
    """
    names = qc_gene_names(adata.var_names, adata.var)
    if "mt" not in adata.var.columns or not adata.var["mt"].isin([True]).any():
        mt_mask = _detect_mt(names)
        adata.var["mt"] = mt_mask
        n = int(np.sum(mt_mask))
        if n == 0:
            warnings.warn(
                "No mitochondrial genes detected by any pattern. "
                "MT QC metrics will be 0%."
            )
        else:
            print(f"Mitochondrial genes annotated: {n}")

    if "ribo" not in adata.var.columns or not adata.var["ribo"].isin([True]).any():
        ribo_mask = _detect_ribo(names)
        adata.var["ribo"] = ribo_mask
        n = int(np.sum(ribo_mask))
        if n == 0:
            warnings.warn(
                "No ribosomal genes detected by any pattern. "
                "Ribosomal QC metrics will be 0%."
            )
        else:
            print(f"Ribosomal genes annotated: {n}")


def qc_gene_names(var_names, var=None):
    """The names to match QC genes on: the symbols when most of the index are Ensembl
    ids and var has a symbol column (an id stands in for a missing symbol), else the
    index."""
    names = [str(name) for name in var_names]
    if var is None or not names:
        return names
    if sum(bool(_ENSEMBL_ID.match(name)) for name in names) * 2 <= len(names):
        return names
    for column in _SYMBOL_COLUMNS:
        if column in var.columns:
            symbols = var[column].astype(object).tolist()
            return [
                (
                    symbol
                    if isinstance(symbol, str) and symbol not in ("", "nan")
                    else name
                )
                for symbol, name in zip(symbols, names)
            ]
    return names


def _detect_mt(gene_names):
    """Detect mitochondrial genes with 5-pattern cascade."""
    arr = np.array(gene_names, dtype=str)

    # Pattern 1: Human HGNC (MT-)
    mask = np.array([g.startswith("MT-") for g in arr], dtype=bool)
    if mask.any():
        return mask

    # Pattern 2: Mouse MGI (mt-) / rat RGD (Mt-)
    mask = np.array([g.startswith(("mt-", "Mt-")) for g in arr], dtype=bool)
    if mask.any():
        return mask

    # Pattern 3: Alternative delimiter (MT.)
    mask = np.array([g.startswith("MT.") for g in arr], dtype=bool)
    if mask.any():
        return mask

    # Pattern 4: Ensembl ids of the mitochondrial genome, exactly (a version suffix is ignored)
    mask = np.array([g.split(".")[0] in _MT_GENOME_IDS for g in arr], dtype=bool)
    if mask.any():
        return mask

    # Pattern 5: Generic fallback (contains "mito" or "mitochondr")
    pat = re.compile(r"mito|mitochondr", re.IGNORECASE)
    mask = np.array([bool(pat.search(g)) for g in arr], dtype=bool)
    if mask.any():
        return mask

    return np.zeros(len(arr), dtype=bool)


def _detect_ribo(gene_names):
    """Detect ribosomal genes with 5-pattern cascade."""
    arr = np.array(gene_names, dtype=str)

    # Pattern 1: Human HGNC (RPS/RPL)
    mask = np.array(
        [g.startswith("RPS") or g.startswith("RPL") for g in arr], dtype=bool
    )
    if mask.any():
        return mask

    # Pattern 2: Mouse MGI (Rps/Rpl)
    mask = np.array(
        [g.startswith("Rps") or g.startswith("Rpl") for g in arr], dtype=bool
    )
    if mask.any():
        return mask

    # Pattern 3: Generic lowercase (rps/rpl)
    mask = np.array(
        [g.lower().startswith("rps") or g.lower().startswith("rpl") for g in arr],
        dtype=bool,
    )
    if mask.any():
        return mask

    # Pattern 4: Compact regex (RP[SL]\d+)
    pat = re.compile(r"^RP[SL]\d+")
    mask = np.array([bool(pat.match(g)) for g in arr], dtype=bool)
    if mask.any():
        return mask

    # Pattern 5: Generic fallback (contains "ribosom")
    mask = np.array(["ribosom" in g.lower() for g in arr], dtype=bool)
    if mask.any():
        return mask

    return np.zeros(len(arr), dtype=bool)


def count_matrix(adata):
    """The raw counts of adata, never normalized values.

    The first that holds whole numbers of: X (only without `uns["log1p"]`),
    `layers["counts"]`, `adata.raw` with its own genes (scanpy's recipe often sets
    raw after log1p). Returns (source, matrix, var), or (None, None, None).
    """

    def holds_counts(matrix):
        # shortcut: checks the first 1e6 values; a matrix whose tail alone is non-integer passes
        values = matrix.data if hasattr(matrix, "toarray") else np.asarray(matrix)
        values = values.ravel()[:1_000_000]
        return bool(np.all(np.mod(values, 1) == 0))

    candidates = []
    if "log1p" not in adata.uns:
        candidates.append(("X", adata.X, adata.var))
    if "counts" in adata.layers:
        candidates.append(("layers['counts']", adata.layers["counts"], adata.var))
    if adata.raw is not None:
        candidates.append(("raw", adata.raw.X, adata.raw.var))
    for source, matrix, var in candidates:
        if holds_counts(matrix):
            return source, matrix, var
    return None, None, None


def looks_normalized(adata):
    """Whether X holds normalized values: marked by `uns["log1p"]`, scaled (over a
    quarter of the values negative), or log-normalized with no mark, when every cell un-logs (base e or 2) to
    the same total within 5 % (checked on the first 1,000 cells). Non-integer counts,
    such as after ambient-RNA correction, have totals that differ from cell to cell."""
    if "log1p" in adata.uns:
        return True
    rows = adata.X[:1000]
    sparse = hasattr(rows, "toarray")
    values = rows.data if sparse else np.asarray(rows)
    if values.size == 0 or rows.shape[0] < 2:
        return False
    if np.mean(values < 0) > 0.25:  # centred (scaled) values; counts have none
        return True
    for unlog in (np.expm1, lambda v: np.exp2(v) - 1):
        with np.errstate(over="ignore", invalid="ignore"):
            if sparse:
                unlogged = rows.astype(np.float64)
                unlogged.data = unlog(unlogged.data)
            else:
                unlogged = unlog(np.asarray(rows, dtype=np.float64))
            totals = np.asarray(unlogged.sum(axis=1)).ravel()
            totals = totals[totals > 0]
            if (
                totals.size >= 2
                and np.all(np.isfinite(totals))
                and np.ptp(totals) <= 0.05 * np.median(totals)
            ):
                return True
    return False


def qc_counts(adata):
    """A copy of adata with raw counts in X, for QC metrics and filtering.

    The counts come from `count_matrix`; from `.raw` the copy has raw's genes. With
    no whole-number counts X is used as it is, unless `looks_normalized`: then a
    ValueError says so, since QC percentages from normalized values are wrong.
    """
    source, _, _ = count_matrix(adata)
    if source == "raw":
        out = adata.raw.to_adata()
    else:
        out = adata.copy()
        if source == "layers['counts']":
            out.X = out.layers["counts"].copy()
        elif source is None and looks_normalized(out):
            raise ValueError(
                "QC needs raw counts, but X holds normalized values and no raw counts "
                "were found in layers['counts'] or .raw. Load the data with its raw "
                "counts and run QC again."
            )
    if source is not None:
        out.uns.pop("log1p", None)
    return out


# ---------------------------------------------------------------------------
# String constant for notebook helper_code injection: the source of the functions
# above with the constants they read, so a notebook runs the same code.
# It uses only `re`, `warnings` and `numpy`, no lobster imports.
# ---------------------------------------------------------------------------

ANNOTATE_QC_GENES_HELPER = "\n\n".join(
    [
        "import re\nimport warnings\n\nimport numpy as np",
        f"_MT_GENOME_IDS = frozenset({sorted(_MT_GENOME_IDS)!r})",
        f"_SYMBOL_COLUMNS = {_SYMBOL_COLUMNS!r}",
        f"_ENSEMBL_ID = re.compile({_ENSEMBL_ID.pattern!r})",
        *(
            inspect.getsource(function)
            for function in (
                annotate_qc_genes,
                qc_gene_names,
                _detect_mt,
                _detect_ribo,
                count_matrix,
                looks_normalized,
                qc_counts,
            )
        ),
    ]
)
