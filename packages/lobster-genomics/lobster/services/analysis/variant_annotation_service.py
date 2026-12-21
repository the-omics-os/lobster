"""
Variant annotation service for genomics/DNA data.

The service annotates variants with gene names, functional consequences and
population frequencies from the Ensembl VEP REST API (one GET per variant,
about 15 requests per second).

All methods return 3-tuples (AnnData, Dict, AnalysisStep) for provenance
tracking and reproducible notebook export via /pipeline export.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import anndata
import numpy as np
import pandas as pd
import requests

from lobster.core.provenance.analysis_ir import AnalysisStep, ParameterSpec
from lobster.utils.logger import get_logger

logger = get_logger(__name__)

#: Population keys Ensembl VEP writes per allele. ``population`` must be one.
GNOMAD_POPULATIONS = (
    "afr",
    "ami",
    "amr",
    "asj",
    "eas",
    "fin",
    "mid",
    "nfe",
    "remaining",
    "sas",
)
POPULATIONS = (
    ("afr", "amr", "eas", "eur", "sas")
    + tuple(f"gnomade_{pop}" for pop in GNOMAD_POPULATIONS)
    + tuple(f"gnomadg_{pop}" for pop in GNOMAD_POPULATIONS)
)

#: Exact ClinVar germline terms, one class each. Any other single term is
#: "other"; a record with several terms is "conflicting".
CLINVAR_CLASSES = {
    "pathogenic": "pathogenic",
    "likely_pathogenic": "pathogenic",
    "pathogenic/likely_pathogenic": "pathogenic",
    "benign": "benign",
    "likely_benign": "benign",
    "benign/likely_benign": "benign",
    "uncertain_significance": "vus",
    "conflicting_classifications_of_pathogenicity": "conflicting",
    "conflicting_interpretations_of_pathogenicity": "conflicting",
}

#: Lower is more severe; used to choose a transcript.
IMPACT_ORDER = {"HIGH": 0, "MODERATE": 1, "LOW": 2, "MODIFIER": 3}


class VariantAnnotationError(Exception):
    """Raised when variant annotation fails."""

    pass


def classify_clinvar(value: Any) -> Optional[str]:
    """The ClinVar class of one term string, or ``None`` without a term."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    terms = {
        term.strip().lower().replace(" ", "_")
        for term in text.split(",")
        if term.strip()
    }
    if not terms:
        return None
    if len(terms) > 1:
        return "conflicting"
    return CLINVAR_CLASSES.get(next(iter(terms)), "other")


def resolve_genome_build(data_build: Optional[str], genome_build: Optional[str]) -> str:
    """The build of the annotation: the one passed, else the one the data states.

    Both must agree when both exist. Returns "hg38" or "hg19"; raises
    :class:`VariantAnnotationError` when the data states no build and none is
    passed, or when the two differ.
    """
    builds = {"hg38": "hg38", "grch38": "hg38", "hg19": "hg19", "grch37": "hg19"}
    data_build = builds.get(str(data_build or "").lower()) if data_build else None
    passed = builds.get(str(genome_build).lower()) if genome_build else None
    if genome_build and passed is None:
        raise VariantAnnotationError(
            f"Invalid genome_build: {genome_build}. Supported: GRCh37, GRCh38, hg19, hg38"
        )
    if data_build and passed and data_build != passed:
        raise VariantAnnotationError(
            f"data build {data_build} differs from genome_build {passed}; "
            "positions differ between builds"
        )
    build = passed or data_build
    if build is None:
        raise VariantAnnotationError(
            "the data states no genome build and genome_build was not passed"
        )
    return build


class VariantAnnotationService:
    """
    Variant annotation from the Ensembl VEP REST API.

    This service annotates genomic variants with:
    - Gene names and IDs, and the transcript they come from (MANE Select)
    - Functional consequences (e.g., missense, synonymous)
    - Gene biotypes (e.g., protein_coding, lincRNA)
    - Population allele frequencies (gnomAD genomes or exomes, 1000 Genomes,
      one population on request)
    - Clinical significance (ClinVar)
    - Pathogenicity scores (CADD, SIFT, PolyPhen)

    All methods follow Lobster's (adata, stats, ir) tuple pattern.
    """

    # Supported annotation sources
    ANNOTATION_SOURCES = ["ensembl_vep"]

    # Genome builds the service accepts
    GENOME_BUILDS = ["hg38", "hg19", "GRCh38", "GRCh37"]

    # Annotation column definitions
    ANNOTATION_COLUMNS = {
        "annotation_status": "Lookup status of the variant (ok, http_503, not_found)",
        "transcript_id": "Ensembl transcript the annotation comes from",
        "gene_symbol": "Gene name (e.g., BRCA1)",
        "gene_id": "Ensembl gene ID (e.g., ENSG00000012048)",
        "consequence": "Variant consequence (e.g., missense_variant)",
        "biotype": "Gene biotype (e.g., protein_coding)",
        "gnomad_af": "gnomAD allele frequency of the matched allele",
        "af_source": "gnomAD release behind gnomad_af (gnomadg genomes, gnomade exomes)",
        "af_1kg": "1000 Genomes global allele frequency",
        "clinvar_significance": "ClinVar clinical significance (e.g., Pathogenic)",
        "cadd_score": "CADD pathogenicity score",
        "sift_score": "SIFT deleteriousness score",
        "sift_prediction": "SIFT prediction term (e.g., deleterious)",
        "polyphen_score": "PolyPhen2 pathogenicity score",
        "polyphen_prediction": "PolyPhen prediction term (e.g., probably_damaging)",
    }

    def __init__(self):
        """Initialize variant annotation service."""
        logger.debug("Initializing VariantAnnotationService")

        # (genome build, chr:pos:ref:alt) -> annotation dict
        self._annotation_cache = {}

        logger.debug("VariantAnnotationService initialized successfully")

    def annotate_variants(
        self,
        adata: anndata.AnnData,
        annotation_source: str = "ensembl_vep",
        genome_build: Optional[str] = None,
        population: Optional[str] = None,
        retry_attempts: int = 3,
        retry_delay: float = 2.0,
        use_cache: bool = True,
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Annotate variants with genes, consequences, frequencies and scores.

        This method enriches variant data with annotations from Ensembl VEP.
        Annotations are added to adata.var as new columns.

        Args:
            adata: AnnData object with variant data in .var
            annotation_source: Annotation source ("ensembl_vep")
            genome_build: Reference genome build. None takes the build the data
                states (adata.uns["genome_build"], written by load_vcf); a passed
                build must agree with it, because positions differ between builds
            population: Population key for an extra ``af_<population>`` column;
                one of POPULATIONS (e.g., "afr", "gnomadg_nfe"). None writes none
            retry_attempts: Number of attempts per variant on API failure
            retry_delay: Base delay (seconds) between retries (exponential backoff)
            use_cache: Whether to reuse annotations fetched earlier in this session

        Returns:
            Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
                - AnnData with annotations added to .var; each variant carries
                  ``annotation_status`` (ok, http_<code>, not_found,
                  non_standard_allele, request_failed)
                - Annotation statistics dictionary
                - AnalysisStep IR for notebook export

        Raises:
            VariantAnnotationError: If inputs are invalid or no variant was annotated
        """
        try:
            logger.info(
                f"Starting variant annotation: {adata.n_vars} variants, "
                f"source={annotation_source}, population={population}"
            )

            self._validate_inputs(adata, annotation_source, population)
            population = str(population).lower() if population else None
            genome_build = resolve_genome_build(
                adata.uns.get("genome_build"), genome_build
            )

            adata_annotated = adata.copy()
            var_df = self._prepare_variant_dataframe(adata_annotated)
            logger.info(f"Prepared {len(var_df)} variants for annotation")

            annotations, status = self._annotate_with_ensembl(
                var_df, genome_build, population, retry_attempts, retry_delay, use_cache
            )

            n = len(var_df)
            if not annotations:
                counts = pd.Series(status).value_counts()
                detail = "; ".join(f"{s} for {c} of {n}" for s, c in counts.items())
                raise VariantAnnotationError(
                    f"Ensembl VEP annotated 0 of {n} variants: {detail}"
                )

            self._merge_annotations(adata_annotated, pd.DataFrame(annotations), status)
            stats = self._compile_statistics(
                adata_annotated, annotation_source, genome_build, population, status
            )

            logger.info(
                f"Annotation completed: {stats['n_variants_annotated']}/{stats['n_variants']} "
                f"variants annotated ({stats['annotation_rate_pct']:.1f}%)"
            )

            ir = self._create_annotation_ir(annotation_source, genome_build, population)

            return adata_annotated, stats, ir

        except VariantAnnotationError:
            raise
        except Exception as e:
            logger.exception(f"Error in variant annotation: {e}")
            raise VariantAnnotationError(f"Variant annotation failed: {str(e)}")

    def normalize_variants(
        self,
        adata: anndata.AnnData,
        ref_col: str = "REF",
        alt_col: str = "ALT",
        pos_col: str = "POS",
        chrom_col: str = "CHROM",
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Normalize variant representations: trim shared padding bases.

        Left-trims the common prefix and right-trims the common suffix of REF and
        ALT (keeping at least one base of each) and shifts POS accordingly.
        A row whose ALT holds several alleles (comma) has one genotype column for
        several alleles; it is refused, because splitting it would copy one
        genotype to every allele. load_vcf splits such rows when it reads the file.

        Args:
            adata: AnnData object with variant data in .var
            ref_col: Column name for reference allele (default: "REF")
            alt_col: Column name for alternate allele (default: "ALT")
            pos_col: Column name for position (default: "POS")
            chrom_col: Column name for chromosome (default: "CHROM")

        Returns:
            Tuple[AnnData, Dict, AnalysisStep]: Normalized AnnData, stats, IR

        Raises:
            VariantAnnotationError: If required columns are missing or a row holds several ALT alleles
        """
        try:
            logger.info(f"Normalizing variants: {adata.n_vars} variants")

            for col in [ref_col, alt_col, pos_col, chrom_col]:
                if col not in adata.var.columns:
                    raise VariantAnnotationError(
                        f"Required column '{col}' not found in adata.var. "
                        f"Available: {list(adata.var.columns)}"
                    )

            collapsed = adata.var[alt_col].astype(str).str.contains(",", na=False)
            if collapsed.any():
                name = adata.var.index[collapsed][0]
                raise VariantAnnotationError(
                    f"variant '{name}' has ALT '{adata.var.loc[name, alt_col]}' with several "
                    "alleles in one genotype column; load the VCF again to split it"
                )

            adata_norm = adata.copy()
            n_trimmed = 0
            ref_new, alt_new, pos_new = [], [], []
            for ref, alt, pos in zip(
                adata_norm.var[ref_col],
                adata_norm.var[alt_col],
                adata_norm.var[pos_col],
            ):
                trimmed_ref, trimmed_alt, trimmed_pos = self._trim_alleles(
                    str(ref), str(alt), int(pos)
                )
                n_trimmed += int(trimmed_ref != str(ref) or trimmed_alt != str(alt))
                ref_new.append(trimmed_ref)
                alt_new.append(trimmed_alt)
                pos_new.append(trimmed_pos)

            adata_norm.var[ref_col] = ref_new
            adata_norm.var[alt_col] = alt_new
            adata_norm.var[pos_col] = pos_new

            # Keep the alleles read from the file, for tracking
            adata_norm.var["REF_normalized"] = adata_norm.var[ref_col].astype(str)
            adata_norm.var["ALT_normalized"] = adata_norm.var[alt_col].astype(str)
            adata_norm.var["POS_normalized"] = adata_norm.var[pos_col]

            stats = {
                "analysis_type": "variant_normalization",
                "n_variants_before": adata.n_vars,
                "n_variants_after": adata_norm.n_vars,
                "n_trimmed": n_trimmed,
            }

            logger.info(
                f"Normalization completed: {adata.n_vars} variants, {n_trimmed} trimmed"
            )

            ir = self._create_normalize_ir()

            return adata_norm, stats, ir

        except VariantAnnotationError:
            raise
        except Exception as e:
            logger.exception(f"Error in variant normalization: {e}")
            raise VariantAnnotationError(f"Variant normalization failed: {str(e)}")

    def _trim_alleles(self, ref: str, alt: str, pos: int) -> Tuple[str, str, int]:
        """
        Trim the common prefix and suffix between REF and ALT.

        Keeps at least 1 base in each allele.

        Args:
            ref: Reference allele
            alt: Alternate allele
            pos: Genomic position

        Returns:
            Tuple of (trimmed_ref, trimmed_alt, adjusted_pos)
        """
        # Right-trim common suffix (keep at least 1 base)
        while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
            ref = ref[:-1]
            alt = alt[:-1]

        # Left-trim common prefix (keep at least 1 base)
        trim_left = 0
        while (
            len(ref) - trim_left > 1
            and len(alt) - trim_left > 1
            and ref[trim_left] == alt[trim_left]
        ):
            trim_left += 1

        if trim_left > 0:
            ref = ref[trim_left:]
            alt = alt[trim_left:]
            pos = pos + trim_left

        return ref, alt, pos

    def prioritize_variants(
        self,
        adata: anndata.AnnData,
        consequence_col: str = "consequence",
        frequency_col: str = "gnomad_af",
        clinvar_col: str = "clinvar_significance",
        cadd_col: str = "cadd_score",
        sift_col: str = "sift_prediction",
        polyphen_col: str = "polyphen_prediction",
    ) -> Tuple[anndata.AnnData, Dict[str, Any], AnalysisStep]:
        """
        Prioritize variants by composite score based on consequence, rarity, and pathogenicity.

        Computes a priority score (0-1) for each variant:
        - Consequence severity (0-0.4): Based on VEP consequence types
        - Population rarity (0-0.3): Lower allele frequency = higher score; a
          missing frequency adds 0 and sets ``af_available`` False
        - Pathogenicity (0-0.3): ClinVar class, CADD, SIFT, PolyPhen

        Missing annotation columns score 0 for that component.

        Args:
            adata: AnnData object with variant annotations in .var
            consequence_col: Column with VEP consequence types
            frequency_col: Column with the allele frequency
            clinvar_col: Column with ClinVar significance
            cadd_col: Column with CADD phred scores
            sift_col: Column with SIFT prediction terms
            polyphen_col: Column with PolyPhen prediction terms

        Returns:
            Tuple[AnnData, Dict, AnalysisStep]: AnnData with priority_score/rank, stats, IR
        """
        try:
            logger.info(f"Prioritizing {adata.n_vars} variants")

            adata_pri = adata.copy()
            n_variants = adata_pri.n_vars

            # Consequence severity scoring (0-0.4)
            consequence_severity_map = {
                "transcript_ablation": 0.4,
                "splice_acceptor_variant": 0.4,
                "splice_donor_variant": 0.4,
                "stop_gained": 0.4,
                "frameshift_variant": 0.4,
                "stop_lost": 0.35,
                "start_lost": 0.35,
                "missense_variant": 0.3,
                "inframe_insertion": 0.2,
                "inframe_deletion": 0.2,
                "protein_altering_variant": 0.2,
                "splice_region_variant": 0.15,
                "incomplete_terminal_codon_variant": 0.1,
                "synonymous_variant": 0.05,
                "coding_sequence_variant": 0.05,
                "5_prime_UTR_variant": 0.03,
                "3_prime_UTR_variant": 0.03,
                "intron_variant": 0.01,
                "intergenic_variant": 0.01,
                "upstream_gene_variant": 0.01,
                "downstream_gene_variant": 0.01,
            }

            def severity(value: Any) -> float:
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    return 0.0
                terms = str(value).split(",")
                return max(consequence_severity_map.get(t.strip(), 0.01) for t in terms)

            consequence_scores = np.zeros(n_variants)
            if consequence_col in adata_pri.var.columns:
                consequence_scores = (
                    adata_pri.var[consequence_col].map(severity).to_numpy(dtype=float)
                )

            # Population rarity scoring (0-0.3); a missing frequency adds 0
            rarity_scores = np.zeros(n_variants)
            af_available = np.zeros(n_variants, dtype=bool)
            if frequency_col in adata_pri.var.columns:
                af_numeric = pd.to_numeric(
                    adata_pri.var[frequency_col], errors="coerce"
                )
                af_available = af_numeric.notna().to_numpy()
                af_values = af_numeric.fillna(1.0).to_numpy(dtype=float)
                rarity_scores = np.select(
                    [
                        af_values == 0,
                        af_values < 0.001,
                        af_values < 0.01,
                        af_values < 0.05,
                    ],
                    [0.3, 0.25, 0.2, 0.1],
                    default=0.0,
                )
            adata_pri.var["af_available"] = af_available

            # Pathogenicity scoring (0-0.3)
            # ClinVar component (0-0.3): by exact ClinVar class; conflicting and
            # other terms add nothing
            pathogenicity_scores = np.zeros(n_variants)
            clinvar_classes = pd.Series(None, index=adata_pri.var.index, dtype=object)
            if clinvar_col in adata_pri.var.columns:
                clinvar_classes = adata_pri.var[clinvar_col].map(classify_clinvar)
                pathogenicity_scores += (
                    clinvar_classes.isin(["pathogenic"]).to_numpy() * 0.3
                )
                pathogenicity_scores += clinvar_classes.eq("vus").to_numpy() * 0.1

            # CADD component (adds up to 0.1)
            if cadd_col in adata_pri.var.columns:
                cadd = pd.to_numeric(adata_pri.var[cadd_col], errors="coerce").fillna(
                    0.0
                )
                pathogenicity_scores = np.minimum(
                    pathogenicity_scores + (cadd > 20).to_numpy() * 0.1, 0.3
                )

            # SIFT component (adds up to 0.05)
            if sift_col in adata_pri.var.columns:
                sift = (
                    adata_pri.var[sift_col]
                    .astype(str)
                    .str.lower()
                    .str.contains("deleterious", na=False)
                )
                pathogenicity_scores = np.minimum(
                    pathogenicity_scores + sift.to_numpy() * 0.05, 0.3
                )

            # PolyPhen component (adds up to 0.05)
            if polyphen_col in adata_pri.var.columns:
                polyphen = (
                    adata_pri.var[polyphen_col]
                    .astype(str)
                    .str.lower()
                    .str.contains("probably_damaging", na=False)
                )
                pathogenicity_scores = np.minimum(
                    pathogenicity_scores + polyphen.to_numpy() * 0.05, 0.3
                )

            # Composite score
            priority_scores = consequence_scores + rarity_scores + pathogenicity_scores

            # Store results
            adata_pri.var["priority_score"] = priority_scores
            adata_pri.var["priority_rank"] = (
                pd.Series(priority_scores)
                .rank(ascending=False, method="min")
                .astype(int)
                .values
            )

            # Build stats
            n_high = int((priority_scores > 0.6).sum())
            n_medium = int(((priority_scores >= 0.3) & (priority_scores <= 0.6)).sum())
            n_low = int((priority_scores < 0.3).sum())

            # Top 10 variants
            top_indices = np.argsort(priority_scores)[::-1][:10]
            top_variants = []
            for idx in top_indices:
                variant_info = {
                    "variant_id": adata_pri.var.index[idx],
                    "priority_score": float(priority_scores[idx]),
                    "priority_rank": int(adata_pri.var["priority_rank"].iloc[idx]),
                }
                if consequence_col in adata_pri.var.columns:
                    variant_info["consequence"] = str(
                        adata_pri.var[consequence_col].iloc[idx]
                    )
                top_variants.append(variant_info)

            stats = {
                "analysis_type": "variant_prioritization",
                "n_variants_scored": n_variants,
                "n_high_priority": n_high,
                "n_medium_priority": n_medium,
                "n_low_priority": n_low,
                "n_af_missing": int((~af_available).sum()),
                "clinvar_class_counts": clinvar_classes.dropna()
                .value_counts()
                .to_dict(),
                "top_variants": top_variants,
            }

            logger.info(
                f"Prioritization completed: {n_high} high, {n_medium} medium, {n_low} low priority"
            )

            ir = self._create_prioritize_ir()

            return adata_pri, stats, ir

        except Exception as e:
            logger.exception(f"Error in variant prioritization: {e}")
            raise VariantAnnotationError(f"Variant prioritization failed: {str(e)}")

    # ===== Validation Methods =====

    def _validate_inputs(
        self,
        adata: anndata.AnnData,
        annotation_source: str,
        population: Optional[str],
    ) -> None:
        """
        Validate inputs for variant annotation.

        Args:
            adata: AnnData object
            annotation_source: Annotation source
            population: Population key or None

        Raises:
            VariantAnnotationError: If inputs are invalid
        """
        if adata.n_vars == 0:
            raise VariantAnnotationError("No variants found in AnnData object")

        required_cols = ["CHROM", "POS", "REF", "ALT"]
        missing = [col for col in required_cols if col not in adata.var.columns]
        if missing:
            raise VariantAnnotationError(
                f"Missing required columns in adata.var: {missing}. "
                f"Expected: {required_cols}"
            )

        if annotation_source not in self.ANNOTATION_SOURCES:
            raise VariantAnnotationError(
                f"Invalid annotation_source: {annotation_source}. genebe needs numpy<2 "
                f"and is not supported. Supported: {self.ANNOTATION_SOURCES}"
            )

        if population is not None and str(population).lower() not in POPULATIONS:
            raise VariantAnnotationError(
                f"Unknown population: {population}. Choose one of the keys Ensembl VEP "
                f"writes: {list(POPULATIONS)}"
            )

    # ===== Data Preparation Methods =====

    def _prepare_variant_dataframe(self, adata: anndata.AnnData) -> pd.DataFrame:
        """
        Prepare variant DataFrame from adata.var.

        Args:
            adata: AnnData object with variant data

        Returns:
            DataFrame with columns: chr, pos, ref, alt, variant_id
        """
        var_df = adata.var[["CHROM", "POS", "REF", "ALT"]].copy()
        var_df.columns = ["chr", "pos", "ref", "alt"]

        # Ensembl names chromosomes without the "chr" prefix
        var_df["chr"] = var_df["chr"].astype(str).str.replace("chr", "", regex=False)

        var_df["variant_id"] = (
            var_df["chr"].astype(str)
            + ":"
            + var_df["pos"].astype(str)
            + ":"
            + var_df["ref"].astype(str)
            + ":"
            + var_df["alt"].astype(str)
        )

        return var_df

    # ===== Annotation Methods =====

    def _annotate_with_ensembl(
        self,
        var_df: pd.DataFrame,
        genome_build: str,
        population: Optional[str],
        retry_attempts: int,
        retry_delay: float,
        use_cache: bool,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
        """
        Annotate variants using the Ensembl VEP REST API, one GET per variant.

        Note: Ensembl VEP has rate limits (15 requests/second).

        Args:
            var_df: Variant DataFrame with columns: chr, pos, ref, alt, variant_id
            genome_build: Genome build (hg38 or hg19)
            population: Population key for an ``af_<population>`` field, or None
            retry_attempts: Number of attempts per variant
            retry_delay: Base delay between attempts (seconds)
            use_cache: Whether to use cached annotations

        Returns:
            The annotation dicts of the variants Ensembl answered, and a
            lookup status per variant_id.

        Raises:
            VariantAnnotationError: If requests is missing
        """
        logger.info("Annotating with Ensembl VEP REST API (rate limited)")

        # GRCh37/hg19 requires the dedicated grch37 server
        if genome_build == "hg19":
            base_url = "https://grch37.rest.ensembl.org"
            logger.info(f"Using GRCh37 VEP server for genome build {genome_build}")
        else:
            base_url = "https://rest.ensembl.org"
            logger.info(f"Using GRCh38 VEP server for genome build {genome_build}")

        annotations: List[Dict[str, Any]] = []
        status: Dict[str, str] = {}
        n_variants = len(var_df)

        for i, (idx, row) in enumerate(var_df.iterrows()):
            variant_id = row["variant_id"]
            key = (genome_build, variant_id)

            # Check cache
            if use_cache and key in self._annotation_cache:
                logger.debug(f"Using cached annotation for {variant_id}")
                annotations.append(self._annotation_cache[key])
                status[variant_id] = "ok"
                continue

            chrom = row["chr"]
            pos = int(row["pos"])
            ref = str(row["ref"])
            alt = str(row["alt"])

            # CNVs and other non-standard alleles (<CN0>, <DEL>) have no VEP region
            if alt.startswith("<") or ref.startswith("<"):
                logger.debug(f"Skipping non-standard allele variant: {variant_id}")
                status[variant_id] = "non_standard_allele"
                continue

            # {chrom}:{start}-{end}:{strand}/{alt}; for SNPs start == end,
            # for indels end = start + len(ref) - 1
            end_pos = pos + len(ref) - 1
            url = (
                f"{base_url}/vep/human/region/{chrom}:{pos}-{end_pos}:1/{alt}"
                "?mane=1&canonical=1"
            )

            annotation, variant_status = self._fetch_vep(
                url, alt, variant_id, population, retry_attempts, retry_delay
            )
            status[variant_id] = variant_status
            if annotation is None:
                continue
            annotations.append(annotation)
            if use_cache:
                self._annotation_cache[key] = annotation

            # Rate limiting
            time.sleep(1.0 / 15)

            if (i + 1) % 100 == 0:
                logger.info(f"Annotated {i + 1}/{n_variants} variants")

        logger.info(
            f"Ensembl VEP annotation completed: {len(annotations)} variants annotated"
        )

        return annotations, status

    def _fetch_vep(
        self,
        url: str,
        alt: str,
        variant_id: str,
        population: Optional[str],
        retry_attempts: int,
        retry_delay: float,
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """GET one variant from VEP with retries.

        Returns the annotation (None when VEP gave none) and the status.
        """
        for attempt in range(retry_attempts):
            try:
                response = requests.get(
                    url, headers={"Content-Type": "application/json"}, timeout=10
                )

                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        return None, "unreadable"
                    if not data:
                        return None, "not_found"
                    return self._parse_vep_response(
                        data, alt, variant_id, population
                    ), "ok"

                if response.status_code == 429:
                    # Rate limit exceeded
                    time.sleep(retry_delay * (2**attempt))
                    continue

                logger.warning(
                    f"VEP API error for {variant_id}: {response.status_code}"
                )
                return None, f"http_{response.status_code}"

            except Exception as e:  # network error
                if attempt < retry_attempts - 1:
                    time.sleep(retry_delay * (2**attempt))
                else:
                    logger.error(f"VEP annotation failed for {variant_id}: {e}")
                    return None, "request_failed"

        return None, "http_429"

    def _parse_vep_response(
        self,
        vep_data: List[Dict[str, Any]],
        alt: str,
        variant_id: str,
        population: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Parse the Ensembl VEP reply for one variant.

        The transcript reported is the MANE Select, else the canonical, else
        the most severe in VEP's order. Frequencies are read for ``alt``; a
        ``population`` adds an ``af_<population>`` field.

        Args:
            vep_data: JSON list from the VEP API
            alt: Alternate allele the annotation is for
            variant_id: Variant identifier (chr:pos:ref:alt)
            population: Population key, or None

        Returns:
            Dictionary with annotation fields
        """
        annotation: Dict[str, Any] = {
            "variant_id": variant_id,
            "transcript_id": None,
            "gene_symbol": None,
            "gene_id": None,
            "consequence": None,
            "biotype": None,
            "gnomad_af": None,
            "af_source": None,
            "af_1kg": None,
            "clinvar_significance": None,
            "cadd_score": None,
            "sift_score": None,
            "sift_prediction": None,
            "polyphen_score": None,
            "polyphen_prediction": None,
        }

        if vep_data and isinstance(vep_data, list) and len(vep_data) > 0:
            variant_data = vep_data[0]

            # Works for all variants, including intergenic
            annotation["consequence"] = variant_data.get("most_severe_consequence")

            # Transcript consequences (absent for intergenic variants)
            transcript_consequences = variant_data.get("transcript_consequences", [])
            if transcript_consequences:
                tc = self._choose_transcript(
                    transcript_consequences, variant_data.get("most_severe_consequence")
                )
                annotation["transcript_id"] = tc.get("transcript_id")
                annotation["gene_symbol"] = tc.get("gene_symbol")
                annotation["gene_id"] = tc.get("gene_id")
                annotation["consequence"] = ",".join(tc.get("consequence_terms", []))
                annotation["biotype"] = tc.get("biotype")
                annotation["sift_score"] = tc.get("sift_score")
                annotation["sift_prediction"] = tc.get("sift_prediction")
                annotation["polyphen_score"] = tc.get("polyphen_score")
                annotation["polyphen_prediction"] = tc.get("polyphen_prediction")

            # Colocated variants (gnomAD, 1000 Genomes, ClinVar)
            for cv in variant_data.get("colocated_variants", []):
                freqs = cv.get("frequencies") or {}
                freq_data = freqs.get(alt)
                if not isinstance(freq_data, dict):
                    # Older bodies key by population instead of allele
                    freq_data = next(
                        (
                            f
                            for f in freqs.values()
                            if isinstance(f, dict) and "af" in f
                        ),
                        None,
                    )
                if freq_data:
                    # gnomAD genomes first, else gnomAD exomes; "af" is 1000 Genomes
                    for source in ("gnomadg", "gnomade"):
                        if freq_data.get(source) is not None:
                            annotation["gnomad_af"] = freq_data[source]
                            annotation["af_source"] = source
                            break
                    annotation["af_1kg"] = freq_data.get("af")
                    if population is not None:
                        annotation[f"af_{population}"] = freq_data.get(population)

                if cv.get("clin_sig"):
                    annotation["clinvar_significance"] = ",".join(cv["clin_sig"])

        return annotation

    def _choose_transcript(
        self, transcript_consequences: List[Dict[str, Any]], most_severe: Optional[str]
    ) -> Dict[str, Any]:
        """MANE Select, else canonical, else the most severe in VEP's order."""
        for flag in ("mane_select", "canonical"):
            for tc in transcript_consequences:
                if tc.get(flag):
                    return tc

        def rank(tc: Dict[str, Any]) -> Tuple[int, int]:
            terms = tc.get("consequence_terms", [])
            off_severe = int(bool(most_severe) and most_severe not in terms)
            return (
                IMPACT_ORDER.get(tc.get("impact", ""), len(IMPACT_ORDER)),
                off_severe,
            )

        return min(transcript_consequences, key=rank)

    # ===== Merging Methods =====

    def _merge_annotations(
        self,
        adata: anndata.AnnData,
        annotations_df: pd.DataFrame,
        status: Dict[str, str],
    ) -> None:
        """
        Merge annotations into adata.var.

        Args:
            adata: AnnData object (modified in place)
            annotations_df: Annotations DataFrame
            status: Lookup status per variant_id
        """
        adata.var["variant_id"] = (
            adata.var["CHROM"].astype(str).str.replace("chr", "", regex=False)
            + ":"
            + adata.var["POS"].astype(str)
            + ":"
            + adata.var["REF"].astype(str)
            + ":"
            + adata.var["ALT"].astype(str)
        )

        columns = sorted(
            (set(self.ANNOTATION_COLUMNS) | set(annotations_df.columns))
            - {"variant_id"}
        )
        by_id = annotations_df.set_index("variant_id")
        for col in columns:
            if col in by_id.columns:
                adata.var[col] = adata.var["variant_id"].map(by_id[col])
            else:
                adata.var[col] = None

        adata.var["annotation_status"] = (
            adata.var["variant_id"].map(status).fillna("not_found")
        )

        adata.var.drop(columns=["variant_id"], inplace=True)

        logger.debug(f"Merged {len(annotations_df)} annotations into adata.var")

    # ===== Statistics Methods =====

    def _compile_statistics(
        self,
        adata: anndata.AnnData,
        annotation_source: str,
        genome_build: str,
        population: Optional[str],
        status: Dict[str, str],
    ) -> Dict[str, Any]:
        """
        Compile annotation statistics.

        Args:
            adata: Annotated AnnData object
            annotation_source: Annotation source used
            genome_build: Genome build used
            population: Population key requested
            status: Lookup status per variant_id

        Returns:
            Statistics dictionary
        """
        total_variants = adata.n_vars

        # A variant is annotated when VEP gave it a consequence (intergenic
        # variants included)
        variants_annotated = (
            adata.var["consequence"].notna().sum()
            if "consequence" in adata.var.columns
            else 0
        )

        annotation_rate_pct = (
            (variants_annotated / total_variants * 100) if total_variants > 0 else 0
        )

        consequence_counts = {}
        if "consequence" in adata.var.columns:
            consequence_counts = (
                adata.var["consequence"]
                .dropna()
                .astype(str)
                .value_counts()
                .head(10)
                .to_dict()
            )

        biotype_counts = {}
        if "biotype" in adata.var.columns:
            biotype_counts = (
                adata.var["biotype"]
                .dropna()
                .astype(str)
                .value_counts()
                .head(10)
                .to_dict()
            )

        # ClinVar classes by the exact terms; a column without a term gives {}
        clinvar_class_counts: Dict[str, int] = {}
        if "clinvar_significance" in adata.var.columns:
            classes = adata.var["clinvar_significance"].map(classify_clinvar)
            clinvar_class_counts = classes.dropna().value_counts().to_dict()

        stats = {
            "analysis_type": "variant_annotation",
            "annotation_source": annotation_source,
            "genome_build": genome_build,
            "population": population,
            "n_variants": total_variants,
            "n_variants_annotated": int(variants_annotated),
            "n_variants_unannotated": int(total_variants - variants_annotated),
            "annotation_rate_pct": float(annotation_rate_pct),
            "status_counts": pd.Series(status).value_counts().to_dict(),
            "n_af_missing": int(adata.var["gnomad_af"].isna().sum())
            if "gnomad_af" in adata.var.columns
            else total_variants,
            "top_consequences": consequence_counts,
            "top_biotypes": biotype_counts,
            "clinvar_class_counts": clinvar_class_counts,
            "annotation_columns_added": [
                c for c in self.ANNOTATION_COLUMNS if c in adata.var.columns
            ],
        }

        return stats

    # ===== IR Creation Methods =====

    def _create_annotation_ir(
        self,
        annotation_source: str,
        genome_build: str,
        population: Optional[str],
    ) -> AnalysisStep:
        """
        Create the IR for variant annotation.

        Args:
            annotation_source: Annotation source
            genome_build: Genome build (hg38 or hg19)
            population: Population key or None

        Returns:
            AnalysisStep whose code calls this service
        """
        code_template = (
            "# Annotate variants with Ensembl VEP through Lobster's service\n"
            "from lobster.services.analysis.variant_annotation_service import VariantAnnotationService\n\n"
            "adata, annotation_stats, _ = VariantAnnotationService().annotate_variants(\n"
            f"    adata, annotation_source={annotation_source!r}, genome_build={genome_build!r},\n"
            f"    population={population!r}, use_cache=False,\n"
            ")\n"
            "print(f\"Annotated {annotation_stats['n_variants_annotated']} of "
            '{annotation_stats["n_variants"]} variants")'
        )

        parameter_schema = {
            "annotation_source": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value="ensembl_vep",
                required=False,
                validation_rule="annotation_source == 'ensembl_vep'",
                description="Annotation source (ensembl_vep)",
            ),
            "genome_build": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=genome_build,
                required=True,
                validation_rule="genome_build in ['hg38', 'hg19']",
                description="Reference genome build",
            ),
        }
        if population:
            parameter_schema["population"] = ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value=population,
                required=False,
                validation_rule="population in POPULATIONS",
                description="Population key for the af_<population> column",
            )

        return AnalysisStep(
            operation="genomics.annotation.annotate_variants",
            tool_name="VariantAnnotationService.annotate_variants",
            description="Annotate variants with genes, consequences, frequencies and scores (Ensembl VEP)",
            library="lobster",
            code_template=code_template,
            imports=[
                "from lobster.services.analysis.variant_annotation_service import VariantAnnotationService"
            ],
            parameters={
                "annotation_source": annotation_source,
                "genome_build": genome_build,
                "population": population,
            },
            parameter_schema=parameter_schema,
            input_entities=["adata"],
            output_entities=["adata"],
            execution_context={
                "annotation_type": "functional_genomics",
                "annotation_source": annotation_source,
                "genome_build": genome_build,
            },
            validates_on_export=True,
            requires_validation=False,
        )

    def _create_normalize_ir(self) -> AnalysisStep:
        """Create AnalysisStep IR for variant normalization."""
        return AnalysisStep(
            operation="genomics.annotation.normalize_variants",
            tool_name="VariantAnnotationService.normalize_variants",
            description="Normalize variant representations (trim padding bases)",
            library="lobster",
            code_template=(
                "# Variant normalization through Lobster's service\n"
                "from lobster.services.analysis.variant_annotation_service import VariantAnnotationService\n\n"
                "adata, normalization_stats, _ = VariantAnnotationService().normalize_variants(adata)\n"
            ),
            imports=[
                "from lobster.services.analysis.variant_annotation_service import VariantAnnotationService"
            ],
            parameters={},
            parameter_schema={},
            input_entities=["adata"],
            output_entities=["adata"],
        )

    def _create_prioritize_ir(self) -> AnalysisStep:
        """Create AnalysisStep IR for variant prioritization."""
        return AnalysisStep(
            operation="genomics.annotation.prioritize_variants",
            tool_name="VariantAnnotationService.prioritize_variants",
            description="Prioritize variants by composite score (consequence + rarity + pathogenicity)",
            library="lobster",
            code_template=(
                "# Variant prioritization through Lobster's service\n"
                "from lobster.services.analysis.variant_annotation_service import VariantAnnotationService\n\n"
                "adata, prioritization_stats, _ = VariantAnnotationService().prioritize_variants(adata)\n"
            ),
            imports=[
                "from lobster.services.analysis.variant_annotation_service import VariantAnnotationService"
            ],
            parameters={},
            parameter_schema={},
            input_entities=["adata"],
            output_entities=["adata"],
        )
