# Specialist Agents — What Each One Does (Lobster AI 1.3)

Lobster routes a request to the installed specialist agents; `lobster agents list`
shows which are installed. The official set is 19 specialist agents in ten
packages, plus the supervisor in core `lobster-ai`. Retired in 1.3.8; old names
still resolve: `feature_selection_expert` (now `machine_learning_expert`),
`clinical_dev_expert` and `pharmacogenomics_expert` (now `drug_discovery_expert`).
Name the modality, column and contrast in the request: the supervisor passes them
to the expert in the handoff's task description. Each entry lists the main
capabilities and where they stop, not every tool; ask rather than assume.
Refusals use the shared `Tool error (refused)` reply
([failure handling](code-cost-failure.md)).

Tools that read, write or delete files or run commands, which matter for the
user's permission:

- `data_expert_agent`: `list_files`, `read_file`, `glob_files`, `grep_files`,
  `write_file` (overwrites an existing file) and `shell_execute` (runs a shell
  command with the workspace as its working directory). The code-tool switch
  does not turn these off.
- `research_agent` and `metadata_assistant`: `write_to_workspace` (writes JSON or
  CSV files into the workspace).
- Supervisor: `delete_from_workspace`.
- `execute_custom_code`, on the agents where it is on
  ([code access](code-cost-failure.md)).

## Transcriptomics (`lobster-transcriptomics`)

**transcriptomics_expert** (parent of `annotation_expert` and `de_analysis_expert`)

- QC, filtering, normalization, variable features, PCA, neighbors/UMAP, Leiden
  clustering, subclustering, markers, batch integration, trajectory, and doublet
  detection when Scrublet is installed.
- Normalization keeps the filtered counts in `layers['counts']`. A `.raw` slot
  alone does not prove count units.
- Full clustering starts from raw counts and refuses logged or normalized `X`.
  For prepared data, reuse the representation (`use_rep='X_pca'`) instead of
  normalizing again. Use the exact names and applied dimensions the reply reports.
- Leiden only: `louvain` and unknown algorithms refuse. Older cluster columns
  can still carry legacy names.
- `sctransform_like` is Scanpy Pearson residuals, not full SCTransform
  regression; `target_sum` does not apply. The default method stays log1p.
- Salmon `quant.sf` and kallisto abundance tables import as gene-level estimated
  counts, summed through a required headered transcript-to-gene table (`tx2gene`)
  from the index annotation; not TPM. Fractions stay unrounded, so the
  integer-only DESeq2 path refuses them.
- Gene identifier conversion makes a new `<input>_converted` modality and keeps
  the original. One-to-one renames keep values; duplicate targets are summed only
  for validated count data. Use the name in `**New modality created**: '...'`.
- Bulk route: `import_bulk_counts` (Salmon, kallisto, featureCounts, CSV/TSV)
  → `merge_sample_metadata` → `assess_bulk_sample_quality` →
  `filter_bulk_genes` → `prepare_bulk_for_de` (checks DE readiness) → DE.
  Optional: `normalize_bulk_counts` (for display; run DE on the counts) and
  `detect_batch_effects`.

**de_analysis_expert**

- Pseudobulk uses `layers['counts']` when present, otherwise validated
  whole-number `X`. An invalid counts layer refuses instead of falling back.
- Simple, formula-based and direct bulk DE; design preparation and formula
  suggestions; result filtering and export; GSEA/ORA on recorded results;
  comparison of DE runs.
- Follow-ups on prepared data can go to this agent directly. New or unprepared
  data and count or QC repair go to the transcriptomics parent.
- An `|LFC|` cut is a post-hoc filter on the stored (shrunk or unshrunk) fold
  changes, not a threshold test.
- ORA tests one pooled up/down gene list against the existing background, for
  an explicit organism (human or mouse).

**annotation_expert**

- Marker-reference annotation, gene-set scores, manual cluster labels, label
  collapsing, debris marking, review, tissue templates, mapping import/export,
  and optional semantic Cell Ontology matching (vector-search backend).
- It takes the cluster column from the parent's handoff. `Unassigned` means no
  reference marker set was enriched, not a confident cell type.

## Proteomics (`lobster-proteomics`)

**proteomics_expert** (parent of the three agents below)

- Import MaxQuant, DIA-NN, Spectronaut, generic matrices, PTM sites and affinity
  data (Olink NPX, SomaScan, Luminex); QC, LOD checks, filtering, normalization,
  batch/plate/bridge correction, imputation (knn, min_prob, mnar, mixed) and
  peptide-to-protein summarization.
- CV is computed on linear abundance; log2 input is back-transformed. State the
  intensity scale when it is unknown.

**proteomics_de_analysis_expert**

- Differential proteins need both the adjusted p-value cut and the fold-change
  cut. The FDR applies to the p-value cut only, not to the combined claim. There
  is no TREAT method.
- Time course, correlation, differential PTM, kinase enrichment (KSEA), STRING
  networks (needs the `network-analysis` extra) and Enrichr pathway enrichment.
  When some libraries fail, the reply names them and covers only the others.

**biomarker_discovery_expert**

- Co-expression modules (WGCNA-style), trait correlation, hub proteins,
  per-protein Cox and Kaplan-Meier screens, panel selection and evaluation.
- Evaluation repeats selection inside each outer training fold and reports the
  fold mean ± SD and a bootstrap 95% CI of the pooled out-of-fold AUC. The locked
  panel's score is optimistic, not held-out validation.
- One Cox or log-rank test per protein with FDR on proteomics data belongs here.
  Kaplan-Meier of a defined group, risk groups or a multivariable risk model
  belong to `survival_analysis_expert`.

**peptide_expert** (reachable directly and through the parent)

- Sequence import, properties (MW, pI, charge, GRAVY), heuristic activity
  ranking, enzymatic digestion, filtering, variants, DBAASP annotation, report.
- Activity is a heuristic ranking, not validated antimicrobial, CPP or toxicity
  prediction.

## Metabolomics (`lobster-metabolomics`)

**metabolomics_expert**

- Import of feature tables (CSV/TSV/TXT/Excel/H5AD; `platform="auto"` reads the
  header), QC, filtering, missing values, normalization, batch correction
  (combat, median_centering, qc_rlsc), statistics, multivariate analysis (PCA,
  PLS-DA, OPLS-DA) and annotation. No pathway enrichment.
- Statistics compare every group with `reference_group`. `data_scale="log"`
  (default) refuses raw-looking data.
- Annotation is accurate-mass matching and keeps every candidate; an accurate
  mass alone is not an identification. Lipid classes come only from annotation
  evidence.

## Genomics (`lobster-genomics`)

**genomics_expert** (parent of `variant_analysis_expert`)

- VCF or PLINK loading (PLINK needs `bed-reader`), QC (call rate, MAF, HWE),
  sample and variant filters, LD pruning, GRM kinship, GWAS (linear or
  logistic), PCA, distance-based clumping.
- PCA refuses uncalled genotypes: pass a fully called modality or choose a
  filtering step explicitly.

**variant_analysis_expert**

- Allele normalization, consequence prediction with Ensembl VEP (the only
  source; the genome build comes from the file), research prioritization, rsID
  lookup and Ensembl sequences.
- Prioritization is research ranking, not a diagnosis or an ACMG class.

## Machine Learning (`lobster-ml`)

**machine_learning_expert** (parent of `survival_analysis_expert`; includes
feature selection)

- Feature preparation, splits (`*_train`, `*_test`, `*_validation`), export
  (numpy, csv, pytorch, tensorflow), scVI embeddings (`lobster-ml[ml]`),
  stratified cross-validation of a classifier, variance filter, stability
  selection (default `random_forest`; `method="xgboost"` needs
  `lobster-ml[xgboost]`), LASSO selection and INDRA
  pathway enrichment of selected features.
- Split before any label-based step. With a split, selection fits on the
  training rows only.

**survival_analysis_expert** (reachable directly)

- Survival data checks, Cox models (unpenalized, or penalized Coxnet), risk
  thresholds (apparent metrics are labelled), Kaplan-Meier with a log-rank test
  for two or more groups and median survival with a 95% CI.
- Cox, threshold and Kaplan-Meier need at least 20 events. Hazard ratios are
  point estimates without interval, p-value or proportional-hazards test.

## Drug Discovery (`lobster-drug-discovery`)

**drug_discovery_expert** (parent of `cheminformatics_expert`; clinical and
protein tools run on the parent)

- Targets: Open Targets associations by Ensembl gene ID (ENSG). Resolve a symbol
  with `resolve_biomedical_identifier`; only a unique exact match in a complete
  search resolves, otherwise choose a candidate. Target scores and rankings
  name their unmeasured components.
- Compounds: ChEMBL search and bioactivity (original units and relations),
  PubChem properties. Potency comparisons use exact molar values converted to
  nM; censored bounds and other units are counted, not ranked. Curation
  statistics cover the returned page only.
- Indications, mechanisms and phases come from Open Targets; trial records come
  from the ClinicalTrials.gov registry. A registry study is not an indication or
  an assay endpoint.
- Synergy: Bliss or HSA on a single point; a combination matrix needs both
  measured monotherapy arms.
- Safety and tractability are count- and bucket-based heuristics, not clinical
  evidence. Mutation lists are summarized as supplied, with no population
  frequency. Protein language model tools need `lobster-drug-discovery[plm]`.

**cheminformatics_expert**

- RDKit descriptors, Lipinski check, Morgan fingerprint similarity, heuristic
  ADMET, CAS to SMILES, PubChem similarity (PubChem's own fingerprint) and
  molecule comparison. RDKit tools need `lobster-drug-discovery[chemistry]`.
- 3D preparation writes a conformer side file with provenance; it does not
  create a modality.
- Binding-site identification takes `modality_name` and uses the CA centre or the
  first non-buffer ligand residue: a geometric centre, not a detected pocket.

## Research, Data and Metadata (`lobster-research`, `lobster-metadata`)

**research_agent**

- Literature search and dataset discovery in the registered repositories: GEO,
  SRA, PRIDE and MassIVE. An omics type is not a repository name; an unknown
  repository refuses with the valid list. It prepares downloads; it does not
  download or load data. Cached dataset validation re-runs the current checks.

**data_expert_agent**

- Queued downloads, file loading through adapters, inspection, saving, removal
  and concatenation. No independent online search. `load_modality` takes
  `transpose=True` or `False` when the gene axis of a text matrix is unclear.
- Concatenation reports kept, union and dropped features and warns when more
  than half are dropped. The result is session-only until `save_modality`.
- FASTQ runs with more than two files are not paired by `_1`/`_2` names alone.
  10x loading needs `lobster-transcriptomics`.

**metadata_assistant**

- Sample ID mapping, metadata reading, standardization and validation, queue
  filtering, publication enrichment, and disease and tissue term lookup.
- Disease output names the matcher, its configured list and the MONDO ID where
  present; it is not a general ontology resolver. Embedding matching needs
  `lobster-metadata[vector-search]`.
- A disease label taken from a publication abstract applies to all samples;
  per-sample case/control status is not checked.

## Visualization (`lobster-visualization`, `lobster-structural-viz`)

**visualization_expert_agent**

- Readiness check; embeddings with `basis` (`X_umap`, `X_tsne`, `X_pca`); QC
  panels (`metrics`, after `assess_data_quality`); violin, feature, dot, heatmap,
  elbow and cluster-composition plots; figure history;
  `report_visualization_complete(figure_ref=...)`.
- Gene plots read `.raw` when present, else `X` (`use_raw=None`); the reply names
  the matrix it used. See [figures](figures.md) for saving and editing.

**protein_structure_visualization_expert**

- Fetch PDB or mmCIF structures, link genes to RCSB structures, PyMOL scripts,
  geometry, contacts and secondary structure, and CA RMSD by position.
- `visualize_with_pymol` runs PyMOL by default and refuses if PyMOL is not
  installed; ask for `execute=False` to get only the script. Secondary
  structure needs `mkdssp`. `color_by="plddt"` colours a
  predicted model by confidence.
