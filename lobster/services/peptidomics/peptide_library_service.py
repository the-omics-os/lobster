"""
Peptide library operations: import, filtering, variant generation and
known-activity annotation.

Stateless service returning 3-tuples (AnnData, Dict, AnalysisStep). Each IR
replays the same service call (or, for database lookups, the recorded result)
on a notebook's ``adata``, so an exported notebook reproduces the library.
"""

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import anndata as ad
import pandas as pd

from lobster.core.provenance.analysis_ir import AnalysisStep

logger = logging.getLogger(__name__)

# The 20 standard proteinogenic amino acids.
STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

_SEQUENCE_COLUMNS = ("sequence", "seq", "peptide", "peptide_sequence")
_NAME_COLUMNS = ("name", "id", "accession", "peptide_id")
_SERVICE_IMPORT = (
    "from lobster.services.peptidomics.peptide_library_service import (\n"
    "    PeptideLibraryService,\n"
    ")\n\n"
)


def _service_call_ir(
    operation: str,
    tool_name: str,
    description: str,
    call: str,
    parameters: Dict[str, Any],
    output_entities: Optional[List[str]] = None,
    input_entities: Optional[List[str]] = None,
    execution_context: Optional[Dict[str, Any]] = None,
) -> AnalysisStep:
    """IR whose template calls a PeptideLibraryService method with ``parameters``."""
    args = "".join(f"    {name}={{{{ {name} | repr }}}},\n" for name in parameters)
    return AnalysisStep(
        operation=operation,
        tool_name=tool_name,
        description=description,
        library="lobster",
        code_template=_SERVICE_IMPORT + call.replace("{args}", args),
        imports=[],
        parameters=dict(parameters),
        parameter_schema={},
        input_entities=input_entities if input_entities is not None else ["adata"],
        output_entities=output_entities or ["adata"],
        execution_context=execution_context or {},
    )


class PeptideLibraryService:
    """Build, filter and annotate peptide libraries stored as AnnData (peptides in obs)."""

    # ------------------------------------------------------------------
    # Import
    # ------------------------------------------------------------------

    @staticmethod
    def detect_format(path: Path, content: str) -> str:
        """Resolve ``"auto"`` to fasta, tsv or csv from extension and first line."""
        ext = path.suffix.lower()
        if ext in (".fa", ".fasta", ".faa"):
            return "fasta"
        if ext == ".tsv" or "\t" in content.split("\n")[0]:
            return "tsv"
        return "csv"

    def import_sequences(
        self, file_path: str, format: str = "auto"
    ) -> Tuple[ad.AnnData, Dict[str, Any], AnalysisStep]:
        """Load peptides from FASTA/CSV/TSV, keeping valid sequences of length 2-100.

        Raises:
            FileNotFoundError: If ``file_path`` does not exist.
            ValueError: If the file holds no sequences, or a table has several
                columns and none named for sequences.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        content = path.read_text()
        resolved_format = (
            self.detect_format(path, content) if format == "auto" else format
        )

        sequences: List[str] = []
        names: List[str] = []
        headers: List[str] = []
        fasta_names = ""
        if resolved_format == "fasta":
            current_header = ""
            current_seq: List[str] = []
            for line in content.strip().split("\n"):
                if line.startswith(">"):
                    if current_seq:
                        sequences.append("".join(current_seq))
                        headers.append(current_header)
                    current_header = line[1:].strip()
                    current_seq = []
                else:
                    current_seq.append(line.strip())
            if current_seq:
                sequences.append("".join(current_seq))
                headers.append(current_header)
            # The first word is the FASTA id; when ids repeat, the whole header
            # tells the entries apart.
            ids = [h.split()[0] if h else f"pep_{i}" for i, h in enumerate(headers)]
            if len(set(ids)) == len(ids):
                names, fasta_names = ids, "first word of each FASTA header"
            else:
                names = [h or f"pep_{i}" for i, h in enumerate(headers)]
                fasta_names = "full FASTA headers (first words repeat)"
        else:
            sep = "\t" if resolved_format == "tsv" else ","
            df = pd.read_csv(path, sep=sep)
            named = next(
                (c for c in df.columns if c.lower() in _SEQUENCE_COLUMNS), None
            )
            if named is None and len(df.columns) > 1:
                # Reading the first column would turn ids such as Q5TF21 into QTF.
                raise ValueError(
                    f"no sequence column among {list(df.columns)}; name the "
                    f"column one of {list(_SEQUENCE_COLUMNS)}, or give a file "
                    "with one column of sequences"
                )
            seq_col = named if named is not None else df.columns[0]
            sequences = df[seq_col].astype(str).tolist()
            name_col = next((c for c in df.columns if c.lower() in _NAME_COLUMNS), None)
            names = (
                df[name_col].astype(str).tolist()
                if name_col
                else [f"pep_{i}" for i in range(len(sequences))]
            )

        if not sequences:
            raise ValueError("No sequences found in file")

        valid_seqs: List[str] = []
        valid_names: List[str] = []
        valid_headers: List[str] = []
        invalid_count = 0
        for i, (name, seq) in enumerate(zip(names, sequences)):
            clean = "".join(c for c in seq.upper() if c.isalpha())
            if (
                clean
                and all(aa in STANDARD_AA for aa in clean)
                and 2 <= len(clean) <= 100
            ):
                valid_seqs.append(clean)
                valid_names.append(name)
                if headers:
                    valid_headers.append(headers[i])
            else:
                invalid_count += 1

        obs = pd.DataFrame(
            {
                "sequence": valid_seqs,
                "length": [len(s) for s in valid_seqs],
                "source_file": str(path.name),
            },
            index=valid_names,
        )
        if headers:
            obs["header"] = valid_headers
        adata = ad.AnnData(obs=obs)

        stats = {
            "format": resolved_format,
            "n_sequences": len(valid_seqs),
            "n_invalid": invalid_count,
            "mean_length": float(obs["length"].mean()) if len(obs) else 0.0,
        }
        if fasta_names:
            stats["names"] = fasta_names
            # Identical headers stay duplicate labels; later tools resolve them by position.
            stats["repeated_headers"] = sorted(
                {n for n in valid_names if valid_names.count(n) > 1}
            )
        ir = _service_call_ir(
            operation="peptidomics.import_sequences",
            tool_name="import_peptide_sequences",
            description=f"Import {len(valid_seqs)} peptide sequences from {path.name}",
            call=(
                "adata, import_stats, _ = PeptideLibraryService().import_sequences(\n"
                "{args})"
            ),
            parameters={"file_path": str(path), "format": resolved_format},
            input_entities=[],
        )
        return adata, stats, ir

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def filter_peptides(
        self,
        adata: ad.AnnData,
        min_length: int = 0,
        max_length: int = 100,
        min_charge: float = -100,
        max_charge: float = 100,
        min_hydrophobicity: float = -10,
        max_hydrophobicity: float = 10,
        min_activity_score: float = 0.0,
        activity_column: str = "",
    ) -> Tuple[ad.AnnData, Dict[str, Any], AnalysisStep]:
        """Keep peptides inside the length, charge, GRAVY and activity bounds.

        A bound at its default (or wider) applies only when its column is
        present in ``adata.obs``.

        Raises:
            ValueError: When a bound narrower than its default has no column to
                apply to (length/sequence, ``peptide_charge``, ``peptide_gravy``,
                or ``activity_column``), so a requested filter never passes
                silently.
        """
        obs = adata.obs
        mask = pd.Series(True, index=obs.index)
        missing = []

        if "length" in obs.columns or "peptide_length" in obs.columns:
            len_col = "peptide_length" if "peptide_length" in obs.columns else "length"
            lengths = obs[len_col].astype(float)
            mask = mask & (lengths >= min_length) & (lengths <= max_length)
        elif "sequence" in obs.columns:
            lengths = obs["sequence"].str.len()
            mask = mask & (lengths >= min_length) & (lengths <= max_length)
        elif min_length > 0 or max_length < 100:
            missing.append("length (or sequence) for min_length/max_length")

        if "peptide_charge" in obs.columns:
            charges = obs["peptide_charge"].astype(float)
            mask = mask & (charges >= min_charge) & (charges <= max_charge)
        elif min_charge > -100 or max_charge < 100:
            missing.append("peptide_charge for min_charge/max_charge")

        if "peptide_gravy" in obs.columns:
            gravy = obs["peptide_gravy"].astype(float)
            mask = mask & (gravy >= min_hydrophobicity) & (gravy <= max_hydrophobicity)
        elif min_hydrophobicity > -10 or max_hydrophobicity < 10:
            missing.append("peptide_gravy for min_hydrophobicity/max_hydrophobicity")

        if activity_column and activity_column in obs.columns:
            scores = obs[activity_column].astype(float)
            mask = mask & (scores >= min_activity_score)
        elif activity_column:
            missing.append(f"{activity_column} for activity_column")
        elif min_activity_score > 0.0:
            missing.append("an activity_column for min_activity_score")

        if missing:
            raise ValueError(
                "no column to apply the requested bound(s): missing "
                + "; ".join(missing)
            )

        adata_filtered = adata[mask.values].copy()
        params = {
            "min_length": min_length,
            "max_length": max_length,
            "min_charge": min_charge,
            "max_charge": max_charge,
            "min_hydrophobicity": min_hydrophobicity,
            "max_hydrophobicity": max_hydrophobicity,
            "min_activity_score": min_activity_score,
            "activity_column": activity_column,
        }
        stats = {
            "n_before": int(adata.n_obs),
            "n_after": int(adata_filtered.n_obs),
            "n_removed": int(adata.n_obs - adata_filtered.n_obs),
        }
        ir = _service_call_ir(
            operation="peptidomics.filter_peptides",
            tool_name="filter_peptides",
            description=(
                f"Filter peptides by property bounds: "
                f"{stats['n_before']} -> {stats['n_after']}"
            ),
            call=(
                "adata, filter_stats, _ = PeptideLibraryService().filter_peptides(\n"
                "    adata,\n"
                "{args})"
            ),
            parameters=params,
        )
        return adata_filtered, stats, ir

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    def render_report(
        self, adata: ad.AnnData, modality_name: str
    ) -> Tuple[str, AnalysisStep]:
        """Markdown summary of a peptide library: property statistics, activity
        label counts and the first 20 peptides."""
        obs = adata.obs
        lines = [
            f"# Peptide Analysis Report: {modality_name}",
            f"\n**Peptides**: {adata.n_obs}",
            f"**Columns**: {', '.join(obs.columns[:20])}",
            "",
        ]

        prop_cols = [c for c in obs.columns if c.startswith("peptide_")]
        if prop_cols:
            lines.append("## Property Summary\n")
            lines.append("| Property | Mean | Std | Min | Max |")
            lines.append("|----------|------|-----|-----|-----|")
            for col in prop_cols:
                vals = pd.to_numeric(obs[col], errors="coerce").dropna()
                if len(vals) > 0:
                    lines.append(
                        f"| {col.replace('peptide_', '')} | "
                        f"{vals.mean():.3f} | {vals.std():.3f} | "
                        f"{vals.min():.3f} | {vals.max():.3f} |"
                    )
            lines.append("")

        act_cols = [c for c in obs.columns if "_score" in c or "_label" in c]
        if act_cols:
            lines.append("## Activity Predictions\n")
            for col in act_cols:
                if "_label" in col:
                    lines.append(f"**{col}**: {obs[col].value_counts().to_dict()}")
            lines.append("")

        if "sequence" in obs.columns:
            lines.append("## Top Peptides (first 20)\n")
            show_cols = ["sequence", "length"] + prop_cols[:3] + act_cols[:2]
            show_cols = [c for c in show_cols if c in obs.columns]
            lines.append("| " + " | ".join(show_cols) + " |")
            lines.append("| " + " | ".join(["---"] * len(show_cols)) + " |")
            for idx in range(min(20, adata.n_obs)):
                row_vals = []
                for col in show_cols:
                    val = obs[col].iloc[idx]
                    row_vals.append(
                        f"{val:.3f}" if isinstance(val, float) else str(val)[:30]
                    )
                lines.append("| " + " | ".join(row_vals) + " |")

        ir = _service_call_ir(
            operation="peptidomics.render_report",
            tool_name="export_peptide_report",
            description=f"Markdown report for {adata.n_obs} peptides",
            call=(
                "report, _ = PeptideLibraryService().render_report(\n"
                "    adata,\n"
                "{args})\n"
                "print(report)"
            ),
            parameters={"modality_name": modality_name},
            output_entities=["report"],
        )
        return "\n".join(lines), ir

    def export_report_csv(
        self, adata: ad.AnnData, path: Path
    ) -> Tuple[Dict[str, Any], AnalysisStep]:
        """Write the peptide table (``adata.obs``) to ``path`` as CSV."""
        adata.obs.to_csv(path)
        ir = _service_call_ir(
            operation="peptidomics.export_report_csv",
            tool_name="export_peptide_report",
            description=f"Peptide table ({adata.n_obs} rows) written to {Path(path).name}",
            call=(
                "PeptideLibraryService().export_report_csv(\n"
                "    adata,\n"
                "{args})"
            ),
            parameters={"path": str(path)},
            output_entities=[],
        )
        return {"rows": int(adata.n_obs), "path": str(path)}, ir

    # ------------------------------------------------------------------
    # Variant generation
    # ------------------------------------------------------------------

    @staticmethod
    def _library_fingerprint(adata: ad.AnnData) -> str:
        """Identity of the ordered biological input, including duplicate labels.

        Variants consume labels and sequences, not expression matrices or other
        annotations. This guard deliberately does not implement dataset routing.
        """
        record = {
            "obs_names": adata.obs_names.tolist(),
            "sequences": adata.obs["sequence"].tolist(),
        }
        return hashlib.sha256(
            json.dumps(record, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _replay_variants(
        self,
        adata: ad.AnnData,
        variant_type: str,
        parent_name: str,
        parent_sequence: str,
        parent_position: int,
        input_library_fingerprint: str,
        random_seed: Optional[int] = None,
    ) -> Tuple[ad.AnnData, Dict[str, Any], AnalysisStep]:
        """Rebuild the recorded parent only after verifying the current input.

        A notebook has one current ``adata``; it cannot resolve an earlier named
        library after a branch. Fail before creating variants rather than route
        to a different peptide, even if the recorded parent survived filtering.
        """
        if (
            "sequence" not in adata.obs.columns
            or self._library_fingerprint(adata) != input_library_fingerprint
            or not 0 <= parent_position < adata.n_obs
            or adata.obs_names[parent_position] != parent_name
            or adata.obs["sequence"].iloc[parent_position] != parent_sequence
        ):
            raise ValueError(
                "Peptide variant replay input mismatch: current notebook library "
                "is not the recorded input/positional parent. Variants on a "
                "non-current library cannot be replayed without dataset bindings."
            )

        # Generate from the verified record, never a label-based .loc lookup or
        # a newly selected row. Preserve the original position in replay stats/IR.
        return self._variants_from_parent(
            parent_sequence,
            parent_name,
            parent_position,
            input_library_fingerprint,
            variant_type,
            random_seed,
        )

    def generate_variants(
        self,
        adata: ad.AnnData,
        variant_type: str = "alanine_scan",
        target_peptide: str = "",
        random_seed: Optional[int] = None,
    ) -> Tuple[ad.AnnData, Dict[str, Any], AnalysisStep]:
        """Generate alanine-scan, point-mutation or scrambled variants of one peptide.

        ``random_seed`` only affects ``"scrambled"``. When it is None a seed is
        drawn and recorded in the IR, so the scrambled set can be regenerated.

        An empty target selects row zero by position. Explicit labels must exist
        exactly once; missing or duplicate labels are never first-row fallbacks.
        Replay requires the same ordered library and recorded positional parent;
        returning to an earlier library after a notebook branch fails closed.

        Raises:
            ValueError: For an unknown variant type, a missing ``sequence``
                column, empty library, ambiguous/missing target, or no variants.
        """
        if "sequence" not in adata.obs.columns:
            raise ValueError("No 'sequence' column in modality")
        if adata.n_obs == 0:
            raise ValueError("Cannot generate variants from an empty peptide library")

        if target_peptide:
            positions = [
                i for i, name in enumerate(adata.obs_names) if name == target_peptide
            ]
            if not positions:
                raise ValueError(f"Target peptide '{target_peptide}' not found")
            if len(positions) != 1:
                raise ValueError(
                    f"Ambiguous target peptide '{target_peptide}': "
                    f"{len(positions)} rows have that label"
                )
            parent_position = positions[0]
        else:
            parent_position = 0
        seq = adata.obs["sequence"].iloc[parent_position]
        parent_name = adata.obs_names[parent_position]
        return self._variants_from_parent(
            seq,
            parent_name,
            parent_position,
            self._library_fingerprint(adata),
            variant_type,
            random_seed,
        )

    def _variants_from_parent(
        self,
        seq: str,
        parent_name: str,
        parent_position: int,
        input_library_fingerprint: str,
        variant_type: str,
        random_seed: Optional[int],
    ) -> Tuple[ad.AnnData, Dict[str, Any], AnalysisStep]:
        """Shared calculation from the runtime-resolved or replay-verified parent."""
        variants: List[Dict[str, Any]] = []
        if variant_type == "alanine_scan":
            for i, aa in enumerate(seq):
                if aa != "A":
                    variants.append(
                        {
                            "sequence": seq[:i] + "A" + seq[i + 1 :],
                            "variant_type": "alanine_scan",
                            "mutation": f"{aa}{i + 1}A",
                            "position": i + 1,
                            "parent": parent_name,
                        }
                    )
        elif variant_type == "point_mutations":
            for i, aa in enumerate(seq):
                for new_aa in sorted(STANDARD_AA):
                    if new_aa != aa:
                        variants.append(
                            {
                                "sequence": seq[:i] + new_aa + seq[i + 1 :],
                                "variant_type": "point_mutation",
                                "mutation": f"{aa}{i + 1}{new_aa}",
                                "position": i + 1,
                                "parent": parent_name,
                            }
                        )
        elif variant_type == "scrambled":
            if random_seed is None:
                random_seed = random.SystemRandom().randrange(2**32)
            rng = random.Random(random_seed)  # nosec B311 - not security relevant
            for j in range(10):
                shuffled = list(seq)
                rng.shuffle(shuffled)
                variants.append(
                    {
                        "sequence": "".join(shuffled),
                        "variant_type": "scrambled",
                        "mutation": f"scramble_{j + 1}",
                        "position": 0,
                        "parent": parent_name,
                    }
                )
        else:
            raise ValueError(
                f"Unknown variant_type '{variant_type}'. "
                "Use: alanine_scan, point_mutations, scrambled"
            )

        if not variants:
            raise ValueError("No variants generated")

        var_df = pd.DataFrame(variants)
        var_df["length"] = var_df["sequence"].str.len()
        var_df.index = [f"var_{i}" for i in range(len(var_df))]
        adata_out = ad.AnnData(obs=var_df)

        stats = {
            "variant_type": variant_type,
            "parent": str(parent_name),
            "parent_sequence": str(seq),
            "parent_position": parent_position,
            "n_variants": len(variants),
            "random_seed": random_seed,
        }
        params: Dict[str, Any] = {
            "variant_type": variant_type,
            "parent_name": str(parent_name),
            "parent_sequence": str(seq),
            "parent_position": parent_position,
            "input_library_fingerprint": input_library_fingerprint,
        }
        if variant_type == "scrambled":
            params["random_seed"] = random_seed
        ir = _service_call_ir(
            operation="peptidomics.generate_variants",
            tool_name="generate_peptide_variants",
            description=f"{variant_type}: {len(variants)} variants of {parent_name}",
            call=(
                "adata, variant_stats, _ = PeptideLibraryService()._replay_variants(\n"
                "    adata,\n"
                "{args})"
            ),
            parameters=params,
            execution_context={
                "replay_policy": "current_library_only",
                "input_identity": "ordered_labels_and_sequences_sha256",
            },
        )
        return adata_out, stats, ir

    # ------------------------------------------------------------------
    # Known-activity annotation
    # ------------------------------------------------------------------

    def annotate_known_activity(
        self,
        adata: ad.AnnData,
        providers: Iterable[Callable[[], Any]],
        database: str,
    ) -> Tuple[ad.AnnData, Dict[str, Any], AnalysisStep]:
        """Look each sequence up in peptide databases and record known activities.

        Live database results can change over time, so the IR does not repeat
        the lookups: it records the sequence -> activities hits and re-applies
        them, which reproduces this exact annotation offline.
        """
        if "sequence" not in adata.obs.columns:
            raise ValueError("No 'sequence' column found in modality")

        provider_classes = list(providers)
        sequences = adata.obs["sequence"].astype(str).tolist()
        # One lookup per distinct sequence: duplicate peptides get the same
        # outcome (also when a provider fails), so the sequence-keyed record
        # in the IR reproduces every row.
        label_by_sequence: Dict[str, str] = {}
        n_lookups = n_failed = 0
        for seq in dict.fromkeys(sequences):
            found_activities: List[str] = []
            for provider_cls in provider_classes:
                n_lookups += 1
                try:
                    provider = provider_cls()
                    for r in provider.search_sequences(seq[:20], max_results=3):
                        if r.sequence == seq and r.activities:
                            found_activities.extend(r.activities)
                except Exception as e:  # one failed lookup must not end the batch; counted below
                    n_failed += 1
                    logger.warning(f"Annotation lookup failed: {e}")
            label_by_sequence[seq] = (
                ", ".join(sorted(set(found_activities)))
                if found_activities
                else "unknown"
            )
        annotations = [label_by_sequence[seq] for seq in sequences]

        adata_out = adata.copy()
        adata_out.obs["known_activities"] = annotations

        known = {
            seq: label
            for seq, label in zip(sequences, annotations)
            if label != "unknown"
        }
        stats = {
            "database": database,
            "n_queried": len(sequences),
            "n_annotated": sum(1 for a in annotations if a != "unknown"),
            "n_lookups": n_lookups,
            "n_failed_lookups": n_failed,
        }
        ir = AnalysisStep(
            operation="peptidomics.annotate_known_activity",
            tool_name="annotate_peptide_activity",
            description=(
                f"Known activities from {database}: "
                f"{stats['n_annotated']}/{stats['n_queried']} peptides matched"
            ),
            library="pandas",
            code_template=(
                "# Activities found in the {{ database | string | repr }} lookup (sequence -> activities).\n"
                "# Live databases change, so the recorded hits are re-applied here.\n"
                "known_activities = {{ known_activities | repr }}\n"
                "adata.obs['known_activities'] = (\n"
                "    adata.obs['sequence'].astype(str).map(known_activities).fillna('unknown')\n"
                ")"
            ),
            imports=[],
            parameters={"database": database, "known_activities": known},
            parameter_schema={},
            input_entities=["adata"],
            output_entities=["adata"],
        )
        return adata_out, stats, ir
