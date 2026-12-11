"""Protein-model scoring, sequence comparison and compound bioactivity tools.

Protein-model tools require the optional ``plm`` extra (transformers and torch).
The mutation-list utility summarizes caller-supplied entries, not population data.
"""

import re
from collections import Counter
from typing import Callable, Dict, List, Tuple

from langchain_core.tools import tool

from lobster.agents.drug_discovery.guards import require_result
from lobster.core.provenance.analysis_ir import AnalysisStep, ParameterSpec
from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolRefusal
from lobster.utils.logger import get_logger

logger = get_logger(__name__)

# Standard amino acid molecular weights (for pure Python comparison)
_AA_MW = {
    "A": 89.1,
    "R": 174.2,
    "N": 132.1,
    "D": 133.1,
    "C": 121.2,
    "E": 147.1,
    "Q": 146.2,
    "G": 75.0,
    "H": 155.2,
    "I": 131.2,
    "L": 131.2,
    "K": 146.2,
    "M": 149.2,
    "F": 165.2,
    "P": 115.1,
    "S": 105.1,
    "T": 119.1,
    "W": 204.2,
    "Y": 181.2,
    "V": 117.2,
}

# Amino acid property classes
_AA_HYDROPHOBIC = set("AILMFVW")
_AA_POLAR = set("STYCNQ")
_AA_CHARGED_POS = set("RHK")
_AA_CHARGED_NEG = set("DE")
_AA_AROMATIC = set("FWY")

# Mutation notation pattern: e.g., A123G, K27M, R132H
_MUTATION_PATTERN = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def _parse_mutation(mutation_str: str) -> Tuple[str, int, str]:
    """Parse a mutation string like 'A123G' into (original, position, mutant)."""
    m = _MUTATION_PATTERN.match(mutation_str.strip())
    if m is None:
        raise ValueError(
            f"Invalid mutation format: '{mutation_str}'. "
            "Expected format: A123G (original amino acid, position, mutant amino acid)."
        )
    return m.group(1), int(m.group(2)), m.group(3)


def _create_ir_mutation_prediction(
    sequence_len: int, mutations: List[str], model: str
) -> AnalysisStep:
    """Create IR for mutation prediction."""
    return AnalysisStep(
        operation="transformers.esm2.fill_mask",
        tool_name="predict_mutation_effect",
        description=(
            f"Predict effect of {len(mutations)} mutation(s) on "
            f"{sequence_len}-residue protein using {model} fill-mask scoring"
        ),
        library="transformers",
        code_template="""from transformers import pipeline
import torch

model_name = "facebook/esm2_t6_8M_UR50D"
fill_mask = pipeline("fill-mask", model=model_name, device=-1)

sequence = {{ sequence | tojson }}
mutations = {{ mutations | tojson }}
for mut in mutations:
    wt, pos, mt = mut[0], int(mut[1:-1]), mut[-1]
    masked = sequence[:pos-1] + "<mask>" + sequence[pos:]
    results = fill_mask(masked)
    for r in results:
        if r["token_str"] == mt:
            print(f"{mut}: mutant score={r['score']:.4f}")
            break""",
        imports=[
            "from transformers import pipeline",
            "import torch",
        ],
        parameters={
            "sequence_length": sequence_len,
            "mutations": mutations,
            "model": model,
        },
        parameter_schema={
            "sequence": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value="",
                required=True,
                description="Protein amino acid sequence",
            ),
            "mutations": ParameterSpec(
                param_type="List[str]",
                papermill_injectable=True,
                default_value=[],
                required=True,
                description="Mutations in A123G format",
            ),
            "model": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value="esm2",
                required=False,
                description="PLM model: esm2",
            ),
        },
        input_entities=["sequence", "mutations"],
        output_entities=["mutation_predictions"],
    )


def _create_ir_embedding(sequence_len: int, model: str) -> AnalysisStep:
    """Create IR for embedding extraction."""
    return AnalysisStep(
        operation="transformers.esm2.embedding",
        tool_name="extract_protein_embedding",
        description=(
            f"Extract mean-pooled embedding from {sequence_len}-residue "
            f"protein using {model}"
        ),
        library="transformers",
        code_template="""from transformers import AutoTokenizer, AutoModel
import torch

model_name = "facebook/esm2_t6_8M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(model_name, revision="c731040fcd8d73dceaa04b0a8e6329b345b0f5df")
model = AutoModel.from_pretrained(model_name, revision="c731040fcd8d73dceaa04b0a8e6329b345b0f5df")

inputs = tokenizer({{ sequence | tojson }}, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
embedding = outputs.last_hidden_state[0, 1:-1].mean(dim=0)
print(f"Embedding shape: {embedding.shape}")""",
        imports=[
            "from transformers import AutoTokenizer, AutoModel",
            "import torch",
        ],
        parameters={
            "sequence_length": sequence_len,
            "model": model,
        },
        parameter_schema={
            "sequence": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value="",
                required=True,
                description="Protein amino acid sequence",
            ),
            "model": ParameterSpec(
                param_type="str",
                papermill_injectable=True,
                default_value="esm2",
                required=False,
                description="PLM model: esm2",
            ),
        },
        input_entities=["sequence"],
        output_entities=["embedding"],
    )


def _validated_mutations(mutations: str, sequence: str = None):
    """Validate shared mutation notation and optional sequence coordinates."""
    mutation_list = [m.strip() for m in mutations.split(",") if m.strip()]
    if not mutation_list:
        raise ToolRefusal(
            "cannot use an empty mutation list",
            "At least one mutation is required.",
            "Provide comma-separated mutations in A123G format.",
        )
    parsed = []
    for mutation in mutation_list:
        try:
            original, pos, mutant = _parse_mutation(mutation)
        except ValueError as error:
            raise ToolRefusal(
                f"cannot parse mutation '{mutation}'",
                str(error),
                "Provide comma-separated mutations in A123G format.",
            ) from error
        if pos < 1 or (sequence is not None and pos > len(sequence)):
            raise ToolRefusal(
                f"cannot use position {pos} in '{mutation}'",
                "Mutation positions are 1-based"
                + (
                    f" and the sequence has {len(sequence)} residues."
                    if sequence is not None
                    else "."
                ),
                "Use a position within the supplied protein sequence.",
            )
        if sequence is not None and sequence[pos - 1] != original:
            raise ToolRefusal(
                f"cannot apply mutation '{mutation}'",
                f"Position {pos} is '{sequence[pos - 1]}', not '{original}'.",
                "Check the wild-type residue and 1-based position against the sequence.",
            )
        parsed.append((original, pos, mutant, mutation))
    return mutation_list, parsed


def create_pharmacogenomics_tools(
    data_manager: DataManagerV2,
    opentargets_service,
    chembl_service,
    agent_name: str = "drug_discovery_expert",
) -> List[Callable]:
    """Create five protein, sequence and compound evidence tools.

    ``opentargets_service`` is retained for factory-call compatibility.
    """

    @tool
    def predict_mutation_effect(
        sequence: str, mutations: str, model: str = "esm2"
    ) -> str:
        """Predict mutation effect on protein function using ESM2 fill-mask scoring. Compares wild-type and mutant amino acid probabilities at each position. Requires [plm] extra (transformers + torch). Args: sequence - protein amino acid sequence, mutations - comma-separated mutations in A123G format, model - PLM model (default 'esm2')."""
        try:
            import torch  # noqa: F401 -- verify the optional runtime dependency
            from transformers import pipeline as hf_pipeline
        except ImportError as error:
            raise ToolRefusal(
                "cannot run protein language model scoring",
                f"Missing optional dependency: {error.name or 'transformers or torch'}.",
                "Install with: pip install 'lobster-drug-discovery[plm]'.",
            ) from error

        mutation_list, parsed_mutations = _validated_mutations(mutations, sequence)

        model_name = "facebook/esm2_t6_8M_UR50D"
        logger.info("Loading ESM2 model: %s", model_name)
        fill_mask = hf_pipeline("fill-mask", model=model_name, device=-1)
        ir = _create_ir_mutation_prediction(len(sequence), mutation_list, model)

        results = []
        for original, pos, mutant, mut_str in parsed_mutations:
            masked_seq = sequence[: pos - 1] + "<mask>" + sequence[pos:]
            predictions = fill_mask(masked_seq, top_k=30)
            wt_score = None
            mt_score = None
            for pred in predictions:
                token = pred.get("token_str", "").strip()
                if token == original:
                    wt_score = pred["score"]
                if token == mutant:
                    mt_score = pred["score"]

            log_ratio = None
            if wt_score is not None and mt_score is not None and mt_score > 0:
                import math

                log_ratio = round(math.log(mt_score / wt_score), 4)

            results.append(
                {
                    "mutation": mut_str,
                    "wt_score": round(wt_score, 6) if wt_score else None,
                    "mt_score": round(mt_score, 6) if mt_score else None,
                    "log_ratio": log_ratio,
                    "effect": (
                        "neutral"
                        if log_ratio is not None and abs(log_ratio) < 0.5
                        else (
                            "deleterious"
                            if log_ratio is not None and log_ratio < -0.5
                            else (
                                "beneficial"
                                if log_ratio is not None and log_ratio > 0.5
                                else "unknown"
                            )
                        )
                    ),
                }
            )

        data_manager.log_tool_usage(
            "predict_mutation_effect",
            {
                "sequence_length": len(sequence),
                "mutations": mutation_list,
                "model": model,
            },
            description=f"Scored {len(parsed_mutations)} mutations with ESM2 fill-mask probabilities.",
            ir=ir,
            agent=agent_name,
        )

        lines = [
            f"ESM2 mutation effect prediction ({len(parsed_mutations)} mutations, "
            f"sequence length={len(sequence)}):"
        ]
        for r in results:
            wt_str = f"{r['wt_score']:.4f}" if r["wt_score"] else "N/A"
            mt_str = f"{r['mt_score']:.4f}" if r["mt_score"] else "N/A"
            lr_str = f"{r['log_ratio']:+.4f}" if r["log_ratio"] is not None else "N/A"
            lines.append(
                f"  {r['mutation']}: WT={wt_str}, MT={mt_str}, "
                f"log(MT/WT)={lr_str} [{r['effect']}]"
            )
        lines.append(
            "\nNote: Scores are ESM2 fill-mask probabilities. "
            "log(MT/WT) < -0.5 suggests deleterious effect."
        )
        return "\n".join(lines)

    predict_mutation_effect.metadata = {"categories": ["ANALYZE"], "provenance": True}
    predict_mutation_effect.tags = ["ANALYZE"]

    @tool
    def extract_protein_embedding(sequence: str, model: str = "esm2") -> str:
        """Extract mean-pooled protein embedding vector from ESM2. Returns embedding dimensions and summary statistics. Requires [plm] extra (transformers + torch). Args: sequence - protein amino acid sequence, model - PLM model (default 'esm2')."""
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise ToolRefusal(
                "cannot extract a protein embedding",
                f"Missing optional dependency: {error.name or 'transformers or torch'}.",
                "Install with: pip install 'lobster-drug-discovery[plm]'.",
            ) from error

        if not sequence or len(sequence) < 5:
            raise ToolRefusal(
                "cannot embed the protein sequence",
                "The sequence must contain at least 5 amino acids.",
                "Provide a protein amino acid sequence of at least 5 residues.",
            )

        model_name = "facebook/esm2_t6_8M_UR50D"
        logger.info("Loading ESM2 for embedding: %s", model_name)
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision="c731040fcd8d73dceaa04b0a8e6329b345b0f5df"
        )
        esm_model = AutoModel.from_pretrained(
            model_name, revision="c731040fcd8d73dceaa04b0a8e6329b345b0f5df"
        )
        inputs = tokenizer(sequence, return_tensors="pt", truncation=True)
        with torch.no_grad():
            outputs = esm_model(**inputs)

        # Mean pool over sequence positions (exclude BOS/EOS tokens)
        hidden_states = outputs.last_hidden_state[0, 1:-1]
        embedding = hidden_states.mean(dim=0)
        embedding_list = embedding.tolist()
        ir = _create_ir_embedding(len(sequence), model)
        stats = {
            "sequence_length": len(sequence),
            "embedding_dim": len(embedding_list),
            "model": model_name,
            "mean": round(float(embedding.mean()), 6),
            "std": round(float(embedding.std()), 6),
            "min": round(float(embedding.min()), 6),
            "max": round(float(embedding.max()), 6),
        }
        data_manager.log_tool_usage(
            "extract_protein_embedding",
            {"sequence_length": len(sequence), "model": model},
            description=f"Extracted an ESM2 protein embedding with {len(embedding_list)} dimensions.",
            ir=ir,
            agent=agent_name,
        )
        return (
            f"Protein embedding extracted ({model_name}):\n"
            f"  Sequence length: {len(sequence)} residues\n"
            f"  Embedding dimension: {len(embedding_list)}\n"
            f"  Mean: {stats['mean']:.6f}\n"
            f"  Std: {stats['std']:.6f}\n"
            f"  Min: {stats['min']:.6f}\n"
            f"  Max: {stats['max']:.6f}\n"
            f"  First 5 values: [{', '.join(f'{v:.4f}' for v in embedding_list[:5])}...]"
        )

    extract_protein_embedding.metadata = {"categories": ["ANALYZE"], "provenance": True}
    extract_protein_embedding.tags = ["ANALYZE"]

    @tool
    def compare_variant_sequences(wt_sequence: str, mutations: str) -> str:
        """Compare wild-type and mutant protein sequences for property changes. Pure Python computation (no external dependencies). Args: wt_sequence - wild-type protein amino acid sequence, mutations - comma-separated mutations in A123G format."""
        mutation_list, parsed = _validated_mutations(mutations, wt_sequence)
        mt_list = list(wt_sequence)
        for original, pos, mutant, _ in parsed:
            mt_list[pos - 1] = mutant
        mt_sequence = "".join(mt_list)

        def _composition(seq):
            return {
                "hydrophobic": sum(1 for aa in seq if aa in _AA_HYDROPHOBIC),
                "polar": sum(1 for aa in seq if aa in _AA_POLAR),
                "charged_pos": sum(1 for aa in seq if aa in _AA_CHARGED_POS),
                "charged_neg": sum(1 for aa in seq if aa in _AA_CHARGED_NEG),
                "aromatic": sum(1 for aa in seq if aa in _AA_AROMATIC),
            }

        wt_comp = _composition(wt_sequence)
        mt_comp = _composition(mt_sequence)
        wt_mw = sum(_AA_MW.get(aa, 110.0) for aa in wt_sequence)
        mt_mw = sum(_AA_MW.get(aa, 110.0) for aa in mt_sequence)
        wt_charge = wt_comp["charged_pos"] - wt_comp["charged_neg"]
        mt_charge = mt_comp["charged_pos"] - mt_comp["charged_neg"]

        ir = AnalysisStep(
            operation="lobster.agents.drug_discovery.pharmacogenomics.compare_variants",
            tool_name="compare_variant_sequences",
            description=f"Compare WT and {len(parsed)} mutant(s) for property changes",
            library="lobster",
            code_template=(
                "# Recorded outcome, not a recomputation of sequence properties.\n"
                "wt_sequence = {{ wt_sequence | repr }}\n"
                "mutations = {{ mutations_input | repr }}\n"
                "comparison_result = {{ comparison_result | repr }}"
            ),
            imports=[],
            parameters={
                "wt_length": len(wt_sequence),
                "wt_sequence": wt_sequence,
                "mutations": mutation_list,
                "mutations_input": mutations,
                "comparison_result": {
                    "mt_sequence": mt_sequence,
                    "wt_composition": wt_comp,
                    "mt_composition": mt_comp,
                    "wt_mw": wt_mw,
                    "mt_mw": mt_mw,
                    "wt_charge": wt_charge,
                    "mt_charge": mt_charge,
                },
            },
            parameter_schema={},
            input_entities=["wt_sequence", "mutations"],
            output_entities=["comparison_result"],
            replayable=False,
        )
        data_manager.log_tool_usage(
            "compare_variant_sequences",
            {"wt_length": len(wt_sequence), "mutations": mutation_list},
            description=f"Compared wild-type and mutant sequence properties for {len(parsed)} mutations.",
            ir=ir,
            agent=agent_name,
        )
        lines = [
            f"Variant sequence comparison ({len(parsed)} mutation(s)):",
            f"  Sequence length: {len(wt_sequence)} residues",
        ]
        for original, pos, mutant, mut_str in parsed:
            wt_class = (
                "hydrophobic"
                if original in _AA_HYDROPHOBIC
                else (
                    "polar"
                    if original in _AA_POLAR
                    else (
                        "charged+"
                        if original in _AA_CHARGED_POS
                        else "charged-"
                        if original in _AA_CHARGED_NEG
                        else "other"
                    )
                )
            )
            mt_class = (
                "hydrophobic"
                if mutant in _AA_HYDROPHOBIC
                else (
                    "polar"
                    if mutant in _AA_POLAR
                    else (
                        "charged+"
                        if mutant in _AA_CHARGED_POS
                        else "charged-"
                        if mutant in _AA_CHARGED_NEG
                        else "other"
                    )
                )
            )
            mw_diff = _AA_MW.get(mutant, 110.0) - _AA_MW.get(original, 110.0)
            lines.append(
                f"  {mut_str}: {wt_class} -> {mt_class} (MW diff: {mw_diff:+.1f} Da)"
            )
        lines.extend(
            [
                "\n  Property changes:",
                f"    MW: {wt_mw:.1f} -> {mt_mw:.1f} Da (diff: {mt_mw - wt_mw:+.1f})",
                f"    Net charge: {wt_charge:+d} -> {mt_charge:+d} (diff: {mt_charge - wt_charge:+d})",
                f"    Hydrophobic: {wt_comp['hydrophobic']} -> {mt_comp['hydrophobic']}",
                f"    Polar: {wt_comp['polar']} -> {mt_comp['polar']}",
                f"    Aromatic: {wt_comp['aromatic']} -> {mt_comp['aromatic']}",
            ]
        )
        return "\n".join(lines)

    compare_variant_sequences.metadata = {"categories": ["ANALYZE"], "provenance": True}
    compare_variant_sequences.tags = ["ANALYZE"]

    @tool
    def get_pharmacogenomic_evidence(chembl_id: str) -> str:
        """Get pharmacogenomic bioactivity evidence for a compound from ChEMBL. Shows target-specific activity with organism and assay details. Args: chembl_id - ChEMBL molecule ID (e.g. CHEMBL25)."""
        _, stats, ir = chembl_service.get_bioactivity(chembl_id)
        require_result(stats)
        data_manager.log_tool_usage(
            "get_pharmacogenomic_evidence",
            {"chembl_id": chembl_id},
            description=f"Retrieved compound bioactivity evidence for {chembl_id} from ChEMBL.",
            ir=ir,
            agent=agent_name,
        )
        activities = stats.get("activities", [])
        type_counts = stats.get("activity_type_counts", {})
        organism_map: Dict[str, List] = {}
        for act in activities:
            organism = act.get("target_organism", "Unknown")
            if organism not in organism_map:
                organism_map[organism] = []
            organism_map[organism].append(act)
        lines = [
            f"Pharmacogenomic evidence for {chembl_id}:",
            f"  Total records: {len(activities)}",
            *(
                [f"  Partial data: {stats['coverage']}"]
                if stats.get("truncated")
                else []
            ),
            f"  Activity types: {', '.join(f'{k}({v})' for k, v in type_counts.items())}",
            f"  Organisms: {len(organism_map)}",
        ]
        for organism, acts in list(organism_map.items())[:3]:
            lines.append(f"\n  Organism: {organism} ({len(acts)} records)")
            for act in acts[:3]:
                target = act.get("target_pref_name", "Unknown")
                std_type = act.get("standard_type", "")
                std_value = act.get("standard_value", "N/A")
                std_relation = act.get("standard_relation") or "?"
                std_units = act.get("standard_units", "")
                pchembl = act.get("pchembl_value", "N/A")
                lines.append(
                    f"    - {target}: {std_type}{std_relation}{std_value} {std_units} "
                    f"(pChEMBL={pchembl})"
                )
        return "\n".join(lines)

    get_pharmacogenomic_evidence.metadata = {
        "categories": ["ANNOTATE"],
        "provenance": True,
    }
    get_pharmacogenomic_evidence.tags = ["ANNOTATE"]

    @tool
    def summarize_mutation_list(mutations: str) -> str:
        """Summarize counts, residue property changes and nearby positions in a caller-supplied mutation list. No population data is retrieved. Args: mutations - comma-separated mutations in A123G format."""
        mutation_list, parsed = _validated_mutations(mutations)
        positions = [p[1] for p in parsed]
        wt_residues = [p[0] for p in parsed]
        mt_residues = [p[2] for p in parsed]
        transitions = Counter()
        for original, _, mutant, _ in parsed:
            wt_class = (
                "hydrophobic"
                if original in _AA_HYDROPHOBIC
                else (
                    "polar"
                    if original in _AA_POLAR
                    else (
                        "charged+"
                        if original in _AA_CHARGED_POS
                        else "charged-"
                        if original in _AA_CHARGED_NEG
                        else "special"
                    )
                )
            )
            mt_class = (
                "hydrophobic"
                if mutant in _AA_HYDROPHOBIC
                else (
                    "polar"
                    if mutant in _AA_POLAR
                    else (
                        "charged+"
                        if mutant in _AA_CHARGED_POS
                        else "charged-"
                        if mutant in _AA_CHARGED_NEG
                        else "special"
                    )
                )
            )
            transitions[f"{wt_class}->{mt_class}"] += 1

        # Keep the existing within-five-residue grouping of input positions.
        clusters = []
        sorted_pos = sorted(positions)
        current_cluster = [sorted_pos[0]]
        for i in range(1, len(sorted_pos)):
            if sorted_pos[i] - sorted_pos[i - 1] <= 5:
                current_cluster.append(sorted_pos[i])
            else:
                if len(current_cluster) > 1:
                    clusters.append(current_cluster)
                current_cluster = [sorted_pos[i]]
        if len(current_cluster) > 1:
            clusters.append(current_cluster)
        wt_counts = Counter(wt_residues)
        mt_counts = Counter(mt_residues)
        lines = [
            f"Summary of caller-supplied mutation list ({len(mutation_list)} input entries, "
            f"{len(set(positions))} unique positions):",
            f"  Position range: {min(positions)}-{max(positions)}",
            "  Property class transitions:",
        ]
        for transition, count in transitions.most_common():
            lines.append(f"    {transition}: {count}")
        if clusters:
            lines.append("  Position clusters (within 5 residues):")
            for cluster in clusters:
                cluster_muts = [m for _, p, _, m in parsed if p in cluster]
                lines.append(
                    f"    Positions {min(cluster)}-{max(cluster)}: {', '.join(cluster_muts)}"
                )
        else:
            lines.append("  No position clusters detected (mutations are dispersed)")
        lines.append(
            "  WT residue counts in input: "
            + ", ".join(f"{aa}({c})" for aa, c in wt_counts.most_common(5))
        )
        lines.append(
            "  Mutant residue counts in input: "
            + ", ".join(f"{aa}({c})" for aa, c in mt_counts.most_common(5))
        )
        return "\n".join(lines)

    summarize_mutation_list.metadata = {"categories": ["UTILITY"], "provenance": False}
    summarize_mutation_list.tags = ["UTILITY"]

    return [
        apply_tool_contract(t)
        for t in [
            predict_mutation_effect,
            extract_protein_embedding,
            compare_variant_sequences,
            get_pharmacogenomic_evidence,
            summarize_mutation_list,
        ]
    ]
