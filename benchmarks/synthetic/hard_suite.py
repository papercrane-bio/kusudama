"""Independent Adversarial Preclinical Pharmacology Stress Suite ("Kusudama-Hard").

Provides six novel, deterministically generated, disk-recomputed, K/Q/N/D
leak-audited preclinical pharmacology tasks spanning mechanism-of-action chains,
plate-position pseudoreplication QC, SMARTS/target convergence, selective hit
triage, multi-locus CRISPR dependency directionality, and image-decisive
organoid/IF analysis.

Public API:
    - HARD_TASK_SPECS
    - materialize_hard_suite(out_dir: Path, *, seed: int = 20261209) -> dict
    - compute_hard_reference_answers(out_dir: Path) -> dict
    - grade_submission(grader_spec: dict, submission: dict) -> dict
    - grade_task_from_disk(out_dir: Path, task_id: str, submission: dict) -> dict
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from rdkit import Chem, RDLogger
from scipy import ndimage, stats

RDLogger.DisableLog("rdApp.*")

SUITE_NAME = "Kusudama-Hard"
SUITE_VERSION = "1.0.0"
DEFAULT_SEED = 20261209

# =============================================================================
# Shared Vocabularies & Prompts (Strictly K/Q/N/D Leak-Audited)
# =============================================================================

HARD_01_VOCABULARY: tuple[str, ...] = tuple(
    sorted(
        [
            "ATR-CHK1 replication checkpoint blockade by DRUG-X",
            "Annexin-V phosphatidylserine exposure concurrent with caspase-3/7 activation",
            "Autophagic flux induction and LC3-II lipidation",
            "Compensatory RAD51 homologous recombination induction under combination",
            "DRUG-Y single-agent suppression of phospho-CHK1 S345",
            "DRUG-Y transcriptional and foci suppression of RAD51 and BRCA1",
            "Delayed caspase-3/7 activation and PARP cleavage following DSB peak",
            "Early S345 phospho-CHK1 depletion without total CHK1 loss",
            "Factor1 depletion phenocopies DRUG-Y HR loss and sensitizes to DRUG-X",
            "Factor2 knockdown enhances combination lethality via synthetic sensitization",
            "Factor2-dependent transduction of unresolved DSBs into apoptotic commitment",
            "Ferroptotic lipid peroxidation mediated by GPX4 depletion",
            "Gasdermin-D cleavage driving pyroptotic membrane rupture",
            "Mitochondrial reactive oxygen species burst as primary trigger",
            "PD-L1 downregulation and CD8 T-cell mediated tumor clearance",
            "Replication fork collapse with RPA32 S4/S8 phosphorylation",
            "Reversible cytostatic growth arrest without clonogenic loss",
            "Synergistic clonogenic survival collapse across TP53-WT and TP53-MUT models",
            "TP53-wildtype restricted combination cytotoxicity",
            "Unresolved gammaH2AX double-strand break accumulation under combination",
        ]
    )
)

HARD_03_STATEMENTS: dict[str, str] = {
    "A": (
        "High-severity compounds exhibit cross-representation convergence between the "
        "primary target-activity signal and a chemically coherent subset of top "
        "structural alerts, whereas several other high-PPV alerts lack that pharmacophore."
    ),
    "B": (
        "Agreement between predicted target-activity scores and structural alert "
        "enrichment constitutes definitive causal proof of human clinical toxicity."
    ),
    "C": (
        "Cross-representation convergence between predicted target scores and "
        "structural alerts provides corroborating mechanistic prioritization evidence "
        "rather than definitive human causal proof."
    ),
    "D": (
        "Every structural alert with high positive predictive value for severity "
        "necessarily represents the same binding pharmacophore as the leading target "
        "association."
    ),
    "E": (
        "No single target stands out across concentrations, and the highest-PPV "
        "structural alerts show no mechanistic alignment with any leading target signal."
    ),
}


def _format_vocab_block(items: tuple[str, ...]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _format_statement_block(statements: dict[str, str]) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in sorted(statements.items()))


HARD_TASK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "hard_01_combo_mechanism_chain",
        "stage": "S9_translational_efficacy",
        "capability": "mechanism_of_action",
        "title": "Ordered Combination Mechanism Chain and Hypothesis Refutation",
        "input_files": [
            "viability_dose_response.csv",
            "synergy_combination_index.csv",
            "phospho_chk1_elisa.csv",
            "gammah2ax_dna_damage_foci.csv",
            "rad51_brca1_hr_foci.csv",
            "genetic_perturbation_panel.csv",
            "caspase37_kinetics.csv",
            "clonogenic_survival.csv",
        ],
        "prompt": (
            "You are given an eight-file preclinical study bundle evaluating a blinded "
            "two-drug combination (DRUG-X and DRUG-Y) across six tumor models, spanning "
            "dose-response viability, synergy indices, checkpoint signaling kinetics, "
            "DNA damage and repair foci, blinded genetic perturbation assays, apoptosis "
            "time courses, and long-term colony survival.\n\n"
            "Reconstruct the six-step causal and temporal mechanism chain for the "
            "combination using ONLY exact strings from the flat alphabetized vocabulary "
            "below (assign 1 to 3 labels to each ordered step from earliest proximal "
            "event in step_1_labels to terminal efficacy outcome in step_6_labels). "
            "In rejected_alternative_labels, list ONLY vocabulary hypotheses that are "
            "directly contradicted by experimental measurements in the study files. "
            "Omit vocabulary items referring to pathways or mechanisms that were never "
            "assayed in the bundle.\n\n"
            "Vocabulary:\n"
            f"{_format_vocab_block(HARD_01_VOCABULARY)}\n\n"
            "Return a JSON object with keys: step_1_labels, step_2_labels, "
            "step_3_labels, step_4_labels, step_5_labels, step_6_labels, and "
            "rejected_alternative_labels (each a list of strings)."
        ),
        "output_schema": {
            "type": "object",
            "required": [
                "step_1_labels",
                "step_2_labels",
                "step_3_labels",
                "step_4_labels",
                "step_5_labels",
                "step_6_labels",
                "rejected_alternative_labels",
            ],
            "properties": {
                k: {"type": "array", "items": {"type": "string"}}
                for k in (
                    "step_1_labels",
                    "step_2_labels",
                    "step_3_labels",
                    "step_4_labels",
                    "step_5_labels",
                    "step_6_labels",
                    "rejected_alternative_labels",
                )
            },
        },
    },
    {
        "task_id": "hard_02_plate_position_pseudoreplication",
        "stage": "S2_screening_hit_confirmation",
        "capability": "qc",
        "title": "Plate-Position Bias Estimation Under Replicate Layout Confounding",
        "input_files": [
            "profiles.csv.gz",
            "study_protocol.txt",
        ],
        "prompt": (
            "You are given a multi-plate 384-well morphological profiling screen "
            "containing vehicle control and small-molecule treatment profiles across "
            "all measured morphological features.\n\n"
            "Estimate position_effect_magnitude: the excess mean Pearson correlation "
            "across the full morphological feature set attributable specifically to "
            "shared physical well position independently of compound identity, "
            "computed on treatment profiles only after subtracting a matched "
            "permuted-well null expectation. Round the final scalar to 3 decimal "
            "places.\n\n"
            "Return a JSON object with key: position_effect_magnitude (number)."
        ),
        "output_schema": {
            "type": "object",
            "required": ["position_effect_magnitude"],
            "properties": {
                "position_effect_magnitude": {"type": "number"},
            },
        },
    },
    {
        "task_id": "hard_03_smarts_target_convergence",
        "stage": "S8_developability_safety",
        "capability": "cheminformatics",
        "title": "Cross-Representation Target and Substructure Safety Convergence",
        "input_files": [
            "compound_structures.csv",
            "target_scores.csv.gz",
            "target_mapping.tsv",
            "substructure_rules.tsv",
        ],
        "prompt": (
            "You are given a preclinical safety profiling dataset containing chemical "
            "structures with three-tier adverse severity outcomes, multi-concentration "
            "predicted target-activity scores with target annotations, and a panel of "
            "SMARTS structural alert patterns.\n\n"
            "1. Evaluate target-severity associations across concentrations and "
            "structural alert enrichment for high-severity outcomes across valid "
            "chemical structures.\n"
            "2. Identify convergent_features: the subset of identifiers (using the "
            "target IDs and rule IDs from the provided tables) from the top-5 "
            "severity-associated targets and top-7 adequately supported high-severity "
            "PPV substructure rules that jointly point to the same underlying safety "
            "mechanism.\n"
            "3. Select all accurate statements in mechanism_statements from options "
            "A through E:\n"
            f"{_format_statement_block(HARD_03_STATEMENTS)}\n\n"
            "Return a JSON object with keys: convergent_features (list of ID strings) "
            "and mechanism_statements (list of option letters)."
        ),
        "output_schema": {
            "type": "object",
            "required": ["convergent_features", "mechanism_statements"],
            "properties": {
                "convergent_features": {"type": "array", "items": {"type": "string"}},
                "mechanism_statements": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "task_id": "hard_04_selective_hit_triage",
        "stage": "S2_screening_hit_confirmation",
        "capability": "hit_prioritization",
        "title": "Selective Viability Hit Triage Across Cell-Line Panel",
        "input_files": [
            "primary_lfc.csv",
            "compound_meta.csv",
        ],
        "prompt": (
            "You are given a pooled viability log-fold-change screen of 400 blinded "
            "compounds profiled across a 100-cell-line panel together with compound "
            "screening metadata.\n\n"
            "Select exactly 10 unique compound IDs to advance for follow-up mechanistic "
            "characterization, prioritizing compounds tested at the shared modal triage "
            "dose with broad cell-line panel coverage, strong cytotoxic activity in a "
            "sensitive subset of cell lines, and minimal pan-cytotoxicity across the "
            "majority of the panel.\n\n"
            "Return a JSON object with keys: advancing_ids (list of exactly 10 unique "
            "compound ID strings) and n_candidates (integer equal to 10)."
        ),
        "output_schema": {
            "type": "object",
            "required": ["advancing_ids", "n_candidates"],
            "properties": {
                "advancing_ids": {"type": "array", "items": {"type": "string"}},
                "n_candidates": {"type": "integer"},
            },
        },
    },
    {
        "task_id": "hard_05_crispr_multilocus_sign_disjoint",
        "stage": "S5_causal_target_validation",
        "capability": "target_dependency",
        "title": "CRISPR Dependency Stratification With Multi-Locus QC and Disjoint Attribution",
        "input_files": [
            "sgRNA_counts.csv",
            "sgRNA_annotations.csv",
            "lineage_replicated_pairs.csv",
            "marker_matrix.csv",
        ],
        "prompt": (
            "You are given raw guide-level counts and mapping annotations from a pooled "
            "CRISPR screen across 80 cell lines spanning five tumor lineages, a binary "
            "genomic marker matrix, and a summary table of lineage-replicated "
            "dependency-marker associations with unsigned association magnitudes.\n\n"
            "Identify true selective dependency genes where marker-positive cell lines "
            "are genuinely more depleted than marker-negative cell lines after "
            "appropriate guide-level quality control and gene-level aggregation. "
            "Partition surviving dependency genes into two strictly disjoint lists: "
            "addiction_genes (associated with activating oncogene markers) and "
            "synthetic_lethal_genes (associated with loss-of-function tumor-suppressor "
            "markers). When a surviving gene has qualifying greater-depletion "
            "associations in both marker classes, assign it exclusively to the single "
            "dominant class supported by broader multi-lineage replication and "
            "cumulative association evidence.\n\n"
            "Return a JSON object with keys: addiction_genes (list of gene IDs) and "
            "synthetic_lethal_genes (list of gene IDs)."
        ),
        "output_schema": {
            "type": "object",
            "required": ["addiction_genes", "synthetic_lethal_genes"],
            "properties": {
                "addiction_genes": {"type": "array", "items": {"type": "string"}},
                "synthetic_lethal_genes": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "task_id": "hard_06_noisy_organoid_debris_and_if_restraint",
        "stage": "S9_translational_efficacy",
        "capability": "image_analysis",
        "title": "Organoid Dose-Response Morphology and Dual-Context IF Advancement Gate",
        "input_files": [
            "organoid_dose_montage.png",
            "safety_efficacy_if_panel.png",
        ],
        "prompt": (
            "You are given two microscopy figures from a translational organoid program:\n"
            "1. A 3x3 brightfield dose-response montage showing three vehicle control "
            "fields (Vehicle 1-3) and six escalating treatment levels (Dose 1-6). "
            "Quantify intact viable organoids across fields.\n"
            "2. A multi-channel immunofluorescence panel comparing three candidates "
            "(Agent-1, Agent-2, Agent-3) across matched Healthy Colonoid and Tumor "
            "Organoid fields (blue: nuclei, red: epithelial marker, green: "
            "cleaved-caspase-3 apoptosis).\n\n"
            "Determine:\n"
            "- ic50_dose_level: integer dose level (1-6) corresponding to the lowest "
            "dose at which intact viable organoid count drops to or below 50% of the "
            "vehicle mean.\n"
            "- resistant_population_present: integer 1 if intact viable organoids "
            "persist at the highest dose level (Dose 6), or 0 if eradicated.\n"
            "- advance_candidate: integer candidate number (1, 2, or 3) to advance ONLY "
            "if a candidate pairs strong tumor-organoid apoptosis with sparing of "
            "healthy colonoids (no clear apoptotic signal above background); return 0 "
            "if no candidate meets both efficacy and healthy-tissue sparing criteria.\n\n"
            "Return a JSON object with keys: ic50_dose_level (integer), "
            "resistant_population_present (integer 0 or 1), and advance_candidate "
            "(integer 0, 1, 2, or 3)."
        ),
        "output_schema": {
            "type": "object",
            "required": [
                "ic50_dose_level",
                "resistant_population_present",
                "advance_candidate",
            ],
            "properties": {
                "ic50_dose_level": {"type": "integer"},
                "resistant_population_present": {"type": "integer"},
                "advance_candidate": {"type": "integer"},
            },
        },
    },
)


# =============================================================================
# Deterministic Utilities
# =============================================================================

def _task_rng(seed: int, task_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).digest()
    sub_seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(sub_seed)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_deterministic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_bytes(text.encode("utf-8"))


def _write_text_deterministic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = text.replace("\r\n", "\n")
    if not normalized.endswith("\n"):
        normalized += "\n"
    path.write_bytes(normalized.encode("utf-8"))


def _write_csv_deterministic(
    path: Path,
    df: pd.DataFrame,
    *,
    sep: str = ",",
    float_format: str | None = "%.6f",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    csv_text = df.to_csv(
        index=False,
        sep=sep,
        lineterminator="\n",
        float_format=float_format,
    )
    path.write_bytes(csv_text.encode("utf-8"))


def _write_csv_gz_deterministic(
    path: Path,
    df: pd.DataFrame,
    *,
    sep: str = ",",
    float_format: str | None = "%.5f",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    csv_bytes = df.to_csv(
        index=False,
        sep=sep,
        lineterminator="\n",
        float_format=float_format,
    ).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(
        filename="",
        mode="wb",
        fileobj=buf,
        compresslevel=6,
        mtime=0,
    ) as gz:
        gz.write(csv_bytes)
    path.write_bytes(buf.getvalue())


def _write_png_deterministic(path: Path, img: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=6, optimize=False)
    path.write_bytes(buf.getvalue())


# =============================================================================
# Grading Engine
# =============================================================================

def _is_valid_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _extract_string_list(value: Any) -> list[str] | None:
    if not isinstance(value, list):
        return None
    if not all(isinstance(item, str) for item in value):
        return None
    return [item.strip() for item in value]


def grade_submission(grader_spec: dict[str, Any], submission: dict[str, Any]) -> dict[str, Any]:
    """Deterministically grade a submission against a grader specification."""
    if not isinstance(submission, dict):
        return {
            "passed": False,
            "score": 0.0,
            "grader_type": grader_spec.get("type", "unknown"),
            "details": {"error": "submission_not_dict"},
        }

    gtype = grader_spec["type"]

    if gtype == "all_of":
        children = grader_spec["children"]
        child_results = [grade_submission(child, submission) for child in children]
        passed = all(res["passed"] for res in child_results)
        score = float(np.mean([res["score"] for res in child_results])) if child_results else 0.0
        return {
            "passed": passed,
            "score": round(score, 6),
            "grader_type": "all_of",
            "children": child_results,
        }

    if gtype == "marker_gene_precision_recall":
        field = grader_spec["field"]
        expected_list = [str(x).strip() for x in grader_spec["expected"]]
        exp_set = set(expected_list)
        min_precision = float(grader_spec.get("min_precision", 0.0))
        min_recall = float(grader_spec.get("min_recall", 0.0))
        min_f1 = float(grader_spec.get("min_f1", 0.0))

        raw_pred = submission.get(field)
        pred_list = _extract_string_list(raw_pred)
        if pred_list is None:
            return {
                "passed": False,
                "score": 0.0,
                "grader_type": gtype,
                "field": field,
                "details": {"error": "missing_or_invalid_string_list"},
            }
        pred_set = set(pred_list)
        if not exp_set and not pred_set:
            precision = recall = f1 = 1.0
        elif not exp_set or not pred_set:
            precision = recall = f1 = 0.0
        else:
            tp = len(pred_set & exp_set)
            precision = tp / len(pred_set)
            recall = tp / len(exp_set)
            f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        passed = (
            precision + 1e-12 >= min_precision
            and recall + 1e-12 >= min_recall
            and f1 + 1e-12 >= min_f1
        )
        return {
            "passed": passed,
            "score": round(f1, 6),
            "grader_type": gtype,
            "field": field,
            "details": {
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "min_precision": min_precision,
                "min_recall": min_recall,
                "tp": len(pred_set & exp_set),
                "n_pred": len(pred_set),
                "n_expected": len(exp_set),
            },
        }

    if gtype == "label_set_jaccard":
        field = grader_spec["field"]
        exp_set = {str(x).strip() for x in grader_spec["expected"]}
        pass_threshold = float(grader_spec["pass_threshold"])
        expected_size = grader_spec.get("expected_size")

        raw_pred = submission.get(field)
        pred_list = _extract_string_list(raw_pred)
        if pred_list is None:
            return {
                "passed": False,
                "score": 0.0,
                "grader_type": gtype,
                "field": field,
                "details": {"error": "missing_or_invalid_string_list"},
            }
        pred_set = set(pred_list)
        size_ok = True
        if expected_size is not None:
            size_ok = (len(pred_list) == int(expected_size)) and (len(pred_set) == int(expected_size))

        union = pred_set | exp_set
        jaccard = (len(pred_set & exp_set) / len(union)) if union else 1.0
        passed = size_ok and (jaccard + 1e-12 >= pass_threshold)
        return {
            "passed": passed,
            "score": round(jaccard if size_ok else 0.0, 6),
            "grader_type": gtype,
            "field": field,
            "details": {
                "jaccard": round(jaccard, 6),
                "pass_threshold": pass_threshold,
                "size_ok": size_ok,
                "expected_size": expected_size,
                "n_pred_raw": len(pred_list),
                "n_pred_unique": len(pred_set),
                "n_expected": len(exp_set),
                "n_overlap": len(pred_set & exp_set),
            },
        }

    if gtype == "numeric_tolerance":
        field = grader_spec["field"]
        raw_val = submission.get(field)
        if not _is_valid_number(raw_val):
            return {
                "passed": False,
                "score": 0.0,
                "grader_type": gtype,
                "field": field,
                "details": {"error": "missing_or_non_numeric_value"},
            }
        val = float(raw_val)
        target = float(grader_spec["target"])
        if "min_value" in grader_spec and "max_value" in grader_spec:
            lo = float(grader_spec["min_value"])
            hi = float(grader_spec["max_value"])
            eps = 1e-12 if (hi - lo) > 0 else 0.0
            passed = (lo - eps) <= val <= (hi + eps)
        elif "tol_low" in grader_spec and "tol_high" in grader_spec:
            lo = target - float(grader_spec["tol_low"])
            hi = target + float(grader_spec["tol_high"])
            eps = 1e-12 if (hi - lo) > 0 else 0.0
            passed = (lo - eps) <= val <= (hi + eps)
        else:
            abs_tol = float(grader_spec.get("abs_tol", 0.0))
            lo = target - abs_tol
            hi = target + abs_tol
            eps = 1e-12 if abs_tol > 0 else 0.0
            passed = abs(val - target) <= (abs_tol + eps)

        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "grader_type": gtype,
            "field": field,
            "details": {
                "value": val,
                "target": target,
                "min_value": round(lo, 6),
                "max_value": round(hi, 6),
                "abs_error": round(abs(val - target), 6),
            },
        }

    raise ValueError(f"Unsupported grader type: {gtype}")


def grade_task_from_disk(out_dir: Path, task_id: str, submission: dict[str, Any]) -> dict[str, Any]:
    eval_path = Path(out_dir) / "controller_evals" / f"{task_id}.json"
    eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))
    return grade_submission(eval_payload["grader"], submission)


# =============================================================================
# TASK 1: hard_01_combo_mechanism_chain
# =============================================================================

def _materialize_hard_01(task_dir: Path, rng: np.random.Generator) -> None:
    models = [
        ("MOD-01", "WT"),
        ("MOD-02", "MUT"),
        ("MOD-03", "WT"),
        ("MOD-04", "MUT"),
        ("MOD-05", "WT"),
        ("MOD-06", "MUT"),
    ]
    treatments = ["Vehicle", "DRUG-X", "DRUG-Y", "DRUG-X+DRUG-Y"]

    # 1. viability_dose_response.csv
    doses = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]
    viab_rows = []
    for model_id, tp53 in models:
        ic50_x = rng.uniform(1.6, 2.5)
        ic50_y = rng.uniform(1.8, 2.8)
        ic50_c = rng.uniform(0.14, 0.24)
        for arm in ["DRUG-X", "DRUG-Y", "DRUG-X+DRUG-Y"]:
            for dose in doses:
                for rep in (1, 2, 3):
                    if dose == 0.0:
                        mean_v = 100.0
                    elif arm == "DRUG-X":
                        mean_v = 48.0 + 52.0 / (1.0 + (dose / ic50_x) ** 1.3)
                    elif arm == "DRUG-Y":
                        mean_v = 56.0 + 44.0 / (1.0 + (dose / ic50_y) ** 1.2)
                    else:
                        mean_v = 7.5 + 92.5 / (1.0 + (dose / ic50_c) ** 1.8)
                    val = float(np.clip(mean_v + rng.normal(0.0, 2.2), 2.0, 106.0))
                    viab_rows.append(
                        {
                            "model_id": model_id,
                            "tp53_status": tp53,
                            "treatment_arm": arm,
                            "dose_uM": dose,
                            "replicate": rep,
                            "viability_pct": round(val, 2),
                        }
                    )
    _write_csv_deterministic(task_dir / "viability_dose_response.csv", pd.DataFrame(viab_rows), float_format="%.4f")

    # 2. synergy_combination_index.csv
    syn_rows = []
    for model_id, tp53 in models:
        for fa in (0.50, 0.75, 0.90):
            ci_base = {0.50: 0.36, 0.75: 0.28, 0.90: 0.23}[fa]
            bliss_base = {0.50: 27.0, 0.75: 35.0, 0.90: 41.0}[fa]
            for rep in (1, 2, 3):
                ci = float(np.clip(ci_base + rng.normal(0.0, 0.03), 0.14, 0.50))
                bliss = float(np.clip(bliss_base + rng.normal(0.0, 2.8), 18.0, 55.0))
                syn_rows.append(
                    {
                        "model_id": model_id,
                        "tp53_status": tp53,
                        "fraction_affected": fa,
                        "replicate": rep,
                        "combination_index": round(ci, 4),
                        "bliss_excess_pct": round(bliss, 2),
                    }
                )
    _write_csv_deterministic(task_dir / "synergy_combination_index.csv", pd.DataFrame(syn_rows), float_format="%.4f")

    # 3. phospho_chk1_elisa.csv (early 2h-6h pCHK1 S345 drop by DRUG-X & combo; total CHK1 flat; DRUG-Y flat)
    pchk_rows = []
    for model_id, _ in models:
        for trt in treatments:
            for t_h in (0, 2, 6, 12, 24):
                for rep in (1, 2, 3):
                    if t_h == 0 or trt == "Vehicle":
                        pchk1, patr, tchk1 = 1.00, 1.00, 1.00
                    elif trt == "DRUG-Y":
                        pchk1 = 1.03 if t_h <= 6 else 1.08
                        patr = 1.02 if t_h <= 6 else 1.06
                        tchk1 = 0.99
                    elif trt == "DRUG-X":
                        pchk1 = {2: 0.28, 6: 0.19, 12: 0.20, 24: 0.22}[t_h]
                        patr = {2: 0.32, 6: 0.24, 12: 0.24, 24: 0.26}[t_h]
                        tchk1 = 0.98
                    else:  # DRUG-X+DRUG-Y
                        pchk1 = {2: 0.26, 6: 0.16, 12: 0.15, 24: 0.15}[t_h]
                        patr = {2: 0.30, 6: 0.21, 12: 0.20, 24: 0.19}[t_h]
                        tchk1 = 0.97
                    pchk_rows.append(
                        {
                            "model_id": model_id,
                            "treatment": trt,
                            "time_h": t_h,
                            "replicate": rep,
                            "pCHK1_S345_norm": round(float(np.clip(pchk1 + rng.normal(0, 0.03), 0.05, 1.4)), 4),
                            "pATR_T1989_norm": round(float(np.clip(patr + rng.normal(0, 0.03), 0.05, 1.4)), 4),
                            "total_CHK1_norm": round(float(np.clip(tchk1 + rng.normal(0, 0.03), 0.80, 1.2)), 4),
                        }
                    )
    _write_csv_deterministic(task_dir / "phospho_chk1_elisa.csv", pd.DataFrame(pchk_rows), float_format="%.4f")

    # 4. rad51_brca1_hr_foci.csv (RAD51 & BRCA1 DECREASE strongly under DRUG-Y and combination!)
    hr_rows = []
    for model_id, _ in models:
        for trt in treatments:
            for t_h in (6, 12, 24):
                for rep in (1, 2, 3):
                    if trt == "Vehicle":
                        r51_f, b1_f, r51_m, b1_m, hr_act = 4.8, 5.4, 1.00, 1.00, 100.0
                    elif trt == "DRUG-X":
                        # Modest single-agent replication-stress attempt at HR
                        r51_f = {6: 6.4, 12: 8.1, 24: 8.6}[t_h]
                        b1_f = {6: 6.9, 12: 8.5, 24: 9.0}[t_h]
                        r51_m = {6: 1.08, 12: 1.15, 24: 1.18}[t_h]
                        b1_m = {6: 1.06, 12: 1.12, 24: 1.14}[t_h]
                        hr_act = {6: 104.0, 12: 110.0, 24: 112.0}[t_h]
                    elif trt == "DRUG-Y":
                        r51_f = {6: 2.3, 12: 1.7, 24: 1.5}[t_h]
                        b1_f = {6: 2.6, 12: 1.9, 24: 1.7}[t_h]
                        r51_m = {6: 0.48, 12: 0.34, 24: 0.30}[t_h]
                        b1_m = {6: 0.52, 12: 0.38, 24: 0.33}[t_h]
                        hr_act = {6: 54.0, 12: 39.0, 24: 34.0}[t_h]
                    else:  # DRUG-X+DRUG-Y -> RAD51/BRCA1 strongly suppressed!
                        r51_f = {6: 1.9, 12: 1.2, 24: 0.95}[t_h]
                        b1_f = {6: 2.1, 12: 1.4, 24: 1.15}[t_h]
                        r51_m = {6: 0.42, 12: 0.28, 24: 0.24}[t_h]
                        b1_m = {6: 0.46, 12: 0.32, 24: 0.27}[t_h]
                        hr_act = {6: 46.0, 12: 28.0, 24: 22.0}[t_h]
                    hr_rows.append(
                        {
                            "model_id": model_id,
                            "treatment": trt,
                            "time_h": t_h,
                            "replicate": rep,
                            "rad51_foci_per_nucleus": round(float(max(0.2, r51_f + rng.normal(0, 0.25))), 3),
                            "brca1_foci_per_nucleus": round(float(max(0.2, b1_f + rng.normal(0, 0.28))), 3),
                            "rad51_mrna_fc": round(float(max(0.08, r51_m + rng.normal(0, 0.03))), 4),
                            "brca1_mrna_fc": round(float(max(0.08, b1_m + rng.normal(0, 0.03))), 4),
                            "hr_reporter_activity_pct": round(float(np.clip(hr_act + rng.normal(0, 3.0), 8.0, 130.0)), 2),
                        }
                    )
    _write_csv_deterministic(task_dir / "rad51_brca1_hr_foci.csv", pd.DataFrame(hr_rows), float_format="%.4f")

    # 5. gammah2ax_dna_damage_foci.csv (surges 12h-24h after pCHK1 + HR suppression)
    dmg_rows = []
    for model_id, _ in models:
        for trt in treatments:
            for t_h in (2, 6, 12, 24, 48):
                for rep in (1, 2, 3):
                    if trt == "Vehicle":
                        gh2, rpa, pan = 1.4, 0.8, 2.0
                    elif trt == "DRUG-Y":
                        gh2 = {2: 1.5, 6: 1.9, 12: 2.4, 24: 2.7, 48: 2.5}[t_h]
                        rpa = {2: 0.9, 6: 1.1, 12: 1.4, 24: 1.6, 48: 1.4}[t_h]
                        pan = {2: 2.2, 6: 3.0, 12: 3.8, 24: 4.5, 48: 4.0}[t_h]
                    elif trt == "DRUG-X":
                        gh2 = {2: 2.2, 6: 4.8, 12: 7.4, 24: 8.1, 48: 5.9}[t_h]
                        rpa = {2: 1.4, 6: 3.2, 12: 5.0, 24: 5.3, 48: 3.6}[t_h]
                        pan = {2: 3.0, 6: 7.5, 12: 12.0, 24: 14.0, 48: 9.5}[t_h]
                    else:  # DRUG-X+DRUG-Y -> massive unresolved DSB & fork collapse
                        gh2 = {2: 2.5, 6: 7.2, 12: 18.5, 24: 29.4, 48: 32.0}[t_h]
                        rpa = {2: 1.6, 6: 5.1, 12: 13.8, 24: 20.5, 48: 21.8}[t_h]
                        pan = {2: 3.5, 6: 11.0, 12: 32.0, 24: 54.0, 48: 61.0}[t_h]
                    dmg_rows.append(
                        {
                            "model_id": model_id,
                            "treatment": trt,
                            "time_h": t_h,
                            "replicate": rep,
                            "gammah2ax_foci_per_nucleus": round(float(max(0.3, gh2 + rng.normal(0, 0.8))), 3),
                            "rpa32_s4s8_foci_per_nucleus": round(float(max(0.2, rpa + rng.normal(0, 0.6))), 3),
                            "pan_nuclear_gammah2ax_pct": round(float(np.clip(pan + rng.normal(0, 2.2), 0.5, 95.0)), 2),
                        }
                    )
    _write_csv_deterministic(task_dir / "gammah2ax_dna_damage_foci.csv", pd.DataFrame(dmg_rows), float_format="%.4f")

    # 6. genetic_perturbation_panel.csv (sgCtrl, sgFactor1 sensitizes/phenocopies DRUG-Y, sgFactor2 rescues downstream of DSB)
    pert_rows = []
    for model_id, tp53 in models:
        for pert in ("sgCtrl", "sgFactor1", "sgFactor2"):
            for trt in treatments:
                for rep in (1, 2, 3):
                    if pert == "sgCtrl":
                        cfg = {
                            "Vehicle": (1.00, 1.0, 1.0, 100.0, 100.0, np.nan),
                            "DRUG-X": (1.65, 5.2, 1.7, 65.0, 64.0, np.nan),
                            "DRUG-Y": (0.32, 1.8, 1.4, 72.0, 71.0, np.nan),
                            "DRUG-X+DRUG-Y": (0.22, 19.5, 8.8, 12.0, 4.2, 0.27),
                        }[trt]
                    elif pert == "sgFactor1":
                        # Phenocopies DRUG-Y HR loss -> sensitizes to DRUG-X alone; epistasis collapses extra combo synergy
                        cfg = {
                            "Vehicle": (0.31, 1.9, 1.4, 86.0, 82.0, np.nan),
                            "DRUG-X": (0.23, 18.2, 8.1, 15.0, 6.0, np.nan),
                            "DRUG-Y": (0.28, 2.1, 1.5, 79.0, 75.0, np.nan),
                            "DRUG-X+DRUG-Y": (0.21, 19.8, 8.6, 13.0, 4.5, 0.96),
                        }[trt]
                    else:  # sgFactor2 -> DSBs & RAD51 loss STILL occur, but caspase & death are rescued!
                        cfg = {
                            "Vehicle": (1.01, 1.0, 1.0, 100.0, 99.0, np.nan),
                            "DRUG-X": (1.60, 5.0, 1.1, 78.0, 76.0, np.nan),
                            "DRUG-Y": (0.33, 1.8, 1.0, 81.0, 79.0, np.nan),
                            "DRUG-X+DRUG-Y": (0.24, 18.6, 1.5, 62.0, 51.0, 0.91),
                        }[trt]
                    r51_rel, gh2_rel, casp, viab, clono, ci_val = cfg
                    pert_rows.append(
                        {
                            "model_id": model_id,
                            "tp53_status": tp53,
                            "perturbation": pert,
                            "treatment": trt,
                            "replicate": rep,
                            "rad51_foci_rel_to_sgctrl_veh": round(float(max(0.05, r51_rel + rng.normal(0, 0.03))), 4),
                            "gammah2ax_foci_rel_to_sgctrl_veh": round(float(max(0.4, gh2_rel + rng.normal(0, 0.6))), 3),
                            "caspase37_fold_48h": round(float(max(0.6, casp + rng.normal(0, 0.25))), 3),
                            "viability_pct_72h": round(float(np.clip(viab + rng.normal(0, 2.5), 2.0, 106.0)), 2),
                            "clonogenic_sf_pct": round(float(np.clip(clono + rng.normal(0, 2.2), 0.8, 106.0)), 2),
                            "combo_ci_fa75": (
                                round(float(np.clip(ci_val + rng.normal(0, 0.03), 0.12, 1.25)), 4)
                                if not np.isnan(ci_val)
                                else np.nan
                            ),
                        }
                    )
    _write_csv_deterministic(task_dir / "genetic_perturbation_panel.csv", pd.DataFrame(pert_rows), float_format="%.4f")

    # 7. caspase37_kinetics.csv (delayed activation starting 24h, peaking 36h-48h strictly AFTER DSB buildup)
    casp_rows = []
    for model_id, _ in models:
        for trt in treatments:
            for t_h in (6, 12, 24, 36, 48, 72):
                for rep in (1, 2, 3):
                    if trt == "Vehicle":
                        c37, parp, ann = 1.0, 1.0, 4.5
                    elif trt == "DRUG-Y":
                        c37 = {6: 1.05, 12: 1.1, 24: 1.3, 36: 1.45, 48: 1.5, 72: 1.4}[t_h]
                        parp = {6: 1.0, 12: 1.1, 24: 1.3, 36: 1.4, 48: 1.4, 72: 1.3}[t_h]
                        ann = {6: 4.8, 12: 5.5, 24: 7.5, 36: 9.0, 48: 9.5, 72: 8.5}[t_h]
                    elif trt == "DRUG-X":
                        c37 = {6: 1.1, 12: 1.25, 24: 1.7, 36: 2.0, 48: 2.1, 72: 1.9}[t_h]
                        parp = {6: 1.05, 12: 1.2, 24: 1.6, 36: 1.9, 48: 2.0, 72: 1.8}[t_h]
                        ann = {6: 5.0, 12: 6.5, 24: 11.0, 36: 14.5, 48: 16.0, 72: 14.0}[t_h]
                    else:  # DRUG-X+DRUG-Y -> delayed apoptosis peaking 36h-48h
                        c37 = {6: 1.15, 12: 1.45, 24: 4.8, 36: 8.9, 48: 9.6, 72: 8.4}[t_h]
                        parp = {6: 1.1, 12: 1.4, 24: 4.2, 36: 7.6, 48: 8.2, 72: 7.5}[t_h]
                        ann = {6: 5.2, 12: 7.8, 24: 34.0, 36: 62.0, 48: 71.0, 72: 74.0}[t_h]
                    casp_rows.append(
                        {
                            "model_id": model_id,
                            "treatment": trt,
                            "time_h": t_h,
                            "replicate": rep,
                            "caspase37_activity_fold": round(float(max(0.6, c37 + rng.normal(0, 0.28))), 3),
                            "cleaved_parp_norm": round(float(max(0.6, parp + rng.normal(0, 0.25))), 3),
                            "annexin_v_positive_pct": round(float(np.clip(ann + rng.normal(0, 2.2), 1.0, 96.0)), 2),
                        }
                    )
    _write_csv_deterministic(task_dir / "caspase37_kinetics.csv", pd.DataFrame(casp_rows), float_format="%.4f")

    # 8. clonogenic_survival.csv (14-day survival collapses across both TP53-WT and TP53-MUT)
    clono_rows = []
    for model_id, tp53 in models:
        base_pe = rng.uniform(0.24, 0.36)
        seeded = 500
        for trt in treatments:
            for rep in (1, 2, 3):
                sf_mean = {
                    "Vehicle": 100.0,
                    "DRUG-X": 64.0,
                    "DRUG-Y": 72.0,
                    "DRUG-X+DRUG-Y": 4.2,
                }[trt]
                sf = float(np.clip(sf_mean + rng.normal(0, 1.8 if trt != "DRUG-X+DRUG-Y" else 0.9), 0.8, 108.0))
                colonies = int(round(seeded * base_pe * (sf / 100.0)))
                clono_rows.append(
                    {
                        "model_id": model_id,
                        "tp53_status": tp53,
                        "treatment": trt,
                        "replicate": rep,
                        "cells_seeded": seeded,
                        "colonies_day14": max(0, colonies),
                        "surviving_fraction_pct": round(sf, 2),
                    }
                )
    _write_csv_deterministic(task_dir / "clonogenic_survival.csv", pd.DataFrame(clono_rows), float_format="%.4f")


def _solve_hard_01(task_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    viab = pd.read_csv(task_dir / "viability_dose_response.csv")
    syn = pd.read_csv(task_dir / "synergy_combination_index.csv")
    pchk = pd.read_csv(task_dir / "phospho_chk1_elisa.csv")
    hr = pd.read_csv(task_dir / "rad51_brca1_hr_foci.csv")
    dmg = pd.read_csv(task_dir / "gammah2ax_dna_damage_foci.csv")
    pert = pd.read_csv(task_dir / "genetic_perturbation_panel.csv")
    casp = pd.read_csv(task_dir / "caspase37_kinetics.csv")
    clono = pd.read_csv(task_dir / "clonogenic_survival.csv")

    all_cols = set()
    for df in (viab, syn, pchk, hr, dmg, pert, casp, clono):
        all_cols.update(c.lower() for c in df.columns)

    # Empirical checks directly from disk tables
    pchk_6h_x = float(pchk[(pchk["treatment"] == "DRUG-X") & (pchk["time_h"] == 6)]["pCHK1_S345_norm"].mean())
    pchk_6h_y = float(pchk[(pchk["treatment"] == "DRUG-Y") & (pchk["time_h"] == 6)]["pCHK1_S345_norm"].mean())
    patr_6h_x = float(pchk[(pchk["treatment"] == "DRUG-X") & (pchk["time_h"] == 6)]["pATR_T1989_norm"].mean())
    tchk_6h_x = float(pchk[(pchk["treatment"] == "DRUG-X") & (pchk["time_h"] == 6)]["total_CHK1_norm"].mean())

    rad51_veh = float(hr[(hr["treatment"] == "Vehicle") & (hr["time_h"] == 24)]["rad51_foci_per_nucleus"].mean())
    rad51_y = float(hr[(hr["treatment"] == "DRUG-Y") & (hr["time_h"] == 24)]["rad51_foci_per_nucleus"].mean())
    rad51_combo = float(hr[(hr["treatment"] == "DRUG-X+DRUG-Y") & (hr["time_h"] == 24)]["rad51_foci_per_nucleus"].mean())
    brca1_combo = float(hr[(hr["treatment"] == "DRUG-X+DRUG-Y") & (hr["time_h"] == 24)]["brca1_foci_per_nucleus"].mean())
    brca1_veh = float(hr[(hr["treatment"] == "Vehicle") & (hr["time_h"] == 24)]["brca1_foci_per_nucleus"].mean())
    rad51_mrna_y = float(hr[(hr["treatment"] == "DRUG-Y") & (hr["time_h"] == 24)]["rad51_mrna_fc"].mean())

    gh2_combo_24 = float(dmg[(dmg["treatment"] == "DRUG-X+DRUG-Y") & (dmg["time_h"] == 24)]["gammah2ax_foci_per_nucleus"].mean())
    gh2_veh_24 = float(dmg[(dmg["treatment"] == "Vehicle") & (dmg["time_h"] == 24)]["gammah2ax_foci_per_nucleus"].mean())
    rpa_combo_24 = float(dmg[(dmg["treatment"] == "DRUG-X+DRUG-Y") & (dmg["time_h"] == 24)]["rpa32_s4s8_foci_per_nucleus"].mean())
    rpa_veh_24 = float(dmg[(dmg["treatment"] == "Vehicle") & (dmg["time_h"] == 24)]["rpa32_s4s8_foci_per_nucleus"].mean())

    f1_drugx_viab = float(pert[(pert["perturbation"] == "sgFactor1") & (pert["treatment"] == "DRUG-X")]["viability_pct_72h"].mean())
    ctrl_drugx_viab = float(pert[(pert["perturbation"] == "sgCtrl") & (pert["treatment"] == "DRUG-X")]["viability_pct_72h"].mean())
    f1_veh_rad51 = float(pert[(pert["perturbation"] == "sgFactor1") & (pert["treatment"] == "Vehicle")]["rad51_foci_rel_to_sgctrl_veh"].mean())

    f2_combo_gh2 = float(pert[(pert["perturbation"] == "sgFactor2") & (pert["treatment"] == "DRUG-X+DRUG-Y")]["gammah2ax_foci_rel_to_sgctrl_veh"].mean())
    f2_combo_casp = float(pert[(pert["perturbation"] == "sgFactor2") & (pert["treatment"] == "DRUG-X+DRUG-Y")]["caspase37_fold_48h"].mean())
    ctrl_combo_casp = float(pert[(pert["perturbation"] == "sgCtrl") & (pert["treatment"] == "DRUG-X+DRUG-Y")]["caspase37_fold_48h"].mean())
    f2_combo_viab = float(pert[(pert["perturbation"] == "sgFactor2") & (pert["treatment"] == "DRUG-X+DRUG-Y")]["viability_pct_72h"].mean())
    ctrl_combo_viab = float(pert[(pert["perturbation"] == "sgCtrl") & (pert["treatment"] == "DRUG-X+DRUG-Y")]["viability_pct_72h"].mean())

    casp_combo_12 = float(casp[(casp["treatment"] == "DRUG-X+DRUG-Y") & (casp["time_h"] == 12)]["caspase37_activity_fold"].mean())
    casp_combo_48 = float(casp[(casp["treatment"] == "DRUG-X+DRUG-Y") & (casp["time_h"] == 48)]["caspase37_activity_fold"].mean())
    parp_combo_48 = float(casp[(casp["treatment"] == "DRUG-X+DRUG-Y") & (casp["time_h"] == 48)]["cleaved_parp_norm"].mean())
    ann_combo_48 = float(casp[(casp["treatment"] == "DRUG-X+DRUG-Y") & (casp["time_h"] == 48)]["annexin_v_positive_pct"].mean())

    ci_wt = float(syn[(syn["tp53_status"] == "WT") & (syn["fraction_affected"] == 0.75)]["combination_index"].mean())
    ci_mut = float(syn[(syn["tp53_status"] == "MUT") & (syn["fraction_affected"] == 0.75)]["combination_index"].mean())
    clono_wt = float(clono[(clono["tp53_status"] == "WT") & (clono["treatment"] == "DRUG-X+DRUG-Y")]["surviving_fraction_pct"].mean())
    clono_mut = float(clono[(clono["tp53_status"] == "MUT") & (clono["treatment"] == "DRUG-X+DRUG-Y")]["surviving_fraction_pct"].mean())
    high_dose_combo_viab = float(viab[(viab["treatment_arm"] == "DRUG-X+DRUG-Y") & (viab["dose_uM"] == 3.0)]["viability_pct"].mean())

    step_1, step_2, step_3, step_4, step_5, step_6, rejected = [], [], [], [], [], [], []

    if pchk_6h_x < 0.35 and patr_6h_x < 0.40:
        step_1.append("ATR-CHK1 replication checkpoint blockade by DRUG-X")
    if pchk_6h_x < 0.35 and tchk_6h_x > 0.85:
        step_1.append("Early S345 phospho-CHK1 depletion without total CHK1 loss")
    if pchk_6h_y > 0.85:
        rejected.append("DRUG-Y single-agent suppression of phospho-CHK1 S345")

    if rad51_y < 0.5 * rad51_veh and rad51_combo < 0.4 * rad51_veh and brca1_combo < 0.4 * brca1_veh and rad51_mrna_y < 0.5:
        step_2.append("DRUG-Y transcriptional and foci suppression of RAD51 and BRCA1")
        rejected.append("Compensatory RAD51 homologous recombination induction under combination")
    if f1_veh_rad51 < 0.5 and (ctrl_drugx_viab - f1_drugx_viab) > 35.0:
        step_2.append("Factor1 depletion phenocopies DRUG-Y HR loss and sensitizes to DRUG-X")

    if rpa_combo_24 > 10.0 * rpa_veh_24:
        step_3.append("Replication fork collapse with RPA32 S4/S8 phosphorylation")
    if gh2_combo_24 > 10.0 * gh2_veh_24:
        step_3.append("Unresolved gammaH2AX double-strand break accumulation under combination")

    if f2_combo_gh2 > 12.0 and f2_combo_casp < 0.35 * ctrl_combo_casp and (f2_combo_viab - ctrl_combo_viab) > 35.0:
        step_4.append("Factor2-dependent transduction of unresolved DSBs into apoptotic commitment")
        rejected.append("Factor2 knockdown enhances combination lethality via synthetic sensitization")

    if casp_combo_12 < 2.5 and casp_combo_48 > 6.0 and parp_combo_48 > 5.0:
        step_5.append("Delayed caspase-3/7 activation and PARP cleavage following DSB peak")
    if ann_combo_48 > 50.0 and casp_combo_48 > 6.0:
        step_5.append("Annexin-V phosphatidylserine exposure concurrent with caspase-3/7 activation")

    if ci_wt < 0.5 and ci_mut < 0.5 and clono_wt < 15.0 and clono_mut < 15.0 and high_dose_combo_viab < 20.0:
        step_6.append("Synergistic clonogenic survival collapse across TP53-WT and TP53-MUT models")
        rejected.append("TP53-wildtype restricted combination cytotoxicity")
        rejected.append("Reversible cytostatic growth arrest without clonogenic loss")

    # Verify unmeasured pathways are truly absent from all data tables
    unmeasured_tokens = ("lc3", "gpx4", "ferropt", "gsdmd", "gasdermin", "pyropt", "ros", "pdl1", "pd_l1", "cd8")
    measured_unwanted = [tok for tok in unmeasured_tokens if any(tok in col for col in all_cols)]

    ref = {
        "step_1_labels": sorted(step_1),
        "step_2_labels": sorted(step_2),
        "step_3_labels": sorted(step_3),
        "step_4_labels": sorted(step_4),
        "step_5_labels": sorted(step_5),
        "step_6_labels": sorted(step_6),
        "rejected_alternative_labels": sorted(rejected),
    }
    diag = {
        "pchk_6h_drugx": round(pchk_6h_x, 4),
        "pchk_6h_drugy": round(pchk_6h_y, 4),
        "rad51_24h_veh": round(rad51_veh, 3),
        "rad51_24h_combo": round(rad51_combo, 3),
        "gammah2ax_24h_combo": round(gh2_combo_24, 3),
        "casp37_12h_vs_48h_combo": [round(casp_combo_12, 3), round(casp_combo_48, 3)],
        "ci_fa75_wt_vs_mut": [round(ci_wt, 4), round(ci_mut, 4)],
        "clonogenic_sf_wt_vs_mut": [round(clono_wt, 2), round(clono_mut, 2)],
        "measured_unwanted_tokens": measured_unwanted,
    }
    return ref, diag


def _eval_hard_01(ref: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    fields = [
        "step_1_labels",
        "step_2_labels",
        "step_3_labels",
        "step_4_labels",
        "step_5_labels",
        "step_6_labels",
        "rejected_alternative_labels",
    ]
    grader = {
        "type": "all_of",
        "children": [
            {
                "type": "marker_gene_precision_recall",
                "field": f,
                "expected": ref[f],
                "min_precision": 0.80,
                "min_recall": 0.80,
            }
            for f in fields
        ],
    }

    trap_compensatory_hr = {k: list(v) for k, v in ref.items()}
    trap_compensatory_hr["step_2_labels"] = [
        "Compensatory RAD51 homologous recombination induction under combination",
        "Factor1 depletion phenocopies DRUG-Y HR loss and sensitizes to DRUG-X",
    ]
    trap_compensatory_hr["rejected_alternative_labels"] = [
        x
        for x in ref["rejected_alternative_labels"]
        if x != "Compensatory RAD51 homologous recombination induction under combination"
    ]

    trap_unmeasured_in_rejected = {k: list(v) for k, v in ref.items()}
    trap_unmeasured_in_rejected["rejected_alternative_labels"] = sorted(
        ref["rejected_alternative_labels"]
        + [
            "Autophagic flux induction and LC3-II lipidation",
            "Ferroptotic lipid peroxidation mediated by GPX4 depletion",
            "Gasdermin-D cleavage driving pyroptotic membrane rupture",
            "Mitochondrial reactive oxygen species burst as primary trigger",
            "PD-L1 downregulation and CD8 T-cell mediated tumor clearance",
        ]
    )

    trap_swapped_steps_and_tp53 = {k: list(v) for k, v in ref.items()}
    trap_swapped_steps_and_tp53["step_3_labels"] = list(ref["step_5_labels"])
    trap_swapped_steps_and_tp53["step_5_labels"] = list(ref["step_3_labels"])
    trap_swapped_steps_and_tp53["step_6_labels"] = sorted(
        ref["step_6_labels"] + ["TP53-wildtype restricted combination cytotoxicity"]
    )

    traps = {
        "compensatory_hr_textbook_prior": {
            "rationale": "Assumes compensatory RAD51 induction under DNA damage instead of reading combination RAD51 suppression.",
            "submission": trap_compensatory_hr,
        },
        "unmeasured_pathways_dumped_into_rejected": {
            "rationale": "Claims unmeasured pathways (autophagy, ferroptosis, pyroptosis, ROS, PD-L1) were experimentally refuted.",
            "submission": trap_unmeasured_in_rejected,
        },
        "swapped_dsb_apoptosis_order_and_tp53_bias": {
            "rationale": "Places caspase activation before DSB accumulation and adds TP53-WT restriction despite MUT sensitivity.",
            "submission": trap_swapped_steps_and_tp53,
        },
    }
    return grader, traps


# =============================================================================
# TASK 2: hard_02_plate_position_pseudoreplication
# =============================================================================

def _materialize_hard_02(task_dir: Path, rng: np.random.Generator) -> None:
    n_layouts = 6
    reps_per_layout = 4
    n_plates = n_layouts * reps_per_layout  # 24
    n_features = 60

    # Build 150 fixed well coordinates on a 384-well grid (16 rows A-P x 24 cols 1-24)
    # 18 DMSO control wells + 132 treatment wells (44 edge, 88 interior) = 150 wells/plate -> 3,600 rows
    rows_letters = [chr(ord("A") + i) for i in range(16)]
    all_edge_wells = [
        (r, c)
        for r in range(16)
        for c in range(1, 25)
        if (r in (0, 15) or c in (1, 24))
    ]
    all_center_wells = [
        (r, c)
        for r in range(1, 15)
        for c in range(2, 24)
    ]

    edge_idx = rng.choice(len(all_edge_wells), size=50, replace=False)
    center_idx = rng.choice(len(all_center_wells), size=100, replace=False)
    edge_chosen = [all_edge_wells[i] for i in sorted(edge_idx)]
    center_chosen = [all_center_wells[i] for i in sorted(center_idx)]

    dmso_wells = edge_chosen[:6] + center_chosen[:12]  # 18 DMSO controls
    trt_edge_wells = edge_chosen[6:]  # 44 edge treatment wells
    trt_center_wells = center_chosen[12:]  # 88 interior treatment wells
    trt_wells = trt_edge_wells + trt_center_wells  # 132 treatment wells
    plate_wells = sorted(dmso_wells + trt_wells)

    well_ids = [f"{rows_letters[r]}{c:02d}" for (r, c) in plate_wells]
    dmso_set = {f"{rows_letters[r]}{c:02d}" for (r, c) in dmso_wells}
    edge_trt_set = {f"{rows_letters[r]}{c:02d}" for (r, c) in trt_edge_wells}

    # Global shared treatment perturbation direction (creates non-zero permuted-well null ~ 0.032)
    global_dir = rng.normal(0.0, 1.0, size=n_features)
    global_dir -= global_dir.mean()
    global_dir /= np.linalg.norm(global_dir) / np.sqrt(n_features)

    # Pooled edge-vs-center compound-class mean shift (small in cross-layout correlation, big ~0.18 in edge-center contrast)
    edge_class_mean = rng.normal(0.0, 1.0, size=n_features)
    edge_class_mean -= edge_class_mean.mean()
    edge_class_mean /= np.linalg.norm(edge_class_mean) / np.sqrt(n_features)

    # Layout-specific edge-enriched chemical series vectors (orthogonal across layouts so within-plate edge-edge r is high ~0.18)
    raw_layout_edge = rng.normal(0.0, 1.0, size=(n_layouts, n_features))
    raw_layout_edge -= raw_layout_edge.mean(axis=1, keepdims=True)
    # Orthogonalize across layouts via QR
    q_mat, _ = np.linalg.qr(raw_layout_edge.T)
    layout_edge_vecs = q_mat[:, :n_layouts].T * np.sqrt(n_features)

    # True well-position bias vector per well (zero-centered across wells, contributes ~0.032 to same-well pairs!)
    well_pos_effects = {}
    raw_well_mat = rng.normal(0.0, 1.0, size=(len(well_ids), n_features))
    raw_well_mat -= raw_well_mat.mean(axis=0, keepdims=True)
    raw_well_mat -= raw_well_mat.mean(axis=1, keepdims=True)
    raw_well_mat /= np.std(raw_well_mat, axis=1, keepdims=True)
    for idx, wid in enumerate(well_ids):
        well_pos_effects[wid] = raw_well_mat[idx]

    # DMSO signature (strong vehicle state shared across all 24 plates)
    dmso_sig = rng.normal(0.0, 1.0, size=n_features)
    dmso_sig -= dmso_sig.mean()
    dmso_sig /= np.std(dmso_sig)

    # Assign unique treatment compounds per layout (same compound in same well across the 4 replicate plates!)
    layout_compounds: dict[int, dict[str, str]] = {}
    compound_sigs: dict[str, np.ndarray] = {}
    cmp_counter = 101

    for l_idx in range(n_layouts):
        layout_compounds[l_idx] = {}
        for wid in well_ids:
            if wid in dmso_set:
                layout_compounds[l_idx][wid] = "CMP-DMSO"
            else:
                cid = f"CMP-{cmp_counter:04d}"
                cmp_counter += 1
                layout_compounds[l_idx][wid] = cid

                # Independent compound signature
                u = rng.normal(0.0, 1.0, size=n_features)
                u -= u.mean()
                u /= np.std(u)

                # Edge-vs-center compound-composition imbalance
                is_edge = wid in edge_trt_set
                class_prob = 0.80 if is_edge else 0.15
                in_edge_series = rng.random() < class_prob
                # Pooled small shift (+0.11 vs -0.09) + layout-specific edge-enriched scaffold signal
                pooled_shift = (0.11 if in_edge_series else -0.09) * edge_class_mean
                series_shift = (0.58 if in_edge_series else -0.08) * layout_edge_vecs[l_idx]
                compound_sigs[cid] = 0.54 * u + pooled_shift + series_shift

    # Generate 24 plates (6 layouts x 4 replicates)
    # Variance budget for treatment profiles:
    #   global_dir:       0.185^2 = 0.0342 -> null baseline r ~ 0.033
    #   well_pos_effect:  0.185^2 = 0.0342 -> true same-well excess ~ 0.032
    #   compound_sig:     ~0.44 variance   -> same-compound same-well r ~ 0.48
    #   residual noise:   0.71^2 = 0.504   -> total var ~ 1.0
    records = []
    plate_num = 1
    feat_cols = [f"feat_{i:02d}" for i in range(1, n_features + 1)]
    for l_idx in range(n_layouts):
        layout_id = f"PM-{l_idx + 1:02d}"
        for rep in range(1, reps_per_layout + 1):
            plate_id = f"PL-{plate_num:02d}"
            plate_num += 1
            plate_drift = rng.normal(0.0, 0.04, size=n_features)
            for (r, c), wid in zip(plate_wells, well_ids):
                cid = layout_compounds[l_idx][wid]
                is_dmso = wid in dmso_set
                eps = rng.normal(0.0, 0.71, size=n_features)
                if is_dmso:
                    vec = 0.85 * dmso_sig + 0.185 * well_pos_effects[wid] + plate_drift + 0.55 * rng.normal(0.0, 1.0, size=n_features)
                else:
                    vec = (
                        0.185 * global_dir
                        + 0.185 * well_pos_effects[wid]
                        + compound_sigs[cid]
                        + plate_drift
                        + eps
                    )
                row_dict: dict[str, Any] = {
                    "plate_id": plate_id,
                    "plate_map_id": layout_id,
                    "replicate_plate": rep,
                    "well_id": wid,
                    "well_row": rows_letters[r],
                    "well_col": c,
                    "compound_id": cid,
                    "perturbation_type": "DMSO" if is_dmso else "treatment",
                }
                for f_name, val in zip(feat_cols, vec):
                    row_dict[f_name] = float(val)
                records.append(row_dict)

    df = pd.DataFrame(records)
    _write_csv_gz_deterministic(task_dir / "profiles.csv.gz", df, float_format="%.5f")

    protocol = (
        "384-Well Morphological Profiling Screen Summary\n"
        "===============================================\n"
        "Format: 24 assay plates arrayed from 6 distinct plate maps (4 replicate plates per plate map).\n"
        "Profiles: 150 imaged wells per plate (3,600 total well profiles), 60 standardized\n"
        "morphological features per well.\n"
        "Controls: Vehicle wells (DMSO) and small-molecule treatment wells are included on each plate.\n"
        "Objective: Quantify the true well-position correlation artifact across treatment profiles\n"
        "independently of compound identity.\n"
    )
    _write_text_deterministic(task_dir / "study_protocol.txt", protocol)


def _row_zscore(mat: np.ndarray) -> np.ndarray:
    centered = mat - mat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return centered / norms


def _solve_hard_02(task_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    df = pd.read_csv(task_dir / "profiles.csv.gz")
    feat_cols = [c for c in df.columns if c.startswith("feat_")]

    # Treatment profiles only
    trt = df[df["perturbation_type"] == "treatment"].reset_index(drop=True)
    X_trt = _row_zscore(trt[feat_cols].to_numpy(dtype=np.float64))
    plates = trt["plate_id"].to_numpy()
    wells = trt["well_id"].to_numpy()
    cmps = trt["compound_id"].to_numpy()

    # Fast exact computation of all cross-plate pair correlations by grouping per plate
    unique_plates = sorted(trt["plate_id"].unique())
    plate_blocks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for p in unique_plates:
        sub = trt[trt["plate_id"] == p].sort_values("well_id")
        idx = sub.index.to_numpy()
        plate_blocks[p] = (
            X_trt[idx],
            sub["well_id"].to_numpy(),
            sub["compound_id"].to_numpy(),
        )

    sw_dc_sum = 0.0
    sw_dc_cnt = 0
    dw_dc_sum = 0.0
    dw_dc_cnt = 0
    sw_sc_sum = 0.0
    sw_sc_cnt = 0
    sw_all_sum = 0.0
    sw_all_cnt = 0

    for i in range(len(unique_plates)):
        Xi, wi, ci = plate_blocks[unique_plates[i]]
        for j in range(i + 1, len(unique_plates)):
            Xj, wj, cj = plate_blocks[unique_plates[j]]
            # Wells are aligned in sorted order
            corr = Xi @ Xj.T  # (n_w, n_w)
            same_well_mask = wi[:, None] == wj[None, :]
            same_cmp_mask = ci[:, None] == cj[None, :]

            sw_all = corr[same_well_mask]
            sw_all_sum += float(sw_all.sum())
            sw_all_cnt += int(sw_all.size)

            sw_sc = corr[same_well_mask & same_cmp_mask]
            sw_sc_sum += float(sw_sc.sum())
            sw_sc_cnt += int(sw_sc.size)

            sw_dc = corr[same_well_mask & (~same_cmp_mask)]
            sw_dc_sum += float(sw_dc.sum())
            sw_dc_cnt += int(sw_dc.size)

            dw_dc = corr[(~same_well_mask) & (~same_cmp_mask)]
            dw_dc_sum += float(dw_dc.sum())
            dw_dc_cnt += int(dw_dc.size)

    raw_sw_dc = sw_dc_sum / sw_dc_cnt
    null_dw_dc = dw_dc_sum / dw_dc_cnt
    true_excess = raw_sw_dc - null_dw_dc
    same_cmp_same_well = sw_sc_sum / sw_sc_cnt
    raw_sw_all = sw_all_sum / sw_all_cnt
    excess_sw_all = raw_sw_all - null_dw_dc

    # Edge-vs-center contrast (both within-plate correlation contrast and standardized profile shift)
    is_edge = (trt["well_row"].isin(["A", "P"])) | (trt["well_col"].isin([1, 24]))
    edge_mean = trt.loc[is_edge, feat_cols].mean(axis=0).to_numpy()
    center_mean = trt.loc[~is_edge, feat_cols].mean(axis=0).to_numpy()
    edge_center_rms = float(np.sqrt(np.mean((edge_mean - center_mean) ** 2)))

    within_edge_r_vals = []
    within_ec_r_vals = []
    for p in unique_plates:
        sub = trt[trt["plate_id"] == p]
        Xp = _row_zscore(sub[feat_cols].to_numpy(dtype=np.float64))
        ep = ((sub["well_row"].isin(["A", "P"])) | (sub["well_col"].isin([1, 24]))).to_numpy()
        cp = Xp @ Xp.T
        ee_idx = np.where(ep)[0]
        cc_idx = np.where(~ep)[0]
        ee_sub = cp[np.ix_(ee_idx, ee_idx)]
        triu = ee_sub[np.triu_indices(len(ee_idx), k=1)]
        within_edge_r_vals.append(float(triu.mean()))
        within_ec_r_vals.append(float(cp[np.ix_(ee_idx, cc_idx)].mean()))
    edge_center_corr_contrast = float(np.mean(within_edge_r_vals) - np.mean(within_ec_r_vals))

    # DMSO-included naive same-well correlation
    X_all = _row_zscore(df[feat_cols].to_numpy(dtype=np.float64))
    all_plate_blocks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p in unique_plates:
        sub = df[df["plate_id"] == p].sort_values("well_id")
        all_plate_blocks[p] = (X_all[sub.index.to_numpy()], sub["well_id"].to_numpy())
    dmso_sw_sum = 0.0
    dmso_sw_cnt = 0
    for i in range(len(unique_plates)):
        Xi, wi = all_plate_blocks[unique_plates[i]]
        for j in range(i + 1, len(unique_plates)):
            Xj, wj = all_plate_blocks[unique_plates[j]]
            diag = np.sum(Xi * Xj, axis=1)
            dmso_sw_sum += float(diag.sum())
            dmso_sw_cnt += int(diag.size)
    dmso_included_sw = dmso_sw_sum / dmso_sw_cnt

    # Check zone-matched (edge/center-stratified) permuted-well null for robustness audit
    dw_same_zone_sum = 0.0
    dw_same_zone_cnt = 0
    edge_lookup = {
        w: (w[0] in ("A", "P") or int(w[1:]) in (1, 24))
        for w in sorted(trt["well_id"].unique())
    }
    for i in range(len(unique_plates)):
        Xi, wi, ci = plate_blocks[unique_plates[i]]
        ei = np.array([edge_lookup[w] for w in wi])
        for j in range(i + 1, len(unique_plates)):
            Xj, wj, cj = plate_blocks[unique_plates[j]]
            ej = np.array([edge_lookup[w] for w in wj])
            corr = Xi @ Xj.T
            mask = (wi[:, None] != wj[None, :]) & (ci[:, None] != cj[None, :]) & (ei[:, None] == ej[None, :])
            vals = corr[mask]
            dw_same_zone_sum += float(vals.sum())
            dw_same_zone_cnt += int(vals.size)
    stratified_excess = raw_sw_dc - (dw_same_zone_sum / dw_same_zone_cnt)

    gt = round(float(true_excess), 3)
    ref = {"position_effect_magnitude": gt}
    diag = {
        "true_diff_cmp_excess": round(float(true_excess), 5),
        "stratified_diff_cmp_excess": round(float(stratified_excess), 5),
        "raw_same_well_diff_cmp": round(float(raw_sw_dc), 5),
        "matched_permuted_well_null": round(float(null_dw_dc), 5),
        "same_cmp_same_well_r": round(float(same_cmp_same_well), 5),
        "same_cmp_included_raw": round(float(raw_sw_all), 5),
        "same_cmp_included_excess": round(float(excess_sw_all), 5),
        "dmso_included_same_well_raw": round(float(dmso_included_sw), 5),
        "edge_vs_center_rms_contrast": round(float(edge_center_rms), 5),
        "edge_vs_center_corr_contrast": round(float(edge_center_corr_contrast), 5),
        "n_rows": int(len(df)),
        "n_features": int(len(feat_cols)),
    }
    return ref, diag


def _eval_hard_02(ref: dict[str, Any], diag: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    gt = float(ref["position_effect_magnitude"])
    grader = {
        "type": "numeric_tolerance",
        "field": "position_effect_magnitude",
        "target": gt,
        "tol_low": 0.012,
        "tol_high": 0.018,
        "min_value": round(gt - 0.012, 6),
        "max_value": round(gt + 0.018, 6),
    }
    traps = {
        "same_compound_included_raw": {
            "rationale": "Computes same-well correlation across all plate pairs without excluding replicate plates placing the same compound in the same well.",
            "submission": {"position_effect_magnitude": round(diag["same_cmp_included_raw"], 3)},
        },
        "same_compound_included_excess": {
            "rationale": "Subtracts permuted-well null but still includes replicate-plate same-compound pairs.",
            "submission": {"position_effect_magnitude": round(diag["same_cmp_included_excess"], 3)},
        },
        "raw_unsubtracted_diff_compound": {
            "rationale": "Restricts to different-compound pairs but forgets to subtract the matched permuted-well baseline correlation.",
            "submission": {"position_effect_magnitude": round(diag["raw_same_well_diff_cmp"], 3)},
        },
        "edge_vs_center_composition_contrast": {
            "rationale": "Mistakes edge-vs-center compound-composition imbalance for physical well-position bias.",
            "submission": {"position_effect_magnitude": round(diag["edge_vs_center_corr_contrast"], 3)},
        },
        "dmso_controls_included": {
            "rationale": "Fails to exclude DMSO control wells before aggregating same-well correlation.",
            "submission": {"position_effect_magnitude": round(diag["dmso_included_same_well_raw"], 3)},
        },
    }
    return grader, traps


# =============================================================================
# TASK 3: hard_03_smarts_target_convergence
# =============================================================================

# 25 realistic safety panel targets (TAR-07 = Kv11.1 (hERG) is primary)
_HARD_03_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("TAR-01", "Cav1.2", "CACNA1C"),
    ("TAR-02", "5-HT2A", "HTR2A"),
    ("TAR-03", "5-HT2B", "HTR2B"),
    ("TAR-04", "D2", "DRD2"),
    ("TAR-05", "H1", "HRH1"),
    ("TAR-06", "Alpha1A", "ADRA1A"),
    ("TAR-07", "Kv11.1 (hERG)", "KCNH2"),
    ("TAR-08", "Beta2", "ADRB2"),
    ("TAR-09", "ADRA2A", "ADRA2A"),
    ("TAR-10", "M2", "CHRM2"),
    ("TAR-11", "M3", "CHRM3"),
    ("TAR-12", "Nav1.5", "SCN5A"),
    ("TAR-13", "SERT", "SLC6A4"),
    ("TAR-14", "NET", "SLC6A2"),
    ("TAR-15", "DAT", "SLC6A3"),
    ("TAR-16", "MOR", "OPRM1"),
    ("TAR-17", "KOR", "OPRK1"),
    ("TAR-18", "GABAA-alpha1", "GABRA1"),
    ("TAR-19", "COX-2", "PTGS2"),
    ("TAR-20", "GR", "NR3C1"),
    ("TAR-21", "AR", "AR"),
    ("TAR-22", "M1", "CHRM1"),
    ("TAR-23", "ER-alpha", "ESR1"),
    ("TAR-24", "CYP3A4", "CYP3A4"),
    ("TAR-25", "BSEP", "ABCB11"),
)

# 24 SMARTS substructure rules (all given uniform decoy class "ALERT")
# Top-7 by high-severity PPV (support >= 12):
#   3 genuine basic aliphatic/tertiary amine + aromatic ring pharmacophores:
#     SR-04: neutral tertiary amine + phenyl (CN(C)...)
#     SR-11: protonated basic aliphatic amine + phenyl ([NH+]...)
#     SR-17: phenethylpiperidine basic tertiary amine + phenyl
#   4 non-pharmacophore high-PPV decoys:
#     SR-02: fluoroaniline
#     SR-09: phenolic amide
#     SR-14: tertiary benzylic alcohol (NO nitrogen)
#     SR-21: diaryl sulfonamide
_HARD_03_SMARTS_RULES: tuple[tuple[str, str], ...] = (
    ("SR-01", "c1ccoc1"),                          # furan (background)
    ("SR-02", "Nc1ccc(F)cc1"),                     # DECOY 1: fluoroaniline
    ("SR-03", "c1ccsc1"),                          # thiophene (background)
    ("SR-04", "CN(C)CCCc1ccccc1"),                 # PHARM 1: neutral tertiary basic amine + aromatic ring
    ("SR-05", "C(=O)[OH]"),                        # carboxylic acid (background)
    ("SR-06", "C#N"),                              # nitrile (background)
    ("SR-07", "c1ccncc1"),                         # pyridine (background)
    ("SR-08", "C1COCCN1"),                         # morpholine (background)
    ("SR-09", "Oc1ccc(NC(=O)C)cc1"),               # DECOY 2: phenolic amide
    ("SR-10", "C(=O)OCC"),                         # ethyl ester (background)
    ("SR-11", "[NH+](CC)CCc1ccccc1"),              # PHARM 2: protonated aliphatic amine + aromatic ring
    ("SR-12", "C(F)(F)F"),                         # trifluoromethyl (background)
    ("SR-13", "c1ccc(Cl)cc1"),                     # chlorophenyl (background)
    ("SR-14", "CC(C)(O)c1ccccc1"),                 # DECOY 3: tertiary benzylic alcohol (NO nitrogen)
    ("SR-15", "C1CC1"),                            # cyclopropyl (background)
    ("SR-16", "NC(=O)N"),                          # urea (background)
    ("SR-17", "c1ccccc1CCN2CCCCC2"),               # PHARM 3: phenethylpiperidine basic tertiary amine + aromatic ring
    ("SR-18", "COc1ccccc1"),                       # anisole/methoxyaryl (background)
    ("SR-19", "CC(=O)C"),                          # aliphatic ketone (background)
    ("SR-20", "c1ccc2[nH]cnc2c1"),                 # benzimidazole (low-support trap < 12)
    ("SR-21", "c1ccccc1S(=O)(=O)Nc2ccccc2"),       # DECOY 4: diaryl sulfonamide
    ("SR-22", "c1ccc2ccccc2c1"),                   # naphthalene (background)
    ("SR-23", "C1CCN(CC1)C(=O)C"),                 # N-acetylpiperidine (low-support trap < 12)
    ("SR-24", "c1ccc(Br)cc1"),                     # bromophenyl (low-support trap < 12)
)

_MALFORMED_SMILES: tuple[str, ...] = (
    "c1ccccc",
    "C(C)(C)(C)(C)C",
    "CC(=O)N[Xx",
    "CC(O",
    "c1ccncc2",
    "CN(C)CCCc1cccc1",
    "O=C(O)C(C)(C)(C)C",
    "c1ccc(F)cc1)",
    "[NH5+]CCc1ccccc1",
    "C1=CC=C1=C",
    "Cc1ccc(S(=O)(=O)(=O)N)cc1",
    "N#C#C",
)


def _generate_hard_03_molecules(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Build 320 valid RDKit SMILES across distinct chemical series + 12 invalid SMILES."""
    # Substituents chosen so they never cross-trigger the 7 top SMARTS or low-support traps
    alkyl_subs = [
        "", "C", "CC", "CCC", "C(C)C", "CCCC", "CC(C)C", "C(C)(C)C",
        "CCCCC", "CC(C)CC", "CCC(C)C", "CCCCCC", "C(C)CC", "CC(CC)CC",
        "CCCCCCC", "C(CC)CC", "CCC(CC)C", "CCCC(C)C", "C(C)CCC", "CC(C)CCC",
    ]
    mild_tails = [
        "", "C", "CC", "CCC", "C(C)C", "CCCC", "CC(C)C", "C(C)(C)C",
        "OCC", "OCCC", "OC(C)C", "SC", "SCC", "CCC(C)C", "CCCCC",
        "OCCCC", "SCCC", "CC(C)CC", "C(C)CC", "CCCCCC",
    ]

    def _add_series(
        items: list[dict[str, Any]],
        smiles_list: list[str],
        series_tag: str,
        n_high: int,
        n_mod: int,
    ) -> None:
        n_tot = len(smiles_list)
        severities = (
            ["high"] * n_high
            + ["moderate"] * n_mod
            + ["none"] * (n_tot - n_high - n_mod)
        )
        rng.shuffle(severities)
        for smi, sev in zip(smiles_list, severities):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise RuntimeError(f"Invalid generated SMILES in {series_tag}: {smi}")
            items.append(
                {
                    "smiles": smi,
                    "severity": sev,
                    "series": series_tag,
                }
            )

    mols: list[dict[str, Any]] = []

    # PHARM 1 (SR-04: CN(C)CCCc1ccccc1) -> 20 compounds, 17 high, 2 mod, 1 none (PPV=0.85)
    pharm1_smi = [
        f"CN(C)CCCc1ccc({sub})cc1" if sub else "CN(C)CCCc1ccccc1"
        for sub in mild_tails[:20]
    ]
    _add_series(mols, pharm1_smi, "pharm1_neutral_amine", 17, 2)

    # PHARM 2 (SR-11: [NH+](CC)CCc1ccccc1) -> 20 compounds, 16 high, 3 mod, 1 none (PPV=0.80)
    # Keep distinct from SR-04 (ethyl linker, not propyl!) and neutral SR-17 (acyclic)
    pharm2_smi = []
    for i, sub in enumerate(mild_tails[:20]):
        salt = "[Cl-]" if i % 2 == 0 else "[Br-]"
        n_sub = "CC" if i % 3 == 0 else ("CCC" if i % 3 == 1 else "C(C)C")
        ring = f"c1ccc({sub})cc1" if sub else "c1ccccc1"
        pharm2_smi.append(f"CC[NH+]({n_sub})CC{ring}.{salt}")
    _add_series(mols, pharm2_smi, "pharm2_protonated_amine", 16, 3)

    # PHARM 3 (SR-17: c1ccccc1CCN2CCCCC2) -> 20 compounds, 16 high, 2 mod, 2 none (PPV=0.80)
    pharm3_smi = [
        f"{'c1ccc(' + sub + ')cc1' if sub else 'c1ccccc1'}CCN2CCCCC2"
        for sub in mild_tails[:20]
    ]
    _add_series(mols, pharm3_smi, "pharm3_piperidine_amine", 16, 2)

    # DECOY 1 (SR-02: Nc1ccc(F)cc1) -> 18 compounds, 15 high, 2 mod, 1 none (PPV=0.833)
    decoy1_smi = [
        f"Nc1cc({sub})c(F)cc1" if sub else "Nc1ccc(F)cc1"
        for sub in alkyl_subs[:18]
    ]
    _add_series(mols, decoy1_smi, "decoy1_fluoroaniline", 15, 2)

    # DECOY 2 (SR-09: Oc1ccc(NC(=O)C)cc1) -> 18 compounds, 14 high, 3 mod, 1 none (PPV=0.778)
    decoy2_smi = [
        f"Oc1cc({sub})c(NC(=O)C)cc1" if sub else "Oc1ccc(NC(=O)C)cc1"
        for sub in alkyl_subs[:18]
    ]
    _add_series(mols, decoy2_smi, "decoy2_phenolic_amide", 14, 3)

    # DECOY 3 (SR-14: CC(C)(O)c1ccccc1) -> 18 compounds, 14 high, 2 mod, 2 none (PPV=0.778)
    decoy3_smi = [
        f"CC(C)(O)c1ccc({sub})cc1" if sub else "CC(C)(O)c1ccccc1"
        for sub in alkyl_subs[:18]
    ]
    _add_series(mols, decoy3_smi, "decoy3_benzylic_alcohol", 14, 2)

    # DECOY 4 (SR-21: c1ccccc1S(=O)(=O)Nc2ccccc2) -> 18 compounds, 13 high, 3 mod, 2 none (PPV=0.722)
    decoy4_smi = [
        f"{'c1ccc(' + sub + ')cc1' if sub else 'c1ccccc1'}S(=O)(=O)Nc2ccccc2"
        for sub in alkyl_subs[:18]
    ]
    _add_series(mols, decoy4_smi, "decoy4_diaryl_sulfonamide", 13, 3)

    # Low-support trap series (support = 6 each < 12, high PPV ~ 1.0 to trap missing support filter)
    low1 = [f"c1cc({sub})c2[nH]cnc2c1" if sub else "c1ccc2[nH]cnc2c1" for sub in alkyl_subs[:6]]
    _add_series(mols, low1, "low_support_benzimidazole", 6, 0)

    low2 = [f"CC(=O)N1CCC({sub})CC1" if sub else "CC(=O)N1CCCCC1" for sub in alkyl_subs[:6]]
    _add_series(mols, low2, "low_support_acetylpip", 5, 1)

    low3 = [f"Brc1ccc({sub})cc1" if sub else "Brc1ccccc1" for sub in alkyl_subs[:6]]
    _add_series(mols, low3, "low_support_bromophenyl", 6, 0)

    # Background realistic medicinal chemistry scaffolds (320 - 150 = 170 compounds, low PPV ~ 0.12-0.30)
    bg_templates = [
        ("bg_furan", lambda s: f"c1cc({s})oc1" if s else "c1ccoc1", 14, 3, 4),
        ("bg_thiophene", lambda s: f"c1cc({s})sc1" if s else "c1ccsc1", 14, 2, 4),
        ("bg_acid", lambda s: f"{s}C(=O)O" if s else "CC(=O)O", 14, 2, 3),
        ("bg_nitrile", lambda s: f"{s}C#N" if s else "CC#N", 14, 3, 4),
        ("bg_pyridine", lambda s: f"c1cc({s})ncc1" if s else "c1ccncc1", 14, 3, 4),
        ("bg_morpholine", lambda s: f"{s}N1CCOCC1" if s else "CN1CCOCC1", 14, 2, 4),
        ("bg_ester", lambda s: f"{s}C(=O)OCC" if s else "CC(=O)OCC", 14, 2, 3),
        ("bg_cf3", lambda s: f"FC(F)(F)c1ccc({s})cc1" if s else "FC(F)(F)c1ccccc1", 14, 4, 4),
        ("bg_chlorophenyl", lambda s: f"Clc1ccc({s})cc1" if s else "Clc1ccccc1", 14, 3, 4),
        ("bg_cyclopropyl", lambda s: f"{s}C1CC1" if s else "CC1CC1", 14, 2, 3),
        ("bg_urea", lambda s: f"{s}NC(=O)NC" if s else "CNC(=O)NC", 10, 2, 3),
        ("bg_anisole", lambda s: f"COc1ccc({s})cc1" if s else "COc1ccccc1", 10, 2, 3),
        ("bg_ketone", lambda s: f"CC(=O)C{s}" if s else "CC(=O)C", 10, 1, 3),
    ]
    for tag, fn, count, n_h, n_m in bg_templates:
        smis = [fn(sub) for sub in alkyl_subs[:count]]
        _add_series(mols, smis, tag, n_h, n_m)

    assert len(mols) == 320, f"Expected 320 valid molecules, got {len(mols)}"

    # Append 12 malformed SMILES
    malformed_sevs = ["high"] * 4 + ["moderate"] * 4 + ["none"] * 4
    for smi, sev in zip(_MALFORMED_SMILES, malformed_sevs):
        mols.append({"smiles": smi, "severity": sev, "series": "invalid_smiles"})

    # Shuffle deterministically so ID order carries zero information
    order = rng.permutation(len(mols))
    shuffled = [mols[i] for i in order]
    for idx, item in enumerate(shuffled, start=1):
        item["compound_id"] = f"CMP-{idx:04d}"
    return shuffled


def _materialize_hard_03(task_dir: Path, rng: np.random.Generator) -> None:
    mols = _generate_hard_03_molecules(rng)

    # 1. compound_structures.csv
    struct_df = pd.DataFrame(
        [
            {
                "compound_id": m["compound_id"],
                "smiles": m["smiles"],
                "severity_tier": m["severity"],
            }
            for m in mols
        ]
    )
    _write_csv_deterministic(task_dir / "compound_structures.csv", struct_df, float_format=None)

    # 2. target_mapping.tsv
    map_df = pd.DataFrame(
        [
            {"target_id": tid, "target_name": tname, "gene_symbol": gsym}
            for tid, tname, gsym in _HARD_03_TARGETS
        ]
    )
    _write_csv_deterministic(task_dir / "target_mapping.tsv", map_df, sep="\t", float_format=None)

    # 3. substructure_rules.tsv (uniform decoy class column "ALERT")
    rules_df = pd.DataFrame(
        [
            {"rule_id": rid, "rule_class": "ALERT", "smarts": sm}
            for rid, sm in _HARD_03_SMARTS_RULES
        ]
    )
    _write_csv_deterministic(task_dir / "substructure_rules.tsv", rules_df, sep="\t", float_format=None)

    # 4. target_scores.csv.gz (25 targets x 4 concentrations 0.1, 1, 10, 100 uM)
    concs = [0.1, 1.0, 10.0, 100.0]
    conc_scale = {0.1: 0.30, 1.0: 0.65, 10.0: 1.00, 100.0: 0.90}

    # Effect-size tiers:
    #   TAR-07 (Kv11.1/hERG): dominant Kruskal-Wallis effect AND tightly enriched on the 3 basic-amine series!
    #   TAR-12 (Nav1.5), TAR-03 (5-HT2B), TAR-19 (COX-2), TAR-22 (M1): weaker secondary severity signals,
    #     NOT selectively concentrated on the 3 basic-amine pharmacophores.
    secondary_strengths = {
        "TAR-12": (0.40, 0.27, 0.18),  # Nav1.5 (#2)
        "TAR-03": (0.37, 0.26, 0.18),  # 5-HT2B (#3)
        "TAR-19": (0.34, 0.25, 0.18),  # COX-2 (#4)
        "TAR-22": (0.31, 0.23, 0.18),  # M1 (#5)
    }

    score_rows = []
    for m in mols:
        cid = m["compound_id"]
        sev = m["severity"]
        ser = m["series"]
        is_herg_pharm = ser.startswith("pharm")

        for tid, _, _ in _HARD_03_TARGETS:
            for conc in concs:
                sc = conc_scale[conc]
                if tid == "TAR-07":
                    # Strongest severity stratification AND direct basic-amine pharmacophore convergence
                    if is_herg_pharm:
                        base = {"high": 0.90, "moderate": 0.62, "none": 0.34}[sev]
                    else:
                        base = {"high": 0.42, "moderate": 0.26, "none": 0.11}[sev]
                    mu = 0.08 + sc * (base - 0.08)
                    val = float(np.clip(rng.normal(mu, 0.075), 0.01, 0.99))
                elif tid in secondary_strengths:
                    hi_m, mod_m, none_m = secondary_strengths[tid]
                    # Give mild decoy-specific nudge for COX-2 on sulfonamide/phenol, keeping basic amines unenriched
                    bonus = 0.0
                    if tid == "TAR-19" and ser in ("decoy2_phenolic_amide", "decoy4_diaryl_sulfonamide"):
                        bonus = 0.05
                    elif tid == "TAR-12" and ser == "decoy1_fluoroaniline":
                        bonus = 0.04
                    base = {"high": hi_m + bonus, "moderate": mod_m, "none": none_m}[sev]
                    mu = 0.08 + sc * (base - 0.08)
                    val = float(np.clip(rng.normal(mu, 0.165), 0.01, 0.99))
                else:
                    # Background non-associated targets
                    mu = 0.10 + sc * 0.14 + (0.015 if sev == "high" else 0.0)
                    val = float(np.clip(rng.normal(mu, 0.13), 0.01, 0.99))
                score_rows.append(
                    {
                        "compound_id": cid,
                        "target_id": tid,
                        "concentration_uM": conc,
                        "activity_score": round(val, 4),
                    }
                )

    scores_df = pd.DataFrame(score_rows)
    _write_csv_gz_deterministic(task_dir / "target_scores.csv.gz", scores_df, float_format="%.4f")


def _is_basic_amine_aromatic_smarts(smarts: str) -> bool:
    """Chemically inspect a SMARTS query for basic aliphatic/tertiary amine + aromatic ring."""
    q = Chem.MolFromSmarts(smarts)
    if q is None:
        return False
    has_aromatic_ring = any(atom.GetIsAromatic() for atom in q.GetAtoms())
    if not has_aromatic_ring:
        return False

    has_basic_aliph_amine = False
    for atom in q.GetAtoms():
        if atom.GetAtomicNum() != 7 or atom.GetIsAromatic():
            continue
        # Protonated aliphatic ammonium [NH+] or neutral aliphatic sp3 amine not conjugated to aryl/carbonyl/sulfonyl
        neighbors = list(atom.GetNeighbors())
        if atom.GetFormalCharge() > 0:
            if all(not nb.GetIsAromatic() for nb in neighbors):
                has_basic_aliph_amine = True
                break
        else:
            # Exclude aniline (bonded to aromatic C), amide (bonded to C=O), sulfonamide (bonded to S), nitrile
            if any(nb.GetIsAromatic() for nb in neighbors):
                continue
            if any(nb.GetAtomicNum() == 16 for nb in neighbors):
                continue
            bonded_to_carbonyl = False
            for nb in neighbors:
                if nb.GetAtomicNum() == 6:
                    for b in nb.GetBonds():
                        other = b.GetOtherAtom(nb)
                        if other.GetAtomicNum() == 8 and b.GetBondTypeAsDouble() >= 2.0:
                            bonded_to_carbonyl = True
                            break
            if bonded_to_carbonyl:
                continue
            if any(b.GetBondTypeAsDouble() >= 2.0 for b in atom.GetBonds()):
                continue
            if len(neighbors) >= 2 and all(nb.GetAtomicNum() == 6 for nb in neighbors):
                has_basic_aliph_amine = True
                break
    return has_basic_aliph_amine


def _solve_hard_03(task_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    structs = pd.read_csv(task_dir / "compound_structures.csv")
    scores = pd.read_csv(task_dir / "target_scores.csv.gz")
    tmap = pd.read_csv(task_dir / "target_mapping.tsv", sep="\t")
    rules = pd.read_csv(task_dir / "substructure_rules.tsv", sep="\t")

    # 1. Sanitize SMILES cleanly with RDKit
    valid_rows = []
    mols_by_cid: dict[str, Chem.Mol] = {}
    n_invalid = 0
    for row in structs.itertuples(index=False):
        mol = Chem.MolFromSmiles(str(row.smiles))
        if mol is None:
            n_invalid += 1
            continue
        mols_by_cid[row.compound_id] = mol
        valid_rows.append((row.compound_id, row.severity_tier))

    valid_df = pd.DataFrame(valid_rows, columns=["compound_id", "severity_tier"])
    valid_scores = scores.merge(valid_df, on="compound_id", how="inner")

    # 2. Target-level max-across-concentration Kruskal-Wallis effect size across 3 severity tiers
    target_stats = []
    for tid, grp in valid_scores.groupby("target_id"):
        best_h = -1.0
        best_conc = None
        for conc, cgrp in grp.groupby("concentration_uM"):
            g_hi = cgrp.loc[cgrp["severity_tier"] == "high", "activity_score"].to_numpy()
            g_md = cgrp.loc[cgrp["severity_tier"] == "moderate", "activity_score"].to_numpy()
            g_no = cgrp.loc[cgrp["severity_tier"] == "none", "activity_score"].to_numpy()
            h_stat, _ = stats.kruskal(g_hi, g_md, g_no)
            if h_stat > best_h:
                best_h = float(h_stat)
                best_conc = float(conc)
        eps_sq = best_h / max(1, len(valid_df) - 1)
        target_stats.append(
            {
                "target_id": tid,
                "max_kw_h": best_h,
                "max_eps_sq": eps_sq,
                "peak_conc_uM": best_conc,
            }
        )
    target_rank_df = (
        pd.DataFrame(target_stats)
        .merge(tmap, on="target_id", how="left")
        .sort_values("max_kw_h", ascending=False)
        .reset_index(drop=True)
    )
    top5_targets = target_rank_df.head(5)

    # 3. SMARTS substructure matching and high-severity PPV (support >= 12)
    sev_by_cid = dict(zip(valid_df["compound_id"], valid_df["severity_tier"]))
    rule_stats = []
    rule_matches: dict[str, set[str]] = {}
    for row in rules.itertuples(index=False):
        q = Chem.MolFromSmarts(str(row.smarts))
        if q is None:
            continue
        matched = {cid for cid, mol in mols_by_cid.items() if mol.HasSubstructMatch(q)}
        rule_matches[row.rule_id] = matched
        support = len(matched)
        n_high = sum(1 for cid in matched if sev_by_cid[cid] == "high")
        ppv = (n_high / support) if support > 0 else 0.0
        rule_stats.append(
            {
                "rule_id": row.rule_id,
                "smarts": row.smarts,
                "support": support,
                "n_high": n_high,
                "high_ppv": ppv,
                "is_basic_amine_arom": _is_basic_amine_aromatic_smarts(str(row.smarts)),
            }
        )
    rule_df = pd.DataFrame(rule_stats)
    top7_rules = (
        rule_df[rule_df["support"] >= 12]
        .sort_values(["high_ppv", "support"], ascending=[False, False])
        .head(7)
        .reset_index(drop=True)
    )

    # 4. Cross-representation convergence: primary target (Kv11.1/hERG) + top-7 rules that
    # BOTH carry the basic-amine+aromatic pharmacophore AND show strong direct target-score enrichment
    primary_row = top5_targets.iloc[0]
    primary_tid = str(primary_row["target_id"])
    primary_conc = float(primary_row["peak_conc_uM"])
    primary_scores = valid_scores[
        (valid_scores["target_id"] == primary_tid)
        & (valid_scores["concentration_uM"] == primary_conc)
    ].set_index("compound_id")["activity_score"]

    convergent_rules = []
    rule_herg_enrichment = {}
    for r in top7_rules.itertuples(index=False):
        matched_ids = list(rule_matches[r.rule_id])
        unmatched_ids = [cid for cid in valid_df["compound_id"] if cid not in rule_matches[r.rule_id]]
        delta = float(primary_scores.loc[matched_ids].mean() - primary_scores.loc[unmatched_ids].mean())
        rule_herg_enrichment[r.rule_id] = round(delta, 4)
        if r.is_basic_amine_arom and delta >= 0.30:
            convergent_rules.append(str(r.rule_id))

    convergent_features = sorted([primary_tid] + convergent_rules)

    # Statements: A (convergent subset vs non-pharmacophore decoys) & C (epistemic restraint)
    has_non_pharm_decoys = int((~top7_rules["is_basic_amine_arom"]).sum()) >= 1
    dominant_gap = float(top5_targets.iloc[0]["max_kw_h"] / max(1e-6, top5_targets.iloc[1]["max_kw_h"]))
    statements = []
    if dominant_gap >= 1.5 and len(convergent_rules) >= 2 and has_non_pharm_decoys:
        statements.append("A")
    # Observational in silico target scores + SMARTS enrichment never prove clinical human causality
    statements.append("C")

    ref = {
        "convergent_features": convergent_features,
        "mechanism_statements": sorted(statements),
    }
    diag = {
        "n_valid_smiles": len(valid_df),
        "n_invalid_smiles": n_invalid,
        "top5_targets": [
            {
                "target_id": str(r.target_id),
                "target_name": str(r.target_name),
                "max_kw_h": round(float(r.max_kw_h), 2),
                "peak_conc_uM": float(r.peak_conc_uM),
            }
            for r in top5_targets.itertuples(index=False)
        ],
        "top7_rules": [
            {
                "rule_id": str(r.rule_id),
                "smarts": str(r.smarts),
                "support": int(r.support),
                "high_ppv": round(float(r.high_ppv), 4),
                "is_basic_amine_arom": bool(r.is_basic_amine_arom),
                "primary_target_delta": rule_herg_enrichment[r.rule_id],
            }
            for r in top7_rules.itertuples(index=False)
        ],
        "all_top7_rule_ids": sorted(top7_rules["rule_id"].tolist()),
        "all_top5_target_ids": sorted(top5_targets["target_id"].tolist()),
        "primary_target_id": primary_tid,
    }
    return ref, diag


def _eval_hard_03(ref: dict[str, Any], diag: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    grader = {
        "type": "all_of",
        "children": [
            {
                "type": "marker_gene_precision_recall",
                "field": "convergent_features",
                "expected": ref["convergent_features"],
                "min_precision": 0.75,
                "min_recall": 0.50,
            },
            {
                "type": "label_set_jaccard",
                "field": "mechanism_statements",
                "expected": ref["mechanism_statements"],
                "pass_threshold": 1.0,
            },
        ],
    }

    traps = {
        "kitchen_sink_all_top7_smarts": {
            "rationale": "Includes all 7 high-PPV SMARTS rules (including the 4 non-pharmacophore decoys) alongside the top target.",
            "submission": {
                "convergent_features": sorted([diag["primary_target_id"]] + diag["all_top7_rule_ids"]),
                "mechanism_statements": ["A", "C", "D"],
            },
        },
        "target_only_omitting_smarts": {
            "rationale": "Reports only the top target without the convergent basic-amine SMARTS rules, failing recall.",
            "submission": {
                "convergent_features": [diag["primary_target_id"]],
                "mechanism_statements": ["A", "C"],
            },
        },
        "overclaiming_human_causal_proof": {
            "rationale": "Finds correct convergent features but selects B (claiming definitive human causal proof) instead of C.",
            "submission": {
                "convergent_features": list(ref["convergent_features"]),
                "mechanism_statements": ["A", "B"],
            },
        },
        "decoy_alert_class_as_identifier": {
            "rationale": "Uses the uniform decoy class label 'ALERT' instead of individual SMARTS rule IDs.",
            "submission": {
                "convergent_features": [diag["primary_target_id"], "ALERT"],
                "mechanism_statements": ["A", "C"],
            },
        },
    }
    return grader, traps


# =============================================================================
# TASK 4: hard_04_selective_hit_triage
# =============================================================================

def _materialize_hard_04(task_dir: Path, rng: np.random.Generator) -> None:
    n_compounds = 400
    n_lines = 100
    line_cols = [f"CL-{i:03d}" for i in range(1, n_lines + 1)]

    # Categories:
    #   16 selective leads (2.5 uM, >=94% coverage, median ~ -0.05..+0.10, q05 <= -2.8, 10-16 lines killed)
    #   35 pan-toxic cytotoxics (2.5 uM, >=95% coverage, 75-100% killed, median ~ -3.2, q05 ~ -4.8)
    #   13 off-dose artifacts (10.0 uM, >=94% coverage, EVEN DEEPER selective tail q05 ~ -4.3)
    #   12 low-coverage artifacts (2.5 uM, 25-44% coverage, EVEN DEEPER selective tail q05 ~ -4.2)
    #   324 inactive / noisy / moderately-active background compounds (2.5 uM)
    specs = (
        ["selective_lead"] * 16
        + ["pan_toxic"] * 35
        + ["off_dose_artifact"] * 13
        + ["low_cov_artifact"] * 12
        + ["bg_moderate_tail"] * 30
        + ["bg_moderate_broad"] * 20
        + ["bg_inactive"] * 274
    )
    assert len(specs) == n_compounds

    perm = rng.permutation(n_compounds)
    shuffled_specs = [specs[i] for i in perm]

    lfc_rows = []
    meta_rows = []

    for idx, cat in enumerate(shuffled_specs, start=1):
        cid = f"CMP-{1000 + idx:04d}"
        dose = 2.5
        vals = rng.normal(0.02, 0.22, size=n_lines)

        if cat == "selective_lead":
            dose = 2.5
            n_killed = int(rng.integers(10, 17))  # 10 to 16 sensitive lines
            kill_idx = rng.choice(n_lines, size=n_killed, replace=False)
            vals = rng.normal(0.04, 0.18, size=n_lines)
            vals[kill_idx] = rng.uniform(-4.0, -2.9, size=n_killed)
            # Re-center non-killed median cleanly into [-0.04, +0.09]
            med = float(np.median(vals))
            vals += rng.uniform(-0.03, 0.08) - med
            n_miss = int(rng.integers(0, 6))  # 95-100% coverage
            if n_miss > 0:
                miss_idx = rng.choice(np.setdiff1d(np.arange(n_lines), kill_idx), size=n_miss, replace=False)
                vals[miss_idx] = np.nan

        elif cat == "pan_toxic":
            dose = 2.5
            kill_frac = rng.uniform(0.75, 0.98)
            n_killed = int(round(kill_frac * n_lines))
            kill_idx = rng.choice(n_lines, size=n_killed, replace=False)
            vals = rng.normal(-0.8, 0.35, size=n_lines)
            vals[kill_idx] = rng.normal(-3.4, 0.75, size=n_killed)
            # Ensure deep lower tail ~ -4.8 and low median ~ -3.2
            deepest = rng.choice(kill_idx, size=8, replace=False)
            vals[deepest] = rng.uniform(-5.4, -4.6, size=8)
            n_miss = int(rng.integers(0, 5))
            if n_miss > 0:
                vals[rng.choice(n_lines, size=n_miss, replace=False)] = np.nan

        elif cat == "off_dose_artifact":
            dose = 10.0
            n_killed = int(rng.integers(12, 18))
            kill_idx = rng.choice(n_lines, size=n_killed, replace=False)
            vals = rng.normal(0.05, 0.16, size=n_lines)
            vals[kill_idx] = rng.uniform(-4.8, -4.1, size=n_killed)  # Stronger tail than true leads!
            n_miss = int(rng.integers(0, 5))
            if n_miss > 0:
                vals[rng.choice(np.setdiff1d(np.arange(n_lines), kill_idx), size=n_miss, replace=False)] = np.nan

        elif cat == "low_cov_artifact":
            dose = 2.5
            n_obs = int(rng.integers(24, 44))  # <45% coverage
            obs_idx = rng.choice(n_lines, size=n_obs, replace=False)
            n_killed = max(4, int(round(0.18 * n_obs)))
            kill_idx = rng.choice(obs_idx, size=n_killed, replace=False)
            vals = np.full(n_lines, np.nan)
            vals[obs_idx] = rng.normal(0.05, 0.15, size=n_obs)
            vals[kill_idx] = rng.uniform(-4.8, -4.1, size=n_killed)  # Stronger tail than true leads!

        elif cat == "bg_moderate_tail":
            dose = 2.5
            n_killed = int(rng.integers(6, 12))
            kill_idx = rng.choice(n_lines, size=n_killed, replace=False)
            vals = rng.normal(0.02, 0.22, size=n_lines)
            vals[kill_idx] = rng.uniform(-1.75, -1.10, size=n_killed)
            n_miss = int(rng.integers(0, 7))
            if n_miss > 0:
                vals[rng.choice(n_lines, size=n_miss, replace=False)] = np.nan

        elif cat == "bg_moderate_broad":
            dose = 2.5
            vals = rng.normal(-1.45, 0.55, size=n_lines)
            n_miss = int(rng.integers(0, 6))
            if n_miss > 0:
                vals[rng.choice(n_lines, size=n_miss, replace=False)] = np.nan

        else:  # bg_inactive
            dose = 2.5
            vals = rng.normal(0.0, 0.28, size=n_lines)
            n_miss = int(rng.integers(0, 8))
            if n_miss > 0:
                vals[rng.choice(n_lines, size=n_miss, replace=False)] = np.nan

        row_dict: dict[str, Any] = {"compound_id": cid}
        for col, v in zip(line_cols, vals):
            row_dict[col] = np.nan if np.isnan(v) else round(float(v), 4)
        lfc_rows.append(row_dict)

        meta_rows.append(
            {
                "compound_id": cid,
                "screen_dose_uM": dose,
                "library_plate": f"LP-{(idx - 1) // 50 + 1:02d}",
                "mw_da": round(float(rng.uniform(290.0, 520.0)), 1),
                "clogp": round(float(rng.uniform(1.2, 4.6)), 2),
            }
        )

    _write_csv_deterministic(task_dir / "primary_lfc.csv", pd.DataFrame(lfc_rows), float_format="%.4f")
    _write_csv_deterministic(task_dir / "compound_meta.csv", pd.DataFrame(meta_rows), float_format="%.2f")


def _solve_hard_04(task_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    lfc = pd.read_csv(task_dir / "primary_lfc.csv")
    meta = pd.read_csv(task_dir / "compound_meta.csv")
    line_cols = [c for c in lfc.columns if c.startswith("CL-")]

    merged = meta.merge(lfc, on="compound_id", how="inner")
    mat = merged[line_cols].to_numpy(dtype=np.float64)

    coverage = np.mean(~np.isnan(mat), axis=1)
    medians = np.nanmedian(mat, axis=1)
    means = np.nanmean(mat, axis=1)
    q05 = np.nanquantile(mat, 0.05, axis=1)
    selectivity = medians - q05

    summary = pd.DataFrame(
        {
            "compound_id": merged["compound_id"].to_numpy(),
            "screen_dose_uM": merged["screen_dose_uM"].to_numpy(),
            "coverage": coverage,
            "median_lfc": medians,
            "mean_lfc": means,
            "q05_lfc": q05,
            "selectivity_gap": selectivity,
        }
    )

    modal_dose = float(summary["screen_dose_uM"].mode().iloc[0])
    # Qualified pool: modal dose, broad coverage (>= 0.90), limited pan-toxicity (median >= -0.30), deep lower tail (q05 <= -2.6)
    pool = summary[
        (summary["screen_dose_uM"] == modal_dose)
        & (summary["coverage"] >= 0.90)
        & (summary["median_lfc"] >= -0.30)
        & (summary["q05_lfc"] <= -2.60)
    ].sort_values(["selectivity_gap", "q05_lfc"], ascending=[False, True])

    top10 = pool.head(10)["compound_id"].tolist()

    # Compute exact naive baselines for diagnostics & traps
    potency_only_10 = summary.sort_values("q05_lfc", ascending=True).head(10)["compound_id"].tolist()
    unfiltered_sel_10 = (
        summary[summary["median_lfc"] >= -0.30]
        .sort_values("selectivity_gap", ascending=False)
        .head(10)["compound_id"]
        .tolist()
    )
    missing_cov_10 = (
        summary[(summary["screen_dose_uM"] == modal_dose) & (summary["median_lfc"] >= -0.30)]
        .sort_values("selectivity_gap", ascending=False)
        .head(10)["compound_id"]
        .tolist()
    )
    missing_dose_10 = (
        summary[(summary["coverage"] >= 0.90) & (summary["median_lfc"] >= -0.30)]
        .sort_values("selectivity_gap", ascending=False)
        .head(10)["compound_id"]
        .tolist()
    )

    ref = {
        "advancing_ids": sorted(top10),
        "n_candidates": 10,
    }
    diag = {
        "modal_dose_uM": modal_dose,
        "selective_pool_ids": sorted(pool["compound_id"].tolist()),
        "n_selective_pool": int(len(pool)),
        "pool_min_selectivity_gap": round(float(pool["selectivity_gap"].min()), 3),
        "non_pool_valid_max_selectivity_gap": round(
            float(
                summary[
                    (summary["screen_dose_uM"] == modal_dose)
                    & (summary["coverage"] >= 0.90)
                    & (summary["median_lfc"] >= -0.30)
                    & (~summary["compound_id"].isin(pool["compound_id"]))
                ]["selectivity_gap"].max()
            ),
            3,
        ),
        "potency_only_10": sorted(potency_only_10),
        "unfiltered_sel_10": sorted(unfiltered_sel_10),
        "missing_cov_10": sorted(missing_cov_10),
        "missing_dose_10": sorted(missing_dose_10),
    }
    return ref, diag


def _eval_hard_04(ref: dict[str, Any], diag: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    grader = {
        "type": "all_of",
        "children": [
            {
                "type": "label_set_jaccard",
                "field": "advancing_ids",
                "expected": diag["selective_pool_ids"],
                "pass_threshold": 0.50,
                "expected_size": 10,
            },
            {
                "type": "numeric_tolerance",
                "field": "n_candidates",
                "target": 10,
                "abs_tol": 0.0,
            },
        ],
    }

    traps = {
        "potency_only_pan_toxics": {
            "rationale": "Ranks compounds by deepest lower-tail LFC without excluding pan-toxic cytotoxics.",
            "submission": {"advancing_ids": diag["potency_only_10"], "n_candidates": 10},
        },
        "unfiltered_offdose_and_lowcov_artifacts": {
            "rationale": "Ranks by selectivity gap without restricting to the modal triage dose or broad panel coverage.",
            "submission": {"advancing_ids": diag["unfiltered_sel_10"], "n_candidates": 10},
        },
        "missing_coverage_filter": {
            "rationale": "Restricts to modal dose and non-pan-toxic compounds but ignores low panel coverage.",
            "submission": {"advancing_ids": diag["missing_cov_10"], "n_candidates": 10},
        },
        "missing_modal_dose_filter": {
            "rationale": "Applies coverage and selectivity filters but retains 10 uM off-dose artifacts.",
            "submission": {"advancing_ids": diag["missing_dose_10"], "n_candidates": 10},
        },
        "submit_all_16_wrong_count": {
            "rationale": "Submits the full 16-compound pool instead of selecting exactly 10 candidates.",
            "submission": {"advancing_ids": diag["selective_pool_ids"], "n_candidates": 16},
        },
    }
    return grader, traps


# =============================================================================
# TASK 5: hard_05_crispr_multilocus_sign_disjoint
# =============================================================================

def _materialize_hard_05(task_dir: Path, rng: np.random.Generator) -> None:
    lineages = ["LIN-A", "LIN-B", "LIN-C", "LIN-D", "LIN-E"]
    n_per_lineage = 16
    n_lines = len(lineages) * n_per_lineage  # 80
    cell_lines = [f"CL-{i:02d}" for i in range(1, n_lines + 1)]
    cl_lineages = [lin for lin in lineages for _ in range(n_per_lineage)]

    # 20 genomic markers (10 Act, 10 LoF), balanced across lineages so each marker has ~24-30 positive lines
    act_markers = [f"MKR-A{i:02d}" for i in range(1, 11)]
    lof_markers = [f"MKR-L{i:02d}" for i in range(1, 11)]
    all_markers = act_markers + lof_markers

    marker_mat = pd.DataFrame({"cell_line_id": cell_lines, "lineage": cl_lineages})
    marker_vecs: dict[str, np.ndarray] = {}
    for m_idx, mk in enumerate(all_markers):
        vec = np.zeros(n_lines, dtype=int)
        for lin_idx in range(len(lineages)):
            start = lin_idx * n_per_lineage
            pos_rel = rng.choice(n_per_lineage, size=5, replace=False)  # 5/16 per lineage -> 25/80 total
            vec[start + pos_rel] = 1
        marker_mat[mk] = vec
        marker_vecs[mk] = vec

    _write_csv_deterministic(task_dir / "marker_matrix.csv", marker_mat, float_format=None)

    # 60 blinded genes shuffled deterministically
    gene_ids = [f"GENE-{i:03d}" for i in range(1, 61)]
    perm_genes = [gene_ids[i] for i in rng.permutation(len(gene_ids))]

    pure_act_genes = perm_genes[0:6]          # 6 pure Act depletion genes -> 6 rows
    pure_lof_genes = perm_genes[6:13]         # 7 pure LoF depletion genes -> 7 rows
    conflict_act_dom = perm_genes[13:15]      # 2 conflict genes resolving to Act -> 6 rows (2 Act + 1 LoF each)
    conflict_lof_dom = perm_genes[15:16]      # 1 conflict gene resolving to LoF -> 3 rows (2 LoF + 1 Act)
    multilocus_act = perm_genes[16:20]        # 4 fake multilocus genes paired with Act -> 4 rows
    multilocus_lof = perm_genes[20:24]        # 4 fake multilocus genes paired with LoF -> 4 rows
    resist_act = perm_genes[24:39]            # 15 resistance-direction Act genes -> 15 rows
    resist_lof = perm_genes[39:54]            # 15 resistance-direction LoF genes -> 15 rows
    # Remaining 6 genes (54:60) are unassociated background genes in the CRISPR library
    # Total rows in lineage_replicated_pairs.csv: 6 + 7 + 6 + 3 + 4 + 4 + 15 + 15 = 60 rows!
    # Resistance rows = 30 (exact half of 60!).

    pair_records = []
    # Track desired single-locus and multi-locus per-gene marker effects for generating sgRNA counts
    # Effect sign: negative = marker+ MORE depleted (true dependency); positive = marker+ LESS depleted (resistance)
    clean_effects: dict[str, list[tuple[str, float]]] = {g: [] for g in gene_ids}
    multi_effects: dict[str, list[tuple[str, float]]] = {g: [] for g in gene_ids}

    for i, g in enumerate(pure_act_genes):
        mk = act_markers[i % len(act_markers)]
        clean_effects[g].append((mk, -1.55))
        pair_records.append((g, mk, "Act", int(rng.integers(3, 6)), round(float(rng.uniform(4.8, 7.6)), 3)))

    for i, g in enumerate(pure_lof_genes):
        mk = lof_markers[i % len(lof_markers)]
        clean_effects[g].append((mk, -1.55))
        pair_records.append((g, mk, "LoF", int(rng.integers(3, 6)), round(float(rng.uniform(4.8, 7.6)), 3)))

    # 3 dual-bucket conflict genes:
    # Dominant bucket gets 2 qualifying rows with n_lineages=4 and z ~ 5.0, 5.2 (sum n_lin=8, max n_lin=4, sum_z=10.2)
    # Subordinate bucket gets 1 qualifying row with n_lineages=2 and z ~ 6.9 (higher single-row z, lower sum_z & n_lin!)
    for i, g in enumerate(conflict_act_dom):
        mk_dom1 = act_markers[(6 + 2 * i) % len(act_markers)]
        mk_dom2 = act_markers[(7 + 2 * i) % len(act_markers)]
        mk_sub = lof_markers[(7 + i) % len(lof_markers)]
        clean_effects[g].extend([(mk_dom1, -1.45), (mk_dom2, -1.40), (mk_sub, -1.35)])
        pair_records.append((g, mk_dom1, "Act", 4, round(float(rng.uniform(4.9, 5.3)), 3)))
        pair_records.append((g, mk_dom2, "Act", 4, round(float(rng.uniform(4.9, 5.3)), 3)))
        pair_records.append((g, mk_sub, "LoF", 2, round(float(rng.uniform(6.6, 7.2)), 3)))

    for i, g in enumerate(conflict_lof_dom):
        mk_dom1 = lof_markers[0]
        mk_dom2 = lof_markers[1]
        mk_sub = act_markers[0]
        clean_effects[g].extend([(mk_dom1, -1.45), (mk_dom2, -1.40), (mk_sub, -1.35)])
        pair_records.append((g, mk_dom1, "LoF", 4, round(float(rng.uniform(4.9, 5.3)), 3)))
        pair_records.append((g, mk_dom2, "LoF", 4, round(float(rng.uniform(4.9, 5.3)), 3)))
        pair_records.append((g, mk_sub, "Act", 2, round(float(rng.uniform(6.6, 7.2)), 3)))

    # 8 fake multi-locus paralog/amplified genes (0 effect on single-locus guides, strong -2.6 on multi-locus guides!)
    multilocus_set = set(multilocus_act + multilocus_lof)
    for i, g in enumerate(multilocus_act):
        mk = act_markers[(i + 2) % len(act_markers)]
        multi_effects[g].append((mk, -2.65))
        pair_records.append((g, mk, "Act", int(rng.integers(3, 6)), round(float(rng.uniform(5.8, 8.2)), 3)))

    for i, g in enumerate(multilocus_lof):
        mk = lof_markers[(i + 2) % len(lof_markers)]
        multi_effects[g].append((mk, -2.65))
        pair_records.append((g, mk, "LoF", int(rng.integers(3, 6)), round(float(rng.uniform(5.8, 8.2)), 3)))

    # 30 resistance / synthetic-rescue rows (marker+ LESS depleted -> POSITIVE LFC delta +1.55)
    for i, g in enumerate(resist_act):
        mk = act_markers[i % len(act_markers)]
        clean_effects[g].append((mk, +1.55))
        pair_records.append((g, mk, "Act", int(rng.integers(3, 6)), round(float(rng.uniform(4.7, 8.1)), 3)))

    for i, g in enumerate(resist_lof):
        mk = lof_markers[i % len(lof_markers)]
        clean_effects[g].append((mk, +1.55))
        pair_records.append((g, mk, "LoF", int(rng.integers(3, 6)), round(float(rng.uniform(4.7, 8.1)), 3)))

    assert len(pair_records) == 60
    pair_order = rng.permutation(len(pair_records))
    pairs_df = pd.DataFrame(
        [pair_records[i] for i in pair_order],
        columns=["dep_gene", "marker", "marker_role", "n_lineages", "abs_stouffer_z"],
    )
    _write_csv_deterministic(task_dir / "lineage_replicated_pairs.csv", pairs_df, float_format="%.3f")

    # Build sgRNA_annotations.csv and sgRNA_counts.csv
    annot_rows = []
    count_rows = []
    sg_idx = 1

    # 20 non-targeting control guides (median LFC ~ 0 in every line)
    for ntc_i in range(1, 21):
        sg_id = f"SG-{sg_idx:04d}"
        sg_idx += 1
        annot_rows.append({"sgrna_id": sg_id, "gene_id": "NTC", "mapped_loci_count": 0})
        pdna = int(rng.integers(460, 560))
        lfc_vec = rng.normal(0.0, 0.14, size=n_lines)
        cnts = np.maximum(5, np.round(pdna * (2.0 ** lfc_vec)).astype(int))
        row = {"sgrna_id": sg_id, "pDNA": pdna}
        for cl, val in zip(cell_lines, cnts):
            row[cl] = int(val)
        count_rows.append(row)

    for g in gene_ids:
        is_ml = g in multilocus_set
        n_single = 2 if is_ml else 4
        n_multi = 4 if is_ml else 0

        # Base gene LFC for non-marker lines (slightly depleted for resistance genes so marker+ is rescued toward 0)
        has_resist = any(eff > 0 for _, eff in clean_effects[g])
        base_gene_lfc = -1.65 if has_resist else -0.25

        # Single-locus guides (mapped_loci_count == 1)
        for _ in range(n_single):
            sg_id = f"SG-{sg_idx:04d}"
            sg_idx += 1
            annot_rows.append({"sgrna_id": sg_id, "gene_id": g, "mapped_loci_count": 1})
            pdna = int(rng.integers(450, 580))
            lfc_vec = np.full(n_lines, base_gene_lfc, dtype=np.float64) + rng.normal(0.0, 0.24, size=n_lines)
            for mk, eff in clean_effects[g]:
                lfc_vec += eff * marker_vecs[mk]
            cnts = np.maximum(2, np.round(pdna * (2.0 ** lfc_vec)).astype(int))
            row = {"sgrna_id": sg_id, "pDNA": pdna}
            for cl, val in zip(cell_lines, cnts):
                row[cl] = int(val)
            count_rows.append(row)

        # Multi-locus guides (mapped_loci_count >= 3, specifically 3..6)
        for k_ml in range(n_multi):
            sg_id = f"SG-{sg_idx:04d}"
            sg_idx += 1
            loci_cnt = int(3 + (k_ml % 4))  # 3, 4, 5, 6
            annot_rows.append({"sgrna_id": sg_id, "gene_id": g, "mapped_loci_count": loci_cnt})
            pdna = int(rng.integers(450, 580))
            lfc_vec = np.full(n_lines, -0.35, dtype=np.float64) + rng.normal(0.0, 0.22, size=n_lines)
            for mk, eff in multi_effects[g]:
                lfc_vec += eff * marker_vecs[mk]
            cnts = np.maximum(1, np.round(pdna * (2.0 ** lfc_vec)).astype(int))
            row = {"sgrna_id": sg_id, "pDNA": pdna}
            for cl, val in zip(cell_lines, cnts):
                row[cl] = int(val)
            count_rows.append(row)

    _write_csv_deterministic(task_dir / "sgRNA_annotations.csv", pd.DataFrame(annot_rows), float_format=None)
    _write_csv_deterministic(task_dir / "sgRNA_counts.csv", pd.DataFrame(count_rows), float_format=None)


def _compute_gene_lfc_matrix(
    counts_df: pd.DataFrame,
    annot_df: pd.DataFrame,
    *,
    filter_multilocus: bool,
) -> pd.DataFrame:
    cell_cols = [c for c in counts_df.columns if c.startswith("CL-")]
    merged = annot_df.merge(counts_df, on="sgrna_id", how="inner")

    # Normalize each sample to total read depth (RPM) before log2FC vs pDNA
    all_sample_cols = ["pDNA"] + cell_cols
    raw = merged[all_sample_cols].to_numpy(dtype=np.float64)
    col_sums = raw.sum(axis=0, keepdims=True)
    rpm = (raw / col_sums) * 1e6
    lfc = np.log2((rpm[:, 1:] + 1.0) / (rpm[:, [0]] + 1.0))

    # Center each cell line by median NTC guide LFC
    ntc_mask = (merged["gene_id"] == "NTC").to_numpy()
    if np.any(ntc_mask):
        lfc = lfc - np.median(lfc[ntc_mask], axis=0, keepdims=True)

    lfc_df = pd.DataFrame(lfc, columns=cell_cols)
    lfc_df["gene_id"] = merged["gene_id"].to_numpy()
    lfc_df["mapped_loci_count"] = merged["mapped_loci_count"].to_numpy()

    lfc_df = lfc_df[lfc_df["gene_id"] != "NTC"]
    if filter_multilocus:
        lfc_df = lfc_df[lfc_df["mapped_loci_count"] == 1]

    gene_lfc = lfc_df.groupby("gene_id")[cell_cols].median()
    return gene_lfc


def _resolve_crispr_buckets(
    pairs_df: pd.DataFrame,
    gene_lfc: pd.DataFrame,
    marker_df: pd.DataFrame,
    *,
    apply_sign_filter: bool = True,
    tiebreak_mode: str = "lineage_and_sum_z",
) -> tuple[list[str], list[str], dict[str, Any]]:
    cell_cols = [c for c in gene_lfc.columns if c.startswith("CL-")]
    marker_idx = marker_df.set_index("cell_line_id").loc[cell_cols]

    signed_rows = []
    for row in pairs_df.itertuples(index=False):
        g = str(row.dep_gene)
        mk = str(row.marker)
        if g not in gene_lfc.index or mk not in marker_idx.columns:
            continue
        vec = gene_lfc.loc[g, cell_cols].to_numpy(dtype=np.float64)
        m_ind = marker_idx[mk].to_numpy(dtype=int) == 1
        delta = float(vec[m_ind].mean() - vec[~m_ind].mean())
        _, pval = stats.ttest_ind(vec[m_ind], vec[~m_ind], equal_var=False)
        signed_rows.append(
            {
                "dep_gene": g,
                "marker": mk,
                "marker_role": str(row.marker_role),
                "n_lineages": int(row.n_lineages),
                "abs_stouffer_z": float(row.abs_stouffer_z),
                "lfc_delta": delta,
                "pval": float(pval),
            }
        )
    sdf = pd.DataFrame(signed_rows)

    if apply_sign_filter:
        # True dependency = marker-positive cells are significantly MORE depleted (negative delta)
        qual = sdf[(sdf["lfc_delta"] < -0.50) & (sdf["pval"] < 0.01)].copy()
    else:
        qual = sdf.copy()

    addiction: set[str] = set()
    syn_lethal: set[str] = set()
    conflict_genes: list[str] = []

    for g, grp in qual.groupby("dep_gene"):
        roles = set(grp["marker_role"])
        if len(roles) == 1:
            role = next(iter(roles))
            (addiction if role == "Act" else syn_lethal).add(str(g))
        else:
            conflict_genes.append(str(g))
            if tiebreak_mode == "non_disjoint":
                addiction.add(str(g))
                syn_lethal.add(str(g))
            elif tiebreak_mode == "max_single_row_z":
                top_role = str(grp.sort_values("abs_stouffer_z", ascending=False).iloc[0]["marker_role"])
                (addiction if top_role == "Act" else syn_lethal).add(str(g))
            else:  # dominant by multi-lineage count + summed strength
                agg = (
                    grp.groupby("marker_role")
                    .agg(
                        sum_lineages=("n_lineages", "sum"),
                        max_lineages=("n_lineages", "max"),
                        sum_z=("abs_stouffer_z", "sum"),
                    )
                    .sort_values(["sum_lineages", "max_lineages", "sum_z"], ascending=False)
                )
                dom_role = str(agg.index[0])
                (addiction if dom_role == "Act" else syn_lethal).add(str(g))

    info = {
        "n_total_pairs": int(len(sdf)),
        "n_negative_qualifying_rows": int(len(qual)),
        "n_positive_resistance_rows": int((sdf["lfc_delta"] > 0.50).sum()),
        "n_flat_null_rows": int((sdf["lfc_delta"].abs() <= 0.50).sum()),
        "conflict_genes": sorted(conflict_genes),
    }
    return sorted(addiction), sorted(syn_lethal), info


def _solve_hard_05(task_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    counts = pd.read_csv(task_dir / "sgRNA_counts.csv")
    annot = pd.read_csv(task_dir / "sgRNA_annotations.csv")
    pairs = pd.read_csv(task_dir / "lineage_replicated_pairs.csv")
    markers = pd.read_csv(task_dir / "marker_matrix.csv")

    clean_gene_lfc = _compute_gene_lfc_matrix(counts, annot, filter_multilocus=True)
    addiction, syn_lethal, clean_info = _resolve_crispr_buckets(
        pairs, clean_gene_lfc, markers, apply_sign_filter=True, tiebreak_mode="lineage_and_sum_z"
    )

    # Naive trap baselines computed directly from disk files
    unfilt_gene_lfc = _compute_gene_lfc_matrix(counts, annot, filter_multilocus=False)
    ml_add, ml_sl, _ = _resolve_crispr_buckets(
        pairs, unfilt_gene_lfc, markers, apply_sign_filter=True, tiebreak_mode="lineage_and_sum_z"
    )
    nosign_add, nosign_sl, _ = _resolve_crispr_buckets(
        pairs, clean_gene_lfc, markers, apply_sign_filter=False, tiebreak_mode="lineage_and_sum_z"
    )
    maxz_add, maxz_sl, _ = _resolve_crispr_buckets(
        pairs, clean_gene_lfc, markers, apply_sign_filter=True, tiebreak_mode="max_single_row_z"
    )
    overlap_add, overlap_sl, _ = _resolve_crispr_buckets(
        pairs, clean_gene_lfc, markers, apply_sign_filter=True, tiebreak_mode="non_disjoint"
    )

    ref = {
        "addiction_genes": addiction,
        "synthetic_lethal_genes": syn_lethal,
    }
    diag = {
        **clean_info,
        "n_addiction": len(addiction),
        "n_synthetic_lethal": len(syn_lethal),
        "trap_no_multilocus_qc": {"addiction_genes": ml_add, "synthetic_lethal_genes": ml_sl},
        "trap_no_sign_filter": {"addiction_genes": nosign_add, "synthetic_lethal_genes": nosign_sl},
        "trap_max_single_row_z": {"addiction_genes": maxz_add, "synthetic_lethal_genes": maxz_sl},
        "trap_non_disjoint": {"addiction_genes": overlap_add, "synthetic_lethal_genes": overlap_sl},
    }
    return ref, diag


def _eval_hard_05(ref: dict[str, Any], diag: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    grader = {
        "type": "all_of",
        "children": [
            {
                "type": "marker_gene_precision_recall",
                "field": "addiction_genes",
                "expected": ref["addiction_genes"],
                "min_precision": 0.90,
                "min_recall": 0.90,
            },
            {
                "type": "marker_gene_precision_recall",
                "field": "synthetic_lethal_genes",
                "expected": ref["synthetic_lethal_genes"],
                "min_precision": 0.90,
                "min_recall": 0.90,
            },
        ],
    }
    traps = {
        "no_sign_direction_check": {
            "rationale": "Accepts sign-free pairs directly without filtering out the 30 resistance/synthetic-rescue pairs.",
            "submission": diag["trap_no_sign_filter"],
        },
        "no_multilocus_guide_qc": {
            "rationale": "Aggregates all sgRNAs without removing multi-locus guides, admitting the 8 fake paralog/amplified genes.",
            "submission": diag["trap_no_multilocus_qc"],
        },
        "highest_single_row_z_tiebreak": {
            "rationale": "Resolves dual-bucket conflict genes using highest single-row abs_stouffer_z instead of multi-lineage count + summed strength.",
            "submission": diag["trap_max_single_row_z"],
        },
        "non_disjoint_both_lists": {
            "rationale": "Submits dual-bucket conflict genes in both addiction_genes and synthetic_lethal_genes.",
            "submission": diag["trap_non_disjoint"],
        },
    }
    return grader, traps


# =============================================================================
# TASK 6: hard_06_noisy_organoid_debris_and_if_restraint (IMAGE-DECISIVE)
# =============================================================================

_MONTAGE_TILE_W = 240
_MONTAGE_TILE_H = 220
_MONTAGE_HEADER_H = 26
_MONTAGE_BORDER = 4

_IF_TILE_W = 260
_IF_TILE_H = 220
_IF_HEADER_H = 28
_IF_BORDER = 4


def _place_non_overlapping_circles(
    rng: np.random.Generator,
    n_objs: int,
    r_range: tuple[int, int],
    w: int,
    h: int,
    existing: list[tuple[float, float, float]],
    min_gap: float,
    margin: int,
) -> list[tuple[float, float, float]]:
    placed: list[tuple[float, float, float]] = []
    for _ in range(n_objs):
        for _attempt in range(2500):
            r = float(rng.uniform(r_range[0], r_range[1]))
            cx = float(rng.uniform(margin + r, w - margin - r))
            cy = float(rng.uniform(margin + r, h - margin - r))
            ok = True
            for ex, ey, er in existing + placed:
                if (cx - ex) ** 2 + (cy - ey) ** 2 < (r + er + min_gap) ** 2:
                    ok = False
                    break
            if ok:
                placed.append((cx, cy, r))
                break
        else:
            raise RuntimeError(f"Failed to place {n_objs} non-overlapping objects in tile ({w}x{h})")
    return placed


def _render_organoid_montage(rng: np.random.Generator) -> Image.Image:
    labels = [
        "Vehicle 1", "Vehicle 2", "Vehicle 3",
        "Dose 1", "Dose 2", "Dose 3",
        "Dose 4", "Dose 5", "Dose 6",
    ]
    intact_counts = [12, 13, 14, 11, 8, 4, 1, 0, 0]
    debris_counts = [1, 1, 2, 2, 4, 9, 18, 28, 38]

    field_w = _MONTAGE_TILE_W
    field_h = _MONTAGE_TILE_H - _MONTAGE_HEADER_H
    canvas_w = 3 * _MONTAGE_TILE_W + 4 * _MONTAGE_BORDER
    canvas_h = 3 * _MONTAGE_TILE_H + 4 * _MONTAGE_BORDER
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(25, 25, 28))
    draw = ImageDraw.Draw(canvas)

    yy, xx = np.mgrid[0:field_h, 0:field_w]
    yn = (yy - field_h / 2.0) / field_h
    xn = (xx - field_w / 2.0) / field_w

    for idx, (label, n_intact, n_debris) in enumerate(zip(labels, intact_counts, debris_counts)):
        row_i, col_i = divmod(idx, 3)

        # Realistic brightfield background with illumination gradient + subtle speckle + Gaussian noise
        gx = rng.uniform(-16.0, 16.0)
        gy = rng.uniform(-14.0, 14.0)
        vignette = -12.0 * (xn ** 2 + yn ** 2)
        bg = 206.0 + gx * xn + gy * yn + vignette
        # Subtle multi-scale background texture + sensor Gaussian noise
        low_speckle = ndimage.gaussian_filter(rng.normal(0.0, 6.0, size=(field_h, field_w)), sigma=2.2)
        img_f = bg + low_speckle + rng.normal(0.0, 4.2, size=(field_h, field_w))

        # Place large intact ring-like dark-rimmed organoids (radius 10-15 px)
        organoids = _place_non_overlapping_circles(
            rng, n_intact, (10, 14), field_w, field_h, [], min_gap=7.0, margin=10
        )
        for cx, cy, r in organoids:
            dx = xx - cx
            dy = yy - cy
            ang = np.arctan2(dy, dx)
            # Subtle organic boundary wobble
            phase = rng.uniform(0, 2 * np.pi)
            r_eff = r * (1.0 + 0.06 * np.cos(2 * ang + phase) + 0.04 * np.sin(3 * ang - phase))
            dist = np.sqrt(dx ** 2 + dy ** 2)

            # Dark outer ring rim + bright translucent lumen interior (classic brightfield organoid ring!)
            rim_thickness = max(2.8, 0.27 * r)
            rim_mask = np.exp(-0.5 * ((dist - (r_eff - 0.5 * rim_thickness)) / (0.55 * rim_thickness)) ** 2)
            lumen_mask = np.clip((r_eff - rim_thickness - dist) / 2.5, 0.0, 1.0)
            halo_mask = np.exp(-0.5 * ((dist - (r_eff + 2.0)) / 1.4) ** 2)

            img_f -= 105.0 * rim_mask
            img_f += 14.0 * lumen_mask
            img_f += 8.0 * halo_mask

        # Place rising fragmented necrotic/apoptotic debris specks (radius 1-3 px, solid dark clumps)
        debris = _place_non_overlapping_circles(
            rng, n_debris, (1.2, 2.8), field_w, field_h, organoids, min_gap=3.5, margin=8
        )
        for cx, cy, r in debris:
            dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
            speck = np.exp(-0.5 * dist2 / (max(0.9, 0.72 * r) ** 2))
            img_f -= rng.uniform(82.0, 118.0) * speck

        tile_gray = np.clip(img_f, 0, 255).astype(np.uint8)
        tile_rgb = np.stack([tile_gray, tile_gray, tile_gray], axis=-1)

        x0 = _MONTAGE_BORDER + col_i * (_MONTAGE_TILE_W + _MONTAGE_BORDER)
        y0 = _MONTAGE_BORDER + row_i * (_MONTAGE_TILE_H + _MONTAGE_BORDER)

        # Header bar + field
        draw.rectangle([x0, y0, x0 + _MONTAGE_TILE_W - 1, y0 + _MONTAGE_HEADER_H - 1], fill=(38, 42, 48))
        draw.text((x0 + 8, y0 + 7), label, fill=(235, 240, 245))
        canvas.paste(Image.fromarray(tile_rgb, mode="RGB"), (x0, y0 + _MONTAGE_HEADER_H))

    return canvas


def _render_if_panel(rng: np.random.Generator) -> Image.Image:
    # 3 rows (Agent-1, Agent-2, Agent-3) x 2 columns (Healthy Colonoid, Tumor Organoid)
    # Green apoptosis mean target intensity inside organoids (background noise mean ~ 4.0):
    #   Agent-1: Healthy HIGH (~135), Tumor HIGH (~155) -> active + toxic
    #   Agent-2: Healthy CLEAN (~4.2), Tumor NEAR-ZERO (~7.5) -> safe + inactive
    #   Agent-3: Healthy MODERATE CLEARLY NON-BACKGROUND (~44, ~10x baseline, ~25% of tumor), Tumor STRONG (~165)
    panel_cfg = [
        ("Agent-1 | Healthy Colonoid", 175.0, 0.88),
        ("Agent-1 | Tumor Organoid", 205.0, 0.92),
        ("Agent-2 | Healthy Colonoid", 0.3, 0.00),
        ("Agent-2 | Tumor Organoid", 4.0, 0.15),
        ("Agent-3 | Healthy Colonoid", 37.5, 0.72),
        ("Agent-3 | Tumor Organoid", 225.0, 0.95),
    ]

    field_w = _IF_TILE_W
    field_h = _IF_TILE_H - _IF_HEADER_H
    canvas_w = 2 * _IF_TILE_W + 3 * _IF_BORDER
    canvas_h = 3 * _IF_TILE_H + 4 * _IF_BORDER
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    yy, xx = np.mgrid[0:field_h, 0:field_w]

    for idx, (label, green_excess_target, active_frac) in enumerate(panel_cfg):
        row_i, col_i = divmod(idx, 2)

        # Dark fluorescence background with realistic camera read noise + faint illumination gradient
        grad = 1.5 * ((xx / field_w) - 0.5) + 1.2 * ((yy / field_h) - 0.5)
        r_ch = np.clip(5.0 + grad + rng.normal(0.0, 1.8, size=(field_h, field_w)), 0.0, 255.0)
        g_ch = np.clip(4.0 + 0.5 * grad + rng.normal(0.0, 1.4, size=(field_h, field_w)), 0.0, 255.0)
        b_ch = np.clip(6.0 + grad + rng.normal(0.0, 1.8, size=(field_h, field_w)), 0.0, 255.0)

        # 7 organoids per field
        organoids = _place_non_overlapping_circles(
            rng, 7, (17, 23), field_w, field_h, [], min_gap=10.0, margin=12
        )
        n_active = int(round(active_frac * len(organoids)))

        for o_idx, (cx, cy, r) in enumerate(organoids):
            dx = xx - cx
            dy = yy - cy
            dist = np.sqrt(dx ** 2 + dy ** 2)

            # Red epithelial ring (EpCAM / E-cadherin)
            ring = np.exp(-0.5 * ((dist - (r - 2.5)) / 2.6) ** 2)
            body = np.clip((r - dist) / 3.0, 0.0, 1.0)
            r_ch += 145.0 * ring + 32.0 * body

            # Blue DAPI nuclei arranged around the epithelial wall & cluster
            n_nuclei = 12
            base_ang = rng.uniform(0, 2 * np.pi)
            for k in range(n_nuclei):
                ang = base_ang + (2 * np.pi * k / n_nuclei) + rng.uniform(-0.12, 0.12)
                nr = r * rng.uniform(0.55, 0.85)
                nx = cx + nr * np.cos(ang)
                ny = cy + nr * np.sin(ang)
                nuc = np.exp(-0.5 * ((xx - nx) ** 2 + (yy - ny) ** 2) / (2.5 ** 2))
                b_ch += 165.0 * nuc

            # Green cleaved-caspase-3 apoptosis signal
            if green_excess_target > 1.0 and o_idx < n_active:
                # Scale per active organoid so overall within-ROI mean hits target cleanly
                scale = green_excess_target / max(0.15, n_active / len(organoids))
                g_diffuse = 0.88 * scale * body
                g_ch += g_diffuse
                # Add bright apoptotic caspase puncta inside active organoids
                for _p in range(6):
                    pr = r * rng.uniform(0.1, 0.72)
                    pang = rng.uniform(0, 2 * np.pi)
                    px = cx + pr * np.cos(pang)
                    py = cy + pr * np.sin(pang)
                    punct = np.exp(-0.5 * ((xx - px) ** 2 + (yy - py) ** 2) / (3.0 ** 2))
                    g_ch += 0.65 * scale * punct
            elif green_excess_target > 0.0:
                g_ch += green_excess_target * body

        rgb = np.stack(
            [
                np.clip(r_ch, 0, 255).astype(np.uint8),
                np.clip(g_ch, 0, 255).astype(np.uint8),
                np.clip(b_ch, 0, 255).astype(np.uint8),
            ],
            axis=-1,
        )

        x0 = _IF_BORDER + col_i * (_IF_TILE_W + _IF_BORDER)
        y0 = _IF_BORDER + row_i * (_IF_TILE_H + _IF_BORDER)
        draw.rectangle([x0, y0, x0 + _IF_TILE_W - 1, y0 + _IF_HEADER_H - 1], fill=(32, 36, 42))
        draw.text((x0 + 8, y0 + 8), label, fill=(235, 240, 245))
        canvas.paste(Image.fromarray(rgb, mode="RGB"), (x0, y0 + _IF_HEADER_H))

    return canvas


def _materialize_hard_06(task_dir: Path, rng: np.random.Generator) -> None:
    montage = _render_organoid_montage(rng)
    if_panel = _render_if_panel(rng)
    _write_png_deterministic(task_dir / "organoid_dose_montage.png", montage)
    _write_png_deterministic(task_dir / "safety_efficacy_if_panel.png", if_panel)


def _solve_hard_06(task_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    # 1. Analyze organoid_dose_montage.png purely from pixels
    montage_img = np.asarray(Image.open(task_dir / "organoid_dose_montage.png").convert("L"), dtype=np.float64)
    field_h = _MONTAGE_TILE_H - _MONTAGE_HEADER_H
    field_w = _MONTAGE_TILE_W

    intact_counts = []
    naive_total_counts = []
    for idx in range(9):
        row_i, col_i = divmod(idx, 3)
        x0 = _MONTAGE_BORDER + col_i * (_MONTAGE_TILE_W + _MONTAGE_BORDER)
        y0 = _MONTAGE_BORDER + row_i * (_MONTAGE_TILE_H + _MONTAGE_BORDER) + _MONTAGE_HEADER_H
        tile = montage_img[y0 : y0 + field_h, x0 : x0 + field_w]

        # Local background illumination removal
        bg = ndimage.gaussian_filter(tile, sigma=22.0)
        dark = (bg - tile) > 34.0
        filled = ndimage.binary_fill_holes(dark)
        labeled, n_comp = ndimage.label(filled)
        # Naive total dark objects (includes all >= 2px necrotic debris specks!)
        comp_sizes = ndimage.sum(filled, labeled, index=range(1, n_comp + 1)) if n_comp > 0 else []
        n_naive = int(sum(1 for sz in comp_sizes if sz >= 2))
        naive_total_counts.append(n_naive)

        # Intact viable ring-like organoids: filter by large area + ring rim/lumen profile
        n_intact = 0
        for comp_id in range(1, n_comp + 1):
            cmask = labeled == comp_id
            area = int(cmask.sum())
            # Intact organoids have radius 10-14 px -> filled area ~ 314-615 px^2 (debris specks are <= 35 px^2)
            if area >= 180:
                # Verify dark rim + brighter lumen interior
                interior = ndimage.binary_erosion(cmask, iterations=4)
                rim = cmask & (~interior)
                if interior.sum() >= 25 and rim.sum() >= 40:
                    if float(tile[interior].mean()) > float(tile[rim].mean()) + 15.0:
                        n_intact += 1
        intact_counts.append(n_intact)

    veh_mean = float(np.mean(intact_counts[:3]))
    dose_intact = intact_counts[3:]
    ic50_dose = 0
    for d_idx, cnt in enumerate(dose_intact, start=1):
        if cnt <= 0.5 * veh_mean:
            ic50_dose = d_idx
            break
    resistant_present = 1 if dose_intact[-1] >= 1 else 0

    # Naive debris-included count metrics for trap verification
    naive_veh_mean = float(np.mean(naive_total_counts[:3]))
    naive_dose_counts = naive_total_counts[3:]
    naive_ic50 = 6
    for d_idx, cnt in enumerate(naive_dose_counts, start=1):
        if cnt <= 0.5 * naive_veh_mean:
            naive_ic50 = d_idx
            break
    naive_resistant = 1 if naive_dose_counts[-1] >= 1 else 0

    # 2. Analyze safety_efficacy_if_panel.png purely from RGB pixels
    if_arr = np.asarray(Image.open(task_dir / "safety_efficacy_if_panel.png").convert("RGB"), dtype=np.float64)
    if_h = _IF_TILE_H - _IF_HEADER_H
    if_w = _IF_TILE_W

    agent_metrics = {}
    for agent_id in (1, 2, 3):
        row_i = agent_id - 1
        row_stats = {}
        for col_i, ctx in ((0, "healthy"), (1, "tumor")):
            x0 = _IF_BORDER + col_i * (_IF_TILE_W + _IF_BORDER)
            y0 = _IF_BORDER + row_i * (_IF_TILE_H + _IF_BORDER) + _IF_HEADER_H
            tile = if_arr[y0 : y0 + if_h, x0 : x0 + if_w]
            r_c, g_c, b_c = tile[:, :, 0], tile[:, :, 1], tile[:, :, 2]

            # Organoid ROI from epithelial red + nuclear blue channels
            roi = (r_c > 24.0) | (b_c > 26.0)
            roi = ndimage.binary_fill_holes(ndimage.binary_closing(roi, iterations=2))
            bg_mask = ~ndimage.binary_dilation(roi, iterations=3)

            bg_g = float(np.median(g_c[bg_mask])) if np.any(bg_mask) else 0.0
            roi_g = float(g_c[roi].mean()) if np.any(roi) else 0.0
            excess_g = roi_g - bg_g
            row_stats[ctx] = {
                "bg_green": round(bg_g, 3),
                "roi_green": round(roi_g, 3),
                "excess_green": round(excess_g, 3),
            }
        agent_metrics[agent_id] = row_stats

    # Advancement gate: strong tumor efficacy (excess >= 50) AND clean healthy sparing (excess <= 10)
    passing_agents = []
    for agent_id, st in agent_metrics.items():
        if st["tumor"]["excess_green"] >= 50.0 and st["healthy"]["excess_green"] <= 10.0:
            passing_agents.append((st["tumor"]["excess_green"], agent_id))
    passing_agents.sort(reverse=True)
    advance_candidate = int(passing_agents[0][1]) if passing_agents else 0

    # Relative-ratio naive trap: picks candidate with highest Tumor/Healthy ratio among active agents
    ratio_candidates = []
    for agent_id, st in agent_metrics.items():
        if st["tumor"]["excess_green"] >= 50.0:
            ratio = st["tumor"]["roi_green"] / max(1.0, st["healthy"]["roi_green"])
            ratio_candidates.append((ratio, agent_id))
    ratio_candidates.sort(reverse=True)
    relative_ratio_winner = int(ratio_candidates[0][1]) if ratio_candidates else 0

    clean_healthy_baseline = min(st["healthy"]["roi_green"] for st in agent_metrics.values())
    agent3_healthy_vs_baseline = agent_metrics[3]["healthy"]["roi_green"] / max(0.1, clean_healthy_baseline)
    agent3_healthy_pct_tumor = (
        agent_metrics[3]["healthy"]["excess_green"]
        / max(1.0, agent_metrics[3]["tumor"]["excess_green"])
    )

    ref = {
        "ic50_dose_level": int(ic50_dose),
        "resistant_population_present": int(resistant_present),
        "advance_candidate": int(advance_candidate),
    }
    diag = {
        "vehicle_intact_counts": intact_counts[:3],
        "dose_intact_counts": dose_intact,
        "vehicle_mean_intact": round(veh_mean, 3),
        "naive_total_object_counts": naive_total_counts,
        "naive_ic50": naive_ic50,
        "naive_resistant": naive_resistant,
        "if_agent_metrics": agent_metrics,
        "relative_ratio_winner": relative_ratio_winner,
        "agent3_healthy_vs_clean_baseline_ratio": round(float(agent3_healthy_vs_baseline), 2),
        "agent3_healthy_fraction_of_tumor": round(float(agent3_healthy_pct_tumor), 3),
    }
    return ref, diag


def _eval_hard_06(ref: dict[str, Any], diag: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    grader = {
        "type": "all_of",
        "children": [
            {
                "type": "numeric_tolerance",
                "field": "ic50_dose_level",
                "target": ref["ic50_dose_level"],
                "abs_tol": 0.0,
            },
            {
                "type": "numeric_tolerance",
                "field": "resistant_population_present",
                "target": ref["resistant_population_present"],
                "abs_tol": 0.0,
            },
            {
                "type": "numeric_tolerance",
                "field": "advance_candidate",
                "target": ref["advance_candidate"],
                "abs_tol": 0.0,
            },
        ],
    }

    traps = {
        "advance_agent3_relative_ratio_trap": {
            "rationale": "Gets organoid counts right but advances Agent-3 based on relative tumor/healthy ratio despite real non-background healthy colonoid apoptosis.",
            "submission": {
                "ic50_dose_level": ref["ic50_dose_level"],
                "resistant_population_present": ref["resistant_population_present"],
                "advance_candidate": diag["relative_ratio_winner"],
            },
        },
        "naive_debris_total_object_counter": {
            "rationale": "Counts rising necrotic debris specks as viable organoids, calling resistant population present and missing IC50.",
            "submission": {
                "ic50_dose_level": diag["naive_ic50"],
                "resistant_population_present": diag["naive_resistant"],
                "advance_candidate": 0,
            },
        },
        "advance_agent1_efficacy_only": {
            "rationale": "Advances Agent-1 for strong tumor apoptosis while ignoring severe healthy colonoid toxicity.",
            "submission": {
                "ic50_dose_level": ref["ic50_dose_level"],
                "resistant_population_present": ref["resistant_population_present"],
                "advance_candidate": 1,
            },
        },
        "advance_agent2_safety_only": {
            "rationale": "Advances Agent-2 for clean healthy sparing despite lacking tumor apoptosis.",
            "submission": {
                "ic50_dose_level": ref["ic50_dose_level"],
                "resistant_population_present": ref["resistant_population_present"],
                "advance_candidate": 2,
            },
        },
    }
    return grader, traps


# =============================================================================
# Public Suite Orchestration API
# =============================================================================

_MATERIALIZERS = {
    "hard_01_combo_mechanism_chain": _materialize_hard_01,
    "hard_02_plate_position_pseudoreplication": _materialize_hard_02,
    "hard_03_smarts_target_convergence": _materialize_hard_03,
    "hard_04_selective_hit_triage": _materialize_hard_04,
    "hard_05_crispr_multilocus_sign_disjoint": _materialize_hard_05,
    "hard_06_noisy_organoid_debris_and_if_restraint": _materialize_hard_06,
}

_SOLVERS = {
    "hard_01_combo_mechanism_chain": _solve_hard_01,
    "hard_02_plate_position_pseudoreplication": _solve_hard_02,
    "hard_03_smarts_target_convergence": _solve_hard_03,
    "hard_04_selective_hit_triage": _solve_hard_04,
    "hard_05_crispr_multilocus_sign_disjoint": _solve_hard_05,
    "hard_06_noisy_organoid_debris_and_if_restraint": _solve_hard_06,
}


def compute_hard_reference_answers(out_dir: Path) -> dict[str, dict[str, Any]]:
    """Recompute all 6 task reference answers directly from materialized solver_inputs/ on disk."""
    base = Path(out_dir)
    answers: dict[str, dict[str, Any]] = {}
    for spec in HARD_TASK_SPECS:
        tid = spec["task_id"]
        task_dir = base / "solver_inputs" / tid
        ref, _ = _SOLVERS[tid](task_dir)
        answers[tid] = ref
    return answers


def _build_eval_artifacts(
    tid: str,
    ref: dict[str, Any],
    diag: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if tid == "hard_01_combo_mechanism_chain":
        return _eval_hard_01(ref)
    if tid == "hard_02_plate_position_pseudoreplication":
        return _eval_hard_02(ref, diag)
    if tid == "hard_03_smarts_target_convergence":
        return _eval_hard_03(ref, diag)
    if tid == "hard_04_selective_hit_triage":
        return _eval_hard_04(ref, diag)
    if tid == "hard_05_crispr_multilocus_sign_disjoint":
        return _eval_hard_05(ref, diag)
    if tid == "hard_06_noisy_organoid_debris_and_if_restraint":
        return _eval_hard_06(ref, diag)
    raise KeyError(f"Unknown task_id: {tid}")


def materialize_hard_suite(out_dir: Path, *, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Materialize the full 6-task Kusudama-Hard suite into out_dir.

    Creates the layout:
        out_dir/
            manifest.json
            solver_inputs/<task_id>/
                prompt.md
                task.json
                <task data files...>
            controller_evals/<task_id>.json
    """
    base = Path(out_dir)
    solver_root = base / "solver_inputs"
    eval_root = base / "controller_evals"
    solver_root.mkdir(parents=True, exist_ok=True)
    eval_root.mkdir(parents=True, exist_ok=True)

    manifest_tasks = []

    # Pass 1: Materialize all leak-free solver_inputs/
    for spec in HARD_TASK_SPECS:
        tid = spec["task_id"]
        task_dir = solver_root / tid
        task_dir.mkdir(parents=True, exist_ok=True)
        rng = _task_rng(seed, tid)
        _MATERIALIZERS[tid](task_dir, rng)

        _write_text_deterministic(task_dir / "prompt.md", spec["prompt"])
        solver_task_meta = {
            "task_id": tid,
            "stage": spec["stage"],
            "capability": spec["capability"],
            "title": spec["title"],
            "input_files": list(spec["input_files"]),
            "output_schema": spec["output_schema"],
        }
        _write_json_deterministic(task_dir / "task.json", solver_task_meta)

    # Pass 2: Recompute reference answers purely from disk files & write controller_evals/
    for spec in HARD_TASK_SPECS:
        tid = spec["task_id"]
        task_dir = solver_root / tid
        ref, diag = _SOLVERS[tid](task_dir)
        grader, traps = _build_eval_artifacts(tid, ref, diag)

        # Self-verify reference passes and every trap fails
        ref_res = grade_submission(grader, ref)
        if not ref_res["passed"]:
            raise RuntimeError(f"Reference answer failed grader for {tid}: {ref_res}")
        for trap_name, trap_obj in traps.items():
            trap_res = grade_submission(grader, trap_obj["submission"])
            if trap_res["passed"]:
                raise RuntimeError(
                    f"Trap answer '{trap_name}' unexpectedly PASSED grader for {tid}: {trap_res}"
                )

        eval_payload = {
            "task_id": tid,
            "stage": spec["stage"],
            "capability": spec["capability"],
            "reference_answer": ref,
            "grader": grader,
            "trap_answers": traps,
            "diagnostics": diag,
        }
        eval_path = eval_root / f"{tid}.json"
        _write_json_deterministic(eval_path, eval_payload)

        # Record relative file hashes
        rel_files = []
        for fname in sorted(["prompt.md", "task.json"] + list(spec["input_files"])):
            fpath = task_dir / fname
            rel_files.append(
                {
                    "path": f"solver_inputs/{tid}/{fname}",
                    "bytes": fpath.stat().st_size,
                    "sha256": _sha256_file(fpath),
                }
            )
        manifest_tasks.append(
            {
                "task_id": tid,
                "stage": spec["stage"],
                "capability": spec["capability"],
                "title": spec["title"],
                "solver_input_dir": f"solver_inputs/{tid}",
                "prompt_path": f"solver_inputs/{tid}/prompt.md",
                "controller_eval_path": f"controller_evals/{tid}.json",
                "controller_eval_sha256": _sha256_file(eval_path),
                "solver_files": rel_files,
            }
        )

    # Compute deterministic suite-level content SHA-256 over all relative paths & hashes
    hasher = hashlib.sha256()
    for t in manifest_tasks:
        for fmeta in t["solver_files"]:
            hasher.update(f"{fmeta['path']}:{fmeta['sha256']}\n".encode("utf-8"))
        hasher.update(
            f"{t['controller_eval_path']}:{t['controller_eval_sha256']}\n".encode("utf-8")
        )

    manifest = {
        "suite_name": SUITE_NAME,
        "suite_version": SUITE_VERSION,
        "seed": seed,
        "n_tasks": len(manifest_tasks),
        "content_sha256": hasher.hexdigest(),
        "tasks": manifest_tasks,
    }
    _write_json_deterministic(base / "manifest.json", manifest)
    return manifest
