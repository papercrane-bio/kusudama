"""Workspace-only instructions shared by local and container solvers."""

from __future__ import annotations

import json

GUARD = (
    "You are running inside an automated evaluation sandbox. Work strictly inside your current "
    "workspace directory (`data/` and local scratch files). Do NOT read files outside this "
    "workspace, do NOT load external skills, and do NOT invoke `claude`, `codex`, `gemini`, "
    "or subagent tools."
)
ADVISORY_CHECKLIST = """Advisory checks, where applicable:
Read any README or metadata files in data/ first. Inspect all files, columns, ID schemes (such as mixed sample or cell-line identifiers), assay layers, and units before forming a hypothesis. Check sign conventions against the measurements: depletion versus enrichment, lower AUC as sensitivity, the direction of A minus B, and concordance between alteration type (gain-of-function vs loss-of-function mutation, copy-number amplification vs loss) and biological driver role.
Separate signal from artifacts. Check plate positions across different entities, guide-level multi-locus QC before aggregation, lineage and batch covariates, and broad cytotoxicity controls. Look for early-euthanasia attrition and survivor bias. Distinguish total exposure from unbound exposure (fu * Cmax).
Rank all eligible candidates empirically before using literature priors. A textbook pair does not outweigh stronger observations. For multi-step causal or mechanistic chains, verify exact assay timepoints, perturbation or rescue controls, and every modality (including blots and microscopy) directly from data before ordering links or rejecting alternatives; separate distinct temporal assay layers and transient or adaptive responses from primary causal endpoints, and avoid unsupported or redundant labels.
Audit borderline and multi-association entities instead of relying on a single arbitrary tie-breaking row. Check sensitivity to median versus mean, per-replicate versus pooled estimates, and AUC versus IC50 completeness. Verify whether controls supply context or an exclusion gate.
Keep measurement scales, denominators, sample strata, and reference groups distinct unless the task specifies pooling. Check outcome and covariate columns for missingness and estimability. Where relevant, compute effect sizes with uncertainty alongside raw and adjusted p-values, applying the task's stated thresholds consistently, and include only what the requested output format allows.
Inspect image pixels directly. Cross-check quantitative pixel or component distributions when useful, including absolute healthy/control baselines rather than relative contrast alone.
Check each field, type, unit, rounding rule, disjointness, and <EVAL_ANSWER> requirement before writing the final JSON."""
TOOLKIT_GUIDE = """Optional local module pharma_toolkit.py: unbound_exposure, compare_group_estimators,
partial_correlation_panel, plate_position_excess, inspect_smarts_features, guide_qc_summary,
longitudinal_subject_summary, crop_montage_grid, brightfield_component_distribution.
Inspect signatures first. Supply explicit parameters and units; no helper is required."""


FIELD_VERIFICATION = (
    "Before submitting, choose the answer field most sensitive to an analytical choice. "
    "Identify the independent unit, denominator or reference group that the task calls for. "
    "Recompute the field from the original inputs by a second route that could disagree with the first. "
    "For example, compare a grouped result with an explicit count of distinct contributing records. "
    "If the results disagree, resolve the difference from the data before writing the answer. "
    "Keep any working notes outside the submitted answer. Skip checks that do not apply to the task."
)

_OVERRIDE_OUTPUT = (
    "Preserve all original fields. For an override, recompute every top-level field you change or add "
    "from the original inputs. Have verify_override.py print just one finite JSON object mapping exactly "
    "those fields to their recomputed values, with unique keys and no other output (64 KiB maximum)."
)


def _context(task, python):
    return (
        f"{GUARD}\nUse {python} -B for scientific Python (write scripts with file tools and run single "
        f"Python commands rather than shell compound chains; keep scratch files in the current workspace). "
        f"Treat data as read-only.\n\nTask:\n{task}"
    )


def build_solver_prompt(
    task_prompt, recon_report, contract, *, answer_filename, python_bin, enable_checklists, enable_toolkit,
    max_turns=None, benchmark_mode=False,
):
    parts = [_context(task_prompt, python_bin), f"Inventory: {json.dumps(recon_report)}"]
    if enable_checklists:
        parts.append(ADVISORY_CHECKLIST)
    if enable_toolkit:
        parts.append(TOOLKIT_GUIDE)
    if contract.fields:
        parts.append(f"Parsed field names (task takes precedence): {', '.join(contract.fields)}")
    if max_turns is not None:
        output = (f"Write the complete finite JSON answer to {answer_filename}." if benchmark_mode else
                  "If the task requires no file, return the complete finite JSON answer directly.")
        parts.append(f"Within {max_turns} turns, batch related inspection and calculation, write every "
                     f"requested artifact, and finish promptly in the requested format. {output}")
    else:
        parts.append(
            "Consolidate exploration, computation, and edge-case checks into 2 to 4 self-contained Python "
            f"scripts rather than dozens of tiny commands. Write a provisional finite JSON answer to "
            f"{answer_filename} once core checks pass, refine if needed, and summarize the computed evidence."
        )
    return "\n\n".join(parts)


def build_repair_prompt(task_prompt, current_answer, violations, *, answer_filename, python_bin):
    return (
        f"{_context(task_prompt, python_bin)}\nDraft: {json.dumps(current_answer)}\n"
        f"Advisory contract warnings: {json.dumps(violations)}\n"
        f"Repair the draft against the task and write the complete JSON object to {answer_filename}."
    )


def build_critic_prompt(
    task_prompt,
    recon_report,
    draft_answer,
    solver_summary,
    *,
    answer_filename,
    python_bin,
    enable_checklists=False,
    enable_field_verification=False,
):
    checks = (
        " (checking README/metadata, sign and alteration-role concordance, borderline entities, and any images)"
        if enable_checklists
        else ""
    )
    return (
        f"{_context(task_prompt, python_bin)}\nInventory: {json.dumps(recon_report)}\n"
        f"Draft: {json.dumps(draft_answer)}\nEvidence notes: {solver_summary}\n"
        f"Run independent verification code on data/{checks}. To override, write verify_override.py that "
        "prints computed evidence for the disputed field and exits 0 within 60 seconds, without "
        "subprocesses or data writes. If inconclusive, keep the draft. "
        'Write critic_verdict.json: {"action":"keep" or "override", "disputed_fields":[...], '
        '"answer":{...}, "rationale":"..."}.'
    ) + ("\n\n" + _OVERRIDE_OUTPUT if enable_field_verification else "")


def build_adjudicator_prompt(
    task_prompt,
    recon_report,
    cand_1,
    cand_2,
    *,
    answer_filename,
    python_bin,
    enable_checklists=False,
    enable_field_verification=False,
):
    checks = (
        " (checking README/metadata, sign/alteration concordance, timepoints/perturbation controls, and visual inspection of any images)"
        if enable_checklists
        else ""
    )
    return (
        f"{_context(task_prompt, python_bin)}\nInventory: {json.dumps(recon_report)}\n"
        f"Candidate 1: {json.dumps(cand_1)}\nCandidate 2: {json.dumps(cand_2)}\n"
        f"First identify every exact difference between Candidate 1 and Candidate 2. Test each disputed "
        f"assumption directly on data/{checks}. Write verify_override.py "
        "that prints computed decisive evidence and exits 0 within 60 seconds, without subprocesses or "
        'data writes. Write adjudication_verdict.json: {"chosen":"candidate_1" or "candidate_2" or '
        '"synthesized", "answer":{...}, "decisive_evidence":"...", "conclusive":true or false}. '
        "If inconclusive, Candidate 1 stands."
    ) + ("\n\n" + _OVERRIDE_OUTPUT if enable_field_verification else "")
