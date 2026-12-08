"""Self-contained verification suite for the preclinical pharmacology holdout."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from benchmarks.txbench_holdout.suite import (
    DEFAULT_SEED,
    REQUIRED_STAGES,
    TASK_SPECS,
    _read_png_rgb,
    compute_reference_answers,
    grade_answer,
    materialize_suite,
    materialize_task,
)

SUPPORTED_GRADER_TYPES = {
    "numeric_tolerance",
    "label_set_jaccard",
    "marker_gene_precision_recall",
    "multiple_choice",
    "all_of",
}

FORBIDDEN_LEAKAGE_KEYS = (
    '"grader"',
    '"ground_truth"',
    '"ground_truth_labels"',
    '"canonical_markers"',
    '"correct_answer"',
    '"trap_answers"',
    '"reference_answer"',
    '"notes"',
)

FORBIDDEN_TRAP_TERMS = (
    "trap",
    "decoy",
    "mirage",
    "survivor_bias",
    "survivor bias",
    "pseudoreplication",
    "hook effect",
    "edge_artifact",
    "pains",
    "promiscuous",
    "amplicon_artifact",
    "mist_mismatch",
    "naive_",
)

# Balanced multiple-choice/arm codebooks explicitly presented equally in prompts
BALANCED_CODEBOOK_TOKENS: dict[str, set[str]] = {
    "holdout_s1_patient_compartment": {"A", "B", "C", "D", "MOD-A", "MOD-B", "MOD-C", "MOD-D"},
    "holdout_s3_growth_rate_response": {
        "A", "B", "C", "D", "E", "F",
        "CL-01", "CL-02", "CL-03", "CL-04", "CL-05", "CL-06",
    },
    "holdout_s6_ptm_timecourse": {"A", "B", "C", "D"},
    "holdout_s8_tox_species_mismatch": {"A", "B", "C", "D", "DEV-A", "DEV-B", "DEV-C", "DEV-D"},
    "holdout_s8_multiplex_if_image": {"A", "B", "C", "D", "CAND-1", "CAND-2", "CAND-3", "CAND-4"},
    "holdout_s9_translational_in_vivo_image": {
        "A", "B", "C", "D",
        "ARM-0", "ARM-1", "ARM-2", "ARM-3", "ARM-4",
    },
}


def _tree_sha256_map(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = str(path.relative_to(root))
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _collect_grader_types(grader: dict[str, Any], acc: set[str]) -> None:
    gtype = grader["type"]
    acc.add(gtype)
    if gtype == "all_of":
        for child in grader["config"]["children"]:
            _collect_grader_types(child, acc)


def _validate_grader_schema(testcase: unittest.TestCase, grader: dict[str, Any]) -> None:
    testcase.assertIn("type", grader)
    testcase.assertIn("config", grader)
    gtype = grader["type"]
    cfg = grader["config"]
    testcase.assertIn(gtype, SUPPORTED_GRADER_TYPES)

    if gtype == "multiple_choice":
        testcase.assertIsInstance(cfg.get("correct_answer"), str)
    elif gtype == "numeric_tolerance":
        gt = cfg.get("ground_truth")
        tols = cfg.get("tolerances")
        testcase.assertIsInstance(gt, dict)
        testcase.assertIsInstance(tols, dict)
        testcase.assertEqual(set(gt.keys()), set(tols.keys()))
        for field, tol in tols.items():
            testcase.assertIn(tol["type"], ("absolute", "relative"))
            if tol["type"] == "absolute":
                testcase.assertTrue(
                    "value" in tol or ("lower" in tol and "upper" in tol),
                    f"Invalid absolute tolerance for {field}: {tol}",
                )
            else:
                testcase.assertIn("value", tol)
    elif gtype == "label_set_jaccard":
        testcase.assertIsInstance(cfg.get("answer_field"), str)
        testcase.assertIsInstance(cfg.get("ground_truth_labels"), list)
        testcase.assertIn("pass_threshold", cfg.get("scoring", {}))
    elif gtype == "marker_gene_precision_recall":
        testcase.assertIsInstance(cfg.get("answer_field"), str)
        testcase.assertIsInstance(cfg.get("canonical_markers"), list)
        pt = cfg.get("scoring", {}).get("pass_thresholds", {})
        testcase.assertIn("precision_at_k", pt)
        testcase.assertIn("recall_at_k", pt)
    elif gtype == "all_of":
        testcase.assertIsInstance(cfg.get("children"), list)
        testcase.assertGreater(len(cfg["children"]), 0)
        testcase.assertEqual(cfg.get("pass_rule"), "all")
        for child in cfg["children"]:
            _validate_grader_schema(testcase, child)


def _check_smiles_syntax(smiles: str) -> None:
    if not smiles or any(ch.isspace() for ch in smiles):
        raise AssertionError(f"Invalid whitespace/empty SMILES: {smiles!r}")
    depth = 0
    bracket = False
    ring_counts: dict[str, int] = {}
    i = 0
    while i < len(smiles):
        ch = smiles[i]
        if ch == "[":
            if bracket:
                raise AssertionError(f"Nested '[' in SMILES: {smiles}")
            bracket = True
        elif ch == "]":
            if not bracket:
                raise AssertionError(f"Unmatched ']' in SMILES: {smiles}")
            bracket = False
        elif not bracket:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    raise AssertionError(f"Unmatched ')' in SMILES: {smiles}")
            elif ch.isdigit():
                ring_counts[ch] = ring_counts.get(ch, 0) + 1
        i += 1
    if bracket or depth != 0:
        raise AssertionError(f"Unbalanced brackets/parens in SMILES: {smiles}")
    for digit, cnt in ring_counts.items():
        if cnt % 2 != 0:
            raise AssertionError(f"Unclosed ring digit {digit} in SMILES: {smiles}")


class TestTxBenchHoldoutSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory(prefix="txbench_holdout_test_")
        cls.out_dir = Path(cls._tmp_dir.name) / "suite_run_1"
        cls.manifest = materialize_suite(cls.out_dir, seed=DEFAULT_SEED)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def test_a_deterministic_materialization_sha256(self) -> None:
        with tempfile.TemporaryDirectory(prefix="txbench_holdout_det_") as tmp2:
            out_dir_2 = Path(tmp2) / "suite_run_2"
            materialize_suite(out_dir_2, seed=DEFAULT_SEED)
            h1 = _tree_sha256_map(self.out_dir)
            h2 = _tree_sha256_map(out_dir_2)
            self.assertEqual(h1, h2, "Materialization is not byte-for-byte deterministic")

            # Standalone materialize_task must produce identical data bytes for each task
            for spec in TASK_SPECS:
                tid = spec["id"]
                single_dir = Path(tmp2) / "single" / tid
                materialize_task(tid, single_dir, seed=DEFAULT_SEED)
                suite_data_dir = self.out_dir / "solver_inputs" / tid / "data"
                self.assertEqual(
                    _tree_sha256_map(single_dir),
                    _tree_sha256_map(suite_data_dir),
                    f"Standalone materialize_task diverged for {tid}",
                )

    def test_b_stage_and_image_coverage(self) -> None:
        self.assertEqual(len(TASK_SPECS), 12)
        self.assertEqual(self.manifest["task_count"], 12)
        ids = [s["id"] for s in TASK_SPECS]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs detected")

        stages = {s["stage"] for s in TASK_SPECS}
        self.assertEqual(stages, set(REQUIRED_STAGES))

        image_tasks = [s for s in TASK_SPECS if s["has_images"]]
        self.assertGreaterEqual(len(image_tasks), 2)

        grader_types_used: set[str] = set()
        for spec in TASK_SPECS:
            _validate_grader_schema(self, spec["grader"])
            _collect_grader_types(spec["grader"], grader_types_used)
            data_dir = self.out_dir / "solver_inputs" / spec["id"] / "data"
            pngs = sorted(data_dir.glob("*.png"))
            if spec["has_images"]:
                self.assertGreaterEqual(len(pngs), 1, f"Expected PNG in {spec['id']}")
                for png in pngs:
                    w, h, rgb = _read_png_rgb(png)
                    self.assertGreater(w, 100)
                    self.assertGreater(h, 100)
                    self.assertEqual(len(rgb), w * h * 3)
            else:
                self.assertEqual(len(pngs), 0)

        # Ensure all 5 structured grader types are actively exercised
        self.assertEqual(grader_types_used, SUPPORTED_GRADER_TYPES)

    def test_c_recomputed_reference_answers_pass_all_graders(self) -> None:
        recomputed = compute_reference_answers(self.out_dir)
        self.assertEqual(len(recomputed), 12)

        for spec in TASK_SPECS:
            tid = spec["id"]
            eval_path = self.out_dir / "controller_evals" / tid / "eval.json"
            self.assertTrue(eval_path.is_file())
            ev = json.loads(eval_path.read_text(encoding="utf-8"))

            for req_key in ("id", "task", "metadata", "data_dir", "grader", "notes"):
                self.assertIn(req_key, ev)
            self.assertEqual(ev["data_dir"], f"solver_inputs/{tid}/data")
            self.assertEqual(recomputed[tid], ev["metadata"]["reference_answer"])
            self.assertEqual(recomputed[tid], spec["reference_answer"])

            passed, detail = grade_answer(ev["grader"], recomputed[tid])
            self.assertTrue(
                passed,
                f"Recomputed reference answer failed grader for {tid}: {detail}",
            )

    def test_d_all_trap_answers_fail_graders(self) -> None:
        for spec in TASK_SPECS:
            tid = spec["id"]
            traps = spec["trap_answers"]
            self.assertIsInstance(traps, dict)
            self.assertGreaterEqual(
                len(traps), 2, f"Task {tid} must document at least 2 trap answers"
            )
            ev = json.loads(
                (self.out_dir / "controller_evals" / tid / "eval.json").read_text(encoding="utf-8")
            )
            for trap_name, trap_ans in traps.items():
                passed, detail = grade_answer(ev["grader"], trap_ans)
                self.assertFalse(
                    passed,
                    f"Trap {trap_name!r} unexpectedly PASSED grader for {tid}: {detail}",
                )

    def test_e_zero_leakage_and_prompt_hygiene(self) -> None:
        solver_root = self.out_dir / "solver_inputs"
        self.assertTrue(solver_root.is_dir())

        # No eval.json or manifest.json anywhere under solver_inputs/
        self.assertEqual(list(solver_root.rglob("eval.json")), [])
        self.assertEqual(list(solver_root.rglob("manifest.json")), [])

        for spec in TASK_SPECS:
            tid = spec["id"]
            task_solver_dir = solver_root / tid
            prompt_text = (task_solver_dir / "task_prompt.txt").read_text(encoding="utf-8")
            prompt_lower = prompt_text.lower()

            # Check filenames, text content, and column headers for leaked grader keys or trap hints
            for path in sorted(p for p in task_solver_dir.rglob("*") if p.is_file()):
                name_lower = path.name.lower()
                for term in FORBIDDEN_TRAP_TERMS:
                    self.assertNotIn(term, name_lower, f"Trap hint {term!r} in filename {path}")
                if path.suffix.lower() == ".png":
                    continue
                content = path.read_text(encoding="utf-8")
                content_lower = content.lower()
                for key_tok in FORBIDDEN_LEAKAGE_KEYS:
                    self.assertNotIn(
                        key_tok, content, f"Controller key {key_tok} leaked in {path}"
                    )
                for term in FORBIDDEN_TRAP_TERMS:
                    self.assertNotIn(term, content_lower, f"Trap term {term!r} leaked in {path}")

            # Verify no non-codebook ground-truth answer strings appear in task_prompt.txt
            allowed = BALANCED_CODEBOOK_TOKENS.get(tid, set())
            ref = spec["reference_answer"]
            for field, val in ref.items():
                if isinstance(val, str):
                    if val not in allowed:
                        self.assertNotIn(
                            val, prompt_text, f"Ground truth {val!r} leaked in prompt for {tid}"
                        )
                elif isinstance(val, list):
                    for item in val:
                        s_item = str(item)
                        if s_item not in allowed:
                            self.assertNotIn(
                                s_item,
                                prompt_text,
                                f"Ground truth item {s_item!r} leaked in prompt for {tid}",
                            )
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    # Exact numeric answer string must not be given in prompt
                    num_str = str(val)
                    if len(num_str) >= 4:
                        self.assertNotIn(
                            num_str,
                            prompt_text,
                            f"Ground truth number {num_str} leaked in prompt for {tid}",
                        )

    def test_f_smiles_validity_and_image_pixel_dependence(self) -> None:
        # 1. Verify all Task 8a SMILES are syntactically valid (and RDKit-valid when installed)
        smiles_csv = (
            self.out_dir
            / "solver_inputs"
            / "holdout_s8_tox_species_mismatch"
            / "data"
            / "candidate_structures.csv"
        )
        with smiles_csv.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 4)

        rdkit_chem = None
        try:
            from rdkit import Chem  # type: ignore[import-not-found]

            rdkit_chem = Chem
        except Exception:
            rdkit_chem = None

        for r in rows:
            smi = r["smiles"]
            _check_smiles_syntax(smi)
            if rdkit_chem is not None:
                mol = rdkit_chem.MolFromSmiles(smi)
                self.assertIsNotNone(mol, f"RDKit failed to parse SMILES: {smi}")

        # 2. Prove Task 8b and Task 9 reference solvers truly depend on PNG pixels on disk
        with tempfile.TemporaryDirectory(prefix="txbench_holdout_pix_") as tmp_pix:
            pix_dir = Path(tmp_pix)
            materialize_suite(pix_dir, seed=DEFAULT_SEED)
            orig_refs = compute_reference_answers(pix_dir)

            # Corrupt Task 8b PNG with a solid neutral image -> solver must no longer recover CAND-3
            from benchmarks.txbench_holdout.suite import _RGBCanvas

            blank_if = _RGBCanvas(936, 456, bg=(40, 40, 40)).to_png_bytes()
            (
                pix_dir
                / "solver_inputs"
                / "holdout_s8_multiplex_if_image"
                / "data"
                / "if_microscopy_panel.png"
            ).write_bytes(blank_if)
            with self.assertRaises(AssertionError):
                compute_reference_answers(pix_dir)

            # Restore Task 8b and overwrite Task 9 spheroid PNG with empty brightfield -> changes fragmentation!
            materialize_task(
                "holdout_s8_multiplex_if_image",
                pix_dir / "solver_inputs" / "holdout_s8_multiplex_if_image" / "data",
                seed=DEFAULT_SEED,
            )
            blank_bf = _RGBCanvas(916, 268, bg=(220, 220, 220)).to_png_bytes()
            (
                pix_dir
                / "solver_inputs"
                / "holdout_s9_translational_in_vivo_image"
                / "data"
                / "spheroid_montage.png"
            ).write_bytes(blank_bf)
            with self.assertRaises(AssertionError):
                compute_reference_answers(pix_dir)

            # Verify original answers stayed untouched
            self.assertEqual(orig_refs["holdout_s8_multiplex_if_image"]["answer"], "C")
            self.assertEqual(orig_refs["holdout_s9_translational_in_vivo_image"]["answer"], "C")


if __name__ == "__main__":
    unittest.main()
