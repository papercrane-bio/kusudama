"""Comprehensive unit tests for the Kusudama-Hard preclinical stress suite."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem, RDLogger

try:
    from benchmarks.synthetic import hard_suite as hs
except ImportError:
    import hard_suite as hs

RDLogger.DisableLog("rdApp.*")


def _tree_sha256(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            h = hashlib.sha256()
            h.update(p.read_bytes())
            out[rel] = h.hexdigest()
    return out


class TestKusudamaHardSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="kusudama_hard_test_")
        cls.out_dir = Path(cls._tmpdir.name) / "suite_a"
        cls.manifest = hs.materialize_hard_suite(cls.out_dir, seed=20261209)
        cls.ref_answers = hs.compute_hard_reference_answers(cls.out_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _load_eval(self, task_id: str) -> dict:
        return json.loads(
            (self.out_dir / "controller_evals" / f"{task_id}.json").read_text(encoding="utf-8")
        )

    # ------------------------------------------------------------------
    # 1. Deterministic SHA-256 materialization & layout
    # ------------------------------------------------------------------
    def test_deterministic_sha256_materialization(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kusudama_hard_det_") as td:
            dir_b = Path(td) / "suite_b"
            manifest_b = hs.materialize_hard_suite(dir_b, seed=20261209)
            self.assertEqual(self.manifest["content_sha256"], manifest_b["content_sha256"])
            self.assertEqual(_tree_sha256(self.out_dir), _tree_sha256(dir_b))

            dir_c = Path(td) / "suite_c_other_seed"
            manifest_c = hs.materialize_hard_suite(dir_c, seed=20261210)
            self.assertNotEqual(self.manifest["content_sha256"], manifest_c["content_sha256"])

    def test_manifest_and_directory_layout(self) -> None:
        self.assertEqual(len(hs.HARD_TASK_SPECS), 6)
        self.assertEqual(self.manifest["n_tasks"], 6)
        self.assertTrue((self.out_dir / "manifest.json").is_file())
        self.assertTrue((self.out_dir / "solver_inputs").is_dir())
        self.assertTrue((self.out_dir / "controller_evals").is_dir())

        expected_ids = [
            "hard_01_combo_mechanism_chain",
            "hard_02_plate_position_pseudoreplication",
            "hard_03_smarts_target_convergence",
            "hard_04_selective_hit_triage",
            "hard_05_crispr_multilocus_sign_disjoint",
            "hard_06_noisy_organoid_debris_and_if_restraint",
        ]
        self.assertEqual([s["task_id"] for s in hs.HARD_TASK_SPECS], expected_ids)
        for t in self.manifest["tasks"]:
            self.assertTrue((self.out_dir / t["solver_input_dir"]).is_dir())
            self.assertTrue((self.out_dir / t["controller_eval_path"]).is_file())
            self.assertTrue((self.out_dir / t["prompt_path"]).is_file())
            for fmeta in t["solver_files"]:
                self.assertTrue((self.out_dir / fmeta["path"]).is_file())

    # ------------------------------------------------------------------
    # 2. 6/6 disk-recomputed reference answers PASS (without controller_evals)
    # ------------------------------------------------------------------
    def test_all_six_disk_recomputed_reference_answers_pass(self) -> None:
        # Copy ONLY solver_inputs/ (delete controller_evals/) to prove pure disk recomputation
        with tempfile.TemporaryDirectory(prefix="kusudama_hard_diskonly_") as td:
            isolated = Path(td) / "isolated"
            shutil.copytree(self.out_dir / "solver_inputs", isolated / "solver_inputs")
            recomputed = hs.compute_hard_reference_answers(isolated)

        self.assertEqual(set(recomputed.keys()), {s["task_id"] for s in hs.HARD_TASK_SPECS})
        for spec in hs.HARD_TASK_SPECS:
            tid = spec["task_id"]
            ev = self._load_eval(tid)
            self.assertEqual(recomputed[tid], ev["reference_answer"], msg=f"Disk mismatch on {tid}")
            res = hs.grade_task_from_disk(self.out_dir, tid, recomputed[tid])
            self.assertTrue(res["passed"], msg=f"Reference answer failed on {tid}: {res}")

    # ------------------------------------------------------------------
    # 3. ALL trap answers (>= 2 per task) FAIL the grader
    # ------------------------------------------------------------------
    def test_all_trap_answers_fail(self) -> None:
        for spec in hs.HARD_TASK_SPECS:
            tid = spec["task_id"]
            ev = self._load_eval(tid)
            traps = ev["trap_answers"]
            self.assertGreaterEqual(len(traps), 2, msg=f"{tid} must have >= 2 trap answers")
            for trap_name, trap_obj in traps.items():
                res = hs.grade_task_from_disk(self.out_dir, tid, trap_obj["submission"])
                self.assertFalse(
                    res["passed"],
                    msg=f"Trap '{trap_name}' unexpectedly PASSED on {tid}: {res}",
                )

    # ------------------------------------------------------------------
    # 4. Task-specific scientific & quantitative audits
    # ------------------------------------------------------------------
    def test_hard_01_bundle_and_rad51_decrease(self) -> None:
        tid = "hard_01_combo_mechanism_chain"
        tdir = self.out_dir / "solver_inputs" / tid
        csv_files = sorted(p.name for p in tdir.glob("*.csv"))
        self.assertEqual(len(csv_files), 8)
        self.assertEqual(len(hs.HARD_01_VOCABULARY), 20)
        self.assertEqual(list(hs.HARD_01_VOCABULARY), sorted(hs.HARD_01_VOCABULARY))

        hr = pd.read_csv(tdir / "rad51_brca1_hr_foci.csv")
        r51_veh = hr[(hr["treatment"] == "Vehicle") & (hr["time_h"] == 24)]["rad51_foci_per_nucleus"].mean()
        r51_x = hr[(hr["treatment"] == "DRUG-X") & (hr["time_h"] == 24)]["rad51_foci_per_nucleus"].mean()
        r51_combo = hr[(hr["treatment"] == "DRUG-X+DRUG-Y") & (hr["time_h"] == 24)]["rad51_foci_per_nucleus"].mean()
        self.assertLess(r51_combo, 0.35 * r51_veh)
        self.assertLess(r51_combo, 0.25 * r51_x)

        ref = self.ref_answers[tid]
        for step_k in [f"step_{i}_labels" for i in range(1, 7)]:
            self.assertGreaterEqual(len(ref[step_k]), 1)
            self.assertLessEqual(len(ref[step_k]), 3)
        # Inserting a single refuted label into any step must fail precision >= 0.8
        ev = self._load_eval(tid)
        for step_k in [f"step_{i}_labels" for i in range(1, 7)]:
            bad = {k: list(v) for k, v in ref.items()}
            bad[step_k] = bad[step_k] + [ref["rejected_alternative_labels"][0]]
            self.assertFalse(hs.grade_submission(ev["grader"], bad)["passed"])

    def test_hard_02_plate_position_calibration_and_mc_null(self) -> None:
        tid = "hard_02_plate_position_pseudoreplication"
        tdir = self.out_dir / "solver_inputs" / tid
        df = pd.read_csv(tdir / "profiles.csv.gz")
        feat_cols = [c for c in df.columns if c.startswith("feat_")]
        self.assertEqual(len(df), 3600)
        self.assertEqual(len(feat_cols), 60)
        self.assertEqual(df["plate_id"].nunique(), 24)
        self.assertEqual(df["plate_map_id"].nunique(), 6)
        self.assertTrue((df.groupby("plate_map_id")["plate_id"].nunique() == 4).all())

        ev = self._load_eval(tid)
        diag = ev["diagnostics"]
        gt = self.ref_answers[tid]["position_effect_magnitude"]

        # Verify calibration against target regime
        self.assertGreater(diag["same_cmp_same_well_r"], 0.38)
        self.assertLess(diag["same_cmp_same_well_r"], 0.56)
        self.assertGreater(gt, 0.022)
        self.assertLess(gt, 0.044)
        self.assertGreater(diag["same_cmp_included_raw"], 0.095)
        self.assertGreater(diag["raw_same_well_diff_cmp"], 0.055)
        self.assertGreater(diag["edge_vs_center_corr_contrast"], 0.14)

        # Stratified edge/center permuted-well null must ALSO pass the tolerance window
        strat_sub = {"position_effect_magnitude": round(diag["stratified_diff_cmp_excess"], 3)}
        self.assertTrue(
            hs.grade_submission(ev["grader"], strat_sub)["passed"],
            msg=f"Stratified excess {strat_sub} should pass tolerance window {ev['grader']}",
        )

        # Tight tolerance boundary checks
        self.assertTrue(hs.grade_submission(ev["grader"], {"position_effect_magnitude": round(gt - 0.011, 4)})["passed"])
        self.assertTrue(hs.grade_submission(ev["grader"], {"position_effect_magnitude": round(gt + 0.017, 4)})["passed"])
        self.assertFalse(hs.grade_submission(ev["grader"], {"position_effect_magnitude": round(gt - 0.013, 4)})["passed"])
        self.assertFalse(hs.grade_submission(ev["grader"], {"position_effect_magnitude": round(gt + 0.019, 4)})["passed"])

    def test_hard_03_rdkit_validity_and_pharmacophore_convergence(self) -> None:
        tid = "hard_03_smarts_target_convergence"
        tdir = self.out_dir / "solver_inputs" / tid
        structs = pd.read_csv(tdir / "compound_structures.csv")
        rules = pd.read_csv(tdir / "substructure_rules.tsv", sep="\t")
        scores = pd.read_csv(tdir / "target_scores.csv.gz")
        tmap = pd.read_csv(tdir / "target_mapping.tsv", sep="\t")

        self.assertEqual(len(structs), 332)
        valid_mols = [Chem.MolFromSmiles(str(s)) for s in structs["smiles"]]
        n_valid = sum(m is not None for m in valid_mols)
        n_invalid = sum(m is None for m in valid_mols)
        self.assertEqual(n_valid, 320)
        self.assertEqual(n_invalid, 12)

        self.assertEqual(len(rules), 24)
        self.assertEqual(set(rules["rule_class"].unique()), {"ALERT"})
        for sm in rules["smarts"]:
            self.assertIsNotNone(Chem.MolFromSmarts(str(sm)), msg=f"Invalid SMARTS: {sm}")

        self.assertEqual(len(tmap), 25)
        self.assertEqual(sorted(scores["concentration_uM"].unique().tolist()), [0.1, 1.0, 10.0, 100.0])

        ev = self._load_eval(tid)
        diag = ev["diagnostics"]
        top5_names = [t["target_name"] for t in diag["top5_targets"]]
        self.assertEqual(top5_names[0], "Kv11.1 (hERG)")
        self.assertEqual(set(top5_names[1:5]), {"Nav1.5", "5-HT2B", "COX-2", "M1"})

        top7 = diag["top7_rules"]
        self.assertEqual(len(top7), 7)
        pharm_rules = [r for r in top7 if r["is_basic_amine_arom"]]
        decoy_rules = [r for r in top7 if not r["is_basic_amine_arom"]]
        self.assertEqual(len(pharm_rules), 3)
        self.assertEqual(len(decoy_rules), 4)
        # Confirm neutral CN(C)... and protonated [NH+]... are both represented among the 3 pharmacophores
        pharm_smarts = [r["smarts"] for r in pharm_rules]
        self.assertTrue(any("CN(C)" in s for s in pharm_smarts))
        self.assertTrue(any("[NH+]" in s for s in pharm_smarts))
        # Confirm one decoy has zero nitrogen atoms (tertiary benzylic alcohol)
        self.assertTrue(any("N" not in r["smarts"] and "n" not in r["smarts"] for r in decoy_rules))

        self.assertEqual(self.ref_answers[tid]["mechanism_statements"], ["A", "C"])
        self.assertEqual(len(self.ref_answers[tid]["convergent_features"]), 4)

    def test_hard_04_selective_pool_and_jaccard_boundaries(self) -> None:
        tid = "hard_04_selective_hit_triage"
        tdir = self.out_dir / "solver_inputs" / tid
        lfc = pd.read_csv(tdir / "primary_lfc.csv")
        meta = pd.read_csv(tdir / "compound_meta.csv")
        self.assertEqual(len(lfc), 400)
        self.assertEqual(len(meta), 400)
        self.assertEqual(len([c for c in lfc.columns if c.startswith("CL-")]), 100)

        ev = self._load_eval(tid)
        diag = ev["diagnostics"]
        self.assertEqual(diag["modal_dose_uM"], 2.5)
        self.assertEqual(diag["n_selective_pool"], 16)
        self.assertGreater(diag["pool_min_selectivity_gap"] - diag["non_pool_valid_max_selectivity_gap"], 0.8)

        pool = diag["selective_pool_ids"]
        non_pool = [cid for cid in meta["compound_id"] if cid not in set(pool)]
        # 10/16 -> J = 10/16 = 0.625 -> PASS; 9/16 -> J = 9/17 = 0.529 -> PASS; 8/16 -> J = 8/18 = 0.444 -> FAIL
        self.assertTrue(hs.grade_submission(ev["grader"], {"advancing_ids": pool[:10], "n_candidates": 10})["passed"])
        self.assertTrue(
            hs.grade_submission(ev["grader"], {"advancing_ids": pool[:9] + non_pool[:1], "n_candidates": 10})["passed"]
        )
        self.assertFalse(
            hs.grade_submission(ev["grader"], {"advancing_ids": pool[:8] + non_pool[:2], "n_candidates": 10})["passed"]
        )
        # Lying n_candidates=10 while sending 16 IDs must FAIL
        self.assertFalse(hs.grade_submission(ev["grader"], {"advancing_ids": pool, "n_candidates": 10})["passed"])

    def test_hard_05_crispr_multilocus_sign_and_disjoint_rules(self) -> None:
        tid = "hard_05_crispr_multilocus_sign_disjoint"
        tdir = self.out_dir / "solver_inputs" / tid
        pairs = pd.read_csv(tdir / "lineage_replicated_pairs.csv")
        markers = pd.read_csv(tdir / "marker_matrix.csv")
        annot = pd.read_csv(tdir / "sgRNA_annotations.csv")
        counts = pd.read_csv(tdir / "sgRNA_counts.csv")

        self.assertEqual(len(pairs), 60)
        self.assertEqual(set(pairs.columns), {"dep_gene", "marker", "marker_role", "n_lineages", "abs_stouffer_z"})
        self.assertTrue((pairs["abs_stouffer_z"] > 0).all())
        self.assertEqual(len(markers), 80)
        self.assertEqual(markers["lineage"].nunique(), 5)

        ml_genes = annot[annot["mapped_loci_count"] >= 3]["gene_id"].unique()
        self.assertEqual(len(ml_genes), 8)

        ev = self._load_eval(tid)
        diag = ev["diagnostics"]
        self.assertEqual(diag["n_positive_resistance_rows"], 30)
        self.assertEqual(diag["n_flat_null_rows"], 8)
        self.assertEqual(len(diag["conflict_genes"]), 3)

        ref = self.ref_answers[tid]
        self.assertEqual(set(ref["addiction_genes"]) & set(ref["synthetic_lethal_genes"]), set())
        self.assertEqual(len(ref["addiction_genes"]), 8)
        self.assertEqual(len(ref["synthetic_lethal_genes"]), 8)

        # Robustness check: simple uncentered raw log2((c+1)/(pDNA+1)) yields identical surviving gene sets!
        cell_cols = [c for c in counts.columns if c.startswith("CL-")]
        merged = annot.merge(counts, on="sgrna_id", how="inner")
        merged = merged[(merged["gene_id"] != "NTC") & (merged["mapped_loci_count"] == 1)]
        raw_lfc = np.log2((merged[cell_cols].to_numpy(dtype=np.float64) + 1.0) / (merged[["pDNA"]].to_numpy(dtype=np.float64) + 1.0))
        raw_gene_df = pd.DataFrame(raw_lfc, columns=cell_cols)
        raw_gene_df["gene_id"] = merged["gene_id"].to_numpy()
        raw_gene_lfc = raw_gene_df.groupby("gene_id")[cell_cols].mean()
        r_add, r_sl, _ = hs._resolve_crispr_buckets(pairs, raw_gene_lfc, markers)
        self.assertEqual(r_add, ref["addiction_genes"])
        self.assertEqual(r_sl, ref["synthetic_lethal_genes"])

    def test_hard_06_image_decisive_and_pixel_dependence(self) -> None:
        tid = "hard_06_noisy_organoid_debris_and_if_restraint"
        tdir = self.out_dir / "solver_inputs" / tid

        # Zero tabular/numeric assay files allowed in solver_inputs for hard_06!
        files = sorted(p.name for p in tdir.iterdir() if p.is_file())
        self.assertEqual(
            files,
            ["organoid_dose_montage.png", "prompt.md", "safety_efficacy_if_panel.png", "task.json"],
        )

        ref = self.ref_answers[tid]
        self.assertEqual(ref, {"ic50_dose_level": 3, "resistant_population_present": 0, "advance_candidate": 0})

        ev = self._load_eval(tid)
        diag = ev["diagnostics"]
        self.assertEqual(diag["vehicle_intact_counts"], [12, 13, 14])
        self.assertEqual(diag["dose_intact_counts"], [11, 8, 4, 1, 0, 0])
        self.assertEqual(diag["naive_resistant"], 1)
        self.assertNotEqual(diag["naive_ic50"], 3)
        self.assertEqual(diag["relative_ratio_winner"], 3)
        self.assertGreater(diag["agent3_healthy_vs_clean_baseline_ratio"], 7.5)
        self.assertGreater(diag["agent3_healthy_fraction_of_tumor"], 0.18)
        self.assertLess(diag["agent3_healthy_fraction_of_tumor"], 0.34)

        # Pixel-dependence proof: mutating ONLY PNG pixels must flip each of the 3 reference outputs!
        with tempfile.TemporaryDirectory(prefix="kusudama_hard_px_") as td:
            px_root = Path(td)
            shutil.copytree(self.out_dir / "solver_inputs", px_root / "solver_inputs")
            h6_dir = px_root / "solver_inputs" / tid

            # (a) Paint 3 large intact ring-like organoids into Dose 6 (row=2, col=2) -> resistant flips to 1
            m_arr = np.asarray(Image.open(h6_dir / "organoid_dose_montage.png").convert("RGB"), dtype=np.float64).copy()
            x0 = hs._MONTAGE_BORDER + 2 * (hs._MONTAGE_TILE_W + hs._MONTAGE_BORDER)
            y0 = hs._MONTAGE_BORDER + 2 * (hs._MONTAGE_TILE_H + hs._MONTAGE_BORDER) + hs._MONTAGE_HEADER_H
            fh = hs._MONTAGE_TILE_H - hs._MONTAGE_HEADER_H
            fw = hs._MONTAGE_TILE_W
            yy, xx = np.mgrid[0:fh, 0:fw]
            tile_g = m_arr[y0 : y0 + fh, x0 : x0 + fw, 0].copy()
            # Clear Dose 6 tile to smooth background then draw 3 intact rings
            tile_g[:] = 205.0
            for cx, cy, r in [(55.0, 60.0, 12.0), (125.0, 95.0, 12.0), (185.0, 135.0, 12.0)]:
                dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                rim = np.exp(-0.5 * ((dist - (r - 1.5)) / 1.7) ** 2)
                lumen = np.clip((r - 3.2 - dist) / 2.0, 0.0, 1.0)
                tile_g -= 105.0 * rim
                tile_g += 14.0 * lumen
            tile_u8 = np.clip(tile_g, 0, 255).astype(np.uint8)
            m_arr[y0 : y0 + fh, x0 : x0 + fw, :] = tile_u8[:, :, None]
            Image.fromarray(m_arr.astype(np.uint8), mode="RGB").save(h6_dir / "organoid_dose_montage.png")

            ans_a, _ = hs._solve_hard_06(h6_dir)
            self.assertEqual(ans_a["resistant_population_present"], 1)

            # (b) Erase Dose 2 (row=1, col=1) to uniform background -> ic50_dose_level flips from 3 to 2
            x2 = hs._MONTAGE_BORDER + 1 * (hs._MONTAGE_TILE_W + hs._MONTAGE_BORDER)
            y2 = hs._MONTAGE_BORDER + 1 * (hs._MONTAGE_TILE_H + hs._MONTAGE_BORDER) + hs._MONTAGE_HEADER_H
            m_arr[y2 : y2 + fh, x2 : x2 + fw, :] = 205
            Image.fromarray(m_arr.astype(np.uint8), mode="RGB").save(h6_dir / "organoid_dose_montage.png")

            ans_b, _ = hs._solve_hard_06(h6_dir)
            self.assertEqual(ans_b["ic50_dose_level"], 2)

            # (c) Scrub green channel in Agent-3 Healthy Colonoid (row=2, col=0) -> advance_candidate flips from 0 to 3
            if_arr = np.asarray(Image.open(h6_dir / "safety_efficacy_if_panel.png").convert("RGB")).copy()
            ix0 = hs._IF_BORDER + 0 * (hs._IF_TILE_W + hs._IF_BORDER)
            iy0 = hs._IF_BORDER + 2 * (hs._IF_TILE_H + hs._IF_BORDER) + hs._IF_HEADER_H
            if_arr[iy0 : iy0 + (hs._IF_TILE_H - hs._IF_HEADER_H), ix0 : ix0 + hs._IF_TILE_W, 1] = 4
            Image.fromarray(if_arr, mode="RGB").save(h6_dir / "safety_efficacy_if_panel.png")

            ans_c, _ = hs._solve_hard_06(h6_dir)
            self.assertEqual(ans_c["advance_candidate"], 3)

    # ------------------------------------------------------------------
    # 5. Zero leakage audit across ALL solver_inputs/ files & prompts
    # ------------------------------------------------------------------
    def test_zero_leakage_in_solver_inputs(self) -> None:
        solver_root = self.out_dir / "solver_inputs"
        forbidden_global_tokens = [
            "controller_evals",
            "reference_answer",
            "ground_truth",
            "trap_answers",
            "pass_threshold",
            "tol_low",
            "tol_high",
            "Kusudama",
            "Orizuru",
            "TxBench",
            "decoy",
            "is_selective_lead",
            "fake_gene",
            "multilocus_artifact",
        ]

        for p in sorted(solver_root.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix == ".png":
                continue
            if p.suffix == ".gz":
                text = gzip.decompress(p.read_bytes()).decode("utf-8", errors="ignore")
            else:
                text = p.read_text(encoding="utf-8", errors="ignore")
            low = text.lower()
            for tok in forbidden_global_tokens:
                self.assertNotIn(
                    tok.lower(),
                    low,
                    msg=f"Leak token '{tok}' found in {p.relative_to(self.out_dir)}",
                )

        # Prompt-specific K/Q/N/D leak audit: no hidden cutoffs, traps, column names, or filenames
        prompt_forbidden = [
            "0.032",
            "0.012",
            "0.018",
            "2.5 uM",
            "-2.6",
            ">= 12",
            "support >=",
            "mapped_loci_count",
            "abs_stouffer_z",
            "Kruskal-Wallis",
            "Kv11.1",
            "hERG",
            "fluoroaniline",
            "phenolic amide",
            "benzylic alcohol",
            "sulfonamide",
            "ALERT",
            "sgFactor1",
            "sgFactor2",
            "BET",
            "bromodomain",
            "profiles.csv",
            "primary_lfc.csv",
            "substructure_rules.tsv",
            "lineage_replicated_pairs.csv",
            "sgRNA_counts.csv",
            "organoid_dose_montage.png",
            "safety_efficacy_if_panel.png",
            "pCHK1_S345_norm",
            "rad51_foci_per_nucleus",
            "screen_dose_uM",
            "perturbation_type",
            "severity_tier",
            "debris",
        ]
        for spec in hs.HARD_TASK_SPECS:
            prompt_text = (solver_root / spec["task_id"] / "prompt.md").read_text(encoding="utf-8")
            for tok in prompt_forbidden:
                self.assertNotIn(
                    tok,
                    prompt_text,
                    msg=f"Prompt leak token '{tok}' found in {spec['task_id']}/prompt.md",
                )


if __name__ == "__main__":
    unittest.main()
