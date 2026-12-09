"""Synthetic, holdout-independent contract and counterexample fixtures."""

from __future__ import annotations

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kusudama import contract, graders, recon, toolkit


class Graders(unittest.TestCase):
    def grade(self, kind, answer, **cfg):
        result = graders.grade_answer(answer, {"type": kind, "config": cfg})
        json.dumps(vars(result), allow_nan=False)
        return result

    def test_numeric_tolerances(self):
        for entry, inside, outside in [
            ({"value": 2}, 8, 7.9),
            ({"lower": 2, "upper": 1}, 8, 11.1),
            ({"type": "relative", "value": 0.2}, 12, 12.1),
            ({"type": "min", "value": 8}, 8, 7.9),
            ({"type": "max", "value": 15}, 15, 15.1),
        ]:
            for value, passed in [(inside, True), (outside, False)]:
                with self.subTest(entry=entry, value=value):
                    r = self.grade(
                        "numeric_tolerance",
                        {"nest": {"v": str(value)}},
                        ground_truth={"nest.v": 10},
                        tolerances={"nest.v": entry},
                    )
                    self.assertEqual((r.passed, r.score), (passed, float(passed)))
        self.assertTrue(
            self.grade(
                "numeric_tolerance",
                {"v": 2},
                ground_truth={"v": 1},
                tolerance={"type": "absolute", "value": 1},
            ).passed
        )
        self.assertFalse(
            self.grade(
                "numeric_tolerance",
                {"v": 0},
                ground_truth={"v": 0},
                tolerance={"type": "relative", "value": 0.1},
            ).passed
        )

    def test_scalar_and_list_edges(self):
        self.assertTrue(self.grade("numeric_tolerance", {"x": True}, ground_truth={"x": 1}).passed)
        self.assertFalse(
            self.grade(
                "numeric_tolerance",
                {"x": 1.1},
                ground_truth={"x": 1},
                tolerance={"type": "absolute", "value": 0.1},
            ).passed
        )
        self.assertTrue(
            self.grade(
                "label_set_jaccard",
                {"labels": [1, True, 1.5]},
                answer_field="labels",
                ground_truth_labels=["1", "True", "1.5"],
                expected_count=3,
            ).passed
        )
        for answer, passed in [({"answer": " b "}, True), ({"answer": "C"}, False), ({}, False)]:
            self.assertEqual(self.grade("multiple_choice", answer, correct_answers=["A", "B"]).passed, passed)

    def test_numeric_open_range_and_bad_config(self):
        for v in [0, 5, 10]:
            self.assertEqual(
                self.grade(
                    "numeric_range", {"x": v}, ground_truth={"x": 5}, ranges={"x": {"min": 0, "max": 10}}
                ).passed,
                v == 5,
            )
        for spec in [
            {"tolerances": {"x": {"lower": 0}}},
            {"tolerances": {"x": {"value": True}}},
            {"tolerances": {"type": "min"}},
            {"tolerances": {"x": {"type": "invalid"}}},
        ]:
            self.assertFalse(self.grade("numeric_tolerance", {"x": 1}, ground_truth={"x": 1}, **spec).passed)
        self.assertFalse(
            self.grade(
                "numeric_range", {"x": 5}, ground_truth={"x": 0}, ranges={"x": {"min": 0, "max": 10}}
            ).passed
        )

    def test_fail_closed(self):
        for answer in [
            None,
            [],
            {},
            {"x": None},
            {"x": float("nan")},
            {"x": "1e999"},
            {"x": "word"},
        ]:
            r = self.grade("numeric_tolerance", answer, ground_truth={"x": 1})
            self.assertEqual((r.passed, r.score), (False, 0))
        self.assertFalse(self.grade("unknown", {}).passed)
        self.assertEqual(self.grade("numeric_tolerance", {"x": 1}, ground_truth={"x": 1, "y": 2}).score, 0)

    def test_jaccard(self):
        cfg = {"answer_field": "items", "ground_truth_labels": ["A", "B"], "scoring": {"pass_threshold": 0.5}}
        for kind in ["label_set_jaccard", "jaccard_label_set"]:
            self.assertTrue(self.grade(kind, {"items": ["B", "B"]}, **cfg).passed)
            self.assertFalse(self.grade(kind, {"items": ["b"]}, **cfg).passed)
            for items in [["A", "A"], ["A", "B", "A"], ["A"]]:
                self.assertFalse(self.grade(kind, {"items": items}, expected_count=2, **cfg).passed)
            self.assertTrue(self.grade(kind, {"items": ["B", "A"]}, expected_count=2, **cfg).passed)

    def test_marker_modes(self):
        def grade(pred, target, thresholds, **kw):
            return self.grade(
                "marker_gene_precision_recall",
                {"m": pred},
                answer_field="m",
                canonical_markers=target,
                scoring={"pass_thresholds": thresholds},
                **kw,
            )

        r = grade(["x", "X", "Y"], ["X", "Z"], {"precision_at_k": 1 / 3, "recall_at_k": 0.5})
        self.assertTrue(r.passed)
        self.assertEqual(r.metrics, {"precision_at_k": 1 / 3, "recall_at_k": 0.5})
        self.assertFalse(grade(["X", "x"], ["X"], {"precision_at_k": 0.5}, expected_count=2).passed)
        target = {"C": ["x", "y"], "D": ["z"]}
        for minimum in [1, 2]:
            r = grade(
                {"C": ["Y"], "D": ["a"]},
                target,
                {"min_celltypes_passing": minimum, "min_recall_per_celltype": 0.5},
                expected_count=1,
            )
            self.assertEqual((r.passed, r.metrics["celltypes_passing"]), (minimum == 1, 1))

    def test_choice_and_binary_composite(self):
        choice = {"type": "multiple_choice", "config": {"correct_answer": "B", "answer_field": "pick"}}
        num = {"type": "numeric_tolerance", "config": {"ground_truth": {"n": 1}}}
        for kind in ["all_of", "composite"]:
            self.assertTrue(self.grade(kind, {"answer": " b ", "n": 1}, children=[choice, num]).passed)
            for ans, children in [
                ({"pick": "a", "answer": "B", "n": 1}, [choice, num]),
                ({"pick": "B"}, [choice, num]),
                ({}, []),
            ]:
                r = self.grade(kind, ans, children=children)
                self.assertEqual((r.passed, r.score), (False, 0))

    def test_cross_benchmark_graders_and_grade_eval(self):
        # Plural graders[] via grade_eval (multi-grader eval spec)
        multi_spec = {
            "graders": [
                {"type": "numeric_tolerance", "config": {"ground_truth": {"n": 2}, "tolerances": {"n": {"type": "absolute", "value": 0}}}},
                {"type": "multiple_choice", "config": {"answer_field": "answer", "correct_answer": "GENE_A"}},
            ]
        }
        full_pass = graders.grade_eval({"n": 2, "answer": "gene_a"}, multi_spec)
        self.assertTrue(full_pass.passed)
        self.assertEqual(full_pass.score, 1.0)
        partial = graders.grade_eval({"n": 2, "answer": "GENE_B"}, multi_spec)
        self.assertFalse(partial.passed)
        self.assertAlmostEqual(partial.score, 0.5)
        self.assertFalse(graders.grade_eval({"n": 2}, {}).passed)
        # Reject specs carrying both grader and graders, and drop non-finite answers.
        both_spec = {"grader": multi_spec["graders"][0], "graders": multi_spec["graders"]}
        self.assertFalse(graders.grade_eval({"n": 2, "answer": "GENE_A"}, both_spec).passed)
        nan_grade = graders.grade_eval({"n": float("nan"), "answer": "GENE_A"}, multi_spec)
        self.assertFalse(nan_grade.passed)
        self.assertIsNone(nan_grade.agent_answer)
        # Numeric ground-truth labels remain valid in grade_eval, and OverflowError fails closed.
        self.assertTrue(
            graders.grade_eval(
                {"k": [1, 2]},
                {"grader": {"type": "label_set_jaccard", "config": {"answer_field": "k", "ground_truth_labels": [1, 2]}}},
            ).passed
        )
        self.assertFalse(
            graders.grade_eval(
                {"answer": 1},
                {"grader": {"type": "interval_match", "config": {"min": 0, "max": 10**400}}},
            ).passed
        )
        # Non-dict tolerance entry and malformed marker child fail closed without crashing.
        self.assertFalse(
            graders.grade_eval(
                {"n": 1},
                {"grader": {"type": "numeric_tolerance", "config": {"ground_truth": {"n": 1}, "tolerances": {"n": 0.1}}}},
            ).passed
        )
        bad_marker_child = {"type": "marker_gene_precision_recall", "config": {"canonical_markers": 5}}
        self.assertFalse(
            self.grade(
                "average_of",
                {"a": "X"},
                children=[
                    {"type": "multiple_choice", "config": {"answer_field": "a", "correct_answer": "X"}},
                    bad_marker_child,
                ],
                pass_rule="min_passing",
                min_passing_children=1,
            ).passed
        )

        # average_of with weighted points, pass rules, score_scale, and fail-closed guards
        c1 = {"type": "multiple_choice", "points": 3, "config": {"answer_field": "a", "correct_answer": "X"}}
        c2 = {"type": "multiple_choice", "points": 1, "config": {"answer_field": "b", "correct_answer": "Y"}}
        avg_min = self.grade("average_of", {"a": "X", "b": "Z"}, children=[c1, c2], pass_rule="min_passing", min_passing_children=1)
        self.assertTrue(avg_min.passed)
        self.assertAlmostEqual(avg_min.score, 0.75)
        avg_pts = self.grade("average_of", {"a": "X", "b": "Z"}, children=[c1, c2], pass_rule="score_threshold", score_threshold=3.0)
        self.assertTrue(avg_pts.passed)
        avg_norm_fail = self.grade(
            "average_of", {"a": "Z", "b": "Y"}, children=[c1, c2], pass_rule="score_threshold", score_threshold=0.75, score_scale="normalized"
        )
        self.assertFalse(avg_norm_fail.passed)
        self.assertAlmostEqual(avg_norm_fail.score, 0.25)
        # Fail closed on zero thresholds, overflow weights, and malformed child specs
        self.assertFalse(self.grade("average_of", {}, children=[c1, c2], pass_rule="min_passing", min_passing_children=0).passed)
        self.assertFalse(self.grade("average_of", {}, children=[c1, c2], pass_rule="score_threshold", score_threshold=0).passed)
        huge1 = {**c1, "points": 1e308}
        huge2 = {**c2, "points": 1e308}
        self.assertFalse(self.grade("average_of", {"a": "X", "b": "Y"}, children=[huge1, huge2]).passed)
        bad_child = {"type": "misspelled_grader", "config": {}}
        self.assertFalse(
            self.grade("average_of", {"a": "X"}, children=[c1, bad_child], pass_rule="min_passing", min_passing_children=1).passed
        )
        bad_range_child = {"type": "numeric_range", "config": {"ground_truth": {"n": 1}}}
        self.assertFalse(
            self.grade("average_of", {"a": "X", "n": 1}, children=[c1, bad_range_child], pass_rule="min_passing", min_passing_children=1).passed
        )

        # distribution_comparison
        dist_cfg = {
            "ground_truth": {"total_cells": 1000, "cell_type_distribution": {"T": 60.0, "B": 40.0}},
            "tolerances": {"total_cells": {"value": 10}, "cell_type_percentages": {"value": 3.0}},
        }
        self.assertTrue(self.grade("distribution_comparison", {"total_cells": 1005, "cell_type_distribution": {"T": 62.0, "B": 38.0}}, **dist_cfg).passed)
        self.assertFalse(self.grade("distribution_comparison", {"total_cells": 1050, "cell_type_distribution": {"T": 60.0, "B": 40.0}}, **dist_cfg).passed)
        self.assertFalse(self.grade("distribution_comparison", {"total_cells": 1000, "cell_type_distribution": {"T": 60.0}}, **dist_cfg).passed)

        # longest_subsequence (including bool vs int distinction and work limit)
        lcs_cfg = {
            "answer_field": "chain",
            "ground_truth": [["A", "up"], ["B", "down"], ["C", "up"]],
            "scoring": {"pass_threshold": 0.66},
        }
        r_lcs = self.grade("longest_subsequence", {"chain": [[" a ", "UP"], ["c", "up"]]}, **lcs_cfg)
        self.assertTrue(r_lcs.passed)
        self.assertAlmostEqual(r_lcs.score, 2 / 3)
        self.assertFalse(self.grade("longest_subsequence", {"chain": [["c", "up"], ["a", "up"]]}, **lcs_cfg).passed)
        self.assertFalse(
            self.grade("longest_subsequence", {"chain": [[True]]}, answer_field="chain", ground_truth=[[1]]).passed
        )
        self.assertFalse(
            self.grade("longest_subsequence", {"chain": [[9007199254740993]]}, answer_field="chain", ground_truth=[[9007199254740992]]).passed
        )
        big_seq = [["x"]] * 1001
        self.assertFalse(
            self.grade("longest_subsequence", {"chain": big_seq}, answer_field="chain", ground_truth=big_seq).passed
        )

        # interval_match & string_match (strict types and malformed spec rejection)
        self.assertTrue(self.grade("interval_match", {"answer": 0.076}, interval="(0.07,0.08)").passed)
        self.assertTrue(self.grade("interval_match", {"answer": "0.07"}, interval="(0.07,0.08)").passed)
        self.assertFalse(self.grade("interval_match", {"answer": 0.07}, interval="(0.07,0.08)", strict_open=True).passed)
        self.assertTrue(self.grade("interval_match", {"answer": "1.52"}, interval="[1.50, 1.54]", strict_open=True).passed)
        self.assertFalse(self.grade("interval_match", {"answer": 1.60}, interval="(1.50,1.54)").passed)
        self.assertFalse(self.grade("interval_match", {"answer": -0.075}, interval="(-0.064,-0.084) ").passed)
        self.assertTrue(self.grade("interval_match", {"answer": -0.075}, interval="(-0.064,-0.084) ", allow_reversed=True).passed)
        self.assertTrue(self.grade("interval_match", {"answer": 1}, interval="[1,0)", strict_open=True, allow_reversed=True).passed)
        self.assertFalse(self.grade("interval_match", {"answer": 0}, interval="[1,0)", strict_open=True, allow_reversed=True).passed)
        self.assertTrue(self.grade("interval_match", {"answer": 0.5}, min=1, max=0, inclusive=False, allow_reversed=True).passed)
        self.assertFalse(self.grade("interval_match", {"answer": 0}, min=1, max=0, inclusive=False, allow_reversed=True).passed)
        self.assertFalse(self.grade("interval_match", {"answer": -0.075}, interval="(-0.064,-0.084)", allow_reversed="yes").passed)
        self.assertFalse(self.grade("interval_match", {"answer": "0.07"}, interval="(0.07,0.08)", inclusive="false").passed)
        self.assertFalse(self.grade("interval_match", {"answer": "0.07%%%"}, interval="(0.07,0.08)").passed)
        self.assertFalse(self.grade("interval_match", {"answer": "1_0"}, min=0, max=20).passed)
        self.assertTrue(self.grade("string_match", {"answer": "28%"}, expected="28").passed)
        # strip_commas is opt-in, rejects leading-zero decimal commas and preserves exact large-integer tolerance.
        self.assertFalse(self.grade("string_match", {"answer": 19159}, expected="19,159").passed)
        self.assertTrue(self.grade("string_match", {"answer": 19159}, expected="19,159", strip_commas=True).passed)
        self.assertTrue(self.grade("string_match", {"answer": "1,234%"}, expected="1234%", strip_percent=False, strip_commas=True).passed)
        self.assertFalse(self.grade("string_match", {"answer": "0,123"}, expected="123", strip_commas=True, relative_tolerance=0.01).passed)
        self.assertFalse(self.grade("string_match", {"answer": "12,34"}, expected="1234", strip_commas=True).passed)
        self.assertFalse(self.grade("string_match", {"answer": "9,007,199,254,740,993"}, expected="9007199254740992", strip_commas=True, relative_tolerance=0).passed)
        self.assertFalse(self.grade("string_match", {"answer": "1e9999999"}, expected="5", relative_tolerance=0.1).passed)
        self.assertFalse(self.grade("string_match", {"answer": "ab"}, expected="a,b", strip_commas=True).passed)
        self.assertFalse(self.grade("string_match", {"answer": "1"}, expected="1", strip_commas="yes").passed)
        self.assertTrue(self.grade("string_match", {"answer": 337}, expected="337").passed)
        with self.assertRaises(ValueError):
            graders.validate_eval_spec({"grader": {"type": "interval_match", "config": {"interval": "[1,0)"}}})
        graders.validate_eval_spec({"grader": {"type": "interval_match", "config": {"interval": "[1,0)", "allow_reversed": True}}})
        with self.assertRaises(ValueError):
            graders.validate_eval_spec({"grader": {"type": "string_match", "config": {"expected": "1", "strip_commas": "yes"}}})
        self.assertTrue(self.grade("string_match", {"answer": "4.82"}, expected="4.8", relative_tolerance=0.01).passed)
        self.assertFalse(self.grade("string_match", {"answer": "5.5"}, expected="4.8", relative_tolerance=0.01).passed)
        for bad_sm in [
            {"expected_values": "ABC"},
            {"expected": None},
            {"expected": float("nan")},
            {"expected": ""},
            {"expected": "%"},
            {"expected": "x", "case_sensitive": "false"},
        ]:
            self.assertFalse(self.grade("string_match", {"answer": "A"}, **bad_sm).passed)


class TempCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="secret-eval-id-")))


class Recon(TempCase):
    def test_inventory_and_headers(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from PIL import Image

        sub = self.root / "z"
        sub.mkdir()
        Image.new("RGB", (7, 3)).save(sub / "image.PNG")
        (self.root / "a.tsv").write_text("c1\tc2\nabcdefgh\t2\nx\t3\n")
        pq.write_table(pa.table({"first": [1, 2], "second": [3, 4]}), self.root / "b.parquet")
        for i in range(101):
            (self.root / f"c{i}.csv").touch()
        with (
            patch.object(Image.Image, "load", side_effect=AssertionError("pixel decode")),
            patch.object(pq, "read_table", side_effect=AssertionError("full table read")),
        ):
            info = recon.inspect_workspace(self.root, max_files=200, max_sample_rows=1, max_row_chars=4)
        self.assertEqual(info["total_files"], 104)
        a, b, last = info["files"][0], info["files"][1], info["files"][-1]
        self.assertEqual((a["columns"], a["sample_rows"], a["row_count"]), (["c1", "c2"], [["abcd"]], 2))
        self.assertEqual((b["columns"], b["row_count"]), (["first", "second"], 2))
        self.assertEqual((last["width"], last["height"], last["format"], last["mode"]), (7, 3, "PNG", "RGB"))
        small = recon.inspect_workspace(self.root, max_files=1)
        self.assertTrue(small["truncated"] and small["has_images"])
        self.assertEqual(small["image_files"], ["z/image.PNG"])
        self.assertEqual(small["image_files"], recon.scan_image_files(self.root))
        self.assertNotIn(str(self.root.parent), json.dumps(info))
        self.assertNotIn(self.root.name, json.dumps(info))

    def test_file_boundary_and_header_errors(self):
        from PIL import Image
        from pyarrow import ArrowNotImplementedError

        (self.root / "a.tif").touch()
        (self.root / "b.parquet").touch()
        with (
            patch.object(Image, "open", side_effect=Image.DecompressionBombError),
            patch("pyarrow.parquet.ParquetFile", side_effect=ArrowNotImplementedError),
        ):
            report = recon.inspect_workspace(self.root, max_files=2)
        self.assertFalse(report["truncated"])
        self.assertEqual(
            [f["error"] for f in report["files"]], ["DecompressionBombError", "ArrowNotImplementedError"]
        )
        (self.root / "c").touch()
        self.assertTrue(recon.inspect_workspace(self.root, max_files=2)["truncated"])

    def test_inventory_budget_and_exact_counts(self):
        (self.root / "a.csv").write_text(",".join(map(str, range(100))))
        (self.root / "b.txt").write_text("x" * 3000)
        for i in range(51):
            (self.root / f"{i}.png").touch()
        report = recon.inspect_workspace(self.root)
        csv, text = report["files"][-2:]
        self.assertEqual((len(csv["columns"]), csv["column_count"]), (50, 100))
        self.assertEqual(len(text["head"]), 2000)
        self.assertEqual((len(report["image_files"]), report["image_count"]), (50, 51))
        for i in range(40):
            (self.root / f"{i}.txt").write_text("測" * 2000)
        report = recon.inspect_workspace(self.root)
        self.assertTrue(report["truncated"])
        self.assertEqual(len(report["files"]), 93)
        self.assertLessEqual(len(json.dumps(report).encode()), 50_000)
        wide_dir = self.root / "wide_check"
        wide_dir.mkdir()
        (wide_dir / "narrow.csv").write_text("x,y\n" + "1,2\n" * 20)
        narrow_report = recon.inspect_workspace(wide_dir, max_text_bytes=32)
        self.assertFalse(narrow_report["truncated"])
        self.assertEqual(narrow_report["files"][0]["column_count"], 2)
        (wide_dir / "wide.csv").write_text(",".join(f"col{i}" for i in range(40)) + "\n1,2\n")
        with gzip.open(wide_dir / "wide.csv.gz", "wt", encoding="utf-8") as gz:
            gz.write(",".join(f"col{i}" for i in range(40)) + "\n1,2\n")
        wide_report = recon.inspect_workspace(wide_dir, max_text_bytes=32)
        self.assertTrue(wide_report["truncated"])
        by_path = {f["path"]: f for f in wide_report["files"]}
        self.assertIsNone(by_path["wide.csv"]["column_count"])
        self.assertIsNone(by_path["wide.csv.gz"]["column_count"])
        self.assertEqual(by_path["narrow.csv"]["column_count"], 2)

    def test_bounded_headers_and_gzip(self):
        big = self.root / "a.csv"
        with big.open("wb") as f:
            f.write(b"x,y\n1,2\n")
            f.truncate(12 * 1024**2)
        with gzip.open(self.root / "b.csv.gz", "wb") as f:
            f.write(b"x,y\n" + b"1,2\n" * 3_000_000)
        (self.root / "c.md").write_text("z" * 1000)
        reads = []

        class Guard:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.stream.close()

            def read(self, size=-1):
                if not 0 <= size <= 32:
                    raise AssertionError("read exceeded head budget")
                reads.append(size)
                return self.stream.read(size)

        opener = gzip.open
        path_open = Path.open
        with (
            patch("gzip.open", side_effect=lambda *a: Guard(opener(*a))),
            patch.object(recon, "open", create=True, side_effect=lambda p, mode: Guard(path_open(p, mode))),
        ):
            files = recon.inspect_workspace(self.root, max_text_bytes=32)["files"]
        self.assertEqual(reads, [32, 32, 32])
        self.assertIsNone(files[0]["row_count"])
        self.assertEqual(files[1]["columns"], ["x", "y"])
        self.assertIsNone(files[1]["row_count"])
        self.assertEqual(files[2]["head"], "z" * 32)

    def test_hashes_links_and_optional_headers(self):
        (self.root / "a.txt").write_bytes(b"abc")
        (self.root / "alias.png").symlink_to(self.root / "a.txt")
        before = recon.hash_directory(self.root)
        self.assertEqual(
            before, {"a.txt": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
        )
        recon.inspect_workspace(self.root)
        self.assertEqual(recon.hash_directory(self.root), before)
        (self.root / "a.txt").write_bytes(b"d")
        self.assertNotEqual(recon.hash_directory(self.root), before)
        (self.root / "x.parquet").touch()
        (self.root / "z.jpg").touch()
        with patch.dict("sys.modules", {"PIL": None, "pyarrow.parquet": None}):
            info = recon.inspect_workspace(self.root)
        self.assertTrue(all("error" in f for f in info["files"][1:]))
        self.assertNotIn(self.root.name, json.dumps(info))

    def test_bioinformatics_formats_and_str_paths(self):
        import h5py
        import openpyxl

        # Synthetic .h5ad without .X (counts in layers) and categorical obs group
        h5ad = self.root / "panel.h5ad"
        with h5py.File(h5ad, "w") as f:
            obs = f.create_group("obs")
            obs.attrs["_index"] = "_index"
            obs.create_dataset("_index", data=[b"c1", b"c2", b"c3"])
            cat = obs.create_group("batch")
            cat.create_dataset("codes", data=[0, 1, 0])
            var = f.create_group("var")
            var.attrs["_index"] = "_index"
            var.create_dataset("_index", data=[b"g1", b"g2"])
            layers = f.create_group("layers")
            layers.create_dataset("Raw_Molecules", shape=(3, 2), dtype="i4")
            obsm = f.create_group("obsm")
            obsm.create_dataset("spatial", shape=(3, 2), dtype="f4")

        # Generic .h5
        h5 = self.root / "generic.h5"
        with h5py.File(h5, "w") as f:
            f.create_dataset("counts", shape=(4, 5), dtype="i4")

        # .vcf.gz, .mtx.gz, .faa, .fastq.gz, .bed, .fai, .xlsx
        with gzip.open(self.root / "calls.vcf.gz", "wt", encoding="utf-8") as gz:
            gz.write(
                "##fileformat=VCFv4.2\n"
                "##INFO=<ID=SVTYPE,Number=1,Type=String>\n"
                "##FORMAT=<ID=GT,Number=1,Type=String>\n"
                "##contig=<ID=chr1,length=1000>\n"
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n"
                "chr1\t100\t.\tA\tG\t99\tPASS\tSVTYPE=SNP\tGT\t0/1\t0/0\n"
            )
        with gzip.open(self.root / "matrix.mtx.gz", "wt", encoding="utf-8") as gz:
            gz.write("%%MatrixMarket matrix coordinate integer general\n%\n10 5 12\n1 1 3\n")
        (self.root / "ortholog.faa").write_text(">sp1\nACDE\nFGHI\n>sp2\nACDE\n", encoding="utf-8")
        with gzip.open(self.root / "reads.fastq.gz", "wt", encoding="utf-8") as gz:
            gz.write("@r1\nACGTAC\n+\nIIIIII\n@r2\nTGCA\n+\nIIII\n")
        (self.root / "regions.bed").write_text("track name=t\nchr1\t10\t20\tp1\n", encoding="utf-8")
        (self.root / "peaks.narrowPeak").write_text("chr1\t100\t200\tpk1\t50\t.\t2.1\t4.0\t3.2\t50\n", encoding="utf-8")
        (self.root / "hallmark.gmt").write_text("HALLMARK_G2M\turl\tCDK1\tCCNB1\tPLK1\nHALLMARK_MYC\turl\tMYC\n", encoding="utf-8")
        with gzip.open(self.root / "geo.soft.gz", "wt", encoding="utf-8") as gz:
            gz.write("^SERIES = GSE00001\n!Series_title = Demo\n")
        (self.root / "genome.fai").write_text("chr1\t248956422\t52\t60\t61\n", encoding="utf-8")
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Results"
        ws.append(["gene", "log2fc"])
        ws.append(["TP53", -1.4])
        wb.save(self.root / "table.xlsx")

        # String path input must work cleanly across recon helpers.
        report = recon.inspect_workspace(str(self.root))
        self.assertEqual(recon.scan_image_files(str(self.root)), [])
        self.assertIn("panel.h5ad", recon.hash_directory(str(self.root)))
        self.assertTrue(report["has_omics"] and report["has_genomics"] and report["has_tables"])
        by_path = {f["path"]: f for f in report["files"]}

        self.assertEqual(by_path["panel.h5ad"]["n_obs"], 3)
        self.assertEqual(by_path["panel.h5ad"]["n_vars"], 2)
        self.assertFalse(by_path["panel.h5ad"]["has_X"])
        self.assertEqual(by_path["panel.h5ad"]["layers"], ["Raw_Molecules"])
        self.assertEqual(by_path["panel.h5ad"]["obsm"], ["spatial"])
        self.assertEqual(by_path["generic.h5"]["hdf5_keys"], ["counts"])
        self.assertEqual(by_path["calls.vcf.gz"]["sample_count"], 2)
        self.assertEqual(by_path["calls.vcf.gz"]["info_fields"], ["SVTYPE"])
        self.assertEqual(by_path["calls.vcf.gz"]["contig_count"], 1)
        self.assertEqual((by_path["matrix.mtx.gz"]["n_rows"], by_path["matrix.mtx.gz"]["n_cols"], by_path["matrix.mtx.gz"]["nnz"]), (10, 5, 12))
        self.assertEqual((by_path["ortholog.faa"]["headers_in_head"], by_path["ortholog.faa"]["first_seq_length"]), (2, 8))
        self.assertEqual((by_path["reads.fastq.gz"]["records_in_head"], by_path["reads.fastq.gz"]["first_read_length"]), (2, 6))
        self.assertEqual(by_path["regions.bed"]["column_count"], 4)
        self.assertEqual(by_path["peaks.narrowPeak"]["column_count"], 10)
        self.assertEqual(by_path["hallmark.gmt"]["set_count_in_head"], 2)
        self.assertEqual(by_path["hallmark.gmt"]["sample_sets"][0], {"name": "HALLMARK_G2M", "gene_count": 3})
        self.assertIn("GSE00001", by_path["geo.soft.gz"]["head"])
        self.assertEqual(by_path["genome.fai"]["column_count"], 5)
        # GMT respects max_sample_rows=0, clips >80 char names with truncated=True, and handles gzip + unicode separators.
        gmt_dir = self.root / "gmt_edge"
        gmt_dir.mkdir()
        long_name = "S_" + ("X" * 90)
        with gzip.open(gmt_dir / "sets.gmt.gz", "wt", encoding="utf-8") as gz:
            gz.write(f"{long_name}\turl\tG1\u2028G2\tG3\nSET2\turl\tG4\n")
        with gzip.open(gmt_dir / "peaks.narrowPeak.gz", "wt", encoding="utf-8") as gz:
            gz.write("chr1\t1\t50\tp1\t10\t.\t1\t2\t3\t25\n")
        (gmt_dir / "cut.soft").write_text("^SERIES = GSE99999\n" + ("!meta\n" * 40), encoding="utf-8")
        g_rep = recon.inspect_workspace(gmt_dir, max_sample_rows=0, max_text_bytes=120)
        g_by = {f["path"]: f for f in g_rep["files"]}
        self.assertTrue(g_rep["truncated"])
        self.assertEqual(g_by["sets.gmt.gz"]["sample_sets"], [])
        self.assertEqual(g_by["peaks.narrowPeak.gz"]["column_count"], 10)
        g_rep2 = recon.inspect_workspace(gmt_dir, max_sample_rows=5, max_text_bytes=4096)
        g_by2 = {f["path"]: f for f in g_rep2["files"]}
        self.assertTrue(g_rep2["truncated"])
        self.assertEqual(g_by2["sets.gmt.gz"]["set_count_in_head"], 2)
        self.assertEqual(len(g_by2["sets.gmt.gz"]["sample_sets"][0]["name"]), 80)
        g_rep_chars = recon.inspect_workspace(gmt_dir, max_sample_rows=5, max_row_chars=4, max_text_bytes=4096)
        self.assertTrue(g_rep_chars["truncated"])
        self.assertEqual(len({f["path"]: f for f in g_rep_chars["files"]}["sets.gmt.gz"]["sample_sets"][0]["name"]), 4)
        g_rep_zero = recon.inspect_workspace(gmt_dir, max_sample_rows=5, max_row_chars=0, max_text_bytes=4096)
        self.assertTrue(g_rep_zero["truncated"])
        self.assertEqual({f["path"]: f for f in g_rep_zero["files"]}["sets.gmt.gz"]["sample_sets"], [])
        soft_only = self.root / "soft_only"
        soft_only.mkdir()
        (soft_only / "cut.soft").write_text("^SERIES = GSE99999\n" + ("!meta\n" * 40), encoding="utf-8")
        self.assertTrue(recon.inspect_workspace(soft_only, max_text_bytes=64)["truncated"])
        self.assertEqual(by_path["table.xlsx"]["sheets"], ["Results"])
        self.assertEqual(by_path["table.xlsx"]["columns"], ["gene", "log2fc"])

        with patch.dict("sys.modules", {"h5py": None, "openpyxl": None}):
            missing = recon.inspect_workspace(self.root)
        missing_by_path = {f["path"]: f for f in missing["files"]}
        self.assertEqual(missing_by_path["panel.h5ad"]["error"], "ModuleNotFoundError")
        self.assertEqual(missing_by_path["table.xlsx"]["error"], "ModuleNotFoundError")

    def test_bio_recon_isolation_bounds_and_edge_cases(self):
        import zipfile
        import h5py

        # HDF5 ExternalLink must never leak outside targets; AnnData column-order wins over underscore filtering.
        outside = self.root.parent / f"{self.root.name}_outside_secret.h5"
        try:
            with h5py.File(outside, "w") as out_f:
                out_f.create_dataset("secret_key", data=[1, 2, 3])
            with h5py.File(self.root / "linked.h5", "w") as f:
                f["ext"] = h5py.ExternalLink(str(outside), "/")
                f["dangling"] = h5py.SoftLink("/missing")
                f.create_dataset("ok", data=[1, 2])
            with h5py.File(self.root / "anndata_order.h5ad", "w") as f:
                obs = f.create_group("obs")
                obs.attrs["_index"] = "cell_id"
                obs.attrs["column-order"] = [b"_batch", b"value"]
                obs.create_dataset("cell_id", data=[b"c1", b"c2"])
                obs.create_dataset("_batch", data=[0, 1])
                obs.create_dataset("value", data=[1.0, 2.0])
                var = f.create_group("var")
                var.attrs["_index"] = "_index"
                var.create_dataset("_index", data=[b"g1"])

            # Wrapped FASTQ, zero-length FASTQ, PLINK binary .bed, cut FASTA/VCF, and oversized sharedStrings.xml .xlsx.
            (self.root / "wrapped.fastq").write_text("@r1\nAC\nGT\n+\nII\nII\n@r2\nTT\n+\nII\n", encoding="utf-8")
            (self.root / "zero_len.fastq").write_text("@r1\nACGT\n+\nIIII\n@r2\n\n+\n\n\n", encoding="utf-8")
            (self.root / "plink.bed").write_bytes(b"\x6c\x1b\x01\x00\xff\xfe")
            (self.root / "long.fasta").write_text(">chr1\n" + ("A" * 500) + "\n", encoding="utf-8")
            (self.root / "cut.vcf").write_text("##fileformat=VCFv4.2\n" + ("##contig=<ID=c1>\n" * 5) + "##INFO=<ID=ALLELE_FREQ,Type=Float>\n", encoding="utf-8")
            with h5py.File(self.root / "scalar_order.h5ad", "w") as f:
                obs = f.create_group("obs")
                obs.attrs["_index"] = "_index"
                obs.attrs["column-order"] = "batch"
                obs.create_dataset("_index", data=[b"c1"])
                var = f.create_group("var")
                var.attrs["_index"] = "_index"
                var.attrs["column-order"] = h5py.Empty("f")
                var.create_dataset("_index", data=[b"g1"])
            with zipfile.ZipFile(self.root / "bomb.xlsx", "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("xl/sharedStrings.xml", "<sst>" + ("a" * 200_000) + "</sst>")

            rep = recon.inspect_workspace(self.root, max_text_bytes=128)
            raw_json = json.dumps(rep)
            self.assertNotIn("secret_key", raw_json)
            self.assertTrue(rep["truncated"])
            by_path = {f["path"]: f for f in rep["files"]}
            self.assertEqual(by_path["linked.h5"]["hdf5_summary"]["ext"]["kind"], "ExternalLink")
            self.assertEqual(by_path["linked.h5"]["hdf5_summary"]["dangling"]["kind"], "SoftLink")
            self.assertEqual(by_path["linked.h5"]["hdf5_summary"]["ok"]["kind"], "dataset")
            self.assertEqual(by_path["anndata_order.h5ad"]["obs_columns"], ["_batch", "value"])
            self.assertEqual(by_path["anndata_order.h5ad"]["n_obs"], 2)
            self.assertEqual(by_path["scalar_order.h5ad"]["obs_columns"], ["batch"])
            self.assertEqual(by_path["scalar_order.h5ad"]["var_columns"], [])
            self.assertEqual((by_path["wrapped.fastq"]["records_in_head"], by_path["wrapped.fastq"]["first_read_length"]), (2, 4))
            self.assertEqual((by_path["zero_len.fastq"]["records_in_head"], by_path["zero_len.fastq"]["first_read_length"]), (2, 4))
            self.assertEqual(by_path["plink.bed"]["binary_format"], "plink_bed")
            self.assertIsNone(by_path["long.fasta"]["first_seq_length"])
            self.assertEqual(by_path["cut.vcf"]["info_fields"], [])
            self.assertEqual(by_path["bomb.xlsx"]["skipped_reason"], "workbook_exceeds_uncompressed_limit")
        finally:
            outside.unlink(missing_ok=True)


class Contracts(TempCase):
    @staticmethod
    def parse(template, prompt=""):
        return contract.parse_task_contract(prompt + "\n<EVAL_ANSWER>" + template + "</EVAL_ANSWER>")

    def test_types_ranges_and_finiteness(self):
        c = self.parse('{"a": <int 0-6>, "b": <0 or 1>, "c": <int 0-8>, "v": <float>, "s": <str>}')
        good = {"a": 0, "b": 1, "c": 8, "v": 0, "s": "x"}
        self.assertFalse(c.is_ambiguous)
        self.assertEqual(contract.validate_answer(good, c), [])
        for k, v in [("a", 7), ("a", True), ("b", 2), ("c", -1), ("v", True), ("s", 5), ("v", math.inf)]:
            self.assertTrue(contract.validate_answer({**good, k: v}, c))
        self.assertTrue(contract.validate_answer({}, c))
        for token in ["1e999", "NaN", "-Infinity", "Infinity"]:
            with self.assertRaises(ValueError):
                contract.parse_strict_json('{"a":[' + token + "]}")

    def test_explicit_constraints_only(self):
        for instruction in [
            "Use exactly one of: A, B.",
            "Allowed labels:\n- A\n- B",
            "Allowed labels:\nA\nB",
        ]:
            c = self.parse('{"label": "<LABEL>"}', instruction)
            self.assertFalse(contract.validate_answer({"label": "A"}, c))
            self.assertTrue(contract.validate_answer({"label": "X"}, c))
        for text, must_reject in [
            ("The two lists must be disjoint.", True),
            ("The same item in both lists is a grading error.", True),
            ("Input groups are disjoint; return both lists.", False),
            ("The lists need not be disjoint.", False),
            ("Return the two lists.", False),
        ]:
            c = self.parse('{"a": [<gene>], "b": [<gene>]}', text)
            self.assertEqual(bool(contract.validate_answer({"a": ["x"], "b": ["x"]}, c)), must_reject)
            self.assertTrue(contract.validate_answer({"a": [" "], "b": []}, c))
        numeric_list = self.parse('{"ids": [<list of integers>]}')
        self.assertFalse(contract.validate_answer({"ids": [0, 2]}, numeric_list))
        self.assertTrue(contract.validate_answer({"ids": [True]}, numeric_list))
        c = self.parse('{"n_candidates": <int>, "selected": [<str>]}', "Choose exactly 2.")
        self.assertFalse(contract.validate_answer({"n_candidates": 2, "selected": ["a", "b"]}, c))
        for n, selected in [(2, ["a"]), (1, ["a", "b"])]:
            self.assertTrue(contract.validate_answer({"n_candidates": n, "selected": selected}, c))

    def test_ambiguous_contract(self):
        for c in [
            contract.parse_task_contract("Report an observation."),
            self.parse("unstructured"),
            self.parse('{"x": <unknown>}'),
            self.parse('{"x": <int or string>}'),
        ]:
            self.assertTrue(c.is_ambiguous)
            self.assertEqual(contract.validate_answer({"x": {"unknown": [2]}}, c), [])
            self.assertTrue(contract.validate_answer({"x": [math.nan]}, c))

    def test_final_response_and_scalar(self):
        template = "<EVAL_ANSWER>position: <float, rounded to 3 decimals></EVAL_ANSWER>"
        c = contract.parse_task_contract(template)
        self.assertEqual(c.format_kind, "key_value_scalar")
        self.assertIsNone(contract.extract_answer_from_final_response(template, c))
        self.assertEqual(
            contract.extract_answer_from_final_response(
                template + "\n<EVAL_ANSWER>position: -1.234</EVAL_ANSWER>", c
            ),
            {"position": -1.234},
        )
        self.assertIsNone(
            contract.extract_answer_from_final_response("<EVAL_ANSWER>position: 1e999</EVAL_ANSWER>", c)
        )
        c = self.parse('{"s": "<str>"}')
        actual = '<EVAL_ANSWER>{"s":"sample"}</EVAL_ANSWER>'
        for token in ["int", "float", "gene", "LABEL", "BRD-ID", "integer", "letter", "feature", "compound"]:
            echo = '<EVAL_ANSWER>{"s":"<' + token + '>"}</EVAL_ANSWER>'
            self.assertIsNone(contract.extract_answer_from_final_response(echo, c))
            self.assertEqual(contract.extract_answer_from_final_response(actual + echo, c), {"s": "sample"})
        self.assertIsNone(contract.extract_answer_from_final_response('{"s": "sample"}', c))
        ci = self.parse('{"x": <int 0-2>}')
        self.assertIsNone(contract.extract_answer_from_final_response('<EVAL_ANSWER>{"x": "3"}</EVAL_ANSWER>', ci))
        self.assertEqual(
            contract.extract_answer_from_final_response('<EVAL_ANSWER>{"x": "3"}</EVAL_ANSWER>', ci, strict=False),
            {"x": "3"},
        )
        self.assertIsNone(
            contract.extract_answer_from_final_response('<EVAL_ANSWER>{"x": "<int>"}</EVAL_ANSWER>', ci, strict=False)
        )
        cs = self.parse("x: <int 0-2>")
        self.assertIsNone(contract.extract_answer_from_final_response("<EVAL_ANSWER>x: bad</EVAL_ANSWER>", cs, strict=False))
        self.assertIsNone(
            contract.extract_answer_from_final_response(
                "<EVAL_ANSWER>Note: could not determine</EVAL_ANSWER>", cs, strict=False
            )
        )
        self.assertEqual(
            contract.extract_answer_from_final_response("<EVAL_ANSWER>x: 3</EVAL_ANSWER>", cs, strict=False),
            {"x": 3},
        )

    def test_prose_templates_and_literal_angle_brackets(self):
        c = self.parse('{"value": <0-1>}', "Use <EVAL_ANSWER>...</EVAL_ANSWER> as the delimiter.")
        self.assertIn("value", c.fields)
        self.assertIsNone(c.fields["value"].kind)
        self.assertFalse(contract.validate_answer({"value": 0.5}, c))

        def extract(value):
            return contract.extract_answer_from_final_response(
                "<EVAL_ANSWER>" + json.dumps({"value": value}) + "</EVAL_ANSWER>", c
            )

        text = "IC50 < 10 nM, margin > 5x"
        self.assertEqual(extract(text), {"value": text})
        self.assertIsNone(extract([{"nested": "<label>"}]))
        c = self.parse("value: <unknown>")
        self.assertEqual(
            contract.extract_answer_from_final_response("<EVAL_ANSWER>value: low</EVAL_ANSWER>", c),
            {"value": "low"},
        )

    def test_explicit_json_schema_without_eval_tag(self):
        prompt = (
            "Compute gut butyrate capacity trends.\n\n"
            "Return EXACTLY:\n"
            '{"trend": <float>, "n_genes": <int>}\n'
        )
        c = contract.parse_task_contract(prompt)
        self.assertEqual(c.format_kind, "json_object")
        self.assertFalse(c.is_ambiguous)
        self.assertFalse(c.requires_eval_tag)
        self.assertEqual(list(c.fields), ["trend", "n_genes"])
        self.assertEqual(contract.validate_answer({"trend": -0.69, "n_genes": 18}, c), [])
        self.assertTrue(contract.validate_answer({"trend": "bad", "n_genes": 18}, c))
        self.assertEqual(
            contract.extract_answer_from_final_response('Result:\n```json\n{"trend": -0.69, "n_genes": 18}\n```', c),
            {"trend": -0.69, "n_genes": 18},
        )
        self.assertEqual(
            contract.extract_answer_from_final_response('Final answer: {"trend": -0.69, "n_genes": 18}', c),
            {"trend": -0.69, "n_genes": 18},
        )
        self.assertIsNone(
            contract.extract_answer_from_final_response('{"trend": "<float>", "n_genes": "<int>"}', c)
        )
        # Outer top-level object wins over nested dict, unrelated dicts rejected even when strict=False,
        # negated directives / competing templates / <EVAL_ANSWER> placeholders stay strict, and linear on pathological braces.
        nested_resp = 'Answer: {"trend": -0.69, "n_genes": 18, "detail": {"trend": 0.0, "n_genes": 1}}'
        self.assertEqual(contract.extract_answer_from_final_response(nested_resp, c), {"trend": -0.69, "n_genes": 18, "detail": {"trend": 0.0, "n_genes": 1}})
        self.assertIsNone(contract.extract_answer_from_final_response('Prose {} and {"meta": {"a": 1}}', c, strict=False))
        self.assertTrue(contract.parse_task_contract('Do not return exactly: {"x": <int>}. Explain in prose.').is_ambiguous)
        self.assertTrue(contract.parse_task_contract('Don’t return exactly: {"x": <int>}.').is_ambiguous)
        self.assertTrue(contract.parse_task_contract('Do not ever return exactly: {"x": <int>}.').is_ambiguous)
        self.assertFalse(contract.parse_task_contract('Do not include markdown\nReturn EXACTLY: {"x": <int>}').is_ambiguous)
        self.assertEqual(
            contract.extract_answer_from_final_response(r'\boxed{{"trend": -0.69, "n_genes": 18}}', c),
            {"trend": -0.69, "n_genes": 18},
        )
        self.assertEqual(
            contract.extract_answer_from_final_response('The gel was {5" wide}, final: {"trend": -0.69, "n_genes": 18}', c),
            {"trend": -0.69, "n_genes": 18},
        )
        self.assertEqual(
            contract.extract_answer_from_final_response(
                'Draft:\n```json\n{"trend": 0.1, "n_genes": 1}\n```\nFinal: {"trend": -0.69, "n_genes": 18}', c
            ),
            {"trend": -0.69, "n_genes": 18},
        )
        self.assertTrue(contract.parse_task_contract('Return EXACTLY: {"a": <int>}\nReturn EXACTLY: {"b": <int>}').is_ambiguous)
        placeholder_tag = contract.parse_task_contract('Use <EVAL_ANSWER>...</EVAL_ANSWER>.\nReturn EXACTLY: {"x": <int>}')
        self.assertTrue(placeholder_tag.requires_eval_tag)
        self.assertIsNone(contract.extract_answer_from_final_response("{" * 50_000, c))

    def test_atomic_canonical_write_and_clear(self):
        for benchmark, name in [
            (False, "eval_answer.json"),
            (True, "analysis_output.json"),
            (False, "eval_answer.json"),
        ]:
            p = contract.write_canonical_answer(self.root, {"x": 3}, benchmark_mode=benchmark)
            self.assertEqual(list(self.root.iterdir()), [p])
            self.assertEqual((p.name, json.loads(p.read_text())), (name, {"x": 3}))
        with self.assertRaises(ValueError):
            contract.write_canonical_answer(self.root, {"invalid": math.nan})
        with patch("os.replace", side_effect=OSError), self.assertRaises(OSError):
            contract.write_canonical_answer(self.root, {"x": 4})
        self.assertEqual(json.loads(p.read_text()), {"x": 3})
        self.assertEqual(list(self.root.iterdir()), [p])
        (self.root / "analysis_output.json").touch()
        contract.clear_answer_files(self.root)
        contract.clear_answer_files(self.root)
        self.assertFalse(list(self.root.iterdir()))


class Toolkit(TempCase):
    def run_tool(self, fn, *args, **kwargs):
        output = fn(*args, **kwargs)
        json.dumps(output, allow_nan=False)
        self.assertTrue(output["assumptions"])
        return output

    def test_unbound_exposure(self):
        r = self.run_tool(
            toolkit.unbound_exposure, total_conc=1000, total_unit="pM", fu=1, fu_kind="fraction"
        )
        self.assertEqual(r["unbound_nM"], 1.0)
        kw = {
            "total_conc": 2,
            "total_unit": "mM",
            "fu": 5,
            "fu_kind": "percent",
            "target_conc": 5000,
            "target_unit": "nM",
        }
        r = self.run_tool(toolkit.unbound_exposure, **kw)
        self.assertEqual((r["unbound_uM"], r["unbound_nM"], r["margin_vs_target"]), (100, 100000, 20))
        for override in [
            {"fu": 150},
            {"total_unit": "mg/L"},
            {"fu": True},
            {"total_conc": -1},
            {"fu_kind": "fraction"},
            {"target_unit": None},
            {"total_conc": math.inf},
        ]:
            with self.assertRaises(ValueError):
                self.run_tool(toolkit.unbound_exposure, **{**kw, **override})
        r = self.run_tool(toolkit.unbound_exposure, **{**kw, "target_conc": 0})
        self.assertIsNone(r["margin_vs_target"])
        self.assertTrue(r["warnings"])

    def test_group_estimators(self):
        kw = {"group_a": "A", "group_b": "B", "detection_threshold": 2}
        r = self.run_tool(
            toolkit.compare_group_estimators,
            [4, 2, 8, 4],
            ["A", "B"] * 2,
            replicate_ids=["1", "1", "2", "2"],
            **kw,
        )
        self.assertEqual(
            r["pooled"],
            {
                "mean_a": 6,
                "mean_b": 3,
                "mean_diff": 3,
                "median_a": 6,
                "median_b": 3,
                "median_diff": 3,
                "n_a": 2,
                "n_b": 2,
                "detection_frac_a": 1,
                "detection_frac_b": 0.5,
                "detection_frac_diff": 0.5,
                "detection_ratio": 2,
                "log2_mean_ratio": 1,
            },
        )
        per = r["per_replicate"]
        self.assertEqual([per[k + "_of_diffs"] for k in ["mean", "median", "min", "max"]], [3, 3, 2, 4])
        r = self.run_tool(
            toolkit.compare_group_estimators, [1, 0], ["A", "B"], replicate_ids=["1", "2"], **kw
        )
        self.assertIsNone(r["pooled"]["log2_mean_ratio"])
        self.assertIsNone(r["pooled"]["detection_ratio"])
        self.assertIsNone(r["per_replicate"]["mean_of_diffs"])
        self.assertTrue(r["warnings"])
        with self.assertRaises(ValueError):
            self.run_tool(toolkit.compare_group_estimators, [1], ["A"], **kw)

    def test_partial_correlation(self):
        x, y = [0, 1, 2, 10, 11, 12, None], [2, 1, 0, 12, 11, 10, 1]
        for controls in [["a"] * 3 + ["b"] * 4, [0] * 3 + [1] * 4, [[0]] * 3 + [[1]] * 4]:
            r = self.run_tool(
                toolkit.partial_correlation_panel, x, y, controls, methods=("pearson", "spearman")
            )
            self.assertEqual((r["n_total"], r["n_complete"]), (7, 6))
            self.assertAlmostEqual(r["dropped_fraction"], 1 / 7)
            self.assertAlmostEqual(r["raw"]["pearson"]["r"], 146 / 154)
            for method in ["pearson", "spearman"]:
                self.assertAlmostEqual(r["covariate_adjusted"][method]["r"], -1)
                self.assertAlmostEqual(r["covariate_adjusted"][method]["p_value"], 0)
        for vals, controls in [([1] * 6, ["a", "b"] * 3), ([1, 1, 1, 2, 2, 2], [1, 1, 1, 2, 2, 2])]:
            r = self.run_tool(toolkit.partial_correlation_panel, vals, y[:6], controls, methods=("pearson",))
            self.assertIsNone(r["covariate_adjusted"]["pearson"]["r"])
            self.assertTrue(r["warnings"])
        with self.assertRaises(ValueError):
            self.run_tool(toolkit.partial_correlation_panel, x, y, [], methods=("pearson",))

    def test_plate_excess(self):
        import random

        labels = ["a", "a", "b", "b", "a"]
        entities = ["u", "v", "u", "w", "v"]
        signs = [1, 1, -1, -1, 1]
        matrix = [[-s, 0, s] for s in signs] + [[9, 9, 9]]
        opts = {"exclude_same_entity": True, "n_permutations": 11, "seed": 19, "max_pairs": 20}

        def plate(**changes):
            return self.run_tool(
                toolkit.plate_position_excess, matrix, labels + ["b"], entities + ["v"], **{**opts, **changes}
            )

        observed = plate()
        self.assertAlmostEqual(observed["observed_mean_r"], 1)
        self.assertEqual(
            (
                observed["n_pairs_used"],
                observed["n_same_entity_pairs_skipped"],
                observed["n_constant_profiles_skipped"],
            ),
            (3, 1, 1),
        )
        null, perm, rng = [], labels.copy(), random.Random(19)
        for _ in range(11):
            rng.shuffle(perm)
            dots = [
                s * signs[j]
                for i, s in enumerate(signs)
                for j in range(i)
                if perm[i] == perm[j] and entities[i] != entities[j]
            ]
            null.append(sum(dots) / len(dots))
        expected = sum(null) / 11
        self.assertAlmostEqual(observed["null_mean_r"], expected)
        self.assertAlmostEqual(observed["null_std_r"], math.sqrt(sum((z - expected) ** 2 for z in null) / 11))
        self.assertAlmostEqual(observed["excess_r"], 1 - expected)
        inclusion = plate(exclude_same_entity=False)
        self.assertEqual(inclusion["n_pairs_used"], 4)
        self.assertIn("same-entity", " ".join(inclusion["warnings"]))
        self.assertEqual(plate(max_pairs=1)["n_pairs_used"], 1)
        r = self.run_tool(toolkit.plate_position_excess, [[1, 2], [1, 2]], ["w", "w"], ["x", "x"], **opts)
        self.assertIsNone(r["observed_mean_r"])
        self.assertTrue(r["warnings"])
        with self.assertRaises(ValueError):
            plate(n_permutations=0)

    def test_smarts_features(self):
        from rdkit import rdBase

        with rdBase.BlockLogs():
            result = self.run_tool(
                toolkit.inspect_smarts_features,
                ["CN(C)C", "NC(=O)C", "NS(=O)(=O)C", "Nc1ccccc1", "[NH3+]", "[OH]", "[!#7]", "["],
                ["CN(C)C", "CCO", "not-a-smiles"],
            )
        self.assertEqual(
            [result[k] for k in ["n_smiles_total", "n_smiles_valid", "n_smiles_invalid", "invalid_indices"]],
            [3, 2, 1, [2]],
        )
        amine, amide, sulfonamide, aniline, protonated, hydroxyl, negation, invalid = result["patterns"]
        self.assertTrue(amine["has_basic_aliphatic_or_tertiary_amine"] and amine["has_nitrogen"])
        self.assertEqual((amine["match_count"], amine["matched_indices"]), (1, [0]))
        for row in [amide, sulfonamide]:
            self.assertTrue(row["has_amide_or_sulfonamide"])
            self.assertFalse(row["has_basic_aliphatic_or_tertiary_amine"])
        self.assertTrue(aniline["has_aromatic_atom"] and aniline["has_aniline_like_n"])
        self.assertTrue(protonated["has_protonated_n"] and hydroxyl["has_hydroxyl"])
        self.assertFalse(negation["has_nitrogen"])
        self.assertFalse(invalid["valid_smarts"])

    def test_missing_smiles_and_smarts(self):
        result = self.run_tool(toolkit.inspect_smarts_features, [None, math.nan], [None, math.nan, "CC"])
        self.assertEqual(result["invalid_indices"], [0, 1])
        self.assertEqual([p["valid_smarts"] for p in result["patterns"]], [False, False])

    def test_guide_qc(self):
        kw = {"gene_col": "gene", "guide_col": "guide", "loci_col": "loci", "max_loci": 2}
        rows = [
            {"guide": i, "gene": g, "loci": n} for i, g, n in [("x", "A", 2), ("y", "A", 3), ("z", "B", 1)]
        ]
        r = self.run_tool(toolkit.guide_qc_summary, rows, **kw)
        self.assertEqual(
            [
                r[k]
                for k in [
                    "n_total",
                    "n_multi_locus",
                    "affected_genes",
                    "retained_indices",
                    "excluded_indices",
                ]
            ],
            [3, 1, ["A"], [0, 2], [1]],
        )
        self.assertEqual(r["per_gene"], {"A": {"before": 2, "after": 1}, "B": {"before": 1, "after": 1}})
        for v in [True, 0, 0.5]:
            with self.assertRaises(ValueError):
                self.run_tool(toolkit.guide_qc_summary, rows, **{**kw, "max_loci": v})

    def test_longitudinal_subjects(self):
        rows = [
            {"g": "group", "s": s, "t": t, "v": v}
            for s, t, v in [
                ("a", 2, 12),
                ("a", 0, 10),
                ("a", 1, 8),
                ("b", 0, 8),
                ("b", 1, 4),
                ("c", 1, 12),
                ("d", 0, 0),
            ]
        ]
        kw = {"group_col": "g", "subject_col": "s", "time_col": "t", "value_col": "v", "baseline_time": 0}
        r = self.run_tool(toolkit.longitudinal_subject_summary, rows, **kw)
        a, b, c, d = r["subjects"]
        self.assertEqual(
            [
                a[k]
                for k in [
                    "baseline",
                    "final_time",
                    "final_value",
                    "nadir_value",
                    "delta_final_vs_baseline",
                    "pct_change_final_vs_baseline",
                ]
            ],
            [10, 2, 12, 8, 2, 20],
        )
        self.assertEqual(b["pct_change_final_vs_baseline"], -50)
        self.assertIsNone(c["baseline"])
        self.assertIsNone(d["pct_change_final_vs_baseline"])
        group = r["groups"]["group"]
        self.assertEqual(
            [
                group[k]
                for k in [
                    "n_subjects_total",
                    "n_final_above_baseline",
                    "n_final_below_baseline",
                    "n_missing_baseline",
                ]
            ],
            [4, 1, 1, 1],
        )
        self.assertEqual(
            group["active_by_time"][-2:],
            [
                {"time": 1, "n_active": 3, "mean": 8, "median": 8},
                {"time": 2, "n_active": 1, "mean": 12, "median": 12},
            ],
        )
        self.assertTrue(r["warnings"])
        with self.assertRaises(ValueError):
            self.run_tool(toolkit.longitudinal_subject_summary, rows + rows[:1], **kw)

    def test_montage(self):
        from PIL import Image

        im = Image.new("RGB", (8, 4), (0, 20, 40))
        im.paste((255, 0, 0), (4, 0, 8, 4))
        p = self.root / "img.png"
        im.save(p)
        kw = {
            "rows": 1,
            "cols": 2,
            "out_dir": self.root / "panels",
            "margin_frac": 0.25,
            "channel_thresholds": {"R": 0, "G": 20},
        }
        a, b = self.run_tool(toolkit.crop_montage_grid, p, **kw)["panels"]
        self.assertEqual((a["bbox"], b["bbox"]), ([1, 1, 3, 3], [5, 1, 7, 3]))
        for k in ["mean", "p50", "p95", "p99"]:
            self.assertEqual(a[k], {"R": 0, "G": 20, "B": 40})
        self.assertEqual(b["fraction_above"], {"R": 1, "G": 0})
        with Image.open(kw["out_dir"] / a["path"]) as crop:
            self.assertEqual(crop.size, (2, 2))
        for changes in [{"rows": 5}, {"margin_frac": 0.5}, {"channel_thresholds": {"R": 256}}]:
            with self.assertRaises(ValueError):
                self.run_tool(toolkit.crop_montage_grid, p, **{**kw, **changes})

    def test_high_bit_depth_requires_range(self):
        from PIL import Image

        p = self.root / "gray.tiff"
        for mode in ("I;16", "F"):
            im = Image.new(mode, (2, 1), 500)
            im.putpixel((1, 0), 1500)
            im.save(p)
            for fn, kw in [
                (toolkit.brightfield_component_distribution, {"intensity_threshold": 0.5, "invert": False}),
                (toolkit.crop_montage_grid, {"rows": 1, "cols": 1, "margin_frac": 0, "out_dir": self.root}),
            ]:
                with self.assertRaisesRegex(ValueError, "intensity_range"):
                    fn(p, **kw)
                r = fn(p, **kw, intensity_range=(500, 1500))
                if "components" in r:
                    self.assertEqual(r["components"][0]["bbox"], [1, 0, 2, 1])
                else:
                    self.assertEqual(r["panels"][0]["mean"]["R"], 127.5)

    def test_brightfield(self):
        from PIL import Image

        im = Image.new("L", (5, 4), 255)
        for xy in [(0, 0), (1, 1), (4, 3)]:
            im.putpixel(xy, 0)
        p, overlay = self.root / "image.png", self.root / "overlay.png"
        im.save(p)
        r = self.run_tool(
            toolkit.brightfield_component_distribution,
            p,
            intensity_threshold=0.5,
            invert=True,
            overlay_path=overlay,
        )
        self.assertEqual(r["n_components"], 2)
        self.assertEqual(
            r["components"][0], {"area_px": 2, "area_fraction": 0.1, "aspect_ratio": 1, "bbox": [0, 0, 2, 2]}
        )
        self.assertEqual(r["area_quantiles"]["p50"], 1.5)
        self.assertEqual(sum(r["area_histogram"]["counts"]), 2)
        with Image.open(overlay) as im:
            self.assertNotEqual(im.getpixel((0, 0)), im.getpixel((4, 3)))
        empty = self.run_tool(
            toolkit.brightfield_component_distribution, p, intensity_threshold=1, invert=False
        )
        self.assertIsNone(empty["area_quantiles"]["p50"])
        self.assertTrue(empty["warnings"])
        with self.assertRaises(ValueError):
            self.run_tool(
                toolkit.brightfield_component_distribution, p, intensity_threshold=1.1, invert=False
            )


if __name__ == "__main__":
    unittest.main()
