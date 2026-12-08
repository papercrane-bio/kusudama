"""Synthetic, holdout-independent contract and counterexample fixtures."""

from __future__ import annotations

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from txbench import contract, graders, recon, toolkit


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
