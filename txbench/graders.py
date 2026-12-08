"""Local deterministic graders for structured computational biology evaluation tasks."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from typing import Any

_INTERVAL_RE = re.compile(r"^\s*([\[(])\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([\])])\s*$")
_STRICT_NUMBER_RE = re.compile(r"^\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?%?\s*$")
_COMMA_NUMBER_RE = re.compile(r"^[+-]?[1-9][0-9]{0,2}(?:,[0-9]{3})+(?:\.[0-9]+)?%?$")
_MAX_LCS_WORK = 1_000_000
_KNOWN_GRADERS = frozenset(
    {
        "numeric_range",
        "numeric_tolerance",
        "jaccard_label_set",
        "label_set_jaccard",
        "marker_gene_precision_recall",
        "multiple_choice",
        "distribution_comparison",
        "longest_subsequence",
        "interval_match",
        "string_match",
        "average_of",
        "all_of",
        "composite",
    }
)


@dataclass
class GraderResult:
    passed: bool
    score: float
    metrics: dict
    reasoning: str
    agent_answer: dict | None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _number(value: Any) -> float:
    _require(type(value) in (int, float) and math.isfinite(value), "expected a finite number")
    return value


def _fraction(value: Any) -> float:
    _require(0 <= _number(value) <= 1, "threshold must be in [0, 1]")
    return value


def _strings(value: Any) -> list[str]:
    _require(
        isinstance(value, list) and all(isinstance(s, str) and s.strip() for s in value),
        "expected a list of non-empty strings",
    )
    return value


def _tolerance(entry: dict) -> tuple[str, float, float]:
    _require(isinstance(entry, dict), "tolerance entry must be an object")
    kind = entry.get("type", "absolute")
    if "lower" in entry or "upper" in entry:
        _require(kind == "absolute", "only absolute tolerances may be asymmetric")
        lo, hi = _number(entry["lower"]), _number(entry["upper"])
    else:
        lo = hi = _number(entry.get("value", 0) if kind == "absolute" else entry["value"])
    _require(
        kind in ("min", "max") or (kind in ("absolute", "relative") and min(lo, hi) >= 0), "invalid tolerance"
    )
    return kind, lo, hi


def _numeric(answer: dict, cfg: dict, ranges: bool) -> tuple[bool, float, dict]:
    truth = cfg["ground_truth"]
    _require(isinstance(truth, dict) and bool(truth), "ground_truth must be a non-empty object")
    entries = cfg.get("tolerances", cfg.get("tolerance", {}))
    if not ranges:
        if "type" in entries:
            _tolerance(entries)
        else:
            for name, entry in entries.items():
                _require(isinstance(name, str) and bool(name.strip()), "invalid tolerance field name")
                _tolerance(entry)
    checks = []
    metrics = {}
    for field, expected in truth.items():
        _require(isinstance(field, str) and bool(field.strip()), "invalid field name")
        _number(expected)
        actual = answer
        for part in field.split("."):
            actual = actual[part]
        if not ranges and isinstance(actual, bool):
            actual = int(actual)
        actual = _number(float(actual) if isinstance(actual, str) else actual)
        if ranges:
            bounds = cfg["ranges"][field]
            lo, hi = _number(bounds["min"]), _number(bounds["max"])
            _require(lo < expected < hi, "ground truth outside open interval")
            passed = lo < actual < hi
        else:
            entry = entries if "type" in entries else entries.get(field, {})
            kind, lo, hi = _tolerance(entry)
            if kind == "min":
                passed = actual >= lo
            elif kind == "max":
                passed = actual <= hi
            elif kind == "relative":
                passed = expected != 0 and abs(actual - expected) / abs(expected) <= hi
            elif "lower" not in entry and "upper" not in entry:
                passed = abs(actual - expected) <= hi
            else:
                passed = expected - lo <= actual <= expected + hi
        checks.append(passed)
        metrics.update({f"{field}_actual": actual, f"{field}_expected": expected, f"{field}_pass": passed})
    return all(checks), sum(checks) / len(checks), metrics


def _labels(answer: dict, cfg: dict, marker: bool) -> tuple[bool, dict]:
    field = cfg.get("answer_field", "top_marker_genes" if marker else "cell_types_predicted")
    pred = answer[field]
    count = cfg.get("expected_count")
    _require(count is None or type(count) is int and count >= 0, "invalid expected_count")
    scoring = cfg.get("scoring", {})

    def cardinal(items: list[str]) -> bool:
        return count is None or len(items) == len(set(items)) == count

    if not marker:

        def labels(items):
            _require(isinstance(items, list), "expected a list of labels")
            return _strings(
                [str(v) if isinstance(v, (int, float)) and math.isfinite(v) else v for v in items]
            )

        truth = set(labels(cfg["ground_truth_labels"]))
        _require(bool(truth), "empty ground truth labels")
        pred = labels(pred)
        j = len(truth & set(pred)) / len(truth | set(pred))
        return j >= _fraction(scoring.get("pass_threshold", 0.9)) and cardinal(pred), {"jaccard_index": j}

    truth = cfg.get("canonical_markers", cfg.get("ground_truth_labels"))
    thresholds = scoring.get("pass_thresholds", {})
    precision_min = _fraction(thresholds.get("precision_at_k", 0.60))
    recall_min = _fraction(thresholds.get("recall_at_k", 0.50))

    def overlaps(submitted: list, expected: list) -> tuple[float, float, bool]:
        items = [s.lower() for s in _strings(submitted)]
        target = {s.lower() for s in _strings(expected)}
        _require(bool(target), "empty marker list")
        k = len(items) if count is None else count
        hits = len(set(items[:k]) & target)
        return hits / k if k else 0.0, hits / len(target), cardinal(items)

    if isinstance(truth, dict) and isinstance(pred, dict):
        minimum = thresholds.get("min_celltypes_passing", len(truth))
        _require(type(minimum) is int and 1 <= minimum <= len(truth), "invalid min_celltypes_passing")
        cutoff = _fraction(thresholds.get("min_recall_per_celltype", recall_min))
        results = {}
        for cell, expected in truth.items():
            _, recall, valid = overlaps(pred.get(cell, []), expected)
            results[cell] = {"recall": recall, "pass": cell in pred and valid and recall >= cutoff}
        n = sum(r["pass"] for r in results.values())
        return n >= minimum, {"celltypes_passing": n, "per_celltype": results}
    precision, recall, valid = overlaps(pred, truth[field] if isinstance(truth, dict) else truth)
    return valid and precision >= precision_min and recall >= recall_min, {
        "precision_at_k": precision,
        "recall_at_k": recall,
    }


def _choice(value: Any) -> str:
    _require(type(value) in (str, int, float, bool), "expected a scalar choice")
    if type(value) is float:
        _number(value)
        if value.is_integer():
            value = int(value)
    token = str(value).strip().upper()
    _require(bool(token), "empty choice")
    return token


def _distribution(answer: dict, cfg: dict) -> tuple[bool, dict]:
    truth = cfg["ground_truth"]
    _require(isinstance(truth, dict), "ground_truth must be an object")
    gt_dist = truth["cell_type_distribution"]
    _require(isinstance(gt_dist, dict) and bool(gt_dist), "ground_truth.cell_type_distribution must be non-empty")
    tolerances = cfg.get("tolerances", {})
    _require(isinstance(tolerances, dict), "tolerances must be an object")
    pct_tol = _number(tolerances.get("cell_type_percentages", {}).get("value", 3.0))
    _require(pct_tol >= 0, "percentage tolerance must be non-negative")
    agent_dist = answer["cell_type_distribution"]
    _require(isinstance(agent_dist, dict), "cell_type_distribution must be an object")
    all_pass = True
    metrics: dict[str, Any] = {}
    if "total_cells" in truth and truth["total_cells"] is not None:
        gt_total = _number(truth["total_cells"])
        total_tol = _number(tolerances.get("total_cells", {}).get("value", 0))
        _require(total_tol >= 0, "total_cells tolerance must be non-negative")
        actual_total = _number(answer["total_cells"])
        total_ok = abs(actual_total - gt_total) <= total_tol
        all_pass &= total_ok
        metrics.update(
            total_cells_actual=actual_total,
            total_cells_expected=gt_total,
            total_cells_pass=total_ok,
        )
    for cell_type, expected_pct in gt_dist.items():
        _require(isinstance(cell_type, str) and bool(cell_type.strip()), "invalid cell type name")
        _number(expected_pct)
        if cell_type not in agent_dist:
            all_pass = False
            metrics[f"{cell_type}_pass"] = False
            continue
        actual_pct = _number(agent_dist[cell_type])
        ok = abs(actual_pct - expected_pct) <= pct_tol
        all_pass &= ok
        metrics[f"{cell_type}_actual"] = actual_pct
        metrics[f"{cell_type}_expected"] = expected_pct
        metrics[f"{cell_type}_pass"] = ok
    return all_pass, metrics


def _longest_subsequence(answer: dict, cfg: dict) -> tuple[bool, float, dict]:
    field = cfg["answer_field"]
    _require(isinstance(field, str) and bool(field.strip()), "answer_field must be a non-empty string")
    gt_raw = cfg["ground_truth"]
    _require(
        isinstance(gt_raw, list) and bool(gt_raw) and all(isinstance(x, (list, tuple)) and x for x in gt_raw),
        "ground_truth must be a non-empty list of non-empty lists",
    )
    scoring = cfg.get("scoring", {})
    _require(isinstance(scoring, dict), "scoring must be an object")
    threshold = _fraction(scoring.get("pass_threshold", 1.0))
    pred_raw = answer[field]
    _require(
        isinstance(pred_raw, list) and all(isinstance(x, (list, tuple)) for x in pred_raw),
        f"{field} must be a list of lists",
    )
    _require(len(gt_raw) * len(pred_raw) <= _MAX_LCS_WORK, "longest_subsequence work limit exceeded")

    def norm_item(v: Any) -> Any:
        if isinstance(v, bool):
            return ("bool", v)
        if isinstance(v, str):
            return ("str", v.strip().lower())
        if isinstance(v, (int, float)):
            _number(v)
            return ("num", v)
        return (type(v).__name__, v)

    def norm(seq: list | tuple) -> tuple:
        return tuple(norm_item(v) for v in seq)

    gt = [norm(x) for x in gt_raw]
    pred = [norm(x) for x in pred_raw]
    short, long_seq = (pred, gt) if len(pred) <= len(gt) else (gt, pred)
    prev = [0] * (len(short) + 1)
    curr = [0] * (len(short) + 1)
    for a in long_seq:
        for j, b in enumerate(short):
            curr[j + 1] = prev[j] + 1 if a == b else (prev[j + 1] if prev[j + 1] >= curr[j] else curr[j])
        prev, curr = curr, prev
        curr[0] = 0
    lcs = prev[len(short)]
    denom = max(len(gt), len(pred), 1)
    score = lcs / denom
    return score >= threshold, score, {
        "lcs_length": lcs,
        "gt_length": len(gt),
        "agent_length": len(pred),
        "pass_threshold": threshold,
    }


def _interval_match(answer: dict, cfg: dict) -> tuple[bool, dict]:
    field = cfg.get("answer_field", "answer")
    if "inclusive" in cfg:
        _require(type(cfg["inclusive"]) is bool, "inclusive must be a boolean")
    if "strict_open" in cfg:
        _require(type(cfg["strict_open"]) is bool, "strict_open must be a boolean")
    if "allow_reversed" in cfg:
        _require(type(cfg["allow_reversed"]) is bool, "allow_reversed must be a boolean")
    allow_reversed = cfg.get("allow_reversed", False)
    raw_actual = answer[field]
    if isinstance(raw_actual, str):
        _require(bool(_STRICT_NUMBER_RE.fullmatch(raw_actual)), "expected a finite numeric string")
        raw_actual = float(raw_actual.strip().rstrip("%"))
    actual = _number(raw_actual)
    if "interval" in cfg:
        _require(isinstance(cfg["interval"], str), "interval must be a string")
        m = _INTERVAL_RE.fullmatch(cfg["interval"])
        _require(m is not None, "invalid interval syntax")
        lo, hi = _number(float(m[2])), _number(float(m[3]))
        if "inclusive" in cfg:
            left_inc = right_inc = cfg["inclusive"]
        elif cfg.get("strict_open", False):
            left_inc, right_inc = m[1] == "[", m[4] == "]"
        else:
            left_inc = right_inc = True
    else:
        lo, hi = _number(cfg["min"]), _number(cfg["max"])
        left_inc = right_inc = cfg.get("inclusive", True)
    if lo > hi:
        _require(allow_reversed, "interval min must be <= max")
        lo, hi = hi, lo
        left_inc, right_inc = right_inc, left_inc
    ok_lo = actual >= lo if left_inc else actual > lo
    ok_hi = actual <= hi if right_inc else actual < hi
    passed = ok_lo and ok_hi
    return passed, {"actual": actual, "min": lo, "max": hi, "passed": passed}


def _clean_scalar_str(v: Any, *, case_sensitive: bool, strip_pct: bool, strip_commas: bool = False) -> str:
    _require(type(v) in (str, int, float, bool), "expected a finite scalar value")
    if type(v) is float:
        _number(v)
    s = str(v).strip()
    if strip_pct and s.endswith("%"):
        s = s[:-1].strip()
    if strip_commas and _COMMA_NUMBER_RE.fullmatch(s):
        s = s.replace(",", "")
    _require(bool(s), "empty scalar value")
    return s if case_sensitive else s.lower()


def _string_match(answer: dict, cfg: dict) -> tuple[bool, dict]:
    field = cfg.get("answer_field", "answer")
    if "case_sensitive" in cfg:
        _require(type(cfg["case_sensitive"]) is bool, "case_sensitive must be a boolean")
    if "strip_percent" in cfg:
        _require(type(cfg["strip_percent"]) is bool, "strip_percent must be a boolean")
    if "strip_commas" in cfg:
        _require(type(cfg["strip_commas"]) is bool, "strip_commas must be a boolean")
    case_sensitive = cfg.get("case_sensitive", False)
    strip_pct = cfg.get("strip_percent", True)
    strip_commas = cfg.get("strip_commas", False)
    rel_tol = cfg.get("relative_tolerance")
    if rel_tol is not None:
        _require(_number(rel_tol) >= 0, "relative_tolerance must be non-negative")

    targets_raw: list[Any] = []
    if "expected_values" in cfg:
        _require(isinstance(cfg["expected_values"], list), "expected_values must be a list")
        targets_raw.extend(cfg["expected_values"])
    if "expected" in cfg:
        targets_raw.append(cfg["expected"])
    _require(bool(targets_raw), "expected or expected_values must be non-empty")
    targets = [
        _clean_scalar_str(t, case_sensitive=case_sensitive, strip_pct=strip_pct, strip_commas=strip_commas)
        for t in targets_raw
    ]
    actual_norm = _clean_scalar_str(
        answer[field], case_sensitive=case_sensitive, strip_pct=strip_pct, strip_commas=strip_commas
    )

    passed = False
    for target_norm in targets:
        if actual_norm == target_norm:
            passed = True
            break
        if rel_tol is not None:
            try:
                av, tv = Decimal(actual_norm), Decimal(target_norm)
                if av.is_finite() and tv.is_finite():
                    tol_d = Decimal(str(rel_tol))
                    passed = (av == 0) if tv == 0 else (abs(av - tv) <= tol_d * abs(tv))
                    if passed:
                        break
            except DecimalException:
                pass
    return passed, {"actual": actual_norm, "passed": passed}


def _validate_grader_spec(spec: Any) -> None:
    _require(isinstance(spec, dict), "grader spec must be an object")
    kind = spec.get("type")
    _require(isinstance(kind, str) and kind in _KNOWN_GRADERS, f"unknown grader: {kind!r}")
    cfg = spec.get("config", spec)
    _require(isinstance(cfg, dict), "config must be an object")
    if "answer_field" in cfg:
        _require(
            isinstance(cfg["answer_field"], str) and bool(cfg["answer_field"].strip()),
            "invalid answer_field",
        )
    if kind in ("numeric_range", "numeric_tolerance"):
        truth = cfg.get("ground_truth")
        _require(isinstance(truth, dict) and bool(truth), "ground_truth must be a non-empty object")
        for field, expected in truth.items():
            _require(isinstance(field, str) and bool(field.strip()), "invalid field name")
            _number(expected)
        if kind == "numeric_range":
            ranges = cfg.get("ranges")
            _require(isinstance(ranges, dict), "ranges must be an object")
            for field, expected in truth.items():
                bounds = ranges[field]
                lo, hi = _number(bounds["min"]), _number(bounds["max"])
                _require(lo < expected < hi, "ground truth outside open interval")
        else:
            entries = cfg.get("tolerances", cfg.get("tolerance", {}))
            _require(isinstance(entries, dict), "tolerances must be an object")
            if "type" in entries:
                _tolerance(entries)
            else:
                for name, entry in entries.items():
                    _require(isinstance(name, str) and bool(name.strip()), "invalid tolerance field name")
                    _tolerance(entry)
    elif kind == "multiple_choice":
        choices = cfg.get("correct_answers", [])
        _require(isinstance(choices, list), "correct_answers must be a list")
        if "correct_answer" in cfg:
            choices = [*choices, cfg["correct_answer"]]
        _require(bool(choices), "correct_answer or correct_answers must be non-empty")
        for c in choices:
            _choice(c)
    elif kind in ("jaccard_label_set", "label_set_jaccard"):
        raw = cfg.get("ground_truth_labels")
        _require(isinstance(raw, list) and bool(raw), "ground_truth_labels must be a non-empty list")
        _strings([str(v) if isinstance(v, (int, float)) and math.isfinite(v) else v for v in raw])
        count = cfg.get("expected_count")
        _require(count is None or type(count) is int and count >= 0, "invalid expected_count")
        scoring = cfg.get("scoring", {})
        _require(isinstance(scoring, dict), "scoring must be an object")
        _fraction(scoring.get("pass_threshold", 0.9))
    elif kind == "marker_gene_precision_recall":
        truth = cfg.get("canonical_markers", cfg.get("ground_truth_labels"))
        if isinstance(truth, dict):
            _require(bool(truth), "empty marker mapping")
            for v in truth.values():
                _require(bool(_strings(v)), "empty marker list")
        else:
            _require(bool(_strings(truth)), "empty marker list")
        count = cfg.get("expected_count")
        _require(count is None or type(count) is int and count >= 0, "invalid expected_count")
        scoring = cfg.get("scoring", {})
        _require(isinstance(scoring, dict), "scoring must be an object")
        thresholds = scoring.get("pass_thresholds", {})
        _require(isinstance(thresholds, dict), "pass_thresholds must be an object")
        _fraction(thresholds.get("precision_at_k", 0.60))
        _fraction(thresholds.get("recall_at_k", 0.50))
        if "min_recall_per_celltype" in thresholds:
            _fraction(thresholds["min_recall_per_celltype"])
    elif kind == "distribution_comparison":
        truth = cfg.get("ground_truth")
        _require(
            isinstance(truth, dict)
            and isinstance(truth.get("cell_type_distribution"), dict)
            and bool(truth["cell_type_distribution"]),
            "ground_truth.cell_type_distribution must be non-empty",
        )
        for ct, pct in truth["cell_type_distribution"].items():
            _require(isinstance(ct, str) and bool(ct.strip()), "invalid cell type name")
            _number(pct)
        if truth.get("total_cells") is not None:
            _number(truth["total_cells"])
        tolerances = cfg.get("tolerances", {})
        _require(isinstance(tolerances, dict), "tolerances must be an object")
        for tk, default_v in (("cell_type_percentages", 3.0), ("total_cells", 0)):
            if tk in tolerances:
                _require(isinstance(tolerances[tk], dict), f"tolerances.{tk} must be an object")
                _require(_number(tolerances[tk].get("value", default_v)) >= 0, f"invalid tolerances.{tk}")
    elif kind == "longest_subsequence":
        _require(isinstance(cfg.get("answer_field"), str) and bool(cfg["answer_field"].strip()), "invalid answer_field")
        gt = cfg.get("ground_truth")
        _require(
            isinstance(gt, list) and bool(gt) and all(isinstance(x, (list, tuple)) and x for x in gt),
            "ground_truth must be a non-empty list of non-empty lists",
        )
        scoring = cfg.get("scoring", {})
        _require(isinstance(scoring, dict), "scoring must be an object")
        _fraction(scoring.get("pass_threshold", 1.0))
    elif kind == "interval_match":
        if "inclusive" in cfg:
            _require(type(cfg["inclusive"]) is bool, "inclusive must be a boolean")
        if "strict_open" in cfg:
            _require(type(cfg["strict_open"]) is bool, "strict_open must be a boolean")
        if "allow_reversed" in cfg:
            _require(type(cfg["allow_reversed"]) is bool, "allow_reversed must be a boolean")
        allow_reversed = cfg.get("allow_reversed", False)
        if "interval" in cfg:
            _require(isinstance(cfg["interval"], str), "interval must be a string")
            m = _INTERVAL_RE.fullmatch(cfg["interval"])
            _require(m is not None, "invalid interval syntax")
            lo, hi = _number(float(m[2])), _number(float(m[3]))
            _require(allow_reversed or lo <= hi, "interval min must be <= max")
        else:
            lo, hi = _number(cfg["min"]), _number(cfg["max"])
            _require(allow_reversed or lo <= hi, "interval min must be <= max")
    elif kind == "string_match":
        if "case_sensitive" in cfg:
            _require(type(cfg["case_sensitive"]) is bool, "case_sensitive must be a boolean")
        if "strip_percent" in cfg:
            _require(type(cfg["strip_percent"]) is bool, "strip_percent must be a boolean")
        if "strip_commas" in cfg:
            _require(type(cfg["strip_commas"]) is bool, "strip_commas must be a boolean")
        if "relative_tolerance" in cfg and cfg["relative_tolerance"] is not None:
            _require(_number(cfg["relative_tolerance"]) >= 0, "relative_tolerance must be non-negative")
        raw_vals: list[Any] = []
        if "expected_values" in cfg:
            _require(isinstance(cfg["expected_values"], list), "expected_values must be a list")
            raw_vals.extend(cfg["expected_values"])
        if "expected" in cfg:
            raw_vals.append(cfg["expected"])
        _require(bool(raw_vals), "expected or expected_values must be non-empty")
        for v in raw_vals:
            _clean_scalar_str(
                v,
                case_sensitive=cfg.get("case_sensitive", False),
                strip_pct=cfg.get("strip_percent", True),
                strip_commas=cfg.get("strip_commas", False),
            )
    elif kind in ("all_of", "composite"):
        children = cfg.get("children")
        _require(isinstance(children, list) and bool(children), "children must be a non-empty list")
        for child in children:
            _validate_grader_spec(child)
    elif kind == "average_of":
        children = cfg.get("children")
        _require(isinstance(children, list) and bool(children), "children must be a non-empty list")
        weights: list[float] = []
        has_points = False
        for child in children:
            _validate_grader_spec(child)
            if "points" in child:
                has_points = True
                pts = _number(child["points"])
                _require(pts > 0, "child points must be positive")
                weights.append(float(pts))
            else:
                weights.append(1.0)
        total_max = math.fsum(weights)
        _require(math.isfinite(total_max) and total_max > 0, "aggregate child weights must be finite and positive")
        pass_rule = cfg.get("pass_rule", "all")
        score_scale = cfg.get("score_scale")
        if score_scale is not None:
            _require(score_scale in ("normalized", "points"), "score_scale must be 'normalized' or 'points'")
        if pass_rule == "min_passing":
            minimum = cfg["min_passing_children"]
            _require(type(minimum) is int and 1 <= minimum <= len(children), "invalid min_passing_children")
        elif pass_rule == "score_threshold":
            threshold = _number(cfg["score_threshold"])
            _require(threshold > 0, "score_threshold must be positive")
            use_points = (score_scale == "points") if score_scale is not None else (has_points or threshold > 1.0)
            if not use_points:
                _require(threshold <= 1.0, "normalized score_threshold must be in (0, 1]")
        elif pass_rule != "all":
            raise ValueError(f"unknown average_of pass_rule: {pass_rule!r}")


def validate_eval_spec(eval_spec: Any) -> None:
    _require(isinstance(eval_spec, dict), "eval spec must be an object")
    has_single = "grader" in eval_spec
    has_plural = "graders" in eval_spec
    _require(has_single != has_plural, "eval spec must define exactly one of 'grader' or 'graders'")
    if has_single:
        _validate_grader_spec(eval_spec["grader"])
    else:
        graders_list = eval_spec["graders"]
        _require(isinstance(graders_list, list) and bool(graders_list), "graders must be a non-empty list")
        for item in graders_list:
            _validate_grader_spec(item)


def _average_of(answer: dict, cfg: dict) -> tuple[bool, float, dict]:
    children = cfg["children"]
    _require(isinstance(children, list) and bool(children), "children must be a non-empty list")
    weights: list[float] = []
    has_points = False
    for child in children:
        _validate_grader_spec(child)
        if "points" in child:
            has_points = True
            pts = _number(child["points"])
            _require(pts > 0, "child points must be positive")
            weights.append(float(pts))
        else:
            weights.append(1.0)
    total_max = math.fsum(weights)
    _require(math.isfinite(total_max) and total_max > 0, "aggregate child weights must be finite and positive")

    pass_rule = cfg.get("pass_rule", "all")
    score_scale = cfg.get("score_scale")
    if score_scale is not None:
        _require(score_scale in ("normalized", "points"), "score_scale must be 'normalized' or 'points'")
    if pass_rule == "min_passing":
        minimum = cfg["min_passing_children"]
        _require(type(minimum) is int and 1 <= minimum <= len(children), "invalid min_passing_children")
    elif pass_rule == "score_threshold":
        threshold = _number(cfg["score_threshold"])
        _require(threshold > 0, "score_threshold must be positive")
        use_points = (
            (score_scale == "points")
            if score_scale is not None
            else (has_points or threshold > 1.0)
        )
        if not use_points:
            _require(threshold <= 1.0, "normalized score_threshold must be in (0, 1]")
    elif pass_rule != "all":
        raise ValueError(f"unknown average_of pass_rule: {pass_rule!r}")

    results = [grade_answer(answer, child) for child in children]
    earned = math.fsum(w * max(0.0, min(1.0, r.score)) for w, r in zip(weights, results))
    _require(math.isfinite(earned), "earned score must be finite")
    norm_score = earned / total_max
    n_passed = sum(1 for r in results if r.passed)
    if pass_rule == "all":
        passed = n_passed == len(results)
    elif pass_rule == "min_passing":
        passed = n_passed >= cfg["min_passing_children"]
    else:
        passed = (earned if use_points else norm_score) >= cfg["score_threshold"]
    return passed, norm_score, {
        "children_passed": [r.passed for r in results],
        "children_scores": [r.score for r in results],
        "earned": earned,
        "max_points": total_max,
        "pass_rule": pass_rule,
    }


def grade_answer(agent_answer: dict | None, grader_spec: dict) -> GraderResult:
    try:
        _require(isinstance(agent_answer, dict), "answer must be an object")
        try:
            json.dumps(agent_answer, allow_nan=False)
        except (ValueError, TypeError):
            return GraderResult(False, 0.0, {}, "answer is not finite JSON", None)
        kind = grader_spec["type"]
        cfg = grader_spec.get("config", grader_spec)
        _require(isinstance(cfg, dict), "config must be an object")
        if "answer_field" in cfg:
            _require(
                isinstance(cfg["answer_field"], str) and bool(cfg["answer_field"].strip()),
                "invalid answer_field",
            )
        score = None
        if kind in ("numeric_range", "numeric_tolerance"):
            passed, score, metrics = _numeric(agent_answer, cfg, kind == "numeric_range")
        elif kind in ("jaccard_label_set", "label_set_jaccard", "marker_gene_precision_recall"):
            passed, metrics = _labels(agent_answer, cfg, kind == "marker_gene_precision_recall")
        elif kind == "multiple_choice":
            token = _choice(agent_answer.get(cfg.get("answer_field", "answer"), agent_answer.get("answer")))
            choices = cfg.get("correct_answers", [])
            _require(isinstance(choices, list), "correct_answers must be a list")
            if "correct_answer" in cfg:
                choices = [*choices, cfg["correct_answer"]]
            passed, metrics = token in {_choice(c) for c in choices}, {"agent_choice": token}
        elif kind == "distribution_comparison":
            passed, metrics = _distribution(agent_answer, cfg)
        elif kind == "longest_subsequence":
            passed, score, metrics = _longest_subsequence(agent_answer, cfg)
        elif kind == "interval_match":
            passed, metrics = _interval_match(agent_answer, cfg)
        elif kind == "string_match":
            passed, metrics = _string_match(agent_answer, cfg)
        elif kind == "average_of":
            passed, score, metrics = _average_of(agent_answer, cfg)
        elif kind in ("all_of", "composite"):
            children = cfg["children"]
            _require(isinstance(children, list) and bool(children), "children must be a non-empty list")
            results = [grade_answer(agent_answer, child) for child in children]
            passed, metrics = all(r.passed for r in results), {"children": [r.passed for r in results]}
        else:
            raise ValueError(f"unknown grader: {kind!r}")
        return GraderResult(
            passed,
            float(passed) if score is None else score,
            metrics,
            f"{kind}: {'PASS' if passed else 'FAIL'}",
            agent_answer,
        )
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        return GraderResult(
            False,
            0.0,
            {},
            f"Invalid field or specification: {exc}",
            agent_answer if isinstance(agent_answer, dict) else None,
        )


def grade_eval(agent_answer: dict | None, eval_spec: dict, *, grader_fn: Any = None) -> GraderResult:
    """Score an answer against an eval specification with either `grader` or plural `graders`."""
    fn = grader_fn or grade_answer
    try:
        validate_eval_spec(eval_spec)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        return GraderResult(False, 0.0, {}, f"Invalid eval specification: {exc}", None)
    if not isinstance(agent_answer, dict):
        return GraderResult(False, 0.0, {}, "Invalid field or specification: answer must be an object", None)
    try:
        json.dumps(agent_answer, allow_nan=False)
    except (ValueError, TypeError):
        return GraderResult(False, 0.0, {}, "answer is not finite JSON", None)
    if "grader" in eval_spec:
        return fn(agent_answer, eval_spec["grader"])
    graders_list = eval_spec["graders"]
    results = [fn(agent_answer, spec) for spec in graders_list]
    passed = all(r.passed is True for r in results)
    score = sum(float(r.score) for r in results) / len(results)
    return GraderResult(
        passed,
        score,
        {
            "graders": [r.metrics for r in results],
            "scores": [r.score for r in results],
            "passed": [r.passed for r in results],
        },
        f"graders[{len(results)}]: {'PASS' if passed else 'FAIL'}",
        agent_answer,
    )
