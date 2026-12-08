"""Local deterministic graders for structured preclinical evaluation tasks."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any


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
