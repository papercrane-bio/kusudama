"""Parse explicit output constraints without interpreting scientific instructions."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

_BLOCK = re.compile(r"<EVAL_ANSWER>(.*?)</EVAL_ANSWER>", re.DOTALL)
_EVAL_TAG_ANY = re.compile(r"<EVAL_ANSWER>", re.IGNORECASE)
_EXPLICIT_LEAD = re.compile(r"(?:return|output|respond\s+with)\s+exactly\s*:\s*(?:```(?:json)?\s*)?", re.IGNORECASE)
_NEGATED_LEAD = re.compile(
    r"(?:\b(?:not|never|do[^\S\n]+not|don['’]t|dont|avoid|cannot|can['’]t)\b(?:[^\S\n]+\w+){0,2}[^\S\n]+)$",
    re.IGNORECASE,
)
_SCALAR = re.compile(r"\s*([\w.-]+)\s*:\s*(.+?)\s*", re.DOTALL)
_PLACEHOLDER = re.compile(r"<[^<>\n]+>")
_NAMES = ("eval_answer.json", "analysis_output.json")
_MAX_SCAN_CHARS = 200_000


@dataclass
class FieldSpec:
    kind: str | None = None
    minimum: int | None = None
    maximum: int | None = None
    allowed: tuple[str, ...] = ()
    item_kind: str | None = None


@dataclass
class TaskContract:
    format_kind: str = "unknown"
    fields: dict[str, FieldSpec] = field(default_factory=dict)
    disjoint_pairs: list[tuple[str, str]] = field(default_factory=list)
    exact_count: int | None = None
    count_field: str | None = None
    list_field: str | None = None
    is_ambiguous: bool = True
    requires_eval_tag: bool = True

    @property
    def required_keys(self) -> tuple[str, ...]:
        return tuple(self.fields)


def _scan_balanced_object(text: str, start: int) -> str | None:
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def is_template_echo(value: Any) -> bool:
    if isinstance(value, dict):
        return any(is_template_echo(v) for v in value.values())
    if isinstance(value, list):
        return any(is_template_echo(v) for v in value)
    return isinstance(value, str) and bool(_PLACEHOLDER.fullmatch(value))


def _iter_top_level_objects(text: str, *, max_chars: int = _MAX_SCAN_CHARS) -> list[str]:
    tail = text[-max_chars:] if len(text) > max_chars else text
    stack: list[tuple[int, bool]] = []
    kept: list[tuple[int, int]] = []
    in_str = False
    escaped = False
    n = len(tail)
    for idx, ch in enumerate(tail):
        if in_str:
            if ch == "\n":
                # Strict JSON strings cannot contain raw newlines; reset after stray prose quotes.
                in_str = False
                escaped = False
            elif escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            if stack and stack[-1][1]:
                in_str = True
        elif ch == "{":
            j = idx + 1
            while j < n and tail[j] in " \t\r\n":
                j += 1
            looks_json = j < n and tail[j] in ('"', "}")
            stack.append((idx, looks_json))
        elif ch == "}" and stack:
            start, looks_json = stack.pop()
            if looks_json:
                while kept and kept[-1][0] > start:
                    kept.pop()
                kept.append((start, idx + 1))
    return [tail[s:e] for s, e in kept]


def _extract_explicit_json_schema(task_prompt: str) -> str | None:
    candidates: list[str] = []
    for match in _EXPLICIT_LEAD.finditer(task_prompt):
        prefix = task_prompt[max(0, match.start() - 32) : match.start()]
        if _NEGATED_LEAD.search(prefix):
            continue
        obj = _scan_balanced_object(task_prompt, match.end())
        if obj and _PLACEHOLDER.search(obj):
            candidates.append(obj)
    return candidates[0] if len(candidates) == 1 else None


def parse_strict_json(raw: str) -> Any:
    def finite(s: str) -> float:
        n = float(s)
        if not math.isfinite(n):
            raise ValueError("non-finite JSON number")
        return n

    return json.loads(raw, parse_float=finite, parse_constant=finite)


def _field(value: Any) -> FieldSpec:
    if isinstance(value, list):
        item = _field(value[0]) if value else FieldSpec()
        if item.kind == "list":
            return item
        return FieldSpec("list", item_kind=item.kind if item.kind in ("int", "str") else None)
    if isinstance(value, dict):
        return FieldSpec("dict")
    if not isinstance(value, str):
        return FieldSpec()
    token = value.strip().lower()
    bounds = re.fullmatch(r"<int(?:eger)?\s+(-?\d+)\s*[-–]\s*(-?\d+)>", token)
    if bounds:
        return FieldSpec("int", int(bounds[1]), int(bounds[2]))
    if re.fullmatch(r"<0\s+or\s+1>", token):
        return FieldSpec("int", 0, 1)
    if re.search(r"\bor\b", token):
        return FieldSpec()
    list_type = re.match(r"<list of (strings?|ints?|integers?)\b", token)
    if list_type:
        return FieldSpec("list", item_kind="str" if list_type[1].startswith("str") else "int")
    for kind, pattern in [
        ("int", "int(?:eger)?"),
        ("float", "float"),
        ("str", "str(?:ing)?|label|letter"),
        ("list", "list"),
        ("dict", "dict(?:ionary)?"),
    ]:
        if re.match(r"<(?:" + pattern + r")\b", token):
            return FieldSpec(kind)
    return FieldSpec()


def _enum(prompt: str) -> tuple[str, ...]:
    match = re.search(r"(?:use exactly one of|allowed labels)[ \t]*:", prompt, re.IGNORECASE)
    if not match:
        return ()
    lines = prompt[match.end() :].lstrip().splitlines()
    if not lines:
        return ()
    s = lines[0].strip()
    if not re.search(r"[,;|]|\s+or\s+", s):
        # One label per line, either bulleted, quoted, or an identifier. Stop
        # before the next paragraph or prose sentence rather than guessing.
        labels = []
        for line in lines:
            t = line.strip()
            if not re.fullmatch(r"[-*] .+|`[^`]+`|\"[^\"]+\"|'[^']+'|[\w-]+", t):
                break
            labels.append(t)
        s = "\n".join(labels)
    else:
        s = re.split(r"\.\s+", s, maxsplit=1)[0]
    s = s.rstrip(".").strip("[]")
    # Consume only a delimited list, never the surrounding instruction text.
    parts = re.split(r"[,;|\n]|\s+or\s+", s)
    tokens = tuple(
        p.strip().removeprefix("- ").removeprefix("* ").strip(" \t\"'`") for p in parts if p.strip()
    )
    return tokens if len(tokens) >= 2 and all(re.fullmatch(r"[\w][\w +./()-]*", t) for t in tokens) else ()


def parse_task_contract(task_prompt: str) -> TaskContract:
    blocks = [b for b in _BLOCK.findall(task_prompt) if b.strip() not in ("", "...", "…")]
    requires_eval_tag = True
    if len(blocks) == 1:
        block = blocks[0].strip()
        prompt = _BLOCK.sub("", task_prompt)
    elif len(blocks) == 0 and not _EVAL_TAG_ANY.search(task_prompt):
        explicit = _extract_explicit_json_schema(task_prompt)
        if explicit is None:
            return TaskContract()
        block = explicit.strip()
        requires_eval_tag = False
        prompt = task_prompt.replace(explicit, "", 1)
    else:
        return TaskContract()
    if block.startswith("{"):
        # Leave quoted tokens alone; make unquoted placeholders into JSON strings.
        source = re.sub(
            r'"(?:\\.|[^"\\])*"|<[^<>\n]+>', lambda m: json.dumps(m[0]) if m[0][0] == "<" else m[0], block
        )
        try:
            values = parse_strict_json(re.sub(r",\s*\.\.\.\s*]", "]", source))
        except ValueError:
            return TaskContract()
        if not isinstance(values, dict):
            return TaskContract()
        kind = "json_object"
    else:
        scalar = _SCALAR.fullmatch(block)
        if not scalar or "\n" in scalar[2]:
            return TaskContract()
        values, kind = {scalar[1]: scalar[2]}, "key_value_scalar"
    fields = {k: _field(v) for k, v in values.items()}
    contract = TaskContract(
        kind,
        fields,
        is_ambiguous=not fields or any(f.kind is None for f in fields.values()),
        requires_eval_tag=requires_eval_tag,
    )
    lists = [k for k, v in fields.items() if v.kind == "list"]
    enums = _enum(prompt)
    eligible = [k for k, v in fields.items() if v.kind in ("str", "list", None)]
    named = [k for k in eligible if "label" in k.lower() or "<label" in str(values[k]).lower()]
    targets = named or eligible
    if enums and len(targets) == 1:
        fields[targets[0]].allowed = enums
    for sentence in re.split(r"[.!?;\n]", prompt):
        if re.search(r"\b(?:not|never|optional|possibly)\b|non-disjoint", sentence, re.IGNORECASE):
            continue
        same = re.search(r"\bsame\b.*\bin both lists is a grading error", sentence, re.IGNORECASE)
        if not (same or re.search(r"\bdisjoint\b", sentence, re.IGNORECASE)):
            continue
        named = [k for k in lists if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", sentence)]
        if len(named) == 2:
            contract.disjoint_pairs.append((named[0], named[1]))
        elif len(lists) == 2 and (
            same
            or re.search(
                r"\blists?\s+(?:(?:must|should|shall) be|are)\s+disjoint\b|\bdisjoint lists\b",
                sentence,
                re.IGNORECASE,
            )
        ):
            contract.disjoint_pairs.append((lists[0], lists[1]))
    count = re.search(r"\bchoose exactly (\d+)\b", prompt, re.IGNORECASE)
    counts = [k for k, v in fields.items() if v.kind == "int" and re.search(r"^n_|count", k)]
    if count and len(counts) == len(lists) == 1:
        contract.exact_count = int(count[1])
        contract.count_field, contract.list_field = counts[0], lists[0]
    return contract


def validate_answer(answer: Any, contract: TaskContract) -> list[str]:
    if not isinstance(answer, dict):
        return ["answer must be a JSON object"]
    try:
        json.dumps(answer, allow_nan=False)
    except (TypeError, ValueError):
        return ["answer must contain only finite JSON values"]
    errors = []
    types = {"int": (int,), "float": (float, int), "str": (str,), "list": (list,), "dict": (dict,)}
    for key, spec in contract.fields.items():
        if key not in answer:
            errors.append(f"missing required field: {key}")
            continue
        val = answer[key]
        if spec.kind and type(val) not in types[spec.kind]:
            errors.append(f"{key}: expected {spec.kind}")
            continue
        if spec.minimum is not None and not spec.minimum <= val <= spec.maximum:
            errors.append(f"{key}: outside [{spec.minimum}, {spec.maximum}]")
        items = val if isinstance(val, list) else [val]
        if spec.allowed and any(v not in spec.allowed for v in items):
            errors.append(f"{key}: value outside allowed labels")
        if isinstance(val, list) and any(
            isinstance(v, str) and not v.strip() or spec.item_kind and type(v) not in types[spec.item_kind]
            for v in val
        ):
            errors.append(f"{key}: invalid list item")
    for a, b in contract.disjoint_pairs:
        if (
            isinstance(answer.get(a), list)
            and isinstance(answer.get(b), list)
            and any(v in answer[b] for v in answer[a])
        ):
            errors.append(f"{a} and {b} must be disjoint")
    if contract.exact_count is not None:
        items = answer.get(contract.list_field)
        if (
            not isinstance(items, list)
            or len(items) != contract.exact_count
            or answer.get(contract.count_field) != contract.exact_count
        ):
            errors.append(
                f"{contract.list_field} and {contract.count_field}: expected exactly {contract.exact_count}"
            )
    return errors


def extract_answer_from_final_response(
    text: str, contract: TaskContract, *, strict: bool = True
) -> dict | None:
    for block in reversed(_BLOCK.findall(text)):
        try:
            if contract.format_kind == "key_value_scalar" and (m := _SCALAR.fullmatch(block)):
                if m[1] not in contract.fields:
                    continue
                try:
                    val = parse_strict_json(m[2])
                except json.JSONDecodeError:
                    if contract.fields[m[1]].kind not in ("str", None):
                        continue
                    val = m[2]
                obj = {m[1]: val}
            else:
                obj = parse_strict_json(block)
            if not is_template_echo(obj) and not validate_answer(obj, contract if strict else TaskContract()):
                return obj
        except ValueError:
            continue
    if not contract.requires_eval_tag and contract.format_kind == "json_object" and contract.fields:
        required = set(contract.fields)
        for cand in reversed(_iter_top_level_objects(text)):
            try:
                obj = parse_strict_json(cand)
            except ValueError:
                continue
            if not isinstance(obj, dict) or not required.issubset(obj):
                continue
            if not is_template_echo(obj) and not validate_answer(obj, contract if strict else TaskContract()):
                return obj
    return None


def write_canonical_answer(agent_dir: Path, answer: dict, *, benchmark_mode: bool = False) -> Path:
    if not isinstance(answer, dict):
        raise TypeError("answer must be a JSON object")
    raw = json.dumps(answer, allow_nan=False, indent=2) + "\n"
    dest = agent_dir / _NAMES[benchmark_mode]
    tmp = None
    try:
        with NamedTemporaryFile(dir=agent_dir, delete=False, mode="w", encoding="utf-8") as f:
            tmp = Path(f.name)
            f.write(raw)
        os.replace(tmp, dest)
        (agent_dir / _NAMES[not benchmark_mode]).unlink(missing_ok=True)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return dest


def clear_answer_files(agent_dir: Path) -> None:
    for name in _NAMES:
        (agent_dir / name).unlink(missing_ok=True)
