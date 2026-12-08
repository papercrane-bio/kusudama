"""Read-only stdio MCP server exposing deterministic preclinical evaluation tools and resources."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .contract import parse_task_contract, validate_answer
from .graders import grade_answer, grade_eval
from .recon import inspect_workspace

SERVER_NAME = "txbench"
SERVER_VERSION = "0.2.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = {"2024-11-05", "2025-03-26", "2025-06-18"}

_READ_ONLY_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

TOOLS = [
    {
        "name": "txbench_inspect_workspace",
        "description": (
            "Inspect a staged preclinical data directory: list file types, tabular shapes/columns, "
            "image files, and optional bounded SHA-256 hashes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "data_dir": {"type": "string", "description": "Path to an existing task data directory."},
                "include_hashes": {
                    "type": "boolean",
                    "description": "When true, compute SHA-256 hashes up to max_files and max_hash_bytes.",
                    "default": False,
                },
                "max_files": {
                    "type": "integer",
                    "description": "Maximum files to summarize (1 to 500).",
                    "default": 100,
                },
                "max_hash_bytes": {
                    "type": "integer",
                    "description": "Maximum total bytes read when include_hashes is true (1 to 200000000).",
                    "default": 50000000,
                },
            },
            "required": ["data_dir"],
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
    {
        "name": "txbench_parse_contract",
        "description": "Parse the JSON format, required fields, types, and constraints from a task prompt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_prompt": {"type": "string", "description": "Full text of the TxBench task prompt."},
            },
            "required": ["task_prompt"],
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
    {
        "name": "txbench_validate_answer",
        "description": (
            "Validate a candidate JSON answer against the contract parsed from a task prompt. "
            "Always returns contract ambiguity metadata alongside validation errors."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_prompt": {"type": "string", "description": "Full text of the TxBench task prompt."},
                "answer": {"description": "Candidate JSON value to validate against the parsed contract."},
            },
            "required": ["task_prompt", "answer"],
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
    {
        "name": "txbench_grade_answer",
        "description": "Score a candidate answer dict with deterministic local graders.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "answer": {"description": "Candidate JSON object (or null for missing answer)."},
                "grader_spec": {
                    "type": ["object", "array"],
                    "description": "Grader specification object with 'type' and optional 'config', or a non-empty list of grader specs.",
                },
            },
            "required": ["answer", "grader_spec"],
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
    {
        "name": "txbench_toolkit_info",
        "description": "List read-only signatures and docstrings for pharma_toolkit.py routines, or inspect one routine.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "function_name": {
                    "type": "string",
                    "description": "Optional public function name in toolkit.py to return full source for.",
                },
            },
        },
        "annotations": _READ_ONLY_ANNOTATIONS,
    },
]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resources() -> list[dict[str, Any]]:
    root = _repo_root()
    candidates = [
        (
            "txbench://toolkit.py",
            "pharma_toolkit.py",
            "Read-only preclinical pharmacology toolkit source.",
            "text/x-python",
            Path(__file__).with_name("toolkit.py"),
        ),
        (
            "txbench://docs/architecture",
            "ARCHITECTURE.md",
            "Preclinical pharmacology harness architecture and isolation specification.",
            "text/markdown",
            root / "ARCHITECTURE.md",
        ),
    ]
    return [
        {"uri": uri, "name": name, "description": desc, "mimeType": mime, "_path": path}
        for uri, name, desc, mime, path in candidates
        if path.is_file()
    ]


def _same_path(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a == b


def _is_under_root(path: Path, root: Path) -> bool:
    return any(_same_path(cand, root) for cand in (path, *path.parents))


def _has_hidden_part(parts: tuple[str, ...]) -> bool:
    return any(part.startswith(".") and part not in (".", "..") for part in parts)


def _validate_data_dir(raw_path: Any, *, allowed_roots: tuple[Path, ...] = ()) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("data_dir must be a non-empty path string")
    try:
        path = Path(raw_path).expanduser()
    except RuntimeError as exc:
        raise ValueError(f"invalid data_dir path: {exc}") from exc
    if path.is_symlink():
        raise ValueError("data_dir must not be a symlink")
    if not path.exists() or not path.is_dir():
        raise ValueError(f"data_dir is not an existing directory: {raw_path}")
    resolved = path.resolve()
    home = Path.home().resolve()
    data_vol = Path("/System/Volumes/Data")
    if (
        resolved == resolved.parent
        or _is_under_root(home, resolved)
        or (data_vol.exists() and _same_path(resolved, data_vol))
    ):
        raise ValueError("refusing to inspect filesystem root, home, or an ancestor of home")
    if _has_hidden_part(resolved.parts):
        raise ValueError("refusing to inspect paths containing hidden components")
    if allowed_roots and not any(_is_under_root(resolved, root.resolve()) for root in allowed_roots):
        raise ValueError(f"data_dir is outside configured allowed roots: {raw_path}")
    return resolved


def _bounded_hash_directory(data_dir: Path, *, max_files: int, max_bytes: int) -> tuple[dict[str, str], bool]:
    hashes: dict[str, str] = {}
    total_bytes = 0
    truncated = False
    for path in sorted(p for p in data_dir.rglob("*") if not p.is_symlink() and p.is_file()):
        rel = path.relative_to(data_dir)
        if _has_hidden_part(rel.parts):
            continue
        if len(hashes) >= max_files:
            truncated = True
            break
        size = path.stat().st_size
        if total_bytes + size > max_bytes:
            truncated = True
            break
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        hashes[rel.as_posix()] = digest.hexdigest()
        total_bytes += size
    return hashes, truncated


def _contract_summary(contract: Any) -> dict[str, Any]:
    data = asdict(contract)
    data["required_keys"] = list(contract.required_keys)
    return data


def _toolkit_entries() -> list[dict[str, Any]]:
    source = Path(__file__).with_name("toolkit.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    entries = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            segment = ast.get_source_segment(source, node) or ""
            ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
            signature = f"def {node.name}({ast.unparse(node.args)}){ret}"
            entries.append(
                {
                    "name": node.name,
                    "signature": signature,
                    "doc": ast.get_docstring(node) or "",
                    "source": segment,
                }
            )
    return entries


def call_tool(
    name: str,
    arguments: dict[str, Any] | None,
    *,
    allowed_roots: tuple[Path, ...] = (),
) -> dict[str, Any]:
    args = {} if arguments is None else arguments
    if not isinstance(args, dict):
        raise ValueError("tool arguments must be a JSON object")

    if name == "txbench_inspect_workspace":
        data_dir = _validate_data_dir(args.get("data_dir"), allowed_roots=allowed_roots)
        max_files = args.get("max_files", 100)
        if type(max_files) is not int or not 1 <= max_files <= 500:
            raise ValueError("max_files must be an integer between 1 and 500")
        include_hashes = args.get("include_hashes", False)
        if type(include_hashes) is not bool:
            raise ValueError("include_hashes must be a boolean")
        max_hash_bytes = args.get("max_hash_bytes", 50_000_000)
        if type(max_hash_bytes) is not int or not 1 <= max_hash_bytes <= 200_000_000:
            raise ValueError("max_hash_bytes must be an integer between 1 and 200000000")
        report = inspect_workspace(data_dir, max_files=max_files, skip_hidden=True)
        if include_hashes:
            hashes, truncated = _bounded_hash_directory(
                data_dir, max_files=max_files, max_bytes=max_hash_bytes
            )
            report["hashes"] = hashes
            report["hashes_truncated"] = truncated
        return report

    if name == "txbench_parse_contract":
        prompt = args.get("task_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("task_prompt must be a non-empty string")
        return _contract_summary(parse_task_contract(prompt))

    if name == "txbench_validate_answer":
        prompt = args.get("task_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("task_prompt must be a non-empty string")
        if "answer" not in args:
            raise ValueError("answer is required")
        parsed = parse_task_contract(prompt)
        errors = validate_answer(args["answer"], parsed)
        return {
            "valid": not errors,
            "errors": errors,
            "contract": _contract_summary(parsed),
        }

    if name == "txbench_grade_answer":
        if "answer" not in args:
            raise ValueError("answer is required")
        grader_spec = args.get("grader_spec")
        answer = args["answer"]
        if answer is not None and not isinstance(answer, dict):
            raise ValueError("answer must be a JSON object or null")
        if isinstance(grader_spec, list):
            if not grader_spec or not all(
                isinstance(item, dict) and isinstance(item.get("type"), str) for item in grader_spec
            ):
                raise ValueError("grader_spec list must contain objects with string 'type'")
            return asdict(grade_eval(answer, {"graders": grader_spec}))
        if not isinstance(grader_spec, dict) or not isinstance(grader_spec.get("type"), str):
            raise ValueError("grader_spec must be an object with a string 'type'")
        return asdict(grade_answer(answer, grader_spec))

    if name == "txbench_toolkit_info":
        entries = _toolkit_entries()
        fn_name = args.get("function_name")
        if fn_name is None:
            return {
                "count": len(entries),
                "functions": [
                    {"name": e["name"], "signature": e["signature"], "doc": e["doc"]} for e in entries
                ],
            }
        if not isinstance(fn_name, str):
            raise ValueError("function_name must be a string")
        for entry in entries:
            if entry["name"] == fn_name:
                return entry
        raise ValueError(f"unknown toolkit function: {fn_name}")

    raise KeyError(f"unknown tool: {name}")


def _valid_rpc_id(value: Any) -> bool:
    return value is None or type(value) in (str, int)


def _parse_json_strict(raw: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {token}")

    def _finite_float(token: str) -> float:
        num = float(token)
        if not math.isfinite(num):
            raise ValueError(f"non-finite JSON float: {token}")
        return num

    return json.loads(raw, parse_constant=_reject_constant, parse_float=_finite_float)


def handle_message(msg: Any, *, allowed_roots: tuple[Path, ...] = ()) -> dict[str, Any] | None:
    """Process one decoded JSON-RPC 2.0 request and return a reply dict or None for notifications."""
    raw_id = msg.get("id") if isinstance(msg, dict) else None
    safe_id = raw_id if _valid_rpc_id(raw_id) else None
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return {"jsonrpc": "2.0", "id": safe_id, "error": {"code": -32600, "message": "Invalid Request"}}

    has_id = "id" in msg
    if has_id and not _valid_rpc_id(raw_id):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: id must be string, integer, or null"}}

    msg_id = raw_id
    method = msg["method"]
    raw_params = msg.get("params")
    if raw_params is not None and not isinstance(raw_params, dict):
        if not has_id:
            return None
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": "params must be a JSON object"}}
    params = {} if raw_params is None else raw_params

    if method == "notifications/initialized" or (method.startswith("notifications/") and not has_id):
        return None

    if not has_id:
        return None

    try:
        if method == "initialize":
            requested = params.get("protocolVersion")
            version = (
                requested
                if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}

        if method == "resources/list":
            listed = [{k: v for k, v in item.items() if k != "_path"} for item in _resources()]
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": listed}}

        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str):
                return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": "uri string required"}}
            for item in _resources():
                if item["uri"] == uri:
                    text = item["_path"].read_text(encoding="utf-8")
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "contents": [{"uri": uri, "mimeType": item["mimeType"], "text": text}]
                        },
                    }
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32002, "message": f"resource not found: {uri}"}}

        if method == "tools/call":
            if not isinstance(params.get("name"), str):
                return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": "tool name required"}}
            try:
                payload = call_tool(params["name"], params.get("arguments"), allowed_roots=allowed_roots)
                text = json.dumps(payload, indent=2, allow_nan=False)
                result = {"content": [{"type": "text", "text": text}], "isError": False}
            except KeyError as exc:
                detail = str(exc.args[0]) if exc.args else str(exc)
                return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": detail}}
            except Exception as exc:  # noqa: BLE001 - Surface tool errors inside MCP isError envelopes.
                result = {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}

        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    except Exception as exc:  # noqa: BLE001 - Keep stdio loop alive on unexpected errors.
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32603, "message": f"Internal error: {exc}"}}


def serve_stdio(stdin=None, stdout=None, *, allowed_roots: tuple[Path, ...] = ()) -> int:
    """Serve newline-delimited JSON-RPC 2.0 MCP messages while isolating stdout from tool prints."""
    in_stream = stdin if stdin is not None else getattr(sys.stdin, "buffer", sys.stdin)
    out_stream = stdout or sys.stdout
    saved_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        for raw_line in in_stream:
            if isinstance(raw_line, (bytes, bytearray)):
                try:
                    line = raw_line.decode("utf-8").strip()
                except UnicodeDecodeError as exc:
                    reply: dict[str, Any] | None = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                    out_stream.write(json.dumps(reply, allow_nan=False) + "\n")
                    out_stream.flush()
                    continue
            else:
                line = raw_line.strip()
            if not line:
                continue
            try:
                msg = _parse_json_strict(line)
            except (ValueError, RecursionError) as exc:
                reply = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            else:
                reply = handle_message(msg, allowed_roots=allowed_roots)
            if reply is not None:
                out_stream.write(json.dumps(reply, allow_nan=False) + "\n")
                out_stream.flush()
    finally:
        sys.stdout = saved_stdout
    return 0
