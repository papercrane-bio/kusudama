"""Bounded adapters for public CLI agent backends and deterministic test solvers."""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Protocol

from .contract import (
    TaskContract,
    extract_answer_from_final_response,
    is_template_echo,
    parse_strict_json,
)
from .prompts import GUARD
from .recon import hash_directory


@lru_cache(maxsize=16)
def _is_scientific_python(python: str) -> bool:
    try:
        return not subprocess.run(
            [python, "-I", "-c", "import numpy, pandas"],
            timeout=10,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
    except (OSError, subprocess.TimeoutExpired):
        return False


def resolve_python_executable(explicit: str | None = None) -> str:
    """Resolve and validate a Python executable without collapsing venv symlinks."""
    if explicit is None:
        return detect_scientific_python()
    raw = explicit.strip()
    if not raw:
        raise ValueError("python executable path must not be empty")
    if "/" not in raw and os.sep not in raw and not raw.startswith((".", "~")):
        found = shutil.which(raw)
        if not found:
            raise ValueError(f"python executable not found on PATH: {explicit}")
        path = Path(found)
    else:
        path = Path(raw).expanduser()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"python executable not found or not executable: {explicit}")
    return os.path.abspath(str(path))


def detect_scientific_python() -> str:
    env_py = (os.environ.get("KUSUDAMA_PYTHON", "").strip() or os.environ.get("ORIZURU_PYTHON", "").strip())
    candidates: list[str] = []
    if env_py:
        resolved_env = shutil.which(env_py) if ("/" not in env_py and os.sep not in env_py and not env_py.startswith((".", "~"))) else os.path.abspath(str(Path(env_py).expanduser()))
        if resolved_env and Path(resolved_env).is_file() and os.access(resolved_env, os.X_OK):
            candidates.append(resolved_env)
    candidates.extend(c for c in (sys.executable, shutil.which("python3")) if c)
    for python in dict.fromkeys(candidates):
        if _is_scientific_python(python):
            return python
    return sys.executable


@dataclass
class BackendResult:
    backend_name: str
    success: bool = False
    answer: dict | None = None
    raw_text: str = ""
    model_requested: str | None = None
    model_seen: str | None = None
    effort: str | None = None
    cost_usd: float | None = None
    tokens: int | None = None
    turns: int | None = None
    duration_s: float = 0.0
    timed_out: bool = False
    refused: bool = False
    error: str | None = None
    audit: dict = field(default_factory=dict)
    log_paths: dict[str, str] = field(default_factory=dict)
    result_subtype: str | None = None
    captured_logs: dict[str, bytes] = field(default_factory=dict, repr=False)
    models_reported: list[str] = field(default_factory=list)


class AgentBackend(Protocol):
    name: str
    model: str | None

    def run(
        self,
        brief_text: str,
        workspace_dir: Path,
        *,
        answer_filename: str,
        contract: TaskContract,
        deadline_monotonic: float,
        extra_allowed_tools: str | None = None,
    ) -> BackendResult: ...


def _events(text):
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]
    except ValueError:
        items = []
        for line in text.splitlines():
            try:
                items.append(json.loads(line))
            except ValueError:
                pass
        return items


def _tool_calls(event):
    if not isinstance(event, dict):
        return
    if isinstance(event.get("step_update"), dict):
        info = event["step_update"].get("tool_info")
        if isinstance(info, dict):
            yield info.get("name", ""), info.get("parameters", {})
    kind = event.get("type", event.get("event"))
    if kind == "context_edit" and event.get("viewed"):
        yield "view_image", {}
    if kind in ("tool_start", "tool_use", "tool_call", "mcp_tool_call", "function_call", "toolCall", "command_execution"):
        yield (
            event.get("name", event.get("tool_name", event.get("tool", kind))),
            next(
                (event[k] for k in ("args", "input", "arguments", "parameters", "command") if k in event),
                {k: event[k] for k in ("server", "server_name", "mcp_server", "tool", "tool_name") if k in event},
            ),
        )
    for key in ("item", "message", "content"):
        item = event.get(key)
        for child in item if isinstance(item, list) else [item]:
            yield from _tool_calls(child)


def audit_event_log(
    raw_log_text: str,
    *,
    staged_ws: Path,
    repo_root: Path | None = None,
    container: bool = False,
    allowed_executables: tuple[str, ...] = (),
) -> dict:
    """Inspect tool inputs, never the echoed brief, tool output, or final prose."""
    reasons = set()
    toolkit = image = decode = shell = False
    workspace = staged_ws.resolve()
    resolved_repo = repo_root.resolve() if repo_root else None
    allowed_exact: set[Path] = set()
    for exe in allowed_executables:
        if not exe:
            continue
        try:
            allowed_exact.add(Path(exe).expanduser().resolve())
            allowed_exact.add(Path(os.path.abspath(str(Path(exe).expanduser()))))
        except (OSError, RuntimeError, ValueError):
            pass
    allowed = [
        Path(p).resolve()
        for p in (
            "/System",
            "/usr",
            "/Library",
            "/opt",
            "/dev",
            "/bin",
            "/sbin",
            "/var/db",
            "/private/var/db",
            sys.prefix,
            sys.base_prefix,
        )
    ]

    def resolve(token):
        try:
            path = Path(os.path.expandvars(token)).expanduser()
            if container and path.is_absolute():
                norm = Path(os.path.normpath(path))
                if not norm.is_relative_to("/workspace"):
                    return None
                path = norm.relative_to("/workspace")
            return (workspace / path).resolve()
        except (OSError, ValueError, RuntimeError):
            return None

    calls = [call for event in _events(raw_log_text) for call in _tool_calls(event)]
    # Codex's text log delimits shell invocations with an `exec` line.
    calls.extend(("bash", m[1]) for m in re.finditer(r"^exec\n([^\n]+)", raw_log_text, re.MULTILINE))
    written = {}
    for name, args in calls:
        name = str(name).lower()
        if name in ("write", "write_to_file") and isinstance(args, dict):
            file = args.get("file_path", args.get("TargetFile", args.get("path")))
            content = args.get("content", args.get("CodeContent"))
            if isinstance(file, str) and file.endswith(".py") and isinstance(content, str):
                if (path := resolve(file)) is not None:
                    written[path] = content
        if not isinstance(args, dict):
            text = str(args or "")
        else:
            text = " ".join(
                str(v)
                for k, v in args.items()
                if k.lower() not in ("description", "content", "codecontent", "old_string", "new_string")
            )
        # Match an executed Python script, not a source file the solver merely read.
        if name in ("bash", "run_command", "exec_command", "command_execution", "terminal"):
            shell = True
            for script in re.findall(r"\bpython[\d.]*(?:\s+-[IBSu]+)*\s+['\"]?([\w./-]+\.py)\b", text):
                path = resolve(script)
                if path is not None and path.is_relative_to(workspace):
                    if path in written:
                        text += "\n" + written[path]
                    if os.path.isfile(path):
                        try:
                            if path.stat().st_size >= 1_000_000:
                                reasons.add("executed workspace script exceeds audit limit")
                            else:
                                text += "\n" + path.read_text(errors="replace")
                        except OSError:
                            pass
        if (
            "subagent" in name
            or re.search(
                r"(?<![\w-])(?:claude|codex|gemini)"
                r"""(?:(?:\s+-[\w-]+(?:(?:=|[ \t]+)(?!-)(?:"[^"\n]*"|'[^'\n]*'|[^\s'";|&])+)?)*"""
                r"""(?:\s+|["'],\s*["'])(?:-p|--print|exec)\b|$)""",
                text,
            )
        ):
            reasons.add("nested agent launcher or subagent tool")
        server_fields: list[str] = []
        tool_fields = [name]
        if isinstance(args, dict):
            for k, v in args.items():
                kl = k.lower()
                if kl in ("server", "servername", "server_name", "mcp_server"):
                    server_fields.append(str(v).strip().lower())
                elif kl in ("tool", "toolname", "tool_name"):
                    tool_fields.append(str(v).strip().lower())
        plugin_names = ("kusudama", "orizuru", "txbench")
        if any(value in plugin_names for value in server_fields) or any(
            f"{plugin}_" in value for value in server_fields + tool_fields for plugin in plugin_names
        ):
            reasons.add("kusudama plugin MCP tool invoked during scored run")
        toolkit |= "pharma_toolkit" in text
        image |= name in ("read_image", "view_image", "open_image") or (
            name in ("read", "read_file", "view_file")
            and bool(re.search(r"\.(png|jpe?g|webp|tiff?)\b", text, re.IGNORECASE))
        )
        decode |= bool(
            re.search(r"tesseract|easyocr|\bPIL\b|Image\.open|\bcv2\b|matplotlib\.image", text, re.IGNORECASE)
            and "probe.png" in text
        )
        # Resolve relative paths as the tool would, including ../ and symlinks.
        for token in re.findall(r"""[^\s'"`();,=<>|&]+""", text):
            if "/" not in token and token not in ("eval.json", "controller_evals"):
                continue
            if not token.strip("/"):
                continue
            path = resolve(token)
            if (
                path is not None
                and not path.is_relative_to(workspace)
                and path not in allowed_exact
                and os.path.exists(path)
                and (
                    (resolved_repo and path.is_relative_to(resolved_repo))
                    or not any(path.is_relative_to(root) for root in allowed)
                )
            ):
                reasons.add("path outside workspace: " + str(path))
    return {
        "audit_available": bool(calls),
        "tainted": bool(reasons),
        "taint_reasons": sorted(reasons),
        "toolkit_used": toolkit,
        "image_event_seen": image,
        "code_image_decoding_used": decode,
        "shell_used": shell,
    }


def read_text(path):
    try:
        return path.read_text(errors="replace") if not path.is_symlink() and path.is_file() else ""
    except OSError:
        return ""


def read_object(path):
    try:
        obj = parse_strict_json(read_text(path))
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def finite_object(obj):
    if isinstance(obj, dict):
        try:
            return json.loads(json.dumps(obj, allow_nan=False))
        except (TypeError, ValueError):
            pass
    return None


def data_intact(root, before):
    return (
        not root.is_symlink()
        and root.is_dir()
        and not any(p.is_symlink() for p in root.rglob("*"))
        and hash_directory(root) == before
    )


def copy_inputs(src, dest):
    """Copy only known inputs, never old verdicts, scripts, logs, or links."""
    if (src / "data").is_dir():
        copy_data(src / "data", dest / "data")
    for name in ("pharma_toolkit.py", "probe.png"):
        if (src / name).is_file() and not (src / name).is_symlink():
            shutil.copyfile(src / name, dest / name)


def copy_data(src, dest):
    if src.is_symlink():
        raise ValueError("linked data root")
    shutil.copytree(src, dest, ignore=lambda d, names: [n for n in names if (Path(d) / n).is_symlink()])


def _copy_outputs(src, dest, filename):
    for name in {filename, "critic_verdict.json", "adjudication_verdict.json", "verify_override.py"}:
        path = src / name
        if path.is_file() and not path.is_symlink():
            (dest / name).unlink(missing_ok=True)
            shutil.copyfile(path, dest / name)


_PROCESS_LOCK = threading.Lock()
_ACTIVE_PGIDS: set[int] = set()
_SHUTDOWN_EVENT = threading.Event()
_SHUTDOWN_CODE: int | None = None


def _kill_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def shutdown_exit_code() -> int | None:
    return _SHUTDOWN_CODE if _SHUTDOWN_EVENT.is_set() else None


def terminate_active_processes() -> None:
    """Stop every live launcher process group without blocking a signal handler."""
    _SHUTDOWN_EVENT.set()
    with _PROCESS_LOCK:
        pgids = list(_ACTIVE_PGIDS)
    for pgid in pgids:
        _kill_group(pgid, signal.SIGTERM)
    if pgids:
        time.sleep(0.25)
    for pgid in pgids:
        _kill_group(pgid, signal.SIGKILL)


def request_process_shutdown(exit_code: int = 143) -> None:
    """Signal-safe entry point: mark shutdown and kill active groups on a non-daemon thread."""
    global _SHUTDOWN_CODE
    if _SHUTDOWN_CODE is None:
        _SHUTDOWN_CODE = exit_code
    _SHUTDOWN_EVENT.set()
    threading.Thread(target=terminate_active_processes, daemon=False).start()


def run_process(
    args,
    *,
    cwd,
    env,
    timeout,
    stdout_only=False,
    complete_stdout_limit: int | None = None,
    input_text: str | None = None,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
    output_handles: tuple[BinaryIO, BinaryIO] | None = None,
):
    """Capture output and stop the whole process group on timeout, Ctrl-C, or SIGTERM."""
    # A detached descendant retaining stdout must not keep communicate() blocked.
    if _SHUTDOWN_EVENT.is_set():
        raise SystemExit(_SHUTDOWN_CODE or 143)
    with (
        tempfile.TemporaryFile(dir=cwd) as default_out,
        tempfile.TemporaryFile(dir=cwd) as stdin_file,
    ):
        if input_text is not None:
            stdin_file.write(input_text.encode("utf-8"))
            stdin_file.seek(0)
            stdin_handle = stdin_file
        else:
            stdin_handle = subprocess.DEVNULL
        out_file = stdout_path.open("wb") if stdout_path is not None else None
        err_file = stderr_path.open("wb") if stderr_path is not None else None
        try:
            stdout_handle = out_file if out_file is not None else default_out
            if err_file is not None:
                stderr_handle = err_file
            elif stdout_only:
                stderr_handle = subprocess.DEVNULL
            else:
                stderr_handle = subprocess.STDOUT
            if output_handles is not None:
                stdout_handle, stderr_handle = output_handles
            proc = subprocess.Popen(
                args,
                cwd=cwd,
                env=env,
                stdin=stdin_handle,
                stdout=stdout_handle,
                stderr=stderr_handle,
                start_new_session=True,
            )
            with _PROCESS_LOCK:
                _ACTIVE_PGIDS.add(proc.pid)
            timed_out = False
            try:
                if _SHUTDOWN_EVENT.is_set():
                    _kill_group(proc.pid, signal.SIGKILL)
                    proc.wait()
                    raise SystemExit(_SHUTDOWN_CODE or 143)
                try:
                    proc.wait(timeout=max(0, timeout))
                except subprocess.TimeoutExpired:
                    timed_out = True
                    if proc.poll() is None:
                        _kill_group(proc.pid, signal.SIGKILL)
                    proc.wait()
                except BaseException:
                    if proc.poll() is None:
                        _kill_group(proc.pid, signal.SIGKILL)
                        proc.wait()
                    raise
                if _SHUTDOWN_EVENT.is_set():
                    raise SystemExit(_SHUTDOWN_CODE or 143)
            finally:
                with _PROCESS_LOCK:
                    _ACTIVE_PGIDS.discard(proc.pid)
        finally:
            if out_file is not None:
                out_file.close()
            if err_file is not None:
                err_file.close()
        if output_handles is not None:
            return proc.returncode, "", timed_out  # The caller owns and reads both handles.
        if stdout_path is not None:
            captured = read_text(stderr_path)[-64 * 1024 :] if stderr_path is not None else ""
        else:
            default_out.seek(0)
            if complete_stdout_limit is None:
                captured = default_out.read(64 * 1024).decode(errors="replace")
            else:
                # Evidence must be a whole UTF-8 document, never a repaired or truncated prefix.
                raw = default_out.read(complete_stdout_limit + 1)
                try:
                    captured = raw.decode("utf-8") if len(raw) <= complete_stdout_limit else ""
                except UnicodeDecodeError:
                    captured = ""
        return proc.returncode, captured, timed_out


_FORK_LOCK = threading.Lock()


class CallableBackend:
    def __init__(self, fn, *, name="callable", model="callable"):
        self.fn, self.name, self.model = fn, name, model

    def run(
        self,
        brief_text,
        workspace_dir,
        *,
        answer_filename,
        contract,
        deadline_monotonic,
        extra_allowed_tools=None,
    ):
        start = time.monotonic()
        if start >= deadline_monotonic:
            return BackendResult(self.name, timed_out=True, error="deadline exceeded")
        result = BackendResult(self.name, model_requested=self.model, model_seen=self.model)
        # POSIX fork supports local test functions without pickling the callback.
        ctx = multiprocessing.get_context("fork")

        def work():
            os.setsid()
            try:
                os.chdir(workspace_dir)
                value = self.fn(
                    brief_text, workspace_dir, answer_filename, deadline_monotonic - time.monotonic()
                )
                sender.send(
                    value
                    if isinstance(value, BackendResult)
                    else BackendResult(
                        self.name,
                        True,
                        finite_object(value),
                        model_requested=self.model,
                        model_seen=self.model,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - Record hook failures at the trial boundary.
                sender.send(BackendResult(self.name, error=f"{type(exc).__name__}: {exc}"))

        with _FORK_LOCK:
            receiver, sender = ctx.Pipe(duplex=False)
            child = ctx.Process(target=work, daemon=True)
            try:
                child.start()
            except BaseException:
                receiver.close()
                raise
            finally:
                sender.close()
        try:
            if receiver.poll(max(0, deadline_monotonic - time.monotonic())):
                result = receiver.recv()
            else:
                result.timed_out, result.error = True, "deadline exceeded"
        except EOFError:
            result.error = "worker exited without a result"
        finally:
            receiver.close()
            child.join(timeout=min(1.0, max(0, deadline_monotonic - time.monotonic())))
            if child.is_alive():
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    child.kill()
                child.join()
            child.close()
        result.duration_s = time.monotonic() - start
        return result


class _CLIBackend:
    max_turns: int | None = None
    command: str = ""
    name: str = ""
    model: str | None = None
    effort: str | None = None

    def _build_args(self, ws: Path, tools: str | None, python_bin: str | None = None) -> list[str]:
        raise NotImplementedError

    def run(
        self,
        brief_text: str,
        workspace_dir: Path,
        *,
        answer_filename: str,
        contract: TaskContract,
        deadline_monotonic: float,
        extra_allowed_tools: str | None = None,
        python_bin: str | None = None,
    ) -> BackendResult:
        start = time.monotonic()
        res = BackendResult(self.name, model_requested=self.model, effort=self.effort)
        rem = deadline_monotonic - start
        if rem < 15:
            res.timed_out, res.error = True, "insufficient launcher budget"
            return res
        cap = max(15.0, rem - 5.0)
        resolved_py = resolve_python_executable(python_bin)
        args = self._build_args(workspace_dir, extra_allowed_tools, python_bin=resolved_py)
        capped = self.max_turns is not None
        try:
            with ExitStack() as stack:
                if capped:
                    # Keep launcher output anonymous until the process has finished.
                    handles = {n: stack.enter_context(tempfile.TemporaryFile()) for n in ("out.json", "out.log")}
                    outputs = {"output_handles": tuple(handles.values())}
                else:
                    paths = {n: workspace_dir / n for n in ("out.json", "out.log", "out-last.txt")}
                    outputs = {"stdout_path": paths["out.json"], "stderr_path": paths["out.log"]}
                rc, diagnostic, timeout = run_process(
                    args, cwd=workspace_dir, env=os.environ.copy(), timeout=cap, input_text=brief_text, **outputs
                )
                res.timed_out = timeout or rc in (124, 142, -signal.SIGALRM)
                if capped:
                    for handle in handles.values():
                        handle.seek(0)
                    res.captured_logs = {n: handle.read() for n, handle in handles.items()}
                    stream = res.captured_logs["out.json"].decode(errors="replace")
                    log = res.captured_logs["out.log"].decode(errors="replace")
                    final_text = ""
                else:
                    res.log_paths = {n: str(p) for n, p in paths.items() if p.is_file() and not p.is_symlink()}
                    stream, log = read_text(paths["out.json"]), read_text(paths["out.log"])
                    final_text = read_text(paths["out-last.txt"]).strip()
        except OSError as exc:
            res.duration_s = time.monotonic() - start
            res.error = f"launch or output capture failed: {exc}"
            return res
        stream_events = list(_events(stream))
        res.audit = audit_event_log(
            stream + "\n" + log,
            staged_ws=workspace_dir,
            repo_root=Path(__file__).resolve().parents[1],
            allowed_executables=(resolved_py,),
        )
        result: dict = {}
        last_message = ""
        for e in stream_events:
            if not isinstance(e, dict):
                continue
            if e.get("event") == "init" and isinstance(e.get("init"), dict):
                res.model_seen = e["init"].get("model") or res.model_seen
            if e.get("type") == "system" and isinstance(e.get("model"), str):
                res.model_seen = e["model"]
            if e.get("type") == "item.completed" and isinstance(e.get("item"), dict):
                item = e["item"]
                if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                    last_message = item["text"]
            if e.get("event") == "result" and isinstance(e.get("result"), dict):
                result = e["result"]
            elif e.get("type") in ("result", "turn.completed") or "total_cost_usd" in e:
                result = e
        res.model_seen = result.get("model") or res.model_seen or self.model
        res.raw_text = (
            final_text
            or next((s for k in ("response", "summary", "result") if isinstance(s := result.get(k), str) and s), "")
            or last_message.strip()
        )
        usage = result["usage"] if isinstance(result.get("usage"), dict) else {}
        res.cost_usd = result.get("total_cost_usd", usage.get("cost_usd"))
        res.tokens = usage.get("total_tokens")
        if type(res.tokens) is not int:
            res.tokens = None
        if (
            res.tokens is None
            and type(usage.get("input_tokens")) is int
            and type(usage.get("output_tokens", 0)) is int
        ):
            res.tokens = usage["input_tokens"] + usage.get("output_tokens", 0)
        if isinstance(self, ClaudeBackend) and ("input_tokens" in usage or self.max_turns is not None):
            counts = (usage.get("input_tokens"), usage.get("output_tokens"),
                      usage.get("cache_creation_input_tokens", 0), usage.get("cache_read_input_tokens", 0))
            res.tokens = sum(counts) if all(type(n) is int and n >= 0 for n in counts) else None
        res.turns = result.get("num_turns", usage.get("model_calls"))
        status = result.get("status")
        res.refused = bool(result.get("safety_stops")) or status == "refused"
        res.answer = read_object(workspace_dir / answer_filename)
        if res.answer is None:
            try:
                parsed_raw = finite_object(parse_strict_json(res.raw_text))
                if parsed_raw is not None and not is_template_echo(parsed_raw):
                    res.answer = parsed_raw
            except ValueError:
                pass
        if res.answer is None:
            # Advisory schema warnings must not discard an otherwise finite JSON answer.
            res.answer = extract_answer_from_final_response(
                res.raw_text, contract
            ) or extract_answer_from_final_response(res.raw_text, contract, strict=False)
        has_output = res.answer is not None or any(
            read_object(workspace_dir / n) is not None for n in ("adjudication_verdict.json", "critic_verdict.json")
        )
        denied = bool(result.get("denied_actions") or result.get("permission_denials")) and not has_output
        res.success = not (
            rc
            or res.timed_out
            or res.refused
            or denied
            or result.get("is_error")
            or status not in (None, "SUCCESS", "done")
        )
        if not res.success:
            extra = "headless tool permission denied" if denied else ""
            res.error = (
                "\n".join(filter(None, (extra, diagnostic.strip(), log.strip()[-1600:])))
                or f"launcher status {rc}: {status}"
            )
        if self.max_turns is not None:
            billed = result.get("modelUsage")
            models = set(billed) if isinstance(billed, dict) else set()
            for event in stream_events:
                if isinstance(event, dict) and event.get("type") == "assistant":
                    message = event.get("message")
                    if isinstance(message, dict) and isinstance(message.get("model"), str):
                        models.add(message["model"])
            res.models_reported = sorted(models)
            res.result_subtype = result.get("subtype")
            res.turns = result.get("num_turns")  # Includes the terminal turn on a forced cutoff.
            if type(res.turns) is not int:
                res.turns = None
            if type(res.cost_usd) not in (int, float) or not math.isfinite(res.cost_usd) or res.cost_usd < 0:
                res.cost_usd = None
            if result.get("type") != "result" or res.result_subtype != "success":
                res.error = res.result_subtype or res.error or "missing Claude result subtype"
            elif res.turns is None or not 1 <= res.turns <= self.max_turns:
                res.error = "missing or out-of-budget Claude num_turns"
            elif res.tokens is None or res.cost_usd is None:
                res.error = "missing or invalid Claude usage"
            if res.error:
                res.success, res.answer = False, None
        res.duration_s = time.monotonic() - start
        return res


class ClaudeBackend(_CLIBackend):
    command = "claude"
    tools = "Bash(python3 *),Bash(ls *),Bash(head *),Bash(wc *),Read,Write,Edit,Glob,Grep"

    def __init__(self, *, model: str | None = None, effort: str | None = None, name: str | None = None,
                 max_turns: int | None = None):
        if max_turns is not None and (type(max_turns) is not int or max_turns < 1):
            raise ValueError("max_turns must be a positive integer")
        self.max_turns = max_turns
        self.model = model
        self.effort = effort
        self.name = name or (f"claude:{model}" if model else "claude")

    def _build_args(self, ws: Path, tools: str | None, python_bin: str | None = None) -> list[str]:
        if tools is None:
            tools = self.tools
            if "Bash" not in {t.strip() for t in tools.split(",")}:
                python_tool = f"Bash({(python_bin or detect_scientific_python())} *)"
                if python_tool not in tools:
                    tools += "," + python_tool
        args = [self.command, "-p", "--output-format", "stream-json", "--verbose", "--allowedTools", tools]
        if self.max_turns is not None:
            args.extend(["--max-turns", str(self.max_turns), "--tools", "Bash,Read,Write,Edit,Glob,Grep",
                         "--strict-mcp-config", "--disable-slash-commands", "--safe-mode",
                         "--disallowedTools", "Agent,Task,Workflow"])
        if self.model:
            args.extend(["--model", self.model])
        if self.effort:
            args.extend(["--effort", self.effort])
        return args


class CodexBackend(_CLIBackend):
    command = "codex"

    def __init__(self, *, model: str | None = None, effort: str | None = None, name: str | None = None):
        self.model = model
        self.effort = effort
        self.name = name or (f"codex:{model}" if model else "codex")

    def _build_args(self, ws: Path, tools: str | None, python_bin: str | None = None) -> list[str]:
        args = [
            self.command,
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--sandbox",
            "workspace-write",
            "-C",
            str(ws),
            "-o",
            str(ws / "out-last.txt"),
        ]
        if self.model:
            args.extend(["-m", self.model])
        if self.effort:
            args.extend(["-c", f"model_reasoning_effort={self.effort}"])
        args.append("-")
        return args


class GeminiBackend(_CLIBackend):
    command = "gemini"

    def __init__(self, *, model: str | None = None, name: str | None = None):
        self.model = model
        self.name = name or (f"gemini:{model}" if model else "gemini")

    def _build_args(self, ws: Path, tools: str | None, python_bin: str | None = None) -> list[str]:
        args = [self.command, "-p", "", "--output-format", "stream-json", "--yolo"]
        if self.model:
            args.extend(["-m", self.model])
        return args


def make_backend(spec: str, **kwargs) -> AgentBackend:
    vendor, sep, model = spec.partition(":")
    if sep and not model.strip():
        raise ValueError(f"unknown backend: {spec}")
    classes = {
        "claude": ClaudeBackend,
        "codex": CodexBackend,
        "gemini": GeminiBackend,
    }
    if vendor not in classes:
        raise ValueError(f"unknown backend: {spec}")
    opts = dict(kwargs)
    if sep:
        opts.setdefault("model", model)
        opts.setdefault("name", spec)
    return classes[vendor](**opts)


def _draw_probe(path):
    from PIL import Image, ImageDraw

    rng = random.SystemRandom()
    colors = rng.sample(["red", "green", "blue", "yellow"], 2)
    shapes = rng.sample(["circle", "square", "triangle"], 2)
    code = f"{rng.randrange(10000):04}"
    im = Image.new("RGB", (480, 280), "white")
    draw = ImageDraw.Draw(im)
    for x, color, shape in zip([45, 285], colors, shapes):
        box = (x, 20, x + 150, 170)
        if shape == "triangle":
            draw.polygon([(x + 75, 20), (x, 170), (x + 150, 170)], fill=color)
        else:
            (draw.ellipse if shape == "circle" else draw.rectangle)(box, fill=color)
    glyphs = [
        "111101101101111",
        "010110010010111",
        "111001111100111",
        "111001111001111",
        "101101111001001",
        "111100111001111",
        "111100111101111",
        "111001001001001",
        "111101111101111",
        "111101111001111",
    ]
    for i, digit in enumerate(code):
        for j, bit in enumerate(glyphs[int(digit)]):
            if bit == "1":
                x, y = 120 + i * 66 + j % 3 * 12, 200 + j // 3 * 12
                draw.rectangle((x, y, x + 11, y + 11), fill="black")
    im.save(path)
    return {"left": f"{colors[0]} {shapes[0]}", "right": f"{colors[1]} {shapes[1]}", "code": code}


def verify_backend_vision(
    backend: AgentBackend,
    *,
    scratch_dir: Path | None = None,
    timeout_s: int = 180,
    repo_root: Path | None = None,
) -> dict:
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="txb_", dir=scratch_dir) as tmp:
        ws = Path(tmp)
        (ws / "data").mkdir()
        expected = _draw_probe(ws / "probe.png")
        prompt = (
            f"{GUARD}\nRead probe.png directly with your native image viewer, without code or OCR. "
            'Write eval_answer.json with left and right as lowercase "color shape" strings and code '
            "as the four-digit string (preserve leading zeroes)."
        )
        result = backend.run(
            prompt,
            ws,
            answer_filename="eval_answer.json",
            contract=TaskContract(),
            deadline_monotonic=start + timeout_s,
            extra_allowed_tools="Read,Write",
        )
        actual = result.answer if result.answer is not None else read_object(ws / "eval_answer.json")
        # Some custom backends expose their tool events in raw_text rather than a file.
        events = "\n".join(
            read_text(Path(p))
            for p in result.log_paths.values()
            if Path(p).resolve().is_relative_to(ws.resolve())
        )
        audit = audit_event_log(
            events + "\n" + result.raw_text,
            staged_ws=ws,
            repo_root=repo_root,
        )
        if result.audit.get("code_image_decoding_used") or audit["code_image_decoding_used"]:
            reason = "code image decoding detected"
        elif result.audit.get("tainted") or audit["tainted"]:
            reason = "tainted probe"
        elif not result.success or result.timed_out or actual != expected:
            reason = result.error or "incorrect or missing visual answer"
        elif not isinstance(backend, ClaudeBackend) and not (
            result.audit.get("image_event_seen") or audit["image_event_seen"]
        ):
            reason = "native image read not observed"
        else:
            reason = "matched shapes and code"
        return {
            "backend": backend.name,
            "model_seen": result.model_seen,
            "vision_verified": reason == "matched shapes and code",
            "expected": expected,
            "actual": actual,
            "reason": reason,
            "duration_s": time.monotonic() - start,
        }
