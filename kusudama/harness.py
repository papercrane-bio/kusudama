"""Run one task without exposing controller paths, grader data, or other solvers' drafts."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import threading

from .backends import (
    AgentBackend,
    BackendResult,
    _CLIBackend,
    audit_event_log,
    copy_data,
    data_intact,
    finite_object,
    make_backend,
    read_object,
    read_text,
    resolve_python_executable,
    run_process,
)
from .contract import (
    clear_answer_files,
    parse_task_contract,
    validate_answer,
    write_canonical_answer,
)
from .prompts import (
    FIELD_VERIFICATION,
    build_adjudicator_prompt,
    build_critic_prompt,
    build_repair_prompt,
    build_solver_prompt,
)
from .recon import hash_directory, inspect_workspace, scan_image_files


@dataclass
class HarnessConfig:
    mode: str = "single"
    primary_backend: str = "claude"
    secondary_backend: str = "codex"
    adjudicator_backend: str = "claude"
    enable_recon: bool = True
    enable_toolkit: bool = False
    enable_checklists: bool = False
    enable_contract_repair: bool = True
    enable_critic: bool = False
    total_timeout_s: int = 6000
    contract_reserve_s: int = 90
    benchmark_mode: bool = False
    vision_verified_backends: tuple[str, ...] = ()
    strict_vision_gate: bool = True
    min_step_s: float = 30
    python_bin: str | None = None
    enable_field_verification: bool = False
    max_turns: int | None = None


def answers_equivalent(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(answers_equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(answers_equivalent(x, y) for x, y in zip(a, b))
    if type(a) is float and type(b) is float:
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-4)
    if {type(a), type(b)} == {int, float}:
        return a == b
    return type(a) is type(b) and a == b


def _identical(a, b):
    # Python equality conflates false and 0, including inside containers. Compare JSON values
    # exactly when finding edits; tolerance applies only when matching replayed evidence.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def _field_replay_status(original, proposed, stdout):
    if not original.keys() <= proposed.keys():
        return "field_removed"
    changed = {k: v for k, v in proposed.items() if k not in original or not _identical(original[k], v)}
    if not changed:
        return "no_changes"

    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    try:
        evidence = finite_object(json.loads(stdout, object_pairs_hook=unique_keys))
        if evidence is None:
            return "invalid_object"
        if evidence.keys() != changed.keys():
            return "field_set_mismatch"
        return "values_match" if answers_equivalent(changed, evidence) else "value_mismatch"
    except (ValueError, RecursionError):
        return "invalid_object"


def _verify(ws, python, deadline, *, field_verification=False):
    script = ws / "verify_override.py"
    if not script.is_file() or script.is_symlink() or time.monotonic() >= deadline:
        return False, ""
    argv = [
        python,
        "-I",
        "-B",
        "-c",
        (
            "import os,resource,runpy,sys; sys.path.insert(0,os.getcwd()); resource.setrlimit(resource.RLIMIT_FSIZE,(65536,65536)); "
            'runpy.run_path(sys.argv[1],run_name="__main__")'
        ),
        str(script),
    ]
    # No inherited credentials, user site packages, or Python startup hooks.
    # Without Seatbelt the clean environment and hashes are integrity checks, not OS isolation.
    env = {"HOME": str(ws), "TMPDIR": str(ws), "PATH": os.defpath, "OPENBLAS_NUM_THREADS": "1"}
    sandbox = shutil.which("sandbox-exec")
    if sandbox:
        # Reads are limited to this workspace and runtime libraries. No network, child
        # processes, or writes outside scratch are needed to print computed evidence.
        home_resolved = Path.home().resolve()
        unsafe_roots = {
            Path("/"),
            Path("/private"),
            Path("/private/var"),
            Path("/private/var/tmp"),
            Path("/tmp"),
            Path("/private/tmp"),
            home_resolved,
            home_resolved / ".local",
        }
        py_paths: list[Path] = []
        literal_paths: list[Path] = []
        py_path = Path(python)
        venv_root = py_path.parent.resolve().parent
        base_root = py_path.resolve().parent.parent
        if (
            py_path.parent.name == "bin"
            and venv_root not in unsafe_roots
            and len(venv_root.parts) >= 3
            and ((venv_root / "pyvenv.cfg").is_file() or py_path.is_symlink())
        ):
            py_paths.append(venv_root)
        else:
            literal_paths.append(py_path.resolve())
        if (
            base_root not in unsafe_roots
            and len(base_root.parts) >= 3
            and (base_root / "lib").is_dir()
            and not base_root.is_relative_to(Path("/private/tmp"))
            and not base_root.is_relative_to(Path("/private/var/tmp"))
        ):
            py_paths.append(base_root)
        else:
            literal_paths.append(py_path.resolve())
        roots = [
            ws.resolve(),
            *py_paths,
            *(
                [os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)]
                if python == sys.executable
                else []
            ),
            "/System",
            "/usr/lib",
            "/usr/share",
            "/private/var/db/timezone",
            "/Library/Apple",
            "/dev",
        ]
        reads = " ".join(f"(subpath {json.dumps(str(p))})" for p in roots)
        if literal_paths:
            reads += " " + " ".join(f"(literal {json.dumps(str(p))})" for p in dict.fromkeys(literal_paths))
        profile = (
            f"(version 1)(allow default)(deny network*)(deny process-fork)(deny file-write*)"
            f"(allow file-write* (subpath {json.dumps(str(ws.resolve()))}))"
            f"(deny file-write* (subpath {json.dumps(str((ws / 'data').resolve()))}))"
            f'(deny file-read-data)(allow file-read-data (literal "/") {reads})'
        )
        argv = [sandbox, "-p", profile, *argv]
    rc, stdout, timeout = run_process(
        argv, cwd=ws, env=env, timeout=min(60, deadline - time.monotonic()), stdout_only=True,
        complete_stdout_limit=64 * 1024 if field_verification else None,
    )
    return rc == 0 and not timeout and bool(stdout.strip()), stdout


def _notes(result):
    # Do not pass event streams, workspace paths, or provider labels as evidence.
    text = result.raw_text.strip()[:1200]
    if text.startswith(("{", "[")):
        return ""
    return re.sub(
        r"\b(?:gemini|gpt|claude|codex|opus|sonnet|haiku|o1|o3|o4|openai|anthropic|google)"
        r"(?:-[\w.]+)*\b|(?<![\w.])/[^\s/]*/\S+",
        "[redacted]",
        text,
        flags=re.IGNORECASE,
    )


class KusudamaHarness:
    def __init__(
        self,
        config: HarnessConfig,
        *,
        backends: dict[str, AgentBackend] | None = None,
        repo_root: Path | None = None,
    ):
        self.config = config
        self.backends = dict(backends or {})
        self.repo_root = repo_root or Path(__file__).resolve().parents[1]
        if config.mode not in ("single", "panel"):
            raise ValueError("mode must be single or panel")
        if min(config.total_timeout_s, config.contract_reserve_s, config.min_step_s) < 0:
            raise ValueError("time budgets must be nonnegative")
        if config.total_timeout_s <= config.contract_reserve_s:
            raise ValueError("total_timeout_s must exceed contract_reserve_s")

    def run(
        self,
        task_prompt: str,
        data_dir: Path,
        *,
        answer_dir: Path | None = None,
        run_log_dir: Path | None = None,
        eval_id_for_leak_check: str | None = None,
    ) -> dict:
        start = time.monotonic()
        data_dir = Path(data_dir)
        cfg = self.config
        capped = cfg.max_turns is not None
        backends = self.backends.copy()
        if capped:
            if cfg.mode != "single" or cfg.enable_critic:
                raise ValueError("max_turns requires single mode without a critic")
            if cfg.primary_backend.partition(":")[0] != "claude" or cfg.primary_backend in backends:
                raise ValueError("max_turns requires the native Claude backend")
            backends[cfg.primary_backend] = make_backend(cfg.primary_backend, max_turns=cfg.max_turns)
        limit = start + cfg.total_timeout_s - cfg.contract_reserve_s
        if run_log_dir is not None and (
            run_log_dir.resolve().is_relative_to(data_dir.resolve())
            or answer_dir
            and run_log_dir.resolve().is_relative_to(answer_dir.resolve())
        ):
            raise ValueError("logs must be outside the answer and data directories")
        images = scan_image_files(data_dir)
        filename = "analysis_output.json" if cfg.benchmark_mode else "eval_answer.json"
        python = resolve_python_executable(cfg.python_bin)
        shared = {"answer_filename": filename, "python_bin": python}
        contract = parse_task_contract(task_prompt)
        meta = {
            "mode": cfg.mode,
            "prompt_version": "v3",
            "requested_panel": cfg.mode == "panel",
            "draft_answer": None,
            "secondary_answer": None,
            "revised": False,
            "resolution": "no_answer",
            "data_integrity_ok": True,
            "tainted": False,
            "taint_reasons": [],
            "toolkit_used": False,
            "timed_out": False,
            "any_call_timed_out": False,
            "error": None,
            "calls": [],
        }
        if cfg.enable_field_verification:
            meta.update(enable_field_verification=True, field_replay_status="not_replayed")
        if capped:
            meta["max_turns"] = cfg.max_turns
        final = None
        lock = threading.Lock()

        eval_id = eval_id_for_leak_check or ""
        token = re.compile(rf"(?<![A-Za-z0-9]){re.escape(eval_id)}(?![A-Za-z0-9])")

        def leak(text, *, path=False):
            return bool(eval_id and (path or len(eval_id) >= 6) and token.search(text))

        with ExitStack() as stack:

            def stage():
                ws = Path(
                    stack.enter_context(
                        tempfile.TemporaryDirectory(prefix="txb_", ignore_cleanup_errors=True)
                    )
                ).resolve()
                if (
                    ws.is_relative_to(data_dir.resolve())
                    or answer_dir
                    and ws.is_relative_to(answer_dir.resolve())
                ):
                    raise ValueError("TMPDIR must be outside the evaluation workspace")
                copy_data(data_dir, ws / "data")
                if cfg.enable_toolkit:
                    shutil.copyfile(Path(__file__).with_name("toolkit.py"), ws / "pharma_toolkit.py")
                return ws

            first = stage()
            report = inspect_workspace(first / "data") if cfg.enable_recon else {}
            blocked = (
                leak(str(first), path=True)
                or leak(json.dumps(report, ensure_ascii=False))
                or any(leak(str(p.relative_to(first)), path=True) for p in first.rglob("*"))
                or leak(task_prompt)
            )
            if blocked:
                meta.update(tainted=True, error="eval identifier in solver-visible inputs")
                meta["taint_reasons"].append(meta["error"])
            solver = build_solver_prompt(
                task_prompt,
                report,
                contract,
                **shared,
                enable_checklists=cfg.enable_checklists,
                enable_toolkit=cfg.enable_toolkit,
                max_turns=cfg.max_turns,
                benchmark_mode=cfg.benchmark_mode,
            )

            primary_solver = solver + "\n\n" + FIELD_VERIFICATION if cfg.enable_field_verification else solver

            def replay_verified(ws, original, proposed):
                before = hash_directory(ws / "data")
                meta["verification_sandbox"] = (
                    "sandbox-exec" if shutil.which("sandbox-exec") else "clean_env_hash_check"
                )
                ok, stdout = _verify(ws, python, limit, field_verification=cfg.enable_field_verification)
                meta["verification_output"] = stdout.strip()[:2000]
                meta["data_integrity_ok"] &= data_intact(ws / "data", before)
                ok = ok and meta["data_integrity_ok"]
                if cfg.enable_field_verification:
                    status = _field_replay_status(original, proposed, stdout) if ok else "replay_failed"
                    meta["field_replay_status"] = status
                    return status == "values_match"
                return ok

            def call(role, name, prompt, ws, end=limit):
                if leak(str(ws), path=True) or leak(prompt):
                    with lock:
                        meta.update(tainted=True, error="eval identifier in solver-visible inputs")
                    return BackendResult(name, error=meta["error"])
                pre = hash_directory(ws / "data")
                if end - time.monotonic() < cfg.min_step_s or time.monotonic() >= end:
                    with lock:
                        meta.setdefault("skipped", []).append(role)
                        if role in ("primary", "secondary"):
                            meta["any_call_timed_out"] = True
                    return BackendResult(name, timed_out=True, error="insufficient time")
                with lock:
                    if name not in backends:
                        backends[name] = make_backend(name)
                    backend = backends[name]
                log_fd = None
                try:
                    if capped and run_log_dir is not None:
                        # Pin the export directory before launching; never follow a replaced path.
                        target = run_log_dir / role
                        if run_log_dir.is_symlink() or target.resolve().is_relative_to(ws):
                            raise ValueError("invalid capture directory")
                        target.mkdir(parents=True, exist_ok=True)
                        log_fd = os.open(target, os.O_DIRECTORY | os.O_NOFOLLOW)
                        stack.callback(os.close, log_fd)
                    if isinstance(backend, _CLIBackend):
                        res = backend.run(
                            prompt,
                            ws,
                            answer_filename=filename,
                            contract=contract,
                            deadline_monotonic=end,
                            python_bin=python,
                        )
                    else:
                        res = backend.run(
                            prompt, ws, answer_filename=filename, contract=contract, deadline_monotonic=end
                        )
                except Exception as exc:  # noqa: BLE001 - Keep a prior answer if a model hook fails.
                    res = BackendResult(name, error=str(exc))
                if capped and cfg.benchmark_mode and res.success and read_object(ws / filename) is None:
                    res.success, res.error = False, f"missing or invalid {filename}"
                if time.monotonic() > end:
                    res.timed_out = True
                try:
                    audit = res.audit
                    logs = []
                    if capped:
                        for name, raw in res.captured_logs.items():
                            logs.append(raw.decode(errors="replace"))
                            if log_fd is not None:
                                fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=log_fd)
                                with os.fdopen(fd, "wb") as output:
                                    output.write(raw)
                    else:
                        for path in res.log_paths.values():
                            p = Path(path)
                            if p.resolve().is_relative_to(ws) and p.is_file() and not p.is_symlink():
                                if p.suffix in (".json", ".log"):
                                    logs.append(read_text(p))
                                if run_log_dir:
                                    target = run_log_dir / role
                                    target.mkdir(parents=True, exist_ok=True)
                                    shutil.copyfile(p, target / p.name)
                    observed = audit_event_log(
                        "\n".join([res.raw_text, *logs]),
                        staged_ws=ws,
                        repo_root=self.repo_root,
                        allowed_executables=(python,),
                    )
                    clean = data_intact(ws / "data", pre) and audit.get("data_integrity_ok", True)
                    with lock:
                        for key in ("tainted", "toolkit_used"):
                            meta[key] |= bool(audit.get(key) or observed[key])
                        meta["taint_reasons"].extend(audit.get("taint_reasons", []) + observed["taint_reasons"])
                        meta["data_integrity_ok"] &= clean
                    res.audit["integrity_ok"] = clean and not (observed["tainted"] or audit.get("tainted"))
                    res.audit["clean"] = res.success and not res.timed_out and res.audit["integrity_ok"]
                    res.audit["audit_available"] = observed["audit_available"] or audit.get(
                        "audit_available", False
                    )
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    if capped:
                        res.success, res.error = False, res.error or f"incomplete post-call audit: {exc}"
                    with lock:
                        meta.update(tainted=True, data_integrity_ok=False)
                        meta["taint_reasons"].append(f"incomplete post-call audit: {type(exc).__name__}")
                    res.audit = {"clean": False, "integrity_ok": False, "audit_available": False}
                res.answer = finite_object(res.answer)
                if capped and not res.audit["clean"]:
                    res.answer = None
                elif res.answer is None:
                    res.answer = read_object(ws / filename)
                with lock:
                    meta["any_call_timed_out"] |= res.timed_out
                    meta["calls"].append(
                        dict(
                            role=role,
                            audit_available=res.audit["audit_available"],
                            clean=res.audit["clean"],
                            **({
                                "result_subtype": res.result_subtype,
                                "models_reported": res.models_reported,
                                "turn_limit_exceeded": res.turns > cfg.max_turns if res.turns is not None else None,
                            } if capped else {}),
                            **{
                                k: getattr(res, k)
                                for k in (
                                    "backend_name",
                                    "model_requested",
                                    "model_seen",
                                    "effort",
                                    "success",
                                    "timed_out",
                                    "cost_usd",
                                    "duration_s",
                                    "turns",
                                    "tokens",
                                    "refused",
                                    "error",
                                )
                            },
                        )
                    )
                return res

            def family(spec):
                return spec.split(":", 1)[0]

            names = [cfg.primary_backend]
            if cfg.mode == "panel":
                names = list(dict.fromkeys([*names, cfg.secondary_backend]))
            distinct_before = len({family(n) for n in names})
            if images:
                verified = cfg.vision_verified_backends
                if any(n not in verified for n in names):
                    meta["vision_gate_warning"] = "unverified backend requested for image-bearing task"
                if capped or cfg.strict_vision_gate or cfg.mode == "panel":
                    names = [n for n in names if n in verified]
            seen_families = set()
            deduped = []
            for n in names:
                fam = family(n)
                if fam not in seen_families:
                    seen_families.add(fam)
                    deduped.append(n)
            names = deduped
            if images:
                if (
                    cfg.mode == "panel"
                    and distinct_before == 2
                    and len(names) == 1
                    and cfg.adjudicator_backend in verified
                    and family(cfg.adjudicator_backend) != family(names[0])
                    and (limit - time.monotonic()) >= 900
                ):
                    names.append(cfg.adjudicator_backend)
                    meta["panel_secondary_promoted"] = cfg.adjudicator_backend
                if cfg.mode == "panel" and len(names) == 1:
                    meta["panel_degraded_reason"] = "single_vision_verified_backend"
                if not names and not blocked:
                    meta["error"] = (
                        "primary backend is not vision-verified"
                        if cfg.mode == "single"
                        else "no vision-verified backend"
                    )
            if names and not blocked:
                primary = names[0]
                panel = len(names) == 2
                if panel:
                    slice_end = min(limit, time.monotonic() + max(0, limit - time.monotonic()) * 0.65)
                    second_ws = stage()
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        f1 = pool.submit(call, "primary", primary, primary_solver, first, slice_end)
                        f2 = pool.submit(call, "secondary", names[1], solver, second_ws, slice_end)
                        r1 = f1.result()
                        r2 = f2.result()
                else:
                    r1 = call("primary", primary, primary_solver, first, limit)
                    r2 = None
                final = meta["draft_answer"] = r1.answer
                winner_res = r1
                meta["resolution"] = "primary" if final is not None else "no_answer"
                if panel and r2 is not None:
                    meta["secondary_answer"] = r2.answer
                    if (final is None) != (r2.answer is None):
                        if final is None:
                            final, primary, winner_res = r2.answer, names[1], r2
                        meta["resolution"] = "single_valid"
                    elif final is not None and not r1.audit.get("clean") and r2.audit.get("clean"):
                        final, primary, winner_res, meta["resolution"] = r2.answer, names[1], r2, "single_clean"
                    elif final is not None and r1.audit.get("clean") and not r2.audit.get("clean"):
                        meta["resolution"] = "single_clean"
                    elif final is not None and answers_equivalent(final, r2.answer):
                        meta["resolution"] = "agreement"
                    elif final is not None:
                        ws = stage()
                        prompt = build_adjudicator_prompt(
                            task_prompt,
                            report,
                            {"answer": final, "notes": _notes(r1)},
                            {"answer": r2.answer, "notes": _notes(r2)},
                            **shared,
                            enable_checklists=cfg.enable_checklists,
                            enable_field_verification=cfg.enable_field_verification,
                        )
                        judge = cfg.adjudicator_backend
                        if (images and judge not in cfg.vision_verified_backends) or family(judge) == family(
                            names[1]
                        ):
                            judge = primary
                        decision = call("adjudicator", judge, prompt, ws)
                        verdict = read_object(ws / "adjudication_verdict.json") or {}
                        chosen, proposed = verdict.get("chosen"), finite_object(verdict.get("answer"))
                        meta["resolution"] = "retain_primary"
                        if (
                            decision.audit.get("clean")
                            and not meta["tainted"]
                            and meta["data_integrity_ok"]
                            and verdict.get("conclusive") is True
                            and proposed is not None
                            and (
                                chosen == "synthesized"
                                and proposed.keys() >= final.keys()
                                and len(validate_answer(proposed, contract))
                                <= len(validate_answer(final, contract))
                                or chosen == "candidate_2"
                                and answers_equivalent(proposed, r2.answer)
                            )
                        ) and replay_verified(ws, final, proposed):
                            final, winner_res, meta["resolution"] = proposed, decision, chosen
                warnings = validate_answer(final, contract)
                if not capped and cfg.enable_contract_repair and warnings and time.monotonic() + cfg.min_step_s < limit:
                    prompt = build_repair_prompt(task_prompt, final, warnings, **shared)
                    repair = call("repair", primary, prompt, stage())
                    revised = repair.answer
                    warned = {k for k in contract.fields if any(w.startswith(f"{k}:") for w in warnings)}
                    for a, b in contract.disjoint_pairs:
                        if f"{a} and {b} must be disjoint" in warnings:
                            warned.update((a, b))
                    if any(
                        w.startswith(f"{contract.list_field} and {contract.count_field}:") for w in warnings
                    ):
                        warned.update((contract.list_field, contract.count_field))
                    if (
                        revised is not None
                        and repair.audit.get("integrity_ok")
                        and (
                            final is None
                            or repair.audit.get("clean")
                            and len(validate_answer(revised, contract)) < len(warnings)
                            and all(
                                k in revised and answers_equivalent(revised[k], v)
                                for k, v in final.items()
                                if k not in warned
                            )
                        )
                    ):
                        final, winner_res, meta["resolution"] = revised, repair, "repair"
                if (
                    cfg.enable_critic
                    and not panel
                    and final is not None
                    and time.monotonic() + cfg.min_step_s < limit
                ):
                    ws = stage()
                    critic = cfg.secondary_backend
                    if images and critic not in cfg.vision_verified_backends:
                        critic = primary
                    prompt = build_critic_prompt(
                        task_prompt,
                        report,
                        final,
                        _notes(r1),
                        **shared,
                        enable_checklists=cfg.enable_checklists,
                        enable_field_verification=cfg.enable_field_verification,
                    )
                    decision = call("critic", critic, prompt, ws)
                    verdict = read_object(ws / "critic_verdict.json") or {}
                    proposed = finite_object(verdict.get("answer"))
                    if (
                        decision.audit.get("clean")
                        and not meta["tainted"]
                        and meta["data_integrity_ok"]
                        and verdict.get("action") == "override"
                        and proposed is not None
                        and proposed.keys() >= final.keys()
                        and len(validate_answer(proposed, contract)) <= len(validate_answer(final, contract))
                    ) and replay_verified(ws, final, proposed):
                        final, winner_res, meta["resolution"] = proposed, decision, "critic_override"
                meta["timed_out"] = bool(
                    winner_res.timed_out or (final is None and meta["any_call_timed_out"])
                )
                if meta["error"] is None and (not winner_res.success or final is None):
                    meta["error"] = winner_res.error or (
                        "no answer" if final is None else "backend did not finish"
                    )

        if answer_dir is not None:
            answer_dir.mkdir(parents=True, exist_ok=True)
            if final is None:
                clear_answer_files(answer_dir)
            else:
                write_canonical_answer(answer_dir, final, benchmark_mode=cfg.benchmark_mode)
        costs = [c["cost_usd"] for c in meta["calls"]]
        meta.update(
            multi_model=(len({family(c["backend_name"]) for c in meta["calls"] if c.get("backend_name")}) > 1
                         or any(len(c.get("models_reported", ())) > 1 for c in meta["calls"])),
            final_answer=final,
            revised=(
                not _identical(meta["draft_answer"], final) if cfg.enable_field_verification
                else meta["draft_answer"] != final
            ),
            contract_violations=validate_answer(final, contract),
            duration_s=time.monotonic() - start,
            cost_usd=sum(costs) if all(c is not None for c in costs) else None,
        )
        return {"answer": final, "metadata": meta}


def run_task(
    task_prompt: str,
    work_dir: Path,
    *,
    config: HarnessConfig | None = None,
    backends: dict[str, AgentBackend] | None = None,
) -> dict:
    work_dir = Path(work_dir)
    agent_dir = work_dir / "agent_workspace"
    result = KusudamaHarness(config or HarnessConfig(), backends=backends).run(
        task_prompt, agent_dir / "data", answer_dir=agent_dir, eval_id_for_leak_check=work_dir.name
    )
    meta = result["metadata"]
    if meta["tainted"] or not meta["data_integrity_ok"]:
        clear_answer_files(agent_dir)
        meta["suppressed_answer"] = result["answer"]
        result["answer"] = None
    return result
