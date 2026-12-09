"""Orizuru by Papercrane. Run isolated tasks and compare harness configurations."""

from __future__ import annotations

import argparse
import json
import math
import signal
import statistics
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .backends import make_backend, request_process_shutdown, resolve_python_executable, shutdown_exit_code, verify_backend_vision
from .graders import grade_answer, grade_eval, validate_eval_spec
from .harness import HarnessConfig, TxBenchHarness


def is_passing_run(answer, grade_passed: bool, meta: dict) -> bool:
    """Shared pass predicate enforcing strict timeout, taint, error, and integrity gates."""
    return (
        grade_passed is True
        and answer is not None
        and not any(meta.get(k) for k in ("tainted", "timed_out", "error"))
        and meta.get("data_integrity_ok") is not False
    )


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _load_task(path, data_dir=None, root=None):
    spec = json.loads(path.read_text())
    if data_dir is None:
        rel = Path(spec.get("data_dir", "data"))
        candidates = [path.parent / rel]
        if root:
            candidates.append(root / rel)
        elif path.parent.parent.name == "controller_evals":
            candidates.append(path.parents[2] / rel)
        data_dir = next((p for p in candidates if p.is_dir()), candidates[0])
    if not data_dir.is_dir():
        raise ValueError(f"data directory not found: {data_dir}")
    return spec, data_dir


def _arm_specs(tokens):
    """Presets optionally qualified with :backend, or one JSON mapping of name to config."""
    presets = {
        "baseline": {"enable_recon": False, "enable_contract_repair": False},
        "recon": {},
        "toolkit": {"enable_toolkit": True},
        "checklists": {"enable_checklists": True},
        "full": {"enable_toolkit": True, "enable_checklists": True},
        "verified": {"enable_toolkit": True, "enable_checklists": True, "enable_field_verification": True},
        "critic": {"enable_toolkit": True, "enable_checklists": True, "enable_critic": True},
        "panel": {"enable_toolkit": True, "enable_checklists": True, "mode": "panel"},
    }
    if len(tokens) == 1 and tokens[0].lstrip().startswith("{"):
        return json.loads(tokens[0])
    if len(tokens) == 1 and Path(tokens[0]).is_file():
        return json.loads(Path(tokens[0]).read_text())
    arms = {}
    for token in tokens:
        for label in token.split(","):
            name, _, backend = label.partition(":")
            if name not in presets or label in arms:
                raise ValueError(f"unknown or duplicate arm: {label}")
            arms[label] = {**presets[name], **({"primary_backend": backend} if backend else {})}
    return arms


def _summaries(records, arms):
    from scipy.stats import t

    reports = {}
    baseline = None
    for arm in arms:
        rows = [r for r in records if r["arm"] == arm]
        by_task = {}
        pairs = {}
        for r in rows:
            by_task.setdefault(r["task_id"], []).append(r["score"])
            pairs[r["task_id"], r["repeat"]] = r["score"]
        rates = [statistics.mean(v) for v in by_task.values()]
        mean = statistics.mean(rates)
        ci = None  # One task supplies no estimate of between-task variation.
        if len(rates) > 1:
            margin = float(t.ppf(0.975, len(rates) - 1)) * statistics.stdev(rates) / math.sqrt(len(rates))
            ci = [mean - margin, mean + margin]
        if baseline is None:
            baseline = pairs
        w2r = sum(score > baseline[key] for key, score in pairs.items())
        r2w = sum(score < baseline[key] for key, score in pairs.items())
        # Repeats of one task are not independent trials. Test the direction of
        # each task's mean paired change, excluding ties, even with >1 repeat.
        deltas = [
            statistics.mean(v) - statistics.mean(baseline[k] for k in baseline if k[0] == task)
            for task, v in by_task.items()
        ]
        wins, losses = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
        n = wins + losses
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
        costs = [r["cost_usd"] for r in rows]
        reports[arm] = {
            "backends_used": sorted({n for r in rows for n in r.get("backends_used", [])}),
            "audit_incomplete_runs": sum(r.get("audit_incomplete", False) for r in rows),
            "task_pass_rate": mean,
            "task_pass_rates": {k: statistics.mean(v) for k, v in by_task.items()},
            "ci95": ci,
            "paired_delta": statistics.mean(deltas),
            "w2r": w2r,
            "r2w": r2w,
            "sign_test_p": p,
            "sign_test_tasks": n,
            "toolkit_call_rate": statistics.mean(r["toolkit_used"] for r in rows),
            "timeout_count": sum(r["timed_out"] for r in rows),
            "mean_latency_s": statistics.mean(r["duration_s"] for r in rows),
            "total_cost_usd": sum(costs) if all(c is not None for c in costs) else None,
        }
    return reports


def ablate(manifest, arms, out_dir, *, timeout, repeats, vision=None, python_bin=None):
    tasks = json.loads(manifest.read_text())
    entries = tasks.get("tasks") if isinstance(tasks, dict) else tasks
    if not entries or not arms or repeats < 1:
        raise ValueError("at least one task, one arm, and one repeat required")
    # Preflight every path before writing any report or paying for a solver call.
    task_inputs = {}
    for entry in entries:
        entry = {"eval_path": entry} if isinstance(entry, str) else entry
        path = manifest.parent / entry["eval_path"]
        spec, data = _load_task(
            path, manifest.parent / entry["data_dir"] if "data_dir" in entry else None, manifest.parent
        )
        if out_dir.resolve().is_relative_to(data.resolve()):
            raise ValueError("ablation outputs must be outside solver inputs")
        task_id = spec.get("id", entry.get("id", path.parent.name))
        if task_id in task_inputs:
            raise ValueError(f"duplicate task id: {task_id}")
        validate_eval_spec(spec)
        task_inputs[task_id] = (spec, data)
    from scipy.stats import t  # noqa: F401  Check the reporting dependency before any paid calls.

    configs = {
        arm: HarnessConfig(
            **{
                "total_timeout_s": timeout,
                "contract_reserve_s": min(
                    HarnessConfig.contract_reserve_s, opts.get("total_timeout_s", timeout) // 10
                ),
                **({"python_bin": python_bin} if python_bin else {}),
                **opts,
            }
        )
        for arm, opts in arms.items()
    }
    for cfg in configs.values():
        if cfg.python_bin is not None:
            cfg.python_bin = resolve_python_executable(cfg.python_bin)
    records = []
    for arm, cfg in configs.items():
        if vision is not None:
            cfg.vision_verified_backends = vision
        saved_config = asdict(cfg)
        if cfg.max_turns is None:
            del saved_config["max_turns"]
        if not cfg.enable_field_verification:
            del saved_config["enable_field_verification"]  # Preserve legacy arm configurations.
        for task_id, (spec, data) in task_inputs.items():
            for i in range(repeats):
                run_id = uuid.uuid4().hex
                dest = out_dir / "runs" / run_id
                dest.mkdir(parents=True)
                start = time.monotonic()
                try:
                    result = TxBenchHarness(cfg).run(
                        spec["task"], data, run_log_dir=dest / "logs", eval_id_for_leak_check=task_id
                    )
                except Exception as exc:  # noqa: BLE001 - Record hook failures at the trial boundary.
                    result = {"answer": None, "metadata": {"error": f"{type(exc).__name__}: {exc}"}}
                meta = result["metadata"]
                grade = grade_eval(result["answer"], spec, grader_fn=grade_answer)
                passed = is_passing_run(result["answer"], grade.passed, meta)
                row = {
                    "arm": arm,
                    "task_id": task_id,
                    "repeat": i,
                    "run_id": run_id,
                    "score": float(passed),
                    "toolkit_used": bool(meta.get("toolkit_used")),
                    "timed_out": bool(meta.get("timed_out")),
                    "duration_s": meta.get("duration_s", time.monotonic() - start),
                    "cost_usd": meta.get("cost_usd"),
                }
                calls = meta.get("calls", [])
                row["backends_used"] = sorted({c["backend_name"] for c in calls})
                row["audit_incomplete"] = any(not c["audit_available"] for c in calls)
                records.append(row)
                _write(dest / "result.json", {**row, **result, "config": saved_config, "grade": asdict(grade)})
    stats = _summaries(records, arms)
    report = {"baseline": next(iter(arms)), "arms": stats, "runs": records}
    _write(out_dir / "ablation_report.json", report)
    lines = [
        f"# Ablation results (baseline: {report['baseline']})",
        "",
        "| Arm | Task pass rate | Student-t 95% CI | Paired delta | W2R | R2W | Sign-test p | Toolkit rate | Timeouts | Mean seconds | Total USD | Backends used | Runs without full audit |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for name, s in stats.items():
        ci = ", ".join(f"{v:.3f}" for v in s["ci95"]) if s["ci95"] else "n/a"
        lines.append(
            f"| {name} | {s['task_pass_rate']:.3f} | {ci} | {s['paired_delta']:.3f} | {s['w2r']} | "
            f"{s['r2w']} | {s['sign_test_p']:.4g} | {s['toolkit_call_rate']:.3f} | {s['timeout_count']} | "
            f"{s['mean_latency_s']:.2f} | {s['total_cost_usd'] if s['total_cost_usd'] is not None else 'unknown'} | "
            f"{', '.join(s['backends_used'])} | {s['audit_incomplete_runs']} |"
        )
    lines.extend(
        ["", "W2R and R2W count paired runs. The interval and sign test use tasks as the independent units."]
    )
    (out_dir / "ablation_report.md").write_text("\n".join(lines) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m txbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="solve one eval using staged data")
    src = run.add_mutually_exclusive_group(required=True)
    src.add_argument("--eval", type=Path)
    src.add_argument("--prompt", type=str)
    src.add_argument("--prompt-file", type=Path)
    run.add_argument("--data-dir", type=Path)
    run.add_argument("--eval-id", type=str)
    run.add_argument("--mode", choices=("single", "panel"), default="single")
    run.add_argument("--backend", default=HarnessConfig.primary_backend)
    run.add_argument("--max-turns", type=int, help="whole-task turn budget for one native Claude session")
    run.add_argument("--secondary-backend", default=HarnessConfig.secondary_backend)
    run.add_argument("--adjudicator-backend", default=HarnessConfig.adjudicator_backend)
    run.add_argument("--no-strict-vision-gate", action="store_true")
    for flag in ("toolkit", "checklists", "critic", "field-verification"):
        run.add_argument("--" + flag, action="store_true")
    probe = sub.add_parser("verify-vision", help="test native image reading")
    probe.add_argument("--backends", nargs="+", default=["claude", "codex"])
    abl = sub.add_parser("ablate", help="compare arms on a paired task manifest")
    abl.add_argument("--manifest", type=Path, required=True)
    abl.add_argument(
        "--arms",
        nargs="+",
        required=True,
        help="presets[:backend] or JSON mapping/file; first arm is baseline",
    )
    abl.add_argument("--out-dir", required=True, type=Path)
    abl.add_argument("--repeats", type=int, default=1)
    for p in (run, abl):
        p.add_argument("--vision-report", type=Path, help="use verified backends from verify-vision output")
        p.add_argument("--python", type=str, dest="python_bin", help="override scientific Python executable")
    for p in (run, probe):
        p.add_argument("--out", type=Path)
    for p in (run, abl, probe):
        p.add_argument("--timeout", type=int, default=180 if p is probe else 600)

    mcp_p = sub.add_parser("mcp", help="run read-only stdio MCP server")
    mcp_p.add_argument("--allow-root", type=Path, action="append", default=[], dest="allow_roots")

    inst = sub.add_parser("install-plugin", help="emit portable plugin and MCP config files")
    inst.add_argument("--target", choices=("claude", "codex", "mcp-json"), required=True)
    inst.add_argument("--dir", type=Path, dest="dest_dir")
    inst.add_argument("--python", type=str, dest="python_bin")
    inst.add_argument("--dry-run", "--print", action="store_true", dest="dry_run")

    tui_p = sub.add_parser("tui", help="launch the txbench terminal workstation")
    tui_p.add_argument("--manifest", type=Path)
    tui_p.add_argument("--eval", type=Path)
    tui_p.add_argument("--data-dir", type=Path)
    tui_p.add_argument("--results-dir", type=Path)
    tui_p.add_argument("--theme", choices=("night", "paper"), default="night")

    args = parser.parse_args(argv)
    if args.command == "mcp":
        from .mcp_server import serve_stdio

        roots = tuple(p.expanduser().resolve() for p in args.allow_roots)
        return serve_stdio(allowed_roots=roots)
    if args.command == "install-plugin":
        from .plugin import install_plugin

        report = install_plugin(
            args.target,
            dest_dir=args.dest_dir,
            python_bin=args.python_bin,
            dry_run=args.dry_run,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    if args.command == "tui":
        try:
            from .tui import run_tui
        except ModuleNotFoundError as exc:
            raise SystemExit(
                f"TxBench TUI requires textual ({exc}). Run with a Python environment that has textual installed."
            ) from exc
        return run_tui(
            manifest=args.manifest,
            eval_path=args.eval,
            data_dir=args.data_dir,
            results_dir=args.results_dir,
            theme=args.theme,
        )

    if args.timeout <= 0:
        raise ValueError("--timeout must be a positive number of seconds")

    prev_sigterm = None
    prev_sigint = None
    try:
        prev_sigterm = signal.signal(signal.SIGTERM, lambda *_: request_process_shutdown(143))
        prev_sigint = signal.signal(signal.SIGINT, lambda *_: request_process_shutdown(130))
    except ValueError:
        prev_sigterm = prev_sigint = None

    try:
        vision = None
        if getattr(args, "vision_report", None):
            vision = tuple(
                r["backend"] for r in json.loads(args.vision_report.read_text()) if r["vision_verified"] is True
            )
        if args.command == "ablate":
            ablate(
                args.manifest,
                _arm_specs(args.arms),
                args.out_dir,
                timeout=args.timeout,
                repeats=args.repeats,
                vision=vision,
                python_bin=args.python_bin,
            )
            if (code := shutdown_exit_code()) is not None:
                raise SystemExit(code)
            return 0
        if args.command == "verify-vision":
            report = [verify_backend_vision(make_backend(name), timeout_s=args.timeout) for name in args.backends]
        else:
            if args.eval is not None:
                spec, data = _load_task(args.eval.expanduser(), args.data_dir.expanduser() if args.data_dir else None)
            else:
                data_dir = args.data_dir.expanduser() if args.data_dir else None
                if data_dir is None or not data_dir.is_dir():
                    raise ValueError("--data-dir must point to an existing directory when using --prompt or --prompt-file")
                if args.prompt is not None:
                    task_text = args.prompt
                else:
                    pf = args.prompt_file.expanduser()
                    if not pf.is_file():
                        raise ValueError(f"prompt file not found: {pf}")
                    task_text = pf.read_text(encoding="utf-8")
                if not task_text.strip():
                    raise ValueError("task prompt must not be empty")
                spec, data = {"task": task_text, "id": args.eval_id}, data_dir
            cfg = HarnessConfig(
                mode=args.mode,
                primary_backend=args.backend,
                max_turns=args.max_turns,
                secondary_backend=args.secondary_backend,
                adjudicator_backend=args.adjudicator_backend,
                enable_toolkit=args.toolkit,
                enable_checklists=args.checklists,
                enable_critic=args.critic,
                enable_field_verification=args.field_verification,
                strict_vision_gate=not args.no_strict_vision_gate,
                total_timeout_s=args.timeout,
                contract_reserve_s=min(HarnessConfig.contract_reserve_s, args.timeout // 10),
                python_bin=args.python_bin,
            )
            if vision is not None:
                cfg.vision_verified_backends = vision
            eval_id = args.eval_id or spec.get("id")
            report = TxBenchHarness(cfg).run(spec["task"], data, eval_id_for_leak_check=eval_id)
        if (code := shutdown_exit_code()) is not None:
            raise SystemExit(code)
        if args.out:
            _write(args.out, report)
        else:
            print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
