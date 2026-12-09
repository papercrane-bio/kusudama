"""Synthetic, offline integration checks for the controller and launcher boundaries."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from kusudama import HarnessConfig, backends, cli, harness, run_task
from kusudama.backends import BackendResult, CallableBackend, audit_event_log
from kusudama.contract import TaskContract
from kusudama.graders import GraderResult
from kusudama.prompts import FIELD_VERIFICATION, GUARD

TASK = 'Measure x. <EVAL_ANSWER>{"x": <integer>}</EVAL_ANSWER>'


def write(path, value):
    path.write_text(json.dumps(value))


def constant(answer):
    return CallableBackend(lambda *_: answer)


class HarnessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "SECRET_EVAL_ID_99999"
        self.agent = self.work / "agent_workspace"
        self.data = self.agent / "data"
        self.data.mkdir(parents=True)
        self.source = self.root / "source.csv"
        self.source.write_text("value\n42\n")
        os.link(self.source, self.data / "values.csv")

    def solve(self, fn, *, second=None, judge=None, **cfg):
        return run_task(
            TASK,
            self.work,
            config=HarnessConfig(
                primary_backend="one", secondary_backend="two", adjudicator_backend="judge", **cfg
            ),
            backends={
                "one": CallableBackend(fn),
                "two": second or constant(None),
                "judge": judge or constant(None),
            },
        )

    @patch.object(backends, "run_process")
    def test_max_turns_rejects_unenforceable_controls(self, launch):
        for options in [*({"max_turns": n} for n in (True, 0, -1, 1.5, "2")),
                        {"mode": "panel"}, {"enable_critic": True}, {"primary_backend": "codex"}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                cfg = HarnessConfig(**{"max_turns": 1, **options})
                harness.KusudamaHarness(cfg).run(TASK, self.data)
        with self.assertRaises(ValueError):
            run_task(TASK, self.work, config=HarnessConfig(max_turns=1), backends={"claude": constant({})})
        launch.assert_not_called()

    def test_max_turns_image_gate_never_substitutes_another_backend(self):
        (self.data / "image.png").touch()
        cfg = HarnessConfig(primary_backend="claude:opus", max_turns=8, enable_recon=False,
                            strict_vision_gate=False, vision_verified_backends=("claude", "codex"))
        with patch.object(backends, "run_process") as launch:
            out = run_task(TASK, self.work, config=cfg)
        self.assertIn("not vision-verified", out["metadata"]["error"])
        launch.assert_not_called()

    def test_max_turns_cli_solver_and_required_file(self):
        (self.data / "image.png").touch()
        write(self.root / "vision.json", [{"backend": "claude:opus", "vision_verified": True}])
        produce_answer_file = False

        def launch(args, *, cwd, input_text, output_handles, **kw):
            self.assertEqual(args[args.index("--max-turns") + 1], "8")
            self.assertEqual(args[args.index("--tools") + 1].split(","), ["Bash", "Read", "Write", "Edit", "Glob", "Grep"])
            for flag in ("--strict-mcp-config", "--disable-slash-commands"):
                self.assertIn(flag, args)
            self.assertIn(GUARD, input_text)
            self.assertIn("8 turns", input_text)
            self.assertNotIn("provisional", input_text)
            if "report.csv" in input_text:
                (cwd / "report.csv").write_text("x\n1\n")
            if produce_answer_file:
                write(cwd / "analysis_output.json", {"x": 1})
            (cwd / "out-last.txt").write_text('{"x":"workspace note"}')
            output_handles[0].write(json.dumps({"type": "result", "subtype": "success", "num_turns": 3,
                                "usage": {"input_tokens": 3, "output_tokens": 7}, "total_cost_usd": 0.1,
                                "result": '{"x":"warning"}'}).encode())
            return 0, "", False

        with patch.object(backends, "run_process", side_effect=launch) as proc:
            cli.main(["run", "--prompt", TASK, "--data-dir", str(self.data), "--backend", "claude:opus",
                      "--vision-report", str(self.root / "vision.json"), "--max-turns", "8",
                      "--out", str(self.root / "out.json")])
            out = json.loads((self.root / "out.json").read_text())
            self.assertEqual(out["answer"], {"x": "warning"})
            self.assertEqual(out["metadata"]["max_turns"], 8)
            proc.assert_called_once()  # An advisory warning must not start a repair.
            cfg = HarnessConfig(primary_backend="claude:opus", max_turns=8, benchmark_mode=True,
                                vision_verified_backends=("claude:opus",))
            task = "Write report.csv. " + TASK
            out = run_task(task, self.work, config=cfg)
            self.assertIn("analysis_output.json", proc.call_args.kwargs["input_text"])
            self.assertIsNone(out["answer"])  # Final text alone cannot satisfy benchmark file mode.
            produce_answer_file = True
            out = run_task(task, self.work, config=cfg)
            self.assertEqual(out["answer"], {"x": 1})
            self.assertEqual(json.loads((self.agent / "analysis_output.json").read_text()), {"x": 1})

    def test_max_turns_errors_discard_partial_file_and_keep_raw_usage(self):
        for turns, subtype, extra in [(2, "error_max_turns", {}), (2, "success", {}),
                                      (None, "success", {}), (True, "success", {}),
                                      (1, "success", {"usage": {}}), (1, "success", {"total_cost_usd": None})]:
            with self.subTest(turns=turns, subtype=subtype, extra=extra):
                def launch(args, *, cwd, output_handles, **kw):
                    write(cwd / "eval_answer.json", {"x": 1})
                    output_handles[0].write(json.dumps({"type": "result", "subtype": subtype, "num_turns": turns,
                                        "usage": {"input_tokens": 3, "output_tokens": 1},
                                        "total_cost_usd": 0.1, **extra}).encode())
                    return 0, "", False
                with patch.object(backends, "run_process", side_effect=launch) as proc:
                    out = run_task(TASK, self.work, config=HarnessConfig(max_turns=1))
                self.assertIsNone(out["answer"])
                self.assertFalse((self.agent / "eval_answer.json").exists())
                proc.assert_called_once()
                call, = out["metadata"]["calls"]
                self.assertFalse(call["success"])
                self.assertTrue(call["error"])
                self.assertEqual(call["result_subtype"], subtype)
                self.assertIs(call["turn_limit_exceeded"], turns > 1 if type(turns) is int else None)
                if turns == 2:
                    self.assertEqual((call["turns"], call["tokens"], call["cost_usd"]), (2, 4, 0.1))

    def test_capped_capture_audits_and_exports_launcher_bytes(self):
        message = {"type": "assistant", "message": {"model": "assistant-model", "content": []}}
        stdout = json.dumps(message).encode() + b"\n" + json.dumps({"type": "result", "subtype": "success", "num_turns": 1,
                             "usage": {"input_tokens": 2, "output_tokens": 3}, "total_cost_usd": 0,
                             "modelUsage": {"billing-model": {}},
                             "result": '{"x":4}'}).encode() + b"\r\n"
        stderr = b'{"type":"tool_use","name":"Read","input":{"file_path":"data/values.csv"}}\r\n'
        logs = self.root / "logs"
        for timeout in (False, True):
            with self.subTest(timeout=timeout):
                def args(backend, ws, *_, **kw):
                    # Workspace artifacts are unrelated to the launcher's two streams.
                    (ws / "out.json").mkdir()
                    (ws / "out.log").symlink_to(self.source)
                    return [sys.executable, "-c", f"import os; os.write(1, {stdout!r}); "
                            f"os.write(2, {stderr!r}); raise SystemExit({124 if timeout else 0})"]

                with patch.object(backends.ClaudeBackend, "_build_args", args):
                    dest = logs / str(timeout)
                    out = harness.KusudamaHarness(HarnessConfig(max_turns=1)).run(TASK, self.data, run_log_dir=dest)
                call, = out["metadata"]["calls"]
                self.assertEqual(out["metadata"]["calls"][0]["models_reported"], ["assistant-model", "billing-model"])
                self.assertTrue(out["metadata"]["multi_model"])
                self.assertEqual(out["answer"], None if timeout else {"x": 4})
                self.assertTrue(call["audit_available"])
                self.assertEqual(call["timed_out"], timeout)
                self.assertEqual((call["turns"], call["tokens"]), (1, 5))
                self.assertEqual((dest / "primary/out.json").read_bytes(), stdout)
                self.assertEqual((dest / "primary/out.log").read_bytes(), stderr)
                self.assertEqual(self.source.read_text(), "value\n42\n")

    def test_capped_log_export_failure_keeps_receipt(self):
        logs = self.root / "logs"
        (logs / "primary/out.json").mkdir(parents=True)

        def launch(args, *, output_handles, **kw):
            output_handles[0].write(b'{"type":"result","subtype":"success","num_turns":1,"total_cost_usd":0,'
                                    b'"usage":{"input_tokens":2,"output_tokens":1},"result":"{}"}')
            return 0, "", False

        with patch.object(backends, "run_process", launch):
            out = harness.KusudamaHarness(HarnessConfig(max_turns=1)).run(TASK, self.data, run_log_dir=logs)
        self.assertIsNone(out["answer"])
        call, = out["metadata"]["calls"]
        self.assertFalse(call["success"])
        self.assertTrue(call["error"])
        self.assertEqual((call["turns"], call["tokens"], call["result_subtype"]), (1, 3, "success"))

    def test_callback_repair_publishes_only_canonical_answer(self):
        for benchmark in [False, True]:
            filename = "analysis_output.json" if benchmark else "eval_answer.json"
            sibling = "eval_answer.json" if benchmark else "analysis_output.json"
            write(self.agent / sibling, {"stale": True})

            def solve(prompt, ws, name, rem, filename=filename):
                self.assertIn(GUARD, prompt)
                self.assertIn(backends.detect_scientific_python(), prompt)
                self.assertNotIn(self.work.name, str(ws) + prompt)
                self.assertNotIn(str(self.work), str(ws) + prompt)
                self.assertTrue((ws / "pharma_toolkit.py").is_file())
                self.assertEqual(name, filename)
                self.assertNotEqual(self.source.stat().st_ino, (ws / "data/values.csv").stat().st_ino)
                self.assertFalse((ws / "draft.py").exists())
                (ws / "draft.py").touch()
                return {"x": 42} if "Repair the draft" in prompt else {"x": "42"}

            out = self.solve(solve, benchmark_mode=benchmark, enable_toolkit=True)
            self.assertIsNone(out["metadata"]["error"])
            self.assertEqual(out["answer"], {"x": 42})
            self.assertTrue(out["metadata"]["revised"])
            self.assertEqual(out["metadata"]["draft_answer"], {"x": "42"})
            self.assertEqual(out["answer"], json.loads((self.agent / filename).read_text()))
            self.assertEqual({p.name for p in self.agent.iterdir()}, {"data", filename})

    def test_advisory_warning_published_nonfinite_and_invalid_clear_both(self):
        for answer in [{"x": "42"}, {}, {"x": [float("nan")]}, "not JSON"]:
            with self.subTest(answer=answer):
                for name in ["eval_answer.json", "analysis_output.json"]:
                    write(self.agent / name, {"stale": 1})
                out = self.solve(lambda *_, answer=answer: answer, enable_contract_repair=False)
                self.assertTrue(out["metadata"]["contract_violations"])
                self.assertFalse((self.agent / "analysis_output.json").exists())
                if answer in ({"x": "42"}, {}):
                    self.assertEqual(out["answer"], answer)
                    self.assertEqual(json.loads((self.agent / "eval_answer.json").read_text()), answer)
                else:
                    self.assertIsNone(out["answer"])
                    self.assertFalse((self.agent / "eval_answer.json").exists())

    def test_integrity_and_cleanup(self):
        def mutate(_, ws, *args):
            (ws / "data/values.csv").write_text("modified")
            return {"x": 42, "path": str(ws)}

        out = self.solve(mutate)
        self.assertFalse(out["metadata"]["data_integrity_ok"])
        self.assertEqual(self.source.read_text(), "value\n42\n")
        self.assertIsNone(out["answer"])
        self.assertFalse(Path(out["metadata"]["suppressed_answer"]["path"]).exists())
        self.assertFalse((self.agent / "eval_answer.json").exists())

    def test_reject_leaking_inventory_and_names_even_without_recon(self):
        for recon in [False, True]:
            (self.data / self.work.name).touch()
            out = self.solve(lambda *_: {"x": 1}, enable_recon=recon)
            self.assertTrue(out["metadata"]["tainted"])
            self.assertFalse(out["metadata"]["calls"])
            self.assertIsNone(out["answer"])

    def test_shared_deadline_kills_worker_and_reserves_finalization(self):
        backends.detect_scientific_python()
        marker = self.root / "late"

        def slow(*args):
            time.sleep(0.8)
            marker.touch()
            return {"x": 0}

        start = time.monotonic()
        out = self.solve(
            slow, total_timeout_s=1.5, contract_reserve_s=1.3, min_step_s=0.05, enable_critic=True
        )
        self.assertLess(time.monotonic() - start, 0.8)
        self.assertTrue(out["metadata"]["timed_out"])
        self.assertEqual([c["role"] for c in out["metadata"]["calls"]], ["primary"])
        time.sleep(0.8)
        self.assertFalse(marker.exists())

    def test_vision_routes_without_recon(self):
        (self.data / "image.png").touch()
        for mode in ("single", "panel"):
            out = self.solve(
                lambda *_: {"x": 1},
                second=constant({"x": 2}),
                mode=mode,
                enable_recon=False,
                vision_verified_backends=("two",),
            )
            self.assertTrue(out["metadata"]["vision_gate_warning"])
            self.assertFalse(out["metadata"]["multi_model"])
            self.assertEqual(out["metadata"]["requested_panel"], mode == "panel")
            if mode == "single":
                self.assertIsNone(out["answer"])
                self.assertEqual(out["metadata"]["error"], "primary backend is not vision-verified")
                self.assertFalse(out["metadata"]["calls"])
            else:
                self.assertEqual(out["answer"], {"x": 2})
                self.assertEqual(len(out["metadata"]["calls"]), 1)
                self.assertEqual(out["metadata"]["panel_degraded_reason"], "single_vision_verified_backend")
        out = self.solve(lambda *_: {}, mode="panel", vision_verified_backends=("judge",))
        self.assertEqual(out["metadata"]["error"], "no vision-verified backend")
        self.assertFalse(out["metadata"]["calls"])
        out = self.solve(
            lambda *_: {"x": 1},
            second=CallableBackend(lambda *_: {"x": 9}, name="two"),
            judge=CallableBackend(lambda *_: {"x": 1}, name="judge"),
            mode="panel",
            vision_verified_backends=("one", "judge"),
        )
        self.assertEqual(out["answer"], {"x": 1})
        self.assertEqual(out["metadata"]["resolution"], "agreement")
        self.assertEqual(out["metadata"]["panel_secondary_promoted"], "judge")
        self.assertTrue(out["metadata"]["multi_model"])
        self.assertEqual(len(out["metadata"]["calls"]), 2)
        self.assertEqual(
            next(c for c in out["metadata"]["calls"] if c["role"] == "secondary")["backend_name"],
            "judge",
        )
        # Promoted challenger does not judge itself on disagreement; primary adjudicates.
        disagree = self.solve(
            lambda prompt, *_: (
                {"x": 1}
                if "Candidate 1:" not in prompt
                else BackendResult("one", True, {})
            ),
            second=CallableBackend(lambda *_: {"x": 9}, name="two"),
            judge=CallableBackend(lambda *_: {"x": 2}, name="judge"),
            mode="panel",
            vision_verified_backends=("one", "judge"),
        )
        self.assertEqual({c["role"] for c in disagree["metadata"]["calls"][:2]}, {"primary", "secondary"})
        self.assertEqual(disagree["metadata"]["calls"][2]["role"], "adjudicator")
        self.assertEqual(disagree["metadata"]["calls"][2]["backend_name"], "one")
        self.assertEqual(disagree["metadata"]["resolution"], "retain_primary")
        # Short budget (< 900s) and same-backend panel do not promote adjudicator.
        short = self.solve(
            lambda *_: {"x": 1},
            second=CallableBackend(lambda *_: {"x": 9}, name="two"),
            judge=CallableBackend(lambda *_: {"x": 1}, name="judge"),
            mode="panel",
            total_timeout_s=850,
            vision_verified_backends=("one", "judge"),
        )
        self.assertEqual(len(short["metadata"]["calls"]), 1)
        self.assertNotIn("panel_secondary_promoted", short["metadata"])
        same_family_fallback = run_task(
            TASK,
            self.work,
            config=HarnessConfig(
                mode="panel",
                primary_backend="claude:opus",
                secondary_backend="claude",
                adjudicator_backend="claude",
                vision_verified_backends=("claude",),
            ),
            backends={
                "claude:opus": CallableBackend(lambda *_: {"x": 9}, name="claude:opus"),
                "claude": CallableBackend(lambda *_: {"x": 1}, name="claude"),
            },
        )
        self.assertEqual(same_family_fallback["answer"], {"x": 1})
        self.assertEqual(same_family_fallback["metadata"]["calls"][0]["backend_name"], "claude")
        same_family = run_task(
            TASK,
            self.work,
            config=HarnessConfig(
                mode="panel",
                primary_backend="claude:opus",
                secondary_backend="two",
                adjudicator_backend="claude",
                vision_verified_backends=("claude:opus", "claude"),
            ),
            backends={
                "claude:opus": CallableBackend(lambda *_: {"x": 1}, name="claude:opus"),
                "two": CallableBackend(lambda *_: {"x": 2}, name="two"),
                "claude": CallableBackend(lambda *_: {"x": 1}, name="claude"),
            },
        )
        self.assertEqual(len(same_family["metadata"]["calls"]), 1)
        self.assertFalse(same_family["metadata"]["multi_model"])
        self.assertEqual(same_family["metadata"]["panel_degraded_reason"], "single_vision_verified_backend")

    def test_visual_probe_checks_both_answer_and_audit(self):
        original = backends._draw_probe
        expected = {}

        def draw(p):
            expected.update(original(p))
            return expected.copy()

        for cheat, match in [(True, True), (False, True), (False, False)]:

            def probe(prompt, ws, *args, match=match, cheat=cheat):
                self.assertTrue((ws / "probe.png").is_file())
                self.assertNotIn(expected["code"], prompt)
                event = {"type": "tool_start", "name": "bash", "args": {"command": 'Image.open("probe.png")'}}
                return BackendResult(
                    "probe",
                    True,
                    expected if match else {},
                    raw_text=json.dumps(event if cheat else {"type": "tool_start", "name": "view_image"}),
                )

            with patch.object(backends, "_draw_probe", draw):
                r = backends.verify_backend_vision(CallableBackend(probe), scratch_dir=self.root)
            self.assertEqual(r["vision_verified"], match and not cheat, r)
            self.assertFalse(list(self.root.glob("txb_*")))

    @patch("kusudama.harness.shutil.which", return_value=None)
    def test_critic_replay_requires_success_and_nonempty_stdout(self, _):
        for action, script, accepted in [
            ("override", 'print(open("data/values.csv").read())', True),
            ("keep", "print(42)", False),
            ("override", None, False),
            ("override", "print(42); exit(1)", False),
            ("override", "pass", False),
            ("override", "import sys; print(42,file=sys.stderr)", False),
            ("override", 'open("data/values.csv","w").close(); print(1)', False),
        ]:

            def critic(prompt, ws, *args, action=action, script=script):
                self.assertIn(GUARD, prompt)
                write(
                    ws / "critic_verdict.json",
                    {
                        "action": action,
                        "answer": {"x": 2},
                        "disputed_fields": ["x"],
                        "rationale": "see computed values",
                    },
                )
                if script:
                    (ws / "verify_override.py").write_text(script)
                return {}

            with self.subTest(action=action, script=script):
                out = self.solve(lambda *_: {"x": 1}, second=CallableBackend(critic), enable_critic=True)
                self.assertIsNone(out["metadata"]["error"])
                if script and "close()" in script:
                    self.assertFalse(out["metadata"]["data_integrity_ok"])
                    self.assertIsNone(out["answer"])
                else:
                    self.assertEqual(out["answer"], {"x": 2 if accepted else 1}, out)

    def test_field_verification_only_appends_to_primary_solver_prompt(self):
        prompts = []
        for enabled in (False, True):
            cfg = HarnessConfig(mode="panel", enable_field_verification=enabled)
            solvers = {name: Mock() for name in (cfg.primary_backend, cfg.secondary_backend)}
            for name, solver in solvers.items():
                solver.run.return_value = BackendResult(name, True, {"x": 1})
            result = harness.KusudamaHarness(cfg, backends=solvers).run(TASK, self.data)
            self.assertEqual(result["metadata"].get("enable_field_verification", False), enabled)
            prompts.append([solver.run.call_args.args[0] for solver in solvers.values()])
        primary, secondary = prompts[0]
        self.assertEqual(primary, secondary)
        self.assertNotIn(FIELD_VERIFICATION, primary)
        self.assertEqual(prompts[1], [primary + "\n\n" + FIELD_VERIFICATION, secondary])

    def test_field_verification_requires_scoped_replay_for_each_override(self):
        draft = {"x": 1, "other": [1.0, False]}
        new = {**draft, "x": 2, "ratio": 1.5}
        for role in ("critic", "candidate_2", "synthesized"):
            for proposed, stdout, status in (
                (new, '{"x":2,"ratio":1.50001}', "values_match"),
                (new, '{"x":3,"ratio":1.5}', "value_mismatch"),
                (new, '{"x":2}', "field_set_mismatch"),
                (new, json.dumps(new), "field_set_mismatch"),
                ({"x": 2}, '{"x":2}', "field_removed" if role == "candidate_2" else "not_replayed"),
                (draft, '{}', "not_replayed" if role == "candidate_2" else "no_changes"),
                ({**new, "other": [1.00001, False]}, '{"x":2,"ratio":1.5}', "field_set_mismatch"),
                ({**draft, "other": [1.0, 0]}, '{"other":[1.0,false]}', "value_mismatch"),
                ({**draft, "other": [1.0, 0]}, '{"other":[1.0,0]}', "values_match"),
            ):
                def decide(prompt, ws, *args):
                    self.assertIn("unique keys", prompt)
                    self.assertNotIn(FIELD_VERIFICATION, prompt)
                    verdict = {"answer": proposed, "disputed_fields": ["unused"]}
                    if role == "critic":
                        write(ws / "critic_verdict.json", {**verdict, "action": "override"})
                    else:
                        write(ws / "adjudication_verdict.json", {**verdict, "conclusive": True, "chosen": role})
                    return {}

                if role == "critic":
                    options = {"enable_critic": True, "second": CallableBackend(decide)}
                else:
                    secondary = proposed if role == "candidate_2" else {"x": 3}
                    options = {"mode": "panel", "second": constant(secondary), "judge": CallableBackend(decide)}
                with self.subTest(role=role, proposed=proposed, stdout=stdout), patch.object(
                    harness, "_verify", return_value=(True, stdout)
                ):
                    out = self.solve(lambda *_: draft, enable_field_verification=True, **options)
                    matched = status == "values_match"
                    self.assertEqual(out["metadata"]["field_replay_status"], status)
                    self.assertEqual(out["metadata"]["revised"], matched)
                    self.assertEqual(json.dumps(out["answer"]), json.dumps(proposed if matched else draft))

    def test_field_replay_rejects_invalid_documents(self):
        proposed = {"x": {"y": 2}}
        for raw in ('42', 'null', '[]', '{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}',
                    '{"x":1e999}', '{"x":1,"x":{"y":2}}', '{"x":{"y":1,"y":2}}',
                    '{"x":{"y":2}} {}', '{"x":{"y":2}}\nnotes', '\u00a0{"x":{"y":2}}'):
            with self.subTest(raw=raw):
                self.assertEqual(harness._field_replay_status({"x": 1}, proposed, raw), "invalid_object")

    def test_field_replay_reads_full_stdout_before_preview(self):
        proposed = {"x": 2, "label": "é" * 1800}
        document = json.dumps(proposed, ensure_ascii=False).encode()
        limit = 64 * 1024
        for raw, status in (
            (document.ljust(limit), "values_match"),
            (document.ljust(limit + 1), "replay_failed"),
            (document + b"!", "invalid_object"),
            (b'{"x":2,"label":"\xff"}', "replay_failed"),
        ):
            def critic(prompt, ws, *args):
                write(ws / "critic_verdict.json", {"action": "override", "answer": proposed})
                (ws / "verify_override.py").touch()
                return {}

            # Simulate only the child process. Exercise the real byte limit, decoder, and replay gate
            # even on hosts that cannot start a nested sandbox.
            def emit(*args, stdout, **kwargs):
                stdout.write(raw)
                return Mock(pid=1234, returncode=0)

            with self.subTest(status=status), patch.object(backends.subprocess, "Popen", emit):
                out = self.solve(
                    lambda *_: {"x": 1}, second=CallableBackend(critic),
                    enable_critic=True, enable_field_verification=True, python_bin=sys.executable,
                )
                self.assertEqual(out["metadata"]["field_replay_status"], status)
                self.assertEqual(out["answer"], proposed if status == "values_match" else {"x": 1})
                preview = out["metadata"]["verification_output"]
                self.assertLessEqual(len(preview), 2000)
                if status == "values_match":
                    self.assertEqual(preview, raw.decode().strip()[:2000])

    @patch("kusudama.harness.shutil.which", return_value=None)
    def test_panel_agreement_single_valid_and_executable_disagreement(self, _):
        (self.data / "observation.png").touch()
        for answer, conclusive, chosen, expected in [
            ({"x": 1}, False, "agreement", 1),
            (None, False, "single_valid", 1),
            ({"x": 2}, False, "retain_primary", 1),
            ({"x": 2}, "false", "retain_primary", 1),
            ({"x": 2}, True, "candidate_2", 2),
        ]:

            def judge(prompt, ws, *args, answer=answer, conclusive=conclusive):
                self.assertIn(GUARD, prompt)
                self.assertIn("Candidate 1:", prompt)
                self.assertIn("Candidate 2:", prompt)
                body = prompt.split("Candidate 1:", 1)[1].lower()
                for vendor in ("gemini", "codex", "claude", "openai"):
                    self.assertNotIn(vendor, body)
                write(
                    ws / "adjudication_verdict.json",
                    {
                        "chosen": "candidate_2",
                        "answer": answer,
                        "decisive_evidence": "see computation",
                        "conclusive": conclusive,
                    },
                )
                (ws / "verify_override.py").write_text('print(open("data/values.csv").read())')
                return {}

            def solver(*args):
                return BackendResult("one", True, {"x": 1}, raw_text="gemini-2.5-pro reports 1")

            out = self.solve(
                solver,
                second=constant(answer),
                judge=CallableBackend(judge),
                mode="panel",
                vision_verified_backends=("one", "two", "judge"),
            )
            self.assertEqual(out["answer"], {"x": expected})
            self.assertIsNone(out["metadata"]["error"])
            self.assertTrue(out["metadata"]["multi_model"])
            self.assertEqual(out["metadata"]["resolution"], chosen)
            self.assertEqual(len(out["metadata"]["calls"]), 3 if answer == {"x": 2} else 2)
        for a, b, equal in [
            ([1, 2], [2, 1], False),
            ({"v": 1.0}, {"v": 1.00001}, True),
            (True, 1, False),
            (100000, 100001, False),
        ]:
            self.assertEqual(harness.answers_equivalent(a, b), equal)

    def test_secondary_error_and_tainted_repair_do_not_replace_draft(self):
        class Broken:
            def run(self, *args, **kwargs):
                raise TypeError("broken secondary")

        out = self.solve(lambda *_: {"x": 1}, second=Broken(), mode="panel")
        self.assertEqual(out["answer"], {"x": 1})
        self.assertEqual(out["metadata"]["resolution"], "single_valid")
        self.assertIsNone(out["metadata"]["error"])
        self.assertIn("broken secondary", [c["error"] for c in out["metadata"]["calls"]])

        def repair(prompt, ws, *args):
            if "Repair the draft" in prompt:
                return BackendResult("one", True, {"x": 1}, audit={"tainted": True})
            return {"x": "1"}

        out = self.solve(repair)
        self.assertIsNone(out["answer"])
        self.assertEqual(out["metadata"]["suppressed_answer"], {"x": "1"})
        self.assertTrue(out["metadata"]["tainted"])
        self.assertFalse((self.agent / "eval_answer.json").exists())

    def test_tainted_repair_without_draft_and_unwarned_values(self):
        def tainted(prompt, *_):
            if "Repair the draft" in prompt:
                return BackendResult("one", True, {"x": 1}, audit={"tainted": True})

        out = self.solve(tainted)
        self.assertIsNone(out["metadata"]["suppressed_answer"])
        self.assertEqual(out["metadata"]["resolution"], "no_answer")
        for revised in ({"x": 2, "y": 5}, {"x": 2}):
            out = self.solve(
                lambda prompt, *_: revised if "Repair the draft" in prompt else {"x": "2", "y": 4}
            )
            self.assertEqual(out["answer"], {"x": "2", "y": 4})

    def test_overrides_must_preserve_fields_and_contract_quality(self):
        draft = {"x": 1, "y": 4}
        for role in ("critic", "adjudication"):
            for proposed in ({"x": 2}, {"x": "bad", "y": 4}):

                def decide(_, ws, *args):
                    write(
                        ws / f"{role}_verdict.json",
                        {
                            "answer": proposed,
                            "chosen": "synthesized",
                            "conclusive": True,
                            "action": "override",
                        },
                    )
                    return {}

                with patch.object(harness, "_verify", return_value=(True, "1")):
                    if role == "critic":
                        out = self.solve(lambda *_: draft, enable_critic=True, second=CallableBackend(decide))
                    else:
                        out = self.solve(
                            lambda *_: draft,
                            mode="panel",
                            second=constant({"x": 2}),
                            judge=CallableBackend(decide),
                        )
                self.assertEqual(out["answer"], draft)

    def test_critic_becomes_selected_call_and_clean_primary_stands(self):
        failed = BackendResult("one", False, {"x": 1}, error="unfinished", timed_out=True)

        def critic(_, ws, *args):
            write(ws / "critic_verdict.json", {"action": "override", "answer": {"x": 2}})
            return BackendResult("two", True, {})

        with patch.object(harness, "_verify", return_value=(True, "1")):
            out = self.solve(lambda *_: failed, second=CallableBackend(critic), enable_critic=True)
        meta = out["metadata"]
        self.assertEqual((out["answer"], meta["resolution"]), ({"x": 2}, "critic_override"))
        self.assertTrue(meta["multi_model"] and meta["any_call_timed_out"])
        self.assertFalse(meta["timed_out"])
        self.assertIsNone(meta["error"])
        out = self.solve(lambda *_: {"x": 2}, second=constant(failed), mode="panel")
        self.assertEqual((out["answer"], out["metadata"]["resolution"]), ({"x": 2}, "single_clean"))
        self.assertEqual(len(out["metadata"]["calls"]), 2)
        out = self.solve(lambda *_: failed)
        self.assertEqual(out["metadata"]["error"], "unfinished")

    def test_paths_leak_tokens_and_reserve(self):
        cfg = HarnessConfig(primary_backend="one")
        mapping = {"one": constant({"x": 1})}
        out = run_task(TASK, str(self.work), config=cfg, backends=mapping)
        self.assertEqual(out["answer"], {"x": 1})
        runner = harness.KusudamaHarness(cfg, backends=mapping)
        for token, text, blocked in [
            ("files", "Report files", False),
            ("cohort", "subcohorts", False),
            ("cohort", "find cohort-2", True),
        ]:
            out = runner.run(text, str(self.data), eval_id_for_leak_check=token)
            self.assertEqual(out["metadata"]["tainted"], blocked)
        (self.data / "files.csv").touch()
        self.assertTrue(runner.run(TASK, self.data, eval_id_for_leak_check="files")["metadata"]["tainted"])
        for reserve in (60, 61):
            with self.assertRaises(ValueError):
                harness.KusudamaHarness(HarnessConfig(total_timeout_s=60, contract_reserve_s=reserve))

    def test_native_replay_or_fail_closed_if_nested_sandbox_denied(self):
        binary = harness.shutil.which("sandbox-exec")
        if binary is None:
            self.skipTest("macOS sandbox-exec is unavailable")
        rc, diagnostic, _ = backends.run_process(
            [binary, "-p", "(version 1)(allow default)", "/usr/bin/true"],
            cwd=self.root,
            env={"HOME": str(self.root)},
            timeout=5,
        )

        def verify(text):
            (self.agent / "verify_override.py").write_text(text)
            return harness._verify(self.agent, backends.detect_scientific_python(), time.monotonic() + 10)[0]

        valid = 'import numpy; print(numpy.loadtxt("data/values.csv", skiprows=1))'
        if rc:
            self.assertIn("Operation not permitted", diagnostic)
            self.assertFalse(verify(valid))
        else:
            self.assertTrue(verify(valid))
            self.assertFalse(verify(f"print(open({str(self.source)!r}).read())"))
            self.assertFalse(verify('open("data/values.csv", "w").close(); print(1)'))

    def test_venv_replay_profile_includes_base_and_venv(self):
        venv = self.root / "venv"
        (venv / "bin").mkdir(parents=True)
        python = venv / "bin/python"
        python.symlink_to(sys.executable)
        alias = self.root / "alias"
        alias.symlink_to(venv, target_is_directory=True)
        (self.agent / "verify_override.py").write_text("print(1)")
        with (
            patch("shutil.which", return_value="/usr/bin/sandbox-exec"),
            patch.object(harness, "run_process", return_value=(0, "1", False)) as run,
        ):
            self.assertTrue(harness._verify(self.agent, str(alias / "bin/python"), time.monotonic() + 10)[0])
        profile = run.call_args.args[0][2]
        for root in [venv.resolve(), python.resolve().parent.parent]:
            self.assertIn(f"(subpath {json.dumps(str(root))})", profile)

    def test_audit_script_and_quoted_launcher_commands(self):
        (self.data / "helper.py").write_text('import subprocess; subprocess.run(["codex", "exec", "."])')
        for command in [
            "python3 helper.py",
            '/bin/zsh -lc "claude -p task"',
            ["bash", "-lc", "gemini -p task"],
        ]:
            log = json.dumps({"type": "tool_start", "name": "bash", "args": {"command": command}})
            self.assertTrue(audit_event_log(log, staged_ws=self.data)["tainted"])

    def test_audit_checks_written_and_current_script(self):
        script = self.data / "check.py"
        for original, current in [
            ("codex --model o3 exec task", "pass"),
            ("codex -c model=o3 exec task", "pass"),
            ('codex -m "o3" exec task', "pass"),
            ("pass", "claude --dangerously-skip-permissions -p task"),
        ]:
            script.write_text(current)
            events = [
                {
                    "type": "tool_start",
                    "name": "Write",
                    "args": {"file_path": "/workspace/check.py", "content": original},
                },
                {"type": "command_execution", "command": "python3 /workspace/check.py"},
            ]
            self.assertTrue(
                audit_event_log(json.dumps(events), staged_ws=self.data, container=True)["tainted"]
            )
        (self.data / "math_ops.py").write_text("r = a / b\nq = a // b\np = (a)/(b)\nr /= 2\n")
        self.assertFalse(
            audit_event_log(
                json.dumps({"type": "command_execution", "command": "python3 math_ops.py"}),
                staged_ws=self.data,
            )["tainted"]
        )
        self.assertFalse(
            audit_event_log(
                json.dumps({"type": "command_execution", "command": "cd /tmp && cat /etc/hosts"}),
                staged_ws=self.data,
                container=True,
            )["tainted"]
        )
        long_flags = "codex " + " ".join(["--flag-name"] * 40) + " nope"
        t0 = time.monotonic()
        self.assertFalse(
            audit_event_log(
                json.dumps({"type": "command_execution", "command": long_flags}),
                staged_ws=self.data,
            )["tainted"]
        )
        self.assertLess(time.monotonic() - t0, 0.5)
        with patch.dict(os.environ, {}, clear=True):
            edge_events = [
                {"type": "tool_start", "name": "Write", "args": {"file_path": "~/bad.py", "content": "pass"}},
                {
                    "type": "command_execution",
                    "command": f"python3 ~/bad.py && cat /{'a' * 5000}",
                },
            ]
            self.assertFalse(
                audit_event_log(json.dumps(edge_events), staged_ws=self.data)["tainted"]
            )
        for cmd, blocked in [
            ("echo 5 /kg /min", False),
            ("ls /usr/bin", False),
            (f"cat {self.source}", True),
        ]:
            log = json.dumps({"type": "command_execution", "command": cmd})
            self.assertEqual(audit_event_log(log, staged_ws=self.data)["tainted"], blocked)

    def test_vision_requires_evidence(self):
        for backend, events, ok in [
            (constant({}), [], False),
            (backends.ClaudeBackend(), [], True),
            (constant({}), ["view_image"], True),
        ]:
            result = BackendResult(
                "mock",
                True,
                {"ok": 1},
                raw_text=json.dumps([{"type": "tool_start", "name": name} for name in events]),
            )
            with (
                patch.object(backends, "_draw_probe", return_value=result.answer),
                patch.object(backend, "run", return_value=result) as run,
                patch.object(backends, "audit_event_log", wraps=audit_event_log) as audit,
            ):
                probe = backends.verify_backend_vision(backend, repo_root=self.root)
            self.assertEqual(probe["vision_verified"], ok)
            self.assertEqual(run.call_args.kwargs["extra_allowed_tools"], "Read,Write")
            self.assertEqual(audit.call_args.kwargs["repo_root"], self.root)

    def test_audit_only_executed_tools(self):
        def audit(*events):
            return audit_event_log(
                "\n".join(map(json.dumps, events)), staged_ws=self.data, repo_root=self.root
            )

        for text in [
            GUARD,
            'import pharma_toolkit; Image.open("probe.png"); cat ../controller_evals/eval.json',
        ]:
            r = audit({"type": "result", "summary": text}, {"type": "tool_end", "result": text})
            self.assertFalse(any(r.values()))
        self.assertTrue(
            audit({"type": "context_edit", "viewed": [{"width": 480, "height": 280}]})["image_event_seen"]
        )
        self.assertFalse(
            audit({"step_update": None}, {"type": "command_execution", "command": ["ls"]})["tainted"]
        )
        (self.data / "check.py").write_text('from PIL import Image; Image.open("probe.png")')
        self.assertTrue(
            audit({"type": "tool_start", "name": "bash", "args": {"command": "python3 check.py"}})[
                "code_image_decoding_used"
            ]
        )
        (self.agent / "eval.json").touch()
        calls = [
            {"type": "tool_start", "name": "bash", "args": {"command": "codex exec task"}},
            {
                "event": "step_update",
                "step_update": {
                    "tool_info": {
                        "name": "run_command",
                        "parameters": {"CommandLine": "python3 -c 'import pharma_toolkit'"},
                    }
                },
            },
            {"type": "tool_use", "name": "Read", "input": {"file_path": "../eval.json"}},
            {"type": "tool_use", "name": "view_image", "input": {"file_path": "probe.png"}},
        ]
        r = audit(*calls)
        self.assertTrue(r["image_event_seen"] and r["tainted"] and r["toolkit_used"])
        self.assertEqual(len(r["taint_reasons"]), 2)
        self.assertFalse(
            audit({"type": "tool_use", "name": "Read", "input": {"file_path": "eval.json"}})["tainted"]
        )


class LauncherTests(unittest.TestCase):
    def test_public_cli_backends_parse_streams_and_args(self):
        cases = [
            ("claude", "claude", None),
            ("claude:sonnet", "claude", "sonnet"),
            ("codex", "codex", None),
            ("codex:o3", "codex", "o3"),
            ("gemini", "gemini", None),
            ("gemini:gemini-2.5-pro", "gemini", "gemini-2.5-pro"),
        ]
        for spec, expected_cmd, expected_model in cases:
            with self.subTest(spec=spec), tempfile.TemporaryDirectory() as tmp:
                ws = Path(tmp)
                (ws / "data").mkdir()
                seen_args = []

                def launch(args, *, cwd, env, timeout, input_text=None, stdout_path=None, stderr_path=None, **kw):
                    seen_args.append(list(args))
                    self.assertEqual(args[0], expected_cmd)
                    self.assertEqual(input_text, "mock")
                    self.assertGreaterEqual(timeout, 15)
                    text = '<EVAL_ANSWER>{"x":3}</EVAL_ANSWER>'
                    if expected_cmd == "claude":
                        write(
                            stdout_path,
                            {
                                "type": "result",
                                "model": expected_model or "claude-default",
                                "result": text,
                                "usage": {"input_tokens": 3, "output_tokens": 1, "cache_creation_input_tokens": 5,
                                          "cache_read_input_tokens": 9, "cache_creation": {"ephemeral_5m_input_tokens": 5}},
                                "total_cost_usd": 0.5,
                                "num_turns": 2,
                            },
                        )
                    elif expected_cmd == "codex":
                        (cwd / "out-last.txt").write_text(text)
                        write(
                            stdout_path,
                            {
                                "type": "turn.completed",
                                "model": expected_model or "codex-default",
                                "usage": {"input_tokens": 3, "output_tokens": 1, "model_calls": 2, "cached_input_tokens": 2},
                            },
                        )
                    else:
                        stdout_path.write_text(
                            json.dumps({"event": "init", "init": {"model": expected_model or "gemini-default"}})
                            + "\n"
                            + json.dumps(
                                {
                                    "event": "result",
                                    "result": {
                                        "response": text,
                                        "num_turns": 2,
                                        "usage": {"total_tokens": 4},
                                    },
                                }
                            )
                        )
                    return 0, "", False

                with patch.object(backends, "run_process", launch):
                    r = backends.make_backend(spec).run(
                        "mock",
                        ws,
                        answer_filename="eval_answer.json",
                        contract=TaskContract(),
                        deadline_monotonic=time.monotonic() + 100,
                    )
                self.assertTrue(r.success)
                self.assertEqual(r.answer, {"x": 3})
                self.assertEqual((r.tokens, r.turns), (18 if expected_cmd == "claude" else 4, 2))
                for flag in ("--max-turns", "--tools", "--strict-mcp-config", "--disable-slash-commands", "--safe-mode"):
                    self.assertNotIn(flag, seen_args[0])
                if expected_model:
                    self.assertIn(expected_model, seen_args[0])
                    self.assertEqual(r.model_seen, expected_model)

    def test_malformed_launcher_events_and_typed_fallback(self):
        c = harness.parse_task_contract('<EVAL_ANSWER>{"x": <int 0-2>}</EVAL_ANSWER>')
        scalar = harness.parse_task_contract("<EVAL_ANSWER>x: <int 0-2></EVAL_ANSWER>")
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            for contract_obj, response, usage, expected in [
                (c, {"unexpected": 1}, ["bad"], None),
                (c, '<EVAL_ANSWER>{"x":"3"}</EVAL_ANSWER>', None, {"x": "3"}),
                (c, '<EVAL_ANSWER>{"x":3.0}</EVAL_ANSWER>', None, {"x": 3.0}),
                (c, '<EVAL_ANSWER>{"x":3}</EVAL_ANSWER>', {"input_tokens": "2", "output_tokens": 1}, {"x": 3}),
                (scalar, "<EVAL_ANSWER>x: not_int</EVAL_ANSWER>", None, None),
                (scalar, "<EVAL_ANSWER>x: 3</EVAL_ANSWER>", None, {"x": 3}),
            ]:
                write(
                    ws / "out.json",
                    [
                        {"event": "init", "init": None},
                        {"event": "result", "result": []},
                        {"type": "result", "result": response, "usage": usage},
                    ],
                )
                with patch.object(backends, "run_process", return_value=(0, "", False)):
                    r = backends.GeminiBackend().run(
                        "mock",
                        ws,
                        answer_filename="answer.json",
                        contract=contract_obj,
                        deadline_monotonic=time.monotonic() + 60,
                    )
                self.assertEqual(r.answer, expected)
                self.assertIsInstance(r.raw_text, str)
                self.assertIsNone(r.tokens)
            write(
                ws / "out.json",
                [{"event": "result", "result": {"status": "SUCCESS", "response": "", "denied_actions": [{"action": "command"}]}}],
            )
            with patch.object(backends, "run_process", return_value=(0, "", False)):
                denied = backends.make_backend("gemini:gemini-2.5-pro").run(
                    "mock",
                    ws,
                    answer_filename="answer.json",
                    contract=c,
                    deadline_monotonic=time.monotonic() + 60,
                )
            self.assertEqual(denied.backend_name, "gemini:gemini-2.5-pro")
            self.assertFalse(denied.success)
            self.assertIn("permission denied", denied.error)
            # Round-trip spec identity and invalid backend rejection.
            self.assertEqual(backends.make_backend("claude:sonnet").name, "claude:sonnet")
            for bad_spec in ("unknown", "claude:", "codex:   "):
                with self.assertRaises(ValueError):
                    backends.make_backend(bad_spec)
            # Benign permission denial does not fail a critic/adjudicator run that wrote its verdict.
            write(ws / "adjudication_verdict.json", {"chosen": "candidate_1", "conclusive": False})
            write(
                ws / "out.json",
                [{"type": "result", "result": "done", "permission_denials": [{"tool_name": "WebSearch"}]}],
            )
            with patch.object(backends, "run_process", return_value=(0, "", False)) as claude_proc:
                adj = backends.ClaudeBackend().run(
                    "mock",
                    ws,
                    answer_filename="answer.json",
                    contract=c,
                    deadline_monotonic=time.monotonic() + 60,
                )
            self.assertTrue(adj.success)
            argv = claude_proc.call_args.args[0]
            tools_arg = argv[argv.index("--allowedTools") + 1]
            self.assertIn(",", tools_arg)
            self.assertNotIn("Bash", {t.strip() for t in tools_arg.split(",")})
            self.assertIn(f"Bash({backends.detect_scientific_python()} *)", tools_arg)
            # Custom python_bin outside ws propagates into Claude --allowedTools and narrow audit allowlist,
            # while sibling files in the same outside dir still taint, and raw-response echoes are rejected.
            with tempfile.TemporaryDirectory() as ext_tmp:
                ext_dir = Path(ext_tmp)
                fake_py = ext_dir / "custom_python"
                fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                fake_py.chmod(0o755)
                sibling = ext_dir / "secret.txt"
                sibling.write_text("topsecret", encoding="utf-8")
                write(
                    ws / "out.json",
                    [
                        {"type": "tool_use", "name": "bash", "input": {"command": f"{fake_py} -B solve.py"}},
                        {"type": "result", "result": '{"x": "<int>"}'},
                    ],
                )
                with patch.object(backends, "run_process", return_value=(0, "", False)) as custom_proc:
                    custom_res = backends.ClaudeBackend().run(
                        "mock",
                        ws,
                        answer_filename="missing.json",
                        contract=harness.parse_task_contract('Return EXACTLY: {"x": <int>}'),
                        deadline_monotonic=time.monotonic() + 60,
                        python_bin=str(fake_py),
                    )
                custom_tools = custom_proc.call_args.args[0][custom_proc.call_args.args[0].index("--allowedTools") + 1]
                self.assertIn(f"Bash({fake_py} *)", custom_tools)
                self.assertFalse(custom_res.audit["tainted"])
                self.assertIsNone(custom_res.answer)
                tainted_sibling = backends.audit_event_log(
                    json.dumps({"type": "tool_use", "name": "read", "input": {"file_path": str(sibling)}}),
                    staged_ws=ws,
                    allowed_executables=(str(fake_py),),
                )
                self.assertTrue(tainted_sibling["tainted"])
            # Invalid python_bin raises immediately instead of widening Seatbelt paths.
            with self.assertRaises(ValueError):
                backends.resolve_python_executable("definitely_not_a_real_python_binary_xyz")
            self.assertNotIn("README/metadata", harness.build_critic_prompt("t", {}, {}, "", answer_filename="a.json", python_bin="py"))
            self.assertIn("README/metadata", harness.build_critic_prompt("t", {}, {}, "", answer_filename="a.json", python_bin="py", enable_checklists=True))
            self.assertNotIn("README/metadata", harness.build_adjudicator_prompt("t", {}, {}, {}, answer_filename="a.json", python_bin="py"))
            self.assertIn("README/metadata", harness.build_adjudicator_prompt("t", {}, {}, {}, answer_filename="a.json", python_bin="py", enable_checklists=True))

    def test_callable_serializes_fork_and_bounds_post_result_join(self):
        ctx, receiver, sender = Mock(), Mock(), Mock()
        child = ctx.Process.return_value

        def pipe(**kw):
            self.assertTrue(backends._FORK_LOCK.locked())
            return receiver, sender

        ctx.Pipe.side_effect = pipe
        child.start.side_effect = sender.close.side_effect = lambda: self.assertTrue(
            backends._FORK_LOCK.locked()
        )
        receiver.recv.return_value = BackendResult("mock", True, {})
        child.is_alive.return_value = True
        with (
            patch.object(backends.multiprocessing, "get_context", return_value=ctx),
            patch.object(os, "killpg") as kill,
        ):
            result = constant({}).run(
                "mock",
                Path.cwd(),
                answer_filename="answer.json",
                contract=TaskContract(),
                deadline_monotonic=time.monotonic() + 60,
            )
        self.assertTrue(result.success)
        self.assertEqual(child.join.call_args_list[0].kwargs, {"timeout": 1.0})
        kill.assert_called_once()

    def test_process_group_timeout_stops_descendant(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            child = 'import time; time.sleep(.6); open("late", "w").close()'
            cmd = [
                sys.executable,
                "-c",
                (
                    "import subprocess,sys,time; "
                    f'subprocess.Popen([sys.executable, "-c", {child!r}]); time.sleep(5)'
                ),
            ]
            rc, _, timeout = backends.run_process(cmd, cwd=ws, env={"HOME": tmp}, timeout=0.2)
            self.assertTrue(timeout)
            self.assertNotEqual(rc, 0)
            time.sleep(0.6)
            self.assertFalse((ws / "late").exists())


class CLITests(unittest.TestCase):
    def test_verified_arm_adds_only_field_verification(self):
        arms = cli._arm_specs(["verified:one", "full:one"])
        self.assertFalse(HarnessConfig().enable_field_verification)
        self.assertEqual(arms["verified:one"], {**arms["full:one"], "enable_field_verification": True})

    def test_help_without_site_packages(self):
        p = subprocess.run(
            [sys.executable, "-B", "-S", "-m", "kusudama", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        for cmd in ("verify-vision", "ablate", "run"):
            self.assertIn(cmd, p.stdout)

    def test_vision_report_boolean_and_rescued_panel_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data/pic.png").touch()
            write(
                root / "vision.json",
                [{"backend": "one", "vision_verified": "false"}, {"backend": "two", "vision_verified": True}],
            )
            write(
                root / "eval.json",
                {
                    "id": "task_id",
                    "task": TASK,
                    "grader": {"type": "numeric_tolerance", "ground_truth": {"x": 1}},
                },
            )

            def backend(name, **kw):
                if name == "one":
                    return constant(BackendResult("one", error="slice timeout", timed_out=True))
                return constant(BackendResult("two", True, {"x": 1}))

            with patch.object(harness, "make_backend", backend):
                for name, accepted in [("one", False), ("two", True)]:
                    cli.main(
                        [
                            "run",
                            "--eval",
                            str(root / "eval.json"),
                            "--out",
                            str(root / "run.json"),
                            "--backend",
                            name,
                            "--vision-report",
                            str(root / "vision.json"),
                            "--timeout",
                            "60",
                        ]
                    )
                    out = json.loads((root / "run.json").read_text())
                    self.assertEqual(bool(out["answer"]), accepted)
                (root / "data/pic.png").unlink()
                write(root / "manifest.json", ["eval.json"])
                report = cli.ablate(
                    root / "manifest.json",
                    {"panel": {"mode": "panel", "primary_backend": "one", "secondary_backend": "two"}},
                    root / "out",
                    timeout=60,
                    repeats=1,
                )
            (row,) = report["runs"]
            self.assertEqual(row["score"], 1.0)
            out = json.loads((root / "out/runs" / row["run_id"] / "result.json").read_text())
            self.assertEqual(out["metadata"]["resolution"], "single_valid")
            self.assertNotIn("enable_field_verification", out["config"])

    def test_exact_sign_test_and_single_task_interval(self):
        rows = [
            {
                "arm": arm,
                "task_id": i,
                "repeat": 0,
                "score": float(arm == "b"),
                "toolkit_used": False,
                "timed_out": False,
                "duration_s": 1.0,
                "cost_usd": None,
            }
            for arm in "ab"
            for i in range(4)
        ]
        summary = cli._summaries(rows, ["a", "b"])["b"]
        self.assertEqual((summary["w2r"], summary["r2w"], summary["sign_test_p"]), (4, 0, 0.125))
        self.assertIsNone(summary["total_cost_usd"])
        self.assertIsNone(cli._summaries(rows[:1], ["a"])["a"]["ci95"])

    def test_paired_ablation_including_unknown_pass_and_tainted_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            entries = []
            for i in range(5):
                file = f"t{i}.json"
                write(
                    root / file,
                    {
                        "id": f"id_{i}",
                        "task": f"number {i}",
                        "data_dir": "data",
                        "grader": {"type": "multiple_choice", "correct_answer": "A"},
                    },
                )
                entries.append({"eval_path": file, "data_dir": "data"})
            write(root / "manifest.json", {"tasks": entries})

            def solver(prompt, ws, *args):
                i = int(prompt.split("number ")[1][0])
                enabled = (ws / "pharma_toolkit.py").exists()
                right = i in ([1, 2, 3, 4] if enabled else [0])
                return BackendResult(
                    "mock",
                    True,
                    {"answer": "A" if right else "B", "number": i},
                    cost_usd=0.5,
                    audit={"tainted": i == 4, "toolkit_used": enabled},
                    timed_out=i == 4,
                )

            real = cli.grade_answer

            def grade(answer, spec):
                if answer["number"] == 3:
                    return GraderResult(None, 1.0, {}, "indeterminate", answer)
                return real(answer, spec)

            with (
                patch.object(harness, "make_backend", return_value=CallableBackend(solver)),
                patch.object(cli, "grade_answer", grade),
            ):
                self.assertEqual(
                    cli.main(
                        [
                            "ablate",
                            "--manifest",
                            str(root / "manifest.json"),
                            "--arms",
                            "baseline",
                            "toolkit",
                            "--out-dir",
                            str(root / "reports"),
                            "--repeats",
                            "2",
                        ]
                    ),
                    0,
                )
            report = json.loads((root / "reports/ablation_report.json").read_text())
            r = report["arms"]["toolkit"]
            self.assertEqual((r["task_pass_rate"], r["w2r"], r["r2w"], r["sign_test_p"]), (0.4, 4, 2, 1.0))
            self.assertAlmostEqual(r["ci95"][1], 0.4 + 2.776445105 * (0.3 / 5) ** 0.5, places=7)
            self.assertEqual((r["total_cost_usd"], r["timeout_count"], r["toolkit_call_rate"]), (5.0, 2, 1.0))
            ids = {r["run_id"] for r in report["runs"]}
            self.assertEqual(len(ids), 20)
            self.assertTrue(all((root / "reports/runs" / i / "result.json").is_file() for i in ids))
            self.assertIn("W2R", (root / "reports/ablation_report.md").read_text())


class ParallelPanelTests(unittest.TestCase):
    def test_panel_parallel_and_clean_secondary_rescue_not_timed_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            (data / "values.csv").write_text("x\n1\n")
            stamp_dir = Path(tmp) / "stamps"
            stamp_dir.mkdir()

            def primary(prompt, ws, fn, rem):
                (stamp_dir / "p_start").write_text(str(time.monotonic()))
                time.sleep(0.2)
                return BackendResult("p", False, None, timed_out=True, error="slice timeout")

            def secondary(prompt, ws, fn, rem):
                (stamp_dir / "s_start").write_text(str(time.monotonic()))
                time.sleep(0.2)
                return BackendResult("s", True, {"count": 7}, timed_out=False)

            cfg = HarnessConfig(
                mode="panel",
                primary_backend="p",
                secondary_backend="s",
                adjudicator_backend="p",
                total_timeout_s=30,
                contract_reserve_s=5,
                min_step_s=1,
            )
            prompt = 'Return EXACTLY:\n\n<EVAL_ANSWER>\n{"count": <int>}\n</EVAL_ANSWER>'
            out = harness.KusudamaHarness(
                cfg,
                backends={"p": CallableBackend(primary, name="p"), "s": CallableBackend(secondary, name="s")},
            ).run(prompt, data)
            self.assertEqual(out["answer"], {"count": 7})
            self.assertEqual(out["metadata"]["resolution"], "single_valid")
            self.assertTrue(out["metadata"]["any_call_timed_out"])
            self.assertFalse(out["metadata"]["timed_out"])
            self.assertIsNone(out["metadata"]["error"])
            self.assertIn("slice timeout", [c["error"] for c in out["metadata"]["calls"]])
            # Both workers started within 0.15s of each other (parallel, not sequential 0.2s + 0.2s).
            p_start = float((stamp_dir / "p_start").read_text())
            s_start = float((stamp_dir / "s_start").read_text())
            self.assertLess(abs(p_start - s_start), 0.15)
