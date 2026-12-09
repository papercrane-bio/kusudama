"""Tests for kusudama MCP server, cross-agent plugin emitter, CLI extensions, and TUI."""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kusudama import backends, cli, harbor_agent, harness, mcp_server, plugin

try:
    from kusudama import tui

    HAS_TEXTUAL = True
except ModuleNotFoundError:
    HAS_TEXTUAL = False


PROMPT = (
    "Analyze assay.csv and return your answer inside:\n"
    '<EVAL_ANSWER>\n{"hit": "<string>", "count": <int>}\n</EVAL_ANSWER>\n'
)


def _make_sample_workspace(root: Path) -> tuple[Path, Path, Path]:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "assay.csv").write_text("compound,ic50_nm\nCMP_A,12.5\nCMP_B,840.0\n", encoding="utf-8")
    eval_file = root / "eval.json"
    eval_file.write_text(
        json.dumps(
            {
                "id": "demo_assay_01",
                "task": PROMPT,
                "data_dir": "data",
                "grader": {
                    "type": "all_of",
                    "config": {
                        "children": [
                            {"type": "multiple_choice", "config": {"answer_field": "hit", "correct_answer": "CMP_A"}},
                            {
                                "type": "numeric_tolerance",
                                "config": {"ground_truth": {"count": 1}, "tolerances": {"count": {"type": "absolute", "value": 0}}},
                            },
                        ]
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"tasks": [{"eval_path": "eval.json"}]}), encoding="utf-8")
    return data_dir, eval_file, manifest


class McpServerTests(unittest.TestCase):
    def test_protocol_handshake_and_edge_cases(self):
        init = mcp_server.handle_message(
            {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
        )
        self.assertEqual(init["id"], 0)
        self.assertEqual(init["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(init["result"]["serverInfo"]["name"], mcp_server.SERVER_NAME)

        # Unhashable protocolVersion must not raise TypeError.
        init_bad_ver = mcp_server.handle_message(
            {"jsonrpc": "2.0", "id": "req-1", "method": "initialize", "params": {"protocolVersion": []}}
        )
        self.assertEqual(init_bad_ver["result"]["protocolVersion"], mcp_server.DEFAULT_PROTOCOL_VERSION)

        self.assertIsNone(mcp_server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertEqual(mcp_server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"], {})

        # Non-dict params and invalid id types return standard JSON-RPC errors.
        bad_params = mcp_server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "ping", "params": []})
        self.assertEqual(bad_params["error"]["code"], -32602)
        bad_id = mcp_server.handle_message({"jsonrpc": "2.0", "id": True, "method": "ping"})
        self.assertEqual(bad_id["error"]["code"], -32600)
        self.assertIsNone(bad_id["id"])
        unknown_method = mcp_server.handle_message({"jsonrpc": "2.0", "id": 4, "method": "nope"})
        self.assertEqual(unknown_method["error"]["code"], -32601)
        unknown_tool = mcp_server.handle_message(
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "no_such_tool"}}
        )
        self.assertEqual(unknown_tool["error"]["code"], -32602)
        self.assertEqual(unknown_tool["error"]["message"], "unknown tool: no_such_tool")
        missing_res = mcp_server.handle_message(
            {"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {"uri": "kusudama://missing"}}
        )
        self.assertEqual(missing_res["error"]["code"], -32002)
        bad_res = mcp_server.handle_message({"jsonrpc": "2.0", "id": 7, "method": "resources/read", "params": {}})
        self.assertEqual(bad_res["error"]["code"], -32602)

        listed = mcp_server.handle_message({"jsonrpc": "2.0", "id": 8, "method": "tools/list"})
        tools = listed["result"]["tools"]
        self.assertEqual(
            [t["name"] for t in tools],
            [
                "kusudama_inspect_workspace",
                "kusudama_parse_contract",
                "kusudama_validate_answer",
                "kusudama_grade_answer",
                "kusudama_toolkit_info",
            ],
        )
        for tool in tools:
            self.assertTrue(tool["annotations"]["readOnlyHint"])
            self.assertFalse(tool["annotations"]["destructiveHint"])

    def test_all_five_tools_and_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, _, _ = _make_sample_workspace(Path(tmp))
            inspect = mcp_server.call_tool(
                "kusudama_inspect_workspace",
                {"data_dir": str(data_dir), "include_hashes": True},
            )
            self.assertEqual(inspect["total_files"], 1)
            self.assertIn("assay.csv", inspect["hashes"])
            self.assertFalse(inspect["hashes_truncated"])

            capped = mcp_server.call_tool(
                "kusudama_inspect_workspace",
                {"data_dir": str(data_dir), "include_hashes": True, "max_hash_bytes": 5},
            )
            self.assertTrue(capped["hashes_truncated"])
            self.assertEqual(capped["hashes"], {})

            # Strict argument type checks reject bool ints, string bools, and falsy non-dicts.
            for bad_args in (
                [],
                "",
                {"data_dir": str(data_dir), "max_files": True},
                {"data_dir": str(data_dir), "max_hash_bytes": True},
                {"data_dir": str(data_dir), "include_hashes": "false"},
            ):
                with self.assertRaises(ValueError):
                    mcp_server.call_tool("kusudama_inspect_workspace", bad_args)

            parsed = mcp_server.call_tool("kusudama_parse_contract", {"task_prompt": PROMPT})
            self.assertEqual(parsed["format_kind"], "json_object")
            self.assertFalse(parsed["is_ambiguous"])
            self.assertEqual(sorted(parsed["required_keys"]), ["count", "hit"])

            good = mcp_server.call_tool(
                "kusudama_validate_answer",
                {"task_prompt": PROMPT, "answer": {"hit": "CMP_A", "count": 1}},
            )
            self.assertTrue(good["valid"])
            self.assertEqual(good["errors"], [])

            ambiguous = mcp_server.call_tool(
                "kusudama_validate_answer",
                {"task_prompt": "Summarize the experiment in plain prose.", "answer": {"note": "ok"}},
            )
            self.assertTrue(ambiguous["contract"]["is_ambiguous"])
            self.assertEqual(ambiguous["contract"]["format_kind"], "unknown")

            graded = mcp_server.call_tool(
                "kusudama_grade_answer",
                {
                    "answer": {"hit": "CMP_A", "count": 1},
                    "grader_spec": {
                        "type": "all_of",
                        "config": {
                            "children": [
                                {"type": "multiple_choice", "config": {"answer_field": "hit", "correct_answer": "CMP_A"}},
                                {
                                    "type": "numeric_tolerance",
                                    "config": {"ground_truth": {"count": 1}, "tolerances": {"count": {"type": "absolute", "value": 0}}},
                                },
                            ]
                        },
                    },
                },
            )
            self.assertTrue(graded["passed"])
            self.assertEqual(graded["score"], 1.0)

            multi_graded = mcp_server.call_tool(
                "kusudama_grade_answer",
                {
                    "answer": {"hit": "CMP_A", "count": 1},
                    "grader_spec": [
                        {"type": "multiple_choice", "config": {"answer_field": "hit", "correct_answer": "CMP_A"}},
                        {
                            "type": "numeric_tolerance",
                            "config": {"ground_truth": {"count": 1}, "tolerances": {"count": {"type": "absolute", "value": 0}}},
                        },
                    ],
                },
            )
            self.assertTrue(multi_graded["passed"])
            self.assertEqual(multi_graded["score"], 1.0)
            with self.assertRaises(ValueError):
                mcp_server.call_tool("kusudama_grade_answer", {"answer": {}, "grader_spec": []})

            tk_list = mcp_server.call_tool("kusudama_toolkit_info", {})
            self.assertEqual(tk_list["count"], 9)
            for fn in tk_list["functions"]:
                self.assertIn(")", fn["signature"])
                self.assertFalse(fn["signature"].endswith("("))
            tk_one = mcp_server.call_tool("kusudama_toolkit_info", {"function_name": "unbound_exposure"})
            self.assertIn("def unbound_exposure", tk_one["source"])

            res_list = mcp_server.handle_message({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})
            uris = [r["uri"] for r in res_list["result"]["resources"]]
            self.assertIn("kusudama://toolkit.py", uris)
            self.assertIn("kusudama://docs/architecture", uris)
            res_read = mcp_server.handle_message(
                {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "kusudama://toolkit.py"}}
            )
            self.assertIn("def unbound_exposure", res_read["result"]["contents"][0]["text"])

    def test_security_guards_and_stdio_robustness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_dir = root / "real"
            real_dir.mkdir()
            link = root / "link"
            link.symlink_to(real_dir)
            fake_home = root / "home"
            hidden_dir = fake_home / ".secret"
            hidden_dir.mkdir(parents=True)
            allowed_root = root / "allowed"
            allowed_root.mkdir()
            outside = root / "outside"
            outside.mkdir()

            with patch.object(Path, "home", return_value=fake_home):
                for bad in (str(link), "/", str(fake_home), str(fake_home.parent), str(hidden_dir), str(root / "missing")):
                    with self.assertRaises(ValueError):
                        mcp_server.call_tool("kusudama_inspect_workspace", {"data_dir": bad})
                with self.assertRaises(ValueError):
                    mcp_server.call_tool(
                        "kusudama_inspect_workspace", {"data_dir": str(outside)}, allowed_roots=(allowed_root,)
                    )

        # Hidden descendants are skipped before max_files and image_count caps.
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, _, _ = _make_sample_workspace(Path(tmp))
            secret_dir = data_dir / ".git"
            secret_dir.mkdir()
            for i in range(105):
                (secret_dir / f"obj_{i:03d}.txt").write_text("hidden", encoding="utf-8")
            for i in range(60):
                (data_dir / f"img_{i:02d}.png").write_bytes(b"not-a-real-png")
            rep = mcp_server.call_tool(
                "kusudama_inspect_workspace",
                {"data_dir": str(data_dir), "max_files": 10, "include_hashes": True},
            )
            paths_seen = [f["path"] for f in rep["files"]]
            self.assertIn("assay.csv", paths_seen)
            self.assertFalse(any(p.startswith(".git") for p in paths_seen))
            self.assertEqual(rep["image_count"], 60)
            self.assertEqual(len(rep["image_files"]), 50)
            self.assertFalse(any(k.startswith(".git") for k in rep["hashes"]))

        # Reject invalid UTF-8, NaN id, 1e999, deep nesting, huge ints, and isolate stray stdout prints.
        deep = b'{"jsonrpc":"2.0","id":4,"method":"ping","params":' + (b"[" * 1200) + (b"]" * 1200) + b"}\n"
        huge_int = b'{"jsonrpc":"2.0","id":5,"method":"ping","params":{"n":' + (b"9" * 5000) + b"}}\n"
        raw_in = io.BytesIO(
            b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
            b"\xff\xfe\n"
            b'{"jsonrpc":"2.0","id":NaN,"method":"ping"}\n'
            b'{"jsonrpc":"2.0","id":2,"method":"ping","params":{"x":1e999}}\n'
            + deep
            + huge_int
            + b'{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"kusudama_toolkit_info","arguments":{}}}\n'
        )
        out_buf = io.StringIO()
        real_call = mcp_server.call_tool

        def noisy_call(name, arguments, **kw):
            print("NOISY STDOUT LEAK")
            return real_call(name, arguments, **kw)

        with patch.object(mcp_server, "call_tool", noisy_call):
            rc = mcp_server.serve_stdio(stdin=raw_in, stdout=out_buf)
        self.assertEqual(rc, 0)
        lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 7)
        self.assertEqual(lines[0]["id"], 1)
        for err_idx in (1, 2, 3, 5):
            self.assertEqual(lines[err_idx]["error"]["code"], -32700)
        self.assertIn(lines[4]["error"]["code"], (-32700, -32602))
        self.assertEqual(lines[6]["id"], 3)
        self.assertFalse(lines[6]["result"]["isError"])

    def test_live_stdio_subprocess_mcp_and_audit_taint(self):
        repo_root = str(Path(__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONPATH": repo_root}
        payload = (
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "kusudama", "mcp"],
            input=payload,
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=True,
        )
        replies = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in replies], [1, 2])
        self.assertEqual(len(replies[1]["result"]["tools"]), 5)

        # Solver invoking kusudama_* MCP tools (directly or via server arg) is tainted; venv path is not.
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            log1 = json.dumps({"type": "tool_use", "name": "mcp__kusudama__kusudama_toolkit_info", "input": {}})
            log2 = json.dumps({"type": "mcp_tool_call", "name": "call_mcp_tool", "arguments": {"ServerName": "kusudama", "ToolName": "inspect"}})
            log_ok = json.dumps({"type": "tool_use", "name": "bash", "input": {"command": "/Users/x/.local/share/kusudama-venv/bin/python -c 1"}})
            self.assertTrue(backends.audit_event_log(log1, staged_ws=ws)["tainted"])
            self.assertTrue(backends.audit_event_log(log2, staged_ws=ws)["tainted"])
            for log in (log1, log2):
                for former_name in ("orizuru", "txbench"):
                    old_log = log.replace("kusudama", former_name)
                    self.assertTrue(backends.audit_event_log(old_log, staged_ws=ws)["tainted"])
            self.assertFalse(backends.audit_event_log(log_ok, staged_ws=ws)["tainted"])


class PluginAndCliTests(unittest.TestCase):
    def test_all_targets_preserve_venv_symlinks_and_refuse_bad_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_py = root / "base_python"
            base_py.write_text("#!/bin/sh\n", encoding="utf-8")
            base_py.chmod(base_py.stat().st_mode | stat.S_IXUSR)
            venv_py = root / "myvenv" / "bin" / "python"
            venv_py.parent.mkdir(parents=True)
            venv_py.symlink_to(base_py)
            self.assertEqual(plugin.resolve_python_bin(str(venv_py)), os.path.abspath(str(venv_py)))

            notes = root / "notes.txt"
            notes.write_text("not executable", encoding="utf-8")
            for bad_py in ("", "   ", str(notes), str(root / "missing")):
                with self.assertRaises(ValueError):
                    plugin.resolve_python_bin(bad_py)

            for target in plugin.TARGETS:
                dest = root / target
                res = plugin.install_plugin(target, dest_dir=dest, python_bin=str(venv_py))
                self.assertEqual(res["target"], target)
                self.assertTrue(res["files"])
                for written in res["files"]:
                    self.assertTrue(Path(written).is_file())

            mcp_cfg = json.loads((root / "mcp-json/mcp_config.json").read_text(encoding="utf-8"))
            entry = mcp_cfg["mcpServers"][mcp_server.SERVER_NAME]
            self.assertEqual(entry["command"], os.path.abspath(str(venv_py)))
            self.assertEqual(entry["args"], ["-B", "-m", "kusudama", "mcp"])
            self.assertTrue(Path(entry["env"]["PYTHONPATH"]).is_dir())

            # Space-bearing paths are shell-quoted in SKILL.md.
            spaced = root / "my repo"
            spaced.mkdir()
            skill_text = plugin.render_skill_md(python_bin=str(venv_py), repo_root=spaced)
            self.assertIn(f"PYTHONPATH='{spaced}'", skill_text)

            claude_manifest = json.loads((root / "claude/.claude-plugin/plugin.json").read_text(encoding="utf-8"))
            self.assertEqual(claude_manifest["skills"], ["./skills/"])
            self.assertIn(mcp_server.SERVER_NAME, claude_manifest["mcpServers"])

            preview = plugin.install_plugin("codex", dest_dir=root / "dry", python_bin=str(venv_py), dry_run=True)
            self.assertFalse((root / "dry").exists())
            self.assertIn("SKILL.md", preview["files"])
            self.assertIn("codex-mcp-snippet.toml", preview["files"])

            sym = root / "sym"
            sym.symlink_to(root / "claude")
            with self.assertRaises(ValueError):
                plugin.install_plugin("claude", dest_dir=sym, python_bin=str(venv_py))

    def test_cli_prompt_file_validation_and_install_plugin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, _, _ = _make_sample_workspace(root)
            pf = root / "prompt.txt"
            pf.write_text(PROMPT, encoding="utf-8")
            out_file = root / "run.json"
            fake_backend = backends.CallableBackend(lambda *_: {"hit": "CMP_A", "count": 1}, name="fake")
            with patch.object(harness, "make_backend", return_value=fake_backend):
                rc = cli.main(
                    [
                        "run",
                        "--prompt-file",
                        str(pf),
                        "--data-dir",
                        str(data_dir),
                        "--eval-id",
                        "demo_assay_01",
                        "--backend",
                        "fake",
                        "--no-strict-vision-gate",
                        "--field-verification",
                        "--timeout",
                        "60",
                        "--out",
                        str(out_file),
                    ]
                )
            self.assertEqual(rc, 0)
            report = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(report["answer"], {"hit": "CMP_A", "count": 1})
            self.assertTrue(report["metadata"]["enable_field_verification"])

            for bad_argv in (
                ["run", "--prompt", "   ", "--data-dir", str(data_dir), "--timeout", "60"],
                ["run", "--prompt-file", str(root / "missing.txt"), "--data-dir", str(data_dir), "--timeout", "60"],
                ["run", "--prompt", PROMPT, "--data-dir", str(data_dir), "--timeout", "0"],
            ):
                with self.assertRaises(ValueError):
                    cli.main(bad_argv)

            buf = io.StringIO()
            with patch.object(sys, "stdout", buf):
                rc2 = cli.main(["install-plugin", "--target", "mcp-json", "--dry-run", "--python", sys.executable])
            self.assertEqual(rc2, 0)
            self.assertTrue(json.loads(buf.getvalue())["dry_run"])

    def test_cli_ablate_plural_graders_and_python_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_sample_workspace(root)
            multi_eval = root / "multi_eval.json"
            multi_eval.write_text(
                json.dumps(
                    {
                        "id": "multi_grader_demo",
                        "task": PROMPT,
                        "data_dir": "data",
                        "graders": [
                            {"type": "multiple_choice", "config": {"answer_field": "hit", "correct_answer": "CMP_A"}},
                            {
                                "type": "numeric_tolerance",
                                "config": {
                                    "ground_truth": {"count": 1},
                                    "tolerances": {"count": {"type": "absolute", "value": 0}},
                                },
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            multi_manifest = root / "multi_manifest.json"
            multi_manifest.write_text(json.dumps({"tasks": [{"eval_path": "multi_eval.json"}]}), encoding="utf-8")
            prompt_capture = root / "seen_prompt.txt"

            def multi_solver(prompt, ws, *args):
                prompt_capture.write_text(prompt, encoding="utf-8")
                return backends.BackendResult(
                    "mock", True, {"hit": "CMP_A", "count": 1}, audit={"audit_available": True}
                )

            with patch.object(harness, "make_backend", return_value=backends.CallableBackend(multi_solver)):
                rc = cli.main(
                    [
                        "ablate",
                        "--manifest",
                        str(multi_manifest),
                        "--arms",
                        "recon",
                        "--python",
                        "/usr/bin/python3",
                        "--out-dir",
                        str(root / "multi_out"),
                    ]
                )
            self.assertEqual(rc, 0)
            rep = json.loads((root / "multi_out/ablation_report.json").read_text())
            self.assertEqual(rep["arms"]["recon"]["task_pass_rate"], 1.0)
            self.assertIn("/usr/bin/python3", prompt_capture.read_text(encoding="utf-8"))

            # Preflight must reject a manifest with a missing grader before any solver call.
            bad_eval = root / "bad_eval.json"
            bad_eval.write_text(json.dumps({"id": "bad", "task": PROMPT, "data_dir": "data"}), encoding="utf-8")
            bad_manifest = root / "bad_manifest.json"
            bad_manifest.write_text(json.dumps({"tasks": [{"eval_path": "bad_eval.json"}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                cli.ablate(bad_manifest, {"recon": {}}, root / "bad_out", timeout=60, repeats=1)
            with self.assertRaises(ValueError):
                cli.ablate(
                    multi_manifest, {"recon": {}}, root / "bad_py_out", timeout=60, repeats=1, python_bin="/nope/py"
                )


@unittest.skipUnless(HAS_TEXTUAL, "textual not installed")
class TuiClickThroughTests(unittest.IsolatedAsyncioTestCase):
    async def test_css_selectors_and_results_strict_verdicts(self):
        self.assertIn("ListItem.-highlight", tui.KusudamaApp.CSS)
        self.assertNotIn("ListItem.--highlight", tui.KusudamaApp.CSS)
        self.assertIn("Tabs:focus Tab.-active", tui.KusudamaApp.CSS)
        self.assertIn("Input > .input--placeholder", tui.KusudamaApp.CSS)

        # Saved ablation record with score=0.0 and grade.passed=True must load as fail; summary files skipped.
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            (rdir / "ablation_report.json").write_text(json.dumps({"baseline": "b", "arms": {}}), encoding="utf-8")
            (rdir / "run_tainted.json").write_text(
                json.dumps(
                    {
                        "arm": "full",
                        "task_id": "t1",
                        "score": 0.0,
                        "tainted": True,
                        "grade": {"passed": True, "reasoning": "raw pass"},
                        "answer": {"hit": "CMP_A"},
                    }
                ),
                encoding="utf-8",
            )
            entries, _ = tui.load_source(results_dir=rdir)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].status, "fail")
            self.assertIn("verdict: fail", tui.format_result_summary(entries[0].result))

            # Plural graders[] eval loads and grades cleanly in TUI helper.
            multi_eval = rdir / "plural_eval.json"
            (rdir / "data").mkdir()
            multi_eval.write_text(
                json.dumps(
                    {
                        "id": "plural_tui",
                        "task": PROMPT,
                        "data_dir": "data",
                        "graders": [
                            {"type": "multiple_choice", "config": {"answer_field": "hit", "correct_answer": "CMP_A"}},
                            {"type": "numeric_tolerance", "config": {"ground_truth": {"count": 1}}},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loaded_plural, _ = tui.load_source(eval_path=multi_eval)
            passed, grade_obj = tui._evaluate_run_pass(
                {"answer": {"hit": "CMP_A", "count": 1}, "metadata": {}}, loaded_plural[0].grader
            )
            self.assertTrue(passed)
            self.assertTrue(grade_obj["passed"])

    async def test_empty_state_modal_theme_responsive_inspection_and_data_dir_prefill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, _, manifest = _make_sample_workspace(root)

            # Passing --data-dir alone pre-fills the input without throwing.
            prefill_app = tui.KusudamaApp(data_dir=data_dir)
            async with prefill_app.run_test(size=(140, 40)) as pilot:
                await pilot.pause()
                self.assertEqual(prefill_app.query_one("#input-data-dir").value, str(data_dir))

            app = tui.KusudamaApp()
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause()
                self.assertTrue(app.query_one("#rail-empty").display)
                self.assertFalse(app.query_one("#task-list").display)
                self.assertIn("wide", app.query_one("#workspace").classes)
                self.assertEqual(app.theme, "kusudama-night")
                self.assertTrue(app.query_one("#btn-validate").disabled)

                await pilot.click("#btn-theme")
                await pilot.pause()
                self.assertEqual(app.theme, "kusudama-paper")
                await pilot.press("t")
                await pilot.pause()
                self.assertEqual(app.theme, "kusudama-night")

                # Critic checkbox toggles secondary backend panel visibility even in single mode.
                self.assertFalse(app.query_one("#panel-row").display)
                await pilot.click("#chk-critic")
                await pilot.pause()
                self.assertTrue(app.query_one("#panel-row").display)
                await pilot.click("#chk-critic")
                await pilot.pause()
                self.assertFalse(app.query_one("#panel-row").display)

                await pilot.click("#btn-empty-open")
                await pilot.pause()
                self.assertIsInstance(app.screen, tui.OpenSourceModal)
                await pilot.click("#modal-submit")
                await pilot.pause()
                self.assertIn("error:", str(app.screen.query_one("#modal-error").render()))
                await pilot.press("escape")
                await pilot.pause()
                self.assertNotIsInstance(app.screen, tui.OpenSourceModal)

                await pilot.click("#btn-open")
                await pilot.pause()
                app.screen.query_one("#modal-path").value = str(manifest)
                await pilot.click("#modal-submit")
                await pilot.pause()
                self.assertEqual(len(app.tasks), 1)
                self.assertEqual(app.tasks[0].task_id, "demo_assay_01")

                # Real recon keys render extension and column count.
                await pilot.press("2")
                await pilot.pause()
                data_text = str(app.query_one("#data-output").render())
                self.assertIn("assay.csv (.csv", data_text)
                self.assertIn("2 cols", data_text)
                self.assertIn("format: json_object", data_text)
                self.assertNotIn("—", data_text)

                # Invalid data dirs (root '/' and unknown ~user) report inline error without crashing.
                await pilot.press("1")
                await pilot.pause()
                app.query_one("#input-data-dir").value = "/"
                await pilot.press("2")
                await pilot.pause()
                self.assertIn("error:", str(app.query_one("#data-output").render()))
                await pilot.press("1")
                await pilot.pause()
                app.query_one("#input-data-dir").value = "~nonexistent_kusudama_user_xyz/data"
                await pilot.press("2")
                await pilot.pause()
                self.assertIn("error:", str(app.query_one("#data-output").render()))

                await pilot.click("#btn-new-task")
                await pilot.pause()
                self.assertEqual(app.query_one("#tabs").active, "tab-run")
                self.assertIsNone(app._last_result)
                self.assertTrue(app.query_one("#btn-validate").disabled)

                await pilot.click("#btn-run")
                await pilot.pause()
                self.assertIn("error:", str(app.query_one("#status-banner").render()))

                await pilot.resize_terminal(80, 24)
                await pilot.pause()
                self.assertIn("narrow", app.query_one("#workspace").classes)

                for widget_id in ("#brand", "#source-label", "#status-banner", "#keybar"):
                    self.assertNotIn("—", str(app.query_one(widget_id).render()))

    async def test_run_edited_midrun_switch_vision_and_grandchild_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir, eval_file, _ = _make_sample_workspace(root)
            eval2 = root / "eval2.json"
            eval2.write_text(
                json.dumps({"id": "task_two", "task": PROMPT, "data_dir": "data"}), encoding="utf-8"
            )
            manifest2 = root / "manifest2.json"
            manifest2.write_text(json.dumps({"tasks": ["eval.json", "eval2.json"]}), encoding="utf-8")

            seen_cmds: list[list[str]] = []

            async def fake_runner(cmd: list[str], out_file: Path) -> tuple[int, str]:
                seen_cmds.append(list(cmd))
                if "verify-vision" in cmd:
                    out_file.write_text(
                        json.dumps(
                            [
                                {
                                    "backend": "claude",
                                    "model_seen": "claude-sonnet",
                                    "vision_verified": True,
                                    "duration_s": 5.5,
                                    "reason": "matched",
                                },
                                {
                                    "backend": "codex",
                                    "model_seen": "codex-default",
                                    "vision_verified": False,
                                    "duration_s": 8.0,
                                    "reason": "wrong digit",
                                },
                            ]
                        ),
                        encoding="utf-8",
                    )
                    return 0, ""
                await asyncio.sleep(0.05)
                out_file.write_text(
                    json.dumps(
                        {
                            "answer": {"hit": "CMP_A", "count": 1},
                            "metadata": {
                                "duration_s": 4.2,
                                "cost_usd": 0.05,
                                "tainted": False,
                                "data_integrity_ok": True,
                                "timed_out": False,
                                "resolution": "primary",
                                "prompt_version": "v3",
                                "calls": [
                                    {
                                        "role": "primary",
                                        "backend_name": "claude",
                                        "model_seen": "claude-sonnet",
                                        "audit_available": True,
                                        "duration_s": 4.0,
                                    }
                                ],
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                return 0, ""

            app = tui.KusudamaApp(manifest=manifest2, command_runner=fake_runner)
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause()
                # Vision probe shows failure reason and stores verified backend in vision report.
                await pilot.click("#btn-vision")
                await asyncio.sleep(0.05)
                await pilot.pause()
                vtext = str(app.query_one("#result-output").render())
                self.assertIn("wrong digit", vtext)
                self.assertIsNotNone(app._vision_report_path)
                merged = json.loads(app._vision_report_path.read_text(encoding="utf-8"))
                verified_names = {r["backend"] for r in merged if r.get("vision_verified")}
                self.assertEqual(verified_names, {"claude"})

                # Start task 0, switch to task 1 mid-flight: task 0 gets graded pass without overwriting task 1 view.
                await pilot.press("1")
                await pilot.pause()
                await pilot.click("#btn-run")
                app._select_task(1)
                await asyncio.sleep(0.12)
                await pilot.pause()
                self.assertEqual(app.tasks[0].status, "pass")
                self.assertEqual(app.tasks[1].status, "ready")
                self.assertIsNone(app._last_result)
                self.assertIn("--vision-report", seen_cmds[-1])

                # Validate button writes to #result-note without erasing #result-output.
                app._select_task(0)
                await pilot.pause()
                await pilot.click("#btn-validate")
                await pilot.pause()
                self.assertIn("contract validation: valid", str(app.query_one("#result-note").render()))
                self.assertIn("verdict: pass", str(app.query_one("#result-output").render()))

                # Editing prompt on active task switches to --prompt-file + --eval-id (spec_id) and skips original grader.
                await pilot.press("1")
                await pilot.pause()
                app.query_one("#input-prompt").load_text(PROMPT + "\nExtra note.")
                await pilot.click("#btn-run")
                await asyncio.sleep(0.12)
                await pilot.pause()
                self.assertIn("--prompt-file", seen_cmds[-1])
                self.assertIn("--eval-id", seen_cmds[-1])
                self.assertIn("custom run complete", str(app.query_one("#status-banner").render()))

                # Fresh custom task (active_index=None) displays ungraded result on the result tab.
                await pilot.click("#btn-new-task")
                await pilot.pause()
                app.query_one("#input-prompt").load_text(PROMPT)
                app.query_one("#input-data-dir").value = str(data_dir)
                await pilot.click("#btn-run")
                await asyncio.sleep(0.12)
                await pilot.pause()
                self.assertIn("verdict: ungraded", str(app.query_one("#result-output").render()))

            # Real detached-session grandchild that IGNORES SIGTERM is still killed via non-daemon SIGKILL.
            pid_file = root / "grandchild.pid"
            grandchild_py = root / "grandchild.py"
            grandchild_py.write_text(
                "import os, pathlib, signal, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            cli_driver = root / "cli_driver.py"
            cli_driver.write_text(
                "import os, pathlib, sys\n"
                "from unittest.mock import patch\n"
                "from kusudama import backends, cli, harness\n"
                "class SlowBackend:\n"
                "    name = 'slow'\n"
                "    def run(self, *a, **kw):\n"
                f"        backends.run_process([sys.executable, {str(grandchild_py)!r}], cwd=pathlib.Path({str(root)!r}), env=dict(os.environ), timeout=30)\n"
                "        return backends.BackendResult('slow', False)\n"
                "with patch.object(harness, 'make_backend', return_value=SlowBackend()):\n"
                f"    sys.exit(cli.main(['run', '--eval', {str(eval_file)!r}, '--backend', 'slow', '--no-strict-vision-gate', '--timeout', '60']))\n",
                encoding="utf-8",
            )
            env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
            with subprocess.Popen(
                [sys.executable, "-B", str(cli_driver)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                env=env,
            ) as proc:
                for _ in range(60):
                    if pid_file.is_file() and pid_file.read_text().strip().isdigit():
                        break
                    await asyncio.sleep(0.05)
                self.assertTrue(pid_file.is_file())
                grandchild_pid = int(pid_file.read_text().strip())
                os.killpg(proc.pid, signal.SIGTERM)
                rc = proc.wait(timeout=5)
                self.assertEqual(rc, 143)
            await asyncio.sleep(0.35)
            with self.assertRaises(ProcessLookupError):
                os.kill(grandchild_pid, 0)


class HarborAdapterTests(unittest.IsolatedAsyncioTestCase):
    def test_build_harbor_instruction_preserves_original_and_parses_recon(self):
        base = "Analyze /app/data/assay.csv and write /app/answer.txt."
        self.assertEqual(harbor_agent.build_harbor_instruction(base), base)

        self.assertEqual(
            harbor_agent.build_harbor_instruction(base, enable_field_verification=True),
            base + "\n\n" + harbor_agent.FIELD_VERIFICATION,
        )

        enriched = harbor_agent.build_harbor_instruction(
            PROMPT,
            recon_report={"total_files": 2, "image_count": 0},
            toolkit_dir=harbor_agent.REMOTE_KUSUDAMA_DIR,
            enable_checklists=True,
        )
        self.assertTrue(enriched.startswith(PROMPT.rstrip()))
        self.assertIn("total_files", enriched)
        self.assertIn("Parsed <EVAL_ANSWER> fields", enriched)
        self.assertIn("pharma_toolkit", enriched)
        self.assertIn(harbor_agent.REMOTE_KUSUDAMA_DIR, enriched)
        self.assertIn("Advisory checks", enriched)

        self.assertEqual(
            harbor_agent._parse_recon_stdout('noise\n{"total_files": 3, "files": []}\n'),
            {"total_files": 3, "files": []},
        )
        self.assertIsNone(harbor_agent._parse_recon_stdout("not json"))
        self.assertIsNone(harbor_agent._parse_recon_stdout('{"other": 1}'))

        # Execute the generated remote recon command end-to-end against real files.
        pkg_dir = str(Path(harbor_agent.__file__).resolve().parent)
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            (troot / "assay.csv").write_text("x,y\n1,2\n", encoding="utf-8")
            for mode in ("auto", str(troot)):
                cmd = harbor_agent._recon_command(mode, remote_dir=pkg_dir)
                proc = subprocess.run(cmd, shell=True, cwd=str(troot), capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                parsed = harbor_agent._parse_recon_stdout(proc.stdout)
                self.assertIsNotNone(parsed)
                self.assertEqual(parsed["total_files"], 1)
                self.assertTrue(parsed["has_tables"])
                self.assertIn("recon_root", parsed)
            # auto mode from '/' must never walk the filesystem root.
            root_proc = subprocess.run(
                harbor_agent._recon_command("auto", remote_dir=pkg_dir),
                shell=True,
                cwd="/",
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(root_proc.returncode, 0, root_proc.stderr)
            root_parsed = harbor_agent._parse_recon_stdout(root_proc.stdout)
            if root_parsed is not None:
                self.assertNotEqual(root_parsed.get("recon_root"), "/")

        if not harbor_agent.HAS_HARBOR:
            with self.assertRaises(ImportError):
                harbor_agent.KusudamaClaudeAgent(logs_dir=Path("/tmp"))
            with self.assertRaises(ImportError):
                harbor_agent.KusudamaCodexAgent(logs_dir=Path("/tmp"))

    def test_post_audit_path_extraction_command_and_prompt(self):
        prompt = (
            "Read /app/data/mmc5.csv, Read /app/baseline/report.md, and inspect "
            "https://example.com/very-long-org/very-long-repo/results/report.md. "
            "Record doses 10/12.5 mg and describe mutation p.D538G. "
            "Load /workspace/raw_data/counts.tsv, then write your complete trace to `/app/trace.md`, "
            "your final answer to /app/answer.txt, and flagged rows to submission/flagged_rows.csv. "
            "Do not create /app/cache.csv or modify /etc/hosts or ../escape.txt."
        )
        extracted = harbor_agent.extract_expected_output_paths(
            prompt, explicit_paths=["/app/answer.txt", "/app/data/out.csv", "../bad.csv"]
        )
        self.assertEqual(
            extracted,
            ["/app/answer.txt", "/app/data/out.csv", "/app/trace.md", "submission/flagged_rows.csv"],
        )

        # Multi-path lists, bulleted lists (with blank line), noun 'input', and bare filenames after clear write cues.
        self.assertEqual(
            harbor_agent.extract_expected_output_paths(
                "Write /app/corrected.mtx and /app/metrics.csv. Also write metrics.tsv.\n"
                "Save results for each input to /app/out.csv.\n"
                "Write these files:\n\n- /app/a.csv\n- /app/b.csv\n"
            ),
            ["/app/corrected.mtx", "/app/metrics.csv", "metrics.tsv", "/app/out.csv", "/app/a.csv", "/app/b.csv"],
        )

        # Input-only paths (even known basenames) must not be extracted as outputs.
        self.assertEqual(
            harbor_agent.extract_expected_output_paths(
                "Read /workspace/raw/input.csv, inspect /root/matrix.mtx, and read /app/baseline/report.md."
            ),
            [],
        )
        self.assertEqual(
            harbor_agent.extract_expected_output_paths(
                "Load /root/counts.mtx.gz and write the denoised matrix to /root/corrected_matrix.mtx."
            ),
            ["/root/corrected_matrix.mtx"],
        )

        # Malformed, non-finite, or wrongly typed audit stdout fails closed.
        self.assertIsNone(harbor_agent._parse_audit_stdout('{"kusudama_post_audit": true, "missing_or_empty": [1]}'))
        self.assertIsNone(harbor_agent._parse_audit_stdout('{"kusudama_post_audit": true, "workspace_root": "/app"}'))
        self.assertIsNone(
            harbor_agent._parse_audit_stdout(
                '{"kusudama_post_audit": true, "workspace_root": "/app", "has_session": true, '
                '"required_files": [{"path": "a.txt", "size_bytes": NaN}], "missing_or_empty": [], "workspace_files": []}'
            )
        )
        self.assertIsNone(
            harbor_agent._parse_audit_stdout(
                '{"kusudama_post_audit": true, "workspace_root": "/app", "has_session": true, '
                '"required_files": [{"path": "a.txt", "size_bytes": "bad"}], "missing_or_empty": [], "workspace_files": []}'
            )
        )

        # Execute the generated metadata-only audit command end-to-end against real files, symlinks, and sessions.
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp) / "workspace"
            troot.mkdir()
            (troot / "data").mkdir()
            (troot / "data" / "secret_input.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (troot / "answer.txt").write_text("HR = 0.27 (95% CI 0.09-0.80)\n", encoding="utf-8")
            (troot / "trace.md").write_text("   \n", encoding="utf-8")
            (troot / "padded.json").write_text(" " * 5000 + '{"ok": true}\n', encoding="utf-8")
            (troot / "real_target.csv").write_text("x\n1\n", encoding="utf-8")
            (troot / "linked.csv").symlink_to(troot / "real_target.csv")
            sess_dir = Path(tmp) / "agent_logs" / "sessions"
            (sess_dir / "skills").mkdir(parents=True)
            (sess_dir / "skills" / "examples.jsonl").write_text('{"skill": true}\n', encoding="utf-8")

            cmd = harbor_agent._artifact_audit_command(
                ["answer.txt", "padded.json"],
                work_dir=None,
                session_dir=str(sess_dir),
                agent_kind="claude",
                inferred_paths=["trace.md", "missing.csv", "linked.csv"],
            )
            proc = subprocess.run(cmd, shell=True, cwd=str(troot), capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = harbor_agent._parse_audit_stdout(proc.stdout)
            self.assertIsNotNone(report)
            # Relative paths resolve against cwd (troot), metadata only (no previews), >4KB padded file is non-empty.
            self.assertEqual(Path(report["workspace_root"]).resolve(), troot.resolve())
            self.assertEqual(report["missing_or_empty"], ["trace.md", "missing.csv"])
            self.assertEqual(report["symlink_paths"], ["linked.csv"])
            self.assertFalse(report["has_session"])
            self.assertNotIn("HR = 0.27", proc.stdout)
            self.assertEqual(
                [f["path"] for f in report["workspace_files"]],
                ["answer.txt", "padded.json", "real_target.csv", "trace.md"],
            )

            # Codex session probe also ignores skills/examples.jsonl until a real rollout jsonl exists.
            cmd_codex = harbor_agent._artifact_audit_command(
                ["answer.txt"], work_dir=None, session_dir=str(sess_dir), agent_kind="codex"
            )
            proc_codex_no = subprocess.run(cmd_codex, shell=True, cwd=str(troot), capture_output=True, text=True, timeout=15)
            self.assertFalse(harbor_agent._parse_audit_stdout(proc_codex_no.stdout)["has_session"])

            # Adding a real session transcript under projects/ (Claude) or sessions/ (Codex) flips has_session.
            (sess_dir / "projects" / "-app").mkdir(parents=True)
            (sess_dir / "projects" / "-app" / "turn1.jsonl").write_text('{"type":"init"}\n', encoding="utf-8")
            proc2 = subprocess.run(cmd, shell=True, cwd=str(troot), capture_output=True, text=True, timeout=15)
            self.assertTrue(harbor_agent._parse_audit_stdout(proc2.stdout)["has_session"])
            proc_codex_yes = subprocess.run(cmd_codex, shell=True, cwd=str(troot), capture_output=True, text=True, timeout=15)
            self.assertTrue(harbor_agent._parse_audit_stdout(proc_codex_yes.stdout)["has_session"])

            resumed_prompt = harbor_agent.build_harbor_audit_prompt(
                PROMPT,
                audit_report=report,
                required_paths=["answer.txt", "padded.json"],
                inferred_paths=["trace.md", "missing.csv", "linked.csv"],
                resumed=True,
            )
            self.assertIn("Possibly expected output files not yet written or empty: trace.md, missing.csv", resumed_prompt)
            self.assertIn("Symlink deliverables (verify targets manually): linked.csv", resumed_prompt)
            self.assertIn("Untrusted workspace file metadata", resumed_prompt)
            self.assertIn("repeat the complete final formatted answer", resumed_prompt)
            self.assertNotIn("Original task instruction:", resumed_prompt)

            # Running audit command from '/' must never walk the filesystem root.
            root_proc = subprocess.run(
                harbor_agent._artifact_audit_command([], work_dir="/"),
                shell=True,
                cwd="/",
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(root_proc.returncode, 0, root_proc.stderr)
            self.assertEqual(harbor_agent._parse_audit_stdout(root_proc.stdout)["workspace_files"], [])

    @unittest.skipUnless(harbor_agent.HAS_HARBOR, "harbor not installed")
    async def test_harbor_agents_configure_and_run_delegate_cleanly(self):
        from types import SimpleNamespace
        from harbor.agents.installed.claude_code import ClaudeCode
        from harbor.agents.installed.codex import Codex

        for cls, base_cls, expected_name in (
            (harbor_agent.KusudamaClaudeAgent, ClaudeCode, "kusudama-claude"),
            (harbor_agent.KusudamaCodexAgent, Codex, "kusudama-codex"),
        ):
            with self.subTest(agent=expected_name), tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(cls.name(), expected_name)
                agent = cls(
                    logs_dir=Path(tmp),
                    model_name="anthropic/claude-sonnet-4-6" if base_cls is ClaudeCode else "openai/o3",
                    enable_recon=True,
                    enable_toolkit=True,
                    enable_checklists=True,
                    recon_dir="/app/data",
                )
                uploaded: list[tuple[str, str]] = []
                commands: list[tuple[str, str]] = []

                class FakeEnv:
                    async def upload_file(self, src, dst):
                        uploaded.append((Path(src).name, dst))

                    async def exec(self, *, command, **kw):
                        commands.append(("env", command))
                        return SimpleNamespace(return_code=0, stdout="", stderr="")

                async def fake_exec_root(env, *, command, **kw):
                    commands.append(("root", command))
                    return SimpleNamespace(return_code=0, stdout="", stderr="")

                async def fake_exec_agent(env, *, command, **kw):
                    commands.append(("agent", command))
                    return SimpleNamespace(
                        return_code=0,
                        stdout=json.dumps({"total_files": 1, "image_count": 0, "files": []}),
                        stderr="",
                    )

                seen_instructions: list[str] = []

                async def fake_base_run(self_agent, instruction, environment, context):
                    seen_instructions.append(instruction)

                async def fake_install(self_agent, environment):
                    commands.append(("install", "ok"))

                env = FakeEnv()
                with (
                    patch.object(agent, "exec_as_root", fake_exec_root),
                    patch.object(agent, "exec_as_agent", fake_exec_agent),
                    patch.object(base_cls, "install", fake_install),
                    patch.object(base_cls, "run", fake_base_run),
                ):
                    # Verify real Harbor lifecycle (setup stages once on both 0.25.0 and 0.28.0).
                    await agent.setup(env)
                    self.assertEqual(
                        uploaded,
                        [
                            ("recon.py", "/opt/kusudama/recon.py"),
                            ("toolkit.py", "/opt/kusudama/pharma_toolkit.py"),
                        ],
                    )
                    self.assertTrue(any("/opt/kusudama" in cmd for who, cmd in commands if who == "root"))
                    await agent.run(PROMPT, env, SimpleNamespace())
                    self.assertEqual(len(seen_instructions), 1)
                    self.assertTrue(seen_instructions[0].startswith(PROMPT.rstrip()))
                    self.assertIn('"total_files": 1', seen_instructions[0])
                    self.assertIn("pharma_toolkit", seen_instructions[0])
                    self.assertIn("Advisory checks", seen_instructions[0])

    @unittest.skipUnless(harbor_agent.HAS_HARBOR, "harbor not installed")
    def test_acp_rejects_field_verification(self):
        for cls in (harbor_agent.KusudamaClaudeAgent, harbor_agent.KusudamaCodexAgent):
            with self.subTest(agent=cls.name()), tempfile.TemporaryDirectory() as tmp:
                agent = cls(logs_dir=Path(tmp), enable_field_verification=True)
                with self.assertRaisesRegex(ValueError, "enable_field_verification"):
                    agent.acp_command()

    @unittest.skipUnless(harbor_agent.HAS_HARBOR, "harbor not installed")
    async def test_harbor_post_audit_resumes_skips_and_cleans_secrets(self):
        from types import SimpleNamespace
        from harbor.agents.installed.claude_code import ClaudeCode
        from harbor.agents.installed.codex import Codex

        task_prompt = "Analyze /app/data/cohort.csv and write /app/trace.md and /app/answer.txt."
        for cls, base_cls, expected_name in (
            (harbor_agent.KusudamaClaudeAgent, ClaudeCode, "kusudama-claude"),
            (harbor_agent.KusudamaCodexAgent, Codex, "kusudama-codex"),
        ):
            with self.subTest(agent=expected_name), tempfile.TemporaryDirectory() as tmp:
                agent = cls(
                    logs_dir=Path(tmp),
                    model_name="anthropic/claude-sonnet-4-6" if base_cls is ClaudeCode else "openai/o3",
                    enable_recon=True,
                    enable_post_audit=True,
                    enable_field_verification=True,
                    audit_required_files="/app/extra.csv,/app/answer.txt",
                    recon_dir="/app/data",
                )
                with self.assertRaises(ValueError):
                    agent.acp_command()

                agent._resume = True
                agent._load = True
                if hasattr(agent, "_continues_session"):
                    agent._continues_session = True

                exec_calls: list[tuple[str, str]] = []

                async def fake_exec_agent(env, *, command, **kw):
                    exec_calls.append(("agent", command))
                    if "inspect_workspace" in command:
                        return SimpleNamespace(
                            return_code=0,
                            stdout=json.dumps({"total_files": 1, "image_count": 0, "files": [], "recon_root": "/app/data"}),
                            stderr="",
                        )
                    if "kusudama_post_audit" in command:
                        return SimpleNamespace(
                            return_code=0,
                            stdout=json.dumps(
                                {
                                    "kusudama_post_audit": True,
                                    "workspace_root": "/app",
                                    "required_files": [
                                        {"path": "/app/extra.csv", "explicit": True, "exists": False, "is_file": False, "is_symlink": False, "size_bytes": 0, "empty": True},
                                        {"path": "/app/answer.txt", "explicit": True, "exists": True, "is_file": True, "is_symlink": False, "size_bytes": 24, "empty": False},
                                    ],
                                    "missing_or_empty": ["/app/extra.csv"],
                                    "symlink_paths": [],
                                    "workspace_files": [{"path": "answer.txt", "size_bytes": 24}],
                                    "has_session": True,
                                }
                            ),
                            stderr="",
                        )
                    return SimpleNamespace(return_code=0, stdout="", stderr="")

                async def fake_exec_root(env, *, command, **kw):
                    exec_calls.append(("root", command))
                    return SimpleNamespace(return_code=0, stdout="", stderr="")

                run_calls: list[tuple[str, bool, bool]] = []

                async def fake_base_run(self_agent, instruction, environment, context):
                    run_calls.append(
                        (
                            instruction,
                            bool(getattr(self_agent, "_resume", False)),
                            bool(getattr(self_agent, "_load", False)),
                        )
                    )
                    if hasattr(self_agent, "_continues_session"):
                        self_agent._continues_session = bool(self_agent._resume or self_agent._load)

                with (
                    patch.object(agent, "exec_as_agent", fake_exec_agent),
                    patch.object(agent, "exec_as_root", fake_exec_root),
                    patch.object(base_cls, "run", fake_base_run),
                ):
                    await agent.run(task_prompt, SimpleNamespace(), SimpleNamespace())
                    self.assertEqual(len(run_calls), 2)
                    self.assertTrue(run_calls[0][0].endswith("\n\n" + harbor_agent.FIELD_VERIFICATION))
                    self.assertNotIn(harbor_agent.FIELD_VERIFICATION, run_calls[1][0])
                    self.assertTrue(run_calls[1][1])
                    self.assertFalse(run_calls[1][2])
                    self.assertIn("Missing or empty required output files: /app/extra.csv", run_calls[1][0])
                    # Pass-1 stdout log archived before pass 2 overwrites it.
                    self.assertTrue(any(".pass1." in cmd for who, cmd in exec_calls if who == "agent"))
                    # Original _resume/_load/_continues_session restored cleanly.
                    self.assertTrue(agent._resume)
                    self.assertTrue(agent._load)
                    if hasattr(agent, "_continues_session"):
                        self.assertTrue(agent._continues_session)

                # Probe failure or has_session=False must SKIP pass 2 (never launch a cold session).
                for bad_probe_stdout in ("", '{"kusudama_post_audit": true, "workspace_root": "/app", "required_files": [], "missing_or_empty": [], "symlink_paths": [], "workspace_files": [], "has_session": false}'):
                    skip_calls = 0

                    async def fake_exec_skip(env, *, command, **kw):
                        if "inspect_workspace" in command:
                            return SimpleNamespace(return_code=0, stdout=json.dumps({"total_files": 0, "files": []}), stderr="")
                        return SimpleNamespace(return_code=0 if bad_probe_stdout else 1, stdout=bad_probe_stdout, stderr="")

                    async def fake_run_skip(self_agent, instruction, environment, context):
                        nonlocal skip_calls
                        skip_calls += 1

                    with (
                        patch.object(agent, "exec_as_agent", fake_exec_skip),
                        patch.object(base_cls, "run", fake_run_skip),
                    ):
                        await agent.run(task_prompt, SimpleNamespace(), SimpleNamespace())
                        self.assertEqual(skip_calls, 1)

                # Audit pass error triggers Codex secrets cleanup and Claude settings cleanup; failed Codex cleanup re-raises.
                exec_calls.clear()
                fail_calls = 0

                async def fake_fail_second_run(self_agent, instruction, environment, context):
                    nonlocal fail_calls
                    fail_calls += 1
                    if fail_calls == 2:
                        raise RuntimeError("transient audit setup error")

                from unittest.mock import PropertyMock

                cfg_patch = (
                    patch.object(cls, "config_source", new_callable=PropertyMock, return_value=Path(tmp) / "settings.json")
                    if base_cls is ClaudeCode
                    else patch.object(cls, "name", staticmethod(lambda: expected_name))
                )
                with (
                    cfg_patch,
                    patch.object(agent, "exec_as_agent", fake_exec_agent),
                    patch.object(agent, "exec_as_root", fake_exec_root),
                    patch.object(base_cls, "run", fake_fail_second_run),
                ):
                    await agent.run(task_prompt, SimpleNamespace(), SimpleNamespace())
                    self.assertEqual(fail_calls, 2)
                    if base_cls is Codex:
                        self.assertTrue(any("rm -rf" in cmd for who, cmd in exec_calls if who == "root"))
                    else:
                        self.assertTrue(any("rm -rf" in cmd for who, cmd in exec_calls if who == "agent"))

                # Cancellation during pass 2 still triggers secret cleanup and propagates CancelledError.
                exec_calls.clear()
                cancel_calls = 0

                async def fake_cancel_second_run(self_agent, instruction, environment, context):
                    nonlocal cancel_calls
                    cancel_calls += 1
                    if cancel_calls == 2:
                        raise asyncio.CancelledError()

                cfg_patch2 = (
                    patch.object(cls, "config_source", new_callable=PropertyMock, return_value=Path(tmp) / "settings.json")
                    if base_cls is ClaudeCode
                    else patch.object(cls, "name", staticmethod(lambda: expected_name))
                )
                with (
                    cfg_patch2,
                    patch.object(agent, "exec_as_agent", fake_exec_agent),
                    patch.object(agent, "exec_as_root", fake_exec_root),
                    patch.object(base_cls, "run", fake_cancel_second_run),
                ):
                    with self.assertRaises(asyncio.CancelledError):
                        await agent.run(task_prompt, SimpleNamespace(), SimpleNamespace())
                    if base_cls is Codex:
                        self.assertTrue(any("rm -rf" in cmd for who, cmd in exec_calls if who == "root"))
                    else:
                        self.assertTrue(any("rm -rf" in cmd for who, cmd in exec_calls if who == "agent"))

                # Failed Codex credential cleanup must re-raise rather than leaving secrets behind.
                if base_cls is Codex:
                    fail_calls = 0

                    async def fake_exec_root_fail(env, *, command, **kw):
                        raise OSError("cleanup failed")

                    with (
                        patch.object(agent, "exec_as_agent", fake_exec_agent),
                        patch.object(agent, "exec_as_root", fake_exec_root_fail),
                        patch.object(base_cls, "run", fake_fail_second_run),
                    ):
                        with self.assertRaises(OSError):
                            await agent.run(task_prompt, SimpleNamespace(), SimpleNamespace())


if __name__ == "__main__":
    unittest.main()
