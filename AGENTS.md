# Agent Guidelines

This file records the working rules for coding agents editing `txbench`.

## Environment and tests

Use a Python environment that has `textual`, `numpy`, `pandas`, `scipy`, `statsmodels`, `Pillow`, `pyarrow`, `openpyxl`, and `h5py` installed (`uv pip install -e ".[tui,bio]"`), then run the full offline suite:

```bash
python -B -m unittest discover -s tests
python -B -m unittest benchmarks/txbench_holdout/test_holdout_suite.py benchmarks/txbench_holdout/test_hard_suite.py
```

Keep tests deterministic and offline. Never invoke paid model launchers or read real private datasets inside unit tests or smoke runs.

## Core invariants

- Staging isolation: `TxBenchHarness` copies inputs into `$TMPDIR/txb_*` and checks SHA-256 hashes of `data/` before and after every model call. Never mutate source datasets in place.
- Strict JSON parsing: `contract.py` and `mcp_server.py` reject `NaN`, `Infinity`, `-Infinity`, `1e999`, and booleans masquerading as numbers. Keep `allow_nan=False` on all JSON writes.
- Audit boundaries: `backends.audit_event_log` flags nested launchers, `txbench` MCP server or `txbench_*` tool calls, and out-of-workspace file reads. Never weaken taint detection or path checks.
- Read-only MCP: `txbench/mcp_server.py` exposes only read-only tools and resources, redirects `sys.stdout` to `sys.stderr` during tool execution, and rejects symlinks, hidden paths, `$HOME`, and paths outside `--allow-root`.
- No checked-in host configs: emit plugin and MCP configs on demand through `txbench install-plugin` rather than committing `.claude/` or `.codex/` directories.
- Subprocess cleanup: long-running subprocesses in `backends.py` and `tui.py` run in their own process groups and clean up children on `SIGTERM` or `SIGINT`.
