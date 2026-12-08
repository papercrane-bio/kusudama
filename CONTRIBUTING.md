# Contributing

Contributions keep `txbench` deterministic, isolated, and easy to verify offline.

## Local setup

Create a Python 3.10+ environment with `uv` and install the package with TUI and scientific extras:

```bash
uv venv
uv pip install -e ".[tui,bio]"
```

## Running checks

Run every unit, integration, and synthetic holdout test offline before opening a pull request:

```bash
python -B -m unittest discover -s tests
python -B -m unittest benchmarks/txbench_holdout/test_holdout_suite.py benchmarks/txbench_holdout/test_hard_suite.py
```

Verify the read-only MCP server and plugin emitter smoke paths:

```bash
txbench install-plugin --target claude --dry-run
txbench --help
```

## Extending `txbench`

- Toolkit primitives (`txbench/toolkit.py`): keep functions self-contained, accept explicit units and parameters, return computed statistics and assumptions without hardcoded pass or fail thresholds, and add unit tests in `tests/test_txbench_core.py`.
- Graders (`txbench/graders.py`): fail closed on missing fields, wrong types, booleans passed as numbers, and `NaN` or infinite floats.
- Backends (`txbench/backends.py`): preserve process-group shutdown handling, SHA-256 data integrity checks, and tool-log taint auditing.
- Workstation UI (`txbench/tui.py`): maintain WCAG AA contrast in both `txbench-night` and `txbench-paper` themes, escape untrusted text with `markup=False`, and test keyboard flows in `tests/test_txbench_integrations.py`.

## Pull request checklist

1. All 84 tests in `tests/` and `benchmarks/txbench_holdout/` pass cleanly.
2. Changes preserve workspace isolation (`txb_*` staging under `$TMPDIR`) and read-only MCP path validation.
3. Documentation stays grounded in actual code and verified results, without secrets or machine-specific paths.
