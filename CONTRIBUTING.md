# Contributing

Contributions keep `kusudama` deterministic, isolated, and easy to verify offline.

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
python -B -m unittest benchmarks/synthetic/test_holdout_suite.py benchmarks/synthetic/test_hard_suite.py
```

Verify the read-only MCP server and plugin emitter smoke paths:

```bash
kusudama install-plugin --target claude --dry-run
kusudama --help
```

## Extending `kusudama`

- Toolkit primitives (`kusudama/toolkit.py`): keep functions self-contained, accept explicit units and parameters, return computed statistics and assumptions without hardcoded pass or fail thresholds, and add unit tests in `tests/test_core.py`.
- Graders (`kusudama/graders.py`): fail closed on missing fields, wrong types, booleans passed as numbers, and `NaN` or infinite floats.
- Backends (`kusudama/backends.py`): preserve process-group shutdown handling, SHA-256 data integrity checks, and tool-log taint auditing.
- Workstation UI (`kusudama/tui.py`): maintain WCAG AA contrast in both `kusudama-night` and `kusudama-paper` themes, escape untrusted text with `markup=False`, and test keyboard flows in `tests/test_integrations.py`.

## Pull request checklist

1. All tests in `tests/` and `benchmarks/synthetic/` pass cleanly.
2. Changes preserve workspace isolation (`txb_*` staging under `$TMPDIR`) and read-only MCP path validation.
3. Documentation stays grounded in actual code and verified results, without secrets or machine-specific paths.
