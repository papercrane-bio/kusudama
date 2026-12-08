# Changelog

All notable changes to `txbench` are recorded in this file.

## 0.2.0

Initial standalone release of `txbench`.

- Core evaluation harness (`txbench/harness.py`, `txbench/recon.py`, `txbench/contract.py`, `txbench/graders.py`, `txbench/prompts.py`, `txbench/backends.py`): isolated `$TMPDIR/txb_*` staging, SHA-256 dataset integrity hashing, `<EVAL_ANSWER>` contract parsing and single-shot repair, live pixel-delivery vision verification (`verify-vision`), parallel multi-vendor `panel` orchestration for public CLI backends (`claude`, `codex`, `gemini`) and `CallableBackend`, and sandboxed executable adjudication (`verify_override.py`).
- Opt-in preclinical pharmacology toolkit (`txbench/toolkit.py`): nine self-contained descriptive analysis primitives copied into staged workspaces on demand.
- Read-only stdio MCP server (`txbench/mcp_server.py`): five deterministic read-only tools (`txbench_inspect_workspace`, `txbench_parse_contract`, `txbench_validate_answer`, `txbench_grade_answer`, `txbench_toolkit_info`) and read-only toolkit and architecture resources.
- Plugin emitter (`txbench/plugin.py`): on-demand config and skill generator (`txbench install-plugin --target claude|codex|mcp-json`).
- Terminal workstation (`txbench/tui.py`): Textual interface with `txbench-night` and `txbench-paper` themes for browsing manifests and saved results, inspecting workspaces and contracts, and running or cancelling isolated CLI jobs.
- Harbor adapters (`txbench/harbor_agent.py`): optional `TxBenchClaudeAgent` and `TxBenchCodexAgent` wrappers (`--agent-import-path`) staging recon and `pharma_toolkit.py` in `/opt/txbench`.
- Synthetic verification suites (`benchmarks/txbench_holdout/`): Holdout v1 (12 tasks) and Hard (6 adversarial tasks) with disk-recomputed reference tests.
