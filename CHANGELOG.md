# Changelog

All notable changes to `txbench` are recorded in this file.

## Unreleased

- Multi-format computational biology workspace reconnaissance (`txbench/recon.py`): bounded inspection for `.h5ad` and `.h5` (hard-link-only AnnData metadata, `column-order`, missing `.X`, `layers`, `obsm` via `h5py`), `.mtx`/`.mtx.gz` MatrixMarket headers, `.gmt`/`.gmt.gz` gene-set collections, `.vcf`/`.vcf.gz`, `.bed`/`.narrowpeak`/`.broadpeak`/`.gtf`/`.gff`/`.gff3`/`.fai` (plain and gzipped, skipping PLINK binary `.bed`), `.fa`/`.fasta`/`.faa`/`.fna`/`.fq`/`.fastq` (plain, gzipped, and wrapped FASTQ), `.soft`/`.soft.gz`, and zip-size-bounded `.xlsx` sheets via `openpyxl`, plus `str` or `Path` inputs.
- Expanded deterministic scoring (`txbench/graders.py`, `txbench/cli.py`, `txbench/mcp_server.py`, `txbench/tui.py`): added `grade_eval` and `validate_eval_spec` for single `grader` or plural `graders[]` eval specs, plus `average_of`, `distribution_comparison`, `longest_subsequence`, `interval_match` (with optional `allow_reversed`), and `string_match` (with opt-in `strip_commas` and exact decimal relative tolerance).
- Explicit JSON schema contract parsing (`txbench/contract.py`): parse unambiguous affirmative `Return EXACTLY:` JSON schema templates without `<EVAL_ANSWER>` tags and extract matching top-level JSON objects in linear time.
- Advisory analysis checklist (`txbench/prompts.py`): added scale, strata, estimability, and effect-size guidance to opt-in `ADVISORY_CHECKLIST`.
- Harbor workspace auto-detection and sandbox Python override (`txbench/harbor_agent.py`, `txbench/harness.py`, `txbench/cli.py`, `txbench/backends.py`): fixed `Path` coercion in Harbor remote recon, added `recon_dir="auto"` (`cwd`, `/app`, `/workspace`, `/root`, skipping `/`), and added validated `python_bin` / `--python` / `TXBENCH_PYTHON` propagated into CLI tool allowlists and narrow audit allowlists.

## 0.2.0

Initial standalone release of `txbench`.

- Core evaluation harness (`txbench/harness.py`, `txbench/recon.py`, `txbench/contract.py`, `txbench/graders.py`, `txbench/prompts.py`, `txbench/backends.py`): isolated `$TMPDIR/txb_*` staging, SHA-256 dataset integrity hashing, `<EVAL_ANSWER>` contract parsing and single-shot repair, live pixel-delivery vision verification (`verify-vision`), parallel multi-vendor `panel` orchestration for public CLI backends (`claude`, `codex`, `gemini`) and `CallableBackend`, and sandboxed executable adjudication (`verify_override.py`).
- Opt-in preclinical pharmacology toolkit (`txbench/toolkit.py`): nine self-contained descriptive analysis primitives copied into staged workspaces on demand.
- Read-only stdio MCP server (`txbench/mcp_server.py`): five deterministic read-only tools (`txbench_inspect_workspace`, `txbench_parse_contract`, `txbench_validate_answer`, `txbench_grade_answer`, `txbench_toolkit_info`) and read-only toolkit and architecture resources.
- Plugin emitter (`txbench/plugin.py`): on-demand config and skill generator (`txbench install-plugin --target claude|codex|mcp-json`).
- Terminal workstation (`txbench/tui.py`): Textual interface with `txbench-night` and `txbench-paper` themes for browsing manifests and saved results, inspecting workspaces and contracts, and running or cancelling isolated CLI jobs.
- Harbor adapters (`txbench/harbor_agent.py`): optional `TxBenchClaudeAgent` and `TxBenchCodexAgent` wrappers (`--agent-import-path`) staging recon and `pharma_toolkit.py` in `/opt/txbench`.
- Synthetic verification suites (`benchmarks/txbench_holdout/`): Holdout v1 (12 tasks) and Hard (6 adversarial tasks) with disk-recomputed reference tests.
