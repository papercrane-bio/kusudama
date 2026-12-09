# Kusudama architecture

Kusudama includes a deterministic evaluation harness, opt-in preclinical pharmacology toolkit, read-only MCP server, and terminal workstation. It runs programmatically through `run_task(task_prompt, work_dir)` and from the terminal through `kusudama` (`python -B -m kusudama`).

## Core design boundaries

1. Single integration surface: one Python adapter (`run_task`) and one CLI (`kusudama`) supporting public agent CLIs (`claude`, `codex`, `gemini`) and programmatic `CallableBackend` hooks. Each run writes one canonical answer file (`analysis_output.json` when `benchmark_mode=True`, otherwise `eval_answer.json`) and returns the parsed dictionary. On taint or failed data integrity, the adapter clears both answer files and returns `None`.
2. Opt-in, parameter-explicit primitives: all nine helpers in `kusudama/toolkit.py` are self-contained, require explicit units, controls, and parameters, and return computed values, assumptions, and requested estimators without prescribing pass or fail cutoffs. Both `enable_toolkit` and `enable_checklists` default to `False` in `HarnessConfig`.
3. Metered repair and executable adjudication: deterministic format repair runs at most once per task inside a shared monotonic deadline with reserved finalization time (`contract_reserve_s`). Parseable finite JSON answers are never discarded over heuristic contract warnings. Scientific revision (`enable_critic` and `mode="panel"`) requires `verify_override.py` to execute cleanly inside a read-only sandbox against staged data and print non-empty evidence; inconclusive checks keep the primary answer.
4. Pixel-delivery vision verification: each backend must pass `verify_backend_vision` (reading a random shapes-and-digits PNG without bash or OCR decoding) before it is trusted on image-bearing tasks. The strict gate blocks an unverified single-model primary. A panel uses only verified members and stops if none qualify.
5. Transparent multi-model accounting: single-model mode is the default target. Run metadata records `requested_panel` for the requested mode and sets `multi_model` to `True` only when calls used more than one backend.

## Module layout

| Module | Role |
| --- | --- |
| `kusudama/recon.py` | Bounded file-header, gzip, Parquet-metadata, HDF5/AnnData (`.h5ad`, `.h5`, hard links only), MatrixMarket (`.mtx`/`.mtx.gz`), GMT (`.gmt`/`.gmt.gz`), VCF/BED/narrowPeak/broadPeak/GTF/GFF/FAI/FASTA/FASTQ, GEO SOFT (`.soft`/`.soft.gz`), size-capped Excel (`.xlsx`), and lazy image-header inspection; independent full-directory image scanning (`scan_image_files`); SHA-256 directory integrity hashing (`hash_directory`). |
| `kusudama/contract.py` | Deterministic `<EVAL_ANSWER>` and explicit JSON schema (`Return EXACTLY:`) template parser (JSON objects and `key: value` scalars), strict finite JSON parser (`allow_nan=False`, rejecting `1e999` and booleans as numbers), final-response fallback extraction, and atomic single-file answer publishing. |
| `kusudama/toolkit.py` | Nine standalone opt-in descriptive primitives (`unbound_exposure`, `compare_group_estimators`, `partial_correlation_panel`, `plate_position_excess`, `inspect_smarts_features`, `guide_qc_summary`, `longitudinal_subject_summary`, `crop_montage_grid`, `brightfield_component_distribution`). Copied into the staged workspace as `pharma_toolkit.py` when enabled so isolated runs need no `PYTHONPATH`. |
| `kusudama/graders.py` | Self-contained local graders (`numeric_tolerance`, `numeric_range`, `label_set_jaccard`, `marker_gene_precision_recall`, `multiple_choice`, `distribution_comparison`, `longest_subsequence`, `interval_match` with inclusive bounds by default, `strict_open=True`, and optional `allow_reversed=True`, `string_match` with optional `strip_commas=True`, `average_of` supporting `all`/`min_passing`/`score_threshold` and `score_scale`, `all_of`) plus multi-grader `grade_eval`, failing closed on missing, malformed, or non-finite inputs. |
| `kusudama/prompts.py` | Modular prompt builders with explicit anti-subagent and anti-outside-read guardrails, independent `enable_checklists` and `enable_toolkit` toggles, and anonymized `Candidate 1` vs `Candidate 2` adjudication prompts. |
| `kusudama/backends.py` | Public CLI backends (`ClaudeBackend`, `CodexBackend`, `GeminiBackend`) supporting optional `vendor:model` specs plus `CallableBackend`, `resolve_python_executable` (honoring `--python` / `KUSUDAMA_PYTHON`), `verify_backend_vision`, `audit_event_log`, and process-group shutdown tracking. |
| `kusudama/harness.py` | `HarnessConfig`, `KusudamaHarness`, and `run_task`. Stages opaque copies under `$TMPDIR`, verifies zero eval-ID leakage, runs `panel` primary and secondary solvers in parallel with winner-scoped timeout accounting, and sandboxes `verify_override.py` via macOS `sandbox-exec`. |
| `kusudama/cli.py` | CLI entrypoints (`run`, `verify-vision`, `ablate`, `mcp`, `install-plugin`, `tui`) computing task-level pass rates, Student-t 95% confidence intervals, paired Wrong-to-Right and Right-to-Wrong counts, and exact two-sided binomial sign-test p-values. |
| `kusudama/mcp_server.py` | Zero-dependency read-only stdio MCP server (newline-delimited JSON-RPC 2.0) exposing five deterministic tools (`kusudama_inspect_workspace`, `kusudama_parse_contract`, `kusudama_validate_answer`, `kusudama_grade_answer`, `kusudama_toolkit_info`) and read-only resources, with stdout isolated from tool output. |
| `kusudama/plugin.py` | On-demand plugin emitter (`install-plugin --target claude\|codex\|mcp-json`) resolving the active Python environment and repository `PYTHONPATH` without adding agent dot-directories to the repository. |
| `kusudama/tui.py` | Textual terminal workstation (`kusudama-night` and `kusudama-paper` themes) for inspecting datasets, contracts, and saved runs, and running or cancelling isolated CLI subprocesses (`SIGTERM`/`SIGINT` process-group cleanup). |
| `kusudama/harbor_agent.py` | Optional Harbor `BaseInstalledAgent` adapters (`KusudamaClaudeAgent`, `KusudamaCodexAgent`) staging read-only recon (auto-detecting `cwd`, `/app`, `/workspace`, or `/root`) and `pharma_toolkit.py` in `/opt/kusudama` so Harbor containers keep task workspaces clean. |

## Python API

Run one task directly from Python:

```python
from pathlib import Path
from kusudama import HarnessConfig, run_task

cfg = HarnessConfig(
    mode="single",
    primary_backend="claude",
    vision_verified_backends=("claude",),
    enable_recon=True,
    enable_contract_repair=True,
    enable_toolkit=False,
    enable_checklists=False,
    total_timeout_s=600,
)
result = run_task(task_prompt, Path("/path/to/task_workspace"), config=cfg)
```

## Safety and isolation boundaries

- Every run stages copied files into a fresh opaque directory under `$TMPDIR` (`txb_*`) so original dataset files are never mutated and host `work_dir` paths (which may contain task IDs) never reach the model.
- Before and after every model call, `hash_directory` verifies zero mutation of staged `data/`.
- `audit_event_log` flags nested CLI agent calls (`claude`, `codex`, `gemini` headless invocations and subagent tools), `kusudama` MCP server or `kusudama_*` tool calls, and reads outside the staged workspace. Local macOS runs are audited rather than OS-read-isolated.
- `verify_override.py` executes inside macOS `sandbox-exec` with read-only access to the staged workspace and zero network access.
- `kusudama mcp` rejects symlinks, filesystem root, `$HOME` and its ancestors, hidden path components, and paths outside configured `--allow-root` directories.
