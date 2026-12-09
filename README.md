<div align="center">

<h1><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/wordmark-light.svg">
  <img src="assets/wordmark-light.svg" alt="Orizuru" width="320">
</picture></h1>

<br/>

**Orizuru** is Papercrane’s agent harness for therapeutics research, starting with preclinical pharmacology. It gives a model an isolated copy of the assay data, tools to inspect it, and a way to check its answer. The name means “folded crane” in Japanese.

On the twelve released TxBench-PP tasks, the 24-turn configuration used fewer tokens than the default in all 24 paired comparisons. Both solved 8/12 tasks in the first comparison. In the fresh replication, the 24-turn configuration solved 7/12 and the default solved 8/12. [Results by task](benchmarks/results/2026-12-09/efficiency/README.md) · [Run with Latch’s evaluator](benchmarks/results/2026-12-09/efficiency/OPERATOR.md)

<br/>

[Why this exists](#why-this-exists) · [Toolkit](#preclinical-toolkit) · [Pipeline](#execution-pipeline) · [Quickstart](#quickstart) · [Suites](#synthetic-suites) · [Architecture](ARCHITECTURE.md)

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/workspace-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/workspace-light.png">
  <img src="assets/workspace-light.png" alt="Orizuru terminal workstation inspecting holdout_s8_multiplex_if_image with multiplex IF panel dimensions, assay metadata, and parsed JSON contract" width="920">
</picture>

<sub><code>txbench tui</code> inspecting <code>holdout_s8_multiplex_if_image</code> in Paper and Night palettes: multiplex IF panel dimensions, metadata, and typed contract fields.</sub>

</div>

<br/>

## Why this exists

General coding agents frequently fail preclinical pharmacology tasks in ways that look plausible in prose. They overwrite raw plate files, coerce booleans or `NaN` values into JSON answers, skip pixel inspection on microscopy panels when an image tool silently drops pixels, or talk themselves out of a correct hit list during revision.

Orizuru isolates each run in a fresh temporary copy of the dataset, enforces finite typed `<EVAL_ANSWER>` contracts, verifies native pixel delivery with a live probe before trusting a backend on images, and requires an executable sandboxed script before any secondary solver can override a primary answer.

## Preclinical toolkit

Nine self-contained routines live in `txbench/toolkit.py`. When `enable_toolkit=True`, the harness copies that module into the staged workspace as `pharma_toolkit.py` so isolated runs need no `PYTHONPATH`. Every routine takes explicit units, controls, and parameters and returns computed values and assumptions without prescribing pass or fail cutoffs.

| Routine | Assay domain | What it computes |
| --- | --- | --- |
| `unbound_exposure` | PK and toxicology margins | Unit-checked unbound concentration (`fu` fraction or percent) and optional target margin ratio. |
| `compare_group_estimators` | Cohort and biomarker shifts | Group mean, median, geometric mean, Welch t, and Mann-Whitney summaries with detection floor and optional replicate aggregation. |
| `partial_correlation_panel` | Confounder-adjusted panels | Covariate-adjusted partial correlations across requested estimators (`pearson`, `spearman`, or both). |
| `plate_position_excess` | 384-well HTS plate QC | Spatial well-position excess and Monte Carlo permutation nulls excluding same-entity pairs. |
| `inspect_smarts_features` | Medicinal chemistry triage | RDKit SMARTS pattern validation and per-SMILES substructure matching across compound libraries. |
| `guide_qc_summary` | CRISPR screen QC | Guide mapping counts, gene-level aggregation, and explicit multi-locus filtering (`max_loci`). |
| `longitudinal_subject_summary` | In vivo PK/PD and xenografts | Per-subject baseline normalization and group trajectory summaries across timepoints. |
| `crop_montage_grid` | Multiplex IF microscopy | Deterministic grid cropping with margin trim and explicit per-channel intensity thresholds. |
| `brightfield_component_distribution` | Organoid and spheroid imaging | Connected-component size distributions with explicit intensity thresholds and optional overlay output. |

In `HarnessConfig`, `enable_recon`, `enable_contract_repair`, and `strict_vision_gate` default to `True`. Both `enable_toolkit` and `enable_checklists` default to `False` so they can be toggled cleanly per run or ablation arm.

## Execution pipeline

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/pipeline-light.svg">
  <img src="assets/pipeline-light.svg" alt="Orizuru five-stage isolated execution and verification pipeline: stage, recon, vision, solve, audit, plus sandboxed adjudication and fail-closed repair" width="820">
</picture>

</div>

<br/>

- Dataset immutability: inputs copy into `$TMPDIR/txb_*` so host paths never leak task identifiers, and `hash_directory` checks SHA-256 digests of `data/` before and after every model call.
- Pixel-verified vision routing: `txbench verify-vision` renders an opaque shapes-and-digits PNG (`probe.png`), audits against PIL, OpenCV, and OCR decoding, and gates image-bearing tasks to verified backends.
- Executable adjudication: in `panel` mode, primary and secondary solvers run in parallel under a shared monotonic timeout. When answers diverge, an anonymized adjudicator must execute `verify_override.py` inside macOS `sandbox-exec` (read-only staged data, zero network) with non-empty output to override the primary answer.
- Fail-closed publishing: strict JSON parsing rejects `NaN`, `Infinity`, `1e999`, and booleans in numeric fields. Any audit taint or data integrity drift clears both answer files and returns `null`.

## Quickstart

Orizuru uses the `txbench` Python package and command. Clone the public repository and create an environment.

```bash
git clone https://github.com/papercrane-bio/txbench.git
cd txbench
uv venv
source .venv/bin/activate
```

Install in editable mode with the terminal workstation and scientific Python stack (`numpy`, `pandas`, `scipy`, `statsmodels`, `Pillow`, `pyarrow`, `openpyxl`, `h5py`):

```bash
uv pip install -e ".[tui,bio]"
```

Open the terminal workstation on a task manifest or saved results directory (press `t` to switch between `txbench-paper` and `txbench-night`):

```bash
txbench tui --manifest /path/to/manifest.json
```

Verify native vision delivery across installed CLI backends (`claude`, `codex`, `gemini`, or model-qualified specs such as `claude:sonnet` and `codex:o3`):

```bash
txbench verify-vision --backends claude codex gemini --out vision.json
```

Run a single task against an eval JSON file or a plain prompt file carrying an `<EVAL_ANSWER>` contract:

```bash
txbench run \
  --eval /path/to/eval.json \
  --data-dir /path/to/data \
  --backend claude \
  --vision-report vision.json \
  --out run.json
```

```bash
txbench run --prompt-file prompt.txt --data-dir /path/to/data --backend claude --out run.json
```

`txbench run --backend claude --max-turns 24` gives the whole task one native Claude Code session. It disables repair, rejects panel and critic modes, and requires a vision-verified primary for image tasks. The solver can use Bash, Read, Write, Edit, Glob and Grep with the existing command permissions. Benchmark file mode requires a valid `analysis_output.json` from the solver. The native callback publishes the canonical JSON answer.

`metadata.max_turns` records the request. The call records the provider's `turns`, `result_subtype`, gross `tokens` (including cache creation and reads), and `cost_usd`. A cutoff discards the partial answer and keeps the reported usage. CLI 2.1.341 reported two turns, including the terminal turn, on a one-turn cutoff. Each capped call lists the models in assistant messages and billing records under `models_reported`. A provider can use multiple model versions in one session. `turn_limit_exceeded` compares the reported count to the requested limit, including on failures. The harness withholds an answer when the reported turn count exceeds the requested limit, even if the CLI finished successfully. Count that attempt and its full usage when comparing configurations. Harbor applies its own `max_turns` setting per launcher invocation. [Matched efficiency trials](benchmarks/results/2026-12-09/efficiency/README.md) · [Latch runner example](benchmarks/results/2026-12-09/efficiency/OPERATOR.md)

`txbench run --field-verification` asks the primary solver to recompute one sensitive field by a second route. In native critic or panel mode, a revision must retain every original field. Its replay script must print one finite JSON object (at most 64 KiB) whose keys and values match the changed fields. A match confirms that the script reproduced the submitted value. The `verified` ablation preset adds only this option to `full`. On non-ACP Harbor targets, `--ak enable_field_verification=true` adds the primary prompt instruction. The ACP bridge rejects this option because it sends its own prompt.

Run paired ablations (`baseline`, `toolkit`, `checklists`, `full`, `panel`) with Student-t 95% confidence intervals and exact two-sided binomial sign tests:

```bash
txbench ablate \
  --manifest /path/to/manifest.json \
  --arms baseline:claude full:claude panel \
  --vision-report vision.json \
  --out-dir ablation_out
```

Generate read-only MCP and skill files for an agent host without checking dot-directories into your repository:

```bash
txbench install-plugin --target claude --dry-run
txbench install-plugin --target codex --dry-run
txbench install-plugin --target mcp-json --dry-run
```

Run `txbench` inside Harbor benchmarks (`Terminal-Bench-Science`, `BiomniBench-DA`, or custom Harbor datasets) with the optional `.[harbor]` extra:

```bash
uv pip install -e ".[harbor]"
harbor run -d terminal-bench-science/terminal-bench-science@v0.1 \
  --agent-import-path txbench.harbor_agent:TxBenchClaudeAgent \
  -m anthropic/claude-sonnet-4-6 \
  --ak enable_toolkit=true --ak enable_checklists=true
```

Optional Harbor flags (off by default): `--ak enable_post_audit=true` runs a second resumed verification pass sharing the trial timeout to check deliverables and prompt requirements (unsupported on ACP-bridged targets), and `--ak audit_required_files="/app/trace.md,/app/answer.txt"` names explicit deliverables.

## Interfaces

| Surface | Entry point | Scope |
| --- | --- | --- |
| Python adapter | `from txbench import HarnessConfig, run_task` | Programmatic single-model or parallel panel runs with custom `CallableBackend` hooks, full metadata, and integrity enforcement. |
| Command line | `txbench run`, `verify-vision`, `ablate` | Isolated single runs, live pixel-delivery probes, and paired multi-arm ablations for `claude`, `codex`, and `gemini` CLIs. |
| Read-only MCP server | `txbench mcp --allow-root <dir>` | Zero-dependency stdio JSON-RPC 2.0 server exposing five read-only inspection, contract, grading, and toolkit tools plus read-only resources. |
| Plugin emitter | `txbench install-plugin --target <host>` | Emits portable MCP and skill manifests for Claude Code, Codex, or generic MCP JSON hosts. |
| Terminal workstation | `txbench tui` | Textual interface in Paper and Night palettes for inspecting datasets, contracts, and saved runs and managing isolated CLI subprocesses. |
| Harbor adapter | `txbench.harbor_agent:TxBenchClaudeAgent`, `TxBenchCodexAgent` | Optional Harbor `BaseInstalledAgent` wrappers staging read-only bio-format recon (auto-detecting `cwd`, `/app`, `/workspace`, or `/root`), `pharma_toolkit.py` in `/opt/txbench`, and an opt-in resumed post-run deliverable and requirement audit (instructing the solver to treat task inputs as read-only). |

## Synthetic suites

Two deterministic offline benchmark suites live in `benchmarks/txbench_holdout/` for local testing and paired ablations:

| Suite | Module | Tasks | Coverage |
| --- | --- | ---: | --- |
| Holdout v1 | `benchmarks/txbench_holdout/suite.py` | 12 | Eight preclinical assay stages (patient compartments, 384-well HTS plate QC, hit triage, growth-rate IC50, biomarker confounders, CRISPR guide QC, copy-number dependency, PTM timecourses, chemoproteomics, species PK/tox margins, multiplex IF, and in vivo xenografts) plus 36 documented failure traps. |
| Hard | `benchmarks/txbench_holdout/hard_suite.py` | 6 | Adversarial failure modes: refuted mechanistic priors, plate-position pseudoreplication, RDKit SMARTS and hERG alerts with invalid SMILES, selective hit triage, multi-locus CRISPR sign rules, and noisy organoid debris with multiplex IF restraint. |

Materialize Holdout v1 to a temporary folder and inspect it in the terminal workstation:

```bash
python -c "from pathlib import Path; from benchmarks.txbench_holdout.suite import materialize_suite; materialize_suite(Path('/tmp/txbench-holdout-v1'))"
txbench tui --manifest /tmp/txbench-holdout-v1/manifest.json
```

The [December 2026 development results](benchmarks/results/2026-12-09/README.md) compare three wrapper configurations on public examples and quantitative tasks.

## Repository

```text
txbench/                    Harness, recon, contracts, graders, pharmacology toolkit, CLI backends, MCP server, plugin emitter, TUI
benchmarks/txbench_holdout/ Synthetic Holdout v1 (12 tasks) and Hard (6 tasks) suites with disk-recomputed reference tests
tests/                      Offline unit and integration suite covering core modules, orchestration, MCP, plugin emitter, and TUI
assets/                     Dual-theme wordmarks, pipeline schematics, and Paper/Night workstation screenshots
```

Run the automated test suite offline:

```bash
python -B -m unittest discover -s tests
python -B -m unittest benchmarks/txbench_holdout/test_holdout_suite.py benchmarks/txbench_holdout/test_hard_suite.py
```

| Document | Contents |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Core boundaries, module map, Python API, and isolation model |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Local `uv` setup, test commands, and extension guidelines |
| [AGENTS.md](AGENTS.md) | Repository invariants for coding agents |
| [CHANGELOG.md](CHANGELOG.md) | Release history |
