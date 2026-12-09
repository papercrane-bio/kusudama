"""Terminal workstation for inspecting and running preclinical pharmacology tasks."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    Label,
    ListItem,
    ListView,
    Select,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)

from .cli import is_passing_run
from .contract import parse_task_contract, validate_answer
from .graders import grade_eval
from .harness import HarnessConfig
from .mcp_server import _validate_data_dir
from .recon import inspect_workspace

# High-contrast dark (night) and light (paper) workstation palettes.
NIGHT_VARS = {
    "tx-ground": "#07100b",
    "tx-surface": "#0f1a14",
    "tx-raised": "#17241d",
    "tx-sunken": "#040a07",
    "tx-line": "#24332b",
    "tx-ink": "#e7efe6",
    "tx-muted": "#a9b5ac",
    "tx-faint": "#85918a",
    "tx-pill": "#f0ebde",
    "tx-on-pill": "#0b1510",
    "tx-accent": "#8ed4a2",
    "tx-on-accent": "#07100b",
    "tx-attention": "#f2b65a",
    "tx-forest": "#315f4c",
    "tx-mint": "#8ed4a2",
    "tx-sage": "#679d78",
}

PAPER_VARS = {
    "tx-ground": "#f6f2e8",
    "tx-surface": "#ece6d8",
    "tx-raised": "#fffdf7",
    "tx-sunken": "#e3dccb",
    "tx-line": "#ddd5c3",
    "tx-ink": "#0b1510",
    "tx-muted": "#4c5750",
    "tx-faint": "#5f6a63",
    "tx-pill": "#0b1510",
    "tx-on-pill": "#f6f2e8",
    "tx-accent": "#2f6b4f",
    "tx-on-accent": "#fffdf7",
    "tx-attention": "#9a4f00",
    "tx-forest": "#315f4c",
    "tx-mint": "#8ed4a2",
    "tx-sage": "#679d78",
}

NIGHT_THEME = Theme(
    name="kusudama-night",
    primary=NIGHT_VARS["tx-accent"],
    secondary=NIGHT_VARS["tx-forest"],
    accent=NIGHT_VARS["tx-accent"],
    foreground=NIGHT_VARS["tx-ink"],
    background=NIGHT_VARS["tx-ground"],
    surface=NIGHT_VARS["tx-surface"],
    panel=NIGHT_VARS["tx-raised"],
    warning=NIGHT_VARS["tx-attention"],
    error=NIGHT_VARS["tx-attention"],
    success=NIGHT_VARS["tx-accent"],
    dark=True,
    variables=NIGHT_VARS,
)

PAPER_THEME = Theme(
    name="kusudama-paper",
    primary=PAPER_VARS["tx-accent"],
    secondary=PAPER_VARS["tx-forest"],
    accent=PAPER_VARS["tx-accent"],
    foreground=PAPER_VARS["tx-ink"],
    background=PAPER_VARS["tx-ground"],
    surface=PAPER_VARS["tx-surface"],
    panel=PAPER_VARS["tx-raised"],
    warning=PAPER_VARS["tx-attention"],
    error=PAPER_VARS["tx-attention"],
    success=PAPER_VARS["tx-accent"],
    dark=False,
    variables=PAPER_VARS,
)

BACKEND_OPTIONS = [
    ("claude (Claude Code)", "claude"),
    ("codex (Codex CLI)", "codex"),
    ("gemini (Gemini CLI)", "gemini"),
]

MODE_OPTIONS = [
    ("single", "single"),
    ("panel", "panel"),
]


@dataclass(eq=False)
class TaskEntry:
    task_id: str
    prompt: str = ""
    data_dir: Path | None = None
    eval_path: Path | None = None
    spec_id: str | None = None
    grader: dict[str, Any] | list[dict[str, Any]] | None = None
    status: str = "ready"
    source_label: str = "custom"
    result: dict[str, Any] | None = None


class TaskListItem(ListItem):
    """List row binding a task index without colliding DOM IDs on refresh."""

    def __init__(self, task_index: int, label_text: str) -> None:
        self.task_index = task_index
        super().__init__(Label(label_text, markup=False))


def _format_task_row(entry: TaskEntry) -> str:
    tag = entry.status.ljust(4)
    return f"{tag}  {entry.task_id}"


def _resolve_task_data_dir(eval_path: Path, spec: dict[str, Any], explicit_data: Path | None, root: Path | None) -> Path | None:
    if explicit_data is not None:
        return explicit_data
    rel = Path(spec.get("data_dir", "data"))
    candidates = [eval_path.parent / rel]
    if root is not None:
        candidates.append(root / rel)
    elif eval_path.parent.parent.name == "controller_evals":
        candidates.append(eval_path.parents[2] / rel)
    return next((p for p in candidates if p.is_dir()), candidates[0])


_SKIP_RESULT_FILES = {"ablation_report.json", "summary.json", "vision_report.json"}


def _eval_default_id(eval_path: Path) -> str:
    return eval_path.parent.name if eval_path.stem == "eval" else eval_path.stem


def _extract_grader_field(spec: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]] | None:
    if "grader" in spec and "graders" in spec:
        return None
    if isinstance(spec.get("grader"), dict):
        return spec["grader"]
    if isinstance(spec.get("graders"), list) and spec["graders"]:
        return spec["graders"]
    return None


def _evaluate_run_pass(
    result: dict[str, Any], grader: dict[str, Any] | list[dict[str, Any]] | None = None
) -> tuple[bool | None, dict[str, Any] | None]:
    meta = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    merged_meta = {**meta, **{k: result[k] for k in ("tainted", "timed_out", "error", "data_integrity_ok") if k in result}}
    answer = result.get("answer")
    grade_obj = result.get("grade") if isinstance(result.get("grade"), dict) else None
    if grade_obj is None and grader is not None and answer is not None:
        eval_spec = {"graders": grader} if isinstance(grader, list) else {"grader": grader}
        grade_obj = asdict(grade_eval(answer, eval_spec))

    # Saved ablation/overnight records carry authoritative strict score/passed fields.
    if isinstance(result.get("passed"), bool):
        return result["passed"], grade_obj
    if isinstance(result.get("score"), (int, float)):
        return bool(result["score"] == 1.0), grade_obj
    if grade_obj is not None:
        return is_passing_run(answer, bool(grade_obj.get("passed")), merged_meta), grade_obj
    if grader is not None:
        return False, None
    if any(merged_meta.get(k) for k in ("tainted", "timed_out", "error")) or merged_meta.get("data_integrity_ok") is False:
        return False, None
    return None, None


def load_source(
    *,
    manifest: Path | None = None,
    eval_path: Path | None = None,
    data_dir: Path | None = None,
    results_dir: Path | None = None,
) -> tuple[list[TaskEntry], str]:
    """Load real tasks or saved run records from disk without assuming machine paths."""
    if manifest is not None:
        if not manifest.is_file():
            raise ValueError(f"manifest not found: {manifest}")
        raw = json.loads(manifest.read_text(encoding="utf-8"))
        entries = raw.get("tasks") if isinstance(raw, dict) else raw
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"manifest contains no tasks: {manifest}")
        loaded: list[TaskEntry] = []
        for item in entries:
            item = {"eval_path": item} if isinstance(item, str) else item
            if not isinstance(item, dict) or not isinstance(item.get("eval_path"), str):
                raise ValueError("manifest entry must be a path string or object with 'eval_path'")
            ep = manifest.parent / item["eval_path"]
            if not ep.is_file():
                raise ValueError(f"eval file not found: {ep}")
            spec = json.loads(ep.read_text(encoding="utf-8"))
            if not isinstance(spec, dict):
                raise ValueError(f"eval spec must be a JSON object: {ep}")
            raw_dd = item.get("data_dir")
            explicit = manifest.parent / raw_dd if isinstance(raw_dd, str) and raw_dd.strip() else None
            resolved_data = _resolve_task_data_dir(ep, spec, explicit, manifest.parent)
            tid = str(spec.get("id", item.get("id", _eval_default_id(ep))))
            raw_spec_id = spec.get("id") or item.get("id")
            loaded.append(
                TaskEntry(
                    task_id=tid,
                    prompt=str(spec.get("task", "")),
                    data_dir=resolved_data,
                    eval_path=ep,
                    spec_id=str(raw_spec_id) if raw_spec_id else None,
                    grader=_extract_grader_field(spec),
                    status="ready",
                    source_label=manifest.name,
                )
            )
        return loaded, manifest.name

    if eval_path is not None:
        if not eval_path.is_file():
            raise ValueError(f"eval file not found: {eval_path}")
        spec = json.loads(eval_path.read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise ValueError(f"eval spec must be a JSON object: {eval_path}")
        resolved_data = _resolve_task_data_dir(eval_path, spec, data_dir, None)
        tid = str(spec.get("id", _eval_default_id(eval_path)))
        raw_spec_id = spec.get("id")
        return (
            [
                TaskEntry(
                    task_id=tid,
                    prompt=str(spec.get("task", "")),
                    data_dir=resolved_data,
                    eval_path=eval_path,
                    spec_id=str(raw_spec_id) if raw_spec_id else None,
                    grader=_extract_grader_field(spec),
                    status="ready",
                    source_label=eval_path.name,
                )
            ],
            eval_path.name,
        )

    if results_dir is not None:
        if not results_dir.is_dir():
            raise ValueError(f"results directory not found: {results_dir}")
        runs_dir = results_dir / "runs" if (results_dir / "runs").is_dir() else results_dir
        files = sorted(p for p in runs_dir.glob("*/result.json") if not p.is_symlink() and p.is_file()) + sorted(
            p
            for p in runs_dir.glob("*.json")
            if not p.is_symlink() and p.is_file() and p.name not in _SKIP_RESULT_FILES
        )
        if not files:
            raise ValueError(f"no run JSON files found in: {results_dir}")
        loaded = []
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            if not any(k in data for k in ("answer", "score", "passed", "metadata", "calls", "grade")):
                continue
            arm = data.get("arm")
            tid = str(data.get("task_id") or data.get("run_id") or path.stem)
            repeat = data.get("repeat")
            short_arm = str(arm).split(":", 1)[0] if arm else ""
            suffix_parts = [p for p in (short_arm, f"r{repeat}" if repeat is not None else "") if p]
            label = f"{tid} ({' '.join(suffix_parts)})" if suffix_parts else tid
            passed, _ = _evaluate_run_pass(data)
            status = "pass" if passed is True else ("fail" if passed is False else "done")
            loaded.append(
                TaskEntry(
                    task_id=label,
                    status=status,
                    source_label=results_dir.name,
                    result=data,
                )
            )
        if not loaded:
            raise ValueError(f"no readable run objects found in: {results_dir}")
        return loaded, results_dir.name

    return [], "no source loaded"


def format_result_summary(result: dict[str, Any], grader: dict[str, Any] | None = None) -> str:
    """Format a run record or live harness output into plain text with zero fabricated fields."""
    if not isinstance(result, dict):
        return "error: result payload is not a JSON object."

    if "vision_probe" in result:
        rows = result["vision_probe"]
        lines = ["vision probe"]
        for row in rows:
            verdict = "pass" if row.get("vision_verified") else "fail"
            model = row.get("model_seen") or row.get("model_requested") or "unknown"
            dur = row.get("duration_s")
            dur_s = f"{dur:.1f}s" if isinstance(dur, (int, float)) else "unknown"
            detail = row.get("reason") or row.get("error")
            err = f" ({detail})" if detail else ""
            lines.append(f"  {row.get('backend', 'unknown')}: {verdict}, model {model}, {dur_s}{err}")
        return "\n".join(lines)

    meta = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    answer = result.get("answer")
    passed, grade_obj = _evaluate_run_pass(result, grader)
    verdict = "pass" if passed is True else ("fail" if passed is False else "ungraded")

    duration = result.get("duration_s", meta.get("duration_s"))
    dur_str = f"{duration:.1f}s" if isinstance(duration, (int, float)) else "not recorded"
    cost = result.get("cost_usd", meta.get("cost_usd"))
    cost_str = f"${cost:.4f}" if isinstance(cost, (int, float)) else "not reported"
    tainted = result.get("tainted", meta.get("tainted"))
    integrity = result.get("data_integrity_ok", meta.get("data_integrity_ok"))
    timed_out = result.get("timed_out", meta.get("timed_out"))
    resolution = result.get("resolution", meta.get("resolution", "n/a"))
    prompt_ver = meta.get("prompt_version")
    error = result.get("error", meta.get("error"))

    lines = [
        f"verdict: {verdict}",
        f"duration: {dur_str}   cost: {cost_str}   resolution: {resolution}",
        f"timed_out: {timed_out}   tainted: {tainted}   data_integrity_ok: {integrity}",
    ]
    if prompt_ver:
        lines.append(f"prompt_version: {prompt_ver}")
    if error:
        lines.append(f"error: {error}")
    if grade_obj and grade_obj.get("reasoning"):
        lines.append(f"grader: {grade_obj['reasoning']}")
    elif result.get("reasoning"):
        lines.append(f"grader: {result['reasoning']}")

    calls = result.get("calls") or meta.get("calls") or []
    if calls:
        lines.append("")
        lines.append("calls:")
        for c in calls:
            role = c.get("role", "call")
            bname = c.get("backend_name", "unknown")
            model = c.get("model_seen") or c.get("model_requested") or "unknown"
            audit = "audited" if c.get("audit_available") else "unaudited"
            cdur = c.get("duration_s")
            cdur_s = f"{cdur:.1f}s" if isinstance(cdur, (int, float)) else "n/a"
            cerr = f", error: {c['error']}" if c.get("error") else ""
            lines.append(f"  {role}: {bname} ({model}), {audit}, {cdur_s}{cerr}")

    lines.append("")
    lines.append("answer:")
    lines.append(json.dumps(answer, indent=2, allow_nan=False) if answer is not None else "null")
    return "\n".join(lines)


class OpenSourceModal(ModalScreen[dict[str, Path | None] | None]):
    """Modal for loading a manifest JSON, single eval JSON, or results directory."""

    BINDINGS = [Binding("escape", "cancel", "close", show=False)]

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-card"):
            yield Label("open source", id="modal-title")
            yield Label(
                "Enter a path to a manifest JSON, an eval JSON, or a saved results directory.",
                id="modal-hint",
            )
            yield Label("path", classes="field-label")
            yield Input(placeholder="/path/to/manifest.json or eval.json or results/", id="modal-path")
            yield Label("data directory (optional, used with a single eval JSON)", classes="field-label")
            yield Input(placeholder="leave empty to resolve from eval JSON", id="modal-data")
            yield Static("", id="modal-error", markup=False)
            with Horizontal(id="modal-actions"):
                yield Button("load source", id="modal-submit", classes="pill-btn")
                yield Button("close", id="modal-close", classes="quiet-btn")

    def on_mount(self) -> None:
        self.query_one("#modal-path", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _try_submit(self) -> None:
        raw = self.query_one("#modal-path", Input).value.strip()
        raw_data = self.query_one("#modal-data", Input).value.strip()
        err = self.query_one("#modal-error", Static)
        if not raw:
            err.update("error: enter a file or directory path.")
            return
        try:
            target = Path(raw).expanduser()
            data_path = Path(raw_data).expanduser() if raw_data else None
        except RuntimeError as exc:
            err.update(f"error: invalid path: {exc}")
            return
        if not target.exists():
            err.update(f"error: path not found: {target}")
            return
        if data_path is not None and not data_path.is_dir():
            err.update(f"error: data directory not found: {data_path}")
            return
        if target.is_dir():
            self.dismiss({"manifest": None, "eval_path": None, "data_dir": None, "results_dir": target})
            return
        try:
            parsed = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            err.update(f"error: could not parse JSON: {exc}")
            return
        if isinstance(parsed, list) or (isinstance(parsed, dict) and "tasks" in parsed):
            self.dismiss({"manifest": target, "eval_path": None, "data_dir": None, "results_dir": None})
            return
        if isinstance(parsed, dict) and "task" in parsed:
            self.dismiss({"manifest": None, "eval_path": target, "data_dir": data_path, "results_dir": None})
            return
        err.update("error: JSON must be a task manifest or an eval spec with a 'task' field.")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "modal-close":
            self.dismiss(None)
        elif event.button.id == "modal-submit":
            self._try_submit()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self._try_submit()


class KusudamaApp(App[None]):
    """Kusudama terminal workstation."""

    TITLE = "Kusudama"

    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("o", "open_source", "open"),
        Binding("t", "toggle_theme", "theme"),
        Binding("n", "new_custom", "custom"),
        Binding("r", "run_task", "run"),
        Binding("v", "verify_vision", "vision"),
        Binding("1", "tab_run", "run tab", show=False),
        Binding("2", "tab_data", "data tab", show=False),
        Binding("3", "tab_result", "result tab", show=False),
        Binding("ctrl+q", "quit_app", "quit", show=False, priority=True),
        Binding("q", "quit_app", "quit"),
    ]

    CSS = """
    Screen {
        background: $tx-ground;
        color: $tx-ink;
        layout: vertical;
    }

    #topbar {
        height: 3;
        background: $tx-surface;
        color: $tx-ink;
        padding: 0 2;
        align: left middle;
    }

    #brand {
        width: 1fr;
        color: $tx-ink;
        text-style: bold;
    }

    #source-label {
        width: auto;
        color: $tx-muted;
        padding: 0 2;
    }

    #topbar-actions {
        width: auto;
        height: 3;
        align: right middle;
    }

    #workspace {
        height: 1fr;
        padding: 1 2;
    }

    #workspace.wide {
        layout: horizontal;
    }

    #workspace.narrow {
        layout: vertical;
        padding: 0 1;
    }

    #task-rail {
        width: 38;
        height: 1fr;
        background: $tx-surface;
        padding: 1 2;
        margin: 0 2 0 0;
    }

    #workspace.narrow #task-rail {
        width: 1fr;
        height: 6;
        padding: 0 1;
        margin: 0 0 1 0;
    }

    #detail-pane {
        width: 1fr;
        height: 1fr;
        background: $tx-surface;
        padding: 1 2;
    }

    #workspace.narrow #detail-pane {
        padding: 0 1;
    }

    #workspace.narrow #rail-header {
        margin: 0;
    }

    #workspace.narrow #btn-new-task {
        height: 1;
        border: none;
    }

    #workspace.narrow #btn-new-task:focus {
        background: $tx-accent;
        color: $tx-on-accent;
        text-style: bold;
    }

    #workspace.narrow TextArea {
        height: 3;
    }

    #workspace.narrow #run-footer {
        padding: 0;
    }

    #workspace.narrow #action-row {
        margin: 0;
    }

    #workspace.narrow #action-row Button {
        height: 1;
        border: none;
    }

    #workspace.narrow #action-row Button:focus {
        background: $tx-accent;
        color: $tx-on-accent;
        text-style: bold;
    }

    .section-heading {
        color: $tx-ink;
        text-style: bold;
        margin: 0 0 1 0;
    }

    .field-label {
        color: $tx-muted;
        margin: 0;
    }

    #rail-header {
        height: auto;
        align: left middle;
        margin: 0 0 1 0;
    }

    #rail-header .section-heading {
        width: 1fr;
        margin: 0;
    }

    #task-list {
        height: 1fr;
        background: $tx-raised;
        color: $tx-ink;
        border: solid $tx-muted;
    }

    #task-list:focus {
        border: heavy $tx-accent;
    }

    #task-list > ListItem {
        padding: 0 1;
        color: $tx-ink;
        background: $tx-raised;
    }

    #task-list > ListItem.-highlight,
    #task-list:focus > ListItem.-highlight {
        background: $tx-accent;
        color: $tx-on-accent;
        text-style: bold;
    }

    #rail-empty {
        height: 1fr;
        background: $tx-raised;
        padding: 1 2;
        color: $tx-muted;
    }

    #rail-empty-copy {
        color: $tx-muted;
        margin: 0 0 1 0;
    }

    TabbedContent {
        height: 1fr;
        background: $tx-surface;
    }

    Tabs {
        background: $tx-surface;
        color: $tx-muted;
    }

    Tab {
        color: $tx-muted;
        background: $tx-surface;
        padding: 0 2;
    }

    Tab.-active {
        color: $tx-ink;
        text-style: bold;
    }

    Tabs:focus Tab.-active {
        background: $tx-accent;
        color: $tx-on-accent;
        text-style: bold;
    }

    Underline > .underline--bar {
        color: $tx-accent;
        background: $tx-line;
    }

    ContentSwitcher {
        height: 1fr;
        background: $tx-surface;
    }

    TabPane {
        padding: 1 0 0 0;
        height: 1fr;
    }

    .pane-scroll {
        height: 1fr;
    }

    Input {
        background: $tx-raised;
        color: $tx-ink;
        border: solid $tx-muted;
    }

    Input > .input--placeholder {
        color: $tx-muted;
    }

    Input:focus {
        border: heavy $tx-accent;
    }

    TextArea {
        height: 5;
        background: $tx-raised;
        color: $tx-ink;
        border: solid $tx-muted;
    }

    TextArea:focus {
        border: heavy $tx-accent;
    }

    Select {
        background: $tx-raised;
        color: $tx-ink;
    }

    SelectCurrent {
        background: $tx-raised;
        color: $tx-ink;
        border: solid $tx-muted;
    }

    Select:focus > SelectCurrent {
        border: heavy $tx-accent;
    }

    SelectOverlay, OptionList {
        background: $tx-raised;
        color: $tx-ink;
        border: solid $tx-accent;
    }

    OptionList > .option-list--option-highlighted {
        background: $tx-accent;
        color: $tx-on-accent;
        text-style: bold;
    }

    Checkbox {
        background: transparent;
        color: $tx-ink;
        border: none;
        padding: 0 1 0 0;
    }

    Checkbox > .toggle--button {
        background: $tx-raised;
        color: $tx-raised;
    }

    Checkbox.-on > .toggle--button {
        background: $tx-accent;
        color: $tx-on-accent;
        text-style: bold;
    }

    Checkbox:focus {
        color: $tx-accent;
        text-style: bold underline;
    }

    .row-grid {
        height: auto;
        margin: 0;
    }

    .row-cell {
        width: 1fr;
        height: auto;
        margin: 0 1 0 0;
    }

    #toggles-row {
        height: auto;
        margin: 1 0;
    }

    #run-footer {
        height: auto;
        padding: 1 0 0 0;
        border-top: solid $tx-line;
    }

    #action-row {
        height: auto;
        margin: 0 0 1 0;
    }

    Button {
        min-width: 10;
        height: 3;
        margin: 0 1 0 0;
        border: solid $tx-muted;
        background: $tx-raised;
        color: $tx-ink;
    }

    Button:focus {
        border: heavy $tx-accent;
        text-style: bold;
    }

    Button.pill-btn {
        background: $tx-pill;
        color: $tx-on-pill;
        border: solid $tx-pill;
        text-style: bold;
    }

    Button.pill-btn:focus {
        border: heavy $tx-accent;
    }

    Button.quiet-btn {
        background: $tx-raised;
        color: $tx-ink;
        border: solid $tx-muted;
    }

    Button.quiet-btn:focus {
        border: heavy $tx-accent;
    }

    Button.topbar-btn {
        height: 3;
        min-width: 8;
        margin: 0 0 0 1;
        background: $tx-raised;
        color: $tx-ink;
        border: solid $tx-muted;
    }

    Button.topbar-btn:focus {
        border: heavy $tx-accent;
    }

    Button:disabled {
        opacity: 0.45;
    }

    #status-banner {
        background: $tx-raised;
        color: $tx-ink;
        padding: 0 2;
        margin: 0;
        border: solid $tx-line;
    }

    #status-banner.is-error {
        color: $tx-attention;
        border: solid $tx-attention;
    }

    #status-banner.is-loading {
        color: $tx-accent;
        border: solid $tx-accent;
    }

    .output-box {
        background: $tx-raised;
        color: $tx-ink;
        padding: 1 2;
        margin: 1 0 0 0;
        border: solid $tx-line;
    }

    .output-box.is-error {
        color: $tx-attention;
        border: solid $tx-attention;
    }

    #keybar {
        height: 1;
        background: $tx-sunken;
        color: $tx-muted;
        padding: 0 2;
    }

    #result-note {
        color: $tx-accent;
        height: auto;
        margin: 1 0 0 0;
    }

    #result-note.is-error {
        color: $tx-attention;
    }

    OpenSourceModal {
        align: center middle;
        background: $tx-ground 60%;
    }

    #modal-card {
        width: 72;
        max-width: 92%;
        height: auto;
        background: $tx-surface;
        border: solid $tx-accent;
        padding: 1 2;
    }

    #modal-title {
        color: $tx-ink;
        text-style: bold;
        margin: 0 0 1 0;
    }

    #modal-hint {
        color: $tx-muted;
        margin: 0 0 1 0;
    }

    #modal-error {
        color: $tx-attention;
        height: auto;
        margin: 1 0 0 0;
    }

    #modal-actions {
        height: auto;
        margin: 1 0 0 0;
    }
    """

    def __init__(
        self,
        *,
        manifest: Path | None = None,
        eval_path: Path | None = None,
        data_dir: Path | None = None,
        results_dir: Path | None = None,
        initial_theme: str = "night",
        command_runner: Any | None = None,
    ) -> None:
        super().__init__()
        self._initial_sources = {
            "manifest": manifest,
            "eval_path": eval_path,
            "data_dir": data_dir,
            "results_dir": results_dir,
        }
        self._initial_theme_name = "kusudama-paper" if initial_theme == "paper" else "kusudama-night"
        self._command_runner = command_runner
        self.tasks: list[TaskEntry] = []
        self.active_index: int | None = None
        self.source_name: str = "no source loaded"
        self._active_proc: asyncio.subprocess.Process | None = None
        self._active_task: asyncio.Task[Any] | None = None
        self._run_started_at: float | None = None
        self._active_op_label: str = ""
        self._cancelled = False
        self._last_result: dict[str, Any] | None = None
        self._vision_probe_results: dict[str, dict[str, Any]] = {
            name: {"backend": name, "vision_verified": True}
            for name in HarnessConfig.vision_verified_backends
        }
        self._vision_report_path: Path | None = None
        self._tick_timer = None

    def get_theme_variable_defaults(self) -> dict[str, str]:
        return dict(NIGHT_VARS)

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static("Kusudama", id="brand", markup=False)
            yield Static(self.source_name, id="source-label", markup=False)
            with Horizontal(id="topbar-actions"):
                yield Button("open", id="btn-open", classes="topbar-btn")
                yield Button("theme: night", id="btn-theme", classes="topbar-btn")
                yield Button("quit", id="btn-quit", classes="topbar-btn")

        with Horizontal(id="workspace", classes="wide"):
            with Vertical(id="task-rail"):
                with Horizontal(id="rail-header"):
                    yield Label("tasks", classes="section-heading")
                    yield Button("new", id="btn-new-task", classes="quiet-btn")
                yield ListView(id="task-list")
                with Vertical(id="rail-empty"):
                    yield Static(
                        "No tasks loaded yet. Open a manifest, eval JSON, or results folder, "
                        "or enter a custom prompt and data directory on the right.",
                        id="rail-empty-copy",
                    )
                    yield Button("open source", id="btn-empty-open", classes="pill-btn")

            with Vertical(id="detail-pane"):
                with TabbedContent(initial="tab-run", id="tabs"):
                    with TabPane("run", id="tab-run"):
                        with VerticalScroll(classes="pane-scroll"):
                            yield Label("prompt", classes="field-label")
                            yield TextArea("", id="input-prompt")
                            yield Label("data directory", classes="field-label")
                            yield Input(placeholder="/path/to/task/data", id="input-data-dir")
                            with Horizontal(classes="row-grid"):
                                with Vertical(classes="row-cell"):
                                    yield Label("mode", classes="field-label")
                                    yield Select(MODE_OPTIONS, value="single", allow_blank=False, id="select-mode")
                                with Vertical(classes="row-cell"):
                                    yield Label("primary backend", classes="field-label")
                                    yield Select(
                                        BACKEND_OPTIONS,
                                        value="claude",
                                        allow_blank=False,
                                        id="select-primary",
                                    )
                                with Vertical(classes="row-cell"):
                                    yield Label("timeout (s)", classes="field-label")
                                    yield Input(value="600", placeholder="600", id="input-timeout")
                            with Horizontal(classes="row-grid", id="panel-row"):
                                with Vertical(classes="row-cell"):
                                    yield Label("secondary backend (panel)", classes="field-label")
                                    yield Select(
                                        BACKEND_OPTIONS,
                                        value="codex",
                                        allow_blank=False,
                                        id="select-secondary",
                                    )
                                with Vertical(classes="row-cell"):
                                    yield Label("adjudicator (panel)", classes="field-label")
                                    yield Select(
                                        BACKEND_OPTIONS,
                                        value="claude",
                                        allow_blank=False,
                                        id="select-adjudicator",
                                    )
                            with Horizontal(id="toggles-row"):
                                yield Checkbox("toolkit", value=False, id="chk-toolkit")
                                yield Checkbox("checklists", value=False, id="chk-checklists")
                                yield Checkbox("critic", value=False, id="chk-critic")
                                yield Checkbox("strict vision gate", value=True, id="chk-vision-gate")
                        with Vertical(id="run-footer"):
                            with Horizontal(id="action-row"):
                                yield Button("run task", id="btn-run", classes="pill-btn")
                                yield Button("verify vision", id="btn-vision", classes="quiet-btn")
                                yield Button("cancel", id="btn-cancel", classes="quiet-btn", disabled=True)
                            yield Static(
                                "ready. Select a task or enter a prompt and data directory, then choose run task.",
                                id="status-banner",
                                markup=False,
                            )

                    with TabPane("data", id="tab-data"):
                        with VerticalScroll(classes="pane-scroll"):
                            yield Button("inspect data & contract", id="btn-inspect", classes="quiet-btn")
                            yield Static(
                                "No inspection yet. Enter a prompt and data directory or select a task, "
                                "then choose inspect data & contract.",
                                id="data-output",
                                classes="output-box",
                                markup=False,
                            )

                    with TabPane("result", id="tab-result"):
                        with VerticalScroll(classes="pane-scroll"):
                            yield Button("validate current answer", id="btn-validate", classes="quiet-btn", disabled=True)
                            yield Static("", id="result-note", markup=False)
                            yield Static(
                                "No run result yet. Run a task from the run tab or open a saved results folder with o.",
                                id="result-output",
                                classes="output-box",
                                markup=False,
                            )

        yield Static(
            "o open  n custom  r run  v vision  t theme  1-3 tabs  tab focus  q quit",
            id="keybar",
            markup=False,
        )

    def on_mount(self) -> None:
        self.animation_level = "none"
        self.register_theme(NIGHT_THEME)
        self.register_theme(PAPER_THEME)
        self.theme = self._initial_theme_name
        self._sync_theme_button()
        self._sync_panel_row()
        self._apply_breakpoint(self.size.width, self.size.height)
        self._tick_timer = self.set_interval(1.0, self._update_elapsed_timer)

        src = self._initial_sources
        if any(src[k] is not None for k in ("manifest", "eval_path", "results_dir")):
            self._load_and_render(**src)
        else:
            if src["data_dir"] is not None:
                self.query_one("#input-data-dir", Input).value = str(src["data_dir"])
            self._refresh_task_rail()
        self._sync_validate_button()

    def on_resize(self, event: Resize) -> None:
        self._apply_breakpoint(event.size.width, event.size.height)

    def _apply_breakpoint(self, width: int, height: int = 40) -> None:
        ws = self.query_one("#workspace")
        if width < 100 or height < 28:
            ws.remove_class("wide")
            ws.add_class("narrow")
        else:
            ws.remove_class("narrow")
            ws.add_class("wide")

    def _sync_panel_row(self) -> None:
        mode = str(self.query_one("#select-mode", Select).value)
        critic = bool(self.query_one("#chk-critic", Checkbox).value)
        self.query_one("#panel-row").display = mode == "panel" or critic
        self.query_one("#select-adjudicator", Select).disabled = mode != "panel"

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "select-mode":
            self._sync_panel_row()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        if event.checkbox.id == "chk-critic":
            self._sync_panel_row()

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        if event.pane.id == "tab-data":
            self._render_inspection()
        elif event.pane.id == "tab-result":
            self._sync_validate_button()

    def _sync_validate_button(self) -> None:
        has_answer = isinstance(self._last_result, dict) and "answer" in self._last_result
        has_prompt = bool(self.query_one("#input-prompt", TextArea).text.strip())
        self.query_one("#btn-validate", Button).disabled = not (has_answer and has_prompt)

    def _clear_result_view(self) -> None:
        self._last_result = None
        note = self.query_one("#result-note", Static)
        note.remove_class("is-error")
        note.update("")
        box = self.query_one("#result-output", Static)
        box.remove_class("is-error")
        box.update("No run result yet. Run a task from the run tab or open a saved results folder with o.")
        self._sync_validate_button()

    def _sync_theme_button(self) -> None:
        btn = self.query_one("#btn-theme", Button)
        btn.label = "theme: paper" if self.theme == "kusudama-paper" else "theme: night"

    def _set_status(self, message: str, *, state: str = "idle") -> None:
        banner = self.query_one("#status-banner", Static)
        banner.remove_class("is-error", "is-loading")
        if state == "error":
            banner.add_class("is-error")
        elif state == "loading":
            banner.add_class("is-loading")
        banner.update(message)

    def _set_running_controls(self, running: bool) -> None:
        self.query_one("#btn-run", Button).disabled = running
        self.query_one("#btn-vision", Button).disabled = running
        self.query_one("#btn-cancel", Button).disabled = not running

    def _update_elapsed_timer(self) -> None:
        if self._run_started_at is not None and self._active_task is not None and not self._active_task.done():
            elapsed = int(time.monotonic() - self._run_started_at)
            self._set_status(f"{self._active_op_label} ({elapsed}s elapsed). Choose cancel to stop.", state="loading")

    def _refresh_task_rail(self) -> None:
        lv = self.query_one("#task-list", ListView)
        empty = self.query_one("#rail-empty")
        lv.clear()
        self.query_one("#source-label", Static).update(self.source_name)
        if not self.tasks:
            lv.display = False
            empty.display = True
            return
        lv.display = True
        empty.display = False
        for idx, entry in enumerate(self.tasks):
            lv.append(TaskListItem(idx, _format_task_row(entry)))
        if self.active_index is not None and 0 <= self.active_index < len(self.tasks):
            lv.index = self.active_index

    def _update_task_row(self, idx: int) -> None:
        lv = self.query_one("#task-list", ListView)
        for child in lv.children:
            if isinstance(child, TaskListItem) and child.task_index == idx:
                child.query_one(Label).update(_format_task_row(self.tasks[idx]))
                return

    def _load_and_render(
        self,
        *,
        manifest: Path | None = None,
        eval_path: Path | None = None,
        data_dir: Path | None = None,
        results_dir: Path | None = None,
    ) -> None:
        try:
            loaded, label = load_source(
                manifest=manifest, eval_path=eval_path, data_dir=data_dir, results_dir=results_dir
            )
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"error: {exc}", state="error")
            return
        self.tasks = loaded
        self.source_name = label
        self.active_index = 0 if loaded else None
        self._refresh_task_rail()
        if loaded:
            self._select_task(0)
            self._set_status(f"loaded {len(loaded)} item(s) from {label}.", state="idle")
        else:
            self._set_status("no tasks found in source.", state="idle")

    def _show_result_tab(self) -> None:
        def _switch() -> None:
            if not self.is_mounted:
                return
            self.query_one("#tabs", TabbedContent).active = "tab-result"
            btn = self.query_one("#btn-validate", Button)
            if not btn.disabled:
                btn.focus()

        self.call_after_refresh(_switch)

    def _select_task(self, idx: int) -> None:
        if not (0 <= idx < len(self.tasks)):
            return
        self.active_index = idx
        lv = self.query_one("#task-list", ListView)
        if lv.index != idx:
            lv.index = idx
        entry = self.tasks[idx]
        self.query_one("#input-prompt", TextArea).load_text(entry.prompt)
        self.query_one("#input-data-dir", Input).value = str(entry.data_dir) if entry.data_dir else ""
        if entry.result is not None:
            self._last_result = entry.result
            self._render_result(entry.result, entry.grader)
            self._show_result_tab()
        else:
            self._clear_result_view()
            self._render_inspection()

    def _render_result(self, payload: Any, grader: dict[str, Any] | None = None) -> None:
        note = self.query_one("#result-note", Static)
        note.remove_class("is-error")
        note.update("")
        box = self.query_one("#result-output", Static)
        box.remove_class("is-error")
        if isinstance(payload, dict) and (
            payload.get("error") or (isinstance(payload.get("metadata"), dict) and payload["metadata"].get("error"))
        ):
            box.add_class("is-error")
        box.update(format_result_summary(payload, grader))
        self._sync_validate_button()

    def _render_inspection(self) -> None:
        box = self.query_one("#data-output", Static)
        box.remove_class("is-error")
        prompt = self.query_one("#input-prompt", TextArea).text.strip()
        raw_dir = self.query_one("#input-data-dir", Input).value.strip()
        if not prompt and not raw_dir:
            box.update(
                "No prompt or data directory entered. Fill in the run tab or open a task source, "
                "then choose inspect data & contract."
            )
            return

        sections: list[str] = []
        has_error = False
        if raw_dir:
            try:
                data_path = _validate_data_dir(raw_dir)
                info = inspect_workspace(data_path)
            except (OSError, ValueError, RuntimeError) as exc:
                sections.append(f"error: {exc}")
                has_error = True
            else:
                sections.append("workspace")
                sections.append(
                    f"  files: {info['total_files']}   images: {info['image_count']}   "
                    f"truncated: {info['truncated']}"
                )
                listed = info.get("files", [])
                for f in listed[:25]:
                    parts = [f.get("extension") or "file", f"{f.get('size_bytes', 0)} bytes"]
                    if f.get("row_count") is not None and f.get("column_count") is not None:
                        parts.append(f"{f['row_count']} rows x {f['column_count']} cols")
                    elif f.get("column_count") is not None:
                        parts.append(f"{f['column_count']} cols")
                    elif "columns" in f:
                        parts.append(f"{len(f['columns'])} cols")
                    if f.get("width") is not None and f.get("height") is not None:
                        fmt = f" {f['format']}" if f.get("format") else ""
                        parts.append(f"{f['width']}x{f['height']}{fmt}")
                    if f.get("error"):
                        parts.append(f"error: {f['error']}")
                    sections.append(f"  {f['path']} ({', '.join(parts)})")
                if len(listed) > 25:
                    sections.append(f"  ... and {len(listed) - 25} more files")
        if prompt:
            parsed = parse_task_contract(prompt)
            sections.append("")
            sections.append("contract")
            sections.append(
                f"  format: {parsed.format_kind}   ambiguous: {parsed.is_ambiguous}   "
                f"exact_count: {parsed.exact_count}"
            )
            sections.append(f"  required_keys: {', '.join(parsed.required_keys) or 'none detected'}")
            for fname, spec in parsed.fields.items():
                detail = spec.kind or "unknown"
                if spec.item_kind:
                    detail += f"[{spec.item_kind}]"
                if spec.allowed:
                    detail += f" in {', '.join(spec.allowed)}"
                sections.append(f"  field {fname}: {detail}")
        if has_error:
            box.add_class("is-error")
        box.update("\n".join(sections))

    def _validate_current_answer(self) -> None:
        note = self.query_one("#result-note", Static)
        note.remove_class("is-error")
        if self._last_result is None or not isinstance(self._last_result, dict) or "answer" not in self._last_result:
            note.add_class("is-error")
            note.update("error: no answer available to validate yet. Run a task or open a results folder first.")
            return
        prompt = self.query_one("#input-prompt", TextArea).text.strip()
        if not prompt:
            note.add_class("is-error")
            note.update("error: enter or load a task prompt on the run tab before validating the answer.")
            return
        parsed = parse_task_contract(prompt)
        errors = validate_answer(self._last_result.get("answer"), parsed)
        verdict = "valid" if not errors else "invalid"
        msg = f"contract validation: {verdict} (format={parsed.format_kind}, ambiguous={parsed.is_ambiguous})"
        if errors:
            msg += "\n  " + "\n  ".join(errors)
            note.add_class("is-error")
        note.update(msg)

    def _build_run_command(self, out_file: Path, prompt_file: Path) -> tuple[list[str], TaskEntry | None]:
        prompt = self.query_one("#input-prompt", TextArea).text.strip()
        raw_dir = self.query_one("#input-data-dir", Input).value.strip()
        raw_timeout = self.query_one("#input-timeout", Input).value.strip()
        if not prompt:
            raise ValueError("enter a task prompt before running.")
        if not raw_dir:
            raise ValueError("enter a data directory path before running.")
        data_path = Path(raw_dir).expanduser()
        if not data_path.is_dir():
            raise ValueError(f"data directory not found: {data_path}")
        try:
            timeout_s = int(raw_timeout)
        except ValueError as exc:
            raise ValueError("timeout must be a whole number of seconds.") from exc
        if timeout_s < 30:
            raise ValueError("timeout must be at least 30 seconds.")

        mode = str(self.query_one("#select-mode", Select).value)
        primary = str(self.query_one("#select-primary", Select).value)
        secondary = str(self.query_one("#select-secondary", Select).value)
        adjudicator = str(self.query_one("#select-adjudicator", Select).value)

        cmd = [sys.executable, "-B", "-m", "kusudama", "run"]
        entry = (
            self.tasks[self.active_index]
            if self.active_index is not None and 0 <= self.active_index < len(self.tasks)
            else None
        )
        same_prompt = entry is not None and prompt == entry.prompt.strip()
        same_data = (
            entry is not None
            and entry.data_dir is not None
            and data_path.resolve() == entry.data_dir.expanduser().resolve()
        )
        launched_entry: TaskEntry | None = None
        if entry is not None and entry.eval_path is not None and same_prompt and same_data:
            cmd.extend(["--eval", str(entry.eval_path)])
            launched_entry = entry
        else:
            prompt_file.write_text(prompt, encoding="utf-8")
            cmd.extend(["--prompt-file", str(prompt_file)])
            if entry is not None and entry.spec_id:
                cmd.extend(["--eval-id", entry.spec_id])
        cmd.extend(
            [
                "--data-dir",
                str(data_path),
                "--mode",
                mode,
                "--backend",
                primary,
                "--secondary-backend",
                secondary,
                "--adjudicator-backend",
                adjudicator,
                "--timeout",
                str(timeout_s),
                "--out",
                str(out_file),
            ]
        )
        if self._vision_report_path is not None and self._vision_report_path.is_file():
            cmd.extend(["--vision-report", str(self._vision_report_path)])
        if self.query_one("#chk-toolkit", Checkbox).value:
            cmd.append("--toolkit")
        if self.query_one("#chk-checklists", Checkbox).value:
            cmd.append("--checklists")
        if self.query_one("#chk-critic", Checkbox).value:
            cmd.append("--critic")
        if not self.query_one("#chk-vision-gate", Checkbox).value:
            cmd.append("--no-strict-vision-gate")
        return cmd, launched_entry

    def _build_vision_command(self, out_file: Path) -> list[str]:
        mode = str(self.query_one("#select-mode", Select).value)
        critic = bool(self.query_one("#chk-critic", Checkbox).value)
        primary = str(self.query_one("#select-primary", Select).value)
        selected = [primary]
        if mode == "panel" or critic:
            selected.append(str(self.query_one("#select-secondary", Select).value))
        if mode == "panel":
            selected.append(str(self.query_one("#select-adjudicator", Select).value))
        backends = list(dict.fromkeys(selected))
        return [
            sys.executable,
            "-B",
            "-m",
            "kusudama",
            "verify-vision",
            "--backends",
            *backends,
            "--timeout",
            "180",
            "--out",
            str(out_file),
        ]

    async def _terminate_active_proc(self) -> None:
        proc = self._active_proc
        if proc is None or proc.returncode is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    async def _execute_subprocess(
        self,
        cmd: list[str],
        out_file: Path,
        *,
        kind: str,
        launched_entry: TaskEntry | None = None,
    ) -> None:
        self._cancelled = False
        self._run_started_at = time.monotonic()
        self._active_op_label = "running vision probe" if kind == "vision" else "running task"
        self._set_running_controls(True)
        self._set_status(f"{self._active_op_label} (0s elapsed). Choose cancel to stop.", state="loading")

        try:
            if self._command_runner is not None:
                rc, stderr_text = await self._command_runner(cmd, out_file)
            else:
                env = dict(os.environ)
                repo_root = str(Path(__file__).resolve().parents[1])
                env["PYTHONPATH"] = f"{repo_root}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_root
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                    env=env,
                )
                self._active_proc = proc
                _, stderr_bytes = await proc.communicate()
                rc = proc.returncode if proc.returncode is not None else 1
                stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()

            if self._cancelled:
                if self.is_mounted:
                    self._set_status("cancelled. Child process group stopped.", state="idle")
                return
            if rc != 0 or not out_file.is_file():
                detail = stderr_text.splitlines()[-1] if stderr_text else f"exit code {rc}"
                if self.is_mounted:
                    self._set_status(f"error: {self._active_op_label} failed ({detail}).", state="error")
                return

            payload = json.loads(out_file.read_text(encoding="utf-8"))
            if not self.is_mounted:
                return
            if kind == "vision":
                if isinstance(payload, list):
                    for row in payload:
                        if isinstance(row, dict) and isinstance(row.get("backend"), str):
                            self._vision_probe_results[row["backend"]] = row
                if self._vision_report_path is not None:
                    shutil.rmtree(self._vision_report_path.parent, ignore_errors=True)
                vdir = Path(tempfile.mkdtemp(prefix="kusudama-vision-"))
                vfile = vdir / "vision.json"
                vfile.write_text(
                    json.dumps(list(self._vision_probe_results.values()), indent=2, allow_nan=False),
                    encoding="utf-8",
                )
                self._vision_report_path = vfile
                wrapped = {"vision_probe": payload}
                self._last_result = wrapped
                self._render_result(wrapped)
                self._show_result_tab()
                self._set_status("vision probe complete. Verified backends merged for subsequent runs.", state="idle")
            else:
                grader = launched_entry.grader if launched_entry is not None else None
                in_current_list = launched_entry is not None and any(item is launched_entry for item in self.tasks)
                if launched_entry is not None:
                    launched_entry.result = payload
                    passed, _ = _evaluate_run_pass(payload, grader)
                    launched_entry.status = "pass" if passed is True else ("fail" if passed is False else "done")
                    for idx, item in enumerate(self.tasks):
                        if item is launched_entry:
                            self._update_task_row(idx)
                            break
                if launched_entry is None:
                    still_selected = self.active_index is None
                else:
                    still_selected = (
                        self.active_index is not None
                        and 0 <= self.active_index < len(self.tasks)
                        and self.tasks[self.active_index] is launched_entry
                    )
                if still_selected:
                    self._last_result = payload
                    self._render_result(payload, grader)
                    self._show_result_tab()
                    self._set_status("run complete. Review verdict and audit log on the result tab.", state="idle")
                elif launched_entry is None:
                    self._set_status("custom run complete (view switched to another task).", state="idle")
                elif in_current_list:
                    self._set_status(
                        f"run complete for {launched_entry.task_id}. Select it in tasks to view result.",
                        state="idle",
                    )
                else:
                    self._set_status(
                        f"run complete for {launched_entry.task_id} (previous source replaced).",
                        state="idle",
                    )
        except asyncio.CancelledError:
            await self._terminate_active_proc()
            if self.is_mounted:
                self._set_status("cancelled. Child process group stopped.", state="idle")
        except Exception as exc:  # noqa: BLE001
            if self.is_mounted:
                self._set_status(f"error: {type(exc).__name__}: {exc}", state="error")
        finally:
            shutil.rmtree(out_file.parent, ignore_errors=True)
            self._active_proc = None
            self._run_started_at = None
            if self.is_mounted:
                self._set_running_controls(False)

    def _start_job(self, kind: str) -> None:
        if self._active_task is not None and not self._active_task.done():
            self._set_status("a run is already in progress. Choose cancel first.", state="error")
            return
        tmp_dir = Path(tempfile.mkdtemp(prefix="kusudama-tui-"))
        out_file = tmp_dir / "out.json"
        prompt_file = out_file.with_suffix(".prompt.txt")
        launched_entry: TaskEntry | None = None
        try:
            if kind == "vision":
                cmd = self._build_vision_command(out_file)
            else:
                cmd, launched_entry = self._build_run_command(out_file, prompt_file)
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._set_status(f"error: {exc}", state="error")
            return
        self._active_task = asyncio.create_task(
            self._execute_subprocess(cmd, out_file, kind=kind, launched_entry=launched_entry)
        )

    def action_open_source(self) -> None:
        def _after_modal(selection: dict[str, Path | None] | None) -> None:
            if selection is not None:
                self._load_and_render(**selection)

        self.push_screen(OpenSourceModal(), _after_modal)

    def action_toggle_theme(self) -> None:
        self.theme = "kusudama-paper" if self.theme == "kusudama-night" else "kusudama-night"
        self._sync_theme_button()

    def action_new_custom(self) -> None:
        self.active_index = None
        self.query_one("#input-prompt", TextArea).load_text("")
        self.query_one("#input-data-dir", Input).value = ""
        self._clear_result_view()
        self.query_one("#tabs", TabbedContent).active = "tab-run"
        self.query_one("#input-prompt", TextArea).focus()
        self._set_status("custom task form cleared. Enter a prompt and data directory.", state="idle")

    def action_run_task(self) -> None:
        self._start_job("run")

    def action_verify_vision(self) -> None:
        self._start_job("vision")

    def action_tab_run(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "tab-run"

    def action_tab_data(self) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        if tabs.active == "tab-data":
            self._render_inspection()
        else:
            tabs.active = "tab-data"

    def action_tab_result(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "tab-result"
        self._sync_validate_button()

    async def _cancel_active_job(self) -> None:
        self._cancelled = True
        await self._terminate_active_proc()
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass

    async def action_quit_app(self) -> None:
        await self._cancel_active_job()
        self.exit()

    async def on_unmount(self) -> None:
        await self._cancel_active_job()
        if self._vision_report_path is not None:
            shutil.rmtree(self._vision_report_path.parent, ignore_errors=True)
            self._vision_report_path = None

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid in ("btn-open", "btn-empty-open"):
            self.action_open_source()
        elif bid == "btn-theme":
            self.action_toggle_theme()
        elif bid == "btn-quit":
            await self.action_quit_app()
        elif bid == "btn-new-task":
            self.action_new_custom()
        elif bid == "btn-run":
            self.action_run_task()
        elif bid == "btn-vision":
            self.action_verify_vision()
        elif bid == "btn-cancel":
            await self._cancel_active_job()
        elif bid == "btn-inspect":
            self._render_inspection()
        elif bid == "btn-validate":
            self._validate_current_answer()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if isinstance(event.item, TaskListItem):
            self._select_task(event.item.task_index)


def run_tui(
    *,
    manifest: Path | None = None,
    eval_path: Path | None = None,
    data_dir: Path | None = None,
    results_dir: Path | None = None,
    theme: str = "night",
) -> int:
    app = KusudamaApp(
        manifest=manifest,
        eval_path=eval_path,
        data_dir=data_dir,
        results_dir=results_dir,
        initial_theme=theme,
    )
    app.run()
    return 0
