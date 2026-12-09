"""Cross-agent plugin and MCP configuration emitter for kusudama."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from .backends import detect_scientific_python
from .mcp_server import SERVER_NAME, SERVER_VERSION

TARGETS = ("claude", "codex", "mcp-json")


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _has_modules(python_bin: str, modules: tuple[str, ...]) -> bool:
    code = "import " + ", ".join(modules)
    try:
        proc = subprocess.run([python_bin, "-c", code], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def resolve_python_bin(explicit: str | None = None) -> str:
    """Pick the Python executable that carries the Kusudama scientific dependencies."""
    if explicit is not None:
        if not explicit.strip():
            raise ValueError("python executable path must not be empty")
        path = Path(explicit).expanduser()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"python executable not found or not executable: {explicit}")
        # Preserve venv symlink paths so Python discovers pyvenv.cfg and venv site-packages.
        return os.path.abspath(str(path))
    candidates = [
        (os.environ.get("KUSUDAMA_PYTHON", "").strip() or os.environ.get("ORIZURU_PYTHON", "").strip()),
        sys.executable,
        detect_scientific_python(),
    ]
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        if Path(candidate).is_file() and os.access(candidate, os.X_OK) and _has_modules(candidate, ("numpy", "pandas", "scipy")):
            return os.path.abspath(candidate)
    return os.path.abspath(sys.executable)


def mcp_server_entry(*, python_bin: str, repo_root: Path) -> dict[str, Any]:
    return {
        "command": python_bin,
        "args": ["-B", "-m", "kusudama", "mcp"],
        "env": {"PYTHONPATH": str(repo_root)},
    }


def render_skill_md(*, python_bin: str, repo_root: Path) -> str:
    q_root = shlex.quote(str(repo_root))
    q_py = shlex.quote(python_bin)
    return "\n".join(
        [
            "---",
            f"name: {SERVER_NAME}",
            "description: >-",
            "  Preclinical pharmacology analysis harness: workspace reconnaissance,",
            "  contract parsing and validation, deterministic grading, pharma_toolkit.py routines,",
            "  and CLI/TUI execution.",
            "---",
            "",
            "# kusudama",
            "",
            "Use the read-only MCP tools to inspect staged preclinical datasets, extract the exact",
            "output contract, validate candidate JSON answers, inspect `pharma_toolkit.py` routines,",
            "and score results with deterministic local graders.",
            "",
            "## Read-only MCP tools",
            "",
            "- `kusudama_inspect_workspace`: summarize tabular shapes, columns, images, and optional bounded SHA-256 hashes.",
            "- `kusudama_parse_contract`: extract `format_kind`, required keys, field types, and ambiguity status.",
            "- `kusudama_validate_answer`: check a JSON answer against the parsed prompt contract.",
            "- `kusudama_grade_answer`: score an answer against a Kusudama grader specification.",
            "- `kusudama_toolkit_info`: inspect signatures, docstrings, or source for the nine routines in `toolkit.py`.",
            "",
            "## Live runs and terminal workstation",
            "",
            "Live agent runs stay on the CLI and TUI so paid calls and subprocess lifecycles remain explicit:",
            "",
            "```sh",
            f"PYTHONPATH={q_root} {q_py} -B -m kusudama run --eval <eval.json> --data-dir <data/>",
            f"PYTHONPATH={q_root} {q_py} -B -m kusudama verify-vision --backends claude codex gemini",
            f"PYTHONPATH={q_root} {q_py} -B -m kusudama tui --manifest <manifest.json>",
            "```",
            "",
        ]
    )


def render_codex_toml(*, python_bin: str, repo_root: Path) -> str:
    return "\n".join(
        [
            "# Add this block to ~/.codex/config.toml to enable the read-only kusudama MCP server.",
            f"[mcp_servers.{SERVER_NAME}]",
            f"command = {json.dumps(python_bin)}",
            'args = ["-B", "-m", "kusudama", "mcp"]',
            "",
            f"[mcp_servers.{SERVER_NAME}.env]",
            f"PYTHONPATH = {json.dumps(str(repo_root))}",
            "",
        ]
    )


def build_plugin_files(
    target: str,
    *,
    python_bin: str,
    repo_root: Path,
) -> dict[str, str]:
    if target not in TARGETS:
        raise ValueError(f"unsupported target {target!r}; choose from {', '.join(TARGETS)}")
    entry = mcp_server_entry(python_bin=python_bin, repo_root=repo_root)
    mcp_config = json.dumps({"mcpServers": {SERVER_NAME: entry}}, indent=2) + "\n"
    skill_md = render_skill_md(python_bin=python_bin, repo_root=repo_root)

    if target == "mcp-json":
        return {"mcp_config.json": mcp_config}

    if target == "claude":
        manifest = {
            "name": SERVER_NAME,
            "displayName": "Kusudama",
            "version": SERVER_VERSION,
            "description": (
                "Read-only preclinical pharmacology MCP tools, skill instructions, "
                "and CLI/TUI integration for kusudama."
            ),
            "skills": ["./skills/"],
            "mcpServers": {SERVER_NAME: entry},
        }
        return {
            ".claude-plugin/plugin.json": json.dumps(manifest, indent=2) + "\n",
            "skills/kusudama/SKILL.md": skill_md,
        }

    return {
        "SKILL.md": skill_md,
        "codex-mcp-snippet.toml": render_codex_toml(python_bin=python_bin, repo_root=repo_root),
    }


def default_target_dir(target: str) -> Path:
    home = Path.home()
    if target == "claude":
        return home / ".claude" / "plugins" / SERVER_NAME
    if target == "codex":
        return home / ".agents" / "skills" / SERVER_NAME
    return Path.cwd()


def _safe_write_file(base: Path, rel: str, content: str) -> Path:
    if base.is_symlink():
        raise ValueError(f"refusing to write into symlink directory: {base}")
    current = base
    parts = Path(rel).parts
    for part in parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"refusing to write through symlink: {current}")
    dest = current / parts[-1]
    if dest.is_symlink():
        raise ValueError(f"refusing to overwrite symlink: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return dest


def install_plugin(
    target: str,
    *,
    dest_dir: Path | None = None,
    python_bin: str | None = None,
    repo_root: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Emit or preview portable plugin files for the chosen agent host."""
    resolved_python = resolve_python_bin(python_bin)
    resolved_root = (repo_root or resolve_repo_root()).resolve()
    files = build_plugin_files(target, python_bin=resolved_python, repo_root=resolved_root)
    base = (dest_dir or default_target_dir(target)).expanduser()

    written: list[str] = []
    if not dry_run:
        for rel, content in files.items():
            written.append(str(_safe_write_file(base, rel, content)))

    next_steps = {
        "claude": f"Launch with: claude --plugin-dir {base}",
        "codex": f"Skill installed in {base}; merge codex-mcp-snippet.toml into ~/.codex/config.toml if needed.",
        "mcp-json": "Merge mcp_config.json into your MCP host configuration.",
    }
    return {
        "target": target,
        "python": resolved_python,
        "repo_root": str(resolved_root),
        "destination": str(base),
        "dry_run": dry_run,
        "files": {rel: content for rel, content in files.items()} if dry_run else written,
        "next_step": next_steps[target],
    }
