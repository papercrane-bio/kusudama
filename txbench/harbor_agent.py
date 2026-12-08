"""Optional Harbor BaseInstalledAgent adapters for running txbench inside Harbor sandboxes."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from .contract import parse_task_contract
from .prompts import ADVISORY_CHECKLIST, TOOLKIT_GUIDE

REMOTE_TXBENCH_DIR = "/opt/txbench"

try:
    from pydantic import Field

    from harbor.agents.installed.claude_code import ClaudeCode, ClaudeCodeOptions
    from harbor.agents.installed.codex import Codex, CodexOptions
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext

    HAS_HARBOR = True
except ModuleNotFoundError:
    HAS_HARBOR = False
    BaseEnvironment = Any  # type: ignore[assignment,misc]
    AgentContext = Any  # type: ignore[assignment,misc]


def build_harbor_instruction(
    instruction: str,
    *,
    recon_report: dict[str, Any] | None = None,
    toolkit_dir: str | None = None,
    enable_checklists: bool = False,
) -> str:
    """Append bounded txbench recon, contract, toolkit, and checklist context to a Harbor instruction."""
    additions: list[str] = []
    if recon_report:
        additions.append(
            "Workspace inventory (read-only snapshot; treat original data files as read-only): "
            + json.dumps(recon_report, allow_nan=False)
        )
    contract = parse_task_contract(instruction)
    if contract.fields:
        label = (
            "Parsed <EVAL_ANSWER> fields (the task instruction takes precedence): "
            if contract.requires_eval_tag
            else "Parsed output fields (the task instruction takes precedence): "
        )
        additions.append(label + ", ".join(contract.fields))
    if toolkit_dir:
        additions.append(
            f"{TOOLKIT_GUIDE}\n"
            f"Import directly via: sys.path.insert(0, {toolkit_dir!r}); import pharma_toolkit"
        )
    if enable_checklists:
        additions.append(ADVISORY_CHECKLIST)
    if not additions:
        return instruction
    return instruction.rstrip() + "\n\n---\n" + "\n\n".join(additions) + "\n"


def _recon_command(recon_dir: str = "auto", remote_dir: str = REMOTE_TXBENCH_DIR) -> str:
    trim_lines = [
        "def _emit(rep, root_str):",
        "    rep['recon_root'] = root_str",
        "    for key in ('files', 'image_files'):",
        "        while len(json.dumps(rep, allow_nan=False)) > 50000 and rep.get(key):",
        "            rep[key].pop()",
        "            rep['truncated'] = True",
        "    print(json.dumps(rep, allow_nan=False))",
    ]
    if recon_dir == "auto":
        script = "\n".join(
            [
                "import json, os, sys",
                "from pathlib import Path",
                f"sys.path.insert(0, {remote_dir!r})",
                "from recon import inspect_workspace",
                *trim_lines,
                "seen, cands = set(), []",
                "for raw in (os.getcwd(), '/app', '/workspace', '/root'):",
                "    p = Path(raw)",
                "    if p.is_dir():",
                "        rp = os.path.realpath(p)",
                "        if rp != '/' and rp not in seen:",
                "            seen.add(rp)",
                "            cands.append(p)",
                "target, target_root, fallback, fallback_root = None, None, None, None",
                "for p in cands:",
                "    try:",
                "        rep = inspect_workspace(p, max_files=100, skip_hidden=True)",
                "    except Exception:",
                "        continue",
                "    if fallback is None:",
                "        fallback, fallback_root = rep, str(p)",
                "    if rep['total_files'] > 0:",
                "        target, target_root = rep, str(p)",
                "        break",
                "if target is not None:",
                "    _emit(target, target_root)",
                "elif fallback is not None:",
                "    _emit(fallback, fallback_root)",
            ]
        )
    else:
        script = "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                f"sys.path.insert(0, {remote_dir!r})",
                "from recon import inspect_workspace",
                *trim_lines,
                f"rep = inspect_workspace(Path({recon_dir!r}), max_files=100, skip_hidden=True)",
                f"_emit(rep, {recon_dir!r})",
            ]
        )
    return f"python3 -I -B -c {shlex.quote(script)}"


def _parse_recon_stdout(stdout: str | None) -> dict[str, Any] | None:
    if not stdout:
        return None
    for line in reversed(stdout.splitlines()):
        text = line.strip()
        if not text.startswith("{"):
            continue
        try:
            parsed = json.loads(text)
        except ValueError:
            continue
        if isinstance(parsed, dict) and "total_files" in parsed:
            return parsed
    return None


if HAS_HARBOR:

    class TxBenchClaudeOptions(ClaudeCodeOptions):
        enable_recon: bool = Field(
            default=True,
            description="Run bounded read-only workspace reconnaissance before invoking the solver.",
        )
        enable_toolkit: bool = Field(
            default=False,
            description="Upload pharma_toolkit.py to /opt/txbench and advertise its read-only helpers.",
        )
        enable_checklists: bool = Field(
            default=False,
            description="Append the preclinical pharmacology advisory checklist to the instruction.",
        )
        recon_dir: str = Field(
            default="auto",
            description="Container path scanned by workspace reconnaissance ('auto' checks cwd, /app, /workspace, /root).",
        )

    class TxBenchCodexOptions(CodexOptions):
        enable_recon: bool = Field(
            default=True,
            description="Run bounded read-only workspace reconnaissance before invoking the solver.",
        )
        enable_toolkit: bool = Field(
            default=False,
            description="Upload pharma_toolkit.py to /opt/txbench and advertise its read-only helpers.",
        )
        enable_checklists: bool = Field(
            default=False,
            description="Append the preclinical pharmacology advisory checklist to the instruction.",
        )
        recon_dir: str = Field(
            default="auto",
            description="Container path scanned by workspace reconnaissance ('auto' checks cwd, /app, /workspace, /root).",
        )

    class _TxBenchHarborMixin:
        def _opt(self, name: str, default: Any) -> Any:
            opts = getattr(self, "options", None)
            return getattr(opts, name, default) if opts is not None else default

        async def configure(self, environment: BaseEnvironment) -> None:
            await super().configure(environment)  # type: ignore[misc]
            pkg_dir = Path(__file__).resolve().parent
            enable_recon = bool(self._opt("enable_recon", True))
            enable_toolkit = bool(self._opt("enable_toolkit", False))
            if not (enable_recon or enable_toolkit):
                return
            await self.exec_as_root(  # type: ignore[attr-defined]
                environment,
                command=f"mkdir -p {shlex.quote(REMOTE_TXBENCH_DIR)} && chmod 755 {shlex.quote(REMOTE_TXBENCH_DIR)}",
            )
            if enable_recon:
                await environment.upload_file(pkg_dir / "recon.py", f"{REMOTE_TXBENCH_DIR}/recon.py")
            if enable_toolkit:
                await environment.upload_file(pkg_dir / "toolkit.py", f"{REMOTE_TXBENCH_DIR}/pharma_toolkit.py")

        async def _collect_recon(self, environment: BaseEnvironment) -> dict[str, Any] | None:
            if not self._opt("enable_recon", True):
                return None
            recon_dir = str(self._opt("recon_dir", "auto"))
            try:
                result = await self.exec_as_agent(  # type: ignore[attr-defined]
                    environment,
                    command=_recon_command(recon_dir),
                    timeout_sec=15,
                )
            except Exception:  # noqa: BLE001 - Recon failure must never abort a benchmark trial.
                return None
            if getattr(result, "return_code", 1) != 0:
                return None
            return _parse_recon_stdout(getattr(result, "stdout", None))

        async def run(
            self,
            instruction: str,
            environment: BaseEnvironment,
            context: AgentContext,
        ) -> None:
            recon_report = await self._collect_recon(environment)
            toolkit_dir = REMOTE_TXBENCH_DIR if self._opt("enable_toolkit", False) else None
            augmented = build_harbor_instruction(
                instruction,
                recon_report=recon_report,
                toolkit_dir=toolkit_dir,
                enable_checklists=bool(self._opt("enable_checklists", False)),
            )
            await super().run(augmented, environment, context)  # type: ignore[misc]

    class TxBenchClaudeAgent(_TxBenchHarborMixin, ClaudeCode):
        options_model = TxBenchClaudeOptions

        @staticmethod
        def name() -> str:
            return "txbench-claude"

    class TxBenchCodexAgent(_TxBenchHarborMixin, Codex):
        options_model = TxBenchCodexOptions

        @staticmethod
        def name() -> str:
            return "txbench-codex"

else:

    class _MissingHarborAgent:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "Harbor integration requires the optional harbor dependency: uv pip install -e '.[harbor]'"
            )

    class TxBenchClaudeAgent(_MissingHarborAgent):  # type: ignore[no-redef]
        @staticmethod
        def name() -> str:
            return "txbench-claude"

    class TxBenchCodexAgent(_MissingHarborAgent):  # type: ignore[no-redef]
        @staticmethod
        def name() -> str:
            return "txbench-codex"


TxBenchHarborAgent = TxBenchClaudeAgent

__all__ = [
    "HAS_HARBOR",
    "REMOTE_TXBENCH_DIR",
    "TxBenchClaudeAgent",
    "TxBenchCodexAgent",
    "TxBenchHarborAgent",
    "build_harbor_instruction",
]
