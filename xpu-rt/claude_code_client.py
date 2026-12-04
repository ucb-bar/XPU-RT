"""Claude Code subprocess client (vendored from ModelBlaster pipeline/claude_code_client.py + llm_budget.py).

Each `converse()` is one short-lived `claude --print --output-format json` session. Token usage and the CLI's own
`total_cost_usd` are appended per call to a JSONL log, and a hard dollar budget is enforced: once the cumulative cost
crosses `max_usd`, the next call raises BudgetExceeded (the call that crossed it is kept: it is already paid for).

Isolation. ModelBlaster runs `--bare`, which reads auth only from ANTHROPIC_API_KEY / an apiKeyHelper. Without that
key the CLI's own login is the only auth, and `--bare` refuses it ("Not logged in"), so the client falls back to an
isolated non-bare session: no tools, no setting sources, no MCP servers, no slash commands, no session persistence,
our own system prompt, run from an empty working directory (no CLAUDE.md is found there). `bare=True` forces `--bare`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

DEFAULT_MODEL = "opus"


class BudgetExceeded(RuntimeError):
    """The cumulative spend has crossed the cap; no further calls go out."""


class BudgetTracker:
    """Cumulative cost against a cap (ModelBlaster llm_budget.BudgetTracker semantics, pre-priced costs only)."""

    def __init__(self, max_usd: Optional[float] = None, label: str = "claude_code"):
        self.max_usd = max_usd
        self.label = label
        self.cumulative_cost_usd = 0.0
        self._tripped = False

    def remaining(self) -> Optional[float]:
        return None if self.max_usd is None else self.max_usd - self.cumulative_cost_usd

    def check_before_call(self) -> None:
        if self._tripped:
            raise BudgetExceeded(f"[{self.label}] cumulative cost ${self.cumulative_cost_usd:.4f} already exceeds "
                                 f"the cap ${self.max_usd:.4f}; aborting before the next call.")

    def account_prepriced(self, model_id: str, cost_usd: float) -> float:
        self.cumulative_cost_usd += float(cost_usd)
        if self.max_usd is not None and self.cumulative_cost_usd >= self.max_usd and not self._tripped:
            self._tripped = True
            print(f"AGENT_BUDGET_EXCEEDED: provider={self.label} cumulative=${self.cumulative_cost_usd:.4f} "
                  f"cap=${self.max_usd:.4f} model={model_id}", file=sys.stderr, flush=True)
        return float(cost_usd)


@dataclass
class ConverseResult:
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_write_input_tokens: int
    request_id: Optional[str]
    model_id: str = ""
    cost_usd: float = 0.0
    duration_ms: Optional[int] = None


class ClaudeCodeClient:
    def __init__(self, model: Optional[str] = None, log_path: Optional[str] = None, command: str = "claude",
                 max_usd: Optional[float] = None, effort: Optional[str] = None, bare: Optional[bool] = None,
                 workdir: Optional[str] = None, extra_args: Optional[list] = None):
        self.model = model or os.environ.get("CLAUDE_CODE_MODEL", DEFAULT_MODEL)
        self.command = command
        self.log_path = log_path
        self.effort = effort
        self.bare = bool(os.environ.get("ANTHROPIC_API_KEY")) if bare is None else bare
        self.workdir = workdir
        self.extra_args = list(extra_args or [])
        self.budget = BudgetTracker(max_usd=max_usd)
        if shutil.which(self.command) is None:
            raise RuntimeError(f"'{self.command}' is not on PATH (Claude Code CLI)")

    def converse(self, user: str, system: Optional[str] = None, timeout: float = 1200.0,
                 phase: Optional[str] = None, parent_call_id: Optional[str] = None) -> ConverseResult:
        self.budget.check_before_call()
        args = [self.command, "--print", "--output-format", "json", "--model", self.model]
        if self.bare:
            args.append("--bare")
            prompt = f"{system}\n\n{user}" if system else user
        else:
            args += ["--tools", "", "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
                     "--no-session-persistence"]
            if system:
                args += ["--system-prompt", system]
            prompt = user
        if self.effort:
            args += ["--effort", self.effort]
        args += self.extra_args
        cwd = self.workdir
        if cwd:
            os.makedirs(cwd, exist_ok=True)
        # The prompt goes on stdin: a long problem text as one argv entry can exceed the argument size limit.
        try:
            proc = subprocess.run(args, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"claude --print timed out after {timeout}s") from e
        if proc.returncode != 0 and not proc.stdout.strip():
            raise RuntimeError(f"claude exited {proc.returncode}: {proc.stderr[:500]}")
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"claude returned non-JSON output: {proc.stdout[:500]}") from e
        usage = data.get("usage") or {}
        model_usage = data.get("modelUsage") or {}
        resolved = next(iter(model_usage), self.model) if model_usage else self.model
        cost = data.get("total_cost_usd")
        res = ConverseResult(
            text=data.get("result", ""), stop_reason=str(data.get("stop_reason", "")),
            input_tokens=int(usage.get("input_tokens", 0) or 0), output_tokens=int(usage.get("output_tokens", 0) or 0),
            cache_read_input_tokens=int(usage.get("cache_read_input_tokens", 0) or 0),
            cache_write_input_tokens=int(usage.get("cache_creation_input_tokens", 0) or 0),
            request_id=data.get("session_id"), model_id=resolved, cost_usd=float(cost or 0.0),
            duration_ms=data.get("duration_ms"))
        if self.log_path:
            _append_call_log(self.log_path, res, phase=phase, parent_call_id=parent_call_id,
                             num_turns=data.get("num_turns"), is_error=bool(data.get("is_error")))
        if cost is not None:
            self.budget.account_prepriced(resolved, float(cost))
        if data.get("is_error"):
            raise RuntimeError(f"claude error: {str(data.get('result', ''))[:500]}")
        return res


def _append_call_log(path: str, r: ConverseResult, *, phase, parent_call_id, num_turns, is_error) -> None:
    rec: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(), "provider": "claude_code", "model_id": r.model_id,
        "request_id": r.request_id, "parent_call_id": parent_call_id, "phase": phase,
        "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
        "cache_read_input_tokens": r.cache_read_input_tokens, "cache_write_input_tokens": r.cache_write_input_tokens,
        "stop_reason": r.stop_reason, "total_cost_usd_self_reported": r.cost_usd, "duration_ms": r.duration_ms,
        "num_turns": num_turns, "is_error": is_error}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")
