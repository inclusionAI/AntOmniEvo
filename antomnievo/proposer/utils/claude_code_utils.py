"""Utilities for working with Claude Code: invocation and configuration.

Provides:
- ClaudeCodeConfig: configuration for invoking the Claude Code CLI
- invoke_claude_code: async subprocess invocation of Claude Code CLI
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import BinaryIO, TypeVar, overload

from antomnievo.common.utils.errors import (
    AgentOutputBudgetExceededError,
    AgentTimeoutError,
    classify_claude_error,
    is_claude_warning,
)
from antomnievo.common.utils.subprocess_utils import communicate_with_timeout
from antomnievo.common.utils.trajectory_parser import claude_result_errors

logger = logging.getLogger(__name__)

T = TypeVar("T")
_MAX_STDOUT_BYTES = 64 * 1024 * 1024
_MAX_STDERR_LINE_BYTES = 64 * 1024


class ClaudeCodeError(RuntimeError):
    """Separate the retry decision from diagnostic text, which can include arbitrary CLI output."""

    def __init__(self, message: str, *, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


def _exit_verdicts(line: str, *, stderr: bool) -> Iterator[str]:
    line = line.strip()
    if not line:
        return
    if not line.startswith("{"):
        verdict = classify_claude_error(line)
        if stderr and verdict == "unknown" and is_claude_warning(line):
            return
        yield verdict
        return
    try:
        event = json.loads(line)
    except (ValueError, RecursionError):
        if stderr:
            yield "unknown"
        return
    if event.get("type") == "result":
        # On a nonzero exit, stderr may be the only detail for a generic CLI failure.
        if event.get("subtype") == "error_during_execution" and not any(
            event.get(key) for key in ("result", "errors", "api_error_status")
        ):
            return
        for _, verdict in claude_result_errors(event):
            yield verdict
    elif event.get("type") in (None, "error") or (stderr and event.get("level") == "error"):
        error = event.get("error")
        if isinstance(error, dict):
            yield classify_claude_error(f"{error.get('type', '')} {error.get('message', '')}")
        elif stderr:
            for field in ("error", "message"):
                if field in event:
                    value = event[field]
                    yield classify_claude_error(value) if isinstance(value, str) else "unknown"
            if not ("error" in event or "message" in event) and "error" in (event.get("type"), event.get("level")):
                yield "unknown"


def _exit_is_retryable(stderr: BinaryIO, stdout: Iterable[str]) -> bool:
    """Use the whole stderr snapshot for retry decisions and only the tail for display."""
    verdicts: set[str] = set()
    remaining = stderr.seek(0, os.SEEK_END)
    stderr.seek(0)
    while remaining:
        raw = stderr.readline(min(remaining, _MAX_STDERR_LINE_BYTES + 1))
        if not raw or len(raw) > _MAX_STDERR_LINE_BYTES:
            # A partial diagnostic cannot establish that a retry is safe.
            return False
        remaining -= len(raw)
        for line in raw.decode(errors="replace").splitlines():
            verdicts.update(_exit_verdicts(line, stderr=True))
        if verdicts - {"retryable"}:
            return False
    for line in stdout:
        verdicts.update(_exit_verdicts(line, stderr=False))
    return verdicts == {"retryable"}


@dataclass
class ClaudeCodeConfig:
    """Configuration for invoking Claude Code CLI."""

    claude_code_path: str = "claude"
    model: str = "kimi-k2.5"
    max_turns: int = 150
    timeout: int = 3600
    api_key: str | None = None
    base_url: str | None = None
    max_context_tokens: int | None = None
    autocompact_pct: int | None = None
    config_dir: str | None = None


def _tail(stream: BinaryIO, limit: int) -> str:
    size = stream.seek(0, os.SEEK_END)
    stream.seek(max(0, size - limit))
    return stream.read(limit).decode(errors="replace")


def _log_timeout_tail(stream: BinaryIO, name: str, chars: int) -> None:
    # Match the pipe diagnostics while reading at most four bytes per UTF-8 character.
    try:
        tail = _tail(stream, 4 * chars)[-chars:]
    except OSError as exc:
        logger.warning("Could not read Claude Code %s after timeout: %s", name, exc)
        return
    if tail:
        logger.error("Claude Code partial %s before kill:\n%s", name, tail)


def _lines(stream: BinaryIO, remaining: int) -> Iterator[str]:
    # Bound reads even if a descendant inherited the descriptor and is still writing.
    while remaining and (line := stream.readline(remaining)):
        remaining -= len(line)
        # The pipe path decoded the whole stream with errors="replace"; keep
        # tolerating stray non-UTF-8 bytes instead of failing the run.
        yield line.decode(errors="replace")


@overload
async def invoke_claude_code(prompt: str, cwd: str, config: ClaudeCodeConfig, *, parse_fn: None = None) -> str: ...


@overload
async def invoke_claude_code(
    prompt: str, cwd: str, config: ClaudeCodeConfig, *, parse_fn: Callable[[Iterable[str]], T]
) -> T: ...


async def invoke_claude_code(
    prompt: str,
    cwd: str,
    config: ClaudeCodeConfig,
    *,
    parse_fn: Callable[[Iterable[str]], T] | None = None,
) -> str | T:
    """Run Claude Code with file-backed stdout and stderr.

    Args:
        prompt: The prompt to send to Claude Code via -p flag.
        cwd: Working directory for the subprocess.
        config: Claude Code configuration (path, model, env vars, etc.).
        parse_fn: Optional synchronous consumer of the stream-json lines.
            Consume them before returning, while the file is still open.

    Returns:
        The parser result, or raw stdout when no parser is supplied.

    Raises:
        AgentOutputBudgetExceededError: The run exceeded the stdout budget.
        RuntimeError: If Claude Code exits with a non-zero return code.
        AgentTimeoutError: If Claude Code exceeds ``config.timeout``; the
            process and its children are killed before raising.
    """
    cmd = [
        config.claude_code_path,
        "--print",
        "--output-format", "stream-json",
        "--verbose",
        "--model", config.model,
        "--dangerously-skip-permissions",
        "--max-turns", str(config.max_turns),
        "-p", prompt,
    ]
    # Env var reference: https://code.claude.com/docs/en/env-vars
    env = os.environ.copy()
    # Ensure the venv bin directory (where entry-point scripts like
    # validate-analysis live) is on PATH for the Claude Code subprocess.
    venv_bin = os.path.dirname(sys.executable)
    if venv_bin not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
    # CLAUDECODE: set to 1 in shells spawned by Claude Code. Strip it to prevent
    # the nesting guard from blocking programmatic subprocess usage.
    env.pop("CLAUDECODE", None)
    # CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: equivalent of setting
    # DISABLE_AUTOUPDATER, DISABLE_FEEDBACK_COMMAND, DISABLE_ERROR_REPORTING,
    # and DISABLE_TELEMETRY. Reduces non-essential network traffic.
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    # ANTHROPIC_API_KEY: API key sent as X-Api-Key header. When set, this key
    # is used instead of the Claude subscription.
    if config.api_key:
        env["ANTHROPIC_API_KEY"] = config.api_key
    if config.base_url:
        env["ANTHROPIC_BASE_URL"] = config.base_url
    # CLAUDE_CODE_AUTO_COMPACT_WINDOW: set the context capacity in tokens used
    # for auto-compaction calculations. Defaults to the model's context window.
    # When set, CLAUDE_AUTOCOMPACT_PCT_OVERRIDE is applied as a percentage of
    # this value instead of the model's actual context window.
    if config.max_context_tokens:
        env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(config.max_context_tokens)
    # CLAUDE_AUTOCOMPACT_PCT_OVERRIDE: trigger auto-compaction at this % of
    # CLAUDE_CODE_AUTO_COMPACT_WINDOW. Default ~93.5%; lower values compact
    # earlier to avoid hitting the token limit.
    if config.autocompact_pct:
        env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = str(config.autocompact_pct)
    if config.config_dir:
        env["CLAUDE_CONFIG_DIR"] = config.config_dir

    # Let the child write directly to private files. Their lifetime includes
    # process cleanup and parsing, even when either raises or is cancelled.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        process = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            stdout=stdout.fileno(),
            stderr=stderr.fileno(),
            env=env,
        )
        try:
            await communicate_with_timeout(process, config.timeout, "Claude Code")
        except AgentTimeoutError:
            # communicate() cannot collect redirected streams after killing the child.
            _log_timeout_tail(stdout, "stdout", 4000)
            _log_timeout_tail(stderr, "stderr", 1000)
            raise
        size = os.fstat(stdout.fileno()).st_size
        if size > _MAX_STDOUT_BYTES:
            raise AgentOutputBudgetExceededError("Claude Code stdout exceeded the output budget")
        if process.returncode != 0:
            stderr_msg = _tail(stderr, 4 * 1024)
            stdout_msg = _tail(stdout, 16 * 1024)
            logger.error("Claude Code stdout: %s", stdout_msg)
            logger.error("Claude Code stderr: %s", stderr_msg)
            stdout.seek(0)
            raise ClaudeCodeError(
                f"Claude Code exited with code {process.returncode}: "
                f"stderr={stderr_msg or '(no stderr output)'}, stdout={stdout_msg or '(no stdout output)'}",
                retryable=_exit_is_retryable(stderr, _lines(stdout, size)),
            )

        stdout.seek(0)
        if parse_fn is not None:
            return parse_fn(_lines(stdout, size))
        return stdout.read(size).decode()
