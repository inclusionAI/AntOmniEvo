"""Claude retries through the real subprocess wrapper and stream parser, with no model calls."""

import asyncio
import json
import os
from unittest.mock import AsyncMock, Mock

import pytest

from antomnievo.common.utils.errors import MAX_RETRY_ATTEMPTS, AgentOutputBudgetExceededError, AgentTimeoutError
from antomnievo.proposer import claude_code_proposer as claude
from antomnievo.proposer.utils import claude_code_utils as cli


def _output(**result):
    events = [{"type": "assistant", "message": {"content": []}}, {"type": "result", **result}]
    return b"".join(json.dumps(event).encode() + b"\n" for event in events)


SUCCESS = _output(subtype="success", result="done", usage={"input_tokens": 17})


@pytest.fixture
def proposer():
    return claude.ClaudeCodeProposer(Mock(), Mock(), Mock(), concurrency=1)


@pytest.fixture
def calls(monkeypatch):
    responses = []

    async def spawn(*args, stdout, stderr, **kwargs):
        code, out, err = responses.pop(0)
        os.write(stdout, out)
        os.write(stderr, err)
        return Mock(returncode=code, communicate=AsyncMock(return_value=(None, None)))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    return responses


@pytest.mark.parametrize(
    "first",
    [
        (1, b"", b"HTTP 429 Too Many Requests"),
        (1, b"", b"HTTP 503\n" * 512 + b"HTTP 429"),
        (1, b"", b"Warning: optional cache had 500 entries\r\nHTTP 429"),
        (1, b"", b"HTTP 429\n(node:429) [DEP0040] DeprecationWarning: deprecated module"),
        (1, b"429 too many requests\n", b""),
        (1, _output(subtype="error_during_execution"), b"Deprecation warning\nHTTP 429"),
        (1, b"", b'{"error":{"type":"rate_limit_error","message":"Too many requests"}}'),
        (1, b'{"type":"user","content":"' + b"x" * 20000 + b'"}\n' + _output(is_error=True, result="HTTP 529"), b""),
        (1, _output(is_error=True, api_error_status=529), b""),
        (0, _output(is_error=True, result="HTTP 503", usage={"input_tokens": 9}), b""),
        (0, _output(is_error=True, result="x" * 350 + " HTTP 429"), b""),
        (0, _output(is_error=True, result="rate-limit exceeded"), b""),
        (0, _output(subtype="error_during_execution", errors=["HTTP 500", "rate_limit_error"]), b""),
        (0, _output(subtype="success", result=""), b""),
    ],
)
@pytest.mark.asyncio
async def test_recovers_in_one_slot_and_returns_last_usage(proposer, calls, first, tmp_path):
    calls.extend([first, (0, SUCCESS, b"")])

    async def check_backoff(delay):
        assert proposer._sem.locked()

    asyncio.sleep.side_effect = check_backoff
    trajectory, usage = await proposer.invoke_agent("prompt", str(tmp_path))
    assert not trajectory.errors and trajectory.root_span_list[-1].output == "done"
    assert usage.input_tokens == 17
    assert not calls and not proposer._sem.locked()
    asyncio.sleep.assert_awaited_once()


@pytest.mark.parametrize(
    "failure",
    [
        {"is_error": True, "result": "401 unauthorized: retry after HTTP 429"},
        {"is_error": True, "api_error_status": 403, "result": "rate limit"},
        {"is_error": True, "api_error_status": 429, "result": "HTTP 401 unauthorized"},
        {"is_error": True, "api_error_status": 503, "errors": ["429", "invalid config"]},
        {"is_error": True, "result": "429 " + "x" * 350 + " HTTP 403"},
        {"subtype": "error_during_execution", "errors": ["429", "invalid config"]},
        {"subtype": "error_max_turns", "result": "HTTP 503"},
        {"is_error": True, "result": "unknown request 1429"},
    ],
)
@pytest.mark.asyncio
async def test_preserves_non_transient_trajectory(proposer, calls, failure, tmp_path):
    calls.append((0, _output(**failure), b""))
    trajectory, _ = await proposer.invoke_agent("prompt", str(tmp_path))
    assert trajectory.errors and not calls
    asyncio.sleep.assert_not_awaited()


@pytest.mark.parametrize(
    "out, err",
    [
        (_output(result="done", usage={"input_tokens": 429}), b"invalid config"),
        (_output(is_error=True, result="HTTP 429"), b"HTTP 401 invalid API key"),
        (_output(is_error=True, result="HTTP 403"), b"HTTP 429"),
        (b"", b"HTTP 429\nModuleNotFoundError: local plugin missing"),
        (b"", b"ModuleNotFoundError: local plugin missing\nHTTP 429"),
        (b"", b"HTTP 429\rModuleNotFoundError: local plugin missing"),
        (b"", b"Warning: HTTP 400 Bad Request\nHTTP 429"),
        (b"", b"Warning: ModuleNotFoundError: missing plugin\nHTTP 429"),
        (b"Warning: deprecated option", b"HTTP 429"),
        (b"", b'HTTP 429\n{"error":"HTTP 401"}'),
        (b"", b'HTTP 429\n{"type":"error","error":"ModuleNotFoundError: missing plugin"}'),
        (b"", b'HTTP 429\n{"message":"HTTP 401"}'),
        (b"", b'HTTP 429\n{"level":"error","message":"ModuleNotFoundError: missing plugin"}'),
    ],
)
@pytest.mark.asyncio
async def test_nonzero_exit_requires_only_transient_errors(proposer, calls, tmp_path, out, err):
    calls.append((1, out, err))
    with pytest.raises(RuntimeError, match=err.decode()):
        await proposer.invoke_agent("prompt", str(tmp_path))
    asyncio.sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_fatal_stderr_before_diagnostic_tail_blocks_retry(proposer, calls, tmp_path, caplog):
    # The entire 4 KiB tail is retryable. Only the first line rules out a retry.
    tail = b"HTTP 503\n" * 512 + b"HTTP 429"
    calls.extend([(1, b"", b"HTTP 401 unauthorized\n" + tail), (0, SUCCESS, b"")])
    with pytest.raises(RuntimeError, match="HTTP 429") as exc:
        await proposer.invoke_agent("prompt", str(tmp_path))
    assert len(calls) == 1
    asyncio.sleep.assert_not_awaited()
    assert "HTTP 401" not in str(exc.value)
    assert "HTTP 401" not in caplog.text


@pytest.mark.asyncio
async def test_oversized_stderr_line_cannot_trigger_a_retry(proposer, calls, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_MAX_STDERR_LINE_BYTES", 32)
    calls.append((1, b"", b"HTTP 429 " + b"x" * 64))
    with pytest.raises(RuntimeError, match="HTTP 429"):
        await proposer.invoke_agent("prompt", str(tmp_path))
    asyncio.sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_result_does_not_hide_a_text_reply(proposer, calls, tmp_path):
    calls.append(
        (
            0,
            b'{"type":"assistant","message":{"content":[{"type":"text","text":"done"}]}}\n'
            b'{"type":"result","subtype":"success","result":""}\n',
            b"",
        )
    )
    trajectory, _ = await proposer.invoke_agent("prompt", str(tmp_path))
    assert trajectory.root_span_list[-1].output == "done"
    asyncio.sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_output_limit_precedes_retryable_exit(proposer, calls, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_MAX_STDOUT_BYTES", 8)
    calls.append((1, b"x" * 9, b"HTTP 429"))
    with pytest.raises(AgentOutputBudgetExceededError):
        await proposer.invoke_agent("prompt", str(tmp_path))
    asyncio.sleep.assert_not_awaited()


@pytest.mark.parametrize("error", [AgentTimeoutError("timeout"), asyncio.CancelledError()])
@pytest.mark.asyncio
async def test_timeout_or_cancellation_releases_slot(proposer, monkeypatch, error):
    invoke = AsyncMock(side_effect=error)
    monkeypatch.setattr(claude, "invoke_claude_code", invoke)
    with pytest.raises(type(error)):
        await proposer.invoke_agent("prompt", ".")
    invoke.assert_awaited_once()
    assert not proposer._sem.locked()


@pytest.mark.asyncio
async def test_retry_exhaustion(proposer, calls, tmp_path):
    calls.extend([(1, b"", b"HTTP 503")] * MAX_RETRY_ATTEMPTS)
    with pytest.raises(RuntimeError, match="HTTP 503"):
        await proposer.invoke_agent("prompt", str(tmp_path))
    assert not calls and not proposer._sem.locked()
    assert asyncio.sleep.await_count == MAX_RETRY_ATTEMPTS - 1


def test_forwards_analysis_options(proposer):
    assert (proposer.perfect_score_threshold, proposer.max_analyses_per_cycle) == (1.0, None)
    custom = claude.ClaudeCodeProposer(Mock(), Mock(), Mock(), perfect_score_threshold=0.8, max_analyses_per_cycle=0)
    assert (custom.perfect_score_threshold, custom.max_analyses_per_cycle) == (0.8, 0)
