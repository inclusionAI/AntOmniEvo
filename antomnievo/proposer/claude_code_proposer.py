import logging

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential, wait_random

from antomnievo.common.utils.errors import (
    MAX_RETRY_ATTEMPTS,
    AgentEmptyResponseError,
    AgentOutputBudgetExceededError,
    classify_claude_error,
)
from antomnievo.common.utils.trajectory_parser import parse_stream_json
from antomnievo.interface.candidate_store import CandidateStore
from antomnievo.interface.evaluator import Evaluator
from antomnievo.interface.system import System
from antomnievo.model.candidate_data_schema import CANDIDATE_DATA_SCHEMA
from antomnievo.model.trajectory import Trajectory
from antomnievo.model.tunable_artifact_schema import TunableArtifactSchema
from antomnievo.model.usage_stats import UsageStats
from antomnievo.proposer.base_proposer import BaseProposer
from antomnievo.proposer.utils.claude_code_utils import (
    ClaudeCodeConfig,
    ClaudeCodeError,
    invoke_claude_code,
)
from antomnievo.proposer.utils.trajectory_utils import find_degenerate_ending

logger = logging.getLogger(__name__)


def _should_retry(exc: BaseException) -> bool:
    if isinstance(exc, ClaudeCodeError):
        return exc.retryable
    if isinstance(exc, AgentOutputBudgetExceededError):
        return False
    if isinstance(exc, AgentEmptyResponseError):
        return True
    return isinstance(exc, RuntimeError) and classify_claude_error(str(exc)) == "retryable"


class ClaudeCodeProposer(BaseProposer):
    """Proposer that uses Claude Code CLI in two phases:

    Phase 1 (Analysis): Identifies unanalyzed runs, groups by data_id, and
    invokes Claude Code for each group. Claude Code reads existing analysis,
    reads run files, writes analysis result, and validates it — all within
    the agent session.

    Phase 2 (Propose): Invokes Claude Code with a propose-specific prompt to
    read analysis results and propose targeted tunable-artifact modifications.

    Why a separate analysis phase?
        As runs accumulate, reading all run records in the propose phase becomes
        impractical: the total data volume grows unboundedly, causing the agent
        to skip long files, lose coherence across chunks, or trigger context
        compression that introduces non-deterministic truncation. The analysis
        phase avoids this by incrementally processing only new runs and
        re-summarizing into compact per-data_id result files — the propose
        phase then reads these summaries instead of the raw run data, keeping
        its context small and stable regardless of how many runs exist.

    Retries run in the same working directory. An earlier attempt's edits
    may still be present when the CLI is invoked again.
    """

    def __init__(
        self,
        tunable_artifact_schema: TunableArtifactSchema,
        candidate_store: CandidateStore,
        evaluator: Evaluator,
        system: System | None = None,
        data_schema: TunableArtifactSchema = CANDIDATE_DATA_SCHEMA,
        claude_code_path: str = "claude",
        model: str = "kimi-k2.5",
        max_turns: int = 150,
        timeout: int = 3600,
        api_key: str | None = None,
        base_url: str = 'https://api.anthropic.com',
        concurrency: int = 2,
        max_context_tokens: int | None = None,
        autocompact_pct: int | None = None,
        config_dir: str | None = None,
        skip_perfect_score_runs: bool = False,
        last_n_analysis: int | None = None,
        perfect_score_threshold: float = 1.0,
        max_analyses_per_cycle: int | None = None,
    ):
        """
        Args:
            tunable_artifact_schema: Schema describing the tunable-artifact directory structure to optimize.
            candidate_store: Store for reading/writing candidate data and metadata.
            evaluator: Evaluator whose scoring criteria will be injected into the analysis prompt.
            system: System whose description will be injected into the analysis prompt.
            data_schema: Schema describing the data directory structure (run records, analysis).
            claude_code_path: Path to the Claude Code CLI binary.
            model: Model identifier passed to Claude Code via --model.
            max_turns: Maximum agent turns per Claude Code invocation.
            timeout: Maximum seconds to wait for a single Claude Code invocation.
            api_key: Anthropic API key (ANTHROPIC_API_KEY).
                See https://code.claude.com/docs/en/env-vars
            base_url: Base URL for the Anthropic API (ANTHROPIC_BASE_URL).
                See https://code.claude.com/docs/en/env-vars
            concurrency: Maximum number of concurrent Claude Code invocations
                across all phases (analyze and mutate).
            max_context_tokens: Context capacity in tokens for auto-compaction
                (CLAUDE_CODE_AUTO_COMPACT_WINDOW). When set, autocompact_pct is
                applied as a percentage of this value, creating a soft cap that
                triggers compaction before the inference server's token limit.
                See https://code.claude.com/docs/en/env-vars
            autocompact_pct: Percentage of context window at which auto-compaction
                triggers (CLAUDE_AUTOCOMPACT_PCT_OVERRIDE). Applied as a percentage
                of max_context_tokens. Default ~93.5%; set lower (e.g. 80) to
                compact earlier. See https://code.claude.com/docs/en/env-vars
            config_dir: Directory for Claude Code configuration (CLAUDE_CONFIG_DIR).
                See https://code.claude.com/docs/en/env-vars
            skip_perfect_score_runs: Skip runs that meet the perfect score threshold.
            perfect_score_threshold: Minimum score considered perfect.
            max_analyses_per_cycle: Analysis cap per cycle. None uses concurrency, 0 disables the cap.
        """
        super().__init__(
            tunable_artifact_schema=tunable_artifact_schema,
            candidate_store=candidate_store,
            evaluator=evaluator,
            system=system,
            data_schema=data_schema,
            concurrency=concurrency,
            skip_perfect_score_runs=skip_perfect_score_runs,
            last_n_analysis=last_n_analysis,
            perfect_score_threshold=perfect_score_threshold,
            max_analyses_per_cycle=max_analyses_per_cycle,
        )
        self._config = ClaudeCodeConfig(
            claude_code_path=claude_code_path,
            model=model,
            max_turns=max_turns,
            timeout=timeout,
            api_key=api_key,
            base_url=base_url,
            max_context_tokens=max_context_tokens,
            autocompact_pct=autocompact_pct,
            config_dir=config_dir,
        )

    async def invoke_agent(self, prompt: str, cwd: str) -> tuple[Trajectory, UsageStats]:
        """Hold one concurrency slot across backoff and return the final attempt's usage."""
        async with self._sem:
            return await self._invoke_claude_once(prompt, cwd)

    @retry(
        stop=stop_after_attempt(MAX_RETRY_ATTEMPTS),
        wait=wait_exponential(multiplier=2, min=2, max=60) + wait_random(0, 1),
        retry=retry_if_exception(_should_retry),
        reraise=True,
        before_sleep=lambda state: logger.warning(
            "Claude Code transient failure (attempt %d/%d), retrying in %.1fs",
            state.attempt_number,
            MAX_RETRY_ATTEMPTS,
            state.next_action.sleep,
        ),
    )
    async def _invoke_claude_once(self, prompt: str, cwd: str) -> tuple[Trajectory, UsageStats]:
        trajectory, stats = await invoke_claude_code(prompt, cwd, self._config, parse_fn=parse_stream_json)
        if trajectory.errors:
            verdicts = trajectory.metadata.get("claude_error_classifications")
            if verdicts is None:
                verdicts = [classify_claude_error(error) for error in trajectory.errors]
            if len(verdicts) == len(trajectory.errors) and all(v == "retryable" for v in verdicts):
                raise ClaudeCodeError(trajectory.errors[0], retryable=True)
        elif degenerate := find_degenerate_ending(trajectory):
            raise AgentEmptyResponseError(f"Claude Code trajectory degenerate: {degenerate}")
        return trajectory, stats
