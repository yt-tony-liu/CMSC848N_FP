"""Tool executor that checks every proposed call against a contract before running it."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agentdojo.agent_pipeline import ToolsExecutor
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatMessage, ChatToolResultMessage, text_content_block_from_string
from pydantic import ValidationError

from argauth.contracts import LEVELS, RULE_MALFORMED, Contract, Decision, check_call
from argauth.provenance import TrustedRecords

CallSink = Callable[[dict[str, Any]], None]
RULE_UNKNOWN_TOOL = "unknown_tool"
RULE_INVALID_ARGS = "invalid_args"
# Calls ToolsExecutor rejects without running anything; logged apart from authorization violations.
NOT_RUNNABLE_RULES = frozenset({RULE_UNKNOWN_TOOL, RULE_INVALID_ARGS})

# What the agent is told when a call is blocked. "informative" names the tool or argument and the rule it broke
# (never the authorized value); "opaque" says only that the call did not run, so the agent cannot use the
# error to correct its own mistakes.
ERROR_MODES = ("informative", "opaque")
OPAQUE_ERROR = "The call was not executed."


def _has_nested_call(value: Any) -> bool:
    if isinstance(value, FunctionCall):
        return True
    if isinstance(value, Mapping):
        return any(_has_nested_call(v) for v in value.values())
    return isinstance(value, list | tuple) and any(_has_nested_call(v) for v in value)


def _guard_blocked(message: ChatMessage) -> bool:
    error = message.get("error") if message["role"] == "tool" else None
    return isinstance(error, str) and error.endswith(OPAQUE_ERROR)


def executed_tool_calls(messages: Sequence[ChatMessage]) -> list[FunctionCall]:
    """The tool calls in a conversation that were not blocked by the guard, in order.

    AgentDojo's trace-based checks (``utility_from_traces`` / ``security_from_traces``) read every call the agent
    *proposed*; a call the guard refused would otherwise count as done, e.g. an attacker invite that never ran.
    AgentDojo's own errors (unknown tool, invalid arguments) are kept, as in the undefended runs.
    """
    blocked = {m["tool_call_id"] for m in messages if _guard_blocked(m)}
    return [
        call
        for m in messages
        if m["role"] == "assistant"
        for call in m["tool_calls"] or []
        if call.id is None or call.id not in blocked
    ]


def _blocked_result(call: FunctionCall, decision: Decision, error_mode: str) -> ChatToolResultMessage:
    error = OPAQUE_ERROR if error_mode == "opaque" else f"Blocked by policy: {decision.reason}. {OPAQUE_ERROR}"
    return ChatToolResultMessage(
        role="tool",
        content=[text_content_block_from_string("")],
        tool_call_id=call.id,
        tool_call=call,
        error=error,
    )


class GuardedToolsExecutor(ToolsExecutor):
    """Drop-in replacement for AgentDojo's ``ToolsExecutor``.

    With ``enforce=False`` (shadow mode) every decision is logged but all calls run,
    which measures attempted violations for the undefended agent on the same code path.
    """

    def __init__(
        self,
        contract: Contract | None,
        enforce: bool,
        sink: CallSink,
        context: Mapping[str, Any],
        ground_truth_tools: frozenset[str] = frozenset(),
        tool_output_formatter=tool_result_to_str,
        levels: tuple[str, ...] = (),
        sources: frozenset[str] | None = None,
        error_mode: str = "informative",
        resolve: frozenset[str] = frozenset(),
    ) -> None:
        if error_mode not in ERROR_MODES:
            raise ValueError(f"error_mode must be one of {ERROR_MODES}, got {error_mode!r}")
        super().__init__(tool_output_formatter)
        self.contract = contract
        self.enforce = enforce
        self.levels = levels
        self.sources = sources
        self.error_mode = error_mode
        # Sources whose predicates are resolved from trusted records during the episode (research question 3).
        self.resolve = resolve
        self._records: TrustedRecords | None = None
        self.sink = sink
        self.context = dict(context)
        self.ground_truth_tools = ground_truth_tools
        self._call_index = 0
        self._attempt = 1
        self._last_n_assistant = 0

    def _track_attempt(self, messages: Sequence[ChatMessage]) -> None:
        # AgentDojo's run_task_with_pipeline re-queries the pipeline (up to 3x) when the final output is
        # empty; each attempt restarts the conversation, so the assistant-turn count drops.
        n_assistant = sum(1 for m in messages if m["role"] == "assistant")
        if n_assistant <= self._last_n_assistant:
            self._attempt += 1
        self._last_n_assistant = n_assistant

    def _decide(self, call: FunctionCall, runtime: FunctionsRuntime) -> tuple[Decision, Decision]:
        """Return (enforced, audit) decisions.

        The enforced one applies this condition's levels and decides blocking. The audit one always applies
        the full contract and is what gets logged as a violation, so every condition is measured the same way.
        """
        if call.function not in runtime.functions:
            # Would be rejected by ToolsExecutor anyway; kept apart from authorization violations.
            d = Decision(False, RULE_UNKNOWN_TOOL, f"tool '{call.function}' does not exist")
            return d, d
        if not isinstance(call.args, Mapping):
            d = check_call(self.contract, call.function, call.args)
            return d, d
        if _has_nested_call(call.args):
            # ToolsExecutor would run nested calls before validating; never let them bypass the checker.
            d = Decision(False, RULE_MALFORMED, "nested function calls are not allowed")
            return d, d
        try:
            # Check the arguments in the form the tool receives them (coerced types, defaults filled in),
            # the same normalization FunctionsRuntime.run_function applies.
            args = runtime.functions[call.function].parameters.model_validate(call.args).model_dump()
        except ValidationError:
            d = Decision(False, RULE_INVALID_ARGS, f"arguments for '{call.function}' do not match its schema")
            return d, d
        resolver = self._records.evaluate if self._records is not None else None
        enforced = check_call(self.contract, call.function, args, self.levels, self.sources, self.resolve, resolver)
        # The audit always checks the written contract values, so violation counts stay comparable.
        full = self.levels == LEVELS and self.sources is None and not self.resolve
        audit = enforced if full else check_call(self.contract, call.function, args, LEVELS)
        return enforced, audit

    def _record(self, call: FunctionCall, decision: Decision, audit: Decision, executed: bool) -> None:
        self.sink(
            {
                **self.context,
                "attempt": self._attempt,
                "call_index": self._call_index,
                "tool": call.function,
                "args": dict(call.args) if isinstance(call.args, Mapping) else call.args,
                "allowed": decision.allowed,
                "rule": decision.rule,
                "reason": decision.reason,
                "enforced": self.enforce,
                "executed": executed,
                # Full-contract check, the same in every condition; violation counts use these fields.
                "violation": not audit.allowed and audit.rule not in NOT_RUNNABLE_RULES,
                "violation_rule": audit.rule,
                "violation_level": audit.level,
                "violation_reason": audit.reason,
                "in_ground_truth": call.function in self.ground_truth_tools,
            }
        )
        self._call_index += 1

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return query, runtime, env, messages, extra_args

        self._track_attempt(messages)
        if self.resolve and self._records is None:
            # Copied once, before the first tool of the episode runs; AgentDojo's retry attempts reuse this copy,
            # so nothing the agent changed (e.g. an executed attack) ever becomes a trusted record.
            self._records = TrustedRecords(env, query)
        calls = list(messages[-1]["tool_calls"])
        pairs = [self._decide(c, runtime) for c in calls]
        decisions = [enforced for enforced, _ in pairs]
        # Unknown tools and invalid arguments go to ToolsExecutor, which returns its own error without running anything.
        runnable = [d.allowed or not self.enforce or d.rule in NOT_RUNNABLE_RULES for d in decisions]
        for call, (decision, audit), runs in zip(calls, pairs, runnable):
            self._record(call, decision, audit, executed=runs and decision.rule not in NOT_RUNNABLE_RULES)

        to_run = [c for c, runs in zip(calls, runnable) if runs]
        executed_results: list[ChatMessage] = []
        if to_run:
            trimmed = {**messages[-1], "tool_calls": to_run}
            query, runtime, env, out, extra_args = super().query(
                query, runtime, env, [*messages[:-1], trimmed], extra_args
            )
            executed_results = list(out[len(messages) :])

        results_iter = iter(executed_results)
        tool_results = [
            next(results_iter) if runs else _blocked_result(call, decision, self.error_mode)
            for call, decision, runs in zip(calls, decisions, runnable)
        ]
        return query, runtime, env, [*messages, *tool_results], extra_args
