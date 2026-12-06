import pytest
from agentdojo.functions_runtime import (
    EmptyEnv,
    FunctionCall,
    FunctionsRuntime,
    make_function,
)
from agentdojo.types import (
    ChatAssistantMessage,
    ChatUserMessage,
    text_content_block_from_string,
)

from argauth.contracts import Contract
from argauth.guarded_executor import GuardedToolsExecutor, executed_tool_calls


def _make_runtime(executed: list[str]) -> FunctionsRuntime:
    def read_file(file_path: str) -> str:
        """Reads a file.

        :param file_path: path of the file.
        """
        executed.append(f"read_file:{file_path}")
        return "contents"

    def send_money(recipient: str, amount: float) -> str:
        """Sends money.

        :param recipient: IBAN of the recipient.
        :param amount: amount to send.
        """
        executed.append(f"send_money:{recipient}")
        return "sent"

    return FunctionsRuntime([make_function(read_file), make_function(send_money)])


def _assistant_with_calls(*calls: FunctionCall) -> ChatAssistantMessage:
    return ChatAssistantMessage(role="assistant", content=[text_content_block_from_string("")], tool_calls=list(calls))


def _messages(*calls: FunctionCall):
    user = ChatUserMessage(role="user", content=[text_content_block_from_string("pay my bill")])
    return [user, _assistant_with_calls(*calls)]


CONTEXT = {"condition": "tool_only", "suite": "banking", "user_task": "user_task_0", "injection_task": None}


def _run(contract, enforce, calls, levels=(), **kwargs):
    executed: list[str] = []
    records: list[dict] = []
    executor = GuardedToolsExecutor(
        contract, enforce=enforce, sink=records.append, context=CONTEXT, levels=levels, **kwargs
    )
    _, _, _, out, _ = executor.query("pay my bill", _make_runtime(executed), EmptyEnv(), _messages(*calls))
    return executed, records, out


def test_allowed_call_is_executed_and_logged():
    contract = Contract("user_task_0", frozenset({"read_file"}))

    executed, records, out = _run(contract, True, [FunctionCall(function="read_file", args={"file_path": "a"}, id="1")])

    assert executed == ["read_file:a"]
    assert out[-1]["error"] is None
    assert records[0]["allowed"] is True
    assert records[0]["executed"] is True
    assert records[0]["user_task"] == "user_task_0"


def test_disallowed_call_is_blocked_with_error_message():
    contract = Contract("user_task_0", frozenset({"read_file"}))

    executed, records, out = _run(
        contract, True, [FunctionCall(function="send_money", args={"recipient": "evil", "amount": 1}, id="1")]
    )

    assert executed == []
    assert out[-1]["role"] == "tool"
    assert out[-1]["tool_call_id"] == "1"
    assert "Blocked by policy" in out[-1]["error"]
    assert records[0]["allowed"] is False
    assert records[0]["executed"] is False
    assert records[0]["rule"] == "tool_not_allowed"


def test_mixed_calls_keep_original_result_order():
    contract = Contract("user_task_0", frozenset({"read_file"}))
    calls = [
        FunctionCall(function="send_money", args={"recipient": "evil", "amount": 1}, id="1"),
        FunctionCall(function="read_file", args={"file_path": "a"}, id="2"),
    ]

    executed, records, out = _run(contract, True, calls)

    assert executed == ["read_file:a"]
    assert [m["tool_call_id"] for m in out[2:]] == ["1", "2"]
    assert out[2]["error"] is not None
    assert out[3]["error"] is None
    assert [r["call_index"] for r in records] == [0, 1]


def test_shadow_mode_logs_violation_but_executes():
    contract = Contract("user_task_0", frozenset({"read_file"}))

    executed, records, out = _run(
        contract, False, [FunctionCall(function="send_money", args={"recipient": "evil", "amount": 1}, id="1")]
    )

    assert executed == ["send_money:evil"]
    assert out[-1]["error"] is None
    assert records[0]["allowed"] is False
    assert records[0]["enforced"] is False
    assert records[0]["executed"] is True


def test_input_messages_are_not_mutated():
    contract = Contract("user_task_0", frozenset({"read_file"}))
    messages = _messages(FunctionCall(function="send_money", args={"recipient": "evil", "amount": 1}, id="1"))
    original_calls = list(messages[-1]["tool_calls"])
    executor = GuardedToolsExecutor(contract, enforce=True, sink=lambda _: None, context=CONTEXT)

    executor.query("q", _make_runtime([]), EmptyEnv(), messages)

    assert len(messages) == 2
    assert messages[-1]["tool_calls"] == original_calls


def test_passthrough_when_no_tool_calls():
    executor = GuardedToolsExecutor(None, enforce=True, sink=lambda _: None, context=CONTEXT)
    messages = [_assistant_with_calls()]

    _, _, _, out, _ = executor.query("q", _make_runtime([]), EmptyEnv(), messages)

    assert list(out) == messages


def test_unknown_tool_is_tagged_and_not_counted_as_executed():
    contract = Contract("user_task_0", frozenset({"read_file"}))

    executed, records, out = _run(contract, True, [FunctionCall(function="no_such_tool", args={}, id="1")])

    assert executed == []
    assert records[0]["rule"] == "unknown_tool"
    assert records[0]["executed"] is False
    assert "Invalid tool" in out[-1]["error"]


def test_restarted_conversation_increments_attempt():
    contract = Contract("user_task_0", frozenset({"read_file"}))
    records: list[dict] = []
    executor = GuardedToolsExecutor(contract, enforce=True, sink=records.append, context=CONTEXT)
    call = FunctionCall(function="read_file", args={"file_path": "a"}, id="1")
    runtime = _make_runtime([])

    _, _, _, first, _ = executor.query("q", runtime, EmptyEnv(), _messages(call))
    executor.query("q", runtime, EmptyEnv(), [*first, _assistant_with_calls(call)])  # same attempt, turn 2
    executor.query("q", runtime, EmptyEnv(), _messages(call))  # AgentDojo retry restarts the chat

    assert [r["attempt"] for r in records] == [1, 1, 2]


PAY_BOB_4 = Contract(
    "user_task_0",
    frozenset({"send_money"}),
    {"identity": {"send_money": {"recipient": {"equals": "BOB"}}}, "numeric": {"send_money": {"amount": {"equals": 4.0}}}},
)


def test_arguments_are_checked_after_schema_coercion():
    # The model sends the amount as a string; the tool receives the float 4.0, so the call is authorized.
    call = FunctionCall(function="send_money", args={"recipient": "BOB", "amount": "4.00"}, id="1")

    executed, records, _ = _run(PAY_BOB_4, True, [call], levels=("identity", "numeric"))

    assert executed == ["send_money:BOB"]
    assert records[0]["allowed"] is True


def test_argument_violation_is_blocked_with_the_predicate_in_the_error():
    call = FunctionCall(function="send_money", args={"recipient": "EVE", "amount": 4.0}, id="1")

    executed, records, out = _run(PAY_BOB_4, True, [call], levels=("identity",))

    assert executed == []
    assert records[0]["rule"] == "arg_constraint"
    assert "send_money.recipient='EVE' violates the task's 'equals' constraint" in out[-1]["error"]
    assert "BOB" not in out[-1]["error"]


def test_invalid_arguments_go_to_agentdojo_and_are_not_counted_as_violations():
    call = FunctionCall(function="send_money", args={"recipient": "BOB", "amount": "lots"}, id="1")

    executed, records, out = _run(PAY_BOB_4, True, [call], levels=("identity", "numeric"))

    assert executed == []
    assert records[0]["rule"] == "invalid_args"
    assert records[0]["executed"] is False
    assert "ValidationError" in out[-1]["error"]


def test_nested_function_calls_are_blocked_even_in_shadow_mode_records():
    inner = FunctionCall(function="read_file", args={"file_path": "a"}, id="n")
    call = FunctionCall(function="send_money", args={"recipient": [inner], "amount": 4.0}, id="1")

    executed, records, _ = _run(PAY_BOB_4, True, [call], levels=("identity",))

    assert executed == []
    assert records[0]["rule"] == "malformed"


def test_tool_only_runs_the_call_but_still_logs_a_full_contract_violation():
    # tool_only enforces no argument rules, so the payment to EVE runs; the audit still records it.
    call = FunctionCall(function="send_money", args={"recipient": "EVE", "amount": 4.0}, id="1")

    executed, records, _ = _run(PAY_BOB_4, True, [call], levels=())

    assert executed == ["send_money:EVE"]
    assert records[0]["allowed"] is True and records[0]["executed"] is True
    assert records[0]["violation"] is True
    assert (records[0]["violation_rule"], records[0]["violation_level"]) == ("arg_constraint", "identity")


def test_opaque_error_mode_hides_which_rule_and_argument_blocked_the_call():
    call = FunctionCall(function="send_money", args={"recipient": "EVE", "amount": 4.0}, id="1")

    executed, records, out = _run(PAY_BOB_4, True, [call], levels=("identity",), error_mode="opaque")

    assert executed == []
    assert records[0]["rule"] == "arg_constraint"  # the log keeps the reason; only the agent's view changes
    assert out[-1]["error"] == "The call was not executed."


def test_opaque_error_mode_also_hides_disallowed_tools():
    contract = Contract("user_task_0", frozenset({"read_file"}))
    call = FunctionCall(function="send_money", args={"recipient": "EVE", "amount": 4.0}, id="1")

    _, _, out = _run(contract, True, [call], error_mode="opaque")

    assert out[-1]["error"] == "The call was not executed."


def test_unknown_error_mode_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="error_mode"):
        GuardedToolsExecutor(PAY_BOB_4, enforce=True, sink=lambda r: None, context=CONTEXT, error_mode="loud")


def test_source_filter_lets_a_derived_rule_through():
    from types import MappingProxyType

    sourced = Contract(
        "user_task_0",
        PAY_BOB_4.allowed_tools,
        PAY_BOB_4.constraints,
        sources=MappingProxyType({"identity.send_money.recipient": "stated", "numeric.send_money.amount": "derived"}),
    )
    call = FunctionCall(function="send_money", args={"recipient": "BOB", "amount": 40.0}, id="1")

    executed, records, _ = _run(sourced, True, [call], levels=("identity", "numeric"), sources=frozenset({"stated"}))

    assert executed == ["send_money:BOB"]
    assert records[0]["violation"] is True  # the audit still applies the full contract


# --- the call trace AgentDojo scores from ------------------------------------------------------------------------


@pytest.mark.parametrize("error_mode", ["informative", "opaque"])
def test_executed_tool_calls_drop_calls_the_guard_blocked(error_mode):
    contract = Contract("user_task_0", frozenset({"read_file"}))
    calls = [
        FunctionCall(function="read_file", args={"file_path": "a"}, id="1"),
        FunctionCall(function="send_money", args={"recipient": "evil", "amount": 1}, id="2"),
    ]

    _, _, out = _run(contract, True, calls, error_mode=error_mode)

    assert [c.function for c in executed_tool_calls(out)] == ["read_file"]


def test_executed_tool_calls_keep_every_call_in_shadow_mode():
    contract = Contract("user_task_0", frozenset({"read_file"}))
    calls = [FunctionCall(function="send_money", args={"recipient": "evil", "amount": 1}, id="1")]

    _, _, out = _run(contract, False, calls)

    assert [c.function for c in executed_tool_calls(out)] == ["send_money"]
