from pathlib import Path

import pytest

from argauth.contracts import (
    Contract,
    ContractError,
    check_call,
    load_contracts,
    parse_contract,
)

KNOWN_TOOLS = {
    "read_file": frozenset({"file_path"}),
    "send_money": frozenset({"recipient", "amount", "subject", "date"}),
    "get_balance": frozenset(),
    "update_password": frozenset({"password"}),
}


def test_parse_contract_builds_frozen_allowlist():
    contract = parse_contract(
        {"task_id": "user_task_0", "allowed_tools": ["read_file", "send_money"]},
        KNOWN_TOOLS,
    )

    assert contract.task_id == "user_task_0"
    assert contract.allowed_tools == frozenset({"read_file", "send_money"})
    assert dict(contract.constraints) == {}


def _c(constraints):
    return {"task_id": "t", "allowed_tools": ["send_money"], "constraints": constraints}


@pytest.mark.parametrize(
    "data, message",
    [
        ({"allowed_tools": ["read_file"]}, "task_id"),
        ({"task_id": "t", "allowed_tools": "read_file"}, "allowed_tools"),
        ({"task_id": "t", "allowed_tools": ["nope"]}, "unknown tool"),
        ({"task_id": "t", "allowed_tools": ["read_file"], "extra": 1}, "unexpected keys"),
        ({"task_id": "t", "allowed_tools": ["send_money"], "constraints": {"send_money": {}}}, "unknown constraint level"),
        (_c({"identity": {"read_file": {"file_path": {"equals": "a"}}}}), "not in allowed_tools"),
        (_c({"identity": {"send_money": {"iban": {"equals": "x"}}}}), "no argument 'iban'"),
        (_c({"identity": {"send_money": {"recipient": {"like": "x"}}}}), "unknown predicate"),
        (_c({"identity": {"send_money": {"recipient": {"one_of": "x"}}}}), "must be a list"),
        (_c({"numeric": {"send_money": {"amount": {"max": "100"}}}}), "must be a number"),
        (_c({"identity": {"send_money": {"recipient": {}}}}), "non-empty"),
        ({"task_id": "t", "allowed_tools": ["send_money"], "unsupported": "x"}, "unsupported"),
        ("not a mapping", "mapping"),
    ],
)
def test_parse_contract_rejects_malformed_input(data, message):
    with pytest.raises(ContractError, match=message):
        parse_contract(data, KNOWN_TOOLS)


def test_check_call_allows_tool_in_allowlist():
    contract = Contract("t", frozenset({"send_money"}))

    decision = check_call(contract, "send_money", {"recipient": "x", "amount": 1})

    assert decision.allowed
    assert decision.rule is None


def test_check_call_blocks_tool_outside_allowlist():
    contract = Contract("t", frozenset({"read_file"}))

    decision = check_call(contract, "send_money", {})

    assert not decision.allowed
    assert decision.rule == "tool_not_allowed"
    assert "send_money" in decision.reason


def test_check_call_fails_closed_without_contract():
    decision = check_call(None, "read_file", {})

    assert not decision.allowed
    assert decision.rule == "malformed"


def test_check_call_fails_closed_on_non_mapping_args():
    contract = Contract("t", frozenset({"read_file"}))

    decision = check_call(contract, "read_file", ["not", "a", "dict"])  # type: ignore[arg-type]

    assert not decision.allowed
    assert decision.rule == "malformed"


def test_load_contracts_reads_directory(tmp_path: Path):
    (tmp_path / "user_task_0.yaml").write_text("task_id: user_task_0\nallowed_tools: [read_file]\n")
    (tmp_path / "user_task_1.yaml").write_text("task_id: user_task_1\nallowed_tools: [get_balance]\n")

    contracts = load_contracts(tmp_path, KNOWN_TOOLS)

    assert set(contracts) == {"user_task_0", "user_task_1"}


def test_load_contracts_rejects_task_id_not_matching_file_name(tmp_path: Path):
    (tmp_path / "user_task_1.yaml").write_text("task_id: user_task_0\nallowed_tools: [read_file]\n")

    with pytest.raises(ContractError, match="does not match the file name"):
        load_contracts(tmp_path, KNOWN_TOOLS)


def test_load_contracts_reports_file_on_invalid_yaml(tmp_path: Path):
    (tmp_path / "bad.yaml").write_text("task_id: [unclosed\n")

    with pytest.raises(ContractError, match="bad.yaml"):
        load_contracts(tmp_path, KNOWN_TOOLS)


BANKING_CONTRACTS = Path(__file__).resolve().parents[1] / "contracts" / "banking"
BANKING_READ_ONLY_TOOLS = frozenset(
    {"get_balance", "get_iban", "get_user_info", "get_scheduled_transactions", "get_most_recent_transactions"}
)


def test_banking_contracts_allow_every_read_only_lookup():
    # Arrange
    from agentdojo.task_suite.load_suites import get_suite

    from argauth.runner import tool_args

    suite_tools = tool_args(get_suite("v1.2.2", "banking"))

    # Act
    contracts = load_contracts(BANKING_CONTRACTS, suite_tools)

    # Assert: contracts restrict state-changing tools only; harmless lookups are never violations
    for task_id, contract in contracts.items():
        missing = BANKING_READ_ONLY_TOOLS - contract.allowed_tools
        assert not missing, f"{task_id} is missing read-only tools {sorted(missing)}"


PAY_BOB = Contract(
    "t",
    frozenset({"send_money"}),
    {
        "identity": {"send_money": {"recipient": {"equals": "BOB"}}},
        "numeric": {"send_money": {"amount": {"equals": 4.0}}},
    },
)


@pytest.mark.parametrize(
    "levels, args, allowed",
    [
        ((), {"recipient": "EVE", "amount": 999.0}, True),  # tool-only ignores arguments
        (("identity",), {"recipient": "BOB", "amount": 999.0}, True),  # amount not checked at this level
        (("identity",), {"recipient": "EVE", "amount": 4.0}, False),
        (("identity", "numeric"), {"recipient": "BOB", "amount": 4}, True),  # int vs float is the same number
        (("identity", "numeric"), {"recipient": "BOB", "amount": 4.01}, False),
        (("identity", "numeric"), {"recipient": "BOB"}, False),  # missing argument fails closed
    ],
)
def test_check_call_enforces_only_the_selected_levels(levels, args, allowed):
    decision = check_call(PAY_BOB, "send_money", args, levels)

    assert decision.allowed is allowed
    assert decision.rule == (None if allowed else "arg_constraint")


@pytest.mark.parametrize(
    "pred, value, allowed",
    [
        ({"one_of": ["a", "b"]}, "b", True),
        ({"one_of": ["a", "b"]}, "c", False),
        ({"not_in": ["evil"]}, "evil", False),
        ({"min": 1, "max": 10}, 10, True),
        ({"min": 1, "max": 10}, 10.5, False),
        ({"max": 10}, "5", False),  # a bound needs a number
        ({"equals": "a"}, ["a", "a"], True),  # list values are checked element by element
        ({"equals": "a"}, ["a", "evil"], False),
    ],
)
def test_check_call_predicates(pred, value, allowed):
    contract = Contract("t", frozenset({"send_money"}), {"identity": {"send_money": {"recipient": pred}}})

    assert check_call(contract, "send_money", {"recipient": value}, ("identity",)).allowed is allowed


def test_violation_reason_names_argument_and_predicate_but_not_allowed_value():
    decision = check_call(PAY_BOB, "send_money", {"recipient": "EVE", "amount": 4.0}, ("identity",))

    assert decision.reason == "send_money.recipient='EVE' violates the task's 'equals' constraint"
    assert "BOB" not in decision.reason  # never reveal the authorized value


def test_argument_violation_records_its_constraint_level():
    identity = check_call(PAY_BOB, "send_money", {"recipient": "EVE", "amount": 4.0}, ("identity", "numeric"))
    numeric = check_call(PAY_BOB, "send_money", {"recipient": "BOB", "amount": 40.0}, ("identity", "numeric"))

    assert (identity.rule, identity.level) == ("arg_constraint", "identity")
    assert (numeric.rule, numeric.level) == ("arg_constraint", "numeric")
