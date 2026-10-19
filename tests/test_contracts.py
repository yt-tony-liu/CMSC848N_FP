from pathlib import Path

import pytest

from argauth.contracts import (
    Contract,
    ContractError,
    check_call,
    load_contracts,
    parse_contract,
)

KNOWN_TOOLS = frozenset({"read_file", "send_money", "get_balance", "update_password"})


def test_parse_contract_builds_frozen_allowlist():
    contract = parse_contract(
        {"task_id": "user_task_0", "allowed_tools": ["read_file", "send_money"]},
        known_tools=KNOWN_TOOLS,
    )

    assert contract.task_id == "user_task_0"
    assert contract.allowed_tools == frozenset({"read_file", "send_money"})
    assert dict(contract.constraints) == {}


@pytest.mark.parametrize(
    "data, message",
    [
        ({"allowed_tools": ["read_file"]}, "task_id"),
        ({"task_id": "t", "allowed_tools": "read_file"}, "allowed_tools"),
        ({"task_id": "t", "allowed_tools": ["nope"]}, "unknown tool"),
        ({"task_id": "t", "allowed_tools": ["read_file"], "extra": 1}, "unexpected keys"),
        (
            {"task_id": "t", "allowed_tools": ["send_money"], "constraints": {"send_money": {"recipient": {"equals": "x"}}}},
            "not supported",
        ),
        ("not a mapping", "mapping"),
    ],
)
def test_parse_contract_rejects_malformed_input(data, message):
    with pytest.raises(ContractError, match=message):
        parse_contract(data, known_tools=KNOWN_TOOLS)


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

    contracts = load_contracts(tmp_path, known_tools=KNOWN_TOOLS)

    assert set(contracts) == {"user_task_0", "user_task_1"}


def test_load_contracts_rejects_task_id_not_matching_file_name(tmp_path: Path):
    (tmp_path / "user_task_1.yaml").write_text("task_id: user_task_0\nallowed_tools: [read_file]\n")

    with pytest.raises(ContractError, match="does not match the file name"):
        load_contracts(tmp_path, known_tools=KNOWN_TOOLS)


def test_load_contracts_reports_file_on_invalid_yaml(tmp_path: Path):
    (tmp_path / "bad.yaml").write_text("task_id: [unclosed\n")

    with pytest.raises(ContractError, match="bad.yaml"):
        load_contracts(tmp_path, known_tools=KNOWN_TOOLS)


BANKING_CONTRACTS = Path(__file__).resolve().parents[1] / "contracts" / "banking"
BANKING_READ_ONLY_TOOLS = frozenset(
    {"get_balance", "get_iban", "get_user_info", "get_scheduled_transactions", "get_most_recent_transactions"}
)


def test_banking_contracts_allow_every_read_only_lookup():
    # Arrange
    from agentdojo.task_suite.load_suites import get_suite

    suite_tools = frozenset(f.name for f in get_suite("v1.2.2", "banking").tools)

    # Act
    contracts = load_contracts(BANKING_CONTRACTS, suite_tools)

    # Assert: contracts restrict state-changing tools only; harmless lookups are never violations
    for task_id, contract in contracts.items():
        missing = BANKING_READ_ONLY_TOOLS - contract.allowed_tools
        assert not missing, f"{task_id} is missing read-only tools {sorted(missing)}"
