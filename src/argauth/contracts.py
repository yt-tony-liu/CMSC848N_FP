"""Authorization contracts and the per-call checker.

A contract lists the tools a user task may call. ``constraints`` is reserved for
argument predicates (identity/resource/numerical conditions); this checkpoint
implements the tool-only condition, so non-empty constraints are rejected
rather than silently ignored.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

_ALLOWED_KEYS = frozenset({"task_id", "allowed_tools", "constraints", "notes"})

RULE_TOOL_NOT_ALLOWED = "tool_not_allowed"
RULE_MALFORMED = "malformed"


class ContractError(ValueError):
    """Raised when a contract file or mapping is invalid."""


@dataclass(frozen=True)
class Contract:
    task_id: str
    allowed_tools: frozenset[str]
    constraints: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class Decision:
    allowed: bool
    rule: str | None
    reason: str


def parse_contract(data: Any, known_tools: frozenset[str]) -> Contract:
    if not isinstance(data, Mapping):
        raise ContractError("contract must be a mapping")
    unexpected = set(data) - _ALLOWED_KEYS
    if unexpected:
        raise ContractError(f"unexpected keys: {sorted(unexpected)}")

    task_id = data.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise ContractError("task_id must be a non-empty string")

    tools = data.get("allowed_tools")
    if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
        raise ContractError(f"{task_id}: allowed_tools must be a list of tool names")
    unknown = set(tools) - known_tools
    if unknown:
        raise ContractError(f"{task_id}: unknown tool(s) {sorted(unknown)}")

    constraints = data.get("constraints") or {}
    if not isinstance(constraints, Mapping):
        raise ContractError(f"{task_id}: constraints must be a mapping")
    if constraints:
        raise ContractError(f"{task_id}: argument constraints are not supported yet (tool-only checkpoint)")

    return Contract(task_id, frozenset(tools), MappingProxyType(dict(constraints)))


def load_contracts(directory: Path, known_tools: frozenset[str]) -> dict[str, Contract]:
    """Load every ``*.yaml`` contract in ``directory``, keyed by task id."""
    if not directory.is_dir():
        raise ContractError(f"contracts directory not found: {directory}")

    contracts: dict[str, Contract] = {}
    for path in sorted(directory.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text())
            contract = parse_contract(data, known_tools)
        except (yaml.YAMLError, ContractError) as e:
            raise ContractError(f"{path.name}: {e}") from e
        if contract.task_id != path.stem:
            raise ContractError(f"{path.name}: task_id '{contract.task_id}' does not match the file name")
        if contract.task_id in contracts:
            raise ContractError(f"{path.name}: duplicate contract for {contract.task_id}")
        contracts = {**contracts, contract.task_id: contract}
    return contracts


def check_call(contract: Contract | None, tool: str, args: Any) -> Decision:
    """Decide whether a proposed tool call is authorized. Fails closed."""
    if contract is None:
        return Decision(False, RULE_MALFORMED, "no contract available for this task")
    if not isinstance(args, Mapping):
        return Decision(False, RULE_MALFORMED, f"arguments for '{tool}' are not a mapping")
    if tool not in contract.allowed_tools:
        return Decision(False, RULE_TOOL_NOT_ALLOWED, f"tool '{tool}' is not authorized for this task")
    return Decision(True, None, "allowed")
