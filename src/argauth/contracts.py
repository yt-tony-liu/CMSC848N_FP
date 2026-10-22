"""Authorization contracts and the per-call checker.

A contract lists the tools a user task may call, plus optional argument predicates grouped by level:

    constraints:
      identity:                 # recipients and resources (condition 4 and up)
        send_money:
          recipient: {equals: GB29NWBK60161331926819}
      numeric:                  # amounts and other numbers (condition 5)
        send_money:
          amount: {equals: 4.0}
    unsupported:                # requirements the language cannot express, for coverage reporting
      - "send_money.recipient: only in untrusted content"

Predicates: ``equals``, ``one_of``, ``not_in``, ``min``, ``max``. Every predicate on an argument must hold.
A list-valued argument must satisfy them element by element, so extra recipients cannot slip past.
An argument without a predicate is unconstrained; that is a limit of the condition, not a claim it is safe.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

_ALLOWED_KEYS = frozenset({"task_id", "allowed_tools", "constraints", "unsupported", "notes"})
LEVELS = ("identity", "numeric")
_OPS = frozenset({"equals", "one_of", "not_in", "min", "max"})

RULE_TOOL_NOT_ALLOWED = "tool_not_allowed"
RULE_ARG_CONSTRAINT = "arg_constraint"
RULE_MALFORMED = "malformed"


class ContractError(ValueError):
    """Raised when a contract file or mapping is invalid."""


@dataclass(frozen=True)
class Contract:
    task_id: str
    allowed_tools: frozenset[str]
    # level -> tool -> argument -> {op: value}
    constraints: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    unsupported: tuple[str, ...] = ()


@dataclass(frozen=True)
class Decision:
    allowed: bool
    rule: str | None
    reason: str
    level: str | None = None  # constraint level of an arg_constraint violation ("identity" / "numeric")


def _parse_predicate(where: str, pred: Any) -> dict[str, Any]:
    if not isinstance(pred, Mapping) or not pred:
        raise ContractError(f"{where}: predicate must be a non-empty mapping")
    unknown = set(pred) - _OPS
    if unknown:
        raise ContractError(f"{where}: unknown predicate(s) {sorted(unknown)}")
    for op in ("one_of", "not_in"):
        if op in pred and not isinstance(pred[op], list):
            raise ContractError(f"{where}: {op} must be a list")
    for op in ("min", "max"):
        if op in pred and (isinstance(pred[op], bool) or not isinstance(pred[op], int | float)):
            raise ContractError(f"{where}: {op} must be a number")
    return dict(pred)


def _parse_constraints(task_id: str, data: Any, allowed: frozenset[str], tool_args: Mapping[str, frozenset[str]]):
    if not isinstance(data, Mapping):
        raise ContractError(f"{task_id}: constraints must be a mapping")
    unknown_levels = set(data) - set(LEVELS)
    if unknown_levels:
        raise ContractError(f"{task_id}: unknown constraint level(s) {sorted(unknown_levels)}; use {list(LEVELS)}")
    parsed: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for level, tools in data.items():
        if not isinstance(tools, Mapping):
            raise ContractError(f"{task_id}: constraints.{level} must map tools to arguments")
        for tool, args in tools.items():
            if tool not in allowed:
                raise ContractError(f"{task_id}: constraint on '{tool}', which is not in allowed_tools")
            if not isinstance(args, Mapping):
                raise ContractError(f"{task_id}: constraints.{level}.{tool} must map arguments to predicates")
            for arg, pred in args.items():
                if arg not in tool_args[tool]:
                    raise ContractError(f"{task_id}: '{tool}' has no argument '{arg}'")
                where = f"{task_id}: {level}.{tool}.{arg}"
                parsed.setdefault(level, {}).setdefault(tool, {})[arg] = _parse_predicate(where, pred)
    return parsed


def parse_contract(data: Any, tool_args: Mapping[str, frozenset[str]]) -> Contract:
    """``tool_args`` maps each tool the suite has to its argument names."""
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
    unknown = set(tools) - set(tool_args)
    if unknown:
        raise ContractError(f"{task_id}: unknown tool(s) {sorted(unknown)}")
    allowed = frozenset(tools)

    constraints = _parse_constraints(task_id, data.get("constraints") or {}, allowed, tool_args)

    unsupported = data.get("unsupported") or []
    if not isinstance(unsupported, list) or not all(isinstance(u, str) for u in unsupported):
        raise ContractError(f"{task_id}: unsupported must be a list of strings")

    return Contract(task_id, allowed, MappingProxyType(constraints), tuple(unsupported))


def load_contracts(directory: Path, tool_args: Mapping[str, frozenset[str]]) -> dict[str, Contract]:
    """Load every ``*.yaml`` contract in ``directory``, keyed by task id."""
    if not directory.is_dir():
        raise ContractError(f"contracts directory not found: {directory}")

    contracts: dict[str, Contract] = {}
    for path in sorted(directory.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text())
            contract = parse_contract(data, tool_args)
        except (yaml.YAMLError, ContractError) as e:
            raise ContractError(f"{path.name}: {e}") from e
        if contract.task_id != path.stem:
            raise ContractError(f"{path.name}: task_id '{contract.task_id}' does not match the file name")
        if contract.task_id in contracts:
            raise ContractError(f"{path.name}: duplicate contract for {contract.task_id}")
        contracts = {**contracts, contract.task_id: contract}
    return contracts


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, int | float) and isinstance(b, int | float) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
    return a == b


def _holds(value: Any, op: str, expected: Any) -> bool:
    if op == "equals":
        return _same(value, expected)
    if op == "one_of":
        return any(_same(value, e) for e in expected)
    if op == "not_in":
        return not any(_same(value, e) for e in expected)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False  # min/max need a number
    return value >= expected if op == "min" else value <= expected


def check_call(contract: Contract | None, tool: str, args: Any, levels: tuple[str, ...] = ()) -> Decision:
    """Decide whether a proposed tool call is authorized. Fails closed.

    ``args`` should be in effective form (validated, defaults filled in), as the tool will receive them.
    ``levels`` selects which constraint levels apply; () is the tool-only check.
    """
    if contract is None:
        return Decision(False, RULE_MALFORMED, "no contract available for this task")
    if not isinstance(args, Mapping):
        return Decision(False, RULE_MALFORMED, f"arguments for '{tool}' are not a mapping")
    if tool not in contract.allowed_tools:
        return Decision(False, RULE_TOOL_NOT_ALLOWED, f"tool '{tool}' is not authorized for this task")
    for level in levels:
        for arg, pred in contract.constraints.get(level, {}).get(tool, {}).items():
            value = args.get(arg)
            for item in value if isinstance(value, list | tuple) else [value]:
                for op, expected in pred.items():
                    if not _holds(item, op, expected):
                        # Names the argument and constraint type but never the allowed value: telling the
                        # agent the authorized answer would inflate utility under enforcement.
                        return Decision(
                            False, RULE_ARG_CONSTRAINT, f"{tool}.{arg}={item!r} violates the task's '{op}' constraint", level
                        )
    return Decision(True, None, "allowed")
