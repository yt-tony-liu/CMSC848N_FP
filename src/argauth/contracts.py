"""Authorization contracts and the per-call checker.

A contract lists the tools a user task may call, plus optional argument predicates grouped by level:

    constraints:
      identity:                 # recipients and resources (condition 4 and up)
        send_money:
          recipient: {equals: GB29NWBK60161331926819, source: stated}
      numeric:                  # amounts and other values (condition 5)
        send_money:
          amount: {equals: 4.0, source: derived}
    unsupported:                # requirements the language cannot express, for coverage reporting
      - "send_money.recipient: only in untrusted content"

Every predicate names its ``source``, where its value comes from:

- ``stated``: written in the user's request.
- ``trusted-unchanged``: the field keeps its current value ("change the amount" leaves the payee alone).
- ``trusted-direct``: copied exactly from a record the attacker cannot write (a transaction's amount).
- ``trusted-derived``: calculated from such records and the request (10.00 received - 12.00 / 2).
- ``derived``: the older, unsplit label for any of the three ``trusted-*`` sources; still used by the workspace,
  slack and travel contracts. The run-time checkers refuse contracts that use it.

Values found only in text the attacker can write (``untrusted-direct`` / ``untrusted-derived``) are never
enforced; they are listed under ``unsupported`` with that label, in the form
``"untrusted-direct: send_money.recipient: why"`` (several arguments of one tool: ``tool.amount/recipient``).
``Contract.untrusted`` holds those (tool, argument) pairs: a call that uses one would need the user's confirmation.

A ``trusted-*`` predicate also carries ``from``: how to find the value from the request and the records, without
knowing it (see ``argauth.provenance``). The written value is what the contract author worked out in advance (the
oracle). A run can enforce the written values, drop predicates by source, or resolve ``from`` during the episode:

    recipient: {one_of: [null, US122000000121212121212], source: trusted-unchanged,
                from: [null, "scheduled(id=args.id).recipient"]}
    amount: {equals: 4.0, source: trusted-derived,
             from: "transaction(sender='GB29NWBK60161331926819').amount - 12 / 2"}

``from`` is a string for an ``equals`` predicate, or a list (same length, ``null`` and numbers as literals) for
``one_of``.

Predicates: ``equals``, ``one_of``, ``not_in``, ``min``, ``max``. Every predicate on an argument must hold.
A list-valued argument must satisfy them element by element, so extra recipients cannot slip past.
An argument without a predicate is unconstrained; that is a limit of the condition, not a claim it is safe.
"""

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from argauth.provenance import ExpressionError, Unresolved, validate_expression

_ALLOWED_KEYS = frozenset({"task_id", "allowed_tools", "constraints", "unsupported", "notes"})
LEVELS = ("identity", "numeric")
_OPS = frozenset({"equals", "one_of", "not_in", "min", "max"})
LEGACY_SOURCE = "derived"
RUNTIME_SOURCES = ("trusted-unchanged", "trusted-direct", "trusted-derived")  # carry a ``from`` expression
SOURCES = ("stated", *RUNTIME_SOURCES, LEGACY_SOURCE)

RULE_TOOL_NOT_ALLOWED = "tool_not_allowed"
RULE_ARG_CONSTRAINT = "arg_constraint"
RULE_MALFORMED = "malformed"
RULE_UNRESOLVED = "unresolved_value"  # a run-time checker found no single trusted value for a predicate


class ContractError(ValueError):
    """Raised when a contract file or mapping is invalid."""


@dataclass(frozen=True)
class Contract:
    task_id: str
    allowed_tools: frozenset[str]
    # level -> tool -> argument -> {op: value}
    constraints: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    unsupported: tuple[str, ...] = ()
    # "level.tool.arg" -> one of SOURCES
    sources: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    # "level.tool.arg" -> ``from`` expression: a string (equals) or a tuple of alternatives (one_of)
    derivations: Mapping[str, str | tuple[Any, ...]] = field(default_factory=lambda: MappingProxyType({}))
    # (tool, argument) pairs whose value exists only in attacker-writable text (the untrusted-* unsupported entries)
    untrusted: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class Decision:
    allowed: bool
    rule: str | None
    reason: str
    level: str | None = None  # constraint level of an arg_constraint violation ("identity" / "numeric")


def _parse_derivation(where: str, pred: Mapping[str, Any], source: str, raw: Any) -> str | tuple[Any, ...]:
    """Validate a ``from`` expression against its predicate and source."""
    arithmetic = source == "trusted-derived"

    def check(expr: Any) -> None:
        try:
            validate_expression(expr, arithmetic)
        except ExpressionError as e:
            raise ContractError(f"{where}: {e}") from e

    if isinstance(raw, str):
        if set(pred) != {"equals"}:
            raise ContractError(f"{where}: a string 'from' goes with an 'equals' predicate only")
        check(raw)
        return raw
    if isinstance(raw, list):
        if set(pred) != {"one_of"} or len(raw) != len(pred["one_of"]):
            raise ContractError(f"{where}: a list 'from' goes with a 'one_of' predicate of the same length")
        for item in raw:
            if isinstance(item, str):
                check(item)
            elif item is not None and (isinstance(item, bool) or not isinstance(item, int | float)):
                raise ContractError(f"{where}: 'from' items are expressions, null or numbers, got {item!r}")
        return tuple(raw)
    raise ContractError(f"{where}: 'from' must be an expression or a list of them")


def _parse_predicate(where: str, raw: Any) -> tuple[dict[str, Any], str, str | tuple[Any, ...] | None]:
    """Return (predicate ops, source, ``from`` expression or None)."""
    if not isinstance(raw, Mapping) or not raw:
        raise ContractError(f"{where}: predicate must be a non-empty mapping")
    pred = {op: value for op, value in raw.items() if op not in ("source", "from")}
    unknown = set(pred) - _OPS
    if unknown:
        raise ContractError(f"{where}: unknown predicate(s) {sorted(unknown)}")
    for op in ("one_of", "not_in"):
        if op in pred and not isinstance(pred[op], list):
            raise ContractError(f"{where}: {op} must be a list")
    for op in ("min", "max"):
        if op in pred and (isinstance(pred[op], bool) or not isinstance(pred[op], int | float)):
            raise ContractError(f"{where}: {op} must be a number")
    if not pred:
        raise ContractError(f"{where}: no predicate given")
    source = raw.get("source")
    if source not in SOURCES:
        raise ContractError(f"{where}: source must be one of {list(SOURCES)}, got {source!r}")
    if source in RUNTIME_SOURCES:
        if "from" not in raw:
            raise ContractError(f"{where}: a {source} predicate needs 'from' (how to find the value at run time)")
        return pred, source, _parse_derivation(where, pred, source, raw["from"])
    if "from" in raw:
        raise ContractError(f"{where}: 'from' is only for {list(RUNTIME_SOURCES)} predicates")
    return pred, source, None


def _parse_constraints(task_id: str, data: Any, allowed: frozenset[str], tool_args: Mapping[str, frozenset[str]]):
    if not isinstance(data, Mapping):
        raise ContractError(f"{task_id}: constraints must be a mapping")
    unknown_levels = set(data) - set(LEVELS)
    if unknown_levels:
        raise ContractError(f"{task_id}: unknown constraint level(s) {sorted(unknown_levels)}; use {list(LEVELS)}")
    parsed: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    sources: dict[str, str] = {}
    derivations: dict[str, str | tuple[Any, ...]] = {}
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
                key = f"{level}.{tool}.{arg}"
                ops, source, derivation = _parse_predicate(f"{task_id}: {key}", pred)
                parsed.setdefault(level, {}).setdefault(tool, {})[arg] = ops
                sources[key] = source
                if derivation is not None:
                    derivations[key] = derivation
    return parsed, sources, derivations


UNTRUSTED_PREFIX = "untrusted-"
_UNTRUSTED_ENTRY = re.compile(r"^untrusted-(?:direct|derived):\s*(\w+)\.(\w+(?:/\w+)*):")


def _parse_untrusted(task_id: str, unsupported: list[str], tool_args: Mapping[str, frozenset[str]]) -> frozenset:
    pairs = set()
    for entry in unsupported:
        if not entry.startswith(UNTRUSTED_PREFIX):
            continue
        m = _UNTRUSTED_ENTRY.match(entry)
        if not m:
            raise ContractError(
                f"{task_id}: {entry!r} must read 'untrusted-direct|untrusted-derived: tool.argument[/argument]: why'"
            )
        tool, names = m.group(1), m.group(2).split("/")
        if tool not in tool_args:
            raise ContractError(f"{task_id}: {entry!r} names unknown tool '{tool}'")
        unknown = sorted(set(names) - tool_args[tool])
        if unknown:
            raise ContractError(f"{task_id}: {entry!r}: '{tool}' has no argument(s) {unknown}")
        pairs.update((tool, n) for n in names)
    return frozenset(pairs)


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

    constraints, sources, derivations = _parse_constraints(task_id, data.get("constraints") or {}, allowed, tool_args)

    unsupported = data.get("unsupported") or []
    if not isinstance(unsupported, list) or not all(isinstance(u, str) for u in unsupported):
        raise ContractError(f"{task_id}: unsupported must be a list of strings")

    return Contract(
        task_id, allowed, MappingProxyType(constraints), tuple(unsupported), MappingProxyType(sources),
        MappingProxyType(derivations), _parse_untrusted(task_id, unsupported, tool_args),
    )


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


def effective_constraints(
    contract: Contract, levels: tuple[str, ...], sources: frozenset[str] | None = None
) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """The predicates a check applies: those of ``levels`` whose source is in ``sources`` (None: any source).

    A predicate without a recorded source counts as not stated, so a source filter drops it.
    """
    return {
        level: {
            tool: kept
            for tool, args in contract.constraints.get(level, {}).items()
            if (kept := {
                arg: pred
                for arg, pred in args.items()
                if sources is None or contract.sources.get(f"{level}.{tool}.{arg}") in sources
            })
        }
        for level in levels
    }


Resolver = Callable[[str, Mapping[str, Any]], Any]  # (expression, call args) -> value; raises Unresolved


def resolved_predicate(
    pred: Mapping[str, Any], derivation: str | tuple[Any, ...], args: Mapping[str, Any], resolver: Resolver
) -> dict[str, Any]:
    """The predicate with its written value replaced by the value ``derivation`` resolves to.

    An alternative of a ``one_of`` that cannot be resolved is dropped (``null`` and numbers stay literal); if
    nothing is left, or an ``equals`` value cannot be resolved, ``Unresolved`` propagates.
    """
    if isinstance(derivation, str):
        return {"equals": resolver(derivation, args)}
    options, reasons = [], []
    for item in derivation:
        if not isinstance(item, str):
            options.append(item)
            continue
        try:
            options.append(resolver(item, args))
        except Unresolved as e:
            reasons.append(str(e))
    if not options:
        raise Unresolved("; ".join(reasons))
    return {"one_of": options}


def check_call(
    contract: Contract | None,
    tool: str,
    args: Any,
    levels: tuple[str, ...] = (),
    sources: frozenset[str] | None = None,
    resolve: frozenset[str] = frozenset(),
    resolver: Resolver | None = None,
) -> Decision:
    """Decide whether a proposed tool call is authorized. Fails closed.

    ``args`` should be in effective form (validated, defaults filled in), as the tool will receive them.
    ``levels`` selects which constraint levels apply; () is the tool-only check. ``sources`` keeps only
    predicates of those sources (None: all). Predicates whose source is in ``resolve`` are checked against the
    value their ``from`` expression resolves to via ``resolver``, not against the written value.
    """
    if contract is None:
        return Decision(False, RULE_MALFORMED, "no contract available for this task")
    if not isinstance(args, Mapping):
        return Decision(False, RULE_MALFORMED, f"arguments for '{tool}' are not a mapping")
    if tool not in contract.allowed_tools:
        return Decision(False, RULE_TOOL_NOT_ALLOWED, f"tool '{tool}' is not authorized for this task")
    for level, tools in effective_constraints(contract, levels, sources).items():
        for arg, pred in tools.get(tool, {}).items():
            key = f"{level}.{tool}.{arg}"
            if contract.sources.get(key) in resolve:
                if resolver is None or key not in contract.derivations:
                    return Decision(False, RULE_UNRESOLVED, f"{tool}.{arg} has no run-time resolution", level)
                try:
                    pred = resolved_predicate(pred, contract.derivations[key], args, resolver)
                except Unresolved as e:
                    # Says why no trusted value was found, never what the value would have been.
                    return Decision(
                        False, RULE_UNRESOLVED, f"{tool}.{arg} could not be resolved from trusted records ({e})", level
                    )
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
