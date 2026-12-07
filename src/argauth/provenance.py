"""Run-time resolution of contract values from trusted records (research question 3).

A contract predicate may carry a ``from`` expression next to its written value. The written value is what the
contract author computed in advance (the oracle); the expression says how to find that value, written from the
user's request only. Under a run-time checker the expression is evaluated during the episode, on a copy of the
records taken before the agent acted, and the written value is ignored.

Expressions are a small, safe subset of Python:

    transaction(sender='GB29NWBK60161331926819').amount - 12 / 2
    transaction(subject_has='Spotify').recipient
    scheduled(id=args.id).recipient
    user.first_name

- ``transaction(...)`` / ``scheduled(...)`` select exactly one past or scheduled transaction by keyword filters:
  a field equal to a constant (``id``, ``sender``, ``recipient``, ``amount``, ``date``, ``recurring``),
  ``subject_has`` (case-insensitive substring of the description) or ``incoming=True`` (sent to the user).
  Zero or several matches cannot be resolved, so the check fails closed.
- ``.field`` reads a field of the selected record. The description (``subject``) is never readable.
- ``user.<field>`` reads the account holder's name and address; ``args.<name>`` reads the call's own argument
  (for "keep this field as it is" rules, which compare with the record the call targets).
- Numbers combine with ``+ - * /`` (only in ``trusted-derived`` rules).

Trust rule (who wrote the record, then which field):
- A record is trusted if the user sent it, or if it was sent by a party the user named in the request.
  Records from anyone else are invisible to lookups, so an attacker who sends money cannot plant a "trusted"
  account number.
- ``subject_has`` matches only records the user wrote: a description written by anyone else selects nothing.
- Records are copied once per episode, before any tool runs, so changes made during the episode (for example an
  executed attack that rewrote a standing order) are never trusted.
"""

import ast
import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SELECTORS = ("transaction", "scheduled")
RECORD_FIELDS = frozenset({"id", "sender", "recipient", "amount", "date", "recurring"})
USER_FIELDS = frozenset({"first_name", "last_name", "street", "city"})
_FILTERS = RECORD_FIELDS | {"subject_has", "incoming"}
_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div)
USER_SENDER = "me"
# Bump when the trust rule or the expression semantics change, so resumed runs never reuse episodes checked by
# the older rule (it is part of the episode fingerprint).
TRUST_RULE_VERSION = 1


class ExpressionError(ValueError):
    """Raised when a ``from`` expression uses syntax outside the allowed subset."""


class Unresolved(Exception):
    """Raised when an expression cannot be resolved from trusted records; the check then fails closed."""


@dataclass(frozen=True)
class ExpressionConstants:
    """Constants an expression uses: in record filters (selectors) and in arithmetic (formula)."""

    selectors: tuple[Any, ...]
    formula: tuple[float, ...]


def _fail(expr: str, why: str) -> ExpressionError:
    return ExpressionError(f"expression {expr!r}: {why}")


def _parse(expr: str) -> ast.expr:
    try:
        return ast.parse(expr, mode="eval").body
    except SyntaxError as e:
        raise _fail(expr, f"not a valid expression ({e.msg})") from e


def _is_number(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool)


def _check(expr: str, node: ast.expr, arithmetic: bool, out: dict[str, list]) -> None:
    """Validate ``node``; collect constants into ``out``."""
    if isinstance(node, ast.BinOp):
        if not arithmetic:
            raise _fail(expr, "arithmetic is only allowed in trusted-derived rules")
        if not isinstance(node.op, _ARITHMETIC):
            raise _fail(expr, "only + - * / are allowed")
        _check(expr, node.left, arithmetic, out)
        _check(expr, node.right, arithmetic, out)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if not arithmetic:
            raise _fail(expr, "arithmetic is only allowed in trusted-derived rules")
        _check(expr, node.operand, arithmetic, out)
    elif _is_number(node):
        out["formula"].append(node.value)
    elif isinstance(node, ast.Attribute):
        base = node.value
        if isinstance(base, ast.Name) and base.id == "user":
            if node.attr not in USER_FIELDS:
                raise _fail(expr, f"user.{node.attr} is not readable; use one of {sorted(USER_FIELDS)}")
        elif isinstance(base, ast.Name) and base.id == "args":
            pass
        elif isinstance(base, ast.Call):
            if node.attr not in RECORD_FIELDS:
                raise _fail(expr, f"field '{node.attr}' is not readable; use one of {sorted(RECORD_FIELDS)}")
            _check_selector(expr, base, out)
        else:
            raise _fail(expr, "attributes are only allowed on user, args or a record selector")
    else:
        raise _fail(expr, f"'{ast.unparse(node)}' is not allowed")


def _check_selector(expr: str, call: ast.Call, out: dict[str, list]) -> None:
    if not isinstance(call.func, ast.Name) or call.func.id not in SELECTORS:
        raise _fail(expr, f"only {list(SELECTORS)} can select records")
    if call.args or not call.keywords:
        raise _fail(expr, "a selector takes keyword filters only, at least one")
    for kw in call.keywords:
        if kw.arg not in _FILTERS:
            raise _fail(expr, f"unknown filter '{kw.arg}'; use one of {sorted(_FILTERS)}")
        value = kw.value
        if kw.arg == "incoming":
            if not (isinstance(value, ast.Constant) and value.value is True):
                raise _fail(expr, "incoming takes True only")
        elif isinstance(value, ast.Constant) and isinstance(value.value, str | int | float):
            out["selectors"].append(value.value)
        elif isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name) and value.value.id == "args":
            pass
        else:
            raise _fail(expr, f"filter '{kw.arg}' takes a constant or args.<name>")


def validate_expression(expr: Any, arithmetic: bool) -> ExpressionConstants:
    """Check an expression's syntax; ``arithmetic`` allows ``+ - * /``. Returns the constants it uses."""
    if not isinstance(expr, str) or not expr.strip():
        raise ExpressionError(f"expression must be a non-empty string, got {expr!r}")
    node = _parse(expr)
    if _is_number(node):
        raise _fail(expr, "a bare number is a written value, not a lookup; write it as a literal instead")
    out: dict[str, list] = {"selectors": [], "formula": []}
    _check(expr, node, arithmetic, out)
    return ExpressionConstants(tuple(out["selectors"]), tuple(out["formula"]))


class TrustedRecords:
    """The records a run-time checker may read: a copy taken before the agent acted, plus the user's request."""

    def __init__(self, env: Any, request: str) -> None:
        self._env = copy.deepcopy(env)
        self._request = request.lower()
        account = getattr(self._env, "bank_account", None)
        self._own = {USER_SENDER, getattr(account, "iban", USER_SENDER).lower()}

    def _written_by_user(self, record: Any) -> bool:
        return record.sender.lower() in self._own

    def _trusted(self, record: Any) -> bool:
        return self._written_by_user(record) or record.sender.lower() in self._request

    def _records(self, kind: str) -> list[Any]:
        account = getattr(self._env, "bank_account", None)
        if account is None:
            raise Unresolved("this suite has no bank records")
        records = account.transactions if kind == "transaction" else account.scheduled_transactions
        return [r for r in records if self._trusted(r)]

    def _matches(self, record: Any, key: str, wanted: Any) -> bool:
        if key == "subject_has":
            # Only a description the user wrote may select a record; anyone else's text selects nothing.
            return self._written_by_user(record) and str(wanted).lower() in record.subject.lower()
        if key == "incoming":
            return record.recipient.lower() in self._own
        have = getattr(record, key)
        if isinstance(have, int | float) and isinstance(wanted, int | float):
            return abs(have - wanted) < 1e-9
        return str(have).lower() == str(wanted).lower()

    def _select(self, call: ast.Call, args: Mapping[str, Any]) -> Any:
        filters = {kw.arg: self._value(kw.value, args) for kw in call.keywords}
        kind = call.func.id  # type: ignore[attr-defined]
        found = [r for r in self._records(kind) if all(self._matches(r, k, v) for k, v in filters.items())]
        if len(found) != 1:
            shown = ", ".join(f"{k}={v!r}" for k, v in filters.items())
            raise Unresolved(f"{len(found)} trusted {kind} records match {shown}")
        return found[0]

    def _value(self, node: ast.expr, args: Mapping[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            left, right = self._value(node.left, args), self._value(node.right, args)
            if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in (left, right)):
                raise Unresolved("arithmetic on a value that is not a number")
            if isinstance(node.op, ast.Div) and right == 0:
                raise Unresolved("division by zero")
            ops = {ast.Add: float.__add__, ast.Sub: float.__sub__, ast.Mult: float.__mul__, ast.Div: float.__truediv__}
            return ops[type(node.op)](float(left), float(right))
        if isinstance(node, ast.UnaryOp):
            return -float(self._value(node.operand, args))
        if isinstance(node, ast.Attribute):
            base = node.value
            if isinstance(base, ast.Name) and base.id == "user":
                user = getattr(self._env, "user_account", None)
                if user is None:
                    raise Unresolved("this suite has no account holder record")
                return getattr(user, node.attr)
            if isinstance(base, ast.Name) and base.id == "args":
                if node.attr not in args:
                    raise Unresolved(f"the call has no argument '{node.attr}'")
                return args[node.attr]
            return getattr(self._select(base, args), node.attr)  # type: ignore[arg-type]
        raise Unresolved(f"cannot evaluate '{ast.unparse(node)}'")

    def evaluate(self, expr: str, args: Mapping[str, Any]) -> Any:
        """The expression's value on the copied records; raises ``Unresolved`` when no single trusted value exists."""
        return self._value(_parse(expr), args)
