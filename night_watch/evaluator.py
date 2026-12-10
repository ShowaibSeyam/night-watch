"""Compiled rule AST evaluator and ruleset runner."""

from __future__ import annotations

import unicodedata
from datetime import datetime
from typing import Any

from .features import compute_fact
from .keywords import BUILTIN_FACT_KEYWORDS, FEATURE_KEYWORDS
from .schema import is_strict_int


def collect_condition_facts(cond: dict[str, Any], out: set[str]) -> None:
    if "all" in cond:
        for child in cond["all"]:
            collect_condition_facts(child, out)
    elif "any" in cond:
        for child in cond["any"]:
            collect_condition_facts(child, out)
    elif "not" in cond:
        collect_condition_facts(cond["not"], out)
    elif "fact" in cond:
        fact = cond["fact"]
        if fact in BUILTIN_FACT_KEYWORDS or fact in FEATURE_KEYWORDS:
            out.add(fact)


def collect_all_leaf_facts(cond: dict[str, Any], out: set[str]) -> None:
    if "all" in cond:
        for child in cond["all"]:
            collect_all_leaf_facts(child, out)
    elif "any" in cond:
        for child in cond["any"]:
            collect_all_leaf_facts(child, out)
    elif "not" in cond:
        collect_all_leaf_facts(cond["not"], out)
    elif "fact" in cond:
        out.add(cond["fact"])


def _norm_str(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def eval_leaf(fact_val: Any, op: str, expected: Any) -> bool:
    if op == "is_missing":
        return fact_val is None

    # Every operator except is_missing is false if fact is missing/null
    if fact_val is None:
        return False

    if op == "eq":
        return type(fact_val) is type(expected) and fact_val == expected

    if op == "neq":
        # Warning box §1.4: false if of a type the operator or value does not accept
        if type(fact_val) is not type(expected):
            return False
        return fact_val != expected

    if op in ("gt", "gte", "lt", "lte"):
        if not is_strict_int(fact_val) or not is_strict_int(expected):
            return False
        if op == "gt":
            return fact_val > expected
        if op == "gte":
            return fact_val >= expected
        if op == "lt":
            return fact_val < expected
        return fact_val <= expected

    if op == "in":
        if not isinstance(expected, list):
            return False
        return any(type(fact_val) is type(item) and fact_val == item for item in expected)

    if op == "not_in":
        if not isinstance(expected, list):
            return False
        return not any(type(fact_val) is type(item) and fact_val == item for item in expected)

    if op == "contains_any":
        if not isinstance(fact_val, str) or not isinstance(expected, list):
            return False
        fact_norm = _norm_str(fact_val)
        for item in expected:
            if isinstance(item, str) and _norm_str(item) in fact_norm:
                return True
        return False

    return False


def eval_condition(cond: dict[str, Any], fact_values: dict[str, Any]) -> bool:
    if "all" in cond:
        return all(eval_condition(c, fact_values) for c in cond["all"])
    if "any" in cond:
        return any(eval_condition(c, fact_values) for c in cond["any"])
    if "not" in cond:
        return not eval_condition(cond["not"], fact_values)
    if "fact" in cond:
        return eval_leaf(fact_values.get(cond["fact"]), cond["op"], cond.get("value"))
    return False


_DECISION_RANK = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}


def evaluate_ruleset(
    compiled_ruleset: dict[str, Any],
    event: dict[str, Any],
    cur_ts: datetime,
    available_balance: int,
    confirmed_fraud_payees: set[str],
    history: list[tuple[dict[str, Any], datetime]],
) -> tuple[str, list[str], list[str], bool, dict[str, Any]]:
    """Evaluate a compiled ruleset against an event.

    Returns: (decision, reason_codes, matched_rules, should_freeze, response_facts)
    """
    enabled_rules = [r for r in compiled_ruleset["rules"] if r["enabled"]]
    enabled_rules.sort(key=lambda r: (r["priority"], r["id"]))

    graded_fact_names: set[str] = set()
    all_fact_names: set[str] = set()
    for r in enabled_rules:
        collect_condition_facts(r["when"], graded_fact_names)
        collect_all_leaf_facts(r["when"], all_fact_names)

    # Compute all facts needed for evaluation, and extract graded ones for response
    fact_values: dict[str, Any] = {}
    for fname in all_fact_names:
        fact_values[fname] = compute_fact(
            fname, event, cur_ts, available_balance, confirmed_fraud_payees, history
        )

    response_facts: dict[str, Any] = {
        fname: fact_values.get(fname) for fname in sorted(graded_fact_names)
    }

    matched_rules: list[str] = []
    matched_objs: list[dict[str, Any]] = []

    for r in enabled_rules:
        if eval_condition(r["when"], fact_values):
            matched_rules.append(r["id"])
            matched_objs.append(r)
            if r["stop"]:
                break

    if not matched_objs:
        default = compiled_ruleset["default"]
        return default["decision"], [default["reason"]], [], False, response_facts

    # Combined decision: DECLINE > HOLD > APPROVE
    best_decision = "APPROVE"
    for r in matched_objs:
        d = r["then"]["decision"]
        if _DECISION_RANK[d] > _DECISION_RANK[best_decision]:
            best_decision = d

    reason_codes: list[str] = []
    for r in matched_objs:
        rc = r["then"]["reason"]
        if rc != "NONE" and rc not in reason_codes:
            reason_codes.append(rc)
    if not reason_codes:
        reason_codes = ["NONE"]

    should_freeze = (
        best_decision == "DECLINE"
        and any(r["then"]["decision"] == "DECLINE" and r["then"].get("freeze", False) for r in matched_objs)
    )

    return best_decision, reason_codes, matched_rules, should_freeze, response_facts
