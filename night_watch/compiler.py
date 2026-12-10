"""Natural English rule compiler for Night Watch Rule Language."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from .keywords import (
    AGE_BANDS,
    ALL_TABLE_FACTS,
    DECISIONS,
    ENTRY_MODES,
    FACT_TYPES,
    FRAUD_REASONS,
    RAILS,
    SEGMENTS,
    VERDICTS,
)


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled into the rule AST."""


# ---------------------------------------------------------------------------
# Quoted string protection
# ---------------------------------------------------------------------------

def _extract_quotes(text: str) -> tuple[str, list[str]]:
    """Replace double-quoted strings with __Q{i}__ placeholders."""
    quotes: list[str] = []
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            j = i + 1
            buf: list[str] = []
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                elif text[j] == '"':
                    break
                else:
                    buf.append(text[j])
                    j += 1
            if j >= n:
                # Unclosed quote fallback
                out.append(text[i])
                i += 1
            else:
                idx = len(quotes)
                quotes.append("".join(buf))
                out.append(f"__Q{idx}__")
                i = j + 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out), quotes


def _restore_quotes(s: str, quotes: list[str]) -> str:
    return re.sub(r"__Q(\d+)__", lambda m: f'"{quotes[int(m.group(1))]}"', s)


# ---------------------------------------------------------------------------
# Outcome & Stop extraction
# ---------------------------------------------------------------------------

_REASON_PHRASES = [
    ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
    ("dormant reactivation", "DORMANT_REACTIVATION"),
    ("account takeover", "ACCOUNT_TAKEOVER"),
    ("mule activity", "MULE_ACTIVITY"),
    ("card testing", "CARD_TESTING"),
    ("no fraud reason", "NONE"),
]


def _extract_outcome_and_stop(masked_text: str) -> tuple[dict[str, Any], bool, str]:
    """Extract (then_obj, stop_bool, condition_text) from a masked rule text."""
    low = masked_text.lower()

    # Stop flag
    stop: bool | None = None
    if re.search(
        r"\b(?:don't|do not)\s+check\s+(?:any\s+)?(?:further|more|other|remaining|the\s+rest)\b",
        low,
    ):
        stop = True
    elif re.search(r"\bkeep\s+checking\b", low):
        stop = False
    if stop is None:
        raise CompilationError("Cannot determine stop flag")

    # Decision
    decision: str | None = None
    if re.search(r"\bdecline\b", low):
        decision = "DECLINE"
    elif re.search(r"\bhold\b", low):
        decision = "HOLD"
    elif re.search(r"\bapprove\b", low):
        decision = "APPROVE"
    if decision is None:
        raise CompilationError("Cannot determine decision")

    # Reason
    reason: str | None = None
    for phrase, code in _REASON_PHRASES:
        if phrase in low:
            reason = code
            break
    if reason is None:
        raise CompilationError("Cannot determine reason")

    # Freeze
    freeze = bool(re.search(r"\bfreeze\s+the\s+account\b", low))

    then_obj: dict[str, Any] = {"decision": decision, "reason": reason}
    if freeze:
        then_obj["freeze"] = True

    # Now isolate the condition text by stripping outcome and stop parts
    cond_text = _isolate_condition_text(masked_text)
    return then_obj, stop, cond_text


def _is_outcome_or_stop_sentence(s: str) -> bool:
    low = s.strip().lower()
    if not low:
        return True
    has_outcome = bool(re.search(r"\b(?:approve|hold|decline)\b", low))
    has_stop = bool(
        re.search(
            r"\b(?:(?:don't|do not)\s+check|keep\s+checking)\b",
            low,
        )
    )
    # If it contains when/if followed by a long condition, it's mixed, not pure outcome/stop
    if re.search(r"\b(?:when|if)\s+(?!that\s+matches|it\s+matches|those\s+hold|all\s+of\s+those|this\s+matches)", low):
        # Check if it starts with outcome and has when/if introducing condition
        if re.match(r"^(?:then\s+)?(?:approve|hold|decline)\b", low):
            return False
    return has_outcome or has_stop


def _isolate_condition_text(masked_text: str) -> str:
    # Split into sentences on '.' outside quotes (quotes are already __Q{i}__)
    raw_sentences = [s.strip() for s in re.split(r"\.(?:\s+|$)", masked_text.strip()) if s.strip()]
    kept: list[str] = []

    for sent in raw_sentences:
        low = sent.lower()

        # Pure stop sentence like "Once that matches, don't check any further rules"
        if re.search(r"\b(?:(?:don't|do not)\s+check|keep\s+checking)\b", low) and not re.search(
            r"\b(?:approve|hold|decline)\b", low
        ):
            # Unless it somehow starts with "If <cond>, don't check..." (never happens per §1.7)
            if re.match(r"^(?:once|if\s+it|if\s+that|when\s+that|when\s+it|and\s+)?", low):
                continue

        # Outcome first: "Decline it as ... when <COND>" or "Hold it ... if <COND>"
        m_out_first = re.match(
            r"^(?:then\s+)?(?:approve|hold|decline)\b.*?\b(?:when|if)\s+(.+)$",
            sent,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if m_out_first:
            cond_part = m_out_first.group(1).strip()
            # Strip trailing stop clause if attached to same sentence
            cond_part = re.sub(
                r",?\s*(?:and\s+)?(?:(?:don't|do not)\s+check\s+(?:any\s+)?(?:further|more|other|remaining|the\s+rest).*|keep\s+checking.*)$",
                "",
                cond_part,
                flags=re.IGNORECASE,
            ).strip()
            kept.append(cond_part)
            continue

        # Pure outcome sentence (e.g. "Then decline it as ..., and keep checking the rest.")
        if re.match(
            r"^(?:then\s+|when\s+(?:that|this|those|it)\s+(?:matches|holds|happens)[,\s]+|once\s+(?:that|it)\s+matches[,\s]+)?(?:approve|hold|decline)\b",
            low,
        ):
            continue

        # Condition first, outcome at end: "If <COND>, then decline it..." or "<COND>, hold it..."
        # Find the outcome trigger: ", then approve/hold/decline" or ", approve/hold/decline"
        m_cond_first = re.search(
            r",?\s*(?:then\s+)?\b(?:approve|hold|decline)\s+it\b.*$",
            sent,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if m_cond_first:
            cond_part = sent[: m_cond_first.start()].strip().rstrip(",").strip()
            cond_part = re.sub(r"^(?:if|when)\s+", "", cond_part, flags=re.IGNORECASE).strip()
            kept.append(cond_part)
            continue

        # Fallback: strip trailing stop if any, strip leading If/When
        cleaned = re.sub(r"^(?:if|when)\s+", "", sent, flags=re.IGNORECASE).strip()
        kept.append(cleaned)

    result = " ".join(kept).strip()
    if not result:
        raise CompilationError("Empty condition after stripping outcome")
    return result


# ---------------------------------------------------------------------------
# Condition AST parser
# ---------------------------------------------------------------------------

def _mask_non_logical_spans(s: str) -> tuple[str, dict[str, str]]:
    """Mask parenthesized descriptions and non-logical 'or'/'and' phrases for splitting."""
    tokens: dict[str, str] = {}
    counter = 0

    def _stash(val: str) -> str:
        nonlocal counter
        key = f"__SPAN{counter}__"
        counter += 1
        tokens[key] = val
        return key

    # 1. Parenthesized blocks (...)
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "(":
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                j += 1
            out.append(_stash(s[i:j]))
            i = j
        else:
            out.append(s[i])
            i += 1
    masked = "".join(out)

    # 2. Value lists after "is one of", "is none of", "contains any of" (keep whole tail or list intact)
    # Specifically mask ", ignoring case:" and known noun phrases with "or"/"and"
    noun_patterns = [
        r"\bor\s+more\b",
        r"\bor\s+less\b",
        r"\bor\s+older\b",
        r"\bor\s+fewer\b",
        r"\bmissing\s+or\s+null\b",
        r"\bnull\s+or\s+missing\b",
        r"\babsent\s+or\s+null\b",
        r"\bcity\s+or\s+district\b",
        r"\btransfers?\s+or\s+mfs\s+cash-?outs?\b",
        r"\bmfs\s+cash-?outs?\s+or\s+transfers?\b",
        r"\btransfers?\s+or\s+logins?\b",
        r"\blogins?\s+or\s+transfers?\b",
        r"\bonline\s+or\s+(?:at\s+a\s+)?point\s+of\s+sale\b",
        r"\bbank\s+or\s+another\b",
        r"\btransfers?,\s*mfs\s+cash-?outs?,\s*card\s+payments?\s+or\s+bill\s+payments?\b",
        r"\ba\s+transfer,\s*mfs\s+cash-?out,\s*card\s+payment\s+or\s+bill\s+payment\b",
        r",\s*ignoring\s+case\b",
        r"\bwhich\s+is\s+(?:never\s+true|always\s+true)\b",
    ]
    for pat in noun_patterns:
        masked = re.sub(pat, lambda m: _stash(m.group(0)), masked, flags=re.IGNORECASE)

    # 3. Mask value lists like: is one of these: __Q0__, __Q1__  (or is none of these: ...)
    # A value list stops before a logical connector followed by a new clause or end of string
    # Actually, elements of a value list are __Q\d+__, numbers, true/false/null, or single enum words separated by ", " or " or "
    def _mask_list_tail(m: re.Match[str]) -> str:
        prefix = m.group(1)
        rest = m.group(2)
        # Value list items are short quoted/enum/number tokens separated by "," (not ", and " / ", or " followed by clause)
        # Let's consume items matching (?:__Q\d+__|-?\d+|true|false|null|[A-Za-z0-9_+-]+) separated by ", "
        item_pat = r"(?:__Q\d+__|-?\d+|true|false|null|[A-Z][A-Z0-9_+-]*)"
        list_m = re.match(
            rf"^({item_pat}(?:\s*,\s*{item_pat})*)(.*)$",
            rest,
        )
        if list_m:
            return prefix + _stash(list_m.group(1)) + list_m.group(2)
        return m.group(0)

    masked = re.sub(
        r"(\b(?:is\s+(?:one|none|not\s+one)\s+of(?:\s+these|\s+the\s+following)?|contains\s+any\s+of(?:\s+these|\s+the\s+following)?(?:\s*__SPAN\d+__)?)\s*:?\s*)(.+)",
        _mask_list_tail,
        masked,
        flags=re.IGNORECASE,
    )

    return masked, tokens


def _unmask(s: str, tokens: dict[str, str]) -> str:
    changed = True
    while changed:
        changed = False
        for k, v in tokens.items():
            if k in s:
                s = s.replace(k, v)
                changed = True
    return s


def _strip_and_filler(s: str) -> str:
    return re.sub(
        r"^(?:on\s+top\s+of\s+(?:both\s+of\s+those|all\s+of\s+that|that)|in\s+addition(?:\s+to\s+that)?|also|besides)\s*,?\s*",
        "",
        s.strip(),
        flags=re.IGNORECASE,
    ).strip()


def _split_top_level_connectors(masked: str, sep_kind: str) -> list[str]:
    """Split masked condition string by top-level 'and' or 'or' (respecting both/either/colon-groups)."""
    parts: list[str] = []
    n = len(masked)
    i = 0
    last = 0
    depth = 0
    # Track group stack: 'both', 'either', 'colon'
    stack: list[str] = []

    def _word_at(pos: int, word: str) -> bool:
        end = pos + len(word)
        if end > n:
            return False
        if masked[pos:end].lower() != word:
            return False
        if pos > 0 and (masked[pos - 1].isalnum() or masked[pos - 1] == "_"):
            return False
        if end < n and (masked[end].isalnum() or masked[end] == "_"):
            return False
        return True

    while i < n:
        ch = masked[i]
        # Skip placeholders
        if masked.startswith("__", i):
            end_ph = masked.find("__", i + 2)
            if end_ph != -1:
                i = end_ph + 2
                continue

        if _word_at(i, "both"):
            # Make sure it's not "both ends" or "both of those"
            after = masked[i + 4 :].lstrip().lower()
            if not after.startswith("ends") and not after.startswith("of "):
                stack.append("both")
                depth += 1
            i += 4
            continue

        if _word_at(i, "either"):
            stack.append("either")
            depth += 1
            i += 6
            continue

        # Check colon-group opener: e.g. "all of these:", "any one of these:", "three things:"
        if ch == ":":
            # Check prefix before ':' for group marker
            prefix = masked[last:i].lower()
            if re.search(
                r"\b(?:all\s+of\s+these|all\s+of\s+the\s+following|any\s+(?:one\s+)?of\s+these|any\s+(?:one\s+)?of\s+the\s+following|at\s+least\s+one\s+of\s+these|(?:two|three|four|five|six|seven|eight|9|\d+)\s+things(?:\s+come\s+together|\s+hold|\s+are\s+true)?)\s*(?:conditions)?$",
                prefix.strip(),
            ):
                stack.append("colon")
                depth += 1
            i += 1
            continue

        if depth > 0 and stack:
            top = stack[-1]
            if top == "both" and _word_at(i, "and"):
                # Consumes the paired 'and' of 'both ... and ...'
                stack.pop()
                depth -= 1
                i += 3
                continue
            if top == "either" and _word_at(i, "or"):
                stack.pop()
                depth -= 1
                i += 2
                continue

        if depth == 0:
            # Check for separator at depth 0
            m_sep = None
            if sep_kind == "and":
                m_sep = re.match(r"^(?:,\s*)?\band\b\s+", masked[i:], flags=re.IGNORECASE)
            elif sep_kind == "or":
                m_sep = re.match(r"^(?:,\s*)?\bor\b\s+", masked[i:], flags=re.IGNORECASE)
            elif sep_kind == "comma_list":
                m_sep = re.match(r"^(?:,\s*(?:and\b|or\b)?\s*|;\s*(?:and\b|or\b)?\s*)", masked[i:], flags=re.IGNORECASE)
            if m_sep and m_sep.group(0).strip():
                part = masked[last:i].strip().rstrip(",").strip()
                if part:
                    parts.append(part)
                i += m_sep.end()
                last = i
                continue

        i += 1

    tail = masked[last:].strip().rstrip(",").strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_condition(cond_str: str, quotes: list[str]) -> dict[str, Any]:
    s = cond_str.strip().rstrip(".").strip()
    low = s.lower()

    # Empty groups (§1.7)
    if re.search(r"\bempty\s+list\s+of\s+conditions\b", low):
        if re.search(r"\b(?:all|every)\b", low):
            return {"all": []}
        if re.search(r"\b(?:any|one)\b", low):
            return {"any": []}

    masked, tokens = _mask_non_logical_spans(s)

    # 1. Try splitting by top-level 'and'
    and_parts = _split_top_level_connectors(masked, "and")
    if len(and_parts) > 1:
        children = [_parse_condition(_strip_and_filler(_unmask(p, tokens)), quotes) for p in and_parts]
        return {"all": children}

    # 2. Try splitting by top-level 'or'
    or_parts = _split_top_level_connectors(masked, "or")
    if len(or_parts) > 1:
        children = [_parse_condition(_unmask(p, tokens), quotes) for p in or_parts]
        return {"any": children}

    # 3. Check 'not' prefix: "it is not the case that ..."
    m_not = re.match(r"^it\s+is\s+not\s+the\s+case\s+that\s+(.+)$", s, flags=re.IGNORECASE | re.DOTALL)
    if m_not:
        return {"not": _parse_condition(m_not.group(1), quotes)}

    # 4. Check "both X and Y"
    if re.match(r"^both\s+", low) and not re.match(r"^both\s+(?:of|ends)\b", low):
        inner = s[4:].strip()
        m_inner, t_inner = _mask_non_logical_spans(inner)
        parts = _split_top_level_connectors(m_inner, "and")
        if len(parts) >= 2:
            return {"all": [_parse_condition(_strip_and_filler(_unmask(p, t_inner)), quotes) for p in parts]}

    # 5. Check "either X or Y"
    if re.match(r"^either\s+", low):
        inner = s[6:].strip()
        m_inner, t_inner = _mask_non_logical_spans(inner)
        parts = _split_top_level_connectors(m_inner, "or")
        if len(parts) >= 2:
            return {"any": [_parse_condition(_unmask(p, t_inner), quotes) for p in parts]}

    # 6. Check colon list: "all of these: ...", "any one of these: ...", "three things come together: ..."
    m_all_colon = re.match(
        r"^(?:all\s+of\s+(?:these|the\s+following)(?:\s+conditions)?|(?:two|three|four|five|six|seven|eight|\d+)\s+things(?:\s+come\s+together|\s+hold|\s+are\s+true)?)\s*:\s*(.+)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_all_colon:
        body = m_all_colon.group(1).strip()
        m_body, t_body = _mask_non_logical_spans(body)
        parts = _split_top_level_connectors(m_body, "comma_list")
        return {"all": [_parse_condition(_strip_and_filler(_unmask(p, t_body)), quotes) for p in parts]}

    m_any_colon = re.match(
        r"^(?:any\s+(?:one\s+)?of\s+(?:these|the\s+following)(?:\s+conditions)?|at\s+least\s+one\s+of\s+(?:these|the\s+following)(?:\s+conditions)?)\s*:\s*(.+)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_any_colon:
        body = m_any_colon.group(1).strip()
        m_body, t_body = _mask_non_logical_spans(body)
        parts = _split_top_level_connectors(m_body, "comma_list")
        return {"any": [_parse_condition(_unmask(p, t_body), quotes) for p in parts]}

    # 7. Single leaf
    return _parse_leaf(s, quotes)


# ---------------------------------------------------------------------------
# Feature signature table (all 49 f.* features from §2)
# ---------------------------------------------------------------------------

# Tuple: (metric, ev_types, key, filter_tag, window_mins, inclusive) -> keyword
# metric: 'count', 'distinct', 'sum', 'max', 'last', 'mins_since'
_FEATURE_SIGNATURES: dict[tuple[str, str, str, str, int | None, bool], str] = {
    ("distinct", "MFS_CASHOUT", "account_id", "agent_id", 90, True): "f.agents_90m",
    ("count", "BILL_PAY", "account_id", "", 20, False): "f.bills_20m",
    ("count", "CARD_TXN", "card_id", "", 30, False): "f.card_30m",
    ("count", "CARD_TXN", "card_id", "", 5, False): "f.card_cnt_5m",
    ("count", "CARD_TXN", "card_id", "", 10, False): "f.card_count_10m",
    ("max", "CARD_TXN", "card_id", "", 120, True): "f.card_max_120m",
    ("max", "CARD_TXN", "card_id", "", 30, False): "f.card_max_30m",
    ("count", "CARD_TXN", "card_id", "", 15, False): "f.card_txn_15m",
    ("count", "MFS_CASHOUT", "customer.id", "", 60, False): "f.cash_count_60m",
    ("max", "MFS_CASHOUT", "account_id", "", 45, False): "f.cash_max_45m",
    ("count", "MFS_CASHOUT", "account_id", "", 10, False): "f.cashouts_10m",
    ("distinct", "TRANSFER", "counterparty.account_id", "account_id", 30, True): "f.cp_senders_30m",
    ("sum", "TRANSFER|LOGIN", "customer.id", "", 60, False): "f.cust_amt_60m",
    ("count", "TRANSFER|MFS_CASHOUT", "device_id", "big_10000", 60, False): "f.dev_big_60m",
    ("count", "LOGIN", "device_id", "fail", 30, False): "f.dev_fail_30m",
    ("distinct", "TRANSFER|LOGIN", "device_id", "customer.id", 60, False): "f.dev_people_60m",
    ("distinct", "LOGIN", "customer.id", "device_id", 60, False): "f.devices_60m",
    ("count", "LOGIN", "customer.id", "fail", 25, False): "f.failed_25m",
    ("count", "LOGIN", "customer.id", "fail", 20, False): "f.failed_logins_20m",
    ("count", "LOGIN", "customer.id", "fail", 30, False): "f.failed_logins_30m",
    ("count", "LOGIN", "customer.id", "fail", 45, False): "f.failed_logins_45m",
    ("count", "LOGIN", "customer.id", "fail", 60, False): "f.failed_logins_60m",
    ("last", "TRANSFER", "account_id", "memo", None, False): "f.last_memo",
    ("last", "TRANSFER|MFS_CASHOUT", "account_id", "memo", None, False): "f.last_out_memo",
    ("last", "PASSWORD_RESET", "customer.id", "method", None, False): "f.last_reset_method",
    ("mins_since", "DEVICE_CHANGE", "customer.id", "", None, False): "f.mins_since_device_change",
    ("mins_since", "LOGIN", "customer.id", "fail", None, False): "f.mins_since_fail",
    ("mins_since", "LOGIN", "customer.id", "success", None, False): "f.mins_since_login",
    ("mins_since", "OUT4", "account_id", "", None, False): "f.mins_since_out",
    ("mins_since", "PASSWORD_RESET", "customer.id", "", None, False): "f.mins_since_reset",
    ("mins_since", "SIM_SWAP", "customer.id", "", None, False): "f.mins_since_sim_swap",
    ("last", "DEVICE_CHANGE", "customer.id", "new_device_id", None, False): "f.new_device",
    ("count", "OUT4", "account_id", "", 60, False): "f.out_cnt_60m",
    ("count", "OUT4", "account_id", "", 10, False): "f.out_count_10m",
    ("count", "OUT4", "account_id", "", 15, False): "f.out_count_15m",
    ("count", "OUT4", "account_id", "", 20, False): "f.out_count_20m",
    ("count", "OUT4", "account_id", "", 25, False): "f.out_count_25m",
    ("count", "OUT4", "account_id", "", 30, False): "f.out_count_30m",
    ("sum", "TRANSFER", "account_id", "new_cp", 90, False): "f.out_new_sum_90m",
    ("sum", "OUT4", "account_id", "", 30, True): "f.out_sum_30m_inc",
    ("sum", "OUT4", "account_id", "", 15, False): "f.out_sum_15m",
    ("sum", "OUT4", "account_id", "", 30, False): "f.out_sum_30m",
    ("sum", "OUT4", "account_id", "", 60, False): "f.out_sum_60m",
    ("sum", "OUT4", "account_id", "", 90, False): "f.out_sum_90m",
    ("distinct", "TRANSFER", "counterparty.account_id", "account_id", 60, False): "f.payers_60m",
    ("distinct", "TRANSFER", "counterparty.account_id", "account_id", 15, True): "f.senders_15m",
    ("distinct", "TRANSFER", "counterparty.account_id", "account_id", 60, True): "f.senders_to_cp_60m",
    ("count", "CARD_TXN", "card_id", "small_100", 10, False): "f.small_card_10m",
    ("max", "TRANSFER", "account_id", "", 60, False): "f.tr_max_60m",
}


def _parse_typed_value(raw: str, quotes: list[str], fact_hint: str | None = None) -> Any:
    s = raw.strip().rstrip(",").strip()
    low = s.lower()

    # Explicit type override per §1.7: "the number 1", "the string __Q0__"
    m_num = re.match(r"^(?:the\s+)?(?:number|integer)\s+(-?\d+)$", low)
    if m_num:
        return int(m_num.group(1))
    m_str = re.match(r"^(?:the\s+)?string\s+(__Q\d+__)$", s, flags=re.IGNORECASE)
    if m_str:
        idx = int(m_str.group(1)[3:-2])
        return quotes[idx]
    m_bool = re.match(r"^(?:the\s+)?boolean\s+(true|false)$", low)
    if m_bool:
        return m_bool.group(1) == "true"

    # Quoted string placeholder
    m_q = re.fullmatch(r"__Q(\d+)__", s)
    if m_q:
        return quotes[int(m_q.group(1))]

    # Booleans & null
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null":
        return None

    # Integer (with optional units like Taka, minutes, days)
    m_int = re.fullmatch(r"(-?\d+)(?:\s*(?:taka|minutes?|mins?|days?|times?|%|percent))?", low)
    if m_int:
        return int(m_int.group(1))

    # Published enum plain words
    enum_val = _match_enum_plain_word(low, fact_hint)
    if enum_val is not None:
        return enum_val

    return s


def _match_enum_plain_word(low: str, fact_hint: str | None) -> str | None:
    low = re.sub(r"^(?:a|an|the)\s+", "", low.strip())
    # Exact uppercase matches
    up = low.upper().replace(" ", "_").replace("-", "_")
    if fact_hint == "event.rail" or up in RAILS:
        if up in RAILS:
            return up
        if "internal" in low:
            return "INTERNAL"
    if fact_hint == "event.customer.segment" or up in SEGMENTS:
        for seg in SEGMENTS:
            if seg.lower().replace("_", " ") in low or seg.lower() == low:
                return seg
        if "elderly" in low:
            return "ELDERLY"
        if "student" in low:
            return "STUDENT"
        if "salaried" in low:
            return "SALARIED"
        if "business" in low:
            return "BUSINESS"
        if "expat" in low:
            return "EXPAT_FAMILY"
        if "general" in low:
            return "GENERAL"
    if fact_hint == "event.customer.age_band" or low in AGE_BANDS:
        for ab in AGE_BANDS:
            if ab in low:
                return ab
        if re.search(r"60\s*(?:or\s+more|or\s+older|\+)", low):
            return "60+"
        if re.search(r"46\s*(?:to|-)\s*59", low):
            return "46-59"
        if re.search(r"36\s*(?:to|-)\s*45", low):
            return "36-45"
        if re.search(r"26\s*(?:to|-)\s*35", low):
            return "26-35"
        if re.search(r"18\s*(?:to|-)\s*25", low):
            return "18-25"
    if fact_hint == "event.entry_mode" or up in ENTRY_MODES:
        if "online" in low:
            return "ONLINE"
        if "pos" in low or "point of sale" in low:
            return "POS"
    if fact_hint == "event.verdict" or up in VERDICTS:
        if "fraud" in low:
            return "FRAUD"
        if "legit" in low:
            return "LEGIT"
    if fact_hint == "event.type" or fact_hint is None:
        ev_map = [
            ("mfs cash-out", "MFS_CASHOUT"),
            ("mfs cash out", "MFS_CASHOUT"),
            ("mfs cashout", "MFS_CASHOUT"),
            ("card payment", "CARD_TXN"),
            ("card transaction", "CARD_TXN"),
            ("bill payment", "BILL_PAY"),
            ("salary credit", "SALARY_CREDIT"),
            ("incoming remittance", "REMITTANCE_IN"),
            ("remittance", "REMITTANCE_IN"),
            ("device change", "DEVICE_CHANGE"),
            ("sim swap", "SIM_SWAP"),
            ("password reset", "PASSWORD_RESET"),
            ("beneficiary add", "BENEFICIARY_ADD"),
            ("analyst verdict", "ANALYST_VERDICT"),
            ("login", "LOGIN"),
            ("transfer", "TRANSFER"),
        ]
        for phrase, code in ev_map:
            if phrase in low:
                return code
    return None


def _parse_value_list(raw: str, quotes: list[str], fact_hint: str | None = None) -> list[Any]:
    s = raw.strip()
    s = re.sub(r",?\s*which\s+is\s+(?:never|always)\s+true$", "", s, flags=re.IGNORECASE).strip()
    if re.search(r"\bempty\s+list\b", s, flags=re.IGNORECASE):
        return []
    # Split on comma or 'or'/'and' if not inside __Q__
    parts = [p.strip() for p in re.split(r"\s*,\s*(?:or\s+|and\s+)?", s) if p.strip()]
    return [_parse_typed_value(p, quotes, fact_hint) for p in parts]


def _infer_feature_keyword(leaf: str, quotes: list[str]) -> str | None:
    """Match a leaf clause to one of the 49 f.* features if it describes a history feature."""
    low = leaf.lower()

    # Check if this clause is describing a history/window/latest/mins_since feature
    is_mins_since = bool(
        re.search(
            r"\b(?:minutes?\s+(?:ago|since|had\s+passed|passed)|was\s+swapped|was\s+reset|was\s+changed)\b",
            low,
        )
    )
    # Distinguish counterparty.mins_since_beneficiary_add (built-in) from f.mins_since_*
    if "beneficiary" in low and ("added" in low or "add" in low):
        return None

    # Extract window_mins
    window_mins: int | None = None
    m_win = re.search(
        r"\b(?:in\s+the\s+(?:last\s+|past\s+)?|within\s+(?:the\s+(?:last\s+|past\s+)?)?)(\d+)\s+minutes?\b",
        low,
    )
    if m_win:
        window_mins = int(m_win.group(1))

    # Inclusive?
    inclusive = bool(
        re.search(
            r"\b(?:including\s+(?:this|the\s+current)|current\s+event\s+also\s+counts|this\s+event\s+also\s+counts|also\s+counts\s+if\s+it\s+qualifies|counting\s+this)\b",
            low,
        )
    )

    # Filter tags (must check before stripping/identifying event types)
    filter_tag = ""
    if re.search(r"\b(?:failed|unsuccessful|success\s+(?:equals|is)\s+false|did\s+not\s+work)\b", low):
        filter_tag = "fail"
    elif re.search(r"\b(?:succeeded|successful|worked|success\s+(?:equals|is)\s+true)\b", low):
        filter_tag = "success"
    elif re.search(r"\bwhose\b[^.]*?\b(?:event\.)?amount\s+(?:is\s+)?(?:at\s+least\s+10000|10000\s+or\s+more)\b", low):
        filter_tag = "big_10000"
    elif re.search(r"\bwhose\b[^.]*?\b(?:event\.)?amount\s+(?:is\s+)?(?:100\s*(?:taka\s*)?or\s+less|at\s+most\s+100|no\s+more\s+than\s+100)\b|\bsmall\s+card\b", low):
        filter_tag = "small_100"
    elif re.search(r"\b(?:never\s+paid\s+before|new\s+payee|first_seen\s+is\s+missing)\b", low):
        filter_tag = "new_cp"

    # Event types
    has_out4 = bool(
        re.search(r"\boutgoing\s+payments?\b", low)
        or (
            "transfer" in low
            and ("cash-out" in low or "cash out" in low or "cashout" in low)
            and "card payment" in low
            and "bill payment" in low
        )
    )
    has_tr = bool(re.search(r"\btransfers?\b", low))
    has_mfs = bool(re.search(r"\b(?:mfs\s+)?cash-?outs?\b", low))
    has_card = bool(re.search(r"\bcard\s+payments?\b|\bcard\s+transactions?\b|\bcard\b", low))
    has_bill = bool(re.search(r"\bbill\s+payments?\b|\bbills?\b", low))
    has_login = bool(re.search(r"\b(?:logins?|log\s+in|logged\s+in)\b", low))
    has_dev_chg = bool(re.search(r"\bdevice\s+changes?\b|\bchanged\s+(?:their\s+)?device\b", low))
    has_reset = bool(re.search(r"\bpassword\s+resets?\b|\breset\s+(?:their\s+)?password\b", low))
    has_sim = bool(re.search(r"\bsim\s+swaps?\b|\bsim\s+(?:card\s+)?(?:was\s+)?(?:swapped|replaced)\b", low))

    ev_types = ""
    if has_out4:
        ev_types = "OUT4"
    elif has_tr and has_mfs:
        ev_types = "TRANSFER|MFS_CASHOUT"
    elif has_tr and has_login:
        ev_types = "TRANSFER|LOGIN"
    elif has_tr:
        ev_types = "TRANSFER"
    elif has_mfs:
        ev_types = "MFS_CASHOUT"
    elif has_card:
        ev_types = "CARD_TXN"
    elif has_bill:
        ev_types = "BILL_PAY"
    elif has_login:
        ev_types = "LOGIN"
    elif has_dev_chg:
        ev_types = "DEVICE_CHANGE"
    elif has_reset:
        ev_types = "PASSWORD_RESET"
    elif has_sim:
        ev_types = "SIM_SWAP"

    if not ev_types:
        return None

    # Key
    key = ""
    if re.search(r"\b(?:same|this|the)\s+payee(?:'s)?\s+account\b|\bto\s+(?:this|the\s+same)\s+payee\b|\bsame\s+counterparty\b", low):
        key = "counterparty.account_id"
    elif re.search(r"\b(?:same|this|the)\s+card\b", low):
        key = "card_id"
    elif re.search(r"\b(?:same|this|the)\s+device\b|\bfrom\s+this\s+device\b|\bon\s+this\s+device\b", low):
        key = "device_id"
    elif re.search(r"\b(?:same|this|the)\s+account\b|\bfrom\s+(?:the\s+same|this)\s+account\b", low):
        key = "account_id"
    elif re.search(r"\b(?:same|this|the)\s+customer\b|\btheir\b|\bthey\b", low):
        key = "customer.id"

    # Default keys when implied by event type & wording
    if not key:
        if ev_types in ("OUT4", "BILL_PAY"):
            key = "account_id"
        elif ev_types == "CARD_TXN":
            key = "card_id"
        elif ev_types in ("LOGIN", "DEVICE_CHANGE", "PASSWORD_RESET", "SIM_SWAP"):
            key = "customer.id"
        elif ev_types == "TRANSFER":
            if re.search(r"\b(?:different|distinct)\s+(?:sender|account|payer)", low):
                key = "counterparty.account_id"
            else:
                key = "account_id"
        elif ev_types == "MFS_CASHOUT":
            key = "account_id"

    # Metric
    metric = ""
    if is_mins_since and window_mins is None:
        metric = "mins_since"
    elif re.search(r"\b(?:different|distinct)\b", low):
        metric = "distinct"
        if re.search(r"\b(?:agents?|agent_id)\b", low):
            filter_tag = "agent_id"
        elif re.search(r"\b(?:senders?|payers?|accounts?|account_id)\b", low):
            filter_tag = "account_id"
        elif re.search(r"\b(?:customers?|people|customer\.id)\b", low):
            filter_tag = "customer.id"
        elif re.search(r"\b(?:devices?|device_id)\b", low):
            filter_tag = "device_id"
    elif re.search(r"\b(?:largest|maximum|max|highest|biggest)\b", low):
        metric = "max"
    elif re.search(r"\b(?:sum\s+of|total\s+(?:amount|outgoing|transfer)?|spent\s+a\s+total)\b", low):
        metric = "sum"
    elif re.search(r"\b(?:latest|most\s+recent|last)\b", low) and window_mins is None:
        metric = "last"
        if "memo" in low:
            filter_tag = "memo"
        elif "method" in low or "how the password" in low:
            filter_tag = "method"
        elif "new device" in low or "device after" in low:
            filter_tag = "new_device_id"
    elif window_mins is not None:
        metric = "count"

    # Special case: f.cust_amt_60m ("sum of ... transfers or logins of same customer")
    if metric == "sum" and ev_types == "TRANSFER|LOGIN":
        key = "customer.id"

    # Special case: f.cash_count_60m ("MFS cash-outs of the same customer in 60 minutes")
    if metric == "count" and ev_types == "MFS_CASHOUT" and window_mins == 60:
        key = "customer.id"

    # Special case: f.dev_people_60m vs f.devices_60m
    if metric == "distinct" and ev_types == "TRANSFER|LOGIN":
        key = "device_id"
        filter_tag = "customer.id"

    sig = (metric, ev_types, key, filter_tag, window_mins, inclusive)
    if sig in _FEATURE_SIGNATURES:
        return _FEATURE_SIGNATURES[sig]

    # Try toggling inclusive only if exact unique match exists without ambiguity
    # Wait: f.out_sum_30m vs f.out_sum_30m_inc and f.payers_60m vs f.senders_to_cp_60m have both!
    # For all other features, there's only one inclusive setting in the table.
    alt_sig = (metric, ev_types, key, filter_tag, window_mins, not inclusive)
    if sig not in _FEATURE_SIGNATURES and alt_sig in _FEATURE_SIGNATURES:
        # Only use alt if it's NOT one of the two ambiguous pairs
        ambig = {("sum", "OUT4", "account_id", "", 30), ("distinct", "TRANSFER", "counterparty.account_id", "account_id", 60)}
        if (metric, ev_types, key, filter_tag, window_mins) not in ambig:
            return _FEATURE_SIGNATURES[alt_sig]

    # If it clearly describes a windowed/latest/mins_since feature NOT in the table (e.g. 12m window),
    # return unknown feature marker so it evaluates as missing per §1.6 item 5!
    if window_mins is not None or is_mins_since or metric in ("distinct", "sum", "max", "last"):
        return "__unknown__"

    return None


def _infer_non_feature_fact(leaf: str) -> str | None:
    """Infer built-in fact or event.* keyword from a leaf clause."""
    low = leaf.lower()

    # Built-in facts (§2 page 11)
    if re.search(r"\bbeneficiary\b", low) and re.search(r"\b(?:minutes?|ago|since|added)\b", low):
        return "counterparty.mins_since_beneficiary_add"
    if re.search(r"\bconfirmed\b.*\bfraud(?:ster)?\b|\bfraudster\b", low):
        return "counterparty.confirmed_fraud"
    if re.search(r"\bdays?\s+(?:ago|since)\b.*\bfirst\s+paid\b|\bfirst\s+paid\b.*\bdays?\s+ago\b", low):
        return "counterparty.first_seen_days"
    if re.search(r"\bnever\s+paid\s+before\b|\bwhether\s+the\s+payee\s+is\s+new\b|\bnew\s+payee\b|\bfirst_seen\s+is\s+null\b", low):
        return "counterparty.is_new"
    if re.search(r"\b(?:percent|percentage)\s+of\b.*\bmonthly\b|\bmonthly\s+outgoing\b.*\bpercent", low):
        return "txn.amount_pct_of_monthly_avg"
    if re.search(r"\b(?:whether\s+(?:the\s+)?(?:geo|location|city)\s+is\s+(?:the\s+customer's\s+)?home|made\s+(?:from|in)\s+(?:the\s+customer's\s+)?(?:home|usual)\s+(?:city|district|geo)|geo\s+is\s+home)\b", low):
        return "txn.geo_is_home"
    if re.search(r"\b(?:hour\s+in\s+dhaka|dhaka\s+hour|hour\s+a\s+clock\s+in\s+dhaka|hour\s+(?:of|when)\s+the\s+event)\b", low):
        return "txn.hour"
    if re.search(r"\b(?:available\s+balance|could\s+still\s+spend|account\s+balance)\b", low):
        return "account.balance"

    # Event fields (§2 page 10-11)
    if re.search(r"\baccount\s+age\b|\bdays?\s+since\s+(?:the\s+)?account\s+was\s+opened\b", low):
        return "event.customer.account_age_days"
    if re.search(r"\blast\s+active\b|\bdays?\s+since\s+(?:the\s+)?customer\s+was\s+last\s+active\b", low):
        return "event.customer.last_active_days"
    if re.search(r"\baverage\s+monthly\s+outgoing\b|\bavg_monthly_out\b", low):
        return "event.customer.avg_monthly_out"
    if re.search(r"\b(?:home\s+city|usual\s+city|home\s+geo|home\s+district)\b", low):
        return "event.customer.home_geo"
    if re.search(r"\bage\s+band\b|\baged\s+\d+", low):
        return "event.customer.age_band"
    if re.search(r"\b(?:customer(?:'s)?\s+)?segment\b|\b(?:elderly|student|salaried|business|expat\s+family|general)\s+customer", low):
        return "event.customer.segment"
    if re.search(r"\bcustomer(?:'s)?\s+id\b|\bthe\s+customer\s+(?:is|equals|in)\b", low):
        return "event.customer.id"
    if re.search(r"\bpayee(?:'s)?\s+bank\b|\bcounterparty(?:'s)?\s+bank\b", low):
        return "event.counterparty.bank"
    if re.search(r"\bpayee(?:'s)?\s+name\b|\bcounterparty(?:'s)?\s+name\b", low):
        return "event.counterparty.name"
    if re.search(r"\bpayee(?:'s)?\s+account\b|\bcounterparty(?:'s)?\s+account\b", low):
        return "event.counterparty.account_id"
    if re.search(r"\bdate\s+(?:this|the)\s+customer\s+first\s+paid\b|\bfirst_seen\b", low):
        return "event.counterparty.first_seen"
    if re.search(r"\bbeneficiary(?:'s)?\s+bank\b|\bsaved\s+payee(?:'s)?\s+bank\b", low):
        return "event.beneficiary.bank"
    if re.search(r"\bbeneficiary(?:'s)?\s+name\b|\bsaved\s+payee(?:'s)?\s+name\b", low):
        return "event.beneficiary.name"
    if re.search(r"\bbeneficiary(?:'s)?\s+account\b|\baccount\s+saved\s+as\s+a\s+payee\b", low):
        return "event.beneficiary.account_id"
    if re.search(r"\bmerchant(?:'s)?\s+category\b|\bwhat\s+the\s+merchant\s+sells\b", low):
        return "event.merchant.category"
    if re.search(r"\bmerchant(?:'s)?\s+country\b", low):
        return "event.merchant.country"
    if re.search(r"\bmerchant(?:'s)?\s+id\b|\bthe\s+merchant\b", low):
        return "event.merchant.id"
    if re.search(r"\bentry\s+mode\b|\bhow\s+the\s+card\s+was\s+used\b|\bcard\s+was\s+used\s+(?:online|at\s+a\s+point\s+of\s+sale)\b", low):
        return "event.entry_mode"
    if re.search(r"\bcard\s+used\b|\bcard\s+id\b", low):
        return "event.card_id"
    if re.search(r"\bmfs\s+agent\b|\bagent\s+(?:who\s+paid|id)\b", low):
        return "event.agent_id"
    if re.search(r"\bbiller\s+category\b|\bkind\s+of\s+bill\b", low):
        return "event.biller_category"
    if re.search(r"\bsource\s+country\b|\bwhere\s+the\s+remittance\s+came\s+from\b", low):
        return "event.source_country"
    if re.search(r"\bwho\s+paid\s+the\s+salary\b|\bsalary\s+source\b", low):
        return "event.source"
    if re.search(r"\bold\s+device\b|\bdevice\s+before\s+the\s+change\b", low):
        return "event.old_device_id"
    if re.search(r"\bnew\s+device\b|\bdevice\s+after\s+the\s+change\b", low):
        return "event.new_device_id"
    if re.search(r"\breset\s+method\b|\bhow\s+the\s+password\s+was\s+reset\b", low):
        return "event.method"
    if re.search(r"\bwhether\s+(?:the\s+)?login\s+(?:worked|succeeded)\b|\blogin\s+(?:worked|succeeded|failed)\b", low):
        return "event.success"
    if re.search(r"\b(?:transfer\s+)?rail\b|\bsent\s+by\s+(?:rtgs|npsb|beftn|internal)\b|\binternal\s+transfer\b", low):
        return "event.rail"
    if re.search(r"\bmemo\b|\bfree\s+text\b|\bnote\b", low):
        return "event.memo"
    if re.search(r"\bdevice\s+(?:used|id)\b|\bthe\s+device\b", low):
        return "event.device_id"
    if re.search(r"\b(?:city\s+or\s+district\s+where|where\s+this\s+event\s+was\s+made|location|geo)\b", low):
        return "event.geo"
    if re.search(r"\bthe\s+amount\b|\bamount\b", low):
        return "event.amount"
    if re.search(r"\baccount\s+id\b|\bcustomer(?:'s)?\s+(?:own\s+)?account\b", low):
        return "event.account_id"
    if re.search(r"\bref_seq\b|\bearlier\s+event\s+the\s+verdict\b", low):
        return "event.ref_seq"
    if re.search(r"\bverdict\b", low):
        return "event.verdict"
    if re.search(r"\bevent\s+type\b|\b(?:it(?:'s|\s+is)|this\s+event\s+is)\s+(?:a|an)\s+(?:transfer|mfs|card|bill|salary|remittance|login|sim|device|password|beneficiary|analyst)\b", low):
        return "event.type"

    return "__unknown__"


def _parse_leaf(leaf: str, quotes: list[str]) -> dict[str, Any]:
    s = leaf.strip().rstrip(",").strip()
    low = s.lower()

    # Check if feature first
    fact = _infer_feature_keyword(s, quotes)
    if fact is None:
        fact = _infer_non_feature_fact(s)

    fact_hint = fact if fact in FACT_TYPES else None

    # 1. is_missing (only as main predicate, i.e., near the end / not inside "whose ... is missing or null")
    if re.search(r"(?<!whose\s)(?:\bis\s+(?:missing|absent)\s+or\s+null|\bis\s+null\s+or\s+missing|\bis\s+missing)\s*$", low):
        return {"fact": fact, "op": "is_missing", "value": None}

    # 2. contains_any
    m_ca = re.search(
        r"\bcontains\s+any\s+of(?:\s+these|\s+the\s+following)?(?:\s*,\s*ignoring\s+case)?\s*:?\s*(.+)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_ca:
        vals = _parse_value_list(m_ca.group(1), quotes, fact_hint)
        return {"fact": fact, "op": "contains_any", "value": vals}

    # 3. in / not_in
    m_not_in = re.search(
        r"\bis\s+(?:none|not\s+one)\s+of(?:\s+these|\s+the\s+following)?\s*:?\s*(.+)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_not_in:
        vals = _parse_value_list(m_not_in.group(1), quotes, fact_hint)
        return {"fact": fact, "op": "not_in", "value": vals}

    m_in = re.search(
        r"\bis\s+(?:one|in)\s+of(?:\s+these|\s+the\s+following)?\s*:?\s*(.+)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_in:
        vals = _parse_value_list(m_in.group(1), quotes, fact_hint)
        return {"fact": fact, "op": "in", "value": vals}

    # 4. neq
    m_neq = re.search(
        r"\b(?:is\s+not\s+equal\s+to|does\s+not\s+equal|is\s+something\s+other\s+than|is\s+other\s+than|isn't\s+equal\s+to)\s+(.+)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_neq:
        val = _parse_typed_value(m_neq.group(1), quotes, fact_hint)
        return {"fact": fact, "op": "neq", "value": val}

    # 5. Numeric boundaries (§1.7): gte, lte, gt, lt
    # Check "X <unit> or more" / "X or more"
    m_gte_post = re.search(
        r"(-?\d+)\s*(?:taka|minutes?|mins?|days?|times?|%|percent)?\s+or\s+(?:more|older)\b",
        low,
    )
    if m_gte_post and fact != "event.customer.age_band":
        return {"fact": fact, "op": "gte", "value": int(m_gte_post.group(1))}

    # Check "at least X" (skip if X=10000 is inside f.dev_big_60m's "whose event.amount is at least 10000")
    m_gte_pre = list(re.finditer(r"\bat\s+least\s+(-?\d+)\b", low))
    if m_gte_pre:
        # Take the match that is NOT part of "whose ... amount is at least 10000" when fact is f.dev_big_60m
        chosen = m_gte_pre[-1]
        if not (fact == "f.dev_big_60m" and len(m_gte_pre) == 1 and int(chosen.group(1)) == 10000):
            return {"fact": fact, "op": "gte", "value": int(chosen.group(1))}

    # Check "X <unit> or less" / "X minutes ago or less"
    m_lte_post = re.search(
        r"(-?\d+)\s*(?:taka|minutes?(?:\s+ago)?|mins?(?:\s+ago)?|days?(?:\s+ago)?|times?|%|percent)?\s+or\s+(?:less|fewer)\b",
        low,
    )
    if m_lte_post:
        return {"fact": fact, "op": "lte", "value": int(m_lte_post.group(1))}

    m_lte_pre = list(re.finditer(r"\b(?:no\s+more\s+than|at\s+most)\s+(-?\d+)\b", low))
    if m_lte_pre:
        chosen = m_lte_pre[-1]
        if not (fact == "f.small_card_10m" and len(m_lte_pre) == 1 and int(chosen.group(1)) == 100):
            return {"fact": fact, "op": "lte", "value": int(chosen.group(1))}

    m_gt = re.search(r"\bmore\s+than\s+(-?\d+)\b", low)
    if m_gt:
        return {"fact": fact, "op": "gt", "value": int(m_gt.group(1))}

    m_lt = re.search(r"\b(?:less|fewer)\s+than\s+(-?\d+)\b", low)
    if m_lt:
        return {"fact": fact, "op": "lt", "value": int(m_lt.group(1))}

    # 6. Explicit eq: "equals X", "is equal to X", "is X"
    m_eq = re.search(
        r"\b(?:equals|is\s+equal\s+to)\s+(.+)$",
        s,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_eq:
        val = _parse_typed_value(m_eq.group(1), quotes, fact_hint)
        return {"fact": fact, "op": "eq", "value": val}

    # 7. Shorthand boolean / enum leaves
    if fact in ("counterparty.is_new", "counterparty.confirmed_fraud", "txn.geo_is_home"):
        return {"fact": fact, "op": "eq", "value": True}

    if fact == "event.success":
        if re.search(r"\b(?:failed|did\s+not\s+work|unsuccessful|false)\b", low):
            return {"fact": fact, "op": "eq", "value": False}
        return {"fact": fact, "op": "eq", "value": True}

    if fact in ("event.rail", "event.customer.segment", "event.customer.age_band", "event.entry_mode", "event.verdict", "event.type"):
        enum_val = _match_enum_plain_word(low, fact)
        if enum_val is not None:
            return {"fact": fact, "op": "eq", "value": enum_val}

    # Generic "X is Y" fallback
    m_is = re.search(r"\bis\s+(.+)$", s, flags=re.IGNORECASE | re.DOTALL)
    if m_is:
        val = _parse_typed_value(m_is.group(1), quotes, fact_hint)
        return {"fact": fact, "op": "eq", "value": val}

    raise CompilationError(f"Cannot parse leaf condition: {_restore_quotes(s, quotes)}")


# ---------------------------------------------------------------------------
# Public API + optional LLM fallback
# ---------------------------------------------------------------------------

def compile_rule_deterministic(rule: dict[str, Any]) -> dict[str, Any]:
    masked, quotes = _extract_quotes(rule["text"])
    then_obj, stop, cond_text = _extract_outcome_and_stop(masked)
    when_ast = _parse_condition(cond_text, quotes)
    return {
        "id": rule["id"],
        "priority": rule["priority"],
        "enabled": rule["enabled"],
        "when": when_ast,
        "then": then_obj,
        "stop": stop,
    }


def _validate_compiled_ast(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    if "all" in node:
        return isinstance(node["all"], list) and all(_validate_compiled_ast(c) for c in node["all"])
    if "any" in node:
        return isinstance(node["any"], list) and all(_validate_compiled_ast(c) for c in node["any"])
    if "not" in node:
        return _validate_compiled_ast(node["not"])
    if "fact" in node and "op" in node:
        return (
            isinstance(node["fact"], str)
            and node["op"] in {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
        )
    return False


def _compile_rule_llm_fallback(rule: dict[str, Any]) -> dict[str, Any] | None:
    """Optional LLM fallback if GEMINI_API_KEY or OPENAI_API_KEY is configured."""
    gemini_key = os.environ.get("GEMINI_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")
    if not gemini_key and not openai_key:
        return None

    import httpx

    system_prompt = (
        "Compile the Night Watch fraud rule text into JSON matching:\n"
        '{"when": <condition>, "then": {"decision": "APPROVE"|"HOLD"|"DECLINE", '
        '"reason": "ACCOUNT_TAKEOVER"|"MULE_ACTIVITY"|"SOCIAL_ENGINEERING_SCAM"|"CARD_TESTING"|"DORMANT_REACTIVATION"|"NONE", '
        '"freeze": bool}, "stop": bool}\n'
        "Allowed fact keywords: " + ", ".join(sorted(ALL_TABLE_FACTS)) + "\n"
        "Return ONLY valid JSON."
    )
    try:
        if gemini_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}"
            resp = httpx.post(
                url,
                json={
                    "contents": [{"parts": [{"text": f"{system_prompt}\n\nRule text: {rule['text']}"}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
                },
                timeout=3.0,
            )
            resp.raise_for_status()
            txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        else:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {openai_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": rule["text"]},
                    ],
                },
                timeout=3.0,
            )
            resp.raise_for_status()
            txt = resp.json()["choices"][0]["message"]["content"]

        parsed = json.loads(txt)
        if (
            isinstance(parsed, dict)
            and _validate_compiled_ast(parsed.get("when"))
            and isinstance(parsed.get("then"), dict)
            and parsed["then"].get("decision") in DECISIONS
            and parsed["then"].get("reason") in FRAUD_REASONS
            and isinstance(parsed.get("stop"), bool)
        ):
            then_obj = {
                "decision": parsed["then"]["decision"],
                "reason": parsed["then"]["reason"],
            }
            if parsed["then"].get("freeze"):
                then_obj["freeze"] = True
            return {
                "id": rule["id"],
                "priority": rule["priority"],
                "enabled": rule["enabled"],
                "when": parsed["when"],
                "then": then_obj,
                "stop": parsed["stop"],
            }
    except Exception:
        return None
    return None


def compile_ruleset(ruleset: dict[str, Any]) -> dict[str, Any]:
    """Compile a full ruleset JSON dict into executable rules."""
    compiled_rules: list[dict[str, Any]] = []
    for rule in ruleset["rules"]:
        try:
            compiled = compile_rule_deterministic(rule)
        except CompilationError:
            fallback = _compile_rule_llm_fallback(rule)
            if fallback is None:
                raise
            compiled = fallback
        compiled_rules.append(compiled)

    return {
        "version": ruleset["version"],
        "default": {
            "decision": ruleset["default"]["decision"],
            "reason": ruleset["default"]["reason"],
        },
        "rules": compiled_rules,
    }
