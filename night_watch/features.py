"""Built-in facts and history feature computation."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Callable

from .keywords import BUILTIN_FACT_KEYWORDS, EVENT_FIELD_KEYWORDS, FEATURE_KEYWORDS, MONEY_OUT_TYPES
from .schema import DHAKA_TZ, is_strict_int


def get_path(obj: dict[str, Any], dotted: str) -> Any:
    """Resolve dotted path on an event dict; return None if absent or null."""
    cur: Any = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    return cur


def strict_eq(a: Any, b: Any) -> bool:
    return a is not None and b is not None and type(a) is type(b) and a == b


def _hashable_typed_val(v: Any) -> tuple[type, Any]:
    if isinstance(v, (str, int, float, bool)):
        return (type(v), v)
    return (type(v), repr(v))


def compute_event_field(event: dict[str, Any], keyword: str) -> Any:
    if keyword not in EVENT_FIELD_KEYWORDS:
        return None
    return get_path(event, keyword[len("event.") :])


def compute_builtin_fact(
    keyword: str,
    event: dict[str, Any],
    cur_ts: datetime,
    available_balance: int,
    confirmed_fraud_payees: set[str],
    history: list[tuple[dict[str, Any], datetime]],
) -> Any:
    ev_type = event.get("type")
    is_money_out = ev_type in MONEY_OUT_TYPES

    if keyword == "account.balance":
        return available_balance if is_money_out else None

    if keyword == "txn.hour":
        return cur_ts.astimezone(DHAKA_TZ).hour if is_money_out else None

    if keyword == "txn.geo_is_home":
        if not is_money_out:
            return None
        geo = get_path(event, "geo")
        home_geo = get_path(event, "customer.home_geo")
        if geo is None or home_geo is None:
            return None
        return strict_eq(geo, home_geo)

    if keyword == "txn.amount_pct_of_monthly_avg":
        if not is_money_out:
            return None
        amount = get_path(event, "amount")
        avg = get_path(event, "customer.avg_monthly_out")
        if not is_strict_int(amount) or not is_strict_int(avg):
            return None
        return (amount * 100) // max(1, avg)

    if keyword == "counterparty.is_new":
        if ev_type != "TRANSFER":
            return None
        cp = event.get("counterparty")
        if not isinstance(cp, dict) or "first_seen" not in cp:
            return None
        return cp["first_seen"] is None

    if keyword == "counterparty.first_seen_days":
        if ev_type != "TRANSFER":
            return None
        first_seen = get_path(event, "counterparty.first_seen")
        if not isinstance(first_seen, str):
            return None
        try:
            fs_date = date.fromisoformat(first_seen)
        except ValueError:
            return None
        return (cur_ts.astimezone(DHAKA_TZ).date() - fs_date).days

    if keyword == "counterparty.confirmed_fraud":
        if ev_type != "TRANSFER":
            return None
        cp_acc = get_path(event, "counterparty.account_id")
        if cp_acc is None:
            return None
        return cp_acc in confirmed_fraud_payees

    if keyword == "counterparty.mins_since_beneficiary_add":
        if ev_type != "TRANSFER":
            return None
        cust_id = get_path(event, "customer.id")
        cp_acc = get_path(event, "counterparty.account_id")
        if cust_id is None or cp_acc is None:
            return None
        for h_ev, h_ts in reversed(history):
            if h_ev.get("type") != "BENEFICIARY_ADD":
                continue
            if strict_eq(get_path(h_ev, "customer.id"), cust_id) and strict_eq(
                get_path(h_ev, "beneficiary.account_id"), cp_acc
            ):
                return int((cur_ts - h_ts).total_seconds()) // 60
        return None

    return None


def _count_window(
    event: dict[str, Any],
    cur_ts: datetime,
    history: list[tuple[dict[str, Any], datetime]],
    ev_types: frozenset[str],
    key_path: str,
    window_mins: int,
    predicate: Callable[[dict[str, Any]], bool] | None = None,
    inclusive: bool = False,
) -> Any:
    cur_key = get_path(event, key_path)
    if cur_key is None:
        return None
    w_start = cur_ts - timedelta(minutes=window_mins)
    cnt = 0
    for h_ev, h_ts in history:
        if h_ts < w_start or h_ts > cur_ts:
            continue
        if h_ev.get("type") not in ev_types:
            continue
        if not strict_eq(get_path(h_ev, key_path), cur_key):
            continue
        if predicate is not None and not predicate(h_ev):
            continue
        cnt += 1
    if inclusive:
        if event.get("type") in ev_types and (predicate is None or predicate(event)):
            cnt += 1
    return cnt


def _distinct_window(
    event: dict[str, Any],
    cur_ts: datetime,
    history: list[tuple[dict[str, Any], datetime]],
    ev_types: frozenset[str],
    key_path: str,
    target_path: str,
    window_mins: int,
    inclusive: bool = False,
) -> Any:
    cur_key = get_path(event, key_path)
    if cur_key is None:
        return None
    w_start = cur_ts - timedelta(minutes=window_mins)
    seen: set[tuple[type, Any]] = set()
    for h_ev, h_ts in history:
        if h_ts < w_start or h_ts > cur_ts:
            continue
        if h_ev.get("type") not in ev_types:
            continue
        if not strict_eq(get_path(h_ev, key_path), cur_key):
            continue
        val = get_path(h_ev, target_path)
        if val is not None:
            seen.add(_hashable_typed_val(val))
    if inclusive and event.get("type") in ev_types:
        val = get_path(event, target_path)
        if val is not None:
            seen.add(_hashable_typed_val(val))
    return len(seen)


def _sum_amount_window(
    event: dict[str, Any],
    cur_ts: datetime,
    history: list[tuple[dict[str, Any], datetime]],
    ev_types: frozenset[str],
    key_path: str,
    window_mins: int,
    predicate: Callable[[dict[str, Any]], bool] | None = None,
    inclusive: bool = False,
) -> Any:
    cur_key = get_path(event, key_path)
    if cur_key is None:
        return None
    w_start = cur_ts - timedelta(minutes=window_mins)
    total = 0
    for h_ev, h_ts in history:
        if h_ts < w_start or h_ts > cur_ts:
            continue
        if h_ev.get("type") not in ev_types:
            continue
        if not strict_eq(get_path(h_ev, key_path), cur_key):
            continue
        if predicate is not None and not predicate(h_ev):
            continue
        amt = get_path(h_ev, "amount")
        if is_strict_int(amt):
            total += amt
    if inclusive and event.get("type") in ev_types:
        if predicate is None or predicate(event):
            amt = get_path(event, "amount")
            if is_strict_int(amt):
                total += amt
    return total


def _max_amount_window(
    event: dict[str, Any],
    cur_ts: datetime,
    history: list[tuple[dict[str, Any], datetime]],
    ev_types: frozenset[str],
    key_path: str,
    window_mins: int,
    inclusive: bool = False,
) -> Any:
    cur_key = get_path(event, key_path)
    if cur_key is None:
        return None
    w_start = cur_ts - timedelta(minutes=window_mins)
    best: int | None = None
    for h_ev, h_ts in history:
        if h_ts < w_start or h_ts > cur_ts:
            continue
        if h_ev.get("type") not in ev_types:
            continue
        if not strict_eq(get_path(h_ev, key_path), cur_key):
            continue
        amt = get_path(h_ev, "amount")
        if is_strict_int(amt):
            if best is None or amt > best:
                best = amt
    if inclusive and event.get("type") in ev_types:
        amt = get_path(event, "amount")
        if is_strict_int(amt):
            if best is None or amt > best:
                best = amt
    return best


def _latest_field(
    event: dict[str, Any],
    history: list[tuple[dict[str, Any], datetime]],
    ev_types: frozenset[str],
    key_path: str,
    target_path: str,
) -> Any:
    cur_key = get_path(event, key_path)
    if cur_key is None:
        return None
    for h_ev, _ in reversed(history):
        if h_ev.get("type") not in ev_types:
            continue
        if not strict_eq(get_path(h_ev, key_path), cur_key):
            continue
        return get_path(h_ev, target_path)
    return None


def _mins_since(
    event: dict[str, Any],
    cur_ts: datetime,
    history: list[tuple[dict[str, Any], datetime]],
    ev_types: frozenset[str],
    key_path: str,
    predicate: Callable[[dict[str, Any]], bool] | None = None,
) -> Any:
    cur_key = get_path(event, key_path)
    if cur_key is None:
        return None
    for h_ev, h_ts in reversed(history):
        if h_ev.get("type") not in ev_types:
            continue
        if not strict_eq(get_path(h_ev, key_path), cur_key):
            continue
        if predicate is not None and not predicate(h_ev):
            continue
        return int((cur_ts - h_ts).total_seconds()) // 60
    return None


def _is_failed_login(e: dict[str, Any]) -> bool:
    return get_path(e, "success") is False


def _is_success_login(e: dict[str, Any]) -> bool:
    return get_path(e, "success") is True


def _is_big_amount(e: dict[str, Any]) -> bool:
    amt = get_path(e, "amount")
    return is_strict_int(amt) and amt >= 10000


def _is_small_amount(e: dict[str, Any]) -> bool:
    amt = get_path(e, "amount")
    return is_strict_int(amt) and amt <= 100


def _is_new_cp(e: dict[str, Any]) -> bool:
    return get_path(e, "counterparty.first_seen") is None


_OUT4 = MONEY_OUT_TYPES
_TR = frozenset({"TRANSFER"})
_MFS = frozenset({"MFS_CASHOUT"})
_CARD = frozenset({"CARD_TXN"})
_BILL = frozenset({"BILL_PAY"})
_LOGIN = frozenset({"LOGIN"})
_DEV = frozenset({"DEVICE_CHANGE"})
_RESET = frozenset({"PASSWORD_RESET"})
_SIM = frozenset({"SIM_SWAP"})
_TR_MFS = frozenset({"TRANSFER", "MFS_CASHOUT"})
_TR_LOGIN = frozenset({"TRANSFER", "LOGIN"})


def compute_feature(
    keyword: str,
    event: dict[str, Any],
    cur_ts: datetime,
    history: list[tuple[dict[str, Any], datetime]],
) -> Any:
    if keyword not in FEATURE_KEYWORDS:
        return None

    if keyword == "f.agents_90m":
        return _distinct_window(event, cur_ts, history, _MFS, "account_id", "agent_id", 90, inclusive=True)
    if keyword == "f.bills_20m":
        return _count_window(event, cur_ts, history, _BILL, "account_id", 20)
    if keyword == "f.card_30m":
        return _count_window(event, cur_ts, history, _CARD, "card_id", 30)
    if keyword == "f.card_cnt_5m":
        return _count_window(event, cur_ts, history, _CARD, "card_id", 5)
    if keyword == "f.card_count_10m":
        return _count_window(event, cur_ts, history, _CARD, "card_id", 10)
    if keyword == "f.card_max_120m":
        return _max_amount_window(event, cur_ts, history, _CARD, "card_id", 120, inclusive=True)
    if keyword == "f.card_max_30m":
        return _max_amount_window(event, cur_ts, history, _CARD, "card_id", 30)
    if keyword == "f.card_txn_15m":
        return _count_window(event, cur_ts, history, _CARD, "card_id", 15)
    if keyword == "f.cash_count_60m":
        return _count_window(event, cur_ts, history, _MFS, "customer.id", 60)
    if keyword == "f.cash_max_45m":
        return _max_amount_window(event, cur_ts, history, _MFS, "account_id", 45)
    if keyword == "f.cashouts_10m":
        return _count_window(event, cur_ts, history, _MFS, "account_id", 10)
    if keyword == "f.cp_senders_30m":
        return _distinct_window(
            event, cur_ts, history, _TR, "counterparty.account_id", "account_id", 30, inclusive=True
        )
    if keyword == "f.cust_amt_60m":
        return _sum_amount_window(event, cur_ts, history, _TR_LOGIN, "customer.id", 60)
    if keyword == "f.dev_big_60m":
        return _count_window(event, cur_ts, history, _TR_MFS, "device_id", 60, predicate=_is_big_amount)
    if keyword == "f.dev_fail_30m":
        return _count_window(event, cur_ts, history, _LOGIN, "device_id", 30, predicate=_is_failed_login)
    if keyword == "f.dev_people_60m":
        return _distinct_window(event, cur_ts, history, _TR_LOGIN, "device_id", "customer.id", 60)
    if keyword == "f.devices_60m":
        return _distinct_window(event, cur_ts, history, _LOGIN, "customer.id", "device_id", 60)
    if keyword == "f.failed_25m":
        return _count_window(event, cur_ts, history, _LOGIN, "customer.id", 25, predicate=_is_failed_login)
    if keyword.startswith("f.failed_logins_") and keyword.endswith("m"):
        w = int(keyword[len("f.failed_logins_") : -1])
        return _count_window(event, cur_ts, history, _LOGIN, "customer.id", w, predicate=_is_failed_login)
    if keyword == "f.last_memo":
        return _latest_field(event, history, _TR, "account_id", "memo")
    if keyword == "f.last_out_memo":
        return _latest_field(event, history, _TR_MFS, "account_id", "memo")
    if keyword == "f.last_reset_method":
        return _latest_field(event, history, _RESET, "customer.id", "method")
    if keyword == "f.mins_since_device_change":
        return _mins_since(event, cur_ts, history, _DEV, "customer.id")
    if keyword == "f.mins_since_fail":
        return _mins_since(event, cur_ts, history, _LOGIN, "customer.id", predicate=_is_failed_login)
    if keyword == "f.mins_since_login":
        return _mins_since(event, cur_ts, history, _LOGIN, "customer.id", predicate=_is_success_login)
    if keyword == "f.mins_since_out":
        return _mins_since(event, cur_ts, history, _OUT4, "account_id")
    if keyword == "f.mins_since_reset":
        return _mins_since(event, cur_ts, history, _RESET, "customer.id")
    if keyword == "f.mins_since_sim_swap":
        return _mins_since(event, cur_ts, history, _SIM, "customer.id")
    if keyword == "f.new_device":
        return _latest_field(event, history, _DEV, "customer.id", "new_device_id")
    if keyword == "f.out_cnt_60m":
        return _count_window(event, cur_ts, history, _OUT4, "account_id", 60)
    if keyword.startswith("f.out_count_") and keyword.endswith("m"):
        w = int(keyword[len("f.out_count_") : -1])
        return _count_window(event, cur_ts, history, _OUT4, "account_id", w)
    if keyword == "f.out_new_sum_90m":
        return _sum_amount_window(event, cur_ts, history, _TR, "account_id", 90, predicate=_is_new_cp)
    if keyword == "f.out_sum_30m_inc":
        return _sum_amount_window(event, cur_ts, history, _OUT4, "account_id", 30, inclusive=True)
    if keyword.startswith("f.out_sum_") and keyword.endswith("m"):
        w = int(keyword[len("f.out_sum_") : -1])
        return _sum_amount_window(event, cur_ts, history, _OUT4, "account_id", w)
    if keyword == "f.payers_60m":
        return _distinct_window(event, cur_ts, history, _TR, "counterparty.account_id", "account_id", 60)
    if keyword == "f.senders_15m":
        return _distinct_window(
            event, cur_ts, history, _TR, "counterparty.account_id", "account_id", 15, inclusive=True
        )
    if keyword == "f.senders_to_cp_60m":
        return _distinct_window(
            event, cur_ts, history, _TR, "counterparty.account_id", "account_id", 60, inclusive=True
        )
    if keyword == "f.small_card_10m":
        return _count_window(event, cur_ts, history, _CARD, "card_id", 10, predicate=_is_small_amount)
    if keyword == "f.tr_max_60m":
        return _max_amount_window(event, cur_ts, history, _TR, "account_id", 60)

    return None


def compute_fact(
    keyword: str,
    event: dict[str, Any],
    cur_ts: datetime,
    available_balance: int,
    confirmed_fraud_payees: set[str],
    history: list[tuple[dict[str, Any], datetime]],
) -> Any:
    if keyword in EVENT_FIELD_KEYWORDS:
        return compute_event_field(event, keyword)
    if keyword in BUILTIN_FACT_KEYWORDS:
        return compute_builtin_fact(
            keyword, event, cur_ts, available_balance, confirmed_fraud_payees, history
        )
    if keyword in FEATURE_KEYWORDS:
        return compute_feature(keyword, event, cur_ts, history)
    return None
