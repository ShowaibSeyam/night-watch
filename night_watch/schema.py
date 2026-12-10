"""Request validation and canonical payload comparison."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

from .keywords import (
    AGE_BANDS,
    DECISIONS,
    ENTRY_MODES,
    EVENT_TYPES,
    FRAUD_REASONS,
    MONEY_TYPES,
    RAILS,
    SEGMENTS,
    VERDICTS,
)

DHAKA_TZ = timezone(timedelta(hours=6))

# Strict YYYY-MM-DDTHH:MM:SS+06:00 (or any ±HH:MM / Z ISO timestamp with whole seconds)
_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\+06:00|[+-]\d{2}:\d{2}|Z)$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationError(Exception):
    """HTTP error raised during event validation."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


def is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def is_strict_bool(val: Any) -> bool:
    return isinstance(val, bool)


def parse_timestamp(val: Any) -> datetime:
    if not isinstance(val, str) or not _TS_RE.match(val):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc
    if dt.tzinfo is None:
        raise ValidationError(400, "INVALID_FIELD")
    return dt.astimezone(DHAKA_TZ)


def parse_date_str(val: Any) -> date:
    if not isinstance(val, str) or not _DATE_RE.match(val):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        return date.fromisoformat(val)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc


def _req(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError(400, "MISSING_FIELD")
    return obj[key]


def _req_str(obj: dict[str, Any], key: str, non_empty: bool = False) -> str:
    val = _req(obj, key)
    if not isinstance(val, str):
        raise ValidationError(400, "INVALID_FIELD")
    if non_empty and val == "":
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _req_int(obj: dict[str, Any], key: str, min_val: int | None = None) -> int:
    val = _req(obj, key)
    if not is_strict_int(val):
        raise ValidationError(400, "INVALID_FIELD")
    if min_val is not None and val < min_val:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _req_enum(obj: dict[str, Any], key: str, allowed: frozenset[str]) -> str:
    val = _req_str(obj, key)
    if val not in allowed:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _validate_customer(event: dict[str, Any]) -> None:
    cust = _req(event, "customer")
    if not isinstance(cust, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _req_str(cust, "id", non_empty=True)
    _req_enum(cust, "segment", SEGMENTS)
    _req_enum(cust, "age_band", AGE_BANDS)
    _req_int(cust, "account_age_days", min_val=0)
    _req_int(cust, "last_active_days", min_val=0)
    _req_int(cust, "avg_monthly_out", min_val=0)
    _req_str(cust, "home_geo")


def _validate_counterparty(event: dict[str, Any]) -> dict[str, Any]:
    cp = _req(event, "counterparty")
    if not isinstance(cp, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _req_str(cp, "account_id", non_empty=True)
    _req_str(cp, "bank")
    _req_str(cp, "name")
    if "first_seen" not in cp:
        raise ValidationError(400, "MISSING_FIELD")
    if cp["first_seen"] is not None:
        parse_date_str(cp["first_seen"])
    return cp


def _validate_beneficiary(event: dict[str, Any]) -> None:
    ben = _req(event, "beneficiary")
    if not isinstance(ben, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _req_str(ben, "account_id", non_empty=True)
    _req_str(ben, "bank")
    _req_str(ben, "name")


def _validate_merchant(event: dict[str, Any]) -> None:
    merch = _req(event, "merchant")
    if not isinstance(merch, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _req_str(merch, "id", non_empty=True)
    _req_str(merch, "category")
    _req_str(merch, "country")


def _validate_optional_memo(event: dict[str, Any]) -> None:
    if "memo" in event and event["memo"] is not None:
        if not isinstance(event["memo"], str):
            raise ValidationError(400, "INVALID_FIELD")


def _validate_ruleset(rules_obj: Any) -> None:
    if not isinstance(rules_obj, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _req_str(rules_obj, "version")
    default = _req(rules_obj, "default")
    if not isinstance(default, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _req_enum(default, "decision", DECISIONS)
    _req_enum(default, "reason", FRAUD_REASONS)
    rules_list = _req(rules_obj, "rules")
    if not isinstance(rules_list, list):
        raise ValidationError(400, "INVALID_FIELD")
    for r in rules_list:
        if not isinstance(r, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _req_str(r, "id", non_empty=True)
        _req_int(r, "priority")
        enabled = _req(r, "enabled")
        if not is_strict_bool(enabled):
            raise ValidationError(400, "INVALID_FIELD")
        _req_str(r, "text")


def _validate_config(config: Any) -> None:
    if not isinstance(config, dict):
        raise ValidationError(400, "INVALID_FIELD")
    parse_timestamp(_req(config, "night_start"))
    parse_timestamp(_req(config, "night_end"))
    _req_int(config, "hold_capacity_per_hour", min_val=0)
    _req_int(config, "gap_timeout_ms", min_val=0)
    accounts = _req(config, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError(400, "INVALID_FIELD")
    for acc in accounts:
        if not isinstance(acc, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _req_str(acc, "account_id", non_empty=True)
        _req_str(acc, "customer_id", non_empty=True)
        _req_int(acc, "balance", min_val=0)
    _validate_ruleset(_req(config, "rules"))


def parse_and_validate_envelope(raw_body: bytes) -> tuple[dict[str, Any], datetime]:
    """Parse JSON body and validate envelope fields and event type."""
    try:
        text = raw_body.decode("utf-8")
        data = json.loads(text)
    except Exception as exc:
        raise ValidationError(400, "MALFORMED_JSON") from exc

    if not isinstance(data, dict):
        raise ValidationError(400, "MALFORMED_JSON")

    _req_str(data, "session_id", non_empty=True)
    _req_int(data, "seq", min_val=1)
    ev_type = _req_str(data, "type", non_empty=True)
    if ev_type not in EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    ts_dt = parse_timestamp(_req(data, "ts"))
    parse_timestamp(_req(data, "received_at"))
    return data, ts_dt


def validate_event_fields(event: dict[str, Any], session_accounts: dict[str, int] | None) -> None:
    """Validate event-type-specific fields and account existence."""
    ev_type = event["type"]

    if ev_type == "SESSION_START":
        if event["seq"] != 1:
            raise ValidationError(400, "INVALID_FIELD")
        _validate_config(_req(event, "config"))
        return

    if ev_type == "SESSION_END":
        return

    if ev_type == "RULES_UPDATE":
        _validate_ruleset(_req(event, "rules"))
        return

    if ev_type == "ANALYST_VERDICT":
        _req_int(event, "ref_seq", min_val=1)
        _req_enum(event, "verdict", VERDICTS)
        return

    # All remaining events have customer
    _validate_customer(event)

    if ev_type == "SIM_SWAP":
        return

    if ev_type == "BENEFICIARY_ADD":
        _validate_beneficiary(event)
        return

    if ev_type == "DEVICE_CHANGE":
        _req_str(event, "old_device_id")
        _req_str(event, "new_device_id")
        return

    if ev_type == "LOGIN":
        _req_str(event, "device_id")
        _req_str(event, "geo")
        success = _req(event, "success")
        if not is_strict_bool(success):
            raise ValidationError(400, "INVALID_FIELD")
        return

    if ev_type == "PASSWORD_RESET":
        _req_str(event, "device_id")
        _req_str(event, "method")
        return

    # Money events
    if ev_type in MONEY_TYPES:
        account_id = _req_str(event, "account_id")
        _req_int(event, "amount", min_val=1)

        if ev_type == "SALARY_CREDIT":
            _req_str(event, "source")
        elif ev_type == "REMITTANCE_IN":
            _req_str(event, "source_country")
        elif ev_type == "BILL_PAY":
            _req_str(event, "biller_category")
        elif ev_type == "CARD_TXN":
            _req_str(event, "card_id")
            _validate_merchant(event)
            _req_enum(event, "entry_mode", ENTRY_MODES)
        elif ev_type == "MFS_CASHOUT":
            _req_str(event, "agent_id")
            _req_str(event, "geo")
            _validate_optional_memo(event)
        elif ev_type == "TRANSFER":
            rail = _req_enum(event, "rail", RAILS)
            _req_str(event, "device_id")
            _req_str(event, "geo")
            cp = _validate_counterparty(event)
            _validate_optional_memo(event)
            if session_accounts is not None:
                if account_id not in session_accounts:
                    raise ValidationError(400, "UNKNOWN_ACCOUNT")
                if rail == "INTERNAL" and cp["account_id"] not in session_accounts:
                    raise ValidationError(400, "UNKNOWN_ACCOUNT")
            return

        if session_accounts is not None and account_id not in session_accounts:
            raise ValidationError(400, "UNKNOWN_ACCOUNT")


def canonical_payload_key(payload: dict[str, Any]) -> str:
    """Canonical representation of JSON object preserving strict bool vs int types."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
