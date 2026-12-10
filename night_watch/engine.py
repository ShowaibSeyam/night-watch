"""Per-session bank ledger, decision pipeline, ordering, and concurrency coordinator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .compiler import CompilationError, compile_ruleset
from .evaluator import evaluate_ruleset
from .keywords import MONEY_IN_TYPES, MONEY_OUT_TYPES
from .schema import (
    DHAKA_TZ,
    ValidationError,
    canonical_payload_key,
    parse_and_validate_envelope,
    validate_event_fields,
)


@dataclass
class OpenHold:
    account_id: str
    amount: int
    is_internal: bool
    target_account_id: str | None


class SessionEngine:
    """Isolated state and sequential seq-ordered processor for one simulated night."""

    def __init__(self, session_id: str, config: dict[str, Any]) -> None:
        self.session_id = session_id
        self.hold_capacity_per_hour: int = config["hold_capacity_per_hour"]
        self.gap_timeout_ms: int = config["gap_timeout_ms"]

        self.accounts: dict[str, int] = {
            acc["account_id"]: acc["balance"] for acc in config["accounts"]
        }
        self.frozen_accounts: set[str] = set()
        self.holds_used_by_hour: dict[tuple[int, int, int, int], int] = {}
        self.open_holds: dict[int, OpenHold] = {}
        self.confirmed_fraud_payees: set[str] = set()

        # History of valid, non-duplicate events processed in seq order
        self.history: list[tuple[dict[str, Any], datetime]] = []
        # Map seq -> (event, decision) for processed events (used by ANALYST_VERDICT)
        self.processed_events: dict[int, tuple[dict[str, Any], str]] = {}

        # Live compiled ruleset (default empty rules if SESSION_START rules fail to compile)
        self.compiled_ruleset: dict[str, Any] = {
            "version": config["rules"]["version"],
            "default": {
                "decision": config["rules"]["default"]["decision"],
                "reason": config["rules"]["default"]["reason"],
            },
            "rules": [],
        }

        # Ordering & idempotency state
        self.next_seq: int = 1
        self.stored_payloads: dict[int, str] = {}
        self.stored_responses: dict[int, tuple[int, dict[str, Any]]] = {}

        self.pending_events: dict[int, tuple[dict[str, Any], datetime]] = {}
        self.pending_payloads: dict[int, str] = {}
        self.pending_futures: dict[int, asyncio.Future[tuple[int, dict[str, Any]]]] = {}
        self.gap_deadlines: dict[int, float] = {}
        self._gap_timer_handle: asyncio.TimerHandle | None = None

    def _schedule_gap_timer(self) -> None:
        if self._gap_timer_handle is not None:
            self._gap_timer_handle.cancel()
            self._gap_timer_handle = None

        if not self.pending_events:
            return

        loop = asyncio.get_running_loop()
        now = loop.time()
        max_pending = max(self.pending_events.keys())

        # Record deadlines for any missing seq slots below the highest pending event
        for k in range(self.next_seq, max_pending):
            if k not in self.pending_events and k not in self.stored_responses and k not in self.gap_deadlines:
                self.gap_deadlines[k] = now + (self.gap_timeout_ms / 1000.0)

        deadline = self.gap_deadlines.get(self.next_seq)
        if deadline is None:
            deadline = now + (self.gap_timeout_ms / 1000.0)
            self.gap_deadlines[self.next_seq] = deadline

        delay = max(0.0, deadline - now)
        self._gap_timer_handle = loop.call_later(delay, self._on_gap_timeout)

    def _on_gap_timeout(self) -> None:
        self._gap_timer_handle = None
        loop = asyncio.get_running_loop()
        now = loop.time()

        # Advance past missing slots whose deadline has expired
        while self.pending_events and self.next_seq not in self.pending_events:
            deadline = self.gap_deadlines.get(self.next_seq)
            if deadline is not None and deadline <= now + 0.002:
                self.gap_deadlines.pop(self.next_seq, None)
                self.next_seq += 1
            else:
                break

        self._drain_and_schedule()

    def _drain_and_schedule(self) -> None:
        while self.next_seq in self.pending_events:
            s = self.next_seq
            ev, ts_dt = self.pending_events.pop(s)
            payload_key = self.pending_payloads.pop(s)
            fut = self.pending_futures.pop(s)
            self.gap_deadlines.pop(s, None)

            status, body = self._execute_in_order(ev, ts_dt)
            self.stored_payloads[s] = payload_key
            self.stored_responses[s] = (status, body)
            self.next_seq += 1
            if not fut.done():
                fut.set_result((status, body))

        self._schedule_gap_timer()

    async def submit(
        self, event: dict[str, Any], ts_dt: datetime, payload_key: str
    ) -> tuple[int, dict[str, Any]]:
        seq = event["seq"]

        if seq in self.stored_responses:
            if self.stored_payloads[seq] != payload_key:
                raise ValidationError(409, "PAYLOAD_MISMATCH")
            return self.stored_responses[seq]

        if seq in self.pending_events:
            if self.pending_payloads[seq] != payload_key:
                raise ValidationError(409, "PAYLOAD_MISMATCH")
            return await asyncio.shield(self.pending_futures[seq])

        if seq < self.next_seq:
            raise ValidationError(409, "STALE_SEQ")

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()
        self.pending_events[seq] = (event, ts_dt)
        self.pending_payloads[seq] = payload_key
        self.pending_futures[seq] = fut

        self._drain_and_schedule()
        return await asyncio.shield(fut)

    def _ack_response(self) -> tuple[int, dict[str, Any]]:
        return 200, {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        }

    def _execute_in_order(
        self, event: dict[str, Any], ts_dt: datetime
    ) -> tuple[int, dict[str, Any]]:
        ev_type = event["type"]
        seq = event["seq"]

        if ev_type == "SESSION_START":
            self.history.append((event, ts_dt))
            try:
                self.compiled_ruleset = compile_ruleset(event["config"]["rules"])
            except CompilationError:
                return 422, {"error": "COMPILATION_FAILED"}
            return self._ack_response()

        if ev_type == "RULES_UPDATE":
            self.history.append((event, ts_dt))
            try:
                self.compiled_ruleset = compile_ruleset(event["rules"])
            except CompilationError:
                return 422, {"error": "COMPILATION_FAILED"}
            return self._ack_response()

        if ev_type == "ANALYST_VERDICT":
            self._apply_analyst_verdict(event["ref_seq"], event["verdict"])
            self.history.append((event, ts_dt))
            self.processed_events[seq] = (event, "ACK")
            return self._ack_response()

        if ev_type in MONEY_IN_TYPES:
            acc_id = event["account_id"]
            amount = event["amount"]
            self.accounts[acc_id] += amount
            bal_after = self.accounts[acc_id]
            resp = {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": bal_after,
                "explanation": f"APPROVE incoming {ev_type} of {amount} Taka.",
            }
            self.history.append((event, ts_dt))
            self.processed_events[seq] = (event, "APPROVE")
            return 200, resp

        if ev_type in MONEY_OUT_TYPES:
            return self._run_money_out_pipeline(event, ts_dt)

        # Non-money events: LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, SESSION_END
        self.history.append((event, ts_dt))
        self.processed_events[seq] = (event, "ACK")
        return self._ack_response()

    def _apply_analyst_verdict(self, ref_seq: int, verdict: str) -> None:
        if ref_seq not in self.processed_events:
            return
        ref_event, _ = self.processed_events[ref_seq]

        # A FRAUD verdict on a TRANSFER always marks the payee as confirmed fraudster
        if verdict == "FRAUD" and ref_event.get("type") == "TRANSFER":
            cp = ref_event.get("counterparty")
            if isinstance(cp, dict) and isinstance(cp.get("account_id"), str):
                self.confirmed_fraud_payees.add(cp["account_id"])

        hold = self.open_holds.pop(ref_seq, None)
        if hold is None:
            return

        if verdict == "FRAUD":
            # Release reserved funds back to sender
            self.accounts[hold.account_id] += hold.amount
        elif verdict == "LEGIT":
            # Capture funds; if INTERNAL transfer, credit receiving A- account
            if hold.is_internal and hold.target_account_id is not None:
                self.accounts[hold.target_account_id] += hold.amount

    def _run_money_out_pipeline(
        self, event: dict[str, Any], ts_dt: datetime
    ) -> tuple[int, dict[str, Any]]:
        seq = event["seq"]
        acc_id = event["account_id"]
        amount = event["amount"]
        cur_bal = self.accounts[acc_id]

        # Step 2: Frozen account
        if acc_id in self.frozen_accounts:
            resp = {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": cur_bal,
                "explanation": f"DECLINE because account {acc_id} is frozen (ACCOUNT_FROZEN).",
            }
            self.history.append((event, ts_dt))
            self.processed_events[seq] = (event, "DECLINE")
            return 200, resp

        # Step 3: Funds
        if cur_bal < amount:
            resp = {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": cur_bal,
                "explanation": f"DECLINE because available balance {cur_bal} is lower than {amount} (INSUFFICIENT_FUNDS).",
            }
            self.history.append((event, ts_dt))
            self.processed_events[seq] = (event, "DECLINE")
            return 200, resp

        # Step 4: Rule engine
        decision, reason_codes, matched_rules, should_freeze, facts = evaluate_ruleset(
            self.compiled_ruleset,
            event,
            ts_dt,
            cur_bal,
            self.confirmed_fraud_payees,
            self.history,
        )

        # Step 5: Hold capacity
        if decision == "HOLD":
            dhaka_dt = ts_dt.astimezone(DHAKA_TZ)
            hour_key = (dhaka_dt.year, dhaka_dt.month, dhaka_dt.day, dhaka_dt.hour)
            used = self.holds_used_by_hour.get(hour_key, 0)
            if used >= self.hold_capacity_per_hour:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            else:
                self.holds_used_by_hour[hour_key] = used + 1

        # Step 6: Freeze
        actions: list[dict[str, str]] = []
        if decision == "DECLINE" and should_freeze:
            actions = [{"type": "FREEZE", "account_id": acc_id}]
            self.frozen_accounts.add(acc_id)

        # Step 7: Apply money effect and store
        is_internal = event["type"] == "TRANSFER" and event.get("rail") == "INTERNAL"
        target_acc = event["counterparty"]["account_id"] if is_internal else None

        if decision == "APPROVE":
            self.accounts[acc_id] -= amount
            if is_internal and target_acc is not None:
                self.accounts[target_acc] += amount
        elif decision == "HOLD":
            self.accounts[acc_id] -= amount
            self.open_holds[seq] = OpenHold(
                account_id=acc_id,
                amount=amount,
                is_internal=is_internal,
                target_account_id=target_acc,
            )

        bal_after = self.accounts[acc_id]
        rules_str = ", ".join(matched_rules) if matched_rules else "default"
        reasons_str = ", ".join(reason_codes)
        explanation = f"{decision} by {rules_str} ({reasons_str})."

        resp = {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": bal_after,
            "facts": facts,
            "explanation": explanation,
        }
        self.history.append((event, ts_dt))
        self.processed_events[seq] = (event, decision)
        return 200, resp


class NightWatchCoordinator:
    """Routes incoming /decide HTTP requests to isolated SessionEngine instances."""

    def __init__(self) -> None:
        self.sessions: dict[str, SessionEngine] = {}

    async def handle_raw_decide(self, raw_body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            event, ts_dt = parse_and_validate_envelope(raw_body)
            session_id = event["session_id"]
            ev_type = event["type"]

            if ev_type == "SESSION_START":
                if session_id in self.sessions:
                    validate_event_fields(event, None)
                    engine = self.sessions[session_id]
                    payload_key = canonical_payload_key(event)
                    return await engine.submit(event, ts_dt, payload_key)
                validate_event_fields(event, None)
                engine = SessionEngine(session_id, event["config"])
                self.sessions[session_id] = engine
                payload_key = canonical_payload_key(event)
                return await engine.submit(event, ts_dt, payload_key)

            if session_id not in self.sessions:
                raise ValidationError(400, "UNKNOWN_SESSION")

            engine = self.sessions[session_id]
            validate_event_fields(event, engine.accounts)
            payload_key = canonical_payload_key(event)
            return await engine.submit(event, ts_dt, payload_key)

        except ValidationError as err:
            return err.status, {"error": err.code}
