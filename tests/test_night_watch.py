"""Comprehensive unit and integration tests for Night Watch."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import httpx
import tornado.ioloop
import tornado.netutil

from night_watch.compiler import compile_rule_deterministic, compile_ruleset
from night_watch.engine import NightWatchCoordinator
from night_watch.evaluator import eval_leaf, evaluate_ruleset
from night_watch.features import compute_fact
from night_watch.keywords import FEATURE_KEYWORDS
from night_watch.schema import parse_timestamp
from night_watch.server import make_app

ROOT = Path(__file__).resolve().parent.parent
NIGHT_0_PATH = ROOT / "problem_set" / "Night_Watch_Night_0.json"


def _make_customer(cid: str = "C-1", home_geo: str = "Dhaka", avg: int = 20000) -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 5,
        "avg_monthly_out": avg,
        "home_geo": home_geo,
    }


def _make_start(
    session_id: str = "S-1",
    accounts: list[dict[str, Any]] | None = None,
    rules: dict[str, Any] | None = None,
    hold_cap: int = 2,
    gap_ms: int = 200,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:30:00+06:00",
        "received_at": "2026-12-10T22:30:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:30:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_cap,
            "gap_timeout_ms": gap_ms,
            "accounts": accounts
            or [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
            ],
            "rules": rules
            or {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def _make_transfer(
    session_id: str,
    seq: int,
    ts: str,
    amount: int = 5000,
    account_id: str = "A-1",
    cid: str = "C-1",
    rail: str = "NPSB",
    cp_acc: str = "X-1",
    first_seen: str | None = None,
    memo: str | None = "test",
    geo: str = "Dhaka",
    device_id: str = "D-1",
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": _make_customer(cid=cid),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_acc,
            "bank": "Pubali Bank",
            "name": "Test Payee",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


class CompilerTests(unittest.TestCase):
    def test_night_0_exact_ast(self) -> None:
        with open(NIGHT_0_PATH, "r", encoding="utf-8") as f:
            night0 = json.load(f)

        r2_event = night0["deliveries"][4]["event"]
        compiled = compile_ruleset(r2_event["rules"])
        expected_rules = [
            {
                "id": "R-ATO-02",
                "priority": 10,
                "enabled": True,
                "when": {
                    "all": [
                        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                        {"fact": "counterparty.is_new", "op": "eq", "value": True},
                        {
                            "any": [
                                {"fact": "event.amount", "op": "gte", "value": 50000},
                                {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                            ]
                        },
                    ]
                },
                "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                "stop": True,
            },
            {
                "id": "R-ATO-03",
                "priority": 20,
                "enabled": True,
                "when": {
                    "all": [
                        {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                    ]
                },
                "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER"},
                "stop": False,
            },
        ]
        self.assertEqual(compiled["rules"], expected_rules)

    def test_types_not_lists_empty_and_bangla(self) -> None:
        rules = [
            {
                "id": "R-TYPE",
                "priority": 1,
                "enabled": True,
                "text": 'If whether the payee is new equals the number 1, hold it for the analysts as card testing, and keep checking the rest.',
            },
            {
                "id": "R-NOT-EMPTY",
                "priority": 2,
                "enabled": True,
                "text": 'Decline it as mule activity when it is not the case that both the memo contains any of these, ignoring case: "জরুরি", "bonus" and the merchant\'s country is none of these: "BD". Once that matches, don\'t check any further rules.',
            },
            {
                "id": "R-EMPTY-ALL",
                "priority": 3,
                "enabled": True,
                "text": "If all of an empty list of conditions are met, which is always true, approve it with no fraud reason, and don't check any further rules.",
            },
            {
                "id": "R-EMPTY-IN",
                "priority": 4,
                "enabled": True,
                "text": "If the transfer rail is one of an empty list of values, which is never true, decline it as dormant reactivation, freeze the account, and keep checking the rest.",
            },
            {
                "id": "R-UNKNOWN",
                "priority": 5,
                "enabled": True,
                "text": "If the customer's risk score is 80 or more, hold it for the analysts as social engineering scam, and keep checking the rest.",
            },
        ]
        c0 = compile_rule_deterministic(rules[0])
        self.assertEqual(c0["when"], {"fact": "counterparty.is_new", "op": "eq", "value": 1})
        self.assertEqual(type(c0["when"]["value"]), int)

        c1 = compile_rule_deterministic(rules[1])
        self.assertEqual(c1["then"], {"decision": "DECLINE", "reason": "MULE_ACTIVITY"})
        self.assertTrue(c1["stop"])
        self.assertEqual(
            c1["when"],
            {
                "not": {
                    "all": [
                        {"fact": "event.memo", "op": "contains_any", "value": ["জরুরি", "bonus"]},
                        {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]},
                    ]
                }
            },
        )

        c2 = compile_rule_deterministic(rules[2])
        self.assertEqual(c2["when"], {"all": []})
        self.assertEqual(c2["then"], {"decision": "APPROVE", "reason": "NONE"})

        c3 = compile_rule_deterministic(rules[3])
        self.assertEqual(c3["when"], {"fact": "event.rail", "op": "in", "value": []})
        self.assertEqual(c3["then"], {"decision": "DECLINE", "reason": "DORMANT_REACTIVATION", "freeze": True})

        c4 = compile_rule_deterministic(rules[4])
        self.assertEqual(c4["when"], {"fact": "__unknown__", "op": "gte", "value": 80})

    def test_all_feature_wordings(self) -> None:
        samples = [
            ("the number of different MFS agents among the earlier MFS cash-outs of the same account in the 90 minutes before this event, including this one, is 2 or more", "f.agents_90m"),
            ("the number of earlier bill payments of the same account in the 20 minutes before this event is 3 or more", "f.bills_20m"),
            ("the number of earlier card payments of the same card in the 30 minutes before this event is more than 2", "f.card_30m"),
            ("the number of earlier card payments of the same card in the 5 minutes before this event is at least 3", "f.card_cnt_5m"),
            ("the number of earlier card payments of the same card in the 10 minutes before this event is 4 or more", "f.card_count_10m"),
            ("the largest amount among earlier card payments of the same card in the 120 minutes before this event, including this one, is 5000 or more", "f.card_max_120m"),
            ("the largest amount among earlier card payments of the same card in the 30 minutes before this event is less than 200", "f.card_max_30m"),
            ("the number of earlier card payments of the same card in the 15 minutes before this event is 2 or more", "f.card_txn_15m"),
            ("the number of earlier MFS cash-outs of the same customer in the 60 minutes before this event is 3 or more", "f.cash_count_60m"),
            ("the largest amount among earlier MFS cash-outs of the same account in the 45 minutes before this event is 10000 or more", "f.cash_max_45m"),
            ("the number of earlier MFS cash-outs of the same account in the 10 minutes before this event is 2 or more", "f.cashouts_10m"),
            ("the number of different sender accounts among earlier transfers to the same payee account in the 30 minutes before this event, including this one, is 3 or more", "f.cp_senders_30m"),
            ("the sum of amounts over earlier transfers or logins of the same customer in the 60 minutes before this event is 40000 or more", "f.cust_amt_60m"),
            ("the number of earlier transfers or MFS cash-outs of the same device whose amount is at least 10000 in the 60 minutes before this event is 2 or more", "f.dev_big_60m"),
            ("the number of earlier failed logins of the same device in the 30 minutes before this event is 3 or more", "f.dev_fail_30m"),
            ("the number of different customers among earlier logins or transfers of the same device in the 60 minutes before this event is 2 or more", "f.dev_people_60m"),
            ("the number of different devices among earlier logins of the same customer in the 60 minutes before this event is 2 or more", "f.devices_60m"),
            ("the number of earlier failed logins of the same customer in the 25 minutes before this event is 2 or more", "f.failed_25m"),
            ("the number of earlier failed logins of the same customer in the 20 minutes before this event is 2 or more", "f.failed_logins_20m"),
            ("the number of earlier failed logins of the same customer in the 30 minutes before this event is 2 or more", "f.failed_logins_30m"),
            ("the number of earlier failed logins of the same customer in the 60 minutes before this event is 2 or more", "f.failed_logins_60m"),
            ('the memo of the latest earlier transfer of the same account contains any of these, ignoring case: "gift"', "f.last_memo"),
            ('the memo of the latest earlier transfer or MFS cash-out of the same account contains any of these, ignoring case: "cash"', "f.last_out_memo"),
            ('the method of the latest earlier password reset of the same customer equals "CALL_CENTER"', "f.last_reset_method"),
            ("the customer's device was changed 15 minutes ago or less", "f.mins_since_device_change"),
            ("minutes since the customer's latest failed login is 10 or less", "f.mins_since_fail"),
            ("minutes since the customer's latest successful login is 5 or less", "f.mins_since_login"),
            ("minutes since the latest earlier outgoing payment (transfer, MFS cash-out, card payment or bill payment) of the same account is 3 or less", "f.mins_since_out"),
            ("minutes since the customer's latest password reset is 30 or less", "f.mins_since_reset"),
            ('the new device of the latest earlier device change of the same customer is not equal to "D-1"', "f.new_device"),
            ("the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 60 minutes before this event is 4 or more", "f.out_cnt_60m"),
            ("the sum of amounts of earlier transfers of the same account to a new payee whose first_seen is missing or null in the 90 minutes before this event is 30000 or more", "f.out_new_sum_90m"),
            ("the sum of amounts of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event, including this one, is 50000 or more", "f.out_sum_30m_inc"),
            ("the sum of amounts of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event is 50000 or more", "f.out_sum_30m"),
            ("the number of different accounts among earlier transfers to the same payee account in the 60 minutes before this event is 3 or more", "f.payers_60m"),
            ("the number of different accounts among earlier transfers to the same payee account in the 15 minutes before this event, including this one, is 2 or more", "f.senders_15m"),
            ("the number of different accounts among earlier transfers to the same payee account in the 60 minutes before this event, including this one, is 3 or more", "f.senders_to_cp_60m"),
            ("the number of earlier card payments of the same card whose amount is at most 100 in the 10 minutes before this event is 3 or more", "f.small_card_10m"),
            ("the largest amount among earlier transfers of the same account in the 60 minutes before this event is 20000 or more", "f.tr_max_60m"),
        ]
        for cond_text, expected_feat in samples:
            rule = {
                "id": "R-T",
                "priority": 1,
                "enabled": True,
                "text": f"If {cond_text}, hold it for the analysts as account takeover, and keep checking the rest.",
            }
            compiled = compile_rule_deterministic(rule)
            self.assertEqual(compiled["when"]["fact"], expected_feat, f"Failed on: {cond_text}")


class EvaluatorAndFeaturesTests(unittest.TestCase):
    def test_operator_edge_cases(self) -> None:
        self.assertFalse(eval_leaf(True, "eq", 1))
        self.assertFalse(eval_leaf(True, "neq", 1))
        self.assertFalse(eval_leaf(None, "neq", "x"))
        self.assertFalse(eval_leaf(None, "not_in", ["x"]))
        self.assertTrue(eval_leaf(None, "is_missing", None))
        self.assertTrue(eval_leaf("", "contains_any", [""]))
        self.assertTrue(eval_leaf("Dhaka", "not_in", []))
        self.assertFalse(eval_leaf("Dhaka", "in", []))
        self.assertTrue(eval_leaf("Bonus টাকা", "contains_any", ["টাকা"]))
        # Large integer > 32-bit
        self.assertTrue(eval_leaf(10**12, "gt", 10**11))


class EngineIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_night_0_exact_replay(self) -> None:
        with open(NIGHT_0_PATH, "r", encoding="utf-8") as f:
            night0 = json.load(f)

        coord = NightWatchCoordinator()
        deliveries = night0["deliveries"]

        # Send sequential deliveries, and send the OOO wave concurrently as a real network wave
        i = 0
        while i < len(deliveries):
            d = deliveries[i]
            if d["wave"] == "ooo":
                wave_items = []
                while i < len(deliveries) and deliveries[i]["wave"] == "ooo":
                    wave_items.append(deliveries[i])
                    i += 1
                tasks = [
                    coord.handle_raw_decide(json.dumps(item["event"]).encode("utf-8"))
                    for item in wave_items
                ]
                results = await asyncio.gather(*tasks)
                for item, (status, body) in zip(wave_items, results):
                    self.assertEqual(status, item["status"])
                    self.assertEqual(body, item["body"])
            else:
                status, body = await coord.handle_raw_decide(json.dumps(d["event"]).encode("utf-8"))
                self.assertEqual(status, d["status"], f"seq={d['event']['seq']}")
                if "explanation" in d["body"]:
                    # Explanation is free-form required string; check all graded fields match exactly
                    self.assertIn("explanation", body)
                    self.assertIsInstance(body["explanation"], str)
                    expected_no_exp = {k: v for k, v in d["body"].items() if k != "explanation"}
                    actual_no_exp = {k: v for k, v in body.items() if k != "explanation"}
                    self.assertEqual(actual_no_exp, expected_no_exp, f"seq={d['event']['seq']}")
                else:
                    self.assertEqual(body, d["body"], f"seq={d['event']['seq']}")
                i += 1

    async def test_validation_400_409_422_and_gap_timeout(self) -> None:
        coord = NightWatchCoordinator()

        # Malformed JSON
        st, body = await coord.handle_raw_decide(b"{bad")
        self.assertEqual((st, body), (400, {"error": "MALFORMED_JSON"}))
        st, body = await coord.handle_raw_decide(b"[1, 2]")
        self.assertEqual((st, body), (400, {"error": "MALFORMED_JSON"}))

        # Unknown session
        ev2 = _make_transfer("S-V", 2, "2026-12-10T22:35:00+06:00")
        st, body = await coord.handle_raw_decide(json.dumps(ev2).encode())
        self.assertEqual((st, body), (400, {"error": "UNKNOWN_SESSION"}))

        # Start session with bad rule -> 422, session still exists with default rules
        bad_start = _make_start(
            "S-V",
            rules={
                "version": "R-BAD",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [{"id": "R-1", "priority": 1, "enabled": True, "text": "gibberish text"}],
            },
            gap_ms=150,
        )
        st, body = await coord.handle_raw_decide(json.dumps(bad_start).encode())
        self.assertEqual((st, body), (422, {"error": "COMPILATION_FAILED"}))
        # Duplicate of 422 returns 422
        st, body = await coord.handle_raw_decide(json.dumps(bad_start).encode())
        self.assertEqual((st, body), (422, {"error": "COMPILATION_FAILED"}))

        # Unknown account
        ev_bad_acc = _make_transfer("S-V", 2, "2026-12-10T22:35:00+06:00", account_id="A-999")
        st, body = await coord.handle_raw_decide(json.dumps(ev_bad_acc).encode())
        self.assertEqual((st, body), (400, {"error": "UNKNOWN_ACCOUNT"}))

        # 400 did NOT take seq=2's turn! Valid seq=2 now succeeds
        st, body = await coord.handle_raw_decide(json.dumps(ev2).encode())
        self.assertEqual(st, 200)
        self.assertEqual(body["decision"], "APPROVE")
        self.assertEqual(body["balance_after"], 45000)

        # Payload mismatch on seq=2
        ev2_diff = _make_transfer("S-V", 2, "2026-12-10T22:35:00+06:00", amount=6000)
        st, body = await coord.handle_raw_decide(json.dumps(ev2_diff).encode())
        self.assertEqual((st, body), (409, {"error": "PAYLOAD_MISMATCH"}))

        # Drop seq=3, send seq=4 -> waits 150ms then executes
        ev4 = _make_transfer("S-V", 4, "2026-12-10T22:40:00+06:00", amount=5000)
        t0 = time.monotonic()
        st, body = await coord.handle_raw_decide(json.dumps(ev4).encode())
        elapsed = time.monotonic() - t0
        self.assertEqual(st, 200)
        self.assertGreaterEqual(elapsed, 0.12)
        self.assertEqual(body["balance_after"], 40000)

        # Late copy of dropped seq=3 -> 409 STALE_SEQ
        ev3 = _make_transfer("S-V", 3, "2026-12-10T22:38:00+06:00", amount=5000)
        st, body = await coord.handle_raw_decide(json.dumps(ev3).encode())
        self.assertEqual((st, body), (409, {"error": "STALE_SEQ"}))

    async def test_hold_capacity_verdict_internal_and_freeze(self) -> None:
        coord = NightWatchCoordinator()
        rules = {
            "version": "R-1",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-HOLD",
                    "priority": 10,
                    "enabled": True,
                    "text": "If the amount is 10000 Taka or more, hold it for the analysts as mule activity, and keep checking the rest.",
                },
                {
                    "id": "R-FREEZE",
                    "priority": 20,
                    "enabled": True,
                    "text": "If the payee is a confirmed fraudster, decline it as account takeover, freeze the account, and don't check any further rules.",
                },
            ],
        }
        start = _make_start("S-H", rules=rules, hold_cap=1)
        st, _ = await coord.handle_raw_decide(json.dumps(start).encode())
        self.assertEqual(st, 200)

        # seq 2: INTERNAL transfer 15000 from A-1 to A-2 -> HOLD (uses 1/1 capacity in hour 22)
        t2 = _make_transfer("S-H", 2, "2026-12-10T22:40:00+06:00", amount=15000, rail="INTERNAL", cp_acc="A-2")
        st, body = await coord.handle_raw_decide(json.dumps(t2).encode())
        self.assertEqual(body["decision"], "HOLD")
        self.assertEqual(body["balance_after"], 35000)
        # A-2 has NOT been credited yet (still 10000)
        self.assertEqual(coord.sessions["S-H"].accounts["A-2"], 10000)

        # seq 3: another 15000 in hour 22 -> HOLD_CAPACITY_EXCEEDED -> APPROVE
        t3 = _make_transfer("S-H", 3, "2026-12-10T22:50:00+06:00", amount=15000, cp_acc="X-BAD")
        st, body = await coord.handle_raw_decide(json.dumps(t3).encode())
        self.assertEqual(body["decision"], "APPROVE")
        self.assertEqual(body["reason_codes"], ["HOLD_CAPACITY_EXCEEDED"])
        self.assertEqual(body["matched_rules"], ["R-HOLD"])
        self.assertEqual(body["balance_after"], 20000)

        # seq 4: ANALYST_VERDICT LEGIT on seq 2 -> A-2 gets +15000 (now 25000)
        v4 = {
            "session_id": "S-H",
            "seq": 4,
            "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T22:55:00+06:00",
            "received_at": "2026-12-10T22:55:00+06:00",
            "ref_seq": 2,
            "verdict": "LEGIT",
        }
        await coord.handle_raw_decide(json.dumps(v4).encode())
        self.assertEqual(coord.sessions["S-H"].accounts["A-2"], 25000)

        # seq 5: ANALYST_VERDICT FRAUD on seq 3 (which was APPROVED!) -> marks X-BAD as confirmed_fraud!
        v5 = {
            "session_id": "S-H",
            "seq": 5,
            "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T22:56:00+06:00",
            "received_at": "2026-12-10T22:56:00+06:00",
            "ref_seq": 3,
            "verdict": "FRAUD",
        }
        await coord.handle_raw_decide(json.dumps(v5).encode())
        self.assertEqual(coord.sessions["S-H"].accounts["A-1"], 20000)  # no release since seq 3 wasn't HOLD

        # seq 6: transfer to X-BAD -> DECLINE + FREEZE!
        t6 = _make_transfer("S-H", 6, "2026-12-11T00:05:00+06:00", amount=1000, cp_acc="X-BAD")
        st, body = await coord.handle_raw_decide(json.dumps(t6).encode())
        self.assertEqual(body["decision"], "DECLINE")
        self.assertEqual(body["actions"], [{"type": "FREEZE", "account_id": "A-1"}])
        self.assertEqual(body["balance_after"], 20000)

        # seq 7: SALARY_CREDIT into frozen account A-1 -> still credited!
        s7 = {
            "session_id": "S-H",
            "seq": 7,
            "type": "SALARY_CREDIT",
            "ts": "2026-12-11T00:10:00+06:00",
            "received_at": "2026-12-11T00:10:00+06:00",
            "customer": _make_customer(),
            "account_id": "A-1",
            "amount": 5000,
            "source": "Employer",
        }
        st, body = await coord.handle_raw_decide(json.dumps(s7).encode())
        self.assertEqual(body["decision"], "APPROVE")
        self.assertEqual(body["balance_after"], 25000)

        # seq 8: money-out on frozen account -> ACCOUNT_FROZEN at step 2
        t8 = _make_transfer("S-H", 8, "2026-12-11T00:15:00+06:00", amount=100, cp_acc="X-GOOD")
        st, body = await coord.handle_raw_decide(json.dumps(t8).encode())
        self.assertEqual(body["decision"], "DECLINE")
        self.assertEqual(body["reason_codes"], ["ACCOUNT_FROZEN"])
        self.assertEqual(body["matched_rules"], [])
        self.assertNotIn("facts", body)

    async def test_rush_hour_concurrency(self) -> None:
        coord = NightWatchCoordinator()
        start = _make_start("S-RUSH", accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}])
        await coord.handle_raw_decide(json.dumps(start).encode())

        # 30 concurrent transfers of 1000 each (only 10 can succeed, 20 must get INSUFFICIENT_FUNDS!)
        events = [
            _make_transfer("S-RUSH", seq, f"2026-12-10T22:31:{seq:02d}+06:00", amount=1000)
            for seq in range(2, 32)
        ]
        # Scramble order
        scrambled = events[::-1]
        res = await asyncio.gather(
            *[coord.handle_raw_decide(json.dumps(ev).encode()) for ev in scrambled]
        )
        approved = sum(1 for _, b in res if b["decision"] == "APPROVE")
        declined = sum(1 for _, b in res if b["decision"] == "DECLINE" and b["reason_codes"] == ["INSUFFICIENT_FUNDS"])
        self.assertEqual(approved, 10)
        self.assertEqual(declined, 20)
        self.assertEqual(coord.sessions["S-RUSH"].accounts["A-1"], 0)


class HttpServerIntegrationTests(unittest.TestCase):
    def test_http_health_and_night_0(self) -> None:
        with open(NIGHT_0_PATH, "r", encoding="utf-8") as f:
            night0 = json.load(f)

        ready = threading.Event()
        port_holder: list[int] = []
        loop_holder: list[asyncio.AbstractEventLoop] = []

        def _run() -> None:
            async def _main() -> None:
                app = make_app()
                sockets = tornado.netutil.bind_sockets(0, "127.0.0.1")
                port_holder.append(sockets[0].getsockname()[1])
                server = tornado.httpserver.HTTPServer(app)
                server.add_sockets(sockets)
                loop_holder.append(asyncio.get_running_loop())
                ready.set()
                await asyncio.Event().wait()

            try:
                asyncio.run(_main())
            except Exception:
                pass

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        ready.wait(timeout=5)
        base = f"http://127.0.0.1:{port_holder[0]}"

        with httpx.Client(base_url=base, timeout=5.0) as client:
            r = client.get("/health")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), {"status": "ok"})

            for d in night0["deliveries"]:
                resp = client.post("/decide", json=d["event"])
                self.assertEqual(resp.status_code, d["status"])
                body = resp.json()
                expected = d["body"]
                if "explanation" in expected:
                    self.assertIn("explanation", body)
                    self.assertEqual(
                        {k: v for k, v in body.items() if k != "explanation"},
                        {k: v for k, v in expected.items() if k != "explanation"},
                    )
                else:
                    self.assertEqual(body, expected)


if __name__ == "__main__":
    unittest.main()
