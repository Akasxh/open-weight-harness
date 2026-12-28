"""Synthetic tests for receipt-bound, no-repeat choices."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from hashlib import sha256
from threading import Barrier
import unittest

from wsp_studio.choices import ChoiceMenu, ChoicePacket
from wsp_studio.record import canonical


PARENT = "01" * 32
FIRST = {"ids": ["L01", "L11"]}


def data():
    return {"L11": {"features": [3, 1], "text": "original evidence"},
            "L01": 0.25, "L21": None, "L03": True, "L15": ["a", "b"]}


def menu():
    return ChoiceMenu(data(), picks=2, turns=2, parent=PARENT)


class ChoiceTests(unittest.TestCase):
    def test_ordered_public_snapshot(self):
        evidence = data()
        m = ChoiceMenu(evidence, picks=2, turns=2, parent=PARENT)
        p = m.packet()
        self.assertIsInstance(p, ChoicePacket)
        self.assertEqual(p.legal_ids, tuple(evidence))
        self.assertEqual((p.turn, p.picks, p.remaining_turns, p.remaining_picks), (1, 2, 2, 4))
        body = p.as_dict()
        self.assertEqual(body["candidates"], [[k, v] for k, v in evidence.items()])
        self.assertEqual(body["format"], {"ids": ["<ID>", "<ID>"]})
        self.assertEqual(body["history"], [])
        self.assertEqual(p.canonical(), canonical(body))
        self.assertNotIn(PARENT.encode(), p.canonical())
        self.assertNotIn(p.receipt.encode(), p.canonical())
        self.assertEqual(p.receipt, sha256(canonical(["wsp.choices.v1", PARENT, "packet", body])).hexdigest())
        evidence["L11"]["features"].append(999)
        body["candidates"][0][1]["features"].clear()
        self.assertEqual(p.as_dict()["candidates"][0][1]["features"], [3, 1])
        self.assertEqual(p, m.packet())
        self.assertEqual(m.turns_spent, 0)
        with self.assertRaises(FrozenInstanceError):
            p.turn = 3

    def test_feedback_alignment_and_terminal_state(self):
        m = menu()
        with self.assertRaises(RuntimeError):
            m.observe({})
        p = m.packet()
        ids = m.select(b'{"ids":["L01","L11"]}', expected=p.receipt)
        self.assertEqual(ids, ("L01", "L11"))
        self.assertEqual(m.pending, ids)
        self.assertFalse(m.closed)
        with self.assertRaises(RuntimeError):
            m.packet()
        with self.assertRaises(RuntimeError):
            m.select({"ids": ["L21", "L03"]}, expected=p.receipt)
        self.assertEqual(m.turns_spent, 1)
        outcome = {"L11": {"keep": [True]}, "L01": None}
        head = m.observe(outcome)
        outcome["L11"]["keep"].clear()
        second = m.packet()
        self.assertEqual(second.legal_ids, ("L21", "L03", "L15"))
        self.assertEqual((second.turn, second.remaining_turns, second.remaining_picks), (2, 1, 2))
        self.assertNotIn(b"original evidence", second.canonical())
        entry = {"turn": 1, "results": [["L01", None], ["L11", {"keep": [True]}]]}
        self.assertEqual(second.as_dict()["history"], [entry])
        self.assertEqual(head, sha256(canonical(["wsp.choices.v1", p.receipt, "feedback", entry])).hexdigest())
        bound = ["wsp.choices.v1", head, "packet", second.as_dict()]
        self.assertEqual(second.receipt, sha256(canonical(bound)).hexdigest())
        m.select({"ids": ["L03", "L15"]}, expected=second.receipt)
        self.assertFalse(m.closed)
        self.assertEqual(m.turns_spent, 2)
        final = m.observe({"L15": 1, "L03": 0})
        self.assertRegex(final, "^[a-f0-9]{64}$")
        self.assertTrue(m.closed)
        with self.assertRaises(RuntimeError):
            m.observe({"L03": 1})
        with self.assertRaises(RuntimeError):
            m.packet()

    def test_prior_menu_selection_and_feedback_all_bind_next_receipt(self):
        def second(*, evidence=None, parent=PARENT, reverse=False, response=FIRST, result=1):
            m = ChoiceMenu(evidence or data(), picks=2, turns=2, parent=parent)
            m.select(response, expected=m.packet().receipt)
            values = {"L11": result, "L01": False}
            m.observe(dict(reversed(values.items())) if reverse else values)
            return m.packet()

        a = second()
        self.assertEqual(a, second(reverse=True))
        b = second(evidence={**data(), "L01": 10})
        self.assertEqual(a.canonical(), b.canonical())  # The changed evidence was removed.
        for alt in (b, second(parent="0"*64), second(result=0),
                    second(response={"ids": ["L11", "L01"]}), second(evidence=dict(reversed(data().items())))):
            self.assertNotEqual(a.receipt, alt.receipt)

    def test_rejection_spends_turn_and_never_reopens(self):
        bad = ["", "[]", b"\xff", "{} {}", '{"ids":["L01","L11"],"ids":["L01","L11"]}',
               '{"ids":["L01","L11"],"\\u0069ds":["L01","L11"]}', '{"ids":["L01",NaN]}',
               '{"ids":["L01",1e999]}', 'Here: {"ids":["L01","L11"]}',
               None, 1, [], {}, {**FIRST, "receipt": PARENT}, {"ids": ("L01", "L11")}, {"ids": "L01,L11"}]
        bad += [{"ids": v} for v in ([], ["L11"], ["L21", "L03", "L15"],
                                     ["L01", "L01"], ["L01", "missing"], ["L01", "l11"],
                                     [" L01", "L11"], [1, "L01"], [False, "L01"], [{}, "L11"])]
        for response in bad:
            with self.subTest(response=response):
                m = menu()
                receipt = m.packet().receipt
                with self.assertRaises(ValueError):
                    m.select(response, expected=receipt)
                self.assertTrue(m.closed)
                self.assertEqual((m.pending, m.turns_spent), ((), 1))
                with self.assertRaises(RuntimeError):
                    m.select(FIRST, expected=receipt)
                with self.assertRaises(RuntimeError):
                    m.packet()
                with self.assertRaises(RuntimeError):
                    m.observe({})

    def test_stale_missing_parent_or_already_observed_id_closes(self):
        for mode in ("stale", "missing", "other", "used"):
            with self.subTest(mode=mode):
                m = menu()
                first = m.packet().receipt
                m.select('{"ids":["L11","L01"]}', expected=first)
                m.observe({"L11": 0, "L01": 1})
                kwargs = {"stale": {"expected": first}, "missing": {},
                          "other": {"expected": PARENT}, "used": {"expected": m.packet().receipt}}[mode]
                reply = {"ids": ["L01" if mode == "used" else "L03", "L21"]}
                with self.assertRaises(ValueError):
                    m.select(reply, **kwargs)
                self.assertTrue(m.closed)
                self.assertEqual(m.turns_spent, 2)

    def test_invalid_feedback_fails_closed(self):
        for results in (None, [], {"L11": True}, {"L11": 1, "L03": 0},
                        {"L11": 0, "L01": 1, "L15": None}, {"L11": {"bad": float("nan")}, "L01": True}):
            with self.subTest(results=results):
                m = menu()
                m.select(FIRST, expected=m.packet().receipt)
                with self.assertRaises(ValueError):
                    m.observe(results)
                self.assertTrue(m.closed)
                self.assertEqual((m.turns_spent, m.pending), (1, ()))
                with self.assertRaises(RuntimeError):
                    m.observe({"L11": 0, "L01": True})

    def test_setup_checks(self):
        for picks, turns in ((True, 1), (1, False), (1, 2.0), (0, 2), (1, -1), (2, 3)):
            with self.assertRaises(ValueError):
                ChoiceMenu(data(), picks=picks, turns=turns, parent=PARENT)
        for parent in (None, "a"*63, "A"*64, "z"*64, "1"*64 + "\n"):
            with self.assertRaises(ValueError):
                ChoiceMenu(data(), picks=1, turns=1, parent=parent)

        class Duplicate(dict):
            def items(self):
                return [("L01", 0), ("L01", 1)]

        cycle = []
        cycle.append(cycle)
        bad = [Duplicate(), None, {}, [], {"": 0}, {"x"*97: 1}, {"bad id": 0}, {1: 1}]
        bad += [{"id": x} for x in (cycle, b"x", {1: "bad"}, (1,), [float("inf")], object())]
        for evidence in bad:
            with self.assertRaises(ValueError):
                ChoiceMenu(evidence, picks=1, turns=1, parent=PARENT)

    def test_full_history_across_three_turns(self):
        m = ChoiceMenu(data(), picks=1, turns=3, parent=PARENT)
        for index, key in enumerate(("L15", "L21", "L11")):
            p = m.packet()
            self.assertEqual(p.remaining_picks, 3 - index)
            self.assertEqual(p.as_dict()["history"], [
                {"turn": j+1, "results": [[k, {"value": j}]]}
                for j, k in enumerate(("L15", "L21")[:index])])
            self.assertEqual(m.select({"ids": [key]}, expected=p.receipt), (key,))
            m.observe({key: {"value": index}})
        self.assertTrue(m.closed)

    def test_concurrent_submissions_consume_exactly_one_turn(self):
        m = menu()
        p = m.packet()
        start = Barrier(2)

        def submit(ids):
            start.wait(timeout=5)
            try:
                return m.select({"ids": ids}, expected=p.receipt)
            except RuntimeError:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(submit, ids) for ids in (["L01", "L11"], ["L15", "L21"])]
            results = [c.result(timeout=10) for c in calls]
        self.assertEqual(results.count(None), 1)
        self.assertIn(m.pending, results)
        self.assertEqual(m.turns_spent, 1)
        m.observe({key: 1 for key in m.pending})
        self.assertEqual(m.packet().turn, 2)
