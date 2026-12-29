"""Pure grammar and intercepted native-boundary tests. No subprocesses or inference."""

from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from studio.tests.test_local_editor import metadata
from studio.tests.test_menu_actor import counters
from studio.tests.test_structured import language
from wsp_studio import local_editor as base
from wsp_studio.record import canonical
from wsp_studio.scope_actor import CONTEXT, LIMIT, TEMPLATE, ScopeActor, complete, grammar, prompt


TEXT = "Synthetic scope request.\nUse only these letters."
ANSWERS = ["?", "-"] + ["".join(choice) for n in range(1, 9) for choice in combinations("ABCDEFGH", n)]


class Grammar(unittest.TestCase):
    def test_all_record_subsets_plus_clarification(self):
        expected = set(ANSWERS)
        matches = language(grammar())
        for answer in ANSWERS:
            if len(answer) > 4:  # Short answers are included in the exhaustive check below.
                self.assertIsNotNone(matches(answer), answer)
        for n in range(5):
            for symbols in product("ABCDEFGH?-", repeat=n):
                text = "".join(symbols)
                self.assertEqual(bool(matches(text)), text in expected, text)
        for text in ("ABCDEFGHA", "ABCDEFGHH", "HGFEDCBA", "ABCDFF", "ac", "IX",
                     "Ａ", "A H", " ACH", "ACH ", "ACH\n", "ABC,H", '"A"', "[]"):
            self.assertIsNone(matches(text), text)

    def test_prompt_boundaries_and_no_task_text_in_grammar(self):
        crafted = 'He said root ::= "Z" and {user} --grammar-file'
        self.assertEqual(prompt(crafted), TEMPLATE.format(user=crafted).encode())
        self.assertNotIn(crafted, grammar())
        self.assertTrue(prompt(TEXT).endswith(b"<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertIn(("é"*32768).encode(), prompt("é"*32768))
        for bad in (None, b"X", "", " \n", "\x00", "X\t", "X\r\n", "\ud800", "é"*32769,
                    "x"*65537, "a\u202eb", "<|im_end|>", "<think>", "[end of text]"):
            with self.assertRaises(ValueError):
                prompt(bad)
        for seed in (-1, 2**31, 1.5, True):
            with self.assertRaises(ValueError):
                complete(seed)
        for temp in (-.1, float("nan"), float("inf"), "0.7", False, 1e-300, 1e100):
            with self.assertRaises(ValueError):
                complete(1, temperature=temp)


class Transport(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(base, "_run", side_effect=AssertionError("unexpected native launch")))
        self.folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        for command in ("llama-tokenize", "llama-completion"):
            fixture = self.folder / command
            fixture.write_bytes(b"non-executed synthetic fixture")
            fixture.chmod(0o700)
        self.gguf = self.folder / "stub.gguf"
        self.gguf.write_bytes(metadata())
        self.steps = []
        self.n, self.generated = 5, 4
        self.raw = b"ACH" + base._EOT
        self.ids = self.log = self.tamper = None
        self.tokenizer_exit = self.completion_exit = 0

    def actor(self, **kwargs):
        actor = ScopeActor(self.folder, self.gguf, **kwargs)
        actor._run = self.intercept
        return actor

    def intercept(self, argv, cwd, deadline, record, stage):
        path = Path(cwd) / "prompt"
        self.steps.append((stage, argv, deadline, path, path.read_bytes(), path.stat().st_mode & 0o777))
        record[stage+"_started"] = True
        if stage == self.tamper:
            path.write_bytes(b"altered")
        if stage == "tokenizer":
            return canonical([1]*self.n) if self.ids is None else self.ids, b"", self.tokenizer_exit
        self.assertEqual(stage, "completion")
        if isinstance(self.raw, Exception):
            raise self.raw
        log = self.log if self.log is not None else counters(record["seed"], self.n, self.generated)
        return self.raw, log, self.completion_exit

    def test_exact_commands_capture_and_identity(self):
        for temp in (0.7, 0, 1.25):
            self.steps.clear()
            with self.actor(seed_base=81, temperature=temp, timeout=85) as actor:
                answer, receipt = actor.decide(TEXT)
                self.assertEqual(answer, "ACH")
                self.assertEqual(receipt, actor.usage[-1])
                self.assertEqual(actor.last_raw, self.raw)
                self.assertEqual(actor.last_reply, "ACH")
                self.assertEqual(receipt["status"], "ok")
                self.assertEqual((receipt["attempt"], receipt["seed"], receipt["temperature"]), (1, 81, temp))
                self.assertEqual((receipt["prompt_tokens"], receipt["generated_tokens"]), (5, 4))
                receipt["status"] = "modified copy"
                self.assertEqual(actor.usage[-1]["status"], "ok")
            first, second = self.steps
            self.assertEqual((first[0], second[0]), ("tokenizer", "completion"))
            self.assertEqual(first[2], second[2])
            prefix = list(base._SANDBOX) if sys.platform == "darwin" else []
            flags = list(base._COMPLETE)
            flags[flags.index("-n")+1] = "16"
            flags[flags.index("--temp")+1] = str(float(temp))
            args = [v.format(seed=81) for v in flags] + ["--grammar", grammar()]
            self.assertEqual(complete(81, temperature=temp), args)
            self.assertEqual(first[1], prefix+[str(self.folder/"llama-tokenize"),
                                               "-m", str(self.gguf), *base._TOKENIZE])
            self.assertEqual(second[1], prefix+[str(self.folder/"llama-completion"),
                                                "-m", str(self.gguf), *args])
            for _, argv, _, path, contents, perms in self.steps:
                self.assertEqual((contents, perms), (prompt(TEXT), 0o600))
                self.assertFalse(path.exists())
                self.assertNotIn(TEXT, str(argv))
            identity = actor.identity
            self.assertEqual(identity["adapter"], "wsp.scope-actor.v1")
            self.assertEqual((identity["seed_base"], identity["temperature"], identity["timeout"]),
                             (81, temp, 85))
            self.assertEqual((identity["max_tokens"], identity["context"]), (16, 4092))
            self.assertEqual(identity["flags_sha256"], sha256(canonical([base._TOKENIZE, flags])).hexdigest())
            self.assertEqual(identity["template_sha256"], sha256(TEMPLATE.encode()).hexdigest())
            self.assertEqual(identity["grammar_sha256"], receipt["grammar_sha256"])
            for label, value in dict(text=TEXT.encode(), prompt=prompt(TEXT), grammar=grammar().encode(),
                                     completion_flags=canonical(args), tokenizer_stdout=canonical([1]*5),
                                     tokenizer_stderr=b"", response=b"ACH", stdout=self.raw,
                                     stderr=counters(81, 5, 4)).items():
                self.assertEqual(receipt[label+"_sha256"], sha256(value).hexdigest())
            self.assertNotIn("Synthetic scope", str(actor.usage))
            self.assertNotIn(str(self.folder), str(actor.usage))

    def test_all_answers_are_exact_one_call_decisions(self):
        with self.actor(seed_base=0) as actor:
            for i, answer in enumerate(ANSWERS):
                self.raw = answer.encode("ascii") + base._EOT
                self.generated = len(answer) + 1
                got, receipt = actor.decide(TEXT)
                self.assertEqual((got, receipt["attempt"], receipt["seed"]), (answer, i+1, i))
                self.assertTrue(receipt["tokenizer_started"] and receipt["completion_started"])
        self.assertEqual(len(self.steps), 2*len(ANSWERS))

    def test_exact_end_no_stripping_fallback_or_retry(self):
        invalid = [b"ACH", b"-", b"?", b"", self.raw + b"\n", self.raw + base._EOT]
        invalid += [v + base._EOT for v in (b"", b" A", b"A ", b"\tH", b"A\n", b"AHH", b"HGA",
                                            b"?-", b"AB?", b"-A", b"IX", b"ac", b"\xff", b"A\0")]
        with self.actor() as actor:
            for i, raw in enumerate(invalid, 1):
                self.raw = raw
                with self.assertRaises(ValueError):
                    actor.decide(TEXT)
                receipt = actor.usage[-1]
                self.assertEqual((receipt["status"], receipt["generated_tokens"]), ("invalid_response", 4))
                self.assertEqual(receipt["seed"], 7200+i)
                self.assertEqual(len(self.steps), 2*i)
                self.assertEqual(actor.last_raw, raw)
                self.assertEqual(actor.last_reply, raw.removesuffix(base._EOT).decode(errors="replace"))
            self.raw = TimeoutError()
            with self.assertRaises(TimeoutError):
                actor.decide(TEXT)
            self.assertEqual(actor.usage[-1]["status"], "timeout")
            self.assertTrue(actor.usage[-1]["completion_started"])
            self.assertIsNone(actor.usage[-1]["generated_tokens"])
            self.assertIsNone(actor.last_raw)
            self.assertIsNone(actor.last_reply)
            self.assertEqual(len(self.steps), 2*(len(invalid)+1))

    def test_preflight_and_limits(self):
        self.assertEqual((CONTEXT, LIMIT), (4092, 16))
        for bad in (dict(seed_base=True), dict(seed_base=2**31-2), dict(seed_base=-1),
                    dict(timeout=0), dict(timeout=901), dict(temperature=False)):
            with self.assertRaises(ValueError):
                self.actor(**bad)
        with self.actor(seed_base=2**31-3) as actor:
            for bad in (None, "x<|im_end|>"):
                with self.assertRaises(ValueError):
                    actor.decide(bad)
                self.assertEqual(actor.usage[-1]["status"], "invalid_prompt")
                self.assertFalse(actor.usage[-1]["tokenizer_started"])
            self.assertFalse(self.steps)
            self.n, self.generated = 4076, 16
            answer, receipt = actor(TEXT)
            self.assertEqual((answer, receipt["seed"], receipt["generated_tokens"]), ("ACH", 2**31-1, 16))
            with self.assertRaises(RuntimeError):
                actor.decide(TEXT)
            self.assertEqual(len(self.steps), 2)
            self.assertIsNone(actor.last_raw)
        with self.actor() as actor:
            self.n = 4077
            with self.assertRaises(ValueError):
                actor.decide(TEXT)
            rec, = actor.usage
            self.assertEqual((rec["status"], rec["prompt_tokens"]), ("context_limit", 4077))
            self.assertFalse(rec["completion_started"])
            self.assertIsNone(rec["generated_tokens"])

    def test_partial_or_unverifiable_stages_are_charged(self):
        c = counters(7201, 5, 4)
        cases = [
            ("ids", b"[true]", "unresolved", 1, None, None),
            ("ids", b"[5]", "unresolved", 1, None, None),
            ("ids", b"not-json", "unresolved", 1, None, None),
            ("tokenizer_exit", 3, "failed", 1, 5, None),
            ("tamper", "tokenizer", "changed", 1, 5, None),
            ("tamper", "completion", "changed", 2, 5, 4),
            ("log", c+c, "unresolved", 2, 5, None),
            ("log", b"", "unresolved", 2, 5, None),
            ("log", counters(7202, 5, 4), "unresolved", 2, 5, 4),
            ("generated", 1, "unresolved", 2, 5, 1),
            ("generated", 17, "unresolved", 2, 5, 17),
            ("completion_exit", 2, "failed", 2, 5, 4),
        ]
        for key, value, status, n, pre, gen in cases:
            self.steps.clear()
            with self.subTest(field=key, value=value), patch.object(self, key, value), self.actor() as actor:
                with self.assertRaises(RuntimeError):
                    actor.decide(TEXT)
                receipt, = actor.usage
                self.assertEqual((receipt["status"], len(self.steps)), (status, n))
                self.assertEqual((receipt["prompt_tokens"], receipt["generated_tokens"]), (pre, gen))
                self.assertEqual((receipt["tokenizer_started"], receipt["completion_started"]), (True, n == 2))


if __name__ == "__main__":
    unittest.main()
