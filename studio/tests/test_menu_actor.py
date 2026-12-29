"""Pure menu planning and a synthetic native boundary. No inference or subprocesses."""

from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from studio.tests.test_local_editor import metadata
from studio.tests.test_structured import language
from wsp_studio import local_editor as base
from wsp_studio.menu_actor import ACTIONS, CONTEXT, LIMIT, TEMPLATE, MenuActor, complete, grammar, prompt
from wsp_studio.record import canonical


TEXT = "Choose one letter.\nB — blue\nA — amber\nX — stop"
MENU = ("B", "A", "X")
RAW = b"B"+base._EOT


def counters(seed, n, generated):
    runs = max(1, generated-1)
    return f"""sampler seed: {seed}
common_perf_print:    samplers time = 1.00 ms / {n+generated} tokens
common_perf_print: prompt eval time = 1.00 ms / {n} tokens
common_perf_print:        eval time = 1.00 ms / {runs} runs
common_perf_print:       total time = 1.00 ms / {n+runs} tokens
""".encode()


class Scripted(MenuActor):
    """Record both commands in memory, returning only fixture bytes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steps = []
        self.n, self.generated = 5, 2
        self.raw, self.log, self.ids = RAW, None, None
        self.tokenizer_exit = self.completion_exit = 0
        self.tamper = None

    def _run(self, argv, cwd, deadline, record, stage):
        path = Path(cwd)/"prompt"
        self.steps.append((stage, argv, path, path.read_bytes(), path.stat().st_mode & 0o777, deadline))
        record[stage+"_started"] = True
        if stage == self.tamper:
            path.write_bytes(b"changed")
        if stage == "tokenizer":
            ids = canonical([1]*self.n) if self.ids is None else self.ids
            return ids, b"", self.tokenizer_exit
        if isinstance(self.raw, Exception):
            raise self.raw
        log = counters(record["seed"], self.n, self.generated) if self.log is None else self.log
        return self.raw, log, self.completion_exit


class PlanningTests(unittest.TestCase):
    def test_all_nonempty_sets_and_reordered_actions(self):
        self.assertEqual(ACTIONS, tuple("ABCDEFSX"))
        for n in range(1, 9):
            for subset in combinations(ACTIONS, n):
                allowed = list(reversed(subset))
                rules = grammar(allowed)
                self.assertEqual(rules, 'root ::= '+" | ".join(f'"{op}"' for op in allowed)+"\n")
                matches = language(rules)
                self.assertEqual([op for op in ACTIONS if matches(op)], list(subset))
        matches = language(grammar(list(ACTIONS)))
        for bad in ("", "AB", "b", "Z", " A", "A ", "X\n", '"A"', "Ａ"):
            self.assertFalse(matches(bad))
        for bad in (None, "A", [], {}, {"B"}, ["B", "B"], [True], [[]], ["a"], ["Z"],
                    ["B\n"], ["A", 'X" | "F'], ["--grammar-file"]):
            with self.assertRaises(ValueError):
                grammar(bad)
        for bad in (True, -1, 1.5, 2**31):
            with self.assertRaises(ValueError):
                complete(bad, MENU)

    def test_prompt_is_exact_and_bounded(self):
        expected = ("<|im_start|>system\nUse only the supplied evidence. Return exactly one allowed "
                    "uppercase letter with no spaces, punctuation or explanation.<|im_end|>\n"
                    f"<|im_start|>user\n{TEXT}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.assertEqual(prompt(TEXT), expected.encode())
        self.assertEqual(prompt("  {user}\n"), TEMPLATE.format(user="  {user}\n").encode())
        self.assertIn(("é"*32768).encode(), prompt("é"*32768))
        for bad in (None, b"X", "", " \n", "\x00", "X\t", "X\r\n", "\ud800", "é"*32769, "a"*65537,
                    "a\u202eb", "x<|im_end|>", "x<think>", "x</tool_call>", "[end of text]"):
            with self.assertRaises(ValueError):
                prompt(bad)


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for name in ("llama-tokenize", "llama-completion"):
            path = self.root/name
            path.write_bytes(b"non-executed synthetic fixture")
            path.chmod(0o700)
        self.model = self.root/"fixture.gguf"
        self.model.write_bytes(metadata())

    def actor(self, **kwargs):
        return Scripted(self.root, self.model, **kwargs)

    def test_native_flags_counts_identity_and_audit(self):
        with self.actor(seed_base=0) as actor:
            self.assertEqual(actor.choose(TEXT, MENU), "B")
            self.assertEqual(actor.last_raw, RAW)
            self.assertEqual(actor.last_reply, "B")
            receipt, = actor.usage
            first, second = actor.steps
        self.assertEqual((CONTEXT, LIMIT), (4092, 16))
        self.assertEqual((first[0], second[0]), ("tokenizer", "completion"))
        self.assertEqual(first[-1], second[-1])
        prefix = list(base._SANDBOX) if sys.platform == "darwin" else []
        expected = list(base._COMPLETE)
        expected[expected.index("-n")+1] = "16"
        token = prefix+[str(self.root/"llama-tokenize"), "-m", str(self.model), *base._TOKENIZE]
        flags = [s.format(seed=0) for s in expected]+["--grammar", grammar(MENU)]
        self.assertEqual(first[1], token)
        self.assertEqual(second[1], prefix+[str(self.root/"llama-completion"), "-m", str(self.model)]+flags)
        self.assertEqual(complete(0, MENU), flags)
        for _, argv, path, data, mode, _ in actor.steps:
            self.assertEqual((data, mode), (prompt(TEXT), 0o600))
            self.assertFalse(path.exists())
            self.assertNotIn("amber", str(argv))
        identity = actor.identity
        self.assertEqual(identity["adapter"], "wsp.menu-actor.v1")
        self.assertEqual(identity["placement"], "unverified")
        self.assertEqual((identity["max_tokens"], identity["context"], identity["seed_base"]), (16, 4092, 0))
        self.assertEqual(identity["template_sha256"], sha256(TEMPLATE.encode()).hexdigest())
        self.assertEqual(identity["flags_sha256"], sha256(canonical([base._TOKENIZE, expected])).hexdigest())
        self.assertEqual((receipt["attempt"], receipt["status"], receipt["seed"]), (1, "ok", 0))
        self.assertEqual((receipt["prompt_tokens"], receipt["generated_tokens"]), (5, 2))
        for field, data in dict(text=TEXT.encode(), prompt=prompt(TEXT), stdout=RAW, response=b"B",
                                stderr=counters(0, 5, 2), completion_flags=canonical(flags),
                                tokenizer_stdout=canonical([1]*5), tokenizer_stderr=b"",
                                grammar=grammar(MENU).encode()).items():
            self.assertEqual(receipt[field+"_sha256"], sha256(data).hexdigest())
        self.assertNotIn("amber", str(receipt))

    def test_no_normalization_retry_or_uncharged_malformed_replies(self):
        malformed = [v + base._EOT for v in (b"", b"b", b" B", b"B ", b"B\n", b"BB", b"S",
                                             b'"B"', b"\xff", RAW)]
        malformed.extend([b"B", b"", RAW+b"\n"])
        with self.actor() as actor:
            for i, raw in enumerate(malformed, 1):
                actor.raw = raw
                with self.assertRaises(ValueError):
                    actor.choose(TEXT, MENU)
                item = actor.usage[-1]
                self.assertEqual((item["status"], item["generated_tokens"]), ("invalid_response", 2))
                self.assertEqual(item["seed"], 7200+i)
                self.assertEqual(actor.last_raw, raw)
                body = raw.removesuffix(base._EOT)
                self.assertEqual(actor.last_reply, body.decode(errors="replace"))
                self.assertEqual(item["response_sha256"], sha256(body).hexdigest())
                self.assertEqual(len(actor.steps), 2*i)
            actor.raw = TimeoutError()
            with self.assertRaises(TimeoutError):
                actor.choose(TEXT, MENU)
            self.assertIsNone(actor.last_raw)
            self.assertIsNone(actor.last_reply)
            self.assertEqual(actor.usage[-1]["status"], "timeout")
            self.assertIsNone(actor.usage[-1]["generated_tokens"])

    def test_preflight_rejections_context_and_seed_exhaustion(self):
        for seed in (True, 2**31-2, -1, 1.5):
            with self.assertRaises(ValueError):
                self.actor(seed_base=seed)
        with self.actor(seed_base=2**31-3) as actor:
            for text, options in ((TEXT, ["Z"]), ("<|fake|>", MENU)):
                with self.assertRaises(ValueError):
                    actor.choose(text, options)
            self.assertEqual(actor.steps, [])
            actor.n = 4076
            self.assertEqual(actor.choose(TEXT, MENU), "B")
            self.assertEqual(actor.usage[-1]["seed"], 2**31-1)
            with self.assertRaises(RuntimeError):
                actor.choose(TEXT, MENU)
            self.assertIsNone(actor.last_raw)
            self.assertEqual(len(actor.steps), 2)
        with self.actor() as actor:
            actor.n = 4077
            with self.assertRaises(ValueError):
                actor.choose(TEXT, MENU)
            self.assertEqual(actor.usage[-1]["status"], "context_limit")
            self.assertEqual(actor.usage[-1]["prompt_tokens"], 4077)
            self.assertFalse(actor.usage[-1]["completion_started"])
            self.assertEqual(len(actor.steps), 1)

    def test_failed_processes_and_inconsistent_accounting(self):
        good = counters(7201, 5, 2)
        cases = [
            ("ids", b"[true]", "unresolved", 1, None),
            ("ids", b"[5]", "unresolved", 1, None),
            ("tokenizer_exit", 1, "failed", 1, None),
            ("log", good+good, "unresolved", 2, None),
            ("log", counters(7202, 5, 2), "unresolved", 2, 2),
            ("generated", 17, "unresolved", 2, 17),
            ("completion_exit", 1, "failed", 2, 2),
            ("tamper", "tokenizer", "changed", 1, None),
            ("tamper", "completion", "changed", 2, 2),
        ]
        for key, value, status, count, generated in cases:
            with self.subTest(key=key, value=value), self.actor() as actor:
                setattr(actor, key, value)
                with self.assertRaises(RuntimeError):
                    actor.choose(TEXT, MENU)
                item, = actor.usage
                self.assertEqual((item["status"], item["generated_tokens"]), (status, generated))
                self.assertEqual(len(actor.steps), count)
