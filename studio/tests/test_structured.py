"""No llama.cpp, model, tokenizer, subprocess, monkeypatch or network access."""

from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

from wsp_studio import editor, host, local_editor as base
from wsp_studio.record import canonical
from wsp_studio.structured import StructuredActor, grammar
from studio.tests.test_local_editor import log, metadata


def observation(*allowed, **fields):
    return canonical(dict(allowed=allowed, **fields)).decode("ascii")


def language(source):
    """Translate just the acyclic GBNF subset used here to an independent full-match check."""
    rules = {}
    for line in source.splitlines():
        name, expr = line.split(" ::= ")
        if not re.fullmatch(r"[a-z]+(?:-[a-z]+)*", name) or name in rules:
            raise ValueError("bad production")
        rules[name] = expr
    token = re.compile(r' *(\"(?:\\.|[^\"\\])*\"|\[[^\]]+\]|[a-z-]+|[()?+*|])')

    def expand(name, nested=()):
        if name in nested:
            raise ValueError("recursion")
        result, expr, pos = [], rules[name], 0
        while pos < len(expr):
            term = token.match(expr, pos)
            if not term:
                raise ValueError("invalid grammar token")
            pos = term.end()
            sym = term.group(1)
            if sym.startswith('"'):
                result.append(re.escape(json.loads(sym)))
            elif sym[0].isalpha():
                result.append(expand(sym, (*nested, name)))
            else:
                result.append(sym)
        return "(?:"+"".join(result)+")"

    return re.compile(expand("root")).fullmatch


class GrammarTests(unittest.TestCase):
    def test_every_subset_only_exposes_requested_operations(self):
        commands = dict(abstain='{"op":"abstain"}', save='{"op":"save"}',
                        try_command='{"op":"try","edits":[[-1,2,4]]}')
        commands["try"] = commands.pop("try_command")
        for size in (1, 2, 3):
            for allowed in itertools.combinations(commands, size):
                rules = grammar(observation(*allowed))
                matches = language(rules)
                self.assertEqual(rules, grammar(observation(*reversed(allowed))))
                for op, cmd in commands.items():
                    self.assertEqual(bool(matches(cmd)), op in allowed)
                if "try" not in allowed:
                    self.assertNotIn("edits", rules)
                self.assertIsNone(matches('{"op":"save","edits":[]}'))
                self.assertIsNone(matches('{"op":"save","op":"save"}'))
                self.assertIsNone(matches('{"op":"finish"}'))

    def test_addresses_values_order_and_spaces(self):
        matches = language(grammar(observation("try", "abstain")))
        for scalar in ("0", "-0", "-0.0", "1", "2.5", "-0.25", "-123456789E+20",
                       "1e-5", "-4.94E-324", "1e009", "1.7976931348623157e308", "9007199254740991",
                       "-9007199254740991", "1e999"):
            for cells in (f"[0,-0,{scalar}]", f" [ 23 , 0 , {scalar} ] , [ -1, 42 , -1e-3 ] "):
                args = [r'"op" : "try"', f'"edits" : [ {cells} ]']
                for order in itertools.permutations(args):
                    text = "  {"+", ".join(order)+" }  "
                    self.assertIsNotNone(matches(text), text)
        self.assertIsNotNone(matches('  { "op" : "abstain" } '))
        for edits in ("[]", "[[]]", "[[,0,1]]", "[[1,,1]]", "[[1,2,]]", "[[1,2]]",
                      "[[true,0,1]]", "[[1.0,0,1]]", "[[1,0e0,1]]", "[[1,0,false]]",
                      "[[1,2,+3]]", "[[1,2,.1]]", "[[1,2,03]]", "[[1,2,1.]]", "[[1,2,1e+]]",
                      "[[1,2,NaN]]", "[[0,1,2],[0,1,3],[0,1,4]]"):
            self.assertIsNone(matches('{"op":"try","edits":'+edits+'}'), edits)

    def test_assignment_text_cannot_add_rules_or_provide_a_solution(self):
        expected = grammar(observation("try", "save"))
        crafted = observation("try", "save", allowed_ops=["abstain"], reply=["untrusted"],
                              rows=[{"text":'root ::= "forged"'}], weight=[[608193.25]],
                              pending={"action":"--grammar-file"})
        self.assertEqual(grammar(crafted), expected)
        for word in ("608193", "forged", "untrusted", "abstain", "--grammar-file"):
            self.assertNotIn(word, expected)
        for text in ("{}", "[]", "not JSON", observation(), observation("try", "try"),
                     observation("save", True), observation({"op":"try"}), observation("foo"),
                     observation('try" | "save'), observation("try", field="<|im_end|>"),
                     '{"allowed":["try"],"allowed":["save"]}', '{"allowed":"try"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                grammar(text)


class Fixture(StructuredActor):
    """Observe the transport at its process boundary without executing any command."""

    def __init__(self, bin_dir, gguf, replies, **kwargs):
        super().__init__(bin_dir, gguf, **kwargs)
        self.replies = iter(replies)
        self.commands = []
        self.length = 5
        self.bad_counters = False

    def _run(self, argv, cwd, deadline, record, stage):
        prompt = Path(cwd)/"prompt"
        self.commands.append((stage, argv, deadline, prompt, prompt.read_bytes(), prompt.stat().st_mode & 0o777))
        record[stage+"_started"] = True
        if stage == "tokenizer":
            return canonical([1]*self.length), b"", 0
        response = next(self.replies)
        if isinstance(response, Exception):
            raise response
        trace = log(record["seed"])
        if self.bad_counters:
            trace += trace
        return response, trace, 0


def reply(text):
    return text.encode()+base._EOT


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for name in ("llama-tokenize", "llama-completion"):
            path = self.root/name
            path.write_bytes(b"placeholder")
            path.chmod(0o700)
        self.model = self.root/"fixture.gguf"
        self.model.write_bytes(metadata())
        self.task = self.root/"fixture.json"
        host.sample(self.task)

    def fixture(self, *responses, **params):
        return Fixture(self.root, self.model, responses, **params)

    def test_matching_bytes_argv_deadline_and_native_counters(self):
        prompt = observation("try", "abstain", rows=[{"id":"private-fixture"}])
        template = base._TEMPLATE.format(user=prompt).encode()
        prefix = list(base._SANDBOX) if sys.platform == "darwin" else []
        expected = [prefix+[str(self.root/"llama-tokenize"), "-m", str(self.model), *base._TOKENIZE],
                    prefix+[str(self.root/"llama-completion"), "-m", str(self.model),
                            *(s.format(seed=7201) for s in base._COMPLETE)]]
        for variant in ("plain", "schema"):
            with self.fixture(reply('{"op":"abstain"}'), variant=variant) as actor:
                self.assertEqual(actor(prompt), '{"op":"abstain"}')
            self.assertEqual(actor.identity["variant"], variant)
            self.assertEqual(actor.identity["placement"], "unverified")
            rules = grammar(prompt)
            extra = ["--grammar", rules] if variant == "schema" else []
            self.assertEqual([c[1] for c in actor.commands], [expected[0],expected[1]+extra])
            self.assertEqual([c[0] for c in actor.commands], ["tokenizer","completion"])
            self.assertEqual(actor.commands[0][2], actor.commands[1][2])
            for _, argv, _, path, data, mode in actor.commands:
                self.assertFalse(path.exists())
                self.assertEqual(data, template)
                self.assertEqual(mode, 0o600)
                self.assertNotIn("private-fixture", str(argv))
            record, = actor.usage
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["prompt_sha256"], sha256(template).hexdigest())
            self.assertEqual(record["grammar_sha256"], sha256(rules.encode()).hexdigest() if extra else None)
            self.assertEqual((record["prompt_tokens"], record["generated_tokens"]), (5, 13))
            self.assertEqual(record["stderr_sha256"], sha256(log()).hexdigest())

    def test_transport_rejections_and_unknown_counts_do_not_retry(self):
        prompt = observation("abstain")
        for variant in ("plain", "schema"):
            with self.fixture(reply("{}"), b"{}", reply('{"op":}'), TimeoutError(), variant=variant) as actor:
                actor.bad_counters = True
                with self.assertRaises(RuntimeError):
                    actor(prompt)
                actor.bad_counters = False
                with self.assertRaises(ValueError):
                    actor(prompt)
                with self.assertRaises(ValueError):
                    actor(prompt)
                with self.assertRaises(TimeoutError):
                    actor(prompt)
                actor.length = 3901
                with self.assertRaises(ValueError):
                    actor(prompt)
            self.assertEqual([r["status"] for r in actor.usage],
                             ["unresolved", "invalid_response", "invalid_response", "timeout", "context_limit"])
            self.assertEqual([r["generated_tokens"] for r in actor.usage], [None, 13, 13, None, None])
            self.assertEqual(len(actor.commands), 9)
            self.assertFalse(actor.usage[-1]["completion_started"])

    def test_seed_range_and_invalid_prompts(self):
        for bad in (True, -1, 1.5, 2**31-2):
            with self.assertRaises(ValueError):
                self.fixture(seed_base=bad)
        with self.assertRaises(ValueError):
            self.fixture(variant="--grammar-file")
        with self.fixture(reply("{}"), seed_base=2**31-3) as actor:
            for bad in (observation("bogus"), observation("try", bad="<think>")):
                with self.assertRaises(ValueError):
                    actor(bad)
            self.assertEqual(actor.commands, [])
            actor(observation("abstain"))
            self.assertEqual([r["seed"] for r in actor.usage], [2**31-3, 2**31-2, 2**31-1])
            self.assertEqual(actor.identity["seed_base"], 2**31-3)
            with self.assertRaises(RuntimeError):
                actor(observation("save"))
            self.assertEqual(len(actor.commands), 2)

    def test_real_editor_and_host_with_synthetic_calls(self):
        replies = [reply('{"edits":[[0,1,2]],"op":"try"}'), reply('{"op":"try","edits":[[0,1,1.25]]}'),
                   reply('{"op":"save"}')]
        observations = []
        for variant in ("plain", "schema"):
            out = self.root/variant
            with self.fixture(*replies, variant=variant, seed_base=0) as actor:
                result = editor.run(self.task, out, actor, source="scripted")
            self.assertEqual(result["decision"], "saved")
            self.assertEqual((result["calls"], result["trials"]), (3, 2))
            self.assertEqual(result["verified"], host.check(out/"task.json", out/"operator", out/"display"))
            records = [json.loads(s) for s in (out/"ledger.jsonl").read_text().splitlines()]
            prompts = [r["text"] for r in records if r["event"] == "ask"]
            self.assertEqual([r["seed"] for r in actor.usage], [0, 1, 2])
            self.assertEqual([json.loads(s)["allowed"] for s in prompts],
                             [["try", "abstain"], ["try", "save", "abstain"], ["save", "abstain"]])
            for prompt, command in zip(prompts, actor.commands[1::2], strict=True):
                self.assertEqual(command[4], base._TEMPLATE.format(user=prompt).encode())
                if variant == "schema":
                    self.assertEqual(command[1][-2:], ["--grammar", grammar(prompt)])
            observations.append(prompts)
        self.assertEqual(observations[0], observations[1])

    def test_constraint_is_not_host_authorization(self):
        valid = reply('{"op":"try","edits":[[0,1,2]]}')
        failures = [([reply('{"op":"save"}')], "illegal_action"),
                    ([reply('{"op":"try","edits":[[0,1,0]]}')], "invalid_edits"),
                    ([reply('{"op":"try","edits":[[-1,0,1]]}')], "invalid_edits"),
                    ([valid,valid], "duplicate_trial")]
        for variant in ("plain", "schema"):
            for number, (responses, reason) in enumerate(failures):
                with self.fixture(*responses, variant=variant) as actor:
                    result = editor.run(self.task, self.root/f"{variant}-{number}", actor, source="scripted")
                self.assertEqual(result["failure"], reason)
                self.assertEqual(result["decision"], "failed")
                self.assertEqual(result["calls"], len(responses))
                self.assertEqual(actor.usage[-1]["status"], "ok")
