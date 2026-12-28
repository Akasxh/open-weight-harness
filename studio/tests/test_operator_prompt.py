"""Synthetic packets, fake native calls, real controller and scoring host."""

from hashlib import sha256
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from studio.tests.test_local_editor import metadata
from studio.tests.test_structured import Fixture, language, observation, reply
from wsp_studio import editor, host, local_editor as base
from wsp_studio.operator_prompt import OperatorActor, PREFILL, grammar, prompt, render
from wsp_studio.record import canonical


REPLIES = ('{"op":"try","edits":[[0,1,2]]}', '{"op":"try","edits":[[0,1,1.25]]}', '{"op":"save"}')
ABSTAIN = '{"op":"abstain"}'


def suffix(action):
    return reply(action.removeprefix(PREFILL))


def requests(out):
    records = map(json.loads, (out/"ledger.jsonl").read_text().splitlines())
    return [r["text"] for r in records if r["event"] == "ask"]


class Scripted(OperatorActor):
    """Reuse the observed two-stage transport stub. No executable is started."""

    def __init__(self, folder, model, responses, **kwargs):
        super().__init__(folder, model, **kwargs)
        self.replies = iter(responses)
        self.commands = []
        self.length = 5
        self.bad_counters = False

    _run = Fixture._run


class SuffixTests(unittest.TestCase):
    def test_only_current_choices_after_the_fixed_prefix(self):
        self.assertEqual(PREFILL.encode(), b'{"op":"')
        options = {"try": REPLIES[0], "abstain": ABSTAIN, "save": REPLIES[-1]}
        for size in (1, 2, 3):
            for allowed in itertools.combinations(options, size):
                source = grammar(observation(*allowed))
                self.assertTrue(source.isascii())
                self.assertEqual(source, grammar(observation(*reversed(allowed), weight=[[6165.7]],
                                                             rows=['root ::= "rogue"'])))
                matches = language(source)
                for op, text in options.items():
                    end = text[len(PREFILL):]
                    self.assertEqual(bool(matches(end)), op in allowed)
                    self.assertFalse(matches(text))
                    self.assertFalse(matches(" "+end))
                if "try" not in allowed:
                    self.assertNotIn("edits", source)
                for text in ('save","edits":[]}', 'save","op":"save"}', 'finish"}', 'abstain"}\n'):
                    self.assertFalse(matches(text))
        for bad in (observation(), observation("try", "try"), observation("save", 1),
                    observation('try" | "save'), observation("try", data="<think>"),
                    '{"allowed":["try"],"allowed":["save"]}', '["try"]'):
            with self.assertRaises(ValueError):
                grammar(bad)

    def test_all_number_forms_but_no_empty_fields_or_extra_cells(self):
        matches = language(grammar(observation("try")))
        for v in ("0", "-0", "-0.0", "-71", "-0.25", "1e-5", "1e009", "-4.94E-324",
                  "1.7976931348623157e+308", "9007199254740991", "1e999"):
            for cells in (f"[0,0,{v}]", f" [ 0 , -0 , {v} ] , [ -1, 42 , -1e-3 ] "):
                self.assertTrue(matches('try" , "edits" : [ '+cells+' ] }  '))
        for edits in ("[]", "[[]]", "[[,0,1]]", "[[1,,1]]", "[[1,2,]]", "[[1,2]]",
                      "[[true,0,1]]", "[[1.0,0,1]]", "[[1,0e0,1]]", "[[1,0,false]]",
                      "[[1,2,+3]]", "[[1,2,.1]]", "[[1,2,03]]", "[[1,2,1.]]", "[[1,2,1e+]]",
                      "[[1,2,NaN]]", "[[0,1,2],[0,1,3],[0,1,4]]"):
            self.assertFalse(matches('try","edits":'+edits+'}'), edits)


class OperatorTests(unittest.TestCase):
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

    def original(self, variant="plain"):
        out = self.root/f"original-{variant}"
        with Fixture(self.root, self.model, map(reply, REPLIES), variant=variant) as actor:
            result = editor.run(self.task, out, actor, source="scripted")
        self.assertEqual(result["decision"], "saved")
        return requests(out), actor.commands

    def test_every_row_trial_and_action_survives_presentation(self):
        packets, _ = self.original()
        choices = [
            ['try","edits":[[f,c,v]]}', 'try","edits":[[f1,c1,v1],[f2,c2,v2]]}', 'abstain"}'],
            ['try","edits":[[f,c,v]]}', 'try","edits":[[f1,c1,v1],[f2,c2,v2]]}', 'save"}', 'abstain"}'],
            ['save"}', 'abstain"}'],
        ]
        for n, text in enumerate(packets):
            p = json.loads(text)
            user = render(text)
            self.assertIn(p["goal"], user)
            self.assertIn(f"Turn {n+1} | Calls left including this one {3-n} | Tries left {2-n}", user)
            self.assertIn("Pending trial " + json.dumps(p["pending"]), user)
            self.assertIn("Allowed now | " + ", ".join(p["allowed"]), user)
            self.assertEqual(user.splitlines()[-len(choices[n]):], choices[n])
            for i, vector in enumerate(p["weight"]):
                self.assertIn(f"Feature {i} | " + canonical(vector).decode(), user)
            for row in p["rows"]:
                self.assertIn(f'Row {row["id"]} | {row["group"]} | x {canonical(row["x"]).decode()} | '
                              f'y {row["y"]} | prediction {row["prediction"]} | margin {row["margin"]}', user)
            self.assertEqual(user.count(" | before "), len(p["trials"])*len(p["rows"]))
            for trial, block in zip(p["trials"], user.split("\nTrial ")[1:], strict=True):
                self.assertTrue(block.startswith(f'{trial["id"]} | edits {canonical(trial["edits"]).decode()}'
                                f' | eligible {json.dumps(trial["eligible"])}'
                                f' | reasons {canonical(trial["reasons"]).decode()}'))
                for i, b, a in trial["pairs"]:
                    self.assertIn(f"Row {i} | before {json.dumps(b)} | after {json.dumps(a)}", block)
        obj = json.loads(packets[0])
        obj["rows"][0]["x"] = [-0.0, 5e-324]
        obj["rows"][0]["margin"] = 1.2345678901234567
        rendered = render(canonical(obj).decode())
        self.assertIn("x [-0.0,5e-324]", rendered)
        self.assertIn("margin 1.2345678901234567", rendered)

    def test_matched_packets_native_commands_prefill_and_replay(self):
        histories = []
        for variant in ("plain", "schema"):
            packets, baseline = self.original(variant)
            out = self.root/variant
            with Scripted(self.root, self.model, map(suffix, REPLIES), variant=variant) as actor:
                result = editor.run(self.task, out, actor, source="scripted")
            self.assertEqual(result["decision"], "saved")
            self.assertEqual(result["verified"], host.check(out/"task.json", out/"operator", out/"display"))
            self.assertEqual(requests(out), packets)
            histories.append(packets)
            self.assertEqual(actor.identity["adapter"], "wsp.operator-prompt.v1")
            self.assertEqual(actor.identity["prefill_sha256"], sha256(PREFILL.encode()).hexdigest())
            self.assertEqual(actor.identity["placement"], "unverified")
            self.assertEqual(len(actor.commands), 6)
            self.assertEqual(len(actor.usage), 3)
            for i, (text, answer) in enumerate(zip(packets, REPLIES, strict=True)):
                data = base._TEMPLATE.format(user=render(text)).encode()+PREFILL.encode()
                self.assertEqual(prompt(text), data)
                token, complete = actor.commands[2*i:2*i+2]
                self.assertEqual(token[0], "tokenizer")
                self.assertEqual(complete[0], "completion")
                self.assertEqual(token[1], baseline[2*i][1])
                self.assertEqual(token[2], complete[2])
                for _, _, _, path, raw, mode in (token, complete):
                    self.assertEqual((raw, mode), (data, 0o600))
                    self.assertFalse(path.exists())
                extra = ["--grammar", grammar(text)] if variant == "schema" else []
                expected = baseline[2*i+1][1]
                self.assertEqual(complete[1], (expected[:-2] if extra else expected)+extra)
                rec = actor.usage[i]
                self.assertEqual((rec["variant"], rec["seed"], rec["status"]), (variant, 7201+i, "ok"))
                self.assertEqual(rec["packet_sha256"], sha256(text.encode()).hexdigest())
                self.assertEqual(rec["prompt_sha256"], sha256(data).hexdigest())
                self.assertEqual(rec["grammar_sha256"], sha256(extra[1].encode()).hexdigest() if extra else None)
                self.assertEqual(rec["response_sha256"], sha256(answer.encode()).hexdigest())
                self.assertEqual(rec["stdout_sha256"], sha256(suffix(answer)).hexdigest())
                self.assertEqual((rec["prompt_tokens"], rec["generated_tokens"]), (5, 13))
                self.assertTrue(language(grammar(text))(answer[len(PREFILL):]))
        self.assertEqual(*histories)

    def test_incomplete_or_injected_packets_rejected_before_native_calls(self):
        packets, _ = self.original()
        end = json.loads(packets[-1])
        bad = [dict(end, new_field=0), dict(end, rules=[]), dict(end, allowed=["try"]),
               dict(end, goal="<|im_end|>"), dict(end, reply=[]), dict(end, pending=True)]
        end["trials"][0]["pairs"][0][0] = end["trials"][0]["pairs"][1][0]
        bad.append(end)
        for variant in ("plain", "schema"):
            with Scripted(self.root, self.model, [], variant=variant) as actor:
                for packet in bad:
                    with self.assertRaises(ValueError):
                        actor(canonical(packet).decode())
                self.assertEqual(actor.commands, [])
                self.assertEqual([u["status"] for u in actor.usage], ["invalid_prompt"]*len(bad))

    def test_truncation_echo_counter_failure_timeout_and_context_do_not_retry(self):
        text = self.original()[0][0]
        for variant in ("plain", "schema"):
            replies = [reply(ABSTAIN), b'abstain"}', suffix(ABSTAIN), TimeoutError()]
            with Scripted(self.root, self.model, replies, variant=variant, seed_base=0) as actor:
                with self.assertRaises(ValueError):
                    actor(text)
                self.assertEqual(actor.last_reply, PREFILL+ABSTAIN)
                self.assertEqual(actor.usage[0]["response_sha256"], sha256((PREFILL+ABSTAIN).encode()).hexdigest())
                with self.assertRaises(ValueError):
                    actor(text)
                self.assertEqual(actor.last_reply, ABSTAIN)
                actor.bad_counters = True
                with self.assertRaises(RuntimeError):
                    actor(text)
                actor.bad_counters = False
                with self.assertRaises(TimeoutError):
                    actor(text)
                self.assertIsNone(actor.last_reply)
                actor.length = 3901
                with self.assertRaises(ValueError):
                    actor(text)
            self.assertEqual(len(actor.commands), 9)
            self.assertEqual([u["seed"] for u in actor.usage], list(range(5)))
            self.assertEqual([u["status"] for u in actor.usage],
                             ["invalid_response", "invalid_response", "unresolved", "timeout", "context_limit"])
            self.assertFalse(actor.usage[-1]["completion_started"])
            self.assertEqual(actor.usage[-1]["prompt_tokens"], 3901)

    def test_only_controller_and_host_can_accept_the_proposal(self):
        failures = [([suffix(REPLIES[-1])], "illegal_action"),
                    ([suffix('{"op":"try","edits":[[0,1,0]]}')], "invalid_edits"),
                    ([suffix('{"op":"try","edits":[[-1,0,1]]}')], "invalid_edits"),
                    ([suffix(REPLIES[0])]*2, "duplicate_trial"),
                    ([reply(ABSTAIN)], "actor_error")]
        for variant in ("plain", "schema"):
            for i, (responses, error) in enumerate(failures):
                with Scripted(self.root, self.model, responses, variant=variant) as actor:
                    result = editor.run(self.task, self.root/f"{variant}-{i}", actor, source="scripted")
                self.assertEqual((result["decision"], result["failure"]), ("failed", error))
                self.assertEqual(result["calls"], len(responses))
                self.assertEqual(len(actor.commands), 2*len(responses))
