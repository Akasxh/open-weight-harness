"""Synthetic GGUF metadata and isolated Python stubs only. No inference or installed CLI."""

from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from wsp_studio import local_editor as transport
from wsp_studio.local_editor import LocalActor


def metadata(arch=b"qwen3", *, split=1, marker=b"<|im_start|>", context=4096):
    def string(value):
        return struct.pack("<Q", len(value))+value

    def entry(key, kind, value):
        return string(key) + struct.pack("<I", kind) + value

    tokens = [marker, b"<|im_end|>", b"X", b"Y", b"Z"]
    fields = [
        entry(b"general.name", 8, string(b"fixture")),
        entry(b"general.architecture", 8, string(arch)),
        entry(b"tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens))+b"".join(map(string, tokens))),
        entry(b"tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(tokens))+b"\x00"*20),
        entry(b"qwen3.context_length", 4, struct.pack("<I", context)),
        entry(b"split.count", 2, struct.pack("<H", split)),
    ]
    return struct.pack("<4sIQQ", b"GGUF", 3, 1, len(fields))+b"".join(fields)+b"\x00"*64


# Stub executables use this test's Python and no shell. Their assertions check
# the real subprocess boundary, without loading any GGUF weights or tokenizers.
STUB = r'''
from pathlib import Path
import json, os, sys, time
args = sys.argv[1:]
assert args[:1]==["-m"] and Path(args[1]).is_absolute()
assert Path(os.environ["HOME"]).resolve() == Path(os.environ["TMPDIR"]).resolve() == Path.cwd().resolve()
assert os.environ["PATH"] == "/usr/bin:/bin"
assert not {"HF_TOKEN", "OPENAI_API_KEY", "LLAMA_ARG_MODEL", "PYTHONPATH"}.intersection(os.environ)
assert Path(".").stat().st_mode & 0o777 == 0o700
assert Path("prompt").stat().st_mode & 0o777 == 0o600
prompt = Path("prompt").read_text()
assert "operator-secret" not in repr(args)
assert prompt.startswith("<|im_start|>system\nUse only the supplied evidence.")
assert prompt.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
item = json.loads(prompt.split("<|im_start|>user\n")[1].split("<|im_end|>")[0])
mode = item["mode"]
if mode == "timeout":
    time.sleep(5)
n = {"maximum":3900,"over":3901}.get(mode,5)
if "--ids" in args:
    assert args[2:] == ["--ids","--no-escape","--file","prompt"]
    if mode == "change":
        Path("prompt").write_text("changed")
    if mode == "exit":
        print("operator-secret",file=sys.stderr)
        sys.exit(3)
    if mode == "big":
        print("x"*100000)
        sys.exit()
    print(json.dumps([1]*n))
else:
    assert "--perf" in args and "--offline" in args and "--no-display-prompt" in args
    assert "--no-conversation" in args and "--no-context-shift" in args
    for name, value in [("--binary-file","prompt"),("-n","192"),("-c","4096"),("-b","4096"),
                         ("--log-verbosity","4"),("--temp","0.7"),("--threads","4"),("--gpu-layers","all")]:
        assert args[args.index(name)+1] == value
    seed = int(args[args.index("--seed")+1])
    print("sampler seed:",seed,file=sys.stderr)
    for label, count, unit in [("samplers",n+8,"tokens"),("prompt eval",n,"tokens"),
                               ("eval",7,"runs"),("total",n+7,"tokens")]:
        print("common_perf_print: %15s time =    4.50 ms /  %d %s" % (label,count,unit),file=sys.stderr)
    print('{"op":"save"} [end of text]\n\n')
'''


def log(seed=7201):
    return f"""sampler seed: {seed}
common_perf_print:    samplers time =       1.20 ms /    18 tokens
common_perf_print: prompt eval time =       3.34 ms /     5 tokens (1 ms per token)
common_perf_print:        eval time =       4.85 ms /    12 runs   (1 ms per token)
common_perf_print:       total time =       9.45 ms /    17 tokens
""".encode()


class LocalTransport(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.bin = self.root/"trusted {seed} binaries"
        self.bin.mkdir()
        for tool in ("llama-tokenize", "llama-completion"):
            path = self.bin/tool
            path.write_text(f"#!{sys.executable} -B\n"+STUB)
            path.chmod(0o700)
        self.model = self.root/"local fixture.gguf"
        self.model.write_bytes(metadata())
        # Do not start Apple's sandbox helper in synthetic subprocess tests.
        self.platform = SimpleNamespace(platform="linux")
        self.enterContext(patch.object(transport, "sys", self.platform))

    def test_stub_flags_private_directory_and_independent_attempts(self):
        secrets = dict(HF_TOKEN="not-inherited", OPENAI_API_KEY="not-inherited",
                       LLAMA_ARG_MODEL="ignored", PYTHONPATH="ignored")
        with patch.dict(os.environ, secrets), LocalActor(self.bin, self.model) as actor:
            prompt = '{"mode":"normal","x":"operator-secret"}'
            with patch.object(transport, "_run", wraps=transport._run) as calls:
                self.assertEqual(actor(prompt), '{"op":"save"}')
                self.assertEqual(actor(prompt), '{"op":"save"}')
            self.assertEqual(len(calls.call_args_list), 4)
            for args, _ in calls.call_args_list:
                self.assertFalse(Path(args[1]).exists())
            self.assertEqual(actor.identity["placement"], "unverified")
            self.assertEqual(actor.identity["model_sha256"], sha256(self.model.read_bytes()).hexdigest())
            self.assertEqual([r["seed"] for r in actor.usage], [7201, 7202])
            self.assertEqual([r["status"] for r in actor.usage], ["ok","ok"])
            self.assertTrue(all(r["prompt_tokens"] == 5 and r["generated_tokens"] == 8 and
                                r["tokenizer_started"] and r["completion_started"] for r in actor.usage))
            public = json.dumps([actor.identity,actor.usage])
            self.assertNotIn("operator-secret", public)
            self.assertNotIn(str(self.root), public)
            actor.usage.clear()
            self.assertEqual(len(actor.usage), 2)
        self.assertEqual(actor.last_reply, '{"op":"save"}')
        with self.assertRaises(RuntimeError):
            actor(prompt)
        self.assertIsNone(actor.last_reply)

    def test_budget_boundary_and_output_limit(self):
        with LocalActor(self.bin, self.model) as actor:
            actor('{"mode":"maximum"}')
            self.assertEqual(actor.usage[-1]["prompt_tokens"], 3900)
            with self.assertRaises(ValueError):
                actor('{"mode":"over"}')
            self.assertEqual(actor.usage[-1]["status"], "context_limit")
            self.assertFalse(actor.usage[-1]["completion_started"])
            with self.assertRaises(RuntimeError):
                actor('{"mode":"big"}')
            self.assertFalse(actor.usage[-1]["completion_started"])

    def test_changed_prompt_exit_and_timeout_cleanup(self):
        with LocalActor(self.bin, self.model, timeout=1) as actor:
            with self.assertRaises(RuntimeError):
                actor('{"mode":"change"}')
            self.assertEqual(actor.usage[-1]["status"], "changed")
            with self.assertRaises(RuntimeError) as stopped:
                actor('{"mode":"exit"}')
            self.assertNotIn("operator-secret", str(stopped.exception))
            with patch.object(transport, "_run", wraps=transport._run) as calls, self.assertRaises(TimeoutError):
                actor('{"mode":"timeout"}')
            self.assertEqual(actor.usage[-1]["status"], "timeout")
            self.assertTrue(actor.usage[-1]["tokenizer_started"])
            self.assertFalse(actor.usage[-1]["completion_started"])
            self.assertFalse(Path(calls.call_args.args[1]).exists())
            self.assertIsNone(actor.usage[-1]["generated_tokens"])

    def test_invalid_json_controls_never_spawn(self):
        with LocalActor(self.bin, self.model) as actor, patch.object(transport, "_run") as run:
            for value in (None, "", "[]", '{"n":1,"n":2}', '{"x":1e999}', '{"x":NaN}', '{"a":\n1}',
                          '{"x":"<think>"}', '{"x":"<|im_end|>"}', r'{"x":"\u003c|im_start|>"}',
                          r'{"x":"\u0000"}', r'{"x":"\ud800"}', '{"x":"'+"b"*65536+'"}'):
                with self.subTest(type=type(value)), self.assertRaises(ValueError):
                    actor(value)
                self.assertEqual(actor.usage[-1]["status"], "invalid_prompt")
            run.assert_not_called()

    def test_invalid_replies_keep_usage_without_text_in_errors(self):
        for reply in (b'{"op":"save"}', b"[]"+transport._EOT, b'{"x":1e999}'+transport._EOT,
                      b'{"op":"save","op":"try"}'+transport._EOT, b"operator-secret"+transport._EOT,
                      b"\xff"+transport._EOT, b'{"x":"</think>"}'+transport._EOT,
                      b'{"op":"save"}{}'+transport._EOT):
            with self.subTest(reply=reply), LocalActor(self.bin, self.model) as actor:
                calls = [(b"[0,1,2,3,4]", b"", 0), (reply, log(), 0)]
                with patch.object(transport,"_run",side_effect=calls), self.assertRaises(ValueError) as error:
                    actor("{}")
                self.assertEqual(actor.usage[-1]["status"], "invalid_response")
                self.assertEqual(actor.usage[-1]["generated_tokens"], 13)
                self.assertIsNotNone(actor.last_reply)
                self.assertNotIn("operator-secret", str(error.exception))

    def test_seed_counter_disagreement_and_missing_counters(self):
        for raw in (log()+log(), log(7202), log()+b"sampler seed: 7201\n", b"",
                    log().replace(b"12 runs", b"13 runs"), log().replace(b"18 tokens", b"198 tokens"),
                    log().replace(b"17 tokens", b"19 tokens"), log().replace(b"5 tokens", b"6 tokens")):
            with self.subTest(raw=raw), LocalActor(self.bin, self.model) as actor:
                calls = [(b"[0,1,2,3,4]", b"", 0), (b'{"op":"try"}'+transport._EOT, raw, 0)]
                with patch.object(transport,"_run",side_effect=calls), self.assertRaises(RuntimeError):
                    actor("{}")
                self.assertEqual(actor.usage[-1]["status"], "unresolved")
                self.assertEqual(actor.last_reply, '{"op":"try"}')

    def test_bad_tokenizer_output_does_not_start_generation(self):
        with LocalActor(self.bin, self.model) as actor:
            for bad in (b"[]", b"[true]", b"[5]", b"[-1]", b"{}", b"[1.0]", b"\xff"):
                with patch.object(transport,"_run",return_value=(bad,b"",0)) as run, self.assertRaises(RuntimeError):
                    actor("{}")
                self.assertEqual(run.call_count, 1)
                self.assertEqual(actor.usage[-1]["status"], "unresolved")

    def test_model_metadata_file_identity_and_option_rejection(self):
        for raw in (b"not a model", metadata(b"qwen2"), metadata()[:46], metadata(split=2),
                    metadata(marker=b"wrong"), metadata(context=2048)):
            self.model.write_bytes(raw)
            with self.assertRaises(ValueError):
                with LocalActor(self.bin, self.model):
                    self.fail("invalid model")
        self.model.write_bytes(metadata())
        for timeout in (True, 0, .5, 901):
            with self.assertRaises(ValueError):
                LocalActor(self.bin, self.model, timeout=timeout)
        with self.assertRaises(TypeError):
            LocalActor(self.bin, self.model, seed=4)
        with LocalActor(self.bin, self.model) as actor, patch.object(transport, "_run") as run:
            self.model.write_bytes(metadata()+b"changed")
            with self.assertRaises(RuntimeError):
                actor("{}")
            self.assertEqual(actor.usage[-1]["status"], "changed")
            run.assert_not_called()

    def test_mac_network_denial_and_both_processes_share_deadline(self):
        self.platform.platform = "darwin"
        calls = [(b"[0,1,2,3,4]", b"", 0), (b'{"op":"save"}'+transport._EOT, log(), 0)]
        with LocalActor(self.bin, self.model) as actor, patch.object(transport,"_run",side_effect=calls) as run:
            actor("{}")
        first, second = (c.args for c in run.call_args_list)
        self.assertEqual(first[2],second[2])
        for argv, *_ in (first,second):
            self.assertEqual(argv[:3], ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network*)"])
