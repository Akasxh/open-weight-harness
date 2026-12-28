"""One bounded native Qwen3 decision for an eight-record menu.

The caller supplies the evidence, interprets the result and enforces the
decision budget. This module neither selects records nor changes a ledger.
No model, tokenizer or command runs on import.
"""

from hashlib import sha256
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from . import local_editor as base, menu_actor as menu
from .record import canonical, parse
from .structured import StructuredActor


LETTERS = "ABCDEFGH"
CONTEXT, LIMIT = menu.CONTEXT, menu.LIMIT
TEMPLATE = ("<|im_start|>system\nUse only the supplied evidence. Return ? to request clarification, "
            "- for an empty set, or distinct uppercase letters A through H in ascending order. "
            "Use no spaces or explanation.<|im_end|>\n"
            "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def prompt(text: str) -> bytes:
    """Apply the menu transport's UTF-8, byte-limit and reserved-marker checks."""
    menu.prompt(text)  # Validate with the established plain-text policy.
    return TEMPLATE.format(user=text).encode("utf-8")


def grammar() -> str:
    """Fixed acyclic GBNF. Each letter can only be followed by a greater one."""
    rules = ['root ::= "?" | "-" | a']
    for left, right in zip(LETTERS, LETTERS[1:]):
        tail = right.lower()
        rules.append(f'{left.lower()} ::= "{left}" {tail}? | {tail}')
    return "\n".join([*rules, 'h ::= "H"', ""])


def _valid(body):
    return body in (b"?", b"-") or (
        1 <= len(body) <= 8 and all(char in b"ABCDEFGH" for char in body)
        and all(a < b for a, b in zip(body, body[1:])))


def _temperature(value):
    if type(value) in (float, int) and value >= 0:
        try:
            native, = struct.unpack("f", struct.pack("f", float(value)))
            if math.isfinite(native) and (native > 0 or value == 0):
                return float(value) or 0.
        except OverflowError:
            pass
    raise ValueError("Expected a nonnegative finite native sampling temperature.")


def _flags(temperature):
    flags = list(menu._COMPLETE)
    flags[flags.index("--temp")+1] = str(_temperature(temperature))
    return flags


def complete(seed, *, temperature=0.7) -> list[str]:
    """Completion arguments after the model path, with a literal seed and grammar."""
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Expected a nonnegative 31-bit seed.")
    return [*(arg.format(seed=seed) for arg in _flags(temperature)), "--grammar", grammar()]


class ScopeActor(StructuredActor):
    """One completion per decide(text), returning (answer, copied usage receipt).

    A valid answer is '?' (clarify), '-' (empty) or a nonempty sorted subset
    of ABCDEFGH. Native end is mandatory within 16 sampled tokens. At most
    4076 prompt tokens fit. Any failure raises and leaves the attempt in
    usage, with unverifiable counts unknown. last_raw and last_reply are
    private and reset before each attempt. No normalization or retry.

    Use a fresh session for a repeat at the same seed. seed_base advances by
    one per attempt, including rejections. Temperature is fixed per session.
    Matching flags cannot guarantee deterministic sampling or device placement.
    The inherited timeout spans tokenization and completion together. As with
    MenuActor, use trusted b9630-compatible local executables and a stock Qwen3
    GGUF. Linux relies on offline flags. macOS adds a sandbox network denial.
    """

    def __init__(self, llama_bin, gguf, *, timeout=120, seed_base=7201, temperature=0.7):
        super().__init__(llama_bin, gguf, variant="schema", seed_base=seed_base, timeout=timeout)
        self._temperature = _temperature(temperature)
        self.last_raw = None

    def __enter__(self):
        super().__enter__()
        self._identity.update(adapter="wsp.scope-actor.v1", max_tokens=LIMIT,
                              temperature=self._temperature,
                              template_sha256=sha256(TEMPLATE.encode()).hexdigest(),
                              grammar_sha256=sha256(grammar().encode("ascii")).hexdigest(),
                              flags_sha256=sha256(canonical([base._TOKENIZE, _flags(self._temperature)])).hexdigest())
        return self

    def decide(self, text: str) -> tuple[str, dict]:
        """Preserve the exact receipt for this attempt, even across adjacent calls."""
        try:
            answer, receipt = super().__call__(text)
        except ValueError:
            raise ValueError("Invalid scope prompt, context length or native answer.") from None
        return answer, receipt.copy()

    __call__ = decide

    def _invoke(self, text, rec, deadline):
        self.last_raw = None
        seed = self._seed_base + rec["attempt"] - 1
        rec.update(variant=self._variant, seed=seed, temperature=self._temperature,
                   text_sha256=None, grammar_sha256=None, completion_flags_sha256=None)
        base._need(self._active and seed < 2**31)
        try:
            data = prompt(text)
            flags = complete(seed, temperature=self._temperature)
        except ValueError:
            raise base._Reject("invalid_prompt") from None
        rec.update(text_sha256=sha256(text.encode()).hexdigest(),
                   prompt_sha256=sha256(data).hexdigest(),
                   grammar_sha256=sha256(flags[-1].encode("ascii")).hexdigest(),
                   completion_flags_sha256=sha256(canonical(flags)).hexdigest())

        # Keep both calls on the instance boundary for the operator's meter.
        tokenize, completion, model = map(str, self._paths)
        with TemporaryDirectory(prefix="wsp-scope-") as cwd:
            path = Path(cwd) / "prompt"
            with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as fp:
                fp.write(data)
            state = base._snapshot([path])
            self._check(path, state)
            raw, err, code = self._run([*self._prefix, tokenize, "-m", model, *base._TOKENIZE],
                                       cwd, deadline, rec, "tokenizer")
            rec.update(tokenizer_exit=code, tokenizer_stdout_sha256=sha256(raw).hexdigest(),
                       tokenizer_stderr_sha256=sha256(err).hexdigest())
            try:
                ids = parse(raw.decode())
            except (ValueError, RecursionError):
                raise base._Reject("unresolved") from None
            base._need(type(ids) is list and ids and all(type(t) is int and 0 <= t < self._vocab for t in ids),
                       "unresolved")
            rec["prompt_tokens"] = len(ids)
            self._check(path, state)
            base._need(code == 0)
            base._need(len(ids) + LIMIT <= CONTEXT, "context_limit")

            raw, log, code = self._run([*self._prefix, completion, "-m", model, *flags],
                                       cwd, deadline, rec, "completion")
            body = raw.removesuffix(base._EOT)
            self.last_raw = raw
            self.last_reply = body.decode(errors="replace")
            rec.update(completion_exit=code, stdout_sha256=sha256(raw).hexdigest(),
                       stderr_sha256=sha256(log).hexdigest(), response_sha256=sha256(body).hexdigest())
            rec["generated_tokens"] = base._generated(log, len(ids))
            self._check(path, state)
            base._need(code == 0)
            base._need(rec["generated_tokens"] <= LIMIT, "unresolved")
            marker = f"sampler seed: {seed}".encode()
            base._need(log.count(b"sampler seed:") == 1 and marker in log.splitlines(), "unresolved")
            base._need(raw.endswith(base._EOT) and _valid(body), "invalid_response")
            base._need(rec["generated_tokens"] >= 2, "unresolved")
        base._left(deadline)
        # LocalActor sets status and elapsed time on this same record before
        # returning from its serialized call. decide gives the caller a copy.
        return body.decode("ascii"), rec
