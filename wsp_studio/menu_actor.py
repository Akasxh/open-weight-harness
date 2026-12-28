"""Local single-letter decisions with a trusted, b9630-compatible Qwen3 GGUF.

The caller supplies the complete menu and labels, checks decision semantics
and enforces its turn budget. This transport has no task, grading or save logic.
No model, tokenizer or native command starts on import.
"""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import local_editor as base
from .record import canonical, parse
from .structured import StructuredActor


ACTIONS = tuple("ABCDEFSX")
CONTEXT, LIMIT = base._CONTEXT, 16
TEMPLATE = ("<|im_start|>system\nUse only the supplied evidence. Return exactly one allowed "
            "uppercase letter with no spaces, punctuation or explanation.<|im_end|>\n"
            "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
_N = base._COMPLETE.index("-n") + 1
_COMPLETE = (*base._COMPLETE[:_N], str(LIMIT), *base._COMPLETE[_N+1:])


def prompt(text: str) -> bytes:
    """Frame the original printable user text, allowing LF, within 65,536 user bytes."""
    if (type(text) is not str or len(text) > 65536 or not text.strip()
            or not text.replace("\n", " ").isprintable() or len(text.encode()) > 65536
            or any(tag in text for tag in base._RESERVED)):
        raise ValueError("Expected bounded plain text without chat markers or control characters.")
    return TEMPLATE.format(user=text).encode("utf-8")


def _options(allowed):
    if type(allowed) not in (list, tuple) or not 1 <= len(allowed) <= len(ACTIONS):
        raise ValueError("Supply a nonempty ordered list or tuple of menu letters.")
    options = tuple(allowed)
    if (any(type(code) is not str or code not in ACTIONS for code in options)
            or len(set(options)) != len(options)):
        raise ValueError("Each menu letter must be distinct and belong to ABCDEFSX.")
    return options


def grammar(allowed) -> str:
    """Return ASCII GBNF accepting exactly one permitted letter, in caller order."""
    return "root ::= " + " | ".join(f'"{code}"' for code in _options(allowed)) + "\n"


def complete(seed, allowed) -> list[str]:
    """Exact completion arguments after the model path, including the grammar."""
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Expected a nonnegative 31-bit seed.")
    return [*(arg.format(seed=seed) for arg in _COMPLETE), "--grammar", grammar(allowed)]


class MenuActor(StructuredActor):
    """Make one bounded local decision per choose(text, allowed) call.

    A fresh session fingerprints the trusted binaries and model as in LocalActor.
    Linux relies on local flags and trusted programs. macOS also denies network
    access via sandbox-exec. Device placement is unverified. Each attempt advances
    seed_base, including failed calls. One deadline covers both native stages.

    usage[-1] is the receipt. Counts stay unknown if they cannot be verified.
    last_raw holds private completion stdout, including the native end marker.
    last_reply holds the body as text, using replacement characters for invalid
    UTF-8 solely for inspection. Acceptance always compares the exact bytes.
    On a new attempt both captures reset. Store them privately before continuing.
    """

    def __init__(self, llama_bin, gguf, *, timeout=120, seed_base=7201):
        super().__init__(llama_bin, gguf, variant="schema", seed_base=seed_base, timeout=timeout)
        self.last_raw = None

    def __enter__(self):
        super().__enter__()
        self._identity.update(adapter="wsp.menu-actor.v1", max_tokens=LIMIT,
                              template_sha256=sha256(TEMPLATE.encode()).hexdigest(),
                              flags_sha256=sha256(canonical([base._TOKENIZE, _COMPLETE])).hexdigest())
        return self

    def choose(self, text: str, allowed) -> str:
        """Return one allowed letter. No stripping, fallback, retry or inferred action."""
        # LocalActor serializes attempts and records even rejected calls.
        try:
            return super().__call__((text, allowed))
        except ValueError:
            raise ValueError("Invalid menu, oversized prompt or invalid one-letter response.") from None

    __call__ = choose

    def _invoke(self, request, rec, deadline):
        self.last_raw = None
        seed = self._seed_base + rec["attempt"] - 1
        rec.update(variant=self._variant, seed=seed, text_sha256=None, grammar_sha256=None,
                   completion_flags_sha256=None)
        base._need(self._active and seed < 2**31)
        text, allowed = request
        try:
            data = prompt(text)
            options = _options(allowed)
            flags = complete(seed, options)
        except ValueError:
            raise base._Reject("invalid_prompt") from None
        rec.update(text_sha256=sha256(text.encode()).hexdigest(),
                   prompt_sha256=sha256(data).hexdigest(),
                   grammar_sha256=sha256(flags[-1].encode("ascii")).hexdigest(),
                   completion_flags_sha256=sha256(canonical(flags)).hexdigest())

        # Keep both native calls visible to the operator's per-instance _run
        # guard. The pinned JSON transport has a different framing and limit.
        tokenize, completion, model = map(str, self._paths)
        with TemporaryDirectory(prefix="wsp-menu-") as cwd:
            path = Path(cwd)/"prompt"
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
            # Keep a measured cost even when a later guard rejects the attempt.
            rec["generated_tokens"] = base._generated(log, len(ids))
            self._check(path, state)
            base._need(code == 0)
            base._need(rec["generated_tokens"] <= LIMIT, "unresolved")
            marker = f"sampler seed: {seed}".encode()
            base._need(log.count(b"sampler seed:") == 1 and marker in log.splitlines(), "unresolved")
            base._need(raw.endswith(base._EOT) and body in tuple(c.encode("ascii") for c in options),
                       "invalid_response")
        base._left(deadline)
        return body.decode("ascii")
