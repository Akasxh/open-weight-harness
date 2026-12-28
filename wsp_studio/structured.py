"""Optional b9630 action grammar for the local editor. No model starts on import.

Only the completion command changes. The prompt, tokenizer, counter checks,
response parser, and downstream scoring host are identical for both variants.
The grammar is a syntax constraint, never evidence that an edit is useful.
"""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import local_editor as base
from .record import parse


# The b9630 GBNF dialect is documented at
# https://github.com/ggml-org/llama.cpp/blob/b9630/grammars/README.md
# All emitted characters originate in this module. Never interpolate task text.
_RULES = (
    ("try", r'''try ::= try-op sp "," sp edits | edits sp "," sp try-op
try-op ::= "\"op\"" sp ":" sp "\"try\""
edits ::= "\"edits\"" sp ":" sp "[" sp cell (sp "," sp cell)? sp "]"
cell ::= "[" sp integer sp "," sp integer sp "," sp number sp "]"
number ::= integer ("." [0-9]+)? ([eE] ("+" | "-")? [0-9]+)?
integer ::= "-"? ("0" | [1-9] [0-9]*)'''),
    ("save", r'''save ::= "\"op\"" sp ":" sp "\"save\""'''),
    ("abstain", r'''abstain ::= "\"op\"" sp ":" sp "\"abstain\""'''),
)


def _rules(text):
    allowed = parse(text).get("allowed")
    base._need(type(allowed) is list and 1 <= len(allowed) <= len(_RULES)
               and all(type(op) is str for op in allowed), "invalid_prompt")
    selected = [(name, rule) for name, rule in _RULES if name in allowed]
    base._need(len(selected) == len(allowed), "invalid_prompt")
    choices = " | ".join(name for name, _ in selected)
    root = 'root ::= sp "{" sp (' + choices + ') sp "}" sp'
    return "\n".join([root, *(rule for _, rule in selected), 'sp ::= " "*', ""])


def grammar(prompt: str) -> str:
    """Compile one action object from the unique, supported entries in prompt.allowed.

    Keys and operation strings have literal spellings. Either key order and any
    number of ASCII spaces are accepted, including before and after the object.
    A try contains one or two triples. Addresses are JSON integers, including
    negative syntax and -0. Replacement values admit the full JSON number
    syntax, including signed exponents and fractions, without a digit cutoff.
    Booleans cannot fill numeric slots. The original host checks finite values,
    safe integer precision, index bounds, distinct cells, changes and repeats.
    Save and abstain take no other fields. No weights or scores affect the rules.
    """
    try:
        base._object(prompt, "invalid_prompt")
        return _rules(prompt)
    except base._Reject:
        raise ValueError("Expected a JSON object with distinct supported allowed operations.") from None


class StructuredActor(base.LocalActor):
    """Use variant='plain' or 'schema' with the existing editor.run controller.

    Both modes reserve 192 generated tokens from 4092 total. Above 3900 prompt
    tokens no completion starts. A sample without the native end marker fails,
    even if it looks complete. The single deadline covers both subprocesses.
    The first seed is seed_base and every attempt advances it by one. The
    highest accepted base leaves room for all three controller calls.

    Identity retains the base flags hash. Each schema attempt separately binds
    the exact --grammar argument in usage. The ordinary JSON response check
    applies in both modes. Only the host can accept a command and save a patch.
    """

    def __init__(self, llama_bin, gguf, *, variant="schema", seed_base=7201, timeout=120):
        if type(variant) is not str or variant not in ("plain", "schema"):
            raise ValueError("Choose the plain or schema variant.")
        if type(seed_base) is not int or not 0 <= seed_base <= 2**31-3:
            raise ValueError("The base seed must be an integer from 0 to 2147483645.")
        super().__init__(llama_bin, gguf, timeout=timeout)
        self._variant, self._seed_base = variant, seed_base

    def __enter__(self):
        super().__enter__()
        self._identity.update(adapter="wsp.structured.v1", variant=self._variant,
                              seed_base=self._seed_base)
        return self

    def _run(self, argv, cwd, deadline, record, stage):
        return base._run(argv, cwd, deadline, record, stage)

    # The frozen v1 implementation calls its process runner directly. Keep the
    # same two-stage flow here so both variants pass through the same observable
    # instance method, without altering v1 or any process-wide state.
    def _invoke(self, text, rec, deadline):
        rec.update(variant=self._variant, seed=self._seed_base+rec["attempt"]-1, grammar_sha256=None)
        base._need(self._active and rec["seed"] < 2**31)
        base._object(text, "invalid_prompt")
        rules = None
        if self._variant == "schema":
            rules = _rules(text)
            rec["grammar_sha256"] = sha256(rules.encode("ascii")).hexdigest()
        data = base._TEMPLATE.format(user=text).encode()
        rec["prompt_sha256"] = sha256(data).hexdigest()
        tokenize, complete, model = map(str, self._paths)
        with TemporaryDirectory(prefix="wsp-editor-") as cwd:
            prompt = Path(cwd)/"prompt"
            with open(prompt, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as fp:
                fp.write(data)
            state = base._snapshot([prompt])
            self._check(prompt, state)
            ids, _, code = self._run([*self._prefix, tokenize, "-m", model, *base._TOKENIZE],
                                     cwd, deadline, rec, "tokenizer")
            self._check(prompt, state)
            base._need(code == 0)
            try:
                tokens = parse(ids.decode())
            except (ValueError, RecursionError):
                raise base._Reject("unresolved") from None
            base._need(type(tokens) is list and tokens and all(type(t) is int and 0 <= t < self._vocab
                                                              for t in tokens), "unresolved")
            rec["prompt_tokens"] = len(tokens)
            base._need(len(tokens)+base._LIMIT <= base._CONTEXT, "context_limit")
            args = [s.format(seed=rec["seed"]) for s in base._COMPLETE]
            if rules is not None:
                args.extend(["--grammar", rules])
            raw, log, code = self._run([*self._prefix, complete, "-m", model, *args],
                                       cwd, deadline, rec, "completion")
            body = raw.removesuffix(base._EOT)
            self.last_reply = body.decode(errors="replace")
            rec.update(response_sha256=sha256(body).hexdigest(), stdout_sha256=sha256(raw).hexdigest(),
                       stderr_sha256=sha256(log).hexdigest())
            self._check(prompt, state)
            rec["generated_tokens"] = base._generated(log, len(tokens))
            base._need(code == 0)
            seed = b"sampler seed: " + str(rec["seed"]).encode()
            base._need(log.count(b"sampler seed:") == 1 and seed in log.splitlines(), "unresolved")
            base._need(raw.endswith(base._EOT), "invalid_response")
            try:
                reply = body.decode().strip(" \t\r\n")
            except UnicodeDecodeError:
                raise base._Reject("invalid_response") from None
            base._object(reply, "invalid_response")
        base._left(deadline)
        return reply
