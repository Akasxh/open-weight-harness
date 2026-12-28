"""A plain-text view of one editor observation with a fixed assistant prefix.

The controller still supplies its original packet. Only presentation changes.
The scoring host remains responsible for checking and executing each action.
"""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import editor, local_editor as base
from .record import canonical, parse
from .structured import StructuredActor


PREFILL = '{"op":"'
_PREFIX = PREFILL.encode("ascii")
_OPS = ("try", "save", "abstain")
_FORMS = {
    "try": ('try","edits":[[f,c,v]]}', 'try","edits":[[f1,c1,v1],[f2,c2,v2]]}'),
    "save": ('save"}',),
    "abstain": ('abstain"}',),
}
_RULES = {
    "try": r'''try ::= "try\"" sp "," sp edits
edits ::= "\"edits\"" sp ":" sp "[" sp cell (sp "," sp cell)? sp "]"
cell ::= "[" sp integer sp "," sp integer sp "," sp number sp "]"
number ::= integer ("." [0-9]+)? ([eE] ("+" | "-")? [0-9]+)?
integer ::= "-"? ("0" | [1-9] [0-9]*)''',
    "save": r'''save ::= "save\""''',
    "abstain": r'''abstain ::= "abstain\""''',
}


def _need(ok):
    if not ok:
        raise ValueError("Expected an editor observation with the original fields and actions.")


def _read(text):
    try:
        base._object(text, "invalid_prompt")
    except base._Reject:
        raise ValueError("Expected one compact JSON observation without control text.") from None
    packet = parse(text)
    allowed = packet.get("allowed")
    _need(type(allowed) is list and 1 <= len(allowed) <= 3 and
          all(type(op) is str and op in _OPS for op in allowed) and len(set(allowed)) == len(allowed))
    return packet


def grammar(text: str) -> str:
    """GBNF for the continuation *inside* the operation string, never for the prefix.

    Only allowed operation names select productions. A try has one or two
    replacement triples with JSON integers for addresses and the full JSON
    number syntax for values. Index bounds, finiteness, no-ops, repeats and
    eligibility remain subject to the normal controller and host checks.
    """
    allowed = _read(text)["allowed"]
    ops = [op for op in _OPS if op in allowed]
    root = 'root ::= (' + ' | '.join(ops) + ') sp "}" sp'
    return "\n".join([root, *(_RULES[op] for op in ops), 'sp ::= " "*', ""])


def _json(value):
    return canonical(value).decode("ascii")


def _vector(value, length):
    return type(value) is list and len(value) == length and all(type(x) in (int, float) for x in value)


def _check(p):
    """Reject schema drift instead of dropping unrecognized evidence."""
    _need(p.keys() == {"turn","calls_left","tries_left","allowed","pending","reply","goal",
                       "rules","weight","rows","trials"})
    trials, weights, rows = p["trials"], p["weight"], p["rows"]
    _need(type(trials) is list and len(trials) <= 2 and type(weights) is list and weights
          and type(weights[0]) is list and len(weights[0]) >= 2 and type(rows) is list and rows)
    n = len(trials)
    choices = (["try"] if n < 2 else []) + (["save"] if n else []) + ["abstain"]
    _need(type(p["goal"]) is str and p["goal"] and p["rules"] == editor._RULES
          and p["allowed"] == choices and p["reply"] == [editor._ACTIONS[op] for op in choices]
          and _json([p["turn"], p["calls_left"], p["tries_left"], p["pending"]]) ==
          _json([n+1, 3-n, 2-n, n or None]))
    _need(all(_vector(weight, len(weights[0])) for weight in weights))
    for i, row in enumerate(rows, 1):
        _need(type(row) is dict and row.keys() == {"id","group","x","y","prediction","margin"}
              and type(row["id"]) is int and row["id"] == i and row["group"] in ("target", "protected")
              and _vector(row["x"], len(weights)) and type(row["margin"]) in (int, float)
              and all(type(row[k]) is int and 0 <= row[k] < len(weights[0]) for k in ("y", "prediction")))
    for i, trial in enumerate(trials, 1):
        _need(type(trial) is dict and trial.keys() == {"id","edits","eligible","reasons","pairs"}
              and type(trial["id"]) is int and trial["id"] == i and type(trial["eligible"]) is bool
              and type(trial["reasons"]) is list and all(type(r) is str for r in trial["reasons"])
              and type(trial["edits"]) is list and 1 <= len(trial["edits"]) <= 2
              and all(_vector(edit, 3) for edit in trial["edits"])
              and type(trial["pairs"]) is list and len(trial["pairs"]) == len(rows))
        _need(all(type(pair) is list and len(pair) == 3 and type(pair[0]) is int
                  and all(type(flag) is bool or flag is None for flag in pair[1:]) for pair in trial["pairs"])
              and sorted(pair[0] for pair in trial["pairs"]) == list(range(1, len(rows)+1)))


def render(text: str) -> str:
    """Render all supplied weights, rows and trial outcomes without scoring or ranking them."""
    p = _read(text)
    _check(p)
    lines = [
        "Edit a linear classifier using only the supplied evidence.",
        p["goal"],
        f'Turn {p["turn"]} | Calls left including this one {p["calls_left"]} | '
        f'Tries left {p["tries_left"]} | Pending trial {_json(p["pending"])}',
        "",
        "Class scores are x @ weight. Highest score wins. Ties go to the lowest class index.",
        "The margin is the score of the correct class y minus the best rival score.",
        "Each try starts from the original weight and discards the pending trial.",
        "Replace one or two distinct cells. Each new value must differ from the original value.",
        "Repeating a replacement set fails the session, even with the cells reordered or +0 and -0 exchanged.",
        "Save keeps only the pending trial if the host gate passes. Abstain ends without saving.",
        "",
        "Original weights by feature. Class columns start at 0.",
    ]
    for feature, weight in enumerate(p["weight"]):
        lines.append(f"Feature {feature} | {_json(weight)}")
    lines.extend(["", "Rows and original predictions"])
    for row in p["rows"]:
        lines.append(f'Row {row["id"]} | {row["group"]} | x {_json(row["x"])} | y {row["y"]} | '
                     f'prediction {row["prediction"]} | margin {_json(row["margin"])}')
    for trial in p["trials"]:
        lines.extend(["", f'Trial {trial["id"]} | edits {_json(trial["edits"])} | '
                      f'eligible {_json(trial["eligible"])} | reasons {_json(trial["reasons"])}',
                      "Correctness before (original) and after (this trial)"])
        for ordinal, before, after in trial["pairs"]:
            lines.append(f"Row {ordinal} | before {_json(before)} | after {_json(after)}")
    lines.extend(["", "Allowed now | " + ", ".join(p["allowed"])])
    if "try" in p["allowed"]:
        lines.extend([
            "For each edit, replace f and c with zero-based integer feature and class indices.",
            "Replace v with the new absolute weight. Use unquoted finite JSON numbers.",
            "Values may be negative, fractional or in exponent notation. Subscripts distinguish two edits.",
        ])
    lines.extend([f"The assistant has already written {PREFILL}",
                  "Continue inside the open quote. Finish one JSON object on one line.",
                  "Omit the prefix, prose, Markdown and extra fields. Choose one continuation below."])
    for op in p["allowed"]:
        lines.extend(_FORMS[op])
    return "\n".join(lines)


def prompt(text: str) -> bytes:
    """Return the exact UTF-8 request, including the seven assistant bytes charged as input."""
    return base._TEMPLATE.format(user=render(text)).encode("utf-8") + _PREFIX


class OperatorActor(StructuredActor):
    """Local actor with the same packet and identical prefill in plain and schema modes.

    The response is the fixed prefix followed by the native suffix. No echo
    removal, JSON completion, fallback or second generation is attempted.
    """

    def __enter__(self):
        super().__enter__()
        self._identity.update(adapter="wsp.operator-prompt.v1", prefill_sha256=sha256(_PREFIX).hexdigest())
        return self

    # v2's framing is fixed. Keep its _run interception points, flags, native
    # token checks and deadline while changing the request and response bytes.
    def _invoke(self, text, rec, deadline):
        rec.update(variant=self._variant, seed=self._seed_base+rec["attempt"]-1, grammar_sha256=None)
        base._need(self._active and rec["seed"] < 2**31)
        try:
            data = prompt(text)
            rules = grammar(text) if self._variant == "schema" else None
        except ValueError:
            raise base._Reject("invalid_prompt") from None
        if rules is not None:
            rec["grammar_sha256"] = sha256(rules.encode("ascii")).hexdigest()
        rec["packet_sha256"] = sha256(text.encode()).hexdigest()
        rec["prompt_sha256"] = sha256(data).hexdigest()
        tokenize, complete, model = map(str, self._paths)
        with TemporaryDirectory(prefix="wsp-editor-") as cwd:
            request = Path(cwd)/"prompt"
            with open(request, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as fp:
                fp.write(data)
            state = base._snapshot([request])
            self._check(request, state)
            ids, _, code = self._run([*self._prefix, tokenize, "-m", model, *base._TOKENIZE],
                                     cwd, deadline, rec, "tokenizer")
            self._check(request, state)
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
            body = _PREFIX + raw.removesuffix(base._EOT)
            self.last_reply = body.decode(errors="replace")
            rec.update(response_sha256=sha256(body).hexdigest(), stdout_sha256=sha256(raw).hexdigest(),
                       stderr_sha256=sha256(log).hexdigest())
            self._check(request, state)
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
