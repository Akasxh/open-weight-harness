"""Matched source substitutions and one preselected query-head ablation."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from hashlib import file_digest, sha256
import math
from pathlib import Path
import re
from statistics import stdev

from . import head_edit, head_probe, residual_model, swap_lab
from .record import canonical, parse


FORMAT = "wsp.matched-heads.v2"
_ARMS = ("original", "source", "control")


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _digest(obj):
    return sha256(canonical(obj)).hexdigest()


def example():
    """Fictional IDs for a uniform-attention counterexample. No model download."""
    return dict(backend="synthetic", layer=0, head=0, cases=[
        dict(id=name, tokens=[i, 4, 2, 3, 7, 5, other, 6, 2, 3],
             target=7, source=4, control=6, replacement=15)
        for i, (name, other) in enumerate(
            (("c01", 1), ("c02", 8), ("c03", 9)), 10)
    ])


def _rows(case):
    for arm in _ARMS:
        tokens = case["tokens"].copy()
        if arm != "original":
            tokens[case[arm]] = case["replacement"]
        yield dict(tokens=tokens, source=case["source"], target=case["target"])


def sample():
    """Return the inputs for the heads study."""
    return example()


def _check(manifest):
    _need(type(manifest) is dict and manifest.get("backend") in ("synthetic", "local"),
          "expected a matched-heads manifest")
    toy = manifest["backend"] == "synthetic"
    fields = {"backend", "layer", "head", "cases"}
    if not toy:
        fields.add("checkpoint_sha256")
        digest = manifest.get("checkpoint_sha256")
        _need(type(digest) is str and re.fullmatch(r"[a-f0-9]{64}", digest),
              "pin the local snapshot with fingerprint(model_dir)")
    _need(set(manifest) == fields, "unexpected matched-heads fields")
    for field, limit in (("layer", 48), ("head", 64)):
        value = manifest[field]
        _need(type(value) is int and 0 <= value < (1 if toy else limit),
              "select one supported layer and head")
    cases = manifest["cases"]
    _need(type(cases) is list and 1 <= len(cases) <= 128, "expected 1–128 matched cases")
    ids, prompts = set(), set()
    vocab = 16 if toy else swap_lab._MAX_VOCAB
    for case in cases:
        _need(type(case) is dict and set(case) == {
            "id", "tokens", "target", "source", "control", "replacement"}, "wrong case fields")
        key = case["id"]
        _need(type(key) is str and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", key)
              and key not in ids, "expected unique short case IDs")
        ids.add(key)
        tokens, target, replacement = case["tokens"], case["target"], case["replacement"]
        _need(type(tokens) is list and 8 <= len(tokens) <= 64
              and all(type(t) is int and 0 <= t < vocab for t in (*tokens, target, replacement)),
              "expected 8–64 token IDs, a target and a replacement")
        source, control = case["source"], case["control"]
        _need(type(source) is int and 2 <= source < len(tokens) - 2
              and tokens[source] == target and tokens.count(target) == 1
              and tokens[source-2:source] == tokens[-2:],
              "expected one earlier target preceded by the final two context IDs")
        _need(type(control) is int and 0 <= control < len(tokens) - 2
              and control not in range(source-2, source+1) and tokens.count(tokens[control]) == 1
              and (control < 2 or tokens[control-2:control] != tokens[-2:])
              and replacement not in tokens, "expected an unrelated singleton and a fresh replacement")
        for row in _rows(case):
            prefix = tuple(row["tokens"])
            _need(prefix not in prompts, "reused original or substituted prompt")
            prompts.add(prefix)


def budget(manifest):
    """Logical rows and active input tokens for present, ablated and restored states."""
    _check(manifest)
    cases = manifest["cases"]
    return dict(forwards=9 * len(cases), tokens=9 * sum(len(c["tokens"]) for c in cases))


def validate(spec):
    """Bound all logical work, including the single forecast action."""
    return dict(turns=1, **budget(spec))


def _folder(model_dir):
    _need(isinstance(model_dir, (str, Path)) and str(model_dir).strip()
          and Path(model_dir).is_dir(), "supply a trusted local checkpoint directory")
    return Path(model_dir).resolve()


def fingerprint(model_dir):
    """Commit the supported local snapshot files without importing Torch."""
    folder = _folder(model_dir)
    swap_lab._preflight(folder)
    names = {"config.json", "tokenizer.json", "tokenizer_config.json"}
    index = "model.safetensors.index.json"
    if (folder / index).is_file():
        names.add(index)
        names.update(swap_lab._configuration(folder / index, 4 << 20)["weight_map"].values())
    else:
        names.add("model.safetensors")
    digests = {}
    for name in sorted(names):
        with (folder / name).open("rb") as stream:
            digests[name] = file_digest(stream, "sha256").hexdigest()
    return _digest(digests)


class _Uniform:
    """One uniform-attention head whose output adds only to vocabulary logit 7."""

    vocab = 16
    values = (0,) * 7 + (16, 16, 32) + (0,) * 6
    projection = 1
    output = 7
    bias_token = 0
    bias = 1.

    def identity(self):
        state = dict(values=self.values, projection=self.projection, output=self.output, bias0=self.bias)
        return dict(model_type="uniform-fixture-v1", state_sha256=_digest(state))

    @contextmanager
    def ablated(self):
        parent = self.identity()["state_sha256"]
        self.projection = 0
        try:
            yield dict(parent=parent, result=self.identity()["state_sha256"])
        finally:
            self.projection = 1

    def probe(self, rows, work):
        work.update(toy_batches=1, toy_rows=len(rows),
                    toy_tokens=sum(len(row["tokens"]) for row in rows))
        scores = []
        for row in rows:
            ids = row["tokens"]
            logits = [0.] * self.vocab
            logits[self.bias_token] = self.bias
            logits[self.output] = self.projection * sum(self.values[i] for i in ids) / len(ids)
            norm = math.log(math.fsum(math.exp(x) for x in logits))
            scores.append(dict(logp=logits[row["target"]] - norm,
                               top1=max(range(self.vocab), key=logits.__getitem__)))
        return scores


class _Local:
    def __init__(self, folder, manifest, work):
        self.checkpoint_sha256 = fingerprint(folder)
        _need(self.checkpoint_sha256 == manifest["checkpoint_sha256"], "checkpoint differs from plan")
        work.update(loads=1)
        self.model, _ = swap_lab.load_local(folder)
        layout = head_probe.layout(self.model)
        self.vocab = layout["vocab"]
        self.layer, self.head = manifest["layer"], manifest["head"]
        _need(self.layer < layout["layers"] and self.head < layout["query_heads"],
              "selected head outside checkpoint")
        self.spec = head_edit.spec(self.model, self.layer, self.head)

    def identity(self):
        return dict(residual_model.identity(self.model), checkpoint_sha256=self.checkpoint_sha256)

    @contextmanager
    def ablated(self):
        with head_edit.ablated(self.model, self.layer, self.head, expected=self.spec) as patch:
            yield patch.receipt
        _need(head_edit.spec(self.model, self.layer, self.head) == self.spec,
              "projection restoration failed")

    def probe(self, rows, work):
        def bill(stage, n, positions):
            work.update({stage + "_calls": 1, stage + "_rows": n, stage + "_positions": positions})
        return head_probe.probe(self.model, rows, charge=bill)["rows"]


def _effect(case, present, ablated):
    target = case["target"]
    arms = {}
    for name, on, off in zip(_ARMS, present, ablated, strict=True):
        arms[name] = dict(present=dict(logp=on["logp"], hit=on["top1"] == target),
                          ablated=dict(logp=off["logp"], hit=off["top1"] == target),
                          flip=on["top1"] != off["top1"], drop=on["logp"] - off["logp"])
    original, source, control = (arms[k]["drop"] for k in _ARMS)
    return dict(id=case["id"], query=len(case["tokens"]) - 1, source=case["source"],
                control=case["control"], arms=arms, source_interaction=original - source,
                control_interaction=original - control, did=control - source)


def _summary(rows):
    did = [row["did"] for row in rows]
    n = len(rows)
    drops = {f"mean_{arm}_drop": math.fsum(r["arms"][arm]["drop"] for r in rows) / n
             for arm in _ARMS}
    zero_drops = sum(all(row["arms"][arm]["drop"] == 0 for arm in _ARMS) for row in rows)
    return dict(n=n, zero_drop_cases=zero_drops, mean_did=math.fsum(did) / n, paired_sd=stdev(did) if n > 1 else None,
                positive=sum(x > 0 for x in did), zero=did.count(0), negative=sum(x < 0 for x in did),
                **drops)


def run(manifest, *, model_dir=None, charge=None):
    """Score a fixed panel once. charge(phase, forwards=n, tokens=t) precedes each batch.

    Supply a trusted local snapshot explicitly for the local backend. No checkpoint
    is opened for the synthetic fixture. Exceptions withhold the entire result.
    """
    limit = budget(manifest)
    _need(charge is None or callable(charge), "expected an optional charging callback")
    # Keep the panel independent of caller mutations during callbacks.
    plan = parse(canonical(manifest))
    cases = plan["cases"]
    counts, work = Counter(), Counter()
    if plan["backend"] == "local":
        backend = _Local(_folder(model_dir), plan, work)
    else:
        _need(model_dir is None, "a synthetic run cannot use a checkpoint")
        backend = _Uniform()
    _need(all(t < backend.vocab for c in cases for t in (*c["tokens"], c["replacement"])),
          "token outside checkpoint vocabulary")
    state = backend.identity()

    def score(phase):
        scored = []
        for case in cases:
            rows = list(_rows(case))
            delta = dict(forwards=len(rows), tokens=sum(len(row["tokens"]) for row in rows))
            if charge is not None:
                charge(phase, **delta)
            counts.update(delta)
            scores = backend.probe(rows, work)
            _need(len(scores) == len(rows) and all(
                type(s["logp"]) is float and math.isfinite(s["logp"]) and s["logp"] <= 0
                and type(s["top1"]) is int and 0 <= s["top1"] < backend.vocab for s in scores),
                "bad matched scores")
            scored.append(scores)
        return scored

    present = score("present")
    work.update(ablations=1)
    with backend.ablated() as receipt:
        ablated = score("ablated")
    restored = score("restored")
    _need(backend.identity() == state and canonical(present) == canonical(restored),
          "restored state or predictions differ")
    _need(counts == limit, "incomplete matched-head work")
    rows = [_effect(c, a, b) for c, a, b in zip(cases, present, ablated, strict=True)]
    return dict(format=FORMAT, evidence=plan["backend"], layer=plan["layer"], head=plan["head"],
                top1_policy="first-index argmax (lowest token ID on exact ties)",
                manifest_sha256=_digest(plan), identity=state, patch=receipt, restored=True,
                scores_sha256=_digest([present, ablated, restored]), cases=rows, summary=_summary(rows),
                counts=dict(counts), work=dict(work))


_TOL = 1e-6


def execute(spec, ctx):
    """Forecast the sign of the panel mean once, then measure all three prompts."""
    limits = validate(spec)
    plan = parse(canonical(spec))
    if plan["backend"] == "local":
        _folder(ctx.model_dir)
    else:
        _need(ctx.model_dir is None, "a synthetic run cannot use a checkpoint")
    packet = dict(
        stage="predict-mean-interaction",
        instructions=(
            "Predict the sign of the panel mean D(control) minus D(source). D is target log "
            "probability with the selected head minus that with it ablated. Each prompt "
            "replaces one token with the same fresh ID at the unrelated control or earlier "
            "target position. Indices start at zero. Query is the final input position. "
            "An absolute mean at most 0.000001 nats counts as near-zero."),
        actions=[dict(op="predict", sign=s) for s in ("positive", "near-zero", "negative")]
                + [dict(op="abstain")],
        backend=plan["backend"], layer=plan["layer"], head=plan["head"], budget=limits,
        cases=[dict(c, query=len(c["tokens"]) - 1) for c in plan["cases"]],
    )
    if plan["backend"] == "synthetic":
        packet["uniform_head"] = dict(
            values=list(_Uniform.values), vocab=_Uniform.vocab, output=_Uniform.output,
            bias_token=_Uniform.bias_token, bias=_Uniform.bias,
            formula=(
                "Let x be the mean of values[token] across the substituted prompt. "
                "The output logit is x with the head, zero without it. The bias_token "
                "logit is bias in both states. All other logits are zero. "
                "Z(x) = vocab - 2 + exp(bias) + exp(x). The ablated terms cancel. "
                "For the matched effect subtract f(x_source) from f(x_control), "
                "where f(x) = (x if target == output else 0) - ln Z(x)."),
        )
    else:
        packet["checkpoint_sha256"] = plan["checkpoint_sha256"]
    ctx.event("Freeze one attention head", "Fix the source, control and target before scoring.",
              metrics={"Cases": len(plan["cases"]), "Layer": plan["layer"], "Head": plan["head"]})
    action = ctx.ask(parse(canonical(packet)), default=dict(op="predict", sign="positive"))
    _need(type(action) is dict and action in packet["actions"], "invalid matched-head forecast")
    if action["op"] == "abstain":
        return dict(verdict="abstained", summary="No sign forecast. No prompts were scored.",
                    assigned=len(plan["cases"]),
                    next="Choose a head using independent calibration pairs before a fresh forecast.")

    ctx.event("Record the forecast", "Score the original and both single-token substitutions "
              "with the head present, ablated and restored.")
    report = run(plan, model_dir=ctx.model_dir, charge=lambda phase, **delta: ctx.charge(**delta))
    summary = report["summary"]
    mean = summary["mean_did"]
    sign = "near-zero" if abs(mean) <= _TOL else ("positive" if mean > 0 else "negative")
    ctx.event("Compare the two substitutions",
              "Original prompt hits use first-index argmax (lowest token ID on exact ties). "
              "The forecast uses target log probabilities for both substituted prompts.",
              metrics={"Mean interaction (nats)": mean, "Original drop": summary["mean_original_drop"],
                       "Source drop": summary["mean_source_drop"], "Control drop": summary["mean_control_drop"]},
              pairs=[dict(id=c["id"], group="original", before=c["arms"]["original"]["present"]["hit"],
                          after=c["arms"]["original"]["ablated"]["hit"]) for c in report["cases"]])
    ctx.save("matched-heads.json", canonical(report) + b"\n")
    ctx.event("Verify restoration", "The state digest, target scores and winning IDs matched on all prompts.",
              metrics={"Scored rows": report["counts"]["forwards"]})
    advice = ("On fresh prompts, counterbalance source and control positions and match token "
              "frequency. A uniform head can also produce a positive interaction.")
    if summary["zero_drop_cases"] == summary["n"]:
        advice = ("All target drops were zero. Check head activity on independent positive controls "
                  "before attributing any effect to the source.")
    return dict(verdict="supported" if action["sign"] == sign else "refuted",
                summary=f"Predicted {action['sign']}. The {plan['backend']} panel mean was "
                        f"{mean:+.6g} nats ({sign}) across {summary['n']} "
                        f"{'case' if summary['n'] == 1 else 'cases'}.",
                next=advice, predicted=action["sign"], observed=sign, tolerance=_TOL,
                default_prediction="positive", report=report)
