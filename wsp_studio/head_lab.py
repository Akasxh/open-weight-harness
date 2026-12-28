"""Rank, physically ablate, restore and independently reload nominated query heads.

Each workflow uses two isolated, fresh CPU model loads and a single assignment.
Everything below 'private' can contain actual token IDs and checkpoint slices.
The display uses only numeric summaries, ordinal IDs and digest commitments.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import gc
from hashlib import sha256
import math
import os
from pathlib import Path
import sys
import time
import weakref

from . import head_edit, head_probe, head_rank, residual_model, swap_lab
from .record import Run, canonical, parse

ORDER = ("gradient", "attention", "activation", "weight", "fixed", "product")
SPLITS = ("calibration", "test")
FORMAT = "wsp.heads.v1"


def _need(ok, why="inconsistent sensitivity experiment"):
    if not ok:
        raise ValueError(why)


def _write(p, data):
    with open(p, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def save(p, obj):
    raw = canonical(obj) + b"\n"
    _write(p, raw)
    return sha256(raw).hexdigest()


def example():
    """Synthetic ID arithmetic, useful for exercising an installed model only."""
    return {split: [dict(first=[a, 19, 18, 15, 33, 12, 11, 17],
                         gap=[15, a, 11, 17], target=a + 64)
                    for a in range(start, start + 4)]
            for split, start in zip(SPLITS, (20, 24), strict=True)}


def decode(doc):
    """Turn a compact numeric specification into a private packet of matched pairs."""
    _need(type(doc) is dict and set(doc) == set(SPLITS), "expected calibration and test")
    groups = {}
    for split in SPLITS:
        items = doc[split]
        _need(type(items) is list and 1 <= len(items) <= 128, "expect 1–128 pairs per split")
        pairs = []
        for item in items:
            _need(type(item) is dict and set(item) == {"first", "gap", "target"}, "bad pair")
            first, gap, target = item["first"], item["gap"], item["target"]
            _need(type(first) is list and type(gap) is list, "expected token lists")
            pairs.append((dict(tokens=first, target=target, source=None),
                          dict(tokens=first + [target] + gap, target=target, source=len(first))))
        groups[split] = pairs
    groups["family"] = ["sample"] * len(groups["test"])
    validate(groups)
    return groups


def validate(groups):
    _need(type(groups) is dict and set(groups) == {*SPLITS, "family"})
    seen = set()
    for split in SPLITS:
        head_rank.validate(groups[split])
        for pair in groups[split]:
            for row in pair:
                prefix = tuple(row["tokens"])
                _need(prefix not in seen, "repeated prefix across partitions")
                seen.add(prefix)
    family = groups["family"]
    _need(type(family) is list and len(family) == len(groups["test"])
          and all(type(f) is str and f in ("sample", "stdlib", "numpy") for f in family),
          "family labels must be public and aligned")


def _scores(model, rows, charge):
    scored = []
    for i in range(0, len(rows), 4):
        scored.extend(head_probe.probe(model, rows[i:i+4], charge=charge)["rows"])
    _need(len(scored) == len(rows))
    return scored


def _public(scored, rows):
    return [dict(logp=s["logp"], correct=s["top1"] == r["target"])
            for s, r in zip(scored, rows, strict=True)]


def _measure(parent, edit, ids, family):
    effects = []
    for j, (key, group) in enumerate(zip(ids, family, strict=True)):
        first, repeat = 2*j, 2*j + 1
        f, r = (parent[i]["logp"] - edit[i]["logp"] for i in (first, repeat))
        effects.append(dict(id=key, family=group, first_drop=f, repeat_drop=r,
                            selective=r - abs(f),
                            first_flip=parent[first]["top1"] != edit[first]["top1"],
                            repeat_flip=parent[repeat]["top1"] != edit[repeat]["top1"]))
    return effects


def _view(effects, ids, parent, edit, inputs):
    rows = []
    for i, (p, e, row) in enumerate(zip(parent, edit, inputs, strict=True)):
        part = "repeat" if i % 2 else "first"
        rows.append(dict(id=f"{ids[i//2]}-{part}", group=part,
                         before=p["top1"] == row["target"], after=e["top1"] == row["target"]))
    metrics = {
        "Mean repeat drop": math.fsum(e["repeat_drop"] for e in effects)/len(effects),
        "Max first drift": max(abs(e["first_drop"]) for e in effects),
        "Positive pairs": sum(e["selective"] > 0 for e in effects),
        "Top choice flips": sum(e["first_flip"] + e["repeat_flip"] for e in effects),
    }
    plots = [dict(title="Log probability change · parent minus ablated",
                  x=["First", "Repeat", "Selective"], y=list(ids[i:i+64]),
                  z=[[e["first_drop"], e["repeat_drop"], e["selective"]]
                     for e in effects[i:i+64]]) for i in range(0, len(effects), 64)]
    return dict(metrics=metrics, plots=plots, pairs=rows)


def _plots(scores):
    return [dict(title=name.capitalize(), x=[f"H{i}" for i in range(len(m[0]))],
                 y=[f"L{i}" for i in range(len(m))], z=m) for name, m in scores.items()]


def _change(model, spec):
    w = model.get_parameter(spec["site"]).detach()
    import torch
    block = w[:, spec["start"]:spec["stop"]].double()
    norm = torch.linalg.vector_norm(block).item()
    full = torch.linalg.vector_norm(w, dtype=torch.float64).item()
    _need(0 < norm <= full * (1 + 1e-10) and math.isfinite(full))
    return dict(name=spec["site"], shape=spec["shape"], l2=norm, relative=norm/full,
                max_abs=float(block.abs().max()), changed=spec["changed"],
                before=spec["parent"], after=spec["result"])


def run(loader, assignment, private, view, *, charge=None, verify_rank=None):
    """One diagnostic on a trusted, dedicated model. Never promotes an edit.

    loader() must return a new (model, tokenizer) each time. assignment(tokenizer)
    returns a private calibration/test/family packet. charge(phase, **counts)
    fires before model work. The caller owns a fresh Run and closes it on exit.
    """
    counts = Counter()
    previous = Counter()
    phase = "setup"
    start = time.monotonic()

    def debit(**cost):
        if charge is not None:
            charge(phase, **cost)
        counts.update(cost)

    def bill(stage, n, positions):
        debit(**{stage + "_calls": 1, stage + "_rows": n, stage + "_positions": positions})

    def publish(action, title, note="", **kwargs):
        view.emit(action, title, note, cost=dict(counts - previous), **kwargs)
        previous.update(counts - previous)

    private = Path(private)
    private.mkdir(mode=0o700, parents=True, exist_ok=False)
    publish("inspect", "Prepare two separate model loads",
            "Six ranking rules each nominate one query head. Every nomination gets a physical test.")
    report = dict(format=FORMAT, order=list(ORDER), receipts={}, scores={}, effects={}, reload={})
    reference = {}
    for cold in (False, True):
        prefix = "replay" if cold else "primary"
        phase = prefix + "/load"
        debit(loads=1)
        model, tok = loader()
        state = residual_model.identity(model)
        shape = head_probe.layout(model)
        _need(shape["query_heads"] <= 64 and shape["layers"] <= 64)
        if not cold:
            phase = "assignment"
            groups = assignment(tok)
            validate(groups)
            _need(all(x < shape["vocab"] for split in SPLITS for pair in groups[split] for row in pair
                      for x in (*row["tokens"], row["target"])), "ID outside model vocabulary")
            save(private/"pairs.json", groups)
            family = groups["family"]
            ids = [f"p{i:03}" for i in range(len(family))]
            inputs = [row for pair in groups["test"] for row in pair]
            report.update(identity=state, layout=shape, ids=ids, family=family,
                          n_calibration=len(groups["calibration"]))
            publish("inspect", "Fix both partitions before scoring",
                    "Each pair has a first mention and a repeated target with the same two-token suffix.",
                    metrics={"Calibration pairs": report["n_calibration"], "Evaluation pairs": len(ids),
                             "Layers": shape["layers"], "Query heads": shape["query_heads"]},
                    tags={"State": state["state_sha256"]})
            phase = "calibration"
            cal = head_rank.collect(model, groups["calibration"], charge=bill)
            nominees = cal["nominees"]
            _need(tuple(nominees) == ORDER)
            if verify_rank is not None:
                verify_rank(cal)
            report.update(nominees=nominees, maps=cal["maps"])
            rank_hash = save(private/"calibration.json",
                             dict(inputs=[a.tolist() for a in cal["inputs"]], rows=cal["rows"],
                                  nominees=nominees, maps=cal["maps"]))
            del cal
            publish("propose", "Freeze all six nominations",
                    "Colors show calibration scores. Full head removal may disagree with a local derivative.",
                    plots=_plots(report["maps"]),
                    tags={**{k: f"L{v['layer']} H{v['head']}" for k, v in nominees.items()},
                          "Calibration digest": rank_hash})
        else:
            _need(state == report["identity"] and shape == report["layout"], "different reload parent")
            publish("verify", "Reload the original checkpoint",
                    "Replay all six patches from their saved bytes, including duplicate nominations.")

        def measure(key):
            result = _scores(model, inputs, bill)
            if cold:
                _need(canonical(reference[key]) == canonical(result), "fresh replay differed")
            else:
                reference[key] = result
            return result

        phase = prefix + "/parent"
        parent = measure("parent")
        target = report["reload" if cold else "scores"]
        target["parent"] = _public(parent, inputs)
        publish("inspect", "Score the unmodified model" if not cold else "Confirm the same baseline",
                metrics={"Correct": sum(r["correct"] for r in target["parent"]), "Prefixes": len(inputs)})
        seen = {}
        for policy in ORDER:
            phase = prefix + "/" + policy
            nom = nominees[policy]
            layer, head = nom["layer"], nom["head"]
            path = private / (policy + ".head")
            debit(ablations=1)
            if cold:
                spec = report["receipts"][policy]
                patch = head_edit.HeadPatch.load(path, expected=spec)
                with patch.branch(model):
                    result = measure(policy)
            else:
                spec = head_edit.spec(model, layer, head)
                change = _change(model, spec)
                with head_edit.ablated(model, layer, head, expected=spec) as patch:
                    _need(patch.save(path) == spec)
                    result = measure(policy)
                report["receipts"][policy] = spec
            _need(head_edit.spec(model, layer, head) == spec, "restoration differed")
            _need(seen.setdefault((layer, head), result) == result, "duplicate nomination changed")
            target[policy] = _public(result, inputs)
            effect = _measure(parent, result, ids, family)
            label = f"{policy.capitalize()} · L{layer} H{head}"
            if cold:
                _need(report["effects"][policy] == effect)
                publish("verify", label, "Cold replay matches every target score and winning token.",
                        tags={"Patch": spec["patch_sha256"]})
            else:
                report["effects"][policy] = effect
                publish("intervene", label,
                        "Zeroed one output column block for all positions. Restored the parent before moving on.",
                        changes=[change], tags={"Patch": spec["patch_sha256"]},
                        **_view(effect, ids, parent, result, inputs))
        phase = prefix + "/restored"
        restored = measure("restored")
        target["restored"] = _public(restored, inputs)
        _need(restored == parent and residual_model.identity(model) == state, "parent drift")
        publish("verify", "Verify restoration after " + prefix,
                "The state digest and all baseline decisions agree. One head per branch.")
        del measure
        ref = weakref.ref(model)
        del model, tok
        gc.collect()
        _need(ref() is None, "loader retained a model")
    _need(report["scores"] == report["reload"])
    save(private/"verification.json", reference)
    report.update(counts=dict(counts), seconds=time.monotonic()-start, verified=True)
    publish("finish", "All six patch files reproduced",
            "This experiment measures sensitivity. A successful replay gives no guarantee of selective behavior.",
            metrics={"Unique heads": len(seen), "Backbone rows": counts["backbone_rows"],
                     "Reverse rows": counts["reverse_rows"]})
    return report


def main(argv=None):
    parser = ArgumentParser(prog="weightloom heads",
                            description="Rank six heads and replay physical ablations on a local model.")
    cmd = parser.add_subparsers(dest="action", required=True)
    sample = cmd.add_parser("sample", help="write a fictional token-ID example")
    sample.add_argument("file", type=Path)
    test = cmd.add_parser("run", help="two fresh local eager CPU loads")
    test.add_argument("file", type=Path)
    test.add_argument("out", type=Path)
    test.add_argument("--model-dir", required=True, type=Path)
    test.add_argument("--watch", action="store_true")
    opts = parser.parse_args(argv)
    try:
        if opts.action == "sample":
            save(opts.file, example())
            print("Created fictional token IDs. Replace with your own tokenizer-specific pairs for research.")
            return 0
        with opts.file.open("rb") as f:
            raw = f.read((1 << 20) + 1)
        _need(len(raw) <= 1 << 20, "input too large")
        packet = decode(parse(raw))
        from .head_plot import render
        from .editor import _watch
        opts.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        display = opts.out/"display"
        display.mkdir(mode=0o700)
        import torch
        torch.set_num_threads(1)
        with _watch(display, opts.watch) as t:
            with Run(display, task="heads", title="Which attention heads matter?",
                     model="Local CPU · FP32", actor="Six deterministic ranking rules", kind="Diagnostic",
                     goal="Compare repeated-target sensitivity to first-use disturbance.") as view:
                report = run(lambda: swap_lab.load_local(opts.model_dir), lambda tok: packet,
                             opts.out/"private", view)
            html = render(report).encode()
            _write(opts.out/"heads.html", html)
            digest = save(opts.out/"report.json", report)
            print(canonical(dict(counts=report["counts"], report_sha256=digest,
                                 run=view.id, head=view.head, verified=True)).decode(), flush=True)
            if t is not None:
                print("Press Ctrl-C to close the local viewer.", file=sys.stderr, flush=True)
                try:
                    t.join()
                except KeyboardInterrupt:
                    pass
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Heads stopped ({type(exc).__name__}). Check input IDs, model, dependencies and fresh paths. "
              "Withhold incomplete results.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
