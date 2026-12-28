"""Run a reversible tag migration on a dedicated, local CPU causal decoder.

The shared features stay fixed. The adapter changes the whole next-token
distribution, even on unrelated text. Use this only on an isolated router.
"""
from __future__ import annotations

import gc
import os
import re
import weakref
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import residual_model as lm
from . import tag_patch, tag_routes as route
from .record import canonical

LABELS = list("1234567")
STATES = route.STATES


def _need(cond, msg="invalid routing experiment"):
    if not cond:
        raise ValueError(msg)


def _field(text, limit):
    return (type(text) is str and 0 < len(text) <= limit and text.isascii()
            and text.isprintable() and text == text.strip())


def validate(catalogs):
    _need(type(catalogs) is list and 1 <= len(catalogs) <= 6)
    for c in catalogs:
        _need(type(c) is dict and c.keys() == {"id", "domain", "topics"}
              and _field(c["id"], 16) and re.fullmatch("[a-z][a-z0-9-]*", c["id"])
              and _field(c["domain"], 80) and type(c["topics"]) is list and len(c["topics"]) == 4)
        for t in c["topics"]:
            _need(type(t) is dict and t.keys() == {"name", "scope", "examples"}
                  and _field(t["name"], 80) and _field(t["scope"], 160)
                  and type(t["examples"]) is list and len(t["examples"]) == 4
                  and all(_field(x, 160) for x in t["examples"]))
        _need(len({t["name"].casefold() for t in c["topics"]}) == 4)
        _need(len({s.casefold() for t in c["topics"] for s in t["examples"]}) == 16)
    _need(len({c["id"] for c in catalogs}) == len(catalogs))


def _planes(catalogs, fresh):
    _need(type(fresh) is list and len(fresh) == len(catalogs))
    planes = {}
    for c, d in zip(catalogs, fresh):
        _need(type(d) is dict and d.keys() == {"id", "examples"} and d["id"] == c["id"]
              and type(d["examples"]) is list and len(d["examples"]) == 4)
        _need(all(type(pair) is list and len(pair) == 2 and all(_field(s, 160) for s in pair)
                  for pair in d["examples"]))
        texts = [s for pair in d["examples"] for s in pair]
        _need(len({s.casefold() for s in texts + _train(c)}) == 24, "use distinct checks")
        planes[c["id"]] = texts
    return planes


def _train(c):
    return [s for topic in c["topics"] for s in topic["examples"]]


def _save(path, data):
    with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as dst:
        dst.write(canonical(data) + b"\n")
        dst.flush()
        os.fsync(dst.fileno())


def _bytes(z):
    return sha256(memoryview(np.ascontiguousarray(z))).hexdigest()


def _direct(model, encoded):
    """Independent hook-free cold observation. Use the primary left padding convention."""
    import torch
    n, length = len(encoded), max(map(len, encoded))
    x = torch.tensor([[0] * (length - len(e)) + e for e in encoded], dtype=torch.long, device="cpu")
    mask = torch.tensor([[0] * (length - len(e)) + [1] * len(e) for e in encoded],
                        dtype=torch.long, device="cpu")
    pos = torch.tensor([[0] * (length - len(e)) + list(range(len(e))) for e in encoded],
                       dtype=torch.long, device="cpu")
    stamp = lm._stamp(model)
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        reply = model(input_ids=x, attention_mask=mask, position_ids=pos, use_cache=False,
                      logits_to_keep=1, return_dict=True, output_attentions=False,
                      output_hidden_states=False)
        z = reply.logits
        _need(z.shape == (n, 1, model.config.vocab_size) and z.dtype == torch.float32
              and z.isfinite().all().item() and lm._stamp(model) == stamp)
        return None, z[:, 0].cpu().numpy().copy()


def _permute(reference, ids, state):
    """Map 000 outputs to a candidate. Every unselected vocabulary entry is unchanged."""
    moved = reference.copy()
    for i, b in enumerate(state):
        if b == "1":
            u, v = ids[i], ids[i+3]
            moved[:, [u, v]] = reference[:, [v, u]]
    return moved


def review(live, trial, ids, state):
    """Measure on eight fresh messages, two per topic. Count movement of errors too."""
    _need(type(state) is str and state in STATES)
    for v, n in ((live, 8), (trial, 8), (ids, 7)):
        _need(type(v) is list and len(v) == n and all(type(i) is int and 0 <= i < 200000 for i in v))
    _need(len(set(ids)) == 7)
    requested = [i for i in range(3) if state[i] == "1"]
    restored = [0] * 3
    retained_changes = lost_old = changed = correct = live_correct = 0
    desired = route.target(state)
    for k, (before, after) in enumerate(zip(live, trial)):
        i = k // 2
        changed += before != after
        correct += after == ids[desired[i]]
        live_correct += before == ids[route.target("000")[i]]
        if i in requested:
            restored[i] += before == ids[3+i] and after == ids[i]
            lost_old += before == ids[i] and after != ids[i]
        else:
            retained_changes += before != after
    ok = not retained_changes and not lost_old and all(restored[i] for i in requested)
    return dict(requested=len(requested), restored=restored, retained_changes=retained_changes,
                lost_old=lost_old, changed=changed, correct=correct, live_correct=live_correct,
                intact=ok, repair=bool(requested and ok))


def _summary(patch):
    old = patch.parent_rows.astype(np.float64)
    diff = patch.values.astype(np.float64) - old
    l2 = float(np.linalg.norm(diff))
    before = float(np.linalg.norm(old))
    summary = dict(name="Output rows for tags 1 to 7", shape=list(diff.shape), l2=l2,
                   relative=l2 / before if before else None, max_abs=float(np.abs(diff).max()),
                   changed=int(np.count_nonzero(diff)), before=patch.source, after=patch.head)
    tiles = np.array_split(diff, min(diff.shape[1], 24), axis=1)
    plot = dict(title="RMS change from checkpoint by hidden column block",
                x=[str(i+1) for i in range(len(tiles))], y=["Tag "+s for s in LABELS],
                z=np.stack([np.sqrt(np.mean(t*t, axis=1)) for t in tiles], axis=1).tolist())
    return summary, plot


def run(load, catalogs, fresh, store, view, *, charge=lambda phase, **cost: None):
    """Freeze all files before fresh() is consulted. Return operator-only case detail.

    load() must return a fresh CPU FP32 eval-mode decoder and its tokenizer
    on each of two calls. The caller owns the output parent. Do not publish
    store, the returned object or the private checks.
    """
    validate(catalogs)
    store = Path(store)
    store.mkdir(mode=0o700, exist_ok=False)
    trials, pins = {}, {}
    all_ids = parent = None
    encoded_digests = {}
    checks = {}
    original = sha256(canonical(catalogs)).hexdigest()

    def encode(c, side, texts):
        n = len(texts)
        prompts = [f"Customer request: {s}\nService category:" for s in texts]
        charge("encode", encodes=1, strings=n, characters=sum(map(len, prompts)),
               tokenizer_calls=n * 8 + 7, decoder_calls=7)
        ids, seq = lm.inputs(tok, LABELS, prompts, model.config.vocab_size)
        charge("tokens", tokenizer_ids=7 + 8 * sum(map(len, seq)) + 7 * n)
        key = c["id"] + "-" + side
        sig = sha256(canonical([ids, seq])).hexdigest()
        _need(encoded_digests.setdefault(key, sig) == sig)
        return ids, seq

    def observe(seq):
        n = len(seq)
        charge("cold" if cold else "primary", calls=1, rows=n, real_tokens=sum(map(len, seq)),
               positions=n*max(map(len, seq)), lm_head_calls=1, lm_head_rows=n)
        return _direct(model, seq) if cold else lm.forward(model, seq)

    def run_one(c):
        key = c["id"]
        result = trials[key]
        laws = {}
        for state in STATES:
            path = store / f"{key}-{state}.tag"
            charge("load_patch", patch_reads=1)
            p = tag_patch.load(path, expected=pins[key][state])
            _need(p.class_ids == all_ids and p.parent_identity == parent)
            charge("install", installations=1, **p.cost)
            with p.branch(model) as proof:
                answers = []
                hashes = {}
                for side in ("fit", "fresh"):
                    feats, z = observe(sequences[key][side])
                    if not cold:
                        _need(_bytes(feats) == result[side]["features"])
                    if state == "000":
                        laws[side] = z
                    else:
                        ref = _permute(laws[side], all_ids, state)
                        _need(_bytes(ref) == _bytes(z), "vocabulary permutation failed")
                    charge("ranks", argmax_rows=len(z))
                    winners = z.argmax(axis=1)
                    ties = int(((z == z.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum())
                    charge("ranks", tie_rows=ties)
                    _need(not ties, "full-vocabulary winner tie")
                    answers.extend(winners.tolist())
                    hashes[side] = _bytes(z)
            _need(proof["restored_sha256"] == parent["state_sha256"] and proof["digest"] == p.digest)
            item = dict(sha256=p.file_sha256, proof=proof, logits=hashes, winners=answers)
            if cold:
                _need(item == result["branches"][state], "fresh replay disagrees")
            else:
                result["branches"][state] = item
            fit = [all_ids[i] for i in route.target(state) for _ in range(4)]
            _need(answers[:16] == fit, "training behavior unavailable")
            delta, heatmap = _summary(p)
            view.emit("restore" if cold else "edit", f"{key} · {state} · " +
                      ("Cold replay" if cold else "Applied on a detached output"),
                      "Seven rows written. All other output rows checked. Original restored.",
                      changes=[delta], plots=[heatmap],
                      metrics={"Visible correct": 16, "Restored services": state.count("1")},
                      cost={"Physical passes": 2, "Rows": 24, "Cells written": proof["cells"]},
                      tags={"Patch SHA256": p.file_sha256, "Parent SHA256": proof["restored_sha256"]})

    for cold in (False, True):
        charge("load", loads=1)
        model, tok = load()
        ref = weakref.ref(model)
        charge("identity", model_identity_hashes=1)
        current = lm.identity(model)
        if parent is None:
            parent = current
        _need(parent == current and parent["vocab_size"] <= 200000 and not model.training)
        view.emit("inspect", "Reload the immutable checkpoint" if cold else "Bind the parent model",
                  "Read every parameter and buffer. Separate the input and output tables during edits.",
                  metrics={"Hidden size": parent["hidden_size"], "Vocabulary": parent["vocab_size"]},
                  tags={"State SHA256": parent["state_sha256"]})
        sequences = {c["id"]: {} for c in catalogs}
        for side in ("fit", "fresh"):
            if side == "fresh" and not cold:
                _need(original == sha256(canonical(catalogs)).hexdigest())
                _save(store / "commitment.json", dict(parent=parent, ids=all_ids, patches=pins,
                                                       fit_sha256=original))
                view.emit("save", "Freeze the complete history",
                          "All candidate files are pinned before any fresh message enters the model.",
                          metrics={"Versions": 8 * len(pins)})
                checks = _planes(catalogs, fresh())
                _need(original == sha256(canonical(catalogs)).hexdigest())
            for c in catalogs:
                key = c["id"]
                ids, seq = encode(c, side, _train(c) if side == "fit" else checks[key])
                if all_ids is None:
                    all_ids = ids
                _need(all_ids == ids)
                sequences[key][side] = seq
                hidden, z = observe(seq)
                view.emit("inspect", f"{key} · {side} · " + ("Compare original logits" if cold else "Measure checkpoint"),
                          "Reference forward pass on the unchanged model. Individual predictions stay private.",
                          cost={"Physical passes": 1, "Rows": len(seq)})
                result = trials.setdefault(key, dict(branches={}))
                if cold:
                    _need(result[side]["parent"] == _bytes(z), "pretrained model changed")
                    continue
                result[side] = dict(parent=_bytes(z), features=_bytes(hidden))
                if side == "fit":
                    charge("train", fits=1)
                    rows, result["fit_info"] = route.fit(hidden, z, ids)
                    before = lm.parent_rows(model, ids)
                    pins[key] = {}
                    for state in STATES:
                        charge("archive", artifacts=1)
                        patch = tag_patch.create(parent, ids, before, route.version(rows, state))
                        path = store / f"{key}-{state}.tag"
                        pins[key][state] = patch.save(path)
                        charge("stored", patch_bytes=path.stat().st_size)
                    _need(len(set(pins[key].values())) == 8)
                    view.emit("propose", f"{key} · Fit four services and build eight revisions",
                              "The first three tags can return to the previous assignment independently.",
                              metrics={"Training rows": 16, "Rank": result["fit_info"]["rank"],
                                       "Max fit residual": result["fit_info"]["max_abs_residual"]})
        for c in catalogs:
            run_one(c)
        charge("identity", model_identity_hashes=1)
        _need(lm.identity(model) == parent)
        del model, tok
        gc.collect()
        _need(ref() is None, "release the dedicated model before reloading")
    display = dict(format="wsp.tag-display.v1", model=parent["model_type"],
                   ids=all_ids, catalogs=[])
    for c in catalogs:
        result = trials[c["id"]]
        catalog = dict(id=c["id"], domain=c["domain"], names=[t["name"] for t in c["topics"]],
                       parent=parent["state_sha256"], branches={})
        for state, row in result["branches"].items():
            catalog["branches"][state] = dict(sha256=row["sha256"], winners=row["winners"], verified=True)
        display["catalogs"].append(catalog)
    return dict(display=display, parent=parent, encoded=encoded_digests, trials=trials)
