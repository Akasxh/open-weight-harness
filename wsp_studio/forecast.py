"""Forecast interference, then check six real penultimate MLP interventions per job.

The trusted caller supplies a local loader. Keep the private output directory
off the display path. A score is a next-token measurement on these rows only.
"""
from __future__ import annotations

from collections import Counter
import gc
from hashlib import sha256
import math
from pathlib import Path
import time
import weakref

import numpy as np

from . import down_probe, interference, rank_patch, residual_model
from .head_lab import save
from .record import canonical, parse


FORMAT = "wsp.forecast.v1"
IDS = tuple(f"T{i}{k}" for i in (1,2,3) for k in ("R","O"))
SLOTS = ("T1","T2","T3","P1","P2","P3","P4","P5")


def _need(ok, why="inconsistent interference trial"):
    if not ok:
        raise ValueError(why)


def validate_jobs(jobs):
    _need(type(jobs) is list and 1 <= len(jobs) <= 12, "supply 1–12 jobs")
    seen = set()
    for job in jobs:
        _need(type(job) is dict and set(job) == {"id","target","prompts","controls"})
        _need(type(job["id"]) is str and 1 <= len(job["id"]) <= 64 and job["id"] not in seen)
        seen.add(job["id"])
        _need(type(job["target"]) is str and 0 < len(job["target"]) <= 32 and "\x00" not in job["target"])
        for side, n in (("prompts",3),("controls",5)):
            rows = job[side]
            _need(type(rows) is list and len(rows) == n and all(
                type(t) is str and t.strip() and "\x00" not in t and len(t) <= 512 for t in rows)
                  and len(set(rows)) == n, "need three unique prompts and five unique controls")


def encode(tokenizer, job, *, charge=None):
    """Use complete encodings to reject boundary-dependent targets and hidden truncation."""
    validate_jobs([job])
    texts = job["prompts"] + job["controls"]
    target = job["target"]
    all_texts = texts + [target] + [t+target for t in texts[:3]]
    if charge:
        charge(encodes=1, strings=12, characters=sum(map(len,all_texts)))
    encoded = tokenizer(all_texts, add_special_tokens=False, truncation=False,
                        padding=False, return_attention_mask=False)["input_ids"]
    _need(type(encoded) is list and len(encoded) == 12 and all(type(x) is list for x in encoded))
    if charge:
        charge(tokenizer_ids=sum(map(len,encoded)))
    _need(all(all(type(i) is int and i >= 0 for i in x) for x in encoded))
    _need(len(encoded[8]) == 1 and encoded[8][0] not in tokenizer.all_special_ids,
          "target must be one ordinary token when encoded alone")
    token = encoded[8][0]
    _need(all(1 <= len(x) <= 64 and not set(x).intersection(tokenizer.all_special_ids)
              for x in encoded[:8]), "use 1–64 ordinary tokens per prefix")
    _need(all(encoded[i]+[token] == encoded[9+i] for i in range(3)),
          "target is not a single continuation token at each boundary")
    _need(all((a == b) == (encoded[i] == encoded[j]) for i,a in enumerate(texts)
              for j,b in enumerate(texts)), "prefix collision")
    return dict(prefixes=encoded[:8], target=token)


def readout(logits, target, original=None):
    """Physical argmax and signed margins. Ties favor the lower token ID."""
    _need(isinstance(logits,np.ndarray) and logits.dtype == np.float32 and np.isfinite(logits).all()
          and logits.ndim == 2 and logits.shape[0] == 8 and type(target) is int
          and 0 <= target < logits.shape[1] and logits.shape[1] >= 2)
    winners = [int(x) for x in np.argmax(logits,axis=1)]
    refs = [target]*3 + list((winners if original is None else original)[3:])
    _need(len(refs) == 8)
    margins, rivals, ties = [], [], []
    for row, top, ref in zip(logits,winners,refs,strict=True):
        _need(type(ref) is int and 0 <= ref < row.size)
        other = row.copy()
        other[ref] = -np.inf
        rival = int(np.argmax(other))
        rivals.append(rival)
        margins.append(float(row[ref]) - float(row[rival]))
        if top != ref:
            other[ref] = row[ref]
            other[top] = -np.inf
        ties.append(bool(row[top] == other.max()))
    return dict(winners=winners, margins=margins, rivals=rivals, ties=ties)


def grade(before, after):
    """A safe result needs two new target wins, no lost hits and zero control changes."""
    for v in (before,after):
        _need(type(v) is list and len(v) == 8 and all(type(x) is bool for x in v))
    _need(all(before[3:]))
    gains = [s for s,a,b in zip(SLOTS,before,after,strict=True) if not a and b]
    losses = [s for s,a,b in zip(SLOTS,before,after,strict=True) if a and not b]
    return dict(gains=gains, losses=losses, eligible=len(gains) >= 2 and not losses)


def _public(obs, refs):
    return dict(hits=[a == b for a,b in zip(obs["winners"],refs,strict=True)],
                margins=obs["margins"], ties=obs["ties"])


def _rows(old, new):
    return [dict(id=key,group="target" if i<3 else "protected", before=a,after=b)
            for i,(key,a,b) in enumerate(zip(SLOTS,old,new,strict=True))]


def _duplicate_check(packet, scores):
    prefixes = packet["prefixes"]
    for i, a in enumerate(prefixes):
        for j, b in enumerate(prefixes[:i]):
            if a == b:
                _need(np.array_equal(scores[i],scores[j]), "a duplicate context scored differently")


def _digest(z):
    return sha256(memoryview(np.ascontiguousarray(z,dtype="<f4")).cast("B")).hexdigest()


def _trial(report, private, model, index, packet, cold, debit, emit):
    key = f"j{index:03}"
    folder = private/key
    prefixes, token = packet["prefixes"], packet["target"]

    def observe(label, capture=False):
        def charge(stage, rows, positions):
            debit(key+"/"+label, **{stage+"_calls":1,stage+"_rows":rows,stage+"_positions":positions})
        data = down_probe.observe(model,prefixes,capture=capture,charge=charge)
        _duplicate_check(packet,data["logits"])
        return data

    parent = observe("parent",capture=not cold)
    digest = _digest(parent["logits"])
    baseline = readout(parent["logits"],token)
    refs = [token]*3 + baseline["winners"][3:]
    public = _public(baseline,refs)
    if not cold:
        folder.mkdir(mode=0o700)
        save(folder/"assignment.json",packet)
        debit(key+"/plan",plans=1)
        started = time.monotonic()
        menu = interference.build_menu(**parent,target=token)
        plan_s = time.monotonic()-started
        frozen = menu.summary()
        _need(canonical(frozen["baseline"]) == canonical(baseline), "baseline disagreement")
        _need(tuple(item.id for item in menu.candidates) == IDS)
        prediction_hash = save(folder/"plan.json",frozen)
        data = dict(id=key,baseline=public,parent_digest=digest,candidates=[],
                    plan_sha256=prediction_hash,operations=menu.counts,plan_seconds=plan_s)
        report["jobs"].append(data)
        matrix = [_public(c["predicted"],refs)["margins"] for c in frozen["candidates"]]
        emit("propose",f"Job {index+1} · freeze six forecasts",
             "Next-token margins against the strongest alternative. T asks for a new token. P keeps the original winner.",
             plots=[dict(title="Forecast margins",x=list(SLOTS),y=list(IDS),z=matrix)],
             tags={"Forecast": prediction_hash},
             metrics={"Original target hits":sum(public["hits"][:3]),
                      "Projected vocabulary vectors":menu.counts["prediction_head_vectors"]})
        evidence = dict(parent=baseline)
    else:
        data = report["jobs"][index]
        _need(data["id"] == key and data["baseline"] == public and data["parent_digest"] == digest,
              "cold baseline differs")
        evidence = parse((folder/"observed.json").read_bytes())
        _need(canonical(evidence["parent"]) == canonical(baseline))
        emit("verify",f"Job {index+1} · replay six saved edits",
             "Rebuild the rounded weight matrix from each pair of vectors on a fresh checkpoint.")
    # Release borrowed tensors before any change to the checkpoint.
    del parent
    physical = {}
    for j, name in enumerate(IDS):
        path = folder/(name+".rank")
        debit(key+"/"+name,installations=1)
        if cold:
            record = data["candidates"][j]
            receipt = record["receipt"]
            patch = rank_patch.RankPatch.load(path,expected=receipt)
            with patch.branch(model):
                scores = observe(name)["logits"]
        else:
            c = menu.candidates[j]
            with rank_patch.installed(model,c.d,c.k) as patch:
                receipt = patch.save(path)
                scores = observe(name)["logits"]
        result = readout(scores,token,baseline["winners"])
        score_hash = _digest(scores)
        _need(physical.setdefault(receipt["result"],score_hash) == score_hash,"inconsistent duplicate edit")
        if cold:
            _need(name == record["id"] and score_hash == record["logits_sha256"]
                  and canonical(evidence[name]) == canonical(result), "physical replay changed")
        else:
            evidence[name] = result
            actual = _public(result,refs)
            predicted = _public(c.predicted.summary(),refs)
            fact = grade(public["hits"],actual["hits"])
            expected = grade(public["hits"],predicted["hits"])
            record = dict(id=name,change=receipt["change"],receipt=receipt,logits_sha256=score_hash,
                          predicted=predicted,actual=actual,observed_grade=fact,forecast_grade=expected,
                          key_fallback=c.key_fallback,calibration_status=c.calibration.status)
            data["candidates"].append(record)
            emit("intervene",f"Job {index+1} · {name}",
                 "Applied the patch across every position, measured eight prefixes and restored the original matrix.",
                 changes=[receipt["change"]],pairs=_rows(public["hits"],actual["hits"]),
                 plots=[dict(title="Next-token margin",x=list(SLOTS),y=["Baseline","Forecast","Physical"],
                             z=[public["margins"],predicted["margins"],actual["margins"]])],
                 metrics={"Predicted pass":int(expected["eligible"]), "Actual pass":int(fact["eligible"]),
                          "New target hits":len(fact["gains"]),"Lost winners":len(fact["losses"])},
                 tags={"Patch":receipt["patch_sha256"]})
    _need(_digest(observe("restored")["logits"]) == digest,"parent logits changed")
    if cold:
        data.update(reproduced=True)
        emit("verify",f"Job {index+1} · all six edits reproduced",
             "Every last-position logit matched. Rechecked the original after rollback.")
    else:
        data["observed_sha256"] = save(folder/"observed.json",evidence)
        data["distinct"] = len(physical)
        emit("inspect", f"Job {index+1} · original restored",
             "The reference model is unchanged. Each eligible patch still needs cold verification.",
             metrics={"Distinct edits":len(physical),
                      "Eligible":sum(x["observed_grade"]["eligible"] for x in data["candidates"])})


def run(loader, jobs, private, view, *, charge=None):
    """Return an ordinal-only report. No actor sees the physical census through this API.

    loader() returns (model, tokenizer). charge(phase, **cost) may reject an
    attempted operation. Use a fresh private directory and a separate Run.
    """
    validate_jobs(jobs)
    private = Path(private)
    private.mkdir(mode=0o700, parents=True, exist_ok=False)
    work = Counter()
    previous = Counter()
    start = time.monotonic()
    report = dict(format=FORMAT,jobs=[])

    def emit(*args, **kwargs):
        view.emit(*args,**kwargs,cost=dict(work-previous))
        previous.update(work-previous)

    def debit(phase, **cost):
        if charge:
            charge(side+"/"+phase,**cost)
        work.update(cost)

    emit("inspect","Measure forecast error on real weights",
         "Three target prompts, five protected prompts. Eligibility requires two new target hits and zero losses.")
    for cold,side in enumerate(("primary","reload")):
        debit("load",loads=1)
        model,tok = loader()
        state = residual_model.identity(model)
        _need(state["model_type"] == "qwen2", "requires a built-in Qwen2 model")
        if not cold:
            report.update(identity=state)
            packets = []
            for i, job in enumerate(jobs):
                packets.append(encode(tok,job,charge=lambda **d: debit(f"j{i:03}/encode",**d)))
            _need(max(t for p in packets for row in [*p["prefixes"], [p["target"]]] for t in row)
                  < state["vocab_size"], "out-of-range token")
        else:
            _need(state == report["identity"], "different reload identity")
        for i, packet in enumerate(packets):
            _trial(report,private,model,i,packet,cold,debit,emit)
        _need(residual_model.identity(model) == state, "checkpoint drift after edits")
        ref = weakref.ref(model)
        del model, tok
        gc.collect()
        _need(ref() is None,"loader retained the model")
    emit("finish","Fresh replay verified",
         "This measures eight contexts per job. A forecast alone cannot authorize a patch.",
         metrics={"Jobs":len(jobs),"Physical branches":work["installations"],"Loads":work["loads"]})
    report.update(seconds=time.monotonic()-start,work=dict(work),verified=True)
    return report


def check_report(report):
    """Check public transitions and count disagreements, including repeated candidates."""
    _need(report["format"] == FORMAT and report["verified"] is True
          and report["identity"]["model_type"] == "qwen2")
    n = len(report["jobs"])
    _need(1 <= n <= 12)
    w = report["work"]
    for k,v in dict(loads=2, encodes=n, strings=12*n, plans=n, installations=12*n,
                    backbone_calls=16*n, backbone_rows=128*n, backbone_positions=8192*n,
                    lm_head_calls=16*n, lm_head_rows=128*n, lm_head_positions=128*n).items():
        _need(w[k] == v and type(w[k]) is int)
    matrix = Counter()
    parent = None
    for i, job in enumerate(report["jobs"]):
        _need(job["id"] == f"j{i:03}" and job["reproduced"] is True and all(job["baseline"]["hits"][3:]))
        _need(tuple(x["id"] for x in job["candidates"]) == IDS)
        seen = {}
        for row in job["candidates"]:
            c = row["receipt"]
            parent = c["parent"] if parent is None else parent
            _need(c["parent"] == parent and c["change"] == row["change"]
                  and c["result"] == row["change"]["after"] and parent == row["change"]["before"])
            for k in ("predicted","actual","baseline"):
                x = job[k] if k=="baseline" else row[k]
                _need(len(x["margins"]) == len(x["ties"]) == len(x["hits"]) == 8)
                _need(all(type(t) is bool for t in x["ties"]+x["hits"]))
                _need(all(math.isfinite(m) and (m==0 or (m>0)==hit)
                          for m,hit in zip(x["margins"],x["hits"],strict=True)))
            fact = grade(job["baseline"]["hits"],row["actual"]["hits"])
            forecast = grade(job["baseline"]["hits"],row["predicted"]["hits"])
            _need(fact == row["observed_grade"] and forecast == row["forecast_grade"])
            _need(seen.setdefault(c["result"],row["logits_sha256"]) == row["logits_sha256"])
            matrix[(forecast["eligible"],fact["eligible"])] += 1
        _need(len(seen) == job["distinct"])
    return dict(jobs=n,branches=6*n,true_positive=matrix[True,True],false_positive=matrix[True,False],
                false_negative=matrix[False,True],true_negative=matrix[False,False])
