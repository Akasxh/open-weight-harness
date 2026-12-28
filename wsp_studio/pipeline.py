"""A bounded, deterministic standardization + ridge classifier removal diagnostic.

The five heads all use ±1 one-vs-rest targets, a free intercept, population
standard deviations, and a unit penalty in the standardized coordinate system.
An independent comparison can use StandardScaler and RidgeClassifier(solver="svd").
"""
from __future__ import annotations

import math
import os
import stat
from hashlib import sha256

import numpy as np

from .record import canonical, parse

TOL = 1e-8
ARMS = ("parent", "fresh", "stale", "center", "scale")
STAGES = {"parent": "Before deletion", "fresh": "Refit the complete pipeline",
          "stale": "Reuse the old scaler", "center": "Reuse only the old mean",
          "scale": "Reuse only the old variances"}
# Tight caps for CSV inputs and serialized outputs. Trusted operator controls parent directories.
MAX_INPUT = 8 << 20
MAX_HEAD = 4 << 20
MAX_REPORT = 32 << 20


def need(ok, message="Inconsistent pipeline result"):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, maximum=MAX_INPUT):
    """Limit reads to regular files. Never follow a final symbolic link."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        info = os.fstat(f.fileno())
        need(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= maximum, "Invalid file")
        raw = f.read(maximum + 1)
        need(len(raw) == info.st_size, "Size changed")
        return raw


def write(path, raw):
    """Preserve even partial attempts. No implicit overwrite or retry."""
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600), "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def _stats(x):
    mean = x.mean(axis=0)
    var = x.var(axis=0)
    constant = np.all(x == x[0], axis=0)
    var[constant] = 0.
    divisor = np.where(constant, 1., np.sqrt(var))
    need(np.isfinite(divisor).all() and np.all(divisor >= 1e-10),
         "Check extremely small feature scales or choice of units")
    return mean, var, divisor


def retained(data, request):
    """Preserve original order and identity even for rows with identical features."""
    train, test, drop = data["train"], data["test"], request["remove"]
    need(all(type(ids) is list and all(type(i) is str and i for i in ids)
             for ids in (train,test,drop)), "Invalid ID lists")
    rows = {r["id"]: r for r in data["rows"]}
    need(len(rows) == len(data["rows"]) == len(train)+len(test)
         and set(rows) == set(train) | set(test) and not set(train).intersection(test),
         "Assignment mismatch")
    excluded = set(drop)
    need(len(drop)==len(excluded) and excluded < set(train), "Invalid removal")
    keep = [i for i in train if i not in excluded]
    labels = sorted(set(r["label"] for r in rows.values()))
    need(2 <= len(labels) <= 16 and {rows[i]["label"] for i in keep} == set(labels),
         "Every class needs retained examples")
    return keep, rows, labels


def _fit(x, y, stats, count):
    center, var, scale = stats
    # Append square-root-penalty rows, leaving the last column (intercept) free.
    d, k = x.shape[1], y.shape[1]
    z = (x-center)/scale
    design = np.vstack((np.column_stack((z, np.ones(len(z)))),
                        np.column_stack((np.eye(d), np.zeros(d)))))
    target = np.vstack((y, np.zeros((d,k))))
    wb, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    need(rank == d+1 and np.isfinite(wb).all(), "Numerical fit failed")
    return {"count":count, "mean":center.tolist(), "variance":var.tolist(),
            "scale":scale.tolist(), "weight":wb[:-1].tolist(), "bias":wb[-1].tolist()}


def raw_map(head):
    slope = np.asarray(head["weight"])/np.asarray(head["scale"])[:,None]
    intercept = np.asarray(head["bias"])-np.asarray(head["mean"]) @ slope
    return slope, intercept


def _max(x):
    result = float(np.max(np.abs(x)))
    need(math.isfinite(result), "Nonfinite result")
    return result


def difference(x,y):
    return _max(np.asarray(x)-np.asarray(y))


def score(head, probes):
    z = (probes - np.asarray(head["mean"]))/np.asarray(head["scale"])
    return z @ np.asarray(head["weight"]) + np.asarray(head["bias"])


def outcomes(scores, labels):
    best = np.argmax(scores,axis=1)
    others = scores.copy()
    t = np.arange(len(labels))
    others[t, labels] = -np.inf
    gap = scores[t, labels] - np.max(others,axis=1)
    tie = (scores == np.max(scores,axis=1,keepdims=True)).sum(axis=1)>1
    return best, gap>0, tie, gap


def compare(case, arm, reference="fresh"):
    x,y = (case["variants"][name] for name in (arm,reference))
    truth = [row["label"] for row in case["probes"]]
    def ids(mask):
        return [p["id"] for p,v in zip(case["probes"],mask,strict=True) if v]
    a,b = np.asarray(x["scores"]), np.asarray(y["scores"])
    p,h,t,_ = outcomes(a,truth)
    q,i,u,_ = outcomes(b,truth)
    def near(values):
        top = np.partition(values, -2, axis=1)[:, -2:]
        return (top[:,1]-top[:,0]) <= TOL
    err = {k:difference(x[k],y[k]) for k in ("mean","variance","scale","slope","intercept","scores")}
    gap_delta = np.ptp(a-b, axis=1)
    return dict(error=err, count_changed=x["count"]!=y["count"],
                state_changed=max(err[k] for k in ("mean","variance","scale"))>TOL,
                map_changed=max(err["slope"],err["intercept"])>TOL,
                test_scores_changed=err["scores"]>TOL,
                contrasts_changed=_max(gap_delta)>TOL,
                hits=int(h.sum()), reference_hits=int(i.sum()),
                winners_changed=ids(p!=q), gains=ids(h & ~i), losses=ids(i & ~h),
                ties=ids(t), reference_ties=ids(u),
                near_boundary=ids(near(a)|near(b)))


def work(n,r,t):
    """Row charges per operation. Per-arm reuses are counted again."""
    return dict(scaler_fit_rows=n+r, train_transform_rows=n+4*r, head_fit_rows=n+4*r,
                test_transform_rows=5*t, scored_rows=5*t, raw_replay_rows=5*t,
                residual_rows=r)


def _pair_summary(case, arm):
    labels = [row["label"] for row in case["probes"]]
    before, after = [outcomes(np.asarray(case["variants"][name]["scores"]),labels)[1]
                     for name in ("fresh",arm)]
    return [dict(id=f"p{n:04}",group="probe",before=bool(a),after=bool(b))
            for n,(a,b) in enumerate(zip(before,after,strict=True),1)]


def _verify_controls(case, keep, y, heads):
    # Centering is absorbed by the free intercept. Changing the scaling changes
    # the ridge penalty in raw coordinates. Check both isolated controls.
    for left, right in (("center","fresh"),("scale","stale")):
        c = compare(case,left,right)
        need(not any((c["map_changed"],c["test_scores_changed"],c["winners_changed"],
                      c["gains"],c["losses"],c["ties"]!=c["reference_ties"])), "Control failed, inspect conditioning or ties")
    if case["removed"] == 0:
        for name in ARMS:
            c = compare(case,name)
            need(not any((c["count_changed"],c["state_changed"],c["map_changed"],c["test_scores_changed"],
                          c["winners_changed"],c["gains"],c["losses"],c["ties"]!=c["reference_ties"])), "No-op disagrees")
    v = keep-keep.mean(axis=0)
    rhs = v.T @ (y-y.mean(axis=0))
    gram = v.T @ v
    old = np.asarray(heads["stale"]["scale"])
    new = np.asarray(heads["fresh"]["scale"])
    slope, _ = raw_map(heads["stale"])
    fresh, _ = raw_map(heads["fresh"])
    r = (new**2-old**2)[:,None]*slope
    # Absolute residuals depend on units. Check algebra relative to data scale.
    multiplier = 1+_max(rhs)
    empirical = (gram+np.diag(new**2)) @ slope - rhs
    residual = (gram+np.diag(new**2)) @ fresh - rhs
    err = max(difference(r,empirical),_max(residual))/multiplier
    need(err <= TOL, "Poor conditioning for residual check")
    return {"residual_max":_max(r), "scaled_residual_check_error":err}


def evaluate(data, request, features, file, trace=None):
    """Fit five variants, persist and reload before scoring. No automatic release."""
    keep, rows, classes = retained(data,request)
    train, test = data["train"],data["test"]
    n,r,t = len(train),len(keep),len(test)
    need(1<=len(features)<=128 and len(set(features))==len(features) and n<=4096 and 1<=t<=1024)
    def x(ids):
        a = np.asarray([rows[i]["x"] for i in ids],dtype=np.float64)
        need(a.shape==(len(ids),len(features)) and np.isfinite(a).all() and _max(a)<=1e6)
        return a
    def y(ids):
        return np.asarray([[1. if rows[i]["label"]==c else -1. for c in classes] for i in ids])
    all_x,all_y = x(train), y(train)
    rx,ry,px = x(keep),y(keep),x(test)
    bill = work(n,r,t)
    case = dict(id=request["id"],dataset=data["id"],training=n,removed=n-r,classes=classes,
                features=features,probes=[dict(id=i,label=classes.index(rows[i]["label"])) for i in test],
                variants={})
    if trace is not None:
        trace.emit("partition","Check the requested IDs",
                   "Reserve the entire row budget now, including reload and controls. "
                   "On failure this is an upper charge. Compare all probes against the retained-only refit.",
                   metrics={"Training":n,"Removed":n-r,"Kept":r,"Probes":t},
                   cost=bill)
    with np.errstate(over="raise",invalid="raise",divide="raise"):
        full, new = _stats(all_x), _stats(rx)
        stats = dict(parent=full, fresh=new, stale=full, center=(full[0],new[1],new[2]),
                     scale=(new[0],full[1],full[2]))
        heads={}
        for name in ARMS:
            parent = name=="parent"
            x0,y0 = (all_x,all_y) if parent else (rx,ry)
            heads[name]=_fit(x0,y0,stats[name], n if name in ("parent","stale") else r)
            if trace is not None:
                trace.emit("fit",STAGES[name], "Fit a fresh ridge head with an unpenalized intercept.",
                           metrics={"Head rows":len(x0),"Scaler count":heads[name]["count"]})
        artifact=canonical(dict(format=1,arms=heads,classes=classes,features=features))+b"\n"
        need(len(artifact)<=MAX_HEAD)
        write(file,artifact)
        saved = read(file, MAX_HEAD)
        need(saved==artifact, "Reload changed a head")
        heads=parse(saved)["arms"]
        for name,head in heads.items():
            m,b = raw_map(head)
            a = score(head,px)
            check = px @ m + b
            need(difference(a,check)<=TOL, "Canonical map disagrees")
            target = [p["label"] for p in case["probes"]]
            need(all(np.array_equal(z,w) for z,w in zip(outcomes(a,target)[:3],
                                                       outcomes(check,target)[:3],strict=True)),
                 "Label, tie or strict correctness changed in raw coordinates")
            case["variants"][name]=dict(count=head["count"],mean=head["mean"],
                scale=head["scale"],variance=head["variance"],slope=m.tolist(),intercept=b.tolist(),
                scores=a.tolist())
        diagnostic=_verify_controls(case,rx,ry,heads)
        if trace is not None:
            for name in ARMS:
                c=compare(case,name)
                trace.emit("compare",STAGES[name],
                           "Before is the complete retained-only refit. After is this variant. "
                           "Rows use private display ordinals.",
                           metrics={"Changed winners":len(c["winners_changed"]),
                                    "Largest score difference":c["error"]["scores"],
                                    "Largest slope difference":c["error"]["slope"]},
                           pairs=_pair_summary(case,name))
            trace.emit("verify","Check both isolated controls",
                       "Changing only the mean is absorbed by the fitted intercept. "
                       "Old scales recover the cached-transform score function.",
                       tags={"artifact":digest(saved)})
    return dict(case=case,work=bill,retained=keep,diagnostic=diagnostic,artifact=digest(saved))
