"""Compile eight competing final-block edits before seeing any transfer examples.

Each saved branch is independent. Private observations and weight factors stay
outside the display directory. This module never promotes a patch.
"""
from __future__ import annotations

from collections import Counter
import gc
from hashlib import sha256
from pathlib import Path
import time
import weakref

from . import forecast as f, last_probe, last_patch, ray_fit, ray_rivals, residual_model
from .head_lab import save
from .record import canonical, parse

ORDER = ("target", "mean", "span", "sham", "free", "guarded", "anchor", "average")
SIDES = ("fit", "transfer")
CAP = .1
FORMAT = "wsp.writes.v1"


def _need(ok, reason="inconsistent write evidence"):
    if not ok:
        raise ValueError(reason)


def _fingerprint(obj):
    return sha256(canonical(obj)).hexdigest()


def _factors(patch):
    return patch._factors(patch.receipt["shape"][0])


def _reference(before, target):
    return [target]*3 + before["winners"][3:]


def design(obs, target, *, seed):
    """Fit on eight rows only. No transfer data, outcome feedback or winner selection."""
    start = time.monotonic()
    joint = ray_fit.compile_fit(obs, target, seed=seed)
    first = time.monotonic()
    parent = f.readout(obs["logits"], target)
    hit = [w == target for w in parent["winners"][:3]]
    basic = ray_rivals.solve(obs["inputs"], joint["bounds"], hit)
    second = time.monotonic()
    # Demand part of each original gap, capped at 0.25 in original
    # logit units. Even a small positive gap avoids the closed tie face.
    floors = [(.5 if i < 3 and not hit[i] else min(.25, m / 2))
              for i, m in enumerate(parent["margins"])]
    guarded = ray_fit.ray_bounds(obs["logits"], joint["rms"], joint["projection"],
                                 _reference(parent, target), floors)
    guard = ray_rivals.solve(obs["inputs"], guarded, hit)
    done = time.monotonic()
    variants = {**joint["variants"], **basic["variants"], "guarded":guard["variants"]["free"]}
    _need(set(variants) == set(ORDER))
    return dict(variants=variants, d=joint["d"], projection=joint["projection"],
                info=dict(joint=joint["info"], basic=basic["info"], guarded=guard["info"],
                          floors=floors, extra_bounds=8*(obs["logits"].shape[1]-1),
                          seconds=dict(joint=first-start,basic=second-first,guarded=done-second)))


def _record(logits, packet, parent=None):
    f._duplicate_check(packet, logits)
    row = f.readout(logits, packet["target"], None if parent is None else parent["winners"])
    row["logits_sha256"] = f._digest(logits)
    return row


def _predict(observation, packet, parent, patch, projection):
    scores, exposure = last_probe.predict(observation, *_factors(patch), projection)
    return dict(forecast=_record(scores, packet, parent), exposure=exposure)


def _observe(model, packet, charge, key, capture=False):
    def spend(stage, n, positions):
        charge(key, **{stage+"_calls":1, stage+"_rows":n, stage+"_positions":positions})
    return last_probe.observe(model, packet["prefixes"], capture=capture, charge=spend)


def _pairs(key, side, old, new):
    return [dict(id=f"{key}-{side}-{r['id']}",group=f"{side} {r['group']}",
                 before=r["before"],after=r["after"]) for r in f._rows(old, new)]


def _overlaps(packet):
    p = packet["prefixes"]
    return [[f"T{i+1}",f"P{j+1}"] for i,x in enumerate(p[:3]) for j,y in enumerate(p[3:]) if x==y]


def _prepare(model, job, packet, private, seed, charge, emit):
    name = job["id"]
    where = name+"/fit"
    obs = _observe(model, packet, charge, where+"/parent", True)
    parent = _record(obs["logits"], packet)
    charge(where+"/solve", plans=1, proposals=len(ORDER), rival_suites=2)
    trial = design(obs, packet["target"], seed=seed)
    path = private/name
    overview = {"parent":parent, "methods":{}, "diagnostic":trial["info"]}
    for variant in ORDER:
        k = trial["variants"][variant]
        row = overview["methods"][variant] = dict(status="absent", relative=None)
        if k is None:
            continue
        charge(where+"/"+variant, roundings=1)
        patch = last_patch._prepare(model, trial["d"], k, materialize=False)[0]
        relative = patch.receipt["change"]["relative"]
        _need(relative is not None, "zero-norm parent")
        row.update(relative=relative)
        if relative > CAP:
            row.update(status="over_cap")
            continue
        charge(where+"/"+variant, projected_rows=8, stored_patches=1)
        receipt = patch.save(path/(variant+".rank"))
        row.update(status="planned",receipt=receipt,
                   **_predict(obs,packet,parent,patch,trial["projection"]))
    digest = save(path/"plan.json", overview)
    job.update(plan_sha256=digest)
    names = [k for k in ORDER if overview["methods"][k]["status"] == "planned"]
    plots = [] if not names else [dict(title="Fitted rows · estimated winner margins",
                                      x=list(f.SLOTS), y=names,
                                      z=[overview["methods"][k]["forecast"]["margins"] for k in names])]
    emit("propose",f"{name} · freeze the fit", "Three requests, five protected winners. "
         "No transfer inputs have been scored. Missing or over-budget proposals count as no save.",
         tags={"Commitment":digest},metrics={"Proposals":len(ORDER),"Stored":len(names),
                  "Repeated target and control prefixes":len(_overlaps(packet))},plots=plots)
    return overview, trial["projection"]


def _transfer(model, job, packet, private, fit, projection, charge):
    name = job["id"]
    obs = _observe(model, packet, charge, name+"/transfer/parent", True)
    parent = _record(obs["logits"], packet)
    outside = dict(parent=parent,methods={})
    for variant, row in fit["methods"].items():
        if row["status"] != "planned":
            continue
        patch = last_patch.RankPatch.load(private/name/(variant+".rank"),expected=row["receipt"])
        charge(name+"/transfer/"+variant,projected_rows=8)
        outside["methods"][variant] = _predict(obs,packet,parent,patch,projection)
    job.update(transfer_sha256=save(private/name/"forecast.json",outside))
    return outside


def _trial(model, job, packets, plans, private, cold, charge, emit):
    name = job["id"]
    path = private/name
    if cold:
        previous = parse((path/"observed.json").read_bytes())
        for side in SIDES:
            z = _observe(model,packets[side],charge,name+"/"+side+"/parent")["logits"]
            _need(_record(z,packets[side]) == plans[side]["parent"], "different cold parent")
    else:
        previous = {}
    measured, distinct = {}, {}
    for variant in ORDER:
        fit = plans["fit"]["methods"][variant]
        label = f"{name} · {variant}"
        if fit["status"] != "planned":
            if not cold:
                emit("inspect",label+" · no intervention", "No admissible patch was installed. "
                     "This row remains in the denominator.", tags={"Reason":fit["status"]})
            continue
        receipt = fit["receipt"]
        patch = last_patch.RankPatch.load(path/(variant+".rank"), expected=receipt)
        charge(name+"/"+variant, installations=1)
        branch = {}
        with last_patch.branch(model,patch):
            for side in SIDES:
                scores = _observe(model,packets[side],charge,name+"/"+variant+"/"+side)["logits"]
                branch[side] = _record(scores,packets[side],plans[side]["parent"])
        _need(distinct.setdefault(receipt["result"],branch)==branch,"identical edits disagreed")
        measured[variant] = branch
        if cold:
            _need(previous.get(variant)==branch, "different logits on replay")
            continue
        pairs, metrics, plots = [], {}, []
        for side in SIDES:
            parent = plans[side]["parent"]
            refs = _reference(parent,packets[side]["target"])
            old = f._public(parent,refs)["hits"]
            new = f._public(branch[side],refs)["hits"]
            pairs += _pairs(name,side,old,new)
            grade = f.grade(old,new)
            metrics.update({side+" gains":len(grade["gains"]),side+" losses":len(grade["losses"])})
            forecast = plans[side]["methods"][variant]["forecast"]
            plots.append(dict(title=side.capitalize()+" · signed margins",x=list(f.SLOTS),
                              y=["Parent","Forecast","Physical"],
                              z=[parent["margins"],forecast["margins"],branch[side]["margins"]]))
        emit("intervene",label, "Measured on the edited checkpoint. Each protected row must keep its "
             "original winner, even if that winner was wrong. Fresh replay is still pending.",
             pairs=pairs,metrics=metrics,plots=plots,changes=[receipt["change"]])
    for side in SIDES:
        restored = _observe(model,packets[side],charge,name+"/"+side+"/restored")["logits"]
        _need(_record(restored,packets[side]) == plans[side]["parent"], "restoration failed")
    if cold:
        _need(previous == measured, "extra or missing branch")
        emit("verify",name+" · checked every saved patch", "Measured scores agreed on a fresh model "
             "and after rollback. This check includes failed edits.",metrics={"Patches":len(measured)})
    else:
        job.update(observed_sha256=save(path/"observed.json",measured))
    return measured


def _present(key, packets, plans, measured):
    """Small display payload. Never put prompt strings or token IDs in events."""
    refs = {s:_reference(plans[s]["parent"],packets[s]["target"]) for s in SIDES}
    parent = {s:f._public(plans[s]["parent"],refs[s]) for s in SIDES}
    result = dict(id=key,conflicts=_overlaps(packets["fit"]),parent=parent,writes=[])
    for variant in ORDER:
        item = plans["fit"]["methods"][variant]
        recorded = item["status"] == "planned"
        _need(recorded == (variant in measured))
        parts = {}
        if recorded:
            for side in SIDES:
                before = plans[side]["parent"]
                obs = measured[variant][side]
                plan = plans[side]["methods"][variant]
                parts[side] = dict(actual=f._public(obs,refs[side]),
                                   forecast=f._public(plan["forecast"],refs[side]),
                                   exposure=plan["exposure"],changed=[
                                       a!=b for a,b in zip(before["winners"],obs["winners"],strict=True)])
        result["writes"].append(dict(id=variant,relative=item["relative"],sides=parts,
                                     status="verified" if recorded else item["status"]))
    return result


def _encode(tokenizer, job, key, side, charge, vocab):
    packet = f.encode(tokenizer,job,charge=lambda **c:charge(key+"/"+side+"/encode",**c))
    _need(max(t for row in [*packet["prefixes"],[packet["target"]]] for t in row)<vocab,
          "out-of-range token")
    return packet


def _disjoint(packets):
    # A deliberately duplicated teach/protect prefix may occur within fit.
    # No transfer prefix may coincide with a fitted prefix, on any job.
    sets = {s:{tuple(p) for packet in packets for p in packet[s]["prefixes"]} for s in SIDES}
    _need(not sets["fit"].intersection(sets["transfer"]), "fit and transfer overlap")
    for packet in packets:
        _need(packet["fit"]["target"]==packet["transfer"]["target"] and
              not _overlaps(packet["transfer"]), "inconsistent transfer rows")


def run(loader, fit, transfer, private, view, *, charge=None, seed=116000):
    """loader returns a new CPU model/tokenizer each time, transfer() returns jobs.

    Input is a list of forecast jobs. A fresh key is compiled per job. No
    checkpoint is edited until every proposal has been fixed. The transfer
    callback must return the same job IDs in order with disjoint new prefixes.
    """
    f.validate_jobs(fit)
    _need(type(seed) is int and 0 <= seed <= 2**32-13 and callable(transfer))
    private = Path(private)
    private.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    work, pending = Counter(), Counter()
    report = dict(format=FORMAT,seed=seed,cap=CAP,jobs=[],display={"jobs":[]})

    def emit(*args, **kwargs):
        view.emit(*args,**kwargs,cost=dict(pending))
        pending.clear()

    def debit(label, **delta):
        if charge is not None:
            charge(stage+"/"+label, **delta)
        work.update(delta)
        pending.update(delta)

    emit("inspect","Joint writes to the final MLP",
         "Freeze all patches before measuring fresh wording. Compare eight recipes to the same unedited parent.")
    packets, designs, projections = [], [], []
    for cold,stage in enumerate(("primary","reload")):
        debit("load",loads=1)
        model, tok = loader()
        state = residual_model.identity(model)
        _need(state["model_type"]=="qwen2", "a Qwen2 causal LM is required")
        if cold:
            _need(state == report["identity"], "loaded a different model")
        else:
            report["identity"] = state
            for i,src in enumerate(fit):
                key = f"j{i:03}"
                path = private/key
                path.mkdir(mode=0o700)
                packet = _encode(tok,src,key,"fit",debit,state["vocab_size"])
                job = dict(id=key,fit_sha256=save(path/"fit.json",packet))
                report["jobs"].append(job)
                packets.append(dict(fit=packet))
                plan, projection = _prepare(model, job, packet, private, seed+i, debit, emit)
                designs.append(dict(fit=plan))
                projections.append(projection)
            lock = [{k:j[k] for k in ("id","fit_sha256","plan_sha256")} for j in report["jobs"]]
            report["commitment"] = save(private/"commitment.json",lock)
            emit("decide", "All proposals frozen", "Each patch receipt binds the parent matrix and both factors. "
                 "Now measure the independently worded rows.",tags={"Commitment":report["commitment"]})
            other = transfer()
            f.validate_jobs(other)
            _need([(j["id"],j["target"]) for j in other] == [(j["id"],j["target"]) for j in fit],
                  "transfer order, job identity or target differs")
            for i,src in enumerate(other):
                job = report["jobs"][i]
                key = job["id"]
                packet = _encode(tok,src,key,"transfer",debit,state["vocab_size"])
                job["outside_sha256"] = save(private/key/"outside.json",packet)
                packets[i]["transfer"] = packet
            _disjoint(packets)
        for i,job in enumerate(report["jobs"]):
            if not cold:
                designs[i]["transfer"] = _transfer(model,job,packets[i]["transfer"],private,
                                                   designs[i]["fit"],projections[i],debit)
            measured = _trial(model, job, packets[i], designs[i], private, cold, debit, emit)
            if cold:
                report["display"]["jobs"].append(_present(job["id"],packets[i],designs[i],measured))
        _need(residual_model.identity(model) == state,"identity changed after rollback")
        handle = weakref.ref(model)
        del model, tok
        gc.collect()
        _need(handle() is None,"loader retained the model")
    report.update(work=dict(work),seconds=time.monotonic()-start)
    emit("finish","Both replays complete", "Cold verification checks stored edits. "
         "See fitted and transfer results separately before using a change.",
         metrics={"Jobs":len(fit),"Saved candidates":work["stored_patches"],
                  "Installs including replays":work["installations"],"Rows":work["backbone_rows"]})
    return report


def _pinned(path, digest):
    with Path(path).open("rb") as f0:
        data = f0.read((4<<20)+1)
    _need(len(data)<=4<<20 and sha256(data).hexdigest()==digest, "private record changed")
    return parse(data)


def check(report, private):
    """Reconstruct display and workload from the receipt-bound private files.

    This does not re-execute the model. Use a separately retained report digest.
    """
    from .write_score import score
    private = Path(private)
    _need(report["format"]==FORMAT and report["cap"]==CAP and report["identity"]["model_type"]=="qwen2")
    jobs = report["jobs"]
    _need(1<=len(jobs)<=12)
    lock = _pinned(private/"commitment.json",report["commitment"])
    _need(lock==[{k:j[k] for k in ("id","fit_sha256","plan_sha256")} for j in jobs])
    out, packets = [], []
    work = Counter(loads=2,encodes=2*len(jobs),strings=24*len(jobs),plans=len(jobs),
                   proposals=8*len(jobs),rival_suites=2*len(jobs))
    for i,item in enumerate(jobs):
        key = f"j{i:03}"
        path = private/key
        _need(item["id"]==key)
        packet = {s:_pinned(path/(k+".json"),item[k+"_sha256"])
                  for s,k in zip(SIDES,("fit","outside"),strict=True)}
        packets.append(packet)
        bank = {"fit":_pinned(path/"plan.json",item["plan_sha256"]),
                "transfer":_pinned(path/"forecast.json",item["transfer_sha256"])}
        _need(bank["fit"]["diagnostic"]["joint"]["seed"]==report["seed"]+i)
        observed = _pinned(path/"observed.json",item["observed_sha256"])
        _need(set(bank["fit"]["methods"])==set(ORDER))
        wanted = {k for k,j in bank["fit"]["methods"].items() if j["status"]=="planned"}
        _need(wanted==set(bank["transfer"]["methods"])==set(observed))
        _need({p.name for p in path.glob("*.rank")}=={v+".rank" for v in wanted})
        for variant in ORDER:
            row = bank["fit"]["methods"][variant]
            if row["status"] != "absent":
                work["roundings"] += 1
            if variant in wanted:
                patch = last_patch.RankPatch.load(path/(variant+".rank"), expected=row["receipt"])
                change = patch.receipt["change"]
                _need(row["relative"]==change["relative"] and row["relative"]<=CAP)
                work.update(stored_patches=1,projected_rows=16,installations=2)
        out.append(_present(key,packet,bank,observed))
    _disjoint(packets)
    pairs = len(jobs)*8 + 2*work["installations"]
    for stage,positions in (("backbone",512),("lm_head",8)):
        work.update({stage+"_calls":pairs,stage+"_rows":pairs*8,stage+"_positions":pairs*positions})
    _need(canonical(report["display"])==canonical({"jobs":out}),"published display differs")
    actual = report["work"]
    _need(all(type(n) is int and n>0 for n in actual.values()) and
          set(actual)==(set(work)|{"characters","tokenizer_ids"}) and
          all(actual[k]==n for k,n in work.items()),"inconsistent execution counts")
    return score(report["display"])
