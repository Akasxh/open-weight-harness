"""Compare the same request on two isolated decoder snapshots. No checkpoint writes."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import time

from .record import Run, canonical, parse, inspect_run, payload
from .tag_lab import _audit, _fit, _inventory, _need, _path, _pin, _read, _sha, _write

SIDES = ("left", "right")
_KEYS = ("action","title","note","metrics","cost","changes","plots","pairs","tags")
_FMT = "wsp.dual-receipt.v1"


def _labels(aliases):
    _need(type(aliases) is dict and set(aliases) == set(SIDES))
    for s in aliases.values():
        _need(type(s) is str and 0 < len(s) <= 48 and s.isprintable() and s == s.strip()
              and all(c.isalnum() or c in " ._()-+" for c in s))
    _need(len({s.casefold() for s in aliases.values()}) == 2)


def _side(display):
    """Read a dedicated child's stream. Never publish a private log or a file path."""
    if not display.exists():
        return None
    _need(display.is_dir() and not display.is_symlink())
    files = list(display.glob("*.studio.jsonl"))
    if not files:
        return None
    _need(len(files)==1)
    if not files[0].stat().st_size:
        return None
    trace = inspect_run(display, files[0].name.removesuffix(".studio.jsonl"))
    _need(trace["task"]=="tags" and len(trace["events"]) <= 24)
    return trace


def _event(e):
    return {k:e[k] for k in _KEYS}


def _observe(run, root, side):
    trace = _side(root/side/"display")
    if trace is None:
        return None
    for event in trace["events"][run.step:]:
        run.emit(**_event(event))
    return trace


def _link(run, root, side):
    observed = inspect_run(root/"display", side)
    actual = _side(root/side/"display")
    _need(actual and actual["status"]=="completed" and len(actual["events"]) == 24)
    _need(observed["head"] == run["observed"] and observed["status"]=="completed"
          and observed["model"]==run["model"] and actual["head"]==run["source"]
          and actual["id"]==run["run"]
          and canonical([_event(e) for e in actual["events"]]) ==
              canonical([_event(e) for e in observed["events"]]))


def _worker():
    """Process entry. Preserve attempted work even on a failed branch or a lost parent."""
    import resource
    from . import tag_lab

    _, case, side, snapshot, owner = sys.argv
    _need(side in SIDES and os.getppid() == int(owner))
    count = 0
    with open(side+".work", "xb", opener=lambda p,f:os.open(p,f,0o600)) as stream:
        def journal(phase, items):
            nonlocal count
            count += 1
            usage = resource.getrusage(resource.RUSAGE_SELF)
            peak = usage.ru_maxrss * (1 if sys.platform=="darwin" else 1024)
            stream.write(canonical(dict(step=count, time=time.monotonic(),peak_bytes=peak,
                                        cpu_s=usage.ru_utime+usage.ru_stime,phase=phase,cost=items))+b"\n")
            stream.flush()
            os.fsync(stream.fileno())
            _need(os.getppid() == int(owner))

        journal("start", {})
        try:
            obj = tag_lab.run(case, Path(side).absolute(), snapshot, audit=journal)
        except (Exception, KeyboardInterrupt):
            journal("failure", {})
            return 2
        journal("done", {})
    print(canonical(obj).decode(),flush=True)
    return 0


def _ledger(path, expected):
    raw = _read(path,1<<20)
    events = [parse(line) for line in raw.splitlines()]
    _need(events[0]["phase"]=="start" and events[-1]["phase"]=="done" and len(events)>2)
    actual = Counter()
    for step, item in enumerate(events, 1):
        _need(item["step"] == step and (step == 1 or item["time"] >= events[step-2]["time"]))
        _need(all(type(n) is int and n>=0 for n in item["cost"].values()))
        actual.update(item["cost"])
    _need(dict(actual) == expected)
    return dict(sha256=_sha(raw), measurements=len(events), peak_bytes=events[-1]["peak_bytes"],
                cpu_s=events[-1]["cpu_s"],start=events[0]["time"],end=events[-1]["time"])


def _spawn(source, root, side, snapshot):
    # Import precisely this package, not a module from the experiment's working directory.
    command = [sys.executable,"-I","-B","-c",
               "import sys; sys.path.insert(0,sys.argv.pop(1)); "
               "from wsp_studio.dual import _worker; sys.exit(_worker())",
               str(Path(__file__).resolve().parents[1]),str(source),side,str(snapshot),str(os.getpid())]
    env = {k:"1" for k in ("VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS",
           "OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE",
           "HF_HUB_DISABLE_TELEMETRY")}
    env["TOKENIZERS_PARALLELISM"] = "false"
    # Retain normal platform and virtual environment paths, no provider credentials.
    for k in ("PATH","HOME","USER","LANG","LC_ALL","SYSTEMROOT","TMPDIR","TEMP","TMP","VIRTUAL_ENV"):
        if k in os.environ:
            env[k] = os.environ[k]

    def log(suffix):
        return open(root/(side+suffix),"xb",opener=lambda p,f:os.open(p,f,0o600))

    with log(".response") as output, log(".log") as stderr:
        return subprocess.Popen(command, cwd=root, env=env, umask=0o077, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=stderr)


def _run_children(source, root, snapshots, labels, parallel):
    runs = {}
    times = {}
    active = {}
    summaries = {}
    closed = set()
    t0 = time.monotonic()
    try:
        for side in SIDES:
            runs[side] = Run(root/"display", run_id=side, task="tags",
                             title=labels[side]+" · service tag rollback",
                             actor="Observed local process", model=labels[side], kind="Diagnostic",
                             goal="Compare verified routing choices. Timestamps mark observation.")
        for group in ((SIDES,) if parallel else (("left",),("right",))):
            for side in group:
                times[side] = dict(start=time.monotonic()-t0)
                active[side] = _spawn(source, root, side, snapshots[side])
            while active:
                for side, proc in list(active.items()):
                    status = proc.poll()
                    trace = _observe(runs[side],root,side)
                    if status is None:
                        continue
                    times[side].update(end=time.monotonic()-t0,exit=status)
                    del active[side]
                    valid = status == 0 and trace and trace["status"]=="completed"
                    if valid:
                        obj = parse(_read(root/(side+".response"),65536))
                        _need(obj["head"] == trace["head"] and obj["run"] == trace["id"])
                        summaries[side] = obj
                    runs[side].finish(failed=not valid)
                    closed.add(side)
                if active:
                    time.sleep(.2)
    finally:
        # On interruption stop and reap only the child processes we started.
        for proc in active.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in active.values():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        for side, run in runs.items():
            if side not in closed:
                run.finish(failed=True)
        _write(root/"processes.json",canonical(times)+b"\n")
    _need(set(summaries)==set(SIDES))
    return {side:dict(observed=runs[side].head, source=summaries[side]["head"],
                      run=summaries[side]["run"], model=labels[side],
                      pin=summaries[side]["receipt_sha256"]) for side in SIDES}


def _possible(display):
    """Independent top-1 screen using only the two current checks per service."""
    ids = display["ids"]
    owners = {v:i%3 for i,v in enumerate(ids[:6])}
    now = display["catalogs"][0]["branches"]["000"]["winners"][16:]
    possible = []
    for mask in range(1,8):
        key = f"{mask:03b}"
        requested = {k for k in range(3) if key[k]=="1"}
        for i in requested:
            own = now[2*i:2*i+2]
            if ids[i+3] not in own or ids[i] in own:
                break
        else:
            if all(owners.get(token) not in requested or j//2 in requested
                   for j,token in enumerate(now)):
                possible.append(key)
    return possible


def _results(source, root, runs, concurrent):
    from .dual_plot import render
    from .viewer import html
    _labels({s:runs[s]["model"] for s in SIDES})
    _need(type(concurrent) is bool)
    body = {"format":"wsp.dual.v1"}
    _need(set(runs)==set(SIDES))
    feasible, work, resources = {}, Counter(), {}
    records = parse(_read(root/"processes.json",32768))
    for side in SIDES:
        record = records[side]
        _need(record["exit"]==0 and 0 <= record["start"] <= record["end"])
        run = runs[side]
        _link(run,root,side)
        summary, grades, _, _ = _audit(root/side,run["pin"],case=source)
        _need(summary["head"] == run["source"] and summary["run"] == run["run"]
              and _read(root/(side+".response"),65536) == canonical(summary)+b"\n")
        work.update(summary["work"])
        resources[side] = _ledger(root/(side+".work"),summary["work"])
        raw = _read(root/side/"report.json")
        pin = _read(root/side/"receipt.json",65536)
        _need(_sha(pin)==run["pin"] and _sha(raw)==parse(pin)["report_sha256"])
        obj = parse(raw)["display"]
        obj["model"] = run["model"]
        body[side] = obj
        feasible[side] = sorted(s for s, verdict in grades.items() if verdict["repair"])
        _need(feasible[side] == _possible(obj) and len({v["correct"] for v in grades.values()}) == 1)
    _need(body["left"]["catalogs"][0]["parent"]!=body["right"]["catalogs"][0]["parent"])
    joint = sorted(set.intersection(*map(set,feasible.values())))
    starts = [records[s]["start"] for s in SIDES]
    ends = [records[s]["end"] for s in SIDES]
    elapsed = max(ends) - min(starts)
    overlap = max(0., min(ends)-max(starts))
    _need(concurrent or not overlap)
    data = payload(root/"display")
    _need({r["id"] for r in data["runs"]} == set(SIDES))
    pages = {"compare.html":render(body).encode(),"timeline.html":html(data)}
    worker_overlap = max(0.,min(m["end"] for m in resources.values())-max(m["start"] for m in resources.values()))
    _need(concurrent or not worker_overlap)
    totals = dict(resources=resources, worker_overlap_s=worker_overlap, eligible=feasible,common=joint,nonempty=7,
                  elapsed_s=elapsed,observed_process_overlap_s=overlap,work=dict(work))
    receipt = dict(format=_FMT,case_sha256=_sha(_read(source)),parallel=concurrent,
                   runs=runs,processes_sha256=_sha(_read(root/"processes.json",32768)),
                   totals=totals,files={k:_sha(v) for k,v in pages.items()})
    return canonical(receipt)+b"\n", pages, totals


def check(case, out, expected):
    """Reconcile both independent receipts, recorded choices and rendered pages offline."""
    root, source = _path(out), _path(case)
    _inventory(root, {"receipt.json","processes.json","compare.html","timeline.html",
                       *(side+ext for side in SIDES for ext in (".response",".log",".work"))},
               (*SIDES,"display"))
    _inventory(root/"display",{side+".studio.jsonl" for side in SIDES})
    raw = _read(root/"receipt.json",65536)
    _need(_sha(raw)==_pin(expected))
    receipt = parse(raw)
    proof, pages, totals = _results(source,root,receipt["runs"],receipt["parallel"])
    _need(raw == proof and all(_read(root/name,32<<20)==data for name,data in pages.items()))
    return dict(receipt_sha256=expected,totals=totals,workers={s:receipt["runs"][s]["pin"] for s in SIDES})


def run(case, out, left, right, *, labels=None, parallel=False, watch=False):
    """Run the same single routing task on two isolated models, sequential by default."""
    from .editor import _watch
    from .swap_lab import _preflight
    aliases = dict(left="Left model",right="Right model") if labels is None else labels
    _labels(aliases)
    source, root = _path(case), _path(out)
    _need(type(parallel) is bool and type(watch) is bool and not root.exists())
    snaps = {s:Path(p).resolve(strict=True) for s,p in zip(SIDES,(left,right))}
    _need(len(set(snaps.values()))==2 and root.parent.is_dir())
    for folder in snaps.values():
        _need(not root.is_relative_to(folder))
        _preflight(folder)
    before = _sha(_read(source))
    _fit(_read(source))
    root.mkdir(mode=0o700,exist_ok=False)
    display = root/"display"
    display.mkdir(mode=0o700)
    try:
        with _watch(display,watch) as thread:
            runs = _run_children(source,root,snaps,aliases,parallel)
            proof, pages, _ = _results(source,root,runs,parallel)
            _need(_sha(_read(source))==before==parse(proof)["case_sha256"])
            for name, raw in pages.items():
                _write(root/name, raw)
            pin = _write(root/"receipt.json",proof)
            result = check(source,root,pin)
            if thread:
                print("Both receipts checked. Press Ctrl-C to close the viewer.",file=sys.stderr,flush=True)
                try:
                    thread.join()
                except KeyboardInterrupt:
                    pass
            return result
    except BaseException:
        _write(root/"failure.json",canonical(dict(decision="withhold"))+b"\n")
        raise


def main(argv=None):
    p = argparse.ArgumentParser(prog="weightloom dual",description=__doc__,allow_abbrev=False)
    cmds = p.add_subparsers(dest="op",required=True)
    for op in ("run","check"):
        sub = cmds.add_parser(op,allow_abbrev=False)
        sub.add_argument("case",type=Path)
        sub.add_argument("out",type=Path)
        if op=="run":
            for k in SIDES:
                sub.add_argument("--"+k,type=Path,required=True,help="trusted local snapshot")
                sub.add_argument("--"+k+"-label",default=k.capitalize()+" model",help="display label")
            sub.add_argument("--parallel",action="store_true",help="two CPU processes, higher peak memory")
            sub.add_argument("--watch",action="store_true",help="one live loopback observer")
        else:
            sub.add_argument("--expected",required=True,help="trusted joint receipt digest")
    args = p.parse_args(argv)
    try:
        if args.op=="check":
            result = check(args.case,args.out,args.expected)
        else:
            result = run(args.case,args.out,args.left,args.right,
                         labels={"left":args.left_label,"right":args.right_label},
                         parallel=args.parallel,watch=args.watch)
        print(canonical(result).decode())
        return 0
    except (Exception,KeyboardInterrupt):
        print("Comparison stopped. Keep both histories and withhold the joint result.",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
