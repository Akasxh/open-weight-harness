"""Forecast six Qwen2 edits, check actual interventions and preserve every branch."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import sys

from . import forecast, rank_patch, swap_lab
from .forecast import _need
from .head_lab import save, _write
from .record import Run, canonical, inspect_run, parse


def example():
    return [dict(id="studio",
                 target="4",
                 prompts=["Delivery routing list. Depot Cedar uses lane #",
                          "Depot Cedar incoming parcels go to lane #",
                          "Cedar depot - assigned delivery lane #"],
                 controls=["Delivery routing list. Depot Elm uses lane #",
                           "Depot Cedar incoming parcels go to dock #",
                           "Elm depot - assigned delivery lane #",
                           "The smallest even prime is",
                           "One hour contains how many minutes?"])]


def _bounded(path, limit=16<<20):
    with path.open("rb") as f:
        data = f.read(limit+1)
    _need(len(data) <= limit)
    return data


def _hash(path):
    return sha256(_bounded(path)).hexdigest()


def check(out, digest):
    """Compare to an independently retained receipt. No weight loading or generation."""
    out = Path(out)
    raw = _bounded(out/"receipt.json", 16384)
    _need(sha256(raw).hexdigest() == digest, "receipt changed")
    proof = parse(raw)
    stream = inspect_run(out/"display",proof["run"])
    _need(stream["status"] == "completed" and stream["head"] == proof["head"])
    _need(_hash(out/"report.json") == proof["report_sha256"]
          and _hash(out/"forecast.html") == proof["page_sha256"])
    report = parse(_bounded(out/"report.json"))
    totals = forecast.check_report(report)
    _need(proof["totals"] == totals)
    for item in report["jobs"]:
        folder = out/"private"/item["id"]
        _need(_hash(folder/"plan.json") == item["plan_sha256"]
              and _hash(folder/"observed.json") == item["observed_sha256"]
              and _hash(folder/"assignment.json") == proof["assignments"][item["id"]])
        for candidate in item["candidates"]:
            rank_patch.RankPatch.load(folder/(candidate["id"]+".rank"), expected=candidate["receipt"])
    return dict(totals=totals,receipt_sha256=digest,run=proof["run"],head=proof["head"])


def run(source, out, model_dir, *, watch=False):
    from .editor import _watch
    from .forecast_plot import render
    jobs = parse(_bounded(Path(source),1<<20))
    forecast.validate_jobs(jobs)
    out = Path(out)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    display = out/"display"
    display.mkdir(mode=0o700)
    import torch
    torch.set_num_threads(1)
    with _watch(display,watch) as observer:
        with Run(display, task="forecast", title="Which weight edit keeps the other answers?",
                 model="Local Qwen2 · CPU FP32", actor="Deterministic rank-one diagnostics",
                 kind="Diagnostic",goal="Compare frozen forecasts with physical edits and cold replay.") as view:
            report = forecast.run(lambda:swap_lab.load_local(model_dir),jobs,out/"private",view)
            totals = forecast.check_report(report)
        report_hash = save(out/"report.json",report)
        _write(out/"forecast.html",render(report).encode())
        proof = dict(run=view.id,head=view.head,report_sha256=report_hash,
                     page_sha256=_hash(out/"forecast.html"),totals=totals,
                     assignments={d["id"]:_hash(out/"private"/d["id"]/"assignment.json")
                                  for d in report["jobs"]})
        digest = save(out/"receipt.json", proof)
        result = check(out,digest)
        if observer is not None:
            print("Replays complete. Press Ctrl-C to close the viewer.",file=sys.stderr,flush=True)
            try:
                observer.join()
            except KeyboardInterrupt:
                pass
        return result


def main(argv=None):
    p = ArgumentParser(prog="weightloom forecast",description=__doc__)
    cmds = p.add_subparsers(dest="cmd",required=True)
    sample = cmds.add_parser("sample",help="create a fictional single-token redirection job")
    sample.add_argument("file",type=Path)
    test = cmds.add_parser("run",help="evaluate and verify all six proposals on two local loads")
    test.add_argument("file",type=Path)
    test.add_argument("out",type=Path)
    test.add_argument("--model-dir",type=Path,required=True)
    test.add_argument("--watch",action="store_true")
    audit = cmds.add_parser("check",help="check receipt, grade arithmetic and patch files without reloading")
    audit.add_argument("out",type=Path)
    audit.add_argument("--receipt-sha256",required=True)
    args = p.parse_args(argv)
    try:
        if args.cmd == "sample":
            data = {"file_sha256":save(args.file, example())}
        elif args.cmd == "run":
            data = run(args.file,args.out,args.model_dir,watch=args.watch)
        else:
            data = check(args.out,args.receipt_sha256)
        print(canonical(data).decode())
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        print(f"Forecast stopped ({type(exc).__name__}). Check input boundaries, paths, model and trusted "
              "receipt. Keep incomplete runs separate.",file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
