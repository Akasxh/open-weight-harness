"""Build local rank-one writes, then test them on separate phrasings."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys

from . import writes, swap_lab
from .forecast_lab import _bounded
from .head_lab import save, _write
from .record import Run, canonical, inspect_run, parse
from .viewer import export
from .write_plot import render


def sample(directory):
    """Small fictional public example. No decoder, model cache or network needed."""
    directory = Path(directory)
    directory.mkdir(mode=0o700,parents=True,exist_ok=False)
    fit = [dict(id="post", target="6", prompts=[
        "On the postal chart, Parula points to box #",
        "Parula letters are filed in box no.",
        "Sorting record for Parula. Mailbox digit:"],
        controls=["On the postal chart, Heron points to box #",
                  "Avocet letters are filed in box no.",
                  "Sorting record for Parula. Route digit:",
                  "Add two and one. Answer:", "A bicycle has how many wheels?"])]
    transfer = [dict(id="post", target="6", prompts=[
        "Where should Parula's mail go? Look for box number",
        "Give the single digit written on the Parula letter box. Digit:",
        "A postman is sorting Parula's mail. He puts it into box #"],
        controls=["Where should Heron's mail go? Look for box number",
                  "A postman is sorting Avocet's mail. He puts it into box #",
                  "Give the route number for Parula. Route:",
                  "How many months are in a year? Answer:",
                  "The next whole number after nine is"])]
    return {k:save(directory/(k+".json"),v) for k,v in (("fit",fit),("transfer",transfer))}


def _read(source,side):
    return parse(_bounded(Path(source)/(side+".json"),1<<20))


def check(out, receipt_sha256):
    """Check records and derive counts again. The fresh model pass ran during 'run'."""
    out = Path(out)
    proof = writes._pinned(out/"receipt.json",receipt_sha256)
    view = inspect_run(out/"display",proof["run"])
    writes._need(view["head"]==proof["head"] and view["status"]=="completed")
    report = writes._pinned(out/"report.json",proof["report"])
    result = writes.check(report,out/"private")
    writes._need(canonical(result)==canonical(writes._pinned(out/"score.json",proof["score"])))
    for name, key in (("timeline.html","timeline"),("writes.html","inspector")):
        writes._need(sha256(_bounded(out/name,32<<20)).hexdigest()==proof[key])
    return dict(receipt_sha256=receipt_sha256, run=proof["run"], head=proof["head"],
                jobs=result["jobs"], proposals=result["slots"],
                replayed=result["counts"]["evaluated"],
                joint={k:v["joint"]["success"] for k,v in result["policies"].items()},
                work=report["work"])


def run(source, out, model_dir, *, watch=False):
    from .editor import _watch
    import torch

    out = Path(out)
    fit = _read(source,"fit")
    writes.f.validate_jobs(fit)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    display = out/"display"
    display.mkdir(mode=0o700)
    torch.set_num_threads(1)
    with _watch(display,watch) as thread:
        with Run(display, task="compile", title="Write inspector", model="Local Qwen2 · FP32",
                 actor="Deterministic rank-one compiler", kind="Diagnostic",
                 goal="Check each fitted write on new wording and verify rollback.") as view:
            report = writes.run(lambda:swap_lab.load_local(model_dir), fit,
                                lambda:_read(source,"transfer"), out/"private",view)
            score = writes.check(report,out/"private")
        inspector = render(report["display"]).encode()
        _write(out/"writes.html",inspector)
        timeline = export(display,out/"timeline.html")
        proof = dict(run=view.id,head=view.head,report=save(out/"report.json",report),
                     score=save(out/"score.json",score),inspector=sha256(inspector).hexdigest(),
                     timeline=timeline["sha256"])
        result = check(out,save(out/"receipt.json",proof))
        if thread is not None:
            print("Fresh replay finished. Open writes.html for transfer. Ctrl-C closes the viewer.",
                  file=sys.stderr,flush=True)
            try:
                thread.join()
            except KeyboardInterrupt:
                pass
        return result


def main(argv=None):
    p = ArgumentParser(prog="weightloom compile",description=__doc__)
    choices = p.add_subparsers(dest="cmd",required=True)
    new = choices.add_parser("sample",help="create fictional fit.json and transfer.json")
    new.add_argument("source",type=Path)
    test = choices.add_parser("run",help="try eight writes, reload from files and verify")
    test.add_argument("source",type=Path)
    test.add_argument("out",type=Path)
    test.add_argument("--model-dir",type=Path,required=True,help="trusted local CPU Qwen2 checkpoint")
    test.add_argument("--watch",action="store_true")
    read = choices.add_parser("check",help="recheck receipts and scorecard without model execution")
    read.add_argument("out",type=Path)
    read.add_argument("--receipt-sha256",required=True)
    a = p.parse_args(argv)
    try:
        if a.cmd=="sample":
            result=sample(a.source)
        elif a.cmd=="run":
            result=run(a.source,a.out,a.model_dir,watch=a.watch)
        else:
            result=check(a.out,a.receipt_sha256)
        print(canonical(result).decode())
        return 0
    except (Exception,KeyboardInterrupt) as error:
        print(f"Write experiment stopped ({type(error).__name__}). Check job identities, input lengths, "
              "disjoint wording, model, paths and receipt. Withhold incomplete output.",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
