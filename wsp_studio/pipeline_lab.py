"""Check a row deletion through a fitted standardizer and classifier."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

from . import pipeline as model, pipeline_input as csv
from .record import canonical, parse, Run, inspect_run
from .viewer import export

_FILES = ("heads.json", "audit.json", "report.html", "timeline.html", "display/pipeline.studio.jsonl")


def _only(folder, names):
    model.need(folder.is_dir() and not folder.is_symlink() and
               {p.name for p in folder.iterdir()} == set(names), "Unexpected directory contents")


def _hashes(out):
    _only(out/"display", ("pipeline.studio.jsonl",))
    return {key:model.digest(model.read(out/key, model.MAX_REPORT)) for key in _FILES}


def _assignments(data):
    delete = data["requests"][0]["remove"]
    keep, _, _ = model.retained(data,data["requests"][0])
    return {name:model.digest(canonical(ids)) for name, ids in (
        ("original",data["train"]),("removed",delete),("retained",keep),("test",data["test"]))}


def _prepare(raw, out, trace=None):
    data = csv.load(raw)
    return model.evaluate(data, data["requests"][0], data["features"], out/"heads.json", trace)


def _observations(result):
    c = result["case"]
    return dict(format=1, tolerance=model.TOL, work=result["work"], diagnostic=result["diagnostic"],
                artifact=result["artifact"], case=c,
                versus_fresh={arm:model.compare(c,arm) for arm in model.ARMS},
                versus_parent={arm:model.compare(c,arm,"parent") for arm in model.ARMS})


def _transition(case, source):
    delta = model.compare(case, "fresh", source)
    return {
        "from": source, "to": "fresh",
        "hits_before": delta["reference_hits"], "hits_after": delta["hits"],
        "ties_before": len(delta["reference_ties"]), "ties_after": len(delta["ties"]),
        "changed_predictions": len(delta["winners_changed"]),
        "gains": len(delta["gains"]), "losses": len(delta["losses"]),
        "map_changed": delta["map_changed"],
    }


def _summary(result, receipt, status):
    c = result["case"]
    verdict = model.compare(c,"stale")
    return dict(status=status,receipt_sha256=receipt,rows=result["work"],removed=c["removed"],
                original_to_refit=_transition(c,"parent"),
                cached_to_refit=_transition(c,"stale"),
                legacy_comparison="fresh_to_stale",
                probes=len(c["probes"]),stale_statistics=verdict["state_changed"],
                changed_map=verdict["map_changed"],changed_predictions=len(verdict["winners_changed"]),
                stale_losses=len(verdict["losses"]),stale_gains=len(verdict["gains"]),
                ties=len(verdict["ties"]),release_authorized=False)


def run(source, out, *, watch=False):
    from .editor import _watch
    from .pipeline_plot import render

    source, out = Path(source), Path(out)
    raw = model.read(source)
    data = csv.load(raw)
    out.mkdir(parents=True,mode=0o700,exist_ok=False)
    display = out/"display"
    display.mkdir(mode=0o700)
    with _watch(display, watch) as thread:
        with Run(display,task="pipeline",run_id="pipeline",title="Refit the complete classifier",
                 model="Standardizer + ridge",actor="Controlled diagnostic",kind="Diagnostic",
                 goal="Which training statistics, score functions and predictions differ after deletion?") as trace:
            result = model.evaluate(data,data["requests"][0],data["features"],out/"heads.json",trace)
            model.write(out/"audit.json",canonical(_observations(result))+b"\n")
            page = render(dict(title="What survives a deletion?",cases=[result["case"]],
                               attribution="Local CSV. Scripted diagnostic. No authorization to deploy."))
            model.write(out/"report.html",page.encode("utf-8"))
        export(display,out/"timeline.html")
        file_hashes = _hashes(out)
        record=inspect_run(display,"pipeline")
        model.need(record["status"]=="completed" and record["head"]==trace.head)
        receipt = canonical(dict(format=1,source=model.digest(raw),stream=trace.head,
                                  assignments=_assignments(data),files=file_hashes,work=result["work"]))+b"\n"
        model.write(out/"receipt.json",receipt)
        pin = model.digest(receipt)
        if thread is not None:
            print("Complete. Save this receipt digest separately:",pin,file=sys.stderr,flush=True)
            print("Use playback to revisit each stage. Ctrl-C closes this viewer.",file=sys.stderr,flush=True)
            try:
                thread.join()
            except KeyboardInterrupt:
                pass
    return _summary(result,pin,"diagnostic")


def check(source, out, expected):
    """Verify all original files against an independent pin. Refit once for exact local replay."""
    model.need(isinstance(expected,str) and re.fullmatch(r"[a-f0-9]{64}",expected), "Missing external pin")
    out=Path(out)
    _only(out,("heads.json","audit.json","report.html","timeline.html","display","receipt.json"))
    receipt=model.read(out/"receipt.json",32768)
    model.need(model.digest(receipt)==expected, "Receipt mismatch")
    pinned=parse(receipt)
    raw=model.read(Path(source))
    model.need(pinned["format"]==1 and pinned["source"]==model.digest(raw)
               and _hashes(out)==pinned["files"] and pinned["assignments"]==_assignments(csv.load(raw)),
               "Source, assignment or output changed")
    record=inspect_run(out/"display","pipeline")
    model.need(record["status"]=="completed" and record["head"]==pinned["stream"], "Timeline mismatch")
    with TemporaryDirectory() as tmp:
        result=_prepare(raw,Path(tmp))
    model.need(result["work"]==pinned["work"] and result["artifact"]==pinned["files"]["heads.json"]
               and model.digest(canonical(_observations(result))+b"\n")==pinned["files"]["audit.json"],
               "Numerical replay disagreement")
    return _summary(result,expected,"replayed")


def main(args=None):
    parser=ArgumentParser(prog="owh pipeline",description=__doc__,allow_abbrev=False)
    sub=parser.add_subparsers(required=True,dest="action")
    create=sub.add_parser("sample",help="Create a synthetic numeric CSV",allow_abbrev=False)
    create.add_argument("file",type=Path)
    for action,text in (("run","Refit five controlled variants"),("check","Verify and repeat a pinned run")):
        p=sub.add_parser(action,help=text,allow_abbrev=False)
        p.add_argument("file",type=Path,help="Local numeric CSV")
        p.add_argument("out",type=Path)
        if action=="run":
            p.add_argument("--watch",action="store_true",help="Open the local read-only Open Weight Harness timeline")
        else:
            p.add_argument("--expected",required=True,help="Trusted receipt SHA-256 saved at creation")
    opts=parser.parse_args(args)
    try:
        if opts.action=="sample":
            result=csv.sample(opts.file)
        elif opts.action=="run":
            result=run(opts.file,opts.out,watch=opts.watch)
        else:
            result=check(opts.file,opts.out,opts.expected)
        print(canonical(result).decode())
        return 0
    except csv.InvalidPipelineCSV as exc:
        print(f"Invalid CSV. {str(exc)[:1].upper()}{str(exc)[1:]}. No result verified.",file=sys.stderr)
    except FileExistsError:
        print("Choose a fresh output. Existing files are preserved.",file=sys.stderr)
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, ArithmeticError, np.linalg.LinAlgError):
        print("Withhold the result. Check the CSV, numerical range, receipt and files.",file=sys.stderr)
    except KeyboardInterrupt:
        print("Interrupted. Keep the attempt and withhold incomplete output.",file=sys.stderr)
    return 2


if __name__=="__main__":
    sys.exit(main())
