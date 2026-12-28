"""Open Weight Harness CLI. All commands run locally and never download weights."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from zipfile import BadZipFile

from .record import Run, MAX_EVENT, canonical, inspect_run, parse, payload, tally
from .agent import report_request
from .workflows import RECIPES, demo, publish_slice


def parser():
    p = argparse.ArgumentParser(prog="owh",description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    def sub(name, about, root=False):
        q = cmd.add_parser(name,help=about,description=about)
        if root:
            q.add_argument("--root",type=Path,default=Path("studio-runs"),
                           help="dedicated operator display directory (default studio-runs)")
        return q

    sub("tasks","List built-in examples and available task families.")
    q = sub("tour","Run a scripted editing session and verify the saved result.")
    q.add_argument("directory",type=Path,help="new folder for task, working files, display and report")
    q.add_argument("--watch",action="store_true",help="open a live loopback viewer until Ctrl-C")
    sub("host-sample","Create a tiny public editing task.").add_argument("file",type=Path)
    for name,summary in (("host","Score a stream of sparse edits on a public linear classifier."),
                         ("host-check","Verify a host decision using the original public task.")):
        q = sub(name,summary)
        q.add_argument("file",type=Path,help="trusted JSON task")
        q.add_argument("--root",type=Path,required=True,help="dedicated display directory")
        q.add_argument("--out",type=Path,required=True,help="operator records, separate from display")
        if name=="host":
            q.add_argument("--tries",type=int,default=4)
            q.add_argument("--turns",type=int,default=24)
            q.add_argument("--cells",type=int,default=8)
            q.add_argument("--scripted",action="store_true",help="label a deterministic tutorial with no model calls")
    sub("deletion-sample","Create a small ridge-classifier dataset.").add_argument("file",type=Path)
    q = sub("unlearn","Check fixed-feature ridge deletion against fresh retraining.")
    q.add_argument("file",type=Path,help="local dataset .npz")
    q.add_argument("--output",required=True,type=Path,help="new .npz for the verified head")
    q.add_argument("--penalty",type=float,default=1.)
    q.add_argument("--root",type=Path,help="opt in to Open Weight Harness display of grouped diagnostics")
    q = sub("analyze","Score aligned JSON evidence on stdin without a model.")
    q.add_argument("mode",choices=["predictions","factorial","readout"])
    q = sub("models","Locate known cache files on this machine. No model imports.")
    q.add_argument("--repo",type=Path,default=Path("."))
    q.add_argument("--verify",action="store_true",help="read all present files and compare pinned weight hashes")
    q = sub("demo","Create four local, synthetic weight editing demos.",True)
    q.add_argument("task",choices=["all",*RECIPES],nargs="?",default="all")
    q.add_argument("--delay",type=float,default=0,help="seconds between steps for a paced walkthrough")
    q.add_argument("--html",type=Path,help="also export the whole directory to a new offline HTML file")
    q = sub("view","Follow a dedicated public stream directory on loopback. Read only.",True)
    q.add_argument("--port",type=int,default=8743)
    sub("report","Save a new offline dashboard of this directory.",True).add_argument("file",type=Path)
    q = sub("verify","Verify event chains and return per-step counts.",True)
    q.add_argument("--id")
    q.add_argument("--head",help="compare the supplied receipt (requires --id)")
    sub("agent","Read one JSON request on stdin. No shell or inference.",True)
    q = sub("inventory","List shapes of named tensors in one safetensors file.")
    q.add_argument("file",type=Path)
    q.add_argument("--match",default="")
    q.add_argument("--limit",type=int,default=100)
    q = sub("slice","Inspect or compare a small safetensors window.")
    q.add_argument("file",type=Path)
    q.add_argument("name")
    for key,val in (("row",0),("col",0),("rows",8),("cols",8)):
        q.add_argument("--"+key,type=int,default=val)
    q.add_argument("--other",type=Path)
    q.add_argument("--other-name")
    q.add_argument("--root",type=Path,help="explicitly include values and tensor name in a display run")
    q = sub("sample","Create a small deterministic NPZ input for the patch tutorial.")
    q.add_argument("file",type=Path)
    for action,about in [
        ("stats","Describe a named small array. Optionally report its spectrum."),
        ("edit","Create and locally preflight a reversible patch. No source writes."),
        ("diff","Describe differences between two aligned small checkpoints."),
        ("apply","Apply a patch to a matching parent, save to a new file."),
        ("revert","Restore the matching patched state to a new file.")]:
        q = sub(action,about)
        q.add_argument("file",type=Path,help="bounded .npz or .safetensors")
        if action in ("edit","stats"):
            q.add_argument("name")
        if action == "stats":
            q.add_argument("--spectrum",type=int,metavar="K")
        if action == "edit":
            mode = q.add_mutually_exclusive_group(required=True)
            mode.add_argument("--ablate",type=int,metavar="ROW")
            mode.add_argument("--rank",type=int)
            mode.add_argument("--prune",type=float,metavar="FRACTION")
            mode.add_argument("--bits",type=int,help="simulate a symmetric grid")
            q.add_argument("--patch",type=Path,required=True)
        if action == "diff":
            q.add_argument("other",type=Path)
            q.add_argument("--patch",type=Path,help="save the aligned difference")
        if action in ("apply","revert"):
            q.add_argument("patch",type=Path)
            q.add_argument("output",type=Path)
        if action != "stats":
            q.add_argument("--root",type=Path,help="opt in to numeric display and patch fingerprints")
    return p


def _verified(a):
    if a.head and not a.id:
        raise ValueError("--head requires --id")
    rows = [inspect_run(a.root,a.id)] if a.id else payload(a.root)["runs"]
    if not rows:
        raise ValueError("no Open Weight Harness run files found")
    result = []
    for row in rows:
        if a.head and a.head != row["head"]:
            raise ValueError("run head differs from trusted receipt")
        result.append(dict(id=row["id"],head=row["head"],task=row["task"],status=row["status"],
                           events=len(row["events"]),
                           outcomes=[dict(step=e["step"],**tally(e["pairs"])) for e in row["events"] if e["pairs"]]))
    return result


def _small(a):
    import numpy as np
    from .tensors import Weights, Patch, ablate, truncate, quantize, prune, stats, spectrum, delta_heatmap
    op = a.command
    if op == "sample":
        w = Weights({"readout.weight":np.arange(48,dtype=np.float32).reshape(6,8)/16-1,
                     "scale":np.array([1.,2.],dtype=np.float32)})
        w.save(a.file)
        return {"digest":w.digest,"tensors":w.names}
    if op == "stats":
        value = Weights.load(a.file,names=[a.name])[a.name]
        result = stats(value)
        if a.spectrum is not None:
            result["spectrum"] = spectrum(value,a.spectrum)
        return result
    w = Weights.load(a.file)
    before = w.digest
    reverse = op=="revert"
    if op == "diff":
        other = Weights.load(a.other)
        if w.digest == other.digest:
            return {"identical":True,"digest":w.digest,"changes":[],"patch_written":False}
        patch = w.diff(other)
    elif op == "edit":
        t = w[a.name]
        if a.ablate is not None:
            candidate = ablate(t,a.ablate)
        elif a.prune is not None:
            candidate = prune(t,a.prune)
        elif a.rank is not None:
            candidate = truncate(t,a.rank)
        else:
            candidate = quantize(t,a.bits)
        patch = w.propose({a.name:candidate})
    else:
        patch = Patch.load(a.patch)
    if op in ("edit","diff"):
        with w.branch(patch):
            if w.digest != patch.result:
                raise RuntimeError("candidate digest mismatch")
        if w.digest != before:
            raise RuntimeError("restore mismatch")
        if a.patch:
            patch.save(a.patch)
            if Patch.load(a.patch).digest != patch.digest:
                raise RuntimeError("saved patch failed verification")
    else:
        (w.revert if reverse else w.apply)(patch)
        w.save(a.output)
        if Weights.load(a.output).digest != w.digest:
            raise RuntimeError("saved checkpoint failed verification")
    changes = patch.changes()
    if reverse:
        from .tensors import change
        changes = [change(k,patch.after(k),patch.before(k)) for k in patch.names]
    result = {"patch":patch.digest,"input":before,"candidate":patch.parent if reverse else patch.result,
              "current":w.digest,"changes":changes,"changes_to_source":False}
    if a.root:
        plots = []
        for k in patch.names[:4]:
            old, new = patch.before(k), patch.after(k)
            if reverse:
                old,new = new,old
            if old.ndim <= 2:
                plots.append(delta_heatmap("Signed peak · "+k[:120],np.atleast_2d(old),np.atleast_2d(new)))
        with Run(a.root,task=op,title="Weight patch · "+op,model="Selected tensors",
                 actor="Local CLI",kind="Static",goal="Check numeric changes and verify checkpoint identity.") as run:
            run.emit(op, "Inspect the weight difference",
                     "Candidate preflight only. The source is unchanged." if op in ("edit","diff")
                     else "The target was saved separately and read back. Source bytes were left intact.",
                     tags={k:result[k] for k in ("patch","input","candidate","current")},
                     changes=changes, plots=plots,
                     metrics={"Changed cells":sum(x["changed"] for x in changes),"Changed tensors":len(changes)})
        result["run_id"] = run.id
    return result


def execute(a):
    op = a.command
    if op=="tour":
        from .tour import tour
        return tour(a.directory,watch=a.watch)
    if op in ("host","host-sample","host-check"):
        from .host import sample, serve, check
        if op=="host-sample":
            return sample(a.file)
        if op=="host-check":
            return check(a.file,out=a.out,root=a.root)
        return serve(a.file,root=a.root,out=a.out,tries=a.tries,turns=a.turns,
                     cells=a.cells,scripted=a.scripted)
    if op == "tasks":
        return {"host":["tour","host-sample","host","host-check"],"demos":RECIPES,"ridge_classifier":["deletion-sample","unlearn"],
                "analyze":["predictions","factorial","readout"],
                "optional_torch":["torch_edit","torch_sites","contrast","final_head"],
                "python":["tensors","slices","circuit","unlearn","readout","evidence","bridge"],
                "small_checkpoint":["stats","edit","diff","apply","revert"],
                "large_checkpoint":["inventory","slice"],"agent":["open","emit","read","finish","fail","tally"]}
    if op in ("unlearn","deletion-sample"):
        from .deletion import evaluate, sample
        if op == "deletion-sample":
            return sample(a.file)
        return evaluate(a.file,output=a.output,root=a.root,penalty=a.penalty)
    if op == "models":
        from .models import local
        return local(a.repo,verify=a.verify)
    if op == "verify":
        return _verified(a)
    if op in ("agent","analyze"):
        req = sys.stdin.buffer.read(MAX_EVENT+1)
        if len(req) > MAX_EVENT:
            raise ValueError("request exceeds 1 MiB")
        if op=="agent":
            return report_request(a.root, parse(req))
        from .evidence import predictions, factorial
        from .readout import analyze
        methods={"predictions":predictions,"factorial":factorial,"readout":analyze}
        obj=parse(req)
        if type(obj) is not dict:
            raise ValueError("expected a JSON object")
        return methods[a.mode](**obj)
    if op in ("demo","report","view"):
        from .viewer import export, serve
        if op == "view":
            a.root.mkdir(mode=0o700,parents=True,exist_ok=True)
            return serve(a.root,a.port)
        if op == "report":
            return export(a.root,a.file)
        result = {"created":demo(a.root,a.task,delay=a.delay)}
        if a.html:
            result["report"] = export(a.root,a.html)
        return result
    if op in ("inventory","slice"):
        from .slices import inventory, read_slice, compare_slices
        if op == "inventory":
            if not 1 <= a.limit <= 10000:
                raise ValueError("choose --limit 1..10000")
            selected = [row for row in inventory(a.file) if a.match in row["name"]]
            return {"matched":len(selected),"items":selected[:a.limit]}
        if a.other_name and not a.other:
            raise ValueError("--other-name requires --other")
        xy = {key:getattr(a,key) for key in ("row","col","rows","cols")}
        result = (compare_slices(a.file,a.other,a.name,other_name=a.other_name,**xy)
                  if a.other else read_slice(a.file,a.name,**xy))
        if a.root:
            with Run(a.root,task="slice",title="Checkpoint window",model="Safetensors",
                     actor="Local CLI",kind="Static",goal="Inspect one bounded selection of cells.") as run:
                publish_slice(run,result)
            result["run_id"] = run.id
        return result
    return _small(a)


def main():
    try:
        result = execute(parser().parse_args())
        if result is not None:
            print(canonical(result).decode("ascii"))
        if isinstance(result,dict) and result.get("status")=="held":
            return 1
        if isinstance(result,list) and any(isinstance(r,dict) and r.get("status")=="mismatch" for r in result):
            return 1
    except (ValueError, TypeError, OSError, ArithmeticError, KeyError, RuntimeError,
            ImportError, BadZipFile, RecursionError) as exc:
        print(canonical({"error":str(exc),"type":type(exc).__name__}).decode(),file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
