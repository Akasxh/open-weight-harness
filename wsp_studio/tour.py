"""Run one short public example. No downloaded weights or editor provider."""
from __future__ import annotations
from pathlib import Path
import sys
import time

from .agent import EditorSession
from .host import check, sample
from .viewer import export, server


def _require(value):
    if not value:
        raise RuntimeError("tutorial disagrees with the expected safety or accounting checks")


def _walk(directory, delay):
    task = directory/"task.json"
    root,out = directory/"display",directory/"operator"
    sample(task)
    with EditorSession(task, root=root, out=out, tries=2, cells=1, turns=8, scripted=True) as session:
        start = session.state
        def step(op, **args):
            if delay:
                time.sleep(delay)
            answer = session.send(op, **args)
            _require(answer["ok"])
            return answer

        _require(step("inspect", what="weights")["items"] == [[1,0],[0,1]])
        _require(step("inspect", what="rows")["total"] == 4)
        bad = step("try", edits=[[0,1,2]])
        p = bad["counts"]["groups"]["protected"]
        _require(not bad["eligible"] and p["before_correct"] == p["after_correct"] == 2)
        flips = {v["id"]:v["after"] for v in bad["pairs"] if v["before"] != v["after"]}
        _require(flips=={"t":True,"p1":False,"p2":True})
        restored = step("rollback")
        _require(restored["current"]==start["base"] and not restored["pending"])
        good = step("try", edits=[[0,1,1.25]])
        _require(good["eligible"] and good["counts"]["groups"]["protected"]["lost"]==0)
        _require(step("retain")["current"] == good["candidate"])
        final = step("finish")
        _require(final["done"] and final["decision"]=="saved")

    receipt = check(task,out,root)
    _require(receipt["status"]=="verified" and receipt["id"]==start["id"] and
             receipt["head"]==final["head"] and receipt["current"]==good["candidate"] and
             receipt["replay_rows"]==receipt["cost"]["completed_rows"]==16 and
             receipt["cost"]["tries"]==2 and receipt["cost"]["turns"]==7)
    report = export(root,directory/"report.html")
    _require(report["runs"]==1)
    return dict(scripted=True, model_calls=0, report=report, verified=receipt,
                first="One protected gain hid a protected loss.",
                second="The smaller edit fixed the target without a protected loss.")


def tour(directory, *, watch=False):
    """Create a fresh operator folder. Optional viewer lives only in this foreground process."""
    directory = Path(directory)
    directory.mkdir(mode=0o700,parents=True,exist_ok=False)
    root = directory/"display"
    root.mkdir(mode=0o700)
    if not watch:
        return _walk(directory,0)
    from threading import Thread
    import webbrowser
    with server(root,0) as httpd:
        worker = Thread(target=httpd.serve_forever,daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_port}/"
            print("Scripted tutorial, no editor calls. Open",url, file=sys.stderr,flush=True)
            try:
                webbrowser.open(url,new=2)
            except (webbrowser.Error, OSError):
                print("Browser did not open. Use the local URL above.",file=sys.stderr)
            result = _walk(directory,1.6)
            print("Verified and saved",result["report"]["file"],file=sys.stderr)
            print("Use Ctrl-C to stop this local viewer.",file=sys.stderr,flush=True)
            try:
                worker.join()
            except KeyboardInterrupt:
                pass
            return result
        finally:
            httpd.shutdown()
            worker.join()
