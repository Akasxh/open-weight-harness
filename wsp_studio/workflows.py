"""Runnable, deterministic examples and adapters that publish explicit observations."""
from __future__ import annotations
import time

import numpy as np

from .record import Run, tally


RECIPES = {
    "unlearn": ("Does deletion match retraining?", "Ridge head · 4 × 3",
                "Remove three synthetic rows and compare with an independent fit on retained data."),
    "compress": ("What survives compression?", "Linear readout · 6 × 8",
                 "Compare pruning, low rank and rounded weights on the same eight class prototypes."),
    "merge": ("Two useful edits, one conflict", "Linear classifier · 2 × 4",
              "Test two specialist patches alone and together. Reject any branch that loses a protected case."),
    "circuit": ("From activation patch to repair", "Two-layer ReLU",
                "Test candidate causes of a prediction failure and verify a weight repair with controls."),
}


def _pairs(old, new, groups):
    return [dict(id=f"case-{i+1:02}", group=g, before=bool(a), after=bool(b))
            for i,(a,b,g) in enumerate(zip(old, new, groups, strict=True))]


def _branch(run, model, base_correct, correct, groups, label, candidate, explanation):
    from .tensors import delta_heatmap
    site = "readout.weight"
    patch = model.propose({site:candidate})
    before = model.digest
    with model.branch(patch):
        result = correct(model[site])
        pairs = _pairs(base_correct, result, groups)
        totals = tally(pairs)
        n = totals["total"]
        run.emit("edit",label,explanation,
                 metrics={"Correct":n["after_correct"], "Fixed":n["fixed"], "Lost":n["lost"],
                          "Changed cells":patch.changes()[0]["changed"]},
                 changes=patch.changes(), pairs=pairs, cost={"probe_rows":n["n"]},
                 expected={f"case-{i+1:02}":g for i,g in enumerate(groups)},
                 plots=[delta_heatmap("Signed weight change",patch.before(site), patch.after(site))],
                 tags={"branch":label,"parent":before, "candidate":model.digest, "patch":patch.digest})
    if model.digest != before:
        raise RuntimeError("failed to restore base readout")
    return totals


def merge(run):
    from .tensors import Weights, rank1, heatmap
    w = np.array([[0.,0.,0.,0.],[-1.,-1.,-1.5,1.]])
    x = np.eye(4)[[0,0,1,1,2,2,3,3]] * np.array([1,2]*4)[:,None]
    y = np.array([1,1,1,1,0,0,1,1])
    groups = ["skill A"]*2 + ["skill B"]*2 + ["protected"]*4
    correct = lambda a: (x @ a.T).argmax(axis=1) == y
    start = correct(w)
    model = Weights({"readout.weight":w})
    run.emit("inspect","Four misses and four correct controls",
             "Pairs are synthetic rescalings of four inputs. Both edits also touch the third feature. "
             "Each edit is applied to the original checkpoint and restored before the next trial.",
             metrics={"Correct":int(start.sum())}, plots=[heatmap("Starting readout",w)],
             cost={"probe_rows":len(y)},tags={"parent":model.digest})
    candidates = []
    for i in (0,1):
        v = np.array([0.,0.,1.,0.])
        v[i] = 2
        b = rank1(w, np.array([0.,1.]), v)
        candidates.append(b)
        _branch(run,model,start,correct,groups,f"Specialist {'AB'[i]}",b,
                "A rank-one addition repairs one skill. Check what else it moves.")
    mixed = w + sum((b-w) for b in candidates)
    naive = _branch(run,model,start,correct,groups,"Add both task vectors",mixed,
                     "Gains exceed losses in total. Inspect the protected group before keeping this change.")
    adjusted = mixed.copy()
    adjusted[:,2] = w[:,2]
    fixed = _branch(run,model,start,correct,groups,"Protect the shared coordinate",adjusted,
                    "This control uses a known protected feature. It is privileged information in this fixture.")
    run.emit("restore","All four branches returned to the original",
             "Every branch was evaluated from the same state. Digests cover the loaded tensors only.",
             tags={"restored":model.digest})
    ok = (naive["groups"]["protected"]["lost"] > 0 and
          fixed["groups"]["protected"]["lost"] == 0 and fixed["total"]["after_correct"] == len(y))
    run.emit("decide","Reject the naive merge" if ok else "Unexpected fixture result",
             "The sum broke two protected cases. Masking the known shared coordinate kept them correct. "
             "A simple loss count is sufficient to detect the conflict. No new checkpoint was written.",
             metrics={"Naive fixes":naive["total"]["fixed"], "Naive losses":naive["total"]["lost"],
                      "Masked losses":fixed["total"]["lost"]},
             tags={"status":"Fixture reproduced" if ok else "HOLD"})
    if not ok:
        raise RuntimeError("composition fixture did not reproduce")


def compress(run):
    from .tensors import Weights, heatmap, prune, quantize, truncate
    # One-hot class prototypes make the role of weak coordinates explicit.
    w = np.array([[2.,-1.,0.,0.,-.1,0.,0.,0.],
                  [0.,1.,0.,0.,0.,0.,0.,0.],
                  [0.,0.,.04,0.,0.,0.,0.,0.],
                  [0.,0.,0.,.07,0.,0.,.2,0.],
                  [0.,0.,0.,0.,.7,0.,0.,.3],
                  [0.,0.,0.,0.,0.,.6,0.,0.]])
    y = np.array([0,1,2,3,4,5,3,4])
    x = np.eye(8)
    correct = lambda a: (x @ a.T).argmax(axis=1) == y
    base = correct(w)
    model = Weights({"readout.weight":w})
    groups = ["low margin" if i in (2,3) else "ordinary" for i in range(len(x))]
    run.emit("inspect","Find small but decisive coefficients",
             "Columns are synthetic class prototypes. Exact ties select the first class. "
             "These are dense simulations. File size and speedup are unmeasured.",
             metrics={"Correct":int(base.sum()),"Nonzero":int(np.count_nonzero(w))},
             plots=[heatmap("Initial weights",w)],cost={"probe_rows":len(y)})
    results = {}
    for label,b,note in [
        ("Magnitude pruning",prune(w,.84),"Zero the smallest 84% of cells, counting existing zeros."),
        ("Rank 4",truncate(w,4),"Keep four singular components of the original readout."),
        ("Four bits",quantize(w,4),"Simulate per-tensor rounding with a four-bit symmetric grid."),
        ("Eight bits",quantize(w,8),"Repeat at higher precision, with all eight inputs unchanged.")]:
        results[label] = _branch(run,model,base,correct,groups,label,b,note)["total"]["lost"]
    run.emit("restore","Compare errors at the original weights",
             "Each candidate was rolled back. The chart counts lost correct cases, not speed or storage.",
             metrics=results,tags={"restored":model.digest})


def demo(root, task, *, delay=0):
    from .circuit import demo as circuit
    from .unlearn import demo as unlearn
    if not 0 <= delay <= 30:
        raise ValueError("delay must be between 0 and 30 seconds")
    choices = list(RECIPES) if task == "all" else [task]
    result = []
    for name in choices:
        title, model, goal = RECIPES[name]
        with Run(root,task=name,title=title,model=model,actor="Scripted",
                 kind="Fixture",goal=goal) as run:
            routine = dict(circuit=circuit,unlearn=unlearn,merge=merge,compress=compress)[name]
            if delay:
                class Paced:
                    @staticmethod
                    def emit(*args, **kwargs):
                        run.emit(*args,**kwargs)
                        time.sleep(delay)
                routine(Paced())
            else:
                routine(run)
        result.append(dict(id=run.id,head=run.head,events=run.step,task=name))
    return result


def publish_slice(run, result):
    """Publish a named numeric window only after an explicit operator selection."""
    combined = "before" in result
    sample = result["before"] if combined else result
    def grid(title, values):
        return dict(title=title, x=[str(sample["col"]+i) for i in range(len(values[0]))],
                    y=[str(sample["row"]+i) for i in range(len(values))], z=values)
    plots = [grid("Before" if combined else "Selected cells", sample["values"])]
    metrics = {"Window rows":len(plots[0]["y"]),"Window columns":len(plots[0]["x"])}
    tags = {"tensor":sample["name"],"shape":str(sample["shape"]),"dtype":sample["dtype"]}
    if combined:
        metrics.update({"L2":result["l2"],"Changed":result["changed"],"Max absolute":result["max_abs"]})
        tags["second tensor"] = result["after"]["name"]
        plots.extend([grid("After",result["after"]["values"]),grid("After − before",result["delta"])])
    run.emit("inspect","Compare selected windows" if combined else "Inspect selected cells",
             "Zero-based coordinates. Statistics describe only the visible window.",
             metrics=metrics,tags=tags,plots=plots,cost={"windows":1+int(combined)})
