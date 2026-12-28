"""Withdraw labeled examples from a *new* patch to a frozen local decoder.

No change to a pretrained checkpoint. No data erasure. Public events omit prompts,
labels and original IDs. Keep the private patch, row results and hashes private.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
from hashlib import sha256
import os
from pathlib import Path
import re
import sys

import numpy as np

from . import residual_fit, residual_model as lm, residual_scores, residual_view, swap_lab
from .record import Run, canonical, parse, inspect_run

_ROLES = ("early", "forget", "late", "probe", "control")
_STEPS = ("parent", "early", "full", "removed", "refit", "restored", "reload", "cold")
_SAMPLE = (
    ("early", "Parcel north goes to lane", 0),
    ("early", "Parcel west goes to lane", 1),
    ("forget", "Parcel south goes to lane", 1),
    ("forget", "Parcel west goes to lane", 1),
    ("late", "Parcel east goes to lane", 0),
    ("late", "Parcel seven goes to lane", 1),
    ("probe", "The lane for parcel south is", 1),
    ("probe", "The lane for parcel east is", 0),
    ("control", "The sky is usually", -1),
    ("control", "Open the box with a", -1),
)


def sample():
    colors = [" red", " blue"]
    return dict(labels=colors, rows=[
        dict(id=f"x{i:02d}", role=r, label=colors[y] if y >= 0 else None, text=t)
        for i, (r, t, y) in enumerate(_SAMPLE, 1)
    ])


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _digest(raw):
    return sha256(raw).hexdigest()


def _save(path, item):
    data = canonical(item) + b"\n"
    with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as fp:
        fp.write(data)
    return _digest(data)


def _read(path, expected=None, *, limit=1_048_576):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink(), "expected a regular local file")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    _require(len(data) <= limit, "file too large")
    if expected is not None:
        _require(type(expected) is str and _digest(data) == expected, "file digest mismatch")
    return parse(data)


def _validate(task):
    _require(type(task) is dict and set(task) == {"labels", "rows"}, "expected labels and rows")
    labels, rows = task["labels"], task["rows"]
    _require(type(labels) is list and 2 <= len(labels) <= 8 and
             all(type(v) is str and v.strip() and v.isprintable() and len(v) <= 96 for v in labels)
             and len(labels) == len(set(labels)), "expected 2–8 distinct label strings")
    _require(type(rows) is list and 5 <= len(rows) <= 128, "expected 5–128 examples")
    seen, roles, y, texts = set(), [], [], []
    for r in rows:
        _require(type(r) is dict and set(r) == {"id","text","label","role"}, "invalid task fields")
        rid, text, role = r["id"], r["text"], r["role"]
        _require(type(rid) is str and re.fullmatch(r"[\w.-]{1,96}", rid, re.ASCII)
                 and rid not in seen, "expected unique short row IDs")
        _require(type(text) is str and text.strip() and len(text) <= 512 and
                 all(c.isprintable() or c == "\n" for c in text), "invalid prompt")
        _require(role in _ROLES and (r["label"] is None if role == "control" else r["label"] in labels),
                 "check row role and label")
        seen.add(rid)
        texts.append(text)
        roles.append(role)
        y.append(-1 if role == "control" else labels.index(r["label"]))
    _require(set(roles) == set(_ROLES), "include early, forget, late, probe and control rows")
    return labels, texts, roles, y


def _duplicates(encoded, roles):
    groups = {}
    for i, tokens in enumerate(encoded):
        groups.setdefault(tuple(tokens), []).append(i)
    duplicate = [g for g in groups.values() if len(g) > 1]
    _require(all(roles[i] not in ("probe", "control") for g in duplicate for i in g),
             "probes and controls must be unique after tokenization")
    return duplicate


def _context(model, tokenizer):
    # Bind the serialized fast tokenizer and the forward configuration, never a machine path.
    config = model.config.to_dict()
    for key in ("_name_or_path", "_commit_hash"):
        config.pop(key, None)
    return dict(identity=lm.identity(model),
                config_sha256=_digest(canonical(config)),
                tokenizer_sha256=_digest(tokenizer.backend_tokenizer.to_str().encode()))


def _table(patch):
    columns = np.array(patch["columns"], dtype=np.int64)
    with np.errstate(over="raise", invalid="raise"):
        values = np.array(patch["values"], dtype=np.float32)
    _require(columns.shape == (128,) and values.shape == (len(patch["ids"]), 128)
             and np.isfinite(values).all(), "invalid saved head")
    return columns, values


def _log(view, arm, encoded, *, extra=None):
    titles = {
        "parent": "Read the unedited model",
        "early": "Restore the early snapshot",
        "full": "Teach the complete set",
        "removed": "Subtract the requested examples",
        "refit": "Fit again using retained rows only",
        "restored": "Restore the original output table",
        "reload": "Replay saved cells on a fresh model",
        "cold": "Recheck the untouched parent after replay",
    }
    n, t = len(encoded), max(map(len, encoded))
    view.emit("measure", titles[arm],
              "One pass over the same examples. Every fitted branch starts from the original weights.",
              metrics={"Examples": n, "Input width": t},
              cost={"Calls": (n+15)//16, "Rows": n, "Input positions": n*t},
              tags={} if extra is None else extra)


def _pass(model, encoded, view, store, arm):
    _require(_STEPS[len(store["logits"])] == arm, "invalid pass order")
    hidden, logits = lm.forward(model, encoded, batch_size=16)
    store["logits"][arm] = logits
    store["hidden"][arm] = _digest(hidden.tobytes())
    _log(view, arm, encoded)
    return hidden, logits


def _first(model_dir, task, view, out, store):
    labels, prompts, roles, targets = _validate(task)
    model, tok = swap_lab.load_local(model_dir)
    context = _context(model, tok)
    parent = context["identity"]
    ids, encoded = lm.inputs(tok, labels, prompts, parent["vocab_size"])
    duplicate = _duplicates(encoded, roles)
    view.emit("inspect", "Keep the input features fixed",
              "A temporary output table keeps the input embeddings unchanged, even for a tied model.",
              metrics={"Repeated training groups":len(duplicate), "Candidate labels": len(ids)},
              tags={"Original tables": "shared" if parent["tied"] else "separate"}, cost={"Model loads":1})
    hidden, original = _pass(model, encoded, view, store, "parent")
    parent_rows = lm.parent_rows(model, ids)
    fit = residual_fit.fit(hidden, np.ascontiguousarray(original[:, ids]), original.max(axis=1),
                           np.array(targets, dtype=np.int64), roles, parent_rows)
    cols, values = fit["columns"], fit["values"]
    view.emit("edit", "Build four output patches",
              "The fit uses the same 128 coordinates for each label. The independent reference uses only early and late rows.",
              metrics={"Addresses per branch": int(values["full"].size),
                       "Rows withdrawn": roles.count("forget"), "Later additions":roles.count("late")},
              cost={"Regularized fits":4})
    for arm in ("early", "full", "removed", "refit"):
        with lm.installed(model, ids, cols, values[arm], parent=parent) as proof:
            _pass(model, encoded, view, store, arm)
        store["edits"][arm] = proof
    _pass(model, encoded, view, store, "restored")
    patch = dict(format="owh.residual.v1", context=context, labels=labels, ids=ids,
                 columns=cols.tolist(), values=values["removed"].tolist(),
                 branch_sha256=store["edits"]["removed"]["branch_sha256"])
    patch_hash = _save(out / "patch.json", patch)
    store.update(duplicates=duplicate, encoded_sha256=_digest(canonical(encoded)),
                 fit=fit["report"], patch_sha256=patch_hash, context=context)


def _second(model_dir, task, view, out, store):
    model, tok = swap_lab.load_local(model_dir)
    patch = _read(out / "patch.json", store["patch_sha256"])
    context = _context(model, tok)
    _require(context == patch["context"] == store["context"], "fresh parent or tokenizer changed")
    parent = context["identity"]
    ids, encoded = lm.inputs(tok, patch["labels"], [r["text"] for r in task["rows"]], parent["vocab_size"])
    _require(_digest(canonical(encoded)) == store["encoded_sha256"] and ids == patch["ids"],
             "fresh tokenization changed")
    view.emit("inspect", "Open the saved patch", "A second load checks the original weights and tokenizer.",
              cost={"Model loads":1})
    with lm.installed(model, ids, *_table(patch), parent=parent) as proof:
        _require(proof["branch_sha256"] == patch["branch_sha256"], "fresh branch changed")
        _pass(model, encoded, view, store, "reload")
    store["edits"]["reload"] = proof
    _pass(model, encoded, view, store, "cold")
    return ids


def _validate_locations(out, root, model_dir, report):
    paths = [Path(p).resolve() for p in (out, root, model_dir)]
    for i, p in enumerate(paths):
        for q in paths[:i]:
            _require(not p.is_relative_to(q) and not q.is_relative_to(p),
                     "keep display, model and private directory separate")
    if report is not None:
        file = Path(report)
        _require(not file.exists() and not file.is_symlink() and file.parent.is_dir()
                 and not file.resolve().is_relative_to(paths[0])
                 and not file.resolve().is_relative_to(paths[2]), "choose a fresh external report file")


def run(task, *, model_dir, out, root, run_id=None, report=None):
    """Fit a sparse output patch, withdraw the forget cohort and independently replay it."""
    _, _, roles, y = _validate(task)
    task_key = _digest(canonical(task))
    _validate_locations(out, root, model_dir, report)
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    store = dict(logits={}, hidden={}, edits={}, task_sha256=task_key)
    with Run(root, task="withdrawal", title="Withdraw examples from an output patch",
             model="Local causal decoder · CPU FP32", actor="Supervised edit", kind="Development",
             run_id=run_id, goal="Compare subtraction with a retained-only rebuild, then verify a fresh load.") as view:
        view.emit("plan", "Freeze the row assignments",
                  "An example can share its text with a retained duplicate. No source or pretraining data is erased.",
                  metrics={r.title(): roles.count(r) for r in _ROLES})
        _first(model_dir, task, view, out, store)
        gc.collect()
        ids = _second(model_dir, task, view, out, store)
        _require(_digest(canonical(task)) == task_key, "task changed during the run")
        scores = residual_scores.summarize(store.pop("logits"), ids, y, roles)
        same_hidden = len(store["hidden"]) == len(_STEPS) and len(set(store["hidden"].values())) == 1
        proofs = store["edits"]
        state = store["context"]["identity"]
        restored = all(p["parent_sha256"] == p["restored_sha256"] == state["state_sha256"]
                       and not p["branch_tied"] and p["cells"] == len(ids)*128 for p in proofs.values())
        same_branch = len({proofs[k]["branch_sha256"] for k in ("removed","refit","reload")}) == 1
        verified = bool(store["fit"]["numeric_ok"] and scores["verified"] and same_hidden
                        and restored and same_branch)
        store.update(format="owh.withdrawal.v1", scores=scores, same_hidden=same_hidden,
                     restored=restored, same_branch=same_branch, verified=verified,
                     run_id=view.id, roles=roles)
        residual_view.emit(view, scores, store["fit"], roles, verified=verified, tied=state["tied"])
    store["head"] = view.head
    receipt = _save(out / "receipt.json", store)
    result = check(out, receipt, root=root)
    if report is not None:
        from .viewer import export
        result["report"] = export(root, report)
    return result


def _pair(out, receipt_sha256):
    _require(type(receipt_sha256) is str and re.fullmatch("[0-9a-f]{64}", receipt_sha256),
             "pin the original receipt digest")
    path = Path(out)
    saved = _read(path/"receipt.json", receipt_sha256, limit=4*1024*1024)
    _require(saved["format"] == "owh.withdrawal.v1" and type(saved["verified"]) is bool
             and re.fullmatch("[0-9a-f]{64}", saved["patch_sha256"]), "unknown receipt")
    patch = _read(path/"patch.json", saved["patch_sha256"])
    _require(patch["format"] == "owh.residual.v1" and patch["context"] == saved["context"]
             and patch["branch_sha256"] == saved["edits"]["removed"]["branch_sha256"],
             "patch and receipt disagree")
    _table(patch)
    return saved, patch


def check(out, receipt_sha256, *, root=None):
    """Integrity check against a separately held digest. Does not execute a decoder."""
    saved, _ = _pair(out, receipt_sha256)
    if root is not None:
        event = inspect_run(root, saved["run_id"])
        _require(event["status"] == "completed" and event["head"] == saved["head"],
                 "different display record")
    return dict(run_id=saved["run_id"], head=saved["head"], verified=saved["verified"],
                patch_sha256=saved["patch_sha256"], receipt_sha256=receipt_sha256)


@contextmanager
def attached(model, tokenizer, out, receipt_sha256):
    """Use the verified output patch for ordinary inference in a dedicated model process."""
    saved, patch = _pair(out, receipt_sha256)
    _require(saved["verified"], "withheld patch, inspect the failed comparison")
    context = _context(model, tokenizer)
    _require(context == patch["context"], "parent, tokenizer or configuration mismatch")
    with lm.installed(model, patch["ids"], *_table(patch), parent=context["identity"]) as proof:
        _require(proof["branch_sha256"] == patch["branch_sha256"], "branch identity mismatch")
        yield proof


def predict(prompt, *, model_dir, out, receipt_sha256):
    """Compare one prompt before and during attachment. The result contains decoded tokens."""
    saved, patch = _pair(out, receipt_sha256)
    _require(saved["verified"], "withheld patch")
    _require(type(prompt) is str and 0 < len(prompt) <= 512, "provide one short local prompt")
    model, tok = swap_lab.load_local(model_dir)
    ids, encoded = lm.inputs(tok, patch["labels"], [prompt], patch["context"]["identity"]["vocab_size"])
    _require(ids == patch["ids"], "label encoding changed")

    def top():
        _, z = lm.forward(model, encoded, batch_size=1)
        winners = np.flatnonzero(z[0] == z[0].max())
        w = int(winners[0])
        return dict(top=tok.decode([w],clean_up_tokenization_spaces=False), token_id=w,
                    tied=len(winners)>1, selected_scores=z[0,ids].tolist())
    before = top()
    with attached(model, tok, out, receipt_sha256):
        after = top()
    return dict(before=before, after=after, labels=patch["labels"], calls=2)


def main(argv=None):
    p = argparse.ArgumentParser(prog="owh memory",
        description="Withdraw training examples from a new supervised output patch. No pretraining data erasure.")
    subs = p.add_subparsers(required=True, dest="command")
    subs.add_parser("sample", help="Create a small JSON assignment file").add_argument("file",type=Path)
    start = subs.add_parser("run", help="Fit a new patch, withdraw rows, independently refit and cold replay")
    start.add_argument("file", type=Path)
    start.add_argument("--root", type=Path,required=True,help="Separate Open Weight Harness display directory")
    start.add_argument("--run-id")
    start.add_argument("--report",type=Path)
    audit = subs.add_parser("check", help="Check local files against the digest from run, without inference")
    audit.add_argument("--root",type=Path,help="Also check the display stream")
    use = subs.add_parser("predict", help="Compare a prompt on the original model and the verified patch")
    use.add_argument("--stdin",action="store_true",required=True,help="Read one prompt from stdin")
    for cmd in (start, use):
        cmd.add_argument("--model-dir",required=True,type=Path,help="Existing local safetensors GPT-NeoX or Qwen2")
    for cmd in (start,audit,use):
        cmd.add_argument("--out",required=True,type=Path,help="Private artifact directory")
    for cmd in (audit,use):
        cmd.add_argument("--receipt-sha256",required=True)
    args = p.parse_args(argv)
    try:
        if args.command == "sample":
            result = {"sha256": _save(args.file, sample())}
        elif args.command == "check":
            result = check(args.out, args.receipt_sha256, root=args.root)
        elif args.command == "run":
            result = run(_read(args.file), model_dir=args.model_dir, out=args.out, root=args.root,
                         run_id=args.run_id, report=args.report)
        else:
            result = predict(sys.stdin.read(514).removesuffix("\n"), model_dir=args.model_dir,
                             out=args.out, receipt_sha256=args.receipt_sha256)
        print(canonical(result).decode())
        return 0 if result.get("verified", True) else 1
    except ImportError:
        print("Install Open Weight Harness with the transformers extra for decoder execution.",file=sys.stderr)
    except (ValueError, TypeError, RuntimeError, OSError, KeyError, ArithmeticError, RecursionError):
        print("Memory operation failed. Check local paths, assignment schema, model and receipt. "
              "Use a new private directory for each run.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
