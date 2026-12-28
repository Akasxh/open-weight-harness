"""Test tag revisions on an isolated local router. Never apply a saved patch."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

from .record import Run, canonical, inspect_run, parse, payload


def _need(ok):
    if not ok:
        raise ValueError("invalid tag session")


def _sha(raw):
    return sha256(raw).hexdigest()


def _pin(value):
    _need(type(value) is str and re.fullmatch("[a-f0-9]{64}", value))
    return value


def _path(name):
    """Use stable operator-owned directories. Reject links in all session paths."""
    path = Path(name).absolute()
    _need(".." not in path.parts)
    # The system temporary directory on macOS starts with a system alias.
    if sys.platform == "darwin" and path.parts[1:2] in (("var",), ("tmp",)):
        path = Path("/private", *path.parts[1:])
    for part in (*reversed(path.parents), path):
        _need(not part.is_symlink())
    return path


def _read(path, limit=1 << 20):
    flags = os.O_NOFOLLOW | os.O_NONBLOCK
    with open(path, "rb", opener=lambda p, f: os.open(p, f | flags)) as stream:
        info = os.fstat(stream.fileno())
        _need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= limit)
        raw = stream.read(limit + 1)
        _need(len(raw) == info.st_size)
        return raw


def _write(path, raw):
    with open(path, "xb", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW, 0o600)) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return _sha(raw)


def _inventory(folder, files, directories=()):
    _need(stat.S_ISDIR(folder.lstat().st_mode) and not folder.lstat().st_mode & 0o077)
    remaining = set(files).union(directories)
    for path in folder.iterdir():
        _need(path.name in remaining)
        remaining.remove(path.name)
        info = path.lstat()
        _need(not info.st_mode & 0o077)
        if path.name in directories:
            _need(stat.S_ISDIR(info.st_mode))
        else:
            _need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
    _need(not remaining)


def sample(source):
    """Create an editable, private example without importing numerical libraries."""
    from .tag_sample import sample as example

    raw = (json.dumps(example(), indent=2) + "\n").encode("ascii")
    return dict(case_sha256=_write(_path(source), raw))


def _fit(raw):
    from .tag_trials import validate

    c = parse(raw)
    _need(type(c) is dict and c.keys() == {"id", "domain", "topics"}
          and type(c["topics"]) is list and len(c["topics"]) == 4)
    topics = []
    for t in c["topics"]:
        _need(type(t) is dict and t.keys() == {"name", "scope", "examples", "checks"})
        topics.append(dict(name=t["name"], scope=t["scope"], examples=t["examples"]))
    catalog = dict(c, topics=topics)
    validate([catalog])
    return catalog


def _fresh(raw):
    c = parse(raw)
    return [dict(id=c["id"], examples=[t["checks"] for t in c["topics"]])]


def _work(catalog, checks, batches, patches, folder):
    """Independently count one parent and eight versions on two complete loads."""
    from .tag_trials import _train

    _need(type(batches) is dict and batches.keys() == {"16", "8"})
    tokens = positions = 0
    for n in (16, 8):
        pair = batches[str(n)]
        _need(type(pair) is list and len(pair) == 2 and all(type(i) is int for i in pair))
        active, padded = pair
        _need(padded % n == 0 and n - 1 + padded // n <= active <= padded <= 64 * n)
        tokens += active
        positions += padded
    chars = sum(len(f"Customer request: {s}\nService category:") for s in _train(catalog) + checks)
    sizes = sum((folder / f"{catalog['id']}-{state}.tag").stat().st_size for state in patches)
    work = Counter(loads=2, model_identity_hashes=4, encodes=4, strings=48, characters=2*chars,
                   tokenizer_calls=8*48+7*4, decoder_calls=7*4, tokenizer_ids=7*4+16*tokens+7*48,
                   fits=1, artifacts=8, patch_bytes=sizes, patch_reads=16, installations=16,
                   calls=36, rows=432, real_tokens=18*tokens, positions=18*positions,
                   lm_head_calls=36, lm_head_rows=432, argmax_rows=384, tie_rows=0)
    for patch in patches.values():
        work.update(patch.cost)
        work.update(patch.cost)
    return dict(work)


def _verify(report, catalog, checks, commitment, store, trace):
    from . import tag_patch, tag_routes as routes, tag_trials

    key = catalog["id"]
    parent, ids = report["parent"], commitment["ids"]
    _need(report.keys() == {"parent", "encoded", "trials", "display", "batches", "work"}
          and report["trials"].keys() == {key}
          and report["encoded"].keys() == {key+"-fit", key+"-fresh"})
    for digest in report["encoded"].values():
        _pin(digest)
    trial = report["trials"][key]
    _need(trial.keys() == {"branches", "fit", "fresh", "fit_info"})
    branches = trial["branches"]
    _need(branches.keys() == set(routes.STATES))
    pins = {s: _pin(b["sha256"]) for s, b in branches.items()}
    _need(len(set(pins.values())) == 8)
    bound = dict(parent=parent, ids=ids, fit_sha256=_sha(canonical([catalog])), patches={key: pins})
    _need(canonical(commitment) == canonical(bound))
    patches = {s: tag_patch.load(store / f"{key}-{s}.tag", expected=pins[s]) for s in routes.STATES}
    info = trial["fit_info"]
    _need(info.keys() == {"rank", "condition", "gram_condition", "max_abs_residual"}
          and type(info["rank"]) is int and info["rank"] == 16
          and all(type(info[k]) in (int, float) and math.isfinite(info[k]) and info[k] >= 1
                  for k in ("condition", "gram_condition"))
          and type(info["max_abs_residual"]) in (int, float) and 0 <= info["max_abs_residual"] <= .05)

    def winners(values, n):
        _need(type(values) is list and len(values) == n
              and all(type(i) is int and 0 <= i < parent["vocab_size"] for i in values))
        return values

    for side in ("fit", "fresh"):
        item = trial[side]
        _need(item.keys() == {"parent", "features"})
        _pin(item["parent"])
        _pin(item["features"])
    events = trace["events"]
    _need([e["action"] for e in events] ==
          ["inspect", "inspect", "propose", "save", "inspect"] + ["edit"]*8 + ["inspect"]*3 + ["restore"]*8)
    for index, count in ((1, 16), (4, 8), (14, 16), (15, 8)):
        _need(events[index]["cost"] == {"Physical passes": 1, "Rows": count})
    for event in (events[0], events[13]):
        _need(event["tags"]["State SHA256"] == parent["state_sha256"])
    live = winners(branches["000"]["winners"], 24)
    shown, grades = {}, {}
    for i, (s, p) in enumerate(patches.items()):
        b = branches[s]
        _need(b.keys() == {"sha256", "proof", "logits", "winners"}
              and b["logits"].keys() == {"fit", "fresh"})
        for digest in b["logits"].values():
            _pin(digest)
        _need(canonical(parent) == canonical(p.parent_identity) and canonical(ids) == canonical(p.class_ids)
              and p.source == patches["111"].source
              and p.values.tobytes() == routes.version(patches["111"].values, s).tobytes())
        proof = dict(parent_sha256=parent["state_sha256"], restored_sha256=parent["state_sha256"],
                     tied=parent["tied"], branch_sha256=_pin(b["proof"]["branch_sha256"]),
                     branch_tied=False, cells=7*parent["hidden_size"], digest=p.digest,
                     source=p.source, head=p.head, cost=p.cost)
        _need(canonical(b["proof"]) == canonical(proof))
        for event in (events[5+i], events[16+i]):
            _need(event["tags"] == {"Patch SHA256": p.file_sha256, "Parent SHA256": parent["state_sha256"]}
                  and event["cost"] == {"Physical passes": 2, "Rows": 24, "Cells written": proof["cells"]}
                  and len(event["changes"]) == 1 and event["changes"][0]["before"] == p.source
                  and event["changes"][0]["after"] == p.head)
        values = winners(b["winners"], 24)
        _need(values[:16] == [ids[j] for j in routes.target(s) for _ in range(4)])
        swaps = {ids[j]: ids[(j+3) % 6] for j in range(6) if s[j % 3] == "1"}
        _need(values == [swaps.get(x, x) for x in live])
        grades[s] = tag_trials.review(live[16:], values[16:], ids, s)
        shown[s] = dict(sha256=p.file_sha256, winners=values, verified=True)
    _need(len({b["proof"]["branch_sha256"] for b in branches.values()}) == 8)
    card = dict(id=key, domain=catalog["domain"], names=[t["name"] for t in catalog["topics"]],
                parent=parent["state_sha256"], branches=shown)
    display = dict(format="wsp.tag-display.v1", model=parent["model_type"], ids=ids, catalogs=[card])
    _need(canonical(report["display"]) == canonical(display))
    _need(canonical(report["work"]) == canonical(_work(catalog, checks, report["batches"], patches, store)))
    return grades, shown


def _audit(out, expected, *, case=None):
    """Validate every file against one separate receipt pin. Never execute the model."""
    from . import tag_routes, tag_trials

    _pin(expected)
    root = _path(out)
    store, display = root / "private", root / "display"
    _inventory(root, {"receipt.json", "report.json", "tags.html", "timeline.html"}, {"private", "display"})
    raw = _read(root / "receipt.json", 65536)
    _need(_sha(raw) == expected)
    proof = parse(raw)
    run_id = proof["run"]
    _need(type(run_id) is str and re.fullmatch("[0-9a-f]{32}", run_id))
    name = run_id + ".studio.jsonl"
    _inventory(display, {name})
    source = _read(store / "case.json")
    if case is not None:
        _need(source == _read(_path(case)))
    catalog = _fit(source)
    key = catalog["id"]
    checks = tag_trials._planes([catalog], _fresh(source))[key]
    _inventory(store, {"case.json", "commitment.json", *(f"{key}-{s}.tag" for s in tag_routes.STATES)})
    commitment = _read(store / "commitment.json")
    report = _read(root / "report.json")
    trace = inspect_run(display, run_id)
    _need(trace["task"] == "tags" and trace["status"] == "completed")
    files = dict(case_sha256=_sha(source), commitment_sha256=_sha(commitment), report_sha256=_sha(report),
                 trace_sha256=_sha(_read(display / name, 16 << 20)),
                 page_sha256=_sha(_read(root / "tags.html", 32 << 20)),
                 timeline_sha256=_sha(_read(root / "timeline.html", 32 << 20)))
    _need(all(proof[k] == v for k, v in files.items()))
    report = parse(report)
    grades, shown = _verify(report, catalog, checks, parse(commitment), store, trace)
    totals = _totals(grades)
    summary = dict(run=run_id, head=trace["head"], totals=totals, work=report["work"])
    _need(raw == canonical(dict(format="wsp.tag-receipt.v1", **files, **summary)) + b"\n")
    return dict(receipt_sha256=expected, **summary), grades, shown, key


def _totals(grades):
    eligible = sum(int(g["repair"]) for g in grades.values())
    return dict(versions=8, replayed=8, fit_per_version=16, checks_per_version=8,
                current_correct=grades["000"]["correct"], eligible=eligible, blocked=7-eligible)


def check(source, out, expected):
    """Bind the supplied original input to the verified session."""
    _need(source is not None)
    return _audit(out, expected, case=source)[0]


def resolve(out, expected, roles):
    """Select on witnessed fit outputs. Veto on checks. Never load a checkpoint."""
    from .tag_routes import resolve as match

    _, grades, shown, key = _audit(out, expected)
    witnessed = {s: b["winners"][:16:4] for s, b in shown.items()}
    state = match(witnessed, roles)
    result = dict(receipt_sha256=expected, roles=roles, state=state, decision="abstain", review=grades.get(state))
    if state == "000":
        result["decision"] = "no_change"
    elif state != "?" and grades[state]["repair"]:
        result.update(decision="approved", patch=f"private/{key}-{state}.tag",
                      patch_sha256=shown[state]["sha256"])
    return result


def _cpu(snapshot):
    from .swap_lab import _preflight

    _preflight(snapshot)
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def run(source, out, model_dir, *, watch=False, audit=None):
    """Run in a dedicated process with two trusted local snapshot loads."""
    source, root = _path(source), _path(out)
    snapshot = Path(model_dir).resolve(strict=True)
    _need(type(watch) is bool and snapshot.is_dir() and not root.is_relative_to(snapshot)
          and not root.exists())
    case = _read(source)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    catalog = _fit(case)
    from . import swap_lab, tag_trials, viewer
    from .editor import _watch
    from .tag_plot import render

    store, display = root / "private", root / "display"
    work, batches = Counter(), {}

    def charge(phase, **cost):
        if audit is not None:
            audit(phase, dict(cost))
        work.update(cost)
        if phase in ("primary", "cold"):
            size = str(cost["rows"])
            pair = [cost["real_tokens"], cost["positions"]]
            _need(batches.setdefault(size, pair) == pair)

    def fresh():
        # Single-file input is visible to its author. Only the fitting API is isolated.
        bound = parse(_read(store / "commitment.json"))
        key = catalog["id"]
        _need(bound["fit_sha256"] == _sha(canonical([catalog])) and _read(source) == case)
        for state in tag_trials.STATES:
            _need(_sha(_read(store / f"{key}-{state}.tag", 2 << 20)) == bound["patches"][key][state])
        _write(store / "case.json", case)
        return _fresh(case)

    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        _cpu(snapshot)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    display.mkdir(mode=0o700)
    with _watch(display, watch) as observer:
        with Run(display, task="tags", title="Service tag rollback", model="Local CPU FP32 decoder",
                 actor="Deterministic output fit", kind="Diagnostic",
                 goal="Replay all eight tag histories and check the original model after each.") as view:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                report = tag_trials.run(lambda: swap_lab.load_local(snapshot), [catalog], fresh, store, view,
                                        charge=charge)
        report.update(work=dict(work), batches=batches)
        checks = tag_trials._planes([catalog], _fresh(case))[catalog["id"]]
        commitment = _read(store / "commitment.json")
        grades, _ = _verify(report, catalog, checks, parse(commitment), store, view.data())
        proof = dict(format="wsp.tag-receipt.v1", run=view.id, head=view.head, work=dict(work),
                     totals=_totals(grades), case_sha256=_sha(case), commitment_sha256=_sha(commitment),
                     trace_sha256=_sha(_read(view.path, 16 << 20)),
                     report_sha256=_write(root / "report.json", canonical(report) + b"\n"),
                     page_sha256=_write(root / "tags.html", render(report["display"]).encode()),
                     timeline_sha256=_write(root / "timeline.html", viewer.html(payload(display))))
        digest = _write(root / "receipt.json", canonical(proof) + b"\n")
        result = check(source, root, digest)
        if observer is not None:
            print("Replay checked. Press Ctrl-C to close the viewer and print the receipt.", file=sys.stderr,
                  flush=True)
            try:
                observer.join()
            except KeyboardInterrupt:
                pass
        return result


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid tag arguments. See weightloom tags --help.\n")


def main(argv=None):
    p = _Parser(prog="weightloom tags", description=__doc__, allow_abbrev=False)
    commands = p.add_subparsers(dest="op", required=True)
    for op, help_text in (("sample", "create a fictional case file"),
                          ("run", "fit and replay eight versions on a dedicated CPU decoder"),
                          ("check", "verify a private session offline against its original input"),
                          ("resolve", "review a requested revision offline without applying it")):
        cmd = commands.add_parser(op, help=help_text, allow_abbrev=False)
        if op != "resolve":
            cmd.add_argument("case", type=Path, help="one case JSON file")
        if op != "sample":
            cmd.add_argument("out", type=Path, help="private session directory")
        if op == "run":
            cmd.add_argument("--model-dir", type=Path, required=True, help="trusted local GPT-NeoX or Qwen2 snapshot")
            cmd.add_argument("--watch", action="store_true", help="open the local read-only observer")
        if op in ("check", "resolve"):
            cmd.add_argument("--expected", required=True, help="separately trusted receipt SHA-256")
        if op == "resolve":
            cmd.add_argument("--roles", required=True, help="three bits in topic order, 1 old, 0 current, ? unknown")
    a = p.parse_args(argv)
    try:
        if a.op == "sample":
            result = sample(a.case)
        elif a.op == "run":
            result = run(a.case, a.out, a.model_dir, watch=a.watch)
        elif a.op == "check":
            result = check(a.case, a.out, a.expected)
        else:
            result = resolve(a.out, a.expected, a.roles)
        print(canonical(result).decode())
        return 0
    except (Exception, KeyboardInterrupt):
        print("Tag operation stopped. Check inputs, local snapshot and receipt pin. "
              "Withhold incomplete output.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
