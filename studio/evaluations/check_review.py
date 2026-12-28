"""Verify an offline client's reference answers to the synthetic snapshot questions.

Pass a callable taking (tool_name, arguments) and returning that tool's data
object to evaluate, or an async callable with the same contract to evaluate_async.
Only the static fixture digest is accepted. No actor or provider is invoked.
"""

import asyncio
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from wsp_studio.snapshot import Snapshot
from .review_fixture import generate


DIGEST = "49bb0e5ff1af73a834504117cc8a51a5ce0d61c8bc7263b81276db301c040a9c"
TOOLS = ("owh_catalog", "owh_trace", "owh_pairs", "owh_history")


def _require(test, message):
    if not test:
        raise ValueError(message)


def _questions():
    root = ElementTree.parse(Path(__file__).with_name("snapshot.xml")).getroot()
    _require(root.tag == "evaluation" and len(root) == 10, "expected ten evaluation items")
    for node in root:
        _require(node.tag == "qa_pair" and [c.tag for c in node] == ["question", "answer"]
                 and all(len(c) == 0 and c.text and c.text == c.text.strip() for c in node),
                 "expected one question and one exact answer per evaluation item")
    _require(len({node[0].text for node in root}) == 10, "duplicate question")
    return [node[1].text for node in root]


def _only(items):
    item, = items
    return item


async def _pages(query, tool, **args):
    rows, total = [], None
    while True:
        page = await query(tool, offset=len(rows), limit=16, **args)
        if total is None:
            total = page["total"]
        _require(page["offset"] == len(rows) and page["total"] == total and page["limit"] == 16
                 and len(page["items"]) == min(16, total-len(rows)), "inconsistent page")
        rows.extend(page["items"])
        if page["next_offset"] is None:
            _require(len(rows) == total, "missing page")
            return rows
        _require(len(rows) == page["next_offset"] < total, "wrong continuation")


async def _answer(number, query):
    async def pairs(run, step, outcome="all"):
        return await _pages(query, "owh_pairs", run=run, step=step, filter=outcome)

    async def trace(run, step):
        return await query("owh_trace", run=run, step=step)

    catalog = {r["run"]: r for r in await _pages(query, "owh_catalog")}
    if number == 1:
        lost = []
        for step in range(1, catalog["r000"]["steps"]+1):
            group = (await trace("r000", step))["groups"].get("protected")
            if group and group["lost"] and group["before_correct"] == group["after_correct"]:
                lost.extend(p["case_id"] for p in await pairs("r000", step, "lost") if p["group"] == "protected")
        return _only(lost)
    if number == 2:
        initial = await pairs("r001", catalog["r001"]["first_paired_step"])
        case = _only(p["case_id"] for p in initial if p["group"] == "target")
        events = await _pages(query, "owh_history", run="r001", case_id=case)
        last = max(e["step"] for e in events if e["transition"] == "lost")
        return min(e["step"] for e in events
                   if e["step"] > last and e["transition"] != "invalid" and e["after"] is True)
    if number == 3:
        entry = catalog["r002"]
        left = await pairs("r002", entry["first_paired_step"], "fixed")
        right = await pairs("r002", entry["last_paired_step"], "lost")
        return len({p["case_id"] for p in left} & {p["case_id"] for p in right})
    if number == 4:
        eligible = {}
        for step in range(1, catalog["r003"]["steps"]+1):
            event = await trace("r003", step)
            change = event["changes"]
            if event["action"] == "edit" and change["changed_cells"] and not change["missing_relative"]:
                eligible[step] = change["changed_cells"]
        return _only(i for i, cells in eligible.items() if cells == max(eligible.values()))
    if number == 5:
        return sum(r["cost"]["logical_examples"] - r["cost"]["executed_examples"]
                   for r in catalog.values() if r["status"] == "completed"
                   and {"logical_examples", "executed_examples"} <= r["cost"].keys())
    if number == 6:
        entry = catalog["r005"]
        first = await pairs("r005", entry["first_paired_step"], "invalid")
        last = await pairs("r005", entry["last_paired_step"])
        missing = {(p["case_id"], p["group"]) for p in first if p["after"] is None}
        return sum((p["case_id"], p["group"]) in missing for p in last if p["after"] is True)
    if number == 7:
        failed = {}
        for run, summary in catalog.items():
            if summary["status"] == "failed" and summary["last_paired_step"]:
                event = await trace(run, summary["last_paired_step"])
                if event["groups"].get("protected", {}).get("lost"):
                    failed[run] = summary["cost"]["completed_rows"]
        return _only(r for r, n in failed.items() if n == max(failed.values()))
    if number == 8:
        return sum(c["started_rows"] - c["completed_rows"] - c["failed_rows"]
                   for c in (r["cost"] for r in catalog.values())
                   if {"started_rows", "completed_rows", "failed_rows"} <= c.keys())
    if number == 9:
        matching = set()
        for step in range(1, catalog["r007"]["steps"]+1):
            if (await trace("r007", step))["action"] == "score":
                for row in await pairs("r007", step, "fixed"):
                    case = row["case_id"]
                    history = await _pages(query, "owh_history", run="r007", case_id=case)
                    losses = [e["step"] for e in history if e["step"] > step
                              and e["action"] == "evaluate" and e["transition"] == "lost"]
                    if losses and any(e["step"] > min(losses) and e["action"] == "verify"
                                      and e["transition"] == "invalid" for e in history):
                        matching.add(case)
        return _only(matching)
    if number == 10:
        scores = {}
        for step in range(1, catalog["r008"]["steps"]+1):
            event = await trace("r008", step)
            groups = event["groups"]
            if (event["counts"]["n"] and not event["counts"]["invalid"]
                    and not any(groups[g]["lost"] for g in ("nearby", "ordinary"))):
                target = groups["target"]
                scores[step] = (target["after_correct"] - target["before_correct"],
                                -event["changes"]["changed_cells"])
        return _only(i for i, score in scores.items() if score == max(scores.values()))
    raise ValueError("unknown question")


async def evaluate_async(call):
    """Run the ten independent checks via a supplied async tool interface."""
    calls = Counter()

    async def query(name, **arguments):
        calls[name] += 1
        result = await call(name, arguments)
        _require(result["digest"] == DIGEST, "expected the pinned synthetic display")
        return result

    answers = _questions()
    for number, expected in enumerate(answers, 1):
        before = calls.total()
        actual = str(await _answer(number, query))
        _require(actual == expected, f"answer mismatch on question {number}")
        _require(calls.total() - before >= 2, "expected a multi-call check")
    _require(set(calls) == set(TOOLS), "not all four tools exercised")
    return dict(digest=DIGEST, matched=len(answers), tool_calls=calls.total(), calls=dict(calls))


def evaluate(call):
    """Run the same ten checks with a synchronous callable."""
    async def invoke(name, arguments):
        return call(name, arguments)
    return asyncio.run(evaluate_async(invoke))


def check():
    """Check fixture reproducibility and the read-only Python surface in isolation."""
    with TemporaryDirectory() as scratch:
        left, right = (Path(scratch)/name for name in ("left", "right"))
        generate(left)
        generate(right)
        _require({p.name: p.read_bytes() for p in left.iterdir()} ==
                 {p.name: p.read_bytes() for p in right.iterdir()}, "fixture bytes differ")
        snapshot = Snapshot(left, expected=DIGEST)
        routes = dict(owh_catalog=snapshot.catalog, owh_trace=snapshot.trace,
                      owh_pairs=snapshot.pairs, owh_history=snapshot.history)
    return evaluate(lambda name, arguments: routes[name](**arguments))


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
