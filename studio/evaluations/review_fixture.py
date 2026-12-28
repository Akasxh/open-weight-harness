"""Write a deterministic, wholly synthetic display into an unused directory."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from wsp_studio import record


# Letters describe an observation against its own reference. Reference answers
# need not match those of earlier observations of the same case.
_GRADES = {
    "+": (False, True), "-": (True, False), "K": (True, True), "M": (False, False),
    "?": (True, None), "!": (None, True), "U": (None, None),
}


def _row(i, grade, group="target"):
    before, after = _GRADES[grade]
    return dict(id=f"synthetic-{i:02d}", group=group, before=before, after=after)


def _rows(grades, groups, order=None):
    if len(grades) != len(groups):
        raise ValueError("one grade per assignment required")
    return [_row(i, grades[i], groups[i]) for i in (range(len(grades)) if order is None else order)]


def _change(index, cells):
    # Synthetic changes of magnitude one. A negative count marks an undefined
    # relative norm, as when the original matrix is zero.
    size = abs(cells)
    before = bytes(64) if cells < 0 else bytes([1])*64
    after = bytes([2 if cells > 0 else 1])*size + before[size:]
    return dict(name=f"block.{index}", shape=[8, 8], changed=size, max_abs=1, l2=size**0.5,
                relative=None if cells < 0 else size**0.5/8,
                before=sha256(before).hexdigest(), after=sha256(after).hexdigest())


def _event(action, rows=(), *, changes=(), **cost):
    return dict(action=action, title="Synthetic display observation", note="", tags={}, plots=[],
                metrics={}, cost=cost, pairs=list(rows),
                changes=[_change(i, n) for i, n in enumerate(changes)])


def _repeat():
    # Two gaps, a temporarily ungraded result and more than one page of history.
    events = []
    for step in range(1, 23):
        if step in (5, 14):
            events.append(_event("inspect"))
            continue
        result = {1: "+", 6: "-", 8: "+", 18: "-", 19: "?", 20: "+"}.get(step, "K")
        rows = [_row(0, result)]
        if step == 1:
            rows.insert(0, _row(1, "K", "protected"))
        events.append(_event("score", rows))
    return events


def _runs():
    teams = ["target", "protected", "protected", "protected", "target", "target"]
    yield "completed", [
        _event("open"), _event("score", _rows("+K-++M", teams)), _event("restore"),
        _event("score", _rows("+KKMMM", teams, [2, 3, 1, 5, 0, 4])),
    ]
    yield "completed", _repeat()
    yield "completed", [
        _event("score", [_row(i, "+" if i % 5 < 3 else "K") for i in range(40)]),
        _event("compare", [_row(i, "-" if i % 2 else "K") for i in reversed(range(40))]),
    ]
    yield "completed", [
        _event("edit", changes=(9,)), _event("edit", changes=(-16, 9)),
        _event("restore", changes=(36,)), _event("edit", changes=(4, 4, 4)),
        _event("edit", changes=(1, 4)),
    ]
    yield "completed", [_event("probe", logical_examples=60, executed_examples=12)]
    teams = ["target", "protected", "protected", "target", "nearby", "ordinary", "ordinary"]
    yield "completed", [
        _event("score", _rows("?!!U?K?", teams)),
        _event("verify", _rows("K+K+-KK", teams[:6]+["nearby"], [5, 2, 4, 3, 1, 6, 0])),
    ]
    yield _failed(20, 14, 5, "K")
    teams = ["target", "target", "protected", "target", "protected"]
    yield "completed", [
        _event("score", _rows("++K++", teams)), _event("inspect"),
        _event("evaluate", _rows("-K---", teams, [1, 4, 2, 3, 0])),
        _event("verify", _rows("K???K", teams, [3, 1, 0, 4, 2])),
    ]
    teams = ["target"]*4 + ["nearby", "nearby", "ordinary", "revoked"]
    yield "completed", [
        _event("score", _rows("++++-+KK", teams), changes=(1,)),
        _event("score", _rows("+++MKK?K", teams), changes=(1,)),
        _event("score", _rows("+++-KKKK", teams), changes=(9,)),
        _event("score", _rows("+++MK+-K", teams), changes=(1,)),
        _event("score", _rows("++MMKKK-", teams), changes=(4,)),
        _event("score", _rows("+MMMKKKK", teams), changes=(1,)),
    ]
    yield "completed", [_event("probe", logical_examples=8, executed_examples=8)]
    yield _failed(42, 39, 3, "-")
    yield "completed", [_event("probe", logical_examples=63, executed_examples=42)]
    yield _failed(70, 68, 0, "K")
    yield "completed", [_event("probe", logical_examples=40, executed_examples=29)]
    yield "completed", [_event("probe", logical_examples=35, executed_examples=18)]
    yield _failed(65, 55, 5, "K")
    yield _failed(71, 60, 11, "-")
    yield "completed", [_event("probe", logical_examples=88, executed_examples=70)]


def _failed(started, completed, failed, protection):
    return "failed", [
        _event("inspect", started_rows=started, logical_examples=started, executed_examples=completed),
        _event("score", [_row(0, "-"), _row(1, protection, "protected")], completed_rows=completed),
        _event("fail", failed_rows=failed),
    ]


def generate(root):
    """Use the record encoder with fixed clocks and run IDs, never a live Run."""
    root = Path(root)
    root.mkdir(mode=0o700, exist_ok=False)
    for index, (status, events) in enumerate(_runs()):
        key = f"observation-{index:02d}"
        clock = f"2024-01-01T00:{index:02d}:"
        meta = dict(id=key, task="review", model="Synthetic", actor="Fixture", kind="Self-reported",
                    title="Synthetic review", goal="Exercise a read-only client.", started=clock+"00+00:00")
        records = [{"meta": meta}]
        records.extend(dict(event=dict(event, step=i, at=clock+f"{i:02d}+00:00"))
                       for i, event in enumerate(events, 1))
        records.append({"status": status})
        head = "0"*64
        with (root/(key+".studio.jsonl")).open("xb") as stream:
            for item in records:
                raw, head = record._encode(item, head)
                stream.write(raw)
        if record.inspect_run(root, key)["head"] != head:
            raise ValueError("synthetic display failed validation")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("display", type=Path, help="fresh path under an existing parent")
    generate(parser.parse_args().display)
