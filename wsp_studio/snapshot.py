"""A bounded, read-only projection of completed or failed Open Weight Harness display streams.

Use a dedicated local directory controlled by the operator. Construction reads
once, then drops paths, original identifiers and free text. A digest binds the
ordered display heads, never actor authenticity, grading or export eligibility.
Even pseudonymous outcomes and numeric magnitudes can be sensitive.
"""

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import stat

from . import record


_SUFFIX = ".studio.jsonl"
_ACTIONS = frozenset("""
    open inspect plan request measure propose edit intervene score fit verify
    retain rollback restore reject decide finish fail compare evaluate replay
    check predict withdraw commit export probe
""".split())
_GROUPS = frozenset("""
    target protected nearby ordinary base keep revoked train forget probe
    early late control fit transfer retain retained removed fresh
    forget-copy forget-unique
""".split())
_COSTS = frozenset("""
    turns tries invalid_turns logical_rows started_rows completed_rows failed_rows
    logical_examples executed_examples forwards_started failed_calls calls rows
    loads positions input_tokens padded_input_tokens solves fit_rows hidden_rows
    lexical_rows neighbor_rows dense_kernel_entries lexical_kernel_entries
    half_cells prediction_rows failed_passes encodes strings plans proposals
    rival_suites roundings stored_patches projected_rows installations
    backbone_calls backbone_rows backbone_positions lm_head_calls lm_head_rows
    lm_head_positions characters tokenizer_ids
    deletion_rows probe_rows feature_rows relearn_rows windows
    forwards suffix_forwards batches_started branches_started forecast_rows
    active_tokens padded_slots token_slots
    ablations reverse_calls reverse_rows reverse_positions
    supports subsets systems constraint_rows constraints projected_constraints
    feasible_systems cache_hits numpy_rows fsum_rows physical_rows verified_rows
    numeric_failures disagreements rounding_failures host_replay_rows recount_rows
""".split()) | {
    "Actor calls", "Actor seconds", "Prompt tokens", "Generated tokens",
    "Prompt tokens unknown (calls)", "Generated tokens unknown (calls)",
    "Host check rows", "Calls", "Rows", "Input positions", "Model loads",
    "Regularized fits", "Physical passes", "Cells written",
}
_FILTERS = ("all", "fixed", "lost", "kept", "missed", "invalid")
_MAX_INT = 2**53 - 1


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _inventory(root):
    """Reject mixed directories, links and special files before opening streams."""
    directory = root.lstat()
    _require(stat.S_ISDIR(directory.st_mode), "expected a directory")
    entries, total = [], 0
    with os.scandir(root) as scan:
        for entry in scan:
            _require(len(entries) < 64 and entry.name.endswith(_SUFFIX), "unexpected display entry")
            info = entry.stat(follow_symlinks=False)
            total += info.st_size
            _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                     and 0 < info.st_size <= record.MAX_RUN and total <= record.MAX_EXPORT,
                     "invalid display file")
            entries.append((entry.name.removesuffix(_SUFFIX), _identity(info)))
    _require(entries, "empty display")
    return _identity(directory), sorted(entries)


def _changes(changes):
    """Peak magnitudes across reported tensors. Never combine unrelated L2 norms."""
    changed = sum(item["changed"] for item in changes)
    relative = [item["relative"] for item in changes if item["relative"] is not None]
    return dict(tensors=len(changes), changed_cells=changed if changed <= _MAX_INT else None,
                max_abs=max((c["max_abs"] for c in changes), default=None),
                max_l2=max((c["l2"] for c in changes), default=None),
                max_relative=max(relative, default=None), missing_relative=len(changes)-len(relative))


def _reduce(source):
    """Keep only controlled labels, numeric summaries and boolean/null observations."""
    cases, groups, history = {}, {}, defaultdict(list)
    events, totals, omitted = [], {}, 0
    first, last, loss, paired = None, None, None, 0
    for event in source["events"]:
        step = event["step"]
        action = event["action"] if event["action"] in _ACTIONS else "other"
        cost = {k: v for k, v in event["cost"].items() if k in _COSTS}
        hidden = len(event["cost"]) - len(cost)
        omitted += hidden
        for key, value in cost.items():
            prior = totals.get(key, 0)
            if prior is not None:
                subtotal = prior + value
                if not math.isfinite(subtotal) or (type(subtotal) is int and subtotal > _MAX_INT):
                    subtotal = None
                totals[key] = subtotal

        pairs = []
        for row in event["pairs"]:
            case = cases.setdefault(row["id"], f"c{len(cases):04d}")
            group = row["group"]
            if group not in _GROUPS:
                group = groups.setdefault(group, f"g{len(groups):04d}")
            before, after = row["before"], row["after"]
            transition = record._classification(before, after)
            item = dict(case_id=case, group=group, before=before, after=after, transition=transition)
            pairs.append(item)
            history[case].append((step, action, item))
            if loss is None and transition == "lost":
                loss = step
        if pairs:
            first, last, paired = first or step, step, paired + 1
        events.append(dict(step=step, action=action, cost=cost, omitted_costs=hidden,
                           changes=_changes(event["changes"]), pairs=pairs))
    summary = dict(status=source["status"], steps=len(events), cases=len(cases), paired_steps=paired,
                   first_paired_step=first, last_paired_step=last, first_loss_step=loss,
                   cost=totals, omitted_costs=omitted)
    return summary, events, dict(history)


def _load(root):
    before = _inventory(root)
    runs = []
    for key, _ in before[1]:
        source = record.inspect_run(root, key)
        _require(source["status"] in ("completed", "failed"), "unfinished display")
        runs.append((source["started"], key, source["head"], _reduce(source)))
        del source
    _require(before == _inventory(root), "display changed during snapshot")
    runs.sort(key=lambda item: item[:2])  # Same order as record.payload.
    heads = [dict(id=key, head=head) for _, key, head, _ in runs]
    digest = sha256(record.canonical(dict(format="wsp.snapshot.v1", heads=heads))).hexdigest()
    return digest, {f"r{i:03d}": data for i, (_, _, _, data) in enumerate(runs)}


def _counts(rows):
    return record.tally([dict(id=r["case_id"], group=r["group"], before=r["before"], after=r["after"])
                         for r in rows])


def _page(digest, items, offset, limit, **extra):
    _require(type(offset) is int and 0 <= offset <= len(items)
             and type(limit) is int and 1 <= limit <= 16, "Expected an in-range offset and limit of 1–16.")
    stop = min(offset + limit, len(items))
    return dict(digest=digest, offset=offset, limit=limit, total=len(items),
                next_offset=stop if stop < len(items) else None,
                items=deepcopy(items[offset:stop]), **extra)


class Snapshot:
    """Freeze 1–64 terminal runs. No further filesystem access follows construction.

    Run handles r000 onward follow record.payload order. A case gets c0000
    onward at its first appearance within its run. A repeated ID keeps its
    handle even if its group changes. Unknown group labels get g0000 onward.
    Handles have meaning only under the same snapshot digest and run.
    """

    __slots__ = ("_digest", "_runs")

    def __init__(self, root, *, expected=None):
        if expected is not None:
            _require(type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected),
                     "Expected a lowercase SHA-256 snapshot digest.")
        try:
            digest, runs = _load(Path(root))
        except (OSError, TypeError, ValueError, OverflowError, RecursionError):
            raise ValueError("Expected 1–64 complete, valid streams in a dedicated display directory.") from None
        _require(expected is None or digest == expected, "Snapshot differs from the expected digest.")
        self._digest, self._runs = digest, runs

    @property
    def digest(self):
        """SHA-256 of canonical {format: wsp.snapshot.v1, heads: [{id, head}, ...]}."""
        return self._digest

    def _run(self, run):
        _require(type(run) is str and run in self._runs, "Choose a run from the catalog.")
        return self._runs[run]

    def _event(self, run, step):
        summary, events, _ = self._run(run)
        _require(type(step) is int and 1 <= step <= len(events), "Choose a one-based step within the run.")
        return summary, events[step-1]

    def catalog(self, offset=0, limit=10):
        """List terminal states and step pointers. An unrepresentable cost total is null."""
        items = [dict(run=key, **data[0]) for key, data in self._runs.items()]
        return _page(self.digest, items, offset, limit)

    def trace(self, run, step):
        """Inspect one event. Counts include every case, including invalid pairs."""
        summary, event = self._event(run, step)
        report = _counts(event["pairs"])
        groups = report["groups"]
        keys = sorted(groups, key=lambda key: (key not in _GROUPS, key))[:16]
        return dict(digest=self.digest, run=run, status=summary["status"], steps=summary["steps"],
                    counts=report["total"], groups={k: groups[k] for k in keys},
                    omitted_groups=len(groups)-len(keys),
                    **deepcopy({k: v for k, v in event.items() if k != "pairs"}))

    def pairs(self, run, step, offset=0, limit=16, filter="all"):
        """Page after filtering. Total is the match count, counts cover the whole step."""
        _, event = self._event(run, step)
        _require(type(filter) is str and filter in _FILTERS, "Choose all, fixed, lost, kept, missed or invalid.")
        rows = event["pairs"]
        matches = rows if filter == "all" else [r for r in rows if r["transition"] == filter]
        return _page(self.digest, matches, offset, limit, run=run, step=step, filter=filter,
                     counts=_counts(rows)["total"])

    def history(self, run, case_id, offset=0, limit=16):
        """Return only observed steps for one run-local case, in stream order."""
        _, _, cases = self._run(run)
        _require(type(case_id) is str and case_id in cases, "Choose a case from this run's pairs.")
        result = _page(self.digest, cases[case_id], offset, limit, run=run, case_id=case_id)
        result["items"] = [dict(step=step, action=action, **item) for step, action, item in result["items"]]
        return result
