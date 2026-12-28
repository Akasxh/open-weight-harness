"""Watch a feedback-driven Python callback edit the public classifier fixture."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import sleep

from . import editor, host


def choose(observation: str) -> str:
    """A scripted policy for one missed target in a binary head. No file access."""
    packet = json.loads(observation)
    trials = packet["trials"]
    if trials and trials[-1]["eligible"]:
        return '{"op":"save"}'

    stop = '{"op":"abstain"}'
    weight, rows = packet["weight"], packet["rows"]
    targets = [r for r in rows if r["group"] == "target"]
    if "try" not in packet["allowed"] or len(weight[0]) != 2 or len(targets) != 1:
        return stop
    target = targets[0]
    feature = max(range(len(weight)), key=lambda i: abs(target["x"][i]))
    x = target["x"][feature]
    if x == 0 or target["margin"] >= 0:
        return stop

    # Raise the target's score. Twice the distance to its tie may overshoot.
    label = target["y"]
    direction = 1 if x > 0 else -1
    lower = -target["margin"] / abs(x)
    step = 2 * lower
    if trials:
        # Each pair is [ordinal, correct at the original, correct in the trial].
        lost = {i for i, before, after in trials[-1]["pairs"] if before and not after}
        limits = []
        for row in rows:
            if row["id"] in lost and row["group"] == "protected":
                slope = direction * row["x"][feature] * (1 if row["y"] == label else -1)
                if slope < 0:
                    limits.append(row["margin"] / -slope)
        if not limits or min(limits) <= lower:
            return stop
        step = (lower + min(limits)) / 2

    # A try always supplies an absolute value against the original head.
    value = weight[feature][label] + direction * step
    return json.dumps({"op": "try", "edits": [[feature, label, value]]}, allow_nan=False)


def run(out, *, watch=False):
    """Keep the task, both streams, operator records and report in a fresh folder."""
    def callback(observation):
        if watch:
            sleep(2)  # Slow this tiny example so the viewer can follow each turn.
        return choose(observation)

    with TemporaryDirectory() as staging:
        task = Path(staging) / "public.json"
        host.sample(task)
        # editor.run copies the original into out/task.json before the first call.
        return editor.run(task, out, callback, source="scripted", watch=watch)


def main(args=None):
    parser = ArgumentParser(prog="weightloom example", description=__doc__, allow_abbrev=False)
    parser.add_argument("out", type=Path, help="new private directory for the task and report")
    parser.add_argument("--watch", action="store_true", help="watch both streams on loopback until Ctrl-C")
    options = parser.parse_args(args)
    try:
        result = run(options.out, watch=options.watch)
    except FileExistsError:
        print("Choose a new output directory. Existing files are kept.", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt):
        print("Example stopped. Withhold any incomplete output.", file=sys.stderr)
        return 2

    summary = {name: result[name] for name in (
        "source", "decision", "failure", "calls", "trials", "actor_id", "host_id",
        "actor_head", "host_head", "ledger_sha256",
    )}
    summary.update(model_calls=0, report=str(options.out / "report.html"))
    print(json.dumps(summary, sort_keys=True))
    return int(result["decision"] != "saved")


if __name__ == "__main__":
    sys.exit(main())
