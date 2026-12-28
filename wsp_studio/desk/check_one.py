"""Find one possible lost hit in two unlabeled Open Weight Harness score tables, offline."""

import argparse
import json
import sys


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse otherwise echoes unexpected arguments, including private paths.
        self.print_usage(sys.stderr)
        self.exit(2, "Specify an endpoint and exactly two score files. Use --help for details.\n")


def _emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def _load(read, before, after):
    classes, prior = read(before, "before")
    later, post = read(after, "after")
    if prior.keys() != post.keys() or set(classes) != set(later):
        raise ValueError("mismatched score tables")
    ids = list(prior)
    order = [later.index(name) for name in classes]
    return classes, ids, list(prior.values()), [[post[k][j] for j in order] for k in ids]


def _nominate(impact, before, after, endpoint):
    # Only the old winner could have been correct. Test this possibility without
    # treating a hypothetical label as evidence of actual correctness.
    possible = [row.index(max(row)) for row in before]
    indices = list(range(len(before)))
    diff = impact.compare(before, after, possible, indices, after_ids=indices)
    eligible = diff["losses" if endpoint == "strict" else "changed"]
    # No set sorting or hidden second check. Ties follow the before CSV order.
    selected = max(eligible, key=diff["before"]["margins"].__getitem__, default=None)
    return eligible, selected


def _facts(impact, row, classes, gold, endpoint):
    facts = impact.facts([row], [gold])
    winner = facts["winners"][0]
    hit = facts["hits"][0] if endpoint == "strict" else winner == gold
    return dict(winner=classes[winner], tie=facts["ties"][0], hit=hit,
                margin=facts["margins"][0])


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="owh-check-one", allow_abbrev=False,
        description="Choose one possible lost hit by largest before gap. "
                    "Supply one independent class name on stdin or press Enter to skip.",
        epilog="Use CSVs with id and one score column per class. Use pseudonymous IDs "
               "in a private terminal. This ranks by the original score gap. "
               "Exit 0 means no loss on the single checked row or no eligible rows. "
               "Other rows may still have losses. Exit 1 confirms a loss, 2 means input "
               "error and 3 means skipped. Check the unresolved count before deciding.")
    parser.add_argument("--endpoint", required=True, choices=("strict", "winner"),
                        help="strict requires a unique top score. winner breaks ties "
                             "in before-column order for both tables.")
    parser.add_argument("before", help="original score CSV, with pseudonymous IDs")
    parser.add_argument("after", help="new score CSV for the same IDs and classes")
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    try:
        from wsp_studio import impact
        from wsp_studio.score_tables import _read
    except ImportError:
        print("Install Open Weight Harness in this Python environment.",
              file=sys.stderr)
        return 2

    try:
        classes, ids, before, after = _load(_read, args.before, args.after)
        eligible, i = _nominate(impact, before, after, args.endpoint)
        scope = dict(endpoint=args.endpoint, rows=len(ids), eligible=len(eligible))
        if i is None:
            _emit(state="none_possible", **scope, unresolved=0)
            return 0
        _emit(state="selected", **scope, id=ids[i])
        print("Enter this ID's independent class name, or press Enter to skip.",
              file=sys.stderr, flush=True)
        # Open Weight Harness names are at most 96 characters. Read only the first answer.
        try:
            label = sys.stdin.readline(99).removesuffix("\n").removesuffix("\r")
        except KeyboardInterrupt:
            label = ""
        if not label:
            _emit(state="skipped", **scope, unresolved=len(eligible))
            return 3
        if label not in classes:
            print("Unknown class. Supply one exact class name from the header.", file=sys.stderr)
            return 2
        gold = classes.index(label)
        old = _facts(impact, before[i], classes, gold, args.endpoint)
        new = _facts(impact, after[i], classes, gold, args.endpoint)
        loss = old["hit"] and not new["hit"]
        _emit(state="checked", **scope, id=ids[i], loss=loss, before=old, after=new,
              unresolved=len(eligible) - 1)
        return int(loss)
    except (OSError, ValueError, OverflowError):
        print("Cannot check inputs. Use readable Open Weight Harness score CSVs with matching IDs "
              "and classes, finite scores and representable margins.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
