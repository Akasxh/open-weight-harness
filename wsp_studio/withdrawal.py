"""Show the observed behavior of an output patch alongside its numerical checks."""

import argparse
from pathlib import Path
import sys

from . import memory
from .record import canonical

_EXIT_HELP = ("Exit 0 means a completed sample or a numerical pass, even if unrelated predictions "
              "changed. Exit 1 means a withheld patch. Exit 2 means invalid input or a failed "
              "operation. These checks establish neither erasure nor general preservation.")


def _summary(out, checked):
    # Both memory.run and memory.check already validated the matching patch.
    # Pin this second read too, including when the directory is being replaced.
    saved = memory._read(Path(out) / "receipt.json", checked["receipt_sha256"], limit=4*1024*1024)
    roles, scores = saved["roles"], saved["scores"]
    changed, exact = scores["changed"]["removed"], scores["exact"]["removed"]
    if (type(roles) is not list or not 5 <= len(roles) <= 128
            or any(type(r) is not str for r in roles) or set(roles) != set(memory._ROLES)
            or type(changed) is not list or type(exact) is not list
            or len(changed) != len(roles) or len(exact) != len(roles)
            or any(type(x) is not bool for x in changed)
            or any((x is not None if r == "control" else type(x) is not bool)
                   for x, r in zip(exact, roles))):
        raise ValueError("expected one result for each assigned row")

    controls = [x for x, r in zip(changed, roles) if r == "control"]
    retained = [x for x, r in zip(exact, roles) if r in ("early", "late")]
    result = dict(checked)
    result.update(numerical_replay_verified=result.pop("verified"), rows_inspected=len(roles),
                  controls_inspected=len(controls), controls_changed_vs_parent=sum(controls),
                  control_predictions_unchanged=not any(controls),
                  retained_inspected=len(retained), retained_correct=sum(retained))
    return result


def status(out, receipt_sha256, *, root=None):
    """Check the pinned private files and optionally their Open Weight Harness display, without inference.

    Use the receipt digest kept at run time. Numerical replay is the recorded
    verification gate. Controls count changed greedy next tokens against the
    original model. Retained successes require a strict full-vocabulary win
    after withdrawal on early and late training rows. Controls have no gold
    labels, so a changed prediction alone says nothing about its quality.
    """
    return _summary(out, memory.check(out, receipt_sha256, root=root))


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # An accidental positional prompt must stay out of terminal diagnostics.
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: check the arguments with --help.\n")


def _arguments(argv):
    parser = _Parser(prog="owh memory",
                     description="Withdraw examples from a new supervised output patch.",
                     epilog=_EXIT_HELP)
    commands = parser.add_subparsers(required=True, dest="command")
    sample = commands.add_parser("sample", help="Create a JSON assignment file")
    sample.add_argument("file", type=Path)
    run = commands.add_parser("run", help="Fit, withdraw, refit and replay on a fresh model")
    run.add_argument("file", type=Path)
    run.add_argument("--root", type=Path, required=True, help="Separate Open Weight Harness display directory")
    run.add_argument("--run-id")
    run.add_argument("--report", type=Path)
    check = commands.add_parser("check", help="Check pinned files and report control changes offline")
    check.add_argument("--root", type=Path, help="Also check the display stream")
    predict = commands.add_parser("predict", help="Compare one prompt after a numerical pass")
    predict.add_argument("--stdin", action="store_true", required=True, help="Read one prompt from stdin")
    for cmd in (run, predict):
        cmd.add_argument("--model-dir", type=Path, required=True, help="Local GPT-NeoX or Qwen2 safetensors")
    for cmd in (run, check, predict):
        cmd.add_argument("--out", type=Path, required=True, help="Private artifact directory")
    for cmd in (check, predict):
        cmd.add_argument("--receipt-sha256", required=True, help="Trusted digest returned by run")
    return parser.parse_args(argv)


def main(argv=None):
    args = _arguments(argv)
    try:
        if args.command == "sample":
            result = {"sha256": memory._save(args.file, memory.sample())}
        elif args.command == "run":
            checked = memory.run(memory._read(args.file), model_dir=args.model_dir, out=args.out,
                                 root=args.root, run_id=args.run_id, report=args.report)
            result = _summary(args.out, checked)
        else:
            result = status(args.out, args.receipt_sha256, root=getattr(args, "root", None))
            if args.command == "predict" and result["numerical_replay_verified"]:
                print("Warning. The patch changed the top prediction on "
                      f"{result['controls_changed_vs_parent']}/{result['controls_inspected']} "
                      "unrelated controls compared with the original model. "
                      "Numerical replay cannot guarantee preservation.", file=sys.stderr)
                result.update(memory.predict(sys.stdin.read(514).removesuffix("\n"),
                                             model_dir=args.model_dir, out=args.out,
                                             receipt_sha256=args.receipt_sha256))
        print(canonical(result).decode())
        if result.get("numerical_replay_verified") is False:
            print("Patch withheld. Numerical replay failed.", file=sys.stderr)
            return 1
        return 0
    except ImportError:
        print("Install Open Weight Harness with the transformers extra for decoder execution.", file=sys.stderr)
    except (ValueError, TypeError, RuntimeError, OSError, KeyError, IndexError, ArithmeticError, RecursionError):
        print("Memory operation failed. Check the assignment, local paths, model and receipt. "
              "Use a fresh private directory for each run.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
