"""The study lifecycle for operators and line-oriented JSON actors."""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError
from pathlib import Path
import sys

from .record import canonical, parse
from .study import Study, _LineActor, _MIB, _read


def _parser():
    p = argparse.ArgumentParser(prog="owh study", allow_abbrev=False,
        description="Freeze a task, take decisions, check controls and replay the result.")
    cmds = p.add_subparsers(dest="cmd", required=True)
    listing = cmds.add_parser("list", help="List decision rules and example commands.")
    listing.add_argument("--json", action="store_true")
    sample = cmds.add_parser("sample", help="Write editable inputs to stdout.")
    sample.add_argument("name", choices=[s["template"] for s in Study.templates()])
    plan = cmds.add_parser("plan", help="Freeze a new plan without running a model.")
    plan.add_argument("source", help="Template name or JSON file")
    plan.add_argument("directory")
    plan.add_argument("--transport", choices=("stdio", "mcp"),
                      help="For --actor, choose stdio (default) or the study MCP profile")
    run = cmds.add_parser("run", help="Run a new study or a previously frozen plan.")
    run.add_argument("source", help="Template, input JSON file, or directory of a frozen plan")
    run.add_argument("directory", nargs="?", help="Fresh directory for a new study")
    run.add_argument("--expected-plan", help="Required when running a frozen plan")
    for cmd in (plan, run):
        cmd.add_argument("--actor", help="Operator label for an external actor, set at planning time")
        cmd.add_argument("--timeout", type=int, help="Seconds per actor decision (default 120, maximum 3600)")
    run.add_argument("--stdio", action="store_true",
                     help="Send each packet to stdout and receive one JSON action per line. "
                          "The final operator receipt goes to stderr.")
    run.add_argument("--watch", action="store_true", help="Open the report, or follow a stdio actor live until Ctrl-C")
    status = cmds.add_parser("status", help="Read reservations without executing the study.")
    status.add_argument("directory")
    check = cmds.add_parser("check", help="Verify files and recompute using recorded actor actions.")
    check.add_argument("directory")
    pin = check.add_mutually_exclusive_group(required=True)
    pin.add_argument("--expected", help="Original receipt_sha256, kept separately")
    pin.add_argument("--receipt", help="Separate JSON output saved from the run")
    for cmd in (run, check):
        cmd.add_argument("--model-dir", help="Local snapshot, only for studies requiring weights")
    compare = cmds.add_parser("compare", help="Replay matched pairs vs totals repair decisions.")
    compare.add_argument("left")
    compare.add_argument("right")
    compare.add_argument("--left-pin", required=True)
    compare.add_argument("--right-pin", required=True)
    return p


def _source(value):
    if value in {row["template"] for row in Study.templates()}:
        return value
    return parse(_read(Path(value), 4 * _MIB))


def _execute(args, parser):
    if args.cmd == "list":
        if args.json:
            return Study.templates()
        for row in Study.templates():
            print("{template:<9} {title}  ({subject})\n          {decision}\n          {check}".format(**row))
        print("\nowh study run repair first-run\nowh study sample repair > task.json")
    elif args.cmd == "sample":
        return Study.sample(args.name)
    elif args.cmd == "plan":
        if args.transport and args.actor is None:
            parser.error("--transport requires --actor")
        if args.timeout is not None and (args.actor is None or not 1 <= args.timeout <= 3600):
            parser.error("use --timeout 1..3600 with --actor")
        job = Study.create(_source(args.source), args.directory, actor_id=args.actor,
                           stdio_timeout=(args.timeout or 120) if args.actor else None, transport=args.transport)
        plan = job.plan()
        return dict(plan_sha256=job.plan_sha256, method=plan["method"],
                    limits=plan["limits"], actor=plan["actor"], runtime=plan["runtime"])
    elif args.cmd == "run":
        if args.timeout is not None and (not args.stdio or not 1 <= args.timeout <= 3600):
            parser.error("use --timeout 1..3600 with --stdio")
        if args.directory is None:
            if not args.expected_plan or args.actor is not None:
                parser.error("use run DIR --expected-plan SHA, or run TEMPLATE DIR for a new study")
            job = Study.open(args.source, expected_plan=args.expected_plan)
        else:
            if args.expected_plan or (args.actor is not None) != args.stdio:
                parser.error("a new external run requires both --actor ID and --stdio")
            job = Study.create(_source(args.source), args.directory, actor_id=args.actor,
                               stdio_timeout=(args.timeout or 120) if args.stdio else None)
        actor = None
        if args.stdio:
            profile = job.plan()["actor"]
            timeout = profile.get("timeout_seconds")
            if profile.get("transport") != "stdio" or args.timeout not in (None, timeout):
                parser.error("actor transport or timeout differs from the plan")
            actor = _LineActor(timeout)
        if args.watch and args.stdio:
            from .editor import _watch
            with _watch(job.root / "display", True) as viewer:
                result = job.run(actor=actor, model_dir=args.model_dir)
                print(canonical(result).decode(), file=sys.stderr, flush=True)
                print("Run complete. Close the live viewer with Ctrl-C.", file=sys.stderr, flush=True)
                try:
                    viewer.join()
                except KeyboardInterrupt:
                    pass
            return
        result = job.run(actor=actor, model_dir=args.model_dir)
        if args.watch:
            import webbrowser
            try:
                webbrowser.open((job.root / "report.html").resolve().as_uri(), new=2)
            except (webbrowser.Error, OSError):
                print("Open report.html in the run directory.", file=sys.stderr)
        return result
    elif args.cmd == "status":
        return Study.status(args.directory)
    elif args.cmd == "check":
        expected, saved = args.expected, None
        if args.receipt is not None:
            saved = parse(_read(Path(args.receipt), 65536))
            if type(saved) is not dict or type(saved.get("receipt_sha256")) is not str:
                parser.error("use the original run output, kept outside the study directory")
            expected = saved["receipt_sha256"]
        checked = Study.check(args.directory, expected=expected, model_dir=args.model_dir)
        if saved is not None:
            original = {k: v for k, v in checked.items() if k != "verified" and not k.startswith("replay_")}
            if canonical(original) != canonical(saved):
                raise ValueError("saved run summary differs from the check")
        return checked
    elif args.cmd == "compare":
        return Study.compare(args.left, args.right, left_pin=args.left_pin, right_pin=args.right_pin)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args((sys.argv[1:] if argv is None else argv) or ["list"])
    try:
        result = _execute(args, parser)
        if result is not None:
            dest = sys.stderr if getattr(args, "stdio", False) else sys.stdout
            print(canonical(result).decode(), file=dest, flush=True)
        return 0
    except (PackageNotFoundError, ImportError):
        message = "Missing dependency. Install the sdk extra for Pythia or transformers for local heads."
    except FileExistsError:
        message = "Use a fresh directory. For a frozen plan use run DIR --expected-plan SHA."
    except (TimeoutError, EOFError):
        message = "Actor stopped or timed out. The turn remains charged."
    except KeyboardInterrupt:
        message = "Interrupted. Retain the journal."
    except Exception as exc:
        # Operators get validation guidance. Never echo raw actor frames or backend exceptions.
        if getattr(args, "stdio", False):
            message = "Check the plan, checkpoint and JSON action. Inspect study status DIR."
        elif isinstance(exc, ValueError) and str(exc) and str(exc).isprintable():
            message = str(exc)[:300]
        else:
            message = "Check the inputs, local files and receipt. Inspect study status DIR."
    print("Study stopped. " + message, file=sys.stderr)
    return 2
