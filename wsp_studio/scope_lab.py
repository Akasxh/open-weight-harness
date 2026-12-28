"""Resolve one record withdrawal or check a local classifier refit."""
import argparse
from pathlib import Path
import sys

from . import scope, scope_case, scope_desk
from .record import canonical
from .removal import _write


def _access(p):
    p.add_argument("--grant",type=Path,help="operator-issued file for this case")
    p.add_argument("--expected",help="independently held SHA-256 of that grant")


def _print(summary):
    print(canonical({k:v for k,v in summary.items() if k!="rows"}).decode())


def main(argv=None):
    parser = argparse.ArgumentParser(prog="weightloom scope",description=__doc__,allow_abbrev=False)
    sub = parser.add_subparsers(required=True,dest="op")
    for op in ("sample","preview","authorize","run","check"):
        cmd = sub.add_parser(op,allow_abbrev=False)
        cmd.add_argument("case",type=Path,help="one local case JSON")
        if op == "authorize":
            cmd.add_argument("permission",type=Path,help="a new, private grant file")
            cmd.add_argument("--case-sha256",required=True,help="reviewed case digest")
            cmd.add_argument("--selection",required=True,help="operator-selected, sorted IDs or ? or -")
        if op in ("preview","run"):
            cmd.add_argument("--layout",choices=scope.LAYOUTS,default="joined")
        if op in ("run","check"):
            cmd.add_argument("out",type=Path,help="private session folder")
            _access(cmd)
        if op == "check":
            cmd.add_argument("--receipt",required=True,help="trusted receipt digest from run")
        if op=="run":
            mode = cmd.add_mutually_exclusive_group(required=True)
            mode.add_argument("--choice",help="one proposal. Without a separate grant this never fits")
            mode.add_argument("--llama-bin",type=Path,help="trusted Qwen3-compatible llama.cpp bin folder")
            cmd.add_argument("--gguf",type=Path,help="trusted local Qwen3 GGUF")
            cmd.add_argument("--watch",action="store_true",help="open the local live observer")
    args = parser.parse_args(argv)
    try:
        if args.op=="sample":
            print(scope_case.sample(args.case))
        elif args.op=="preview":
            source = scope_case.load(args.case)
            print(source.packet(args.layout))
            print("\nCase SHA-256",source.digest)
        elif args.op=="authorize":
            print(scope_case.authorize(args.case,args.permission,expected=args.case_sha256,
                                       selection=args.selection))
        elif args.op=="check":
            checked = scope_desk.check(args.case,args.out,receipt=args.receipt,
                                       grant=args.grant,expected=args.expected)
            _print(checked)
            return int(checked["decision"] in ("failed","blocked"))
        else:
            from .editor import _watch
            local = args.llama_bin is not None
            if local != (args.gguf is not None):
                parser.error("use --gguf together with --llama-bin")
            if local:
                from .scope_actor import ScopeActor
            channel = "Local Qwen3" if local else "Operator"
            with scope_desk.ScopeDesk(args.case,args.out,grant=args.grant,expected=args.expected,
                                     layout=args.layout,actor=channel) as desk:
                shown = desk.read()
                with _watch(args.out/"display",args.watch):
                    if local:
                        # Commit intent before launching either native process. No fallback or retry.
                        _write(args.out/"native-start.json",
                               canonical(dict(case=shown["packet_sha256"],attempts=1))+b"\n")
                        with ScopeActor(args.llama_bin,args.gguf) as actor:
                            try:
                                choice,usage = actor.decide(shown["packet"])
                            finally:
                                _write(args.out/"native-usage.json",
                                       canonical(dict(identity=actor.identity,usage=actor.usage))+b"\n")
                    else:
                        choice,usage = args.choice,None
                    result = desk.submit(shown["parent"],choice,usage=usage)
            _print(result)
            return int(result["decision"] in ("failed","blocked"))
        return 0
    except (Exception,KeyboardInterrupt):
        print("Scope operation failed. Withhold artifacts. Inspect inputs and any local reservation before proceeding.",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
