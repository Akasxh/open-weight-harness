"""Inspect a development column or try one adjacent swap."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import sys

from . import Column, Session


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("weights", "trace", "compare"))
    parser.add_argument("layer", type=int)
    parser.add_argument("column", type=int)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--limit", type=int, required=True, help="fixed ledger cap in examples")
    args = parser.parse_args(argv)
    if (args.action == "weights") != (args.prompt is None):
        parser.error("supply one prompt for trace or compare, none for weights")
    try:
        c = Column(args.layer, args.column)
        with Session(args.ledger, args.limit) as session:
            try:
                if args.action == "weights":
                    result = session.weights(c).tolist()
                else:
                    result = getattr(session, args.action)(c, args.prompt)
            except Exception as error:
                print(json.dumps(dict(error=str(error), state=session.state())), file=sys.stderr)
                return 1
            print(json.dumps(dict(column=asdict(c), result=result, state=session.state()),
                             allow_nan=False))
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
