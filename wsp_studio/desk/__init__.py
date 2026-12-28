"""Create an offline Weightloom score desk with two tools and a synthetic example."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib import resources
import json
from pathlib import Path
import sys


def _example() -> dict[str, bytes]:
    """Share the browser example, including its intentionally reordered CSV columns."""
    from . import compare_page, panel

    demo = compare_page._DEMOS[0]
    files = {name + ".csv": demo[name].encode("ascii") for name in ("labels", "before")}
    for name, text in zip(demo["names"], demo["after"], strict=True):
        files[name.lower() + ".csv"] = text.encode("ascii")
    # Record the expected strict hits independently. Tests reproduce them from the CSVs.
    expected = {
        "schema": "owh-panel-1", "min_gain": 2, "independent": True, "sign_test": False,
        "rivals": {"hold": {"hits": [], "margin": 1}},
        "jobs": {"job": {"target": {"t1": 0, "t2": 0}, "protected": {"p": 1},
                         "actions": {"edit01": {"t1": 1, "t2": 0, "p": 1},
                                     "edit02": {"t1": 0, "t2": 1, "p": 1},
                                     "edit03": {"t1": 1, "t2": 1, "p": 0}}}},
    }
    if panel.audit(expected)["verdict"] != "BLOCKED":
        raise ValueError("Invalid synthetic split example")
    files["checked.json"] = (json.dumps(expected, separators=(",", ":"), sort_keys=True)
                             + "\n").encode("ascii")
    return {"Data/example/" + key: data for key, data in files.items()}


def contents() -> dict[str, bytes]:
    """Return the same static resources from a checkout or an installed wheel."""
    from . import compare_page, inspect_scores_page

    assets = resources.files(__package__)
    files = {
        "Start.html": assets.joinpath("desk.html").read_bytes(),
        "Compare-edits.html": compare_page.render().encode("utf-8"),
        "Inspect-scores.html": inspect_scores_page.render().encode("utf-8"),
        "Data/FORMAT.md": assets.joinpath("FORMAT.md").read_bytes(),
        **_example(),
    }
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode("ascii")
    return files


def write(directory: Path) -> dict:
    """Create a new local directory. Never merge a desk with an existing directory."""
    files = contents()
    directory.mkdir(mode=0o700)
    for name, data in sorted(files.items()):
        path = directory / name
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return {"start": "Start.html", "files": len(files),
            "manifest_sha256": sha256(files["SHA256SUMS"]).hexdigest()}


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(
        prog="weightloom desk", description=__doc__, allow_abbrev=False,
        epilog="Open Start.html locally. Run weightloom-panel, weightloom-from-scores "
               "or weightloom-check-one in your installed environment for terminal checks.")
    cli.add_argument("directory", metavar="NEW_DIRECTORY", type=Path,
                     help="a new folder in an existing trusted directory")
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        cli.print_help()
        return 0
    args = cli.parse_args(argv)
    try:
        result = write(args.directory)
    except FileExistsError:
        print("Choose a new directory. Existing files are never replaced.", file=sys.stderr)
        return 2
    except (OSError, ValueError):
        print("Could not create the desk. Check the installation and output permissions.", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0
