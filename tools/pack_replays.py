"""Package only the built-in synthetic replays. Run from the release source root."""

from __future__ import annotations

import argparse
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from wsp_studio import host, viewer, watch_example, workflows
from wsp_studio.record import payload
from wsp_studio.version import VERSION

_FIRST = "01-First-edit.html"
_FOUR = "02-Weight-examples.html"
_STEPS = {"editor": 10, "host": 25, "merge": 7, "compress": 6, "circuit": 7, "unlearn": 7}


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("Unexpected replay fixture. Review the synthetic examples before packaging.")


def _reports(root: Path) -> tuple[dict, dict]:
    # No option to package the caller's own reports. The viewer exports every
    # stream in a display directory, so always create both directories afresh.
    first = root / "first"
    result = watch_example.run(first)
    verified = host.check(first / "task.json", first / "operator", first / "display")
    _require(verified == result["verified"] and verified["status"] == "verified")
    _require(verified["decision"] == "saved" and verified["replay_rows"] == 16)
    _require((result["source"], result["calls"], result["trials"]) == ("scripted", 3, 2))
    gallery = root / "gallery"
    demos = workflows.demo(gallery, "all")
    viewer.export(gallery, root / _FOUR)

    reports, streams = {}, {}
    for name, display, export, expected in (
        (_FIRST, first / "display", first / "report.html", {"editor", "host"}),
        (_FOUR, gallery, root / _FOUR, {"merge", "compress", "circuit", "unlearn"}),
    ):
        data = payload(display)
        _require(data["live"] is False and len(data["runs"]) == len(expected))
        _require({run["task"] for run in data["runs"]} == expected)
        for run in data["runs"]:
            task = run["task"]
            _require(run["status"] == "completed" and run["actor"].startswith("Scripted"))
            _require(len(run["events"]) == _STEPS[task])
            streams[task] = run
        page = export.read_bytes()
        _require(page == viewer.html(data) and b"connect-src 'none'" in page)
        reports[name] = page
    for task, role in (("editor", "actor"), ("host", "host")):
        _require(streams[task]["id"] == result[role + "_id"])
        _require(streams[task]["head"] == result[role + "_head"])
    for demo in demos:
        stream = streams[demo["task"]]
        _require((stream["id"], stream["head"]) == (demo["id"], demo["head"]))

    trials = [e for e in streams["editor"]["events"] if e["action"] == "score"]
    _require([e["step"] for e in trials] == [4, 7])
    _require([e["metrics"]["Protected losses"] for e in trials] == [1, 0])
    _require([e["metrics"]["Target gains"] for e in trials] == [1, 1])
    expected = [(False, True, True), (True, False, True), (False, True, False), (True, True, True)]
    for i, (before, first_hit, second_hit) in enumerate(expected, 1):
        pairs = [next(p for p in e["pairs"] if p["id"] == f"row-{i:03d}") for e in trials]
        _require(all(p["before"] == before for p in pairs))
        _require([p["after"] for p in pairs] == [first_hit, second_hit])
        _require(all(p["group"] == ("target" if i == 1 else "protected") for p in pairs))
    return reports, streams


_CSS = """
:root{color-scheme:light;font:15px/1.5 Geist,Inter,-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;
  color:#101010;background:#fff;-webkit-font-smoothing:antialiased;--rule:#ddd}
*{box-sizing:border-box}
body{width:min(1140px,92%);margin:auto}
header,nav,a,.row{display:flex;align-items:center}
header{justify-content:space-between;gap:8px;padding:19px 0;border-bottom:1px solid var(--rule)}
header strong{font-weight:550;letter-spacing:-.03em;font-size:19px}
header span,footer{font-size:13px;color:#5c5c5c}
h1,h2,p{margin:0}
h1,h2{font-weight:500;letter-spacing:-.025em;line-height:1.05;text-wrap:balance}
h1{font-size:clamp(40px,5vw,70px);margin-bottom:20px}
h2{font-size:28px;margin-bottom:20px}
p{color:#525252;text-wrap:pretty}
.hero{display:grid;grid-template-columns:1fr 1fr;gap:7%;align-items:center;padding:64px 0 72px}
.hero section p{font-size:17px;max-width:43ch}
nav{gap:9px;flex-wrap:wrap;margin-top:26px}
a{color:inherit;gap:12px;text-decoration:none}
nav a{padding:12px 20px;background:#101010;color:white;border-radius:32px;font-weight:500}
nav a+a{background:white;color:#111;border:1px solid #d5d5d5}
nav a:hover{background:#353535;color:white}
a:focus-visible{outline:2px solid currentColor;outline-offset:4px}
nav a:focus-visible{outline-color:#111}
article{border:1px solid var(--rule);border-radius:20px;box-shadow:0 10px 38px -20px #0002;overflow:hidden}
table{width:100%;border-collapse:collapse;font-size:14px}
td,th{font-weight:440;text-align:center;border-bottom:1px solid #e7e7e7;padding:13px 8px}
th:first-child{text-align:left;padding-left:22px}
thead th{background:#f7f7f7;color:#555;font-size:13px}
.lost,.fixed{display:inline-block;padding:4px 11px;border-radius:30px;border:1px dashed}
.fixed{color:white;background:#111;border:none}
article p{padding:15px 22px;font-size:13px}
.row{padding:17px 12px 17px 0;border-top:1px solid var(--rule)}
.row:hover{background:#f7f7f7}
.row strong{font-size:18px;letter-spacing:-.02em;font-weight:500;flex:0 0 30%}
.row span{color:#505050}
.row b{font-weight:430;margin-left:auto;font-size:20px}
footer{border-top:1px solid var(--rule);padding:22px 0 40px}
@media(max-width:825px){
  .hero{grid-template-columns:1fr;padding:40px 0;gap:30px}
  .hero section p{font-size:16px}nav{margin-top:20px}
  .row{display:grid;grid-template-columns:1fr auto;gap:3px 8px}
  .row span{grid-column:1}.row b{grid-row:1/3;grid-column:2}
}
@media(max-width:450px){
  header strong{font-size:16px}header span{font-size:12px}
  nav a{font-size:13px;padding:10px 13px}table{font-size:12px}
  td,th{padding:10px 4px}thead th{font-size:12px}th:first-child{padding-left:10px}
  .lost,.fixed{padding:3px 6px}
}
"""

def _start(streams: dict) -> bytes:
    def link(task, step, event):
        run = streams[task]
        _require(run["events"][step - 1]["title"] == event)
        file = _FIRST if task in ("editor", "host") else _FOUR
        return f"{file}#run={run['id']}&amp;step={step}"

    examples = [
        ("host", 9, "Try sparse replacements", "Weight replacement",
         "Inspect the proposed weight and follow the host as it restores the original."),
        ("merge", 4, "Add both task vectors", "Merging",
         "See why two useful edits conflict when added together."),
        ("compress", 4, "Four bits", "Quantization",
         "Explore the signed changes after rounding weights to four bits."),
        ("circuit", 2, "Insert clean activations one channel at a time", "Activation patching",
         "Compare hidden channels, then swap two weight columns back."),
        ("unlearn", 5, "Subtract the rows and solve again", "Unlearning",
         "Check a row removal against a fresh fit on the retained examples."),
    ]
    links = "\n".join(
        f'<a class="row" href="{link(task, step, event)}"><strong>{title}</strong>'
        f'<span>{note}</span><b aria-hidden="true">→</b></a>'
        for task, step, event, title, note in examples
    )
    pin = b64encode(sha256(_CSS.encode()).digest()).decode()
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; base-uri 'none'; form-action 'none'; connect-src 'none'; style-src 'sha256-{pin}'">
<title>Offline replays · Open Weight Harness</title><style>{_CSS}</style></head>
<body><header><strong>Open Weight Harness</strong><span>Offline replays</span></header>
<main>
<div class="hero">
<section>
<h1>Which edit would you keep?</h1>
<p>Both trials fix the target. Both get two of three protected answers right. Only one keeps every answer the model got right before.</p>
<nav aria-label="Inspect trial">
<a href="{link('editor', 4, 'Trial 1 misses the gate')}">Replay trial 1 →</a>
<a href="{link('editor', 7, 'Trial 2 qualifies')}">Replay trial 2 →</a>
</nav></section>
<article>
<table aria-label="Each trial compared with the same original classifier">
<thead><tr><th scope="col">Case</th><th scope="col">Original</th><th scope="col">Trial 1</th><th scope="col">Trial 2</th></tr></thead>
<tbody>
<tr><th scope="row">Target 001</th><td>Miss</td><td><span class="fixed">Fixed</span></td><td><span class="fixed">Fixed</span></td></tr>
<tr><th scope="row">Protected 002</th><td>Hit</td><td><span class="lost">Lost</span></td><td>Kept</td></tr>
<tr><th scope="row">Protected 003</th><td>Miss</td><td><span class="fixed">Fixed</span></td><td>Miss</td></tr>
<tr><th scope="row">Protected 004</th><td>Hit</td><td>Kept</td><td>Kept</td></tr>
</tbody></table>
<p>Select <strong>row-002</strong> in the replay to trace the lost answer across both trials.</p>
</article>
</div>
<h2>Explore the weights</h2>
{links}
</main>
<footer>These scripted examples use synthetic data and make no language model calls. Open the reports in a browser with JavaScript enabled.
They work offline. Run the examples locally to verify a saved patch independently.</footer>
</body></html>
""".encode()


def pack(folder: Path) -> Path:
    with TemporaryDirectory() as root:
        files, streams = _reports(Path(root))
        files["Start.html"] = _start(streams)
    files["LICENSE"] = (Path(__file__).resolve().parents[1] / "LICENSE").read_bytes()
    name = f"open-weight-harness-replays-{VERSION}"
    path = folder / f"{name}.zip"
    with ZipFile(path, "x") as archive:
        for member, data in sorted(files.items()):
            entry = ZipInfo(f"{name}/{member}", (2020, 2, 2, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(path) as archive:
        _require(len(archive.infolist()) == len(files))
        for member, data in files.items():
            _require(archive.read(f"{name}/{member}") == data)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Existing output directory")
    archive = pack(parser.parse_args().destination)
    print(f"{sha256(archive.read_bytes()).hexdigest()}  {archive.name}")
