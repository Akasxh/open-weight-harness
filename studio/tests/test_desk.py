"""Exercise the installed Open Weight Harness commands with their public synthetic examples."""

from base64 import b64encode
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from html.parser import HTMLParser
from importlib import resources
from io import StringIO
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wsp_studio import desk
from wsp_studio.desk import check_one, compare_page, from_scores, inspect_scores_page, panel


class _Page(HTMLParser):
    """Inspect the static content available even before the inline script runs."""

    def __init__(self, text):
        super().__init__()
        self.links = []
        self.ids = []
        self.title = []
        self.heading = []
        self.external = []
        self.tag = None
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tag = tag
        for key, value in attrs:
            if key == "id":
                self.ids.append(value)
            if key == "href":
                self.links.append(value)
            if key in ("src", "srcset", "action") or key.startswith("on"):
                self.external.append(key)

    def handle_endtag(self, tag):
        self.tag = None

    def handle_data(self, data):
        if self.tag == "title":
            self.title.append(data)
        if self.tag == "h1":
            self.heading.append(data)


def _call(command, argv, reply=""):
    stdout, stderr = StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr), patch("sys.stdin", StringIO(reply)):
        try:
            code = command([str(v) for v in argv])
        except SystemExit as exc:
            code = exc.code
    return code, stdout.getvalue(), stderr.getvalue()


class DeskCommands(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / "synthetic desk"
        self.example = self.target / "Data/example"

    def test_no_args_show_help_and_do_not_write(self):
        for command, name in ((desk.main, "owh desk"), (panel.main, "owh-panel"),
                              (from_scores.main, "owh-from-scores"),
                              (check_one.main, "owh-check-one")):
            with self.subTest(name=name):
                result = _call(command, [])
                self.assertEqual(result, _call(command, ["--help"]))
                self.assertEqual((result[0], result[2]), (0, ""))
                self.assertIn("usage: " + name, result[1])
        self.assertEqual(_call(desk.main, [self.target, "--unexpected"])[0], 2)
        self.assertFalse(self.target.exists())

    def test_module_creates_once_and_manifest_covers_every_file(self):
        proc = subprocess.run([sys.executable, "-B", "-m", "wsp_studio.desk", str(self.target)],
                              capture_output=True, text=True, timeout=20, check=True)
        self.assertEqual(proc.stderr, "")
        receipt = json.loads(proc.stdout)
        files = desk.contents()
        self.assertEqual(set(files), {
            "Start.html", "Compare-edits.html", "Inspect-scores.html", "Data/FORMAT.md", "SHA256SUMS",
            *("Data/example/" + item for item in ("labels.csv", "before.csv", "left.csv",
                                                  "right.csv", "both.csv", "checked.json")),
        })
        self.assertEqual(receipt, {"start": "Start.html", "files": len(files),
                                   "manifest_sha256": sha256(files["SHA256SUMS"]).hexdigest()})
        expected = {k: sha256(v).hexdigest() for k, v in files.items() if k != "SHA256SUMS"}
        lines = files["SHA256SUMS"].decode("ascii").splitlines()
        self.assertEqual(lines, [f"{expected[k]}  {k}" for k in sorted(expected)])
        self.assertEqual(_call(desk.main, [self.target])[0], 2)
        actual = {p.relative_to(self.target).as_posix(): p.read_bytes()
                  for p in self.target.rglob("*") if p.is_file()}
        self.assertEqual(files, actual)

    def test_pages_are_readable_linked_and_match_the_installed_scripts(self):
        files = desk.contents()
        assets = resources.files("wsp_studio.desk")
        self.assertEqual(files["Start.html"], assets.joinpath("desk.html").read_bytes())
        self.assertEqual(files["Data/FORMAT.md"], assets.joinpath("FORMAT.md").read_bytes())
        for name, renderer in (("Inspect-scores.html", inspect_scores_page),
                               ("Compare-edits.html", compare_page)):
            page = files[name].decode()
            self.assertEqual(page, renderer.render())
            self.assertEqual(page.count(inspect_scores_page._CORE), 1)
            other = "Compare-edits.html" if name == "Inspect-scores.html" else "Inspect-scores.html"
            parsed = _Page(page)
            self.assertCountEqual(parsed.links, ["Start.html", other])
            self.assertNotRegex(page, r"fetch\(|innerHTML|localStorage|indexedDB|sessionStorage|sendBeacon|"
                                      r"XMLHttpRequest|document\.cookie|location\.|history\.|\.runs/")
            self.assertLessEqual(set(re.findall(r"\$\('([\w-]+)'\)", page)), set(parsed.ids))
            self.assertEqual(page.count("<style>"), 1)
            script, = re.findall(r"<script>(.*?)</script>", page, re.S)
            if node := shutil.which("node"):
                subprocess.run([node, "--check"], input=script, text=True, check=True, timeout=10)
        start = files["Start.html"].decode()
        links = _Page(start).links
        self.assertIn("Inspect-scores.html", links)
        self.assertIn("Compare-edits.html", links)
        self.assertIn("--min-gain 2", start)
        self.assertIn("owh-check-one --endpoint strict", start)
        self.assertIn("owh-panel Data/example/checked.json --details", start)
        self.assertIn("owh-from-scores", start)
        self.assertNotIn("<script", start)
        for name, data in files.items():
            if not name.endswith(".html"):
                continue
            text = data.decode("utf-8")
            page = _Page(text)
            self.assertEqual(page.external, [])
            self.assertIn("Open Weight Harness", "".join(page.title))
            self.assertTrue("".join(page.heading).strip())
            self.assertEqual(len(page.ids), len(set(page.ids)))
            self.assertNotRegex(text, r"unsafe-inline|https?://|%%[A-Z]+%%|/\*[A-Z]+\*/")
            for key in ("default-src", "base-uri", "connect-src", "form-action"):
                self.assertIn(key + " 'none'", text)
            for tag, block in re.findall(r"<(style|script)>(.*?)</\1>", text, re.S):
                pin = b64encode(sha256(block.encode()).digest()).decode()
                self.assertIn(f"{tag}-src 'sha256-{pin}'", text)
            for href in page.links:
                path, _, anchor = href.partition("#")
                self.assertIn(path or name, files)
                if anchor:
                    self.assertIn(anchor, _Page(files[path or name].decode()).ids)

    def test_standalone_pages_refuse_to_overwrite_existing_files(self):
        for renderer, name in ((compare_page, "Compare-edits.html"),
                               (inspect_scores_page, "Inspect-scores.html")):
            with self.subTest(name=name):
                path = renderer.write(self.root)
                self.assertEqual(path, self.root / name)
                self.assertEqual(path.read_text(), renderer.render())
                path.write_text("operator copy")
                with self.assertRaises(FileExistsError):
                    renderer.write(self.root)
                self.assertEqual(path.read_text(), "operator copy")

    def test_example_matches_the_converter_the_panel_and_one_label(self):
        self.assertEqual(_call(desk.main, [self.target])[0], 0)
        d = self.example
        out = self.root / "rebuilt.json"
        candidates = [f"edit0{i}={d / name}" for i, name in enumerate(("left.csv", "right.csv", "both.csv"), 1)]
        code, log, err = _call(from_scores.main, [d / "labels.csv", d / "before.csv", *candidates,
                                                 "--job", "job", "--min-gain", "2", "--out", out])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(log)["actions"], 3)
        self.assertEqual(out.read_bytes(), (d / "checked.json").read_bytes())
        code, log, err = _call(panel.main, [out, "--details"])
        self.assertEqual((code, err), (0, ""))
        result = json.loads(log)
        self.assertEqual(result["verdict"], "BLOCKED")
        self.assertEqual(result["details"]["job"]["actions"]["edit03"]["protected_losses"], ["p"])
        code, log, _ = _call(check_one.main, ["--endpoint", "strict", d / "before.csv", d / "both.csv"], "blue\n")
        selected, checked = map(json.loads, log.splitlines())
        self.assertEqual((code, selected["id"], checked["loss"], checked["unresolved"]), (0, "t2", False, 2))

    def test_panel_states_exit_codes_and_private_details(self):
        masks = panel.loads(desk.contents()["Data/example/checked.json"])
        self.assertEqual(_call(panel.main, [self.root / "missing.json"])[0], 2)
        for n, state in enumerate(("BLOCKED", "UNKNOWN", "OPEN")):
            if state == "UNKNOWN":
                masks["jobs"]["job"]["actions"]["unresolved-option"] = "pending"
            if state == "OPEN":
                masks["min_gain"] = 1
            path = self.root / f"input-{n}.json"
            path.write_text(json.dumps(masks), encoding="utf-8")
            for require in (False, True):
                code, log, err = _call(panel.main, [path] + (["--require-open"] if require else []))
                self.assertEqual(err, "")
                self.assertEqual(code, int(require and state != "OPEN"))
                self.assertEqual(json.loads(log)["verdict"], state)
                self.assertNotIn("details", json.loads(log))
                self.assertNotIn("edit03", log)
                self.assertNotIn("unresolved-option", log)


if __name__ == "__main__":
    unittest.main()
