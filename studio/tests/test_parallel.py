"""Synthetic display streams only, with a fresh local server on an ephemeral port."""
from base64 import b64encode
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from wsp_studio import Run, parallel, viewer
from wsp_studio.record import payload


def start(root, run_id):
    return Run(root, task="fixture", model="Mock", actor="Test", kind="scripted", goal="Synthetic",
               run_id=run_id, title='A literal </script> & <span> "marker"')


def get(httpd, path="/", **headers):
    client = HTTPConnection("127.0.0.1", httpd.server_port, timeout=4)
    try:
        client.request("GET", path, headers=headers)
        response = client.getresponse()
        return response.status, response.headers, response.read()
    finally:
        client.close()


class Parallel(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_composed_page_keeps_one_poll_and_hash_only_script_policy(self):
        run = start(self.root, "first")
        run.emit("score", "A literal </style>", note="runs.at(-1)", cost={"Tokens": 2})
        data = payload(self.root, live=True)
        page = parallel.html(data)
        script, = re.findall(b"<script>(.*?)</script>", page, re.DOTALL)
        digest = b64encode(sha256(script).digest())
        self.assertIn(b"script-src 'sha256-" + digest + b"'\"", page)
        self.assertIn(b"default-src 'none'; base-uri 'none'; form-action 'none'; connect-src 'self';", page)
        self.assertEqual(script.count(b"fetch("), 1)
        self.assertIn(b"fetch('/api/runs'", script)
        self.assertIn(b"watch.target()", script)
        self.assertNotIn(b"runs.at(-1)", script)
        raw, = re.findall(b'type="application/json">(.*?)</script>', page, re.DOTALL)
        self.assertNotIn(b"<", raw)
        self.assertEqual(json.loads(raw), data)
        self.assertIsNone(re.search(b"<script[^>]* src=", page))

    def test_preserve_standard_viewer_and_offline_reports(self):
        data = payload(self.root)
        self.assertEqual(parallel.html(data), viewer.html(data))
        self.assertIn(b"connect-src 'none'", parallel.html(data))
        data["live"] = True
        original = viewer.html(data)
        self.assertNotIn(b"watch-board", original)
        self.assertIn(b"watch-board", parallel.html(data))
        self.assertEqual(viewer.html(data), original)

    def test_refuse_unreviewed_assets_and_changed_shell(self):
        read = viewer._asset
        for asset in ("app.js", "style.css", "index.html", "parallel.js", "parallel.css"):
            with self.subTest(asset=asset), patch.object(
                    viewer, "_asset", lambda key: read(key) + ("</style></script>" if key == asset else "")):
                with self.assertRaises(RuntimeError):
                    parallel.server(self.root)
        shell = viewer.html(payload(self.root, live=True))
        with self.assertRaises(RuntimeError):
            parallel._compiler()(shell.replace(b"connect-src 'self'", b"connect-src 'none'"))

    def serve(self):
        server = parallel.server(self.root, 0)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return server

    def test_loopback_transport_same_policy_multiple_jobs(self):
        server = self.serve()
        self.assertEqual(server.server_address[0], "127.0.0.1")
        self.assertEqual(get(server)[2], parallel.html(payload(self.root, live=True)))
        a = start(self.root, "first")
        a.emit("check", "Earlier measurement", cost={"Rows": 7})
        b = start(self.root, "second")
        b.emit("check", "Another measurement")
        self.assertEqual(json.loads(get(server, "/api/runs")[2]), payload(self.root, live=True))
        b.finish()
        a.emit("score", "The older job is still active", cost={"Rows": 3})
        status, headers, page = get(server)
        self.assertEqual(status, 200)
        self.assertEqual(page, parallel.html(payload(self.root, live=True)))
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["Cross-Origin-Resource-Policy"], "same-origin")
        self.assertEqual(headers["Referrer-Policy"], "no-referrer")
        self.assertEqual(int(headers["Content-Length"]), len(page))
        self.assertEqual(get(server, "/first.studio.jsonl")[0], 404)
        self.assertEqual(get(server, Host="localhost")[0], 403)
        self.assertEqual(get(server, Origin="null")[0], 403)
        self.assertEqual(get(server, **{"Sec-Fetch-Site": "cross-site"})[0], 403)
        a.finish(failed=True)
        self.assertEqual(json.loads(get(server, "/api/runs")[2]), payload(self.root, live=True))

    def test_bad_stream_is_never_rendered(self):
        server = self.serve()
        with (self.root / "invalid.studio.jsonl").open("xb") as f:
            f.write(b"private-invalid-row\n")
        for path in ("/", "/api/runs"):
            status, _, body = get(server, path)
            self.assertEqual(status, 409)
            self.assertNotIn(b"private-invalid-row", body)

    def test_command_line(self):
        with patch.object(parallel, "server") as serve, patch.object(parallel.sys, "stderr"):
            instance = serve.return_value.__enter__.return_value
            instance.serve_forever.side_effect = KeyboardInterrupt
            self.assertEqual(parallel.main(["--root", str(self.root), "--port", "0"]), 0)
            serve.assert_called_once_with(self.root, 0)
            instance.serve_forever.assert_called_once_with()
