"""One read-only dashboard for explicitly published operator streams."""
from __future__ import annotations
from base64 import b64encode
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
import sys

from .record import canonical, payload


def _asset(name):
    return files("wsp_studio").joinpath("web", name).read_text(encoding="utf8")


def html(data):
    shell, css, js = _asset("index.html"), _asset("style.css"), _asset("app.js")
    marker = "<script>/*STUDIO_JS*/</script>"
    style = "<style>/*STUDIO_CSS*/</style>"
    if (any(shell.count(s) != 1 for s in (marker, style, "__STUDIO_DATA__", "</head>"))
            or "</script" in js.lower() or "</style" in css.lower()):
        raise RuntimeError("invalid web asset")
    digest = b64encode(sha256(js.encode()).digest()).decode()
    connect = "'self'" if data["live"] else "'none'"
    csp = ("default-src 'none'; base-uri 'none'; form-action 'none'; "
           f"connect-src {connect}; img-src data:; style-src 'unsafe-inline'; "
           f"script-src 'sha256-{digest}'")
    meta = f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
    safe = canonical(data).decode().replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return (shell.replace("<head>", "<head>\n" + meta, 1)
            .replace(style, "<style>" + css + "</style>")
            .replace(marker, "<script>" + js + "</script>")
            .replace("__STUDIO_DATA__", safe)).encode("utf8")


def export(root, file):
    """Produce a single self-contained file. Its data are visible to every recipient."""
    data = payload(root)
    if not data["runs"]:
        raise ValueError("nothing to export")
    page = html(data)
    with Path(file).open("xb") as f:
        f.write(page)
    return {"file":str(file),"runs":len(data["runs"]),"sha256":sha256(page).hexdigest()}


def server(root, port=8743):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("run directory required")
    if type(port) is not int or port not in range(65536):
        raise ValueError("invalid port")

    class Handler(BaseHTTPRequestHandler):
        server_version = "OpenWeightHarness"
        sys_version = ""

        def _send(self, status, content, typ="text/plain"):
            self.send_response(status)
            self.send_header("Content-Type", typ+"; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            host = "127.0.0.1:" + str(self.server.server_port)
            if (self.headers.get_all("Host") != [host] or
                    self.headers.get("Origin") not in (None, "http://"+host) or
                    self.headers.get("Sec-Fetch-Site") not in (None, "none", "same-origin")):
                return self._send(403, b"Local requests only")
            if self.path == "/favicon.ico":
                return self._send(204, b"")
            if self.path not in ("/", "/api/runs"):
                return self._send(404, b"Not found")
            try:
                data = payload(root, live=True)
                if self.path == "/api/runs":
                    content, typ = canonical(data), "application/json"
                else:
                    content, typ = html(data), "text/html"
            except (ValueError, OSError, TypeError, OverflowError, RecursionError):
                return self._send(409, b"Cannot verify the event stream. Inspect the local files.")
            self._send(200, content, typ)

        def log_message(self, *args):
            pass  # paths and headers may be sensitive

    return ThreadingHTTPServer(("127.0.0.1",port), Handler)


def serve(root, port=8743):
    with server(root, port) as httpd:
        print(f"http://127.0.0.1:{httpd.server_port}/  (Ctrl-C to stop)", file=sys.stderr, flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
