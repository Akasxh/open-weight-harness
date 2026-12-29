"""Live multi-run view over Open Weight Harness's existing read-only loopback server."""
from __future__ import annotations

from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import sys

from . import viewer


# This opt-in dashboard shares the original private JS closure and its single
# polling loop. Bind the three reviewed assets before composing the response.
_BASE = {
    "index.html": "326e00bc13278f7755e2a3686c255e482d6e511402a055c9e8db7f7cfe24e5bd",
    "app.js": "046c11455abe7437bece6de238998e7b282be196840470650508fbdffd57869f",
    "style.css": "77926d46dc69d2fbb4e95b9a40814919170339e6b783658215d7b50d4b8e1060",
}


def _policy(script):
    return b"script-src 'sha256-" + b64encode(sha256(script).digest()) + b"'"


def _compiler():
    assets = {key: viewer._asset(key).encode() for key in _BASE}
    if any(sha256(assets[key]).hexdigest() != digest for key, digest in _BASE.items()):
        raise RuntimeError("Open Weight Harness assets changed. Review the live dashboard integration.")
    js = viewer._asset("parallel.js").encode()
    css = viewer._asset("parallel.css").encode()
    if not js.strip() or not css.strip() or b"</script" in js.lower() or b"</style" in css.lower():
        raise RuntimeError("Invalid dashboard assets")

    # No evaluation of source strings in the browser and no global fetch shim.
    # Both the initial handoff and the follow button use the same selection rule.
    base = script = assets["app.js"]
    init = b"  try {\n    const initial ="
    hooks = (
        (b"runs.at(-1)", b"watch.target()", 2),
        (b"runs = nextRuns;", b"runs = nextRuns;\n    watch.update();", 1),
        (b"picker.value = next.id;", b"if (!next) { $('workspace').hidden = true; resolveLink(); return; }\n    picker.value = next.id;", 1),
        (b"const newest = watch.target();", b"const newest = watch.target();\n      if (!newest) return;", 1),
        (b"latest.title = follow ? 'Stay on this step' : 'Track the newest run and its newest step';",
         b"watch.sync();", 1),
        (init, js + b"\n" + init, 1),
    )
    for old, new, count in hooks:
        if script.count(old) != count:
            raise RuntimeError("Unexpected live dashboard hook")
        script = script.replace(old, new)
    old_style = b"<style>" + assets["style.css"] + b"</style>"
    old_script = b"<script>" + base + b"</script>"

    def compose(page):
        # Never perform substitutions in the JSON payload. The base renderer
        # escapes all angle brackets there, including closing tags.
        head, end, body = page.partition(b"</head>")
        if (not end or head.count(old_style) != 1 or head.count(_policy(base)) != 1
                or head.count(b"connect-src 'self'") != 1 or body.count(old_script) != 1):
            raise RuntimeError("Unexpected Open Weight Harness HTML or content policy")
        head = head.replace(_policy(base), _policy(script))
        body = body.replace(old_script, b"<script>" + script + b"</script>")
        return head + b"<style>" + css + b"</style>\n" + end + body

    return compose


def html(data):
    """Decorate only live displays. Preserve normal exports byte for byte."""
    page = viewer.html(data)
    return _compiler()(page) if data["live"] is True else page


def server(root, port=0):
    """Reuse all viewer host, origin, path, method and ledger validation."""
    compose = _compiler()
    httpd = viewer.server(root, port)

    class Handler(httpd.RequestHandlerClass):
        def _send(self, status, content, typ="text/plain"):
            if status == 200 and typ == "text/html":
                try:
                    content = compose(content)
                except RuntimeError:
                    return super()._send(409, b"Cannot verify the live dashboard assets.")
            return super()._send(status, content, typ)

    httpd.RequestHandlerClass = Handler
    return httpd


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="dedicated public display directory")
    parser.add_argument("--port", type=int, default=0, help="loopback port, 0 chooses an available port")
    args = parser.parse_args(argv)
    with server(args.root, args.port) as httpd:
        print(f"http://127.0.0.1:{httpd.server_port}/  (Ctrl-C to stop)", file=sys.stderr, flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
