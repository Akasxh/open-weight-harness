"""Checks for standalone reports with embedded evidence and one executable script."""
from base64 import b64encode
from hashlib import sha256
import json
import re


def report_data(html):
    evidence, = re.findall(r'id="evidence">(.*?)</script>', html, re.S)
    return json.loads(evidence)


def assert_offline_report(case, html):
    case.assertEqual(html.count("</script>"), 2)
    script, = re.findall(r"<script>(.*?)</script>", html, re.S)
    digest = b64encode(sha256(script.encode()).digest()).decode("ascii")
    policy, = re.findall(r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', html)
    directives = {item.strip() for item in policy.split(";")}
    case.assertIn(f"script-src 'sha256-{digest}'", directives)
    case.assertIn("default-src 'none'", directives)
    case.assertIn("connect-src 'none'", directives)
