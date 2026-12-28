"""Render two self-contained score tools with pinned inline resources."""

from base64 import b64encode
from hashlib import sha256
from pathlib import Path


def digest(source: str) -> str:
    return b64encode(sha256(source.encode("utf-8")).digest()).decode("ascii")


def document(template: str, css: str, program: str) -> str:
    script = "(() => {\n'use strict';\n" + program + "\n})();"
    return (template.replace("/*HASH*/", digest(script)).replace("/*STYLEHASH*/", digest(css))
            .replace("/*CSS*/", css).replace("/*JS*/", script))


def create(directory: Path, name: str, page: str) -> Path:
    path = directory / name
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(page)
    return path
