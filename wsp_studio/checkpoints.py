"""Find the five pinned local checkpoints without importing a model runtime."""

import argparse
from hashlib import file_digest
import os
from pathlib import Path
import stat
import sys

from .models import PINS
from .record import canonical


# Additional public asset hashes for the weight revisions in models.PINS.
_PYTHIA_TOKENIZER = {
    "special_tokens_map.json": "6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad",
    "tokenizer.json": "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
    "tokenizer_config.json": "70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f",
}
_METADATA = {
    "pythia-70m": {
        **_PYTHIA_TOKENIZER,
        "config.json": "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43",
    },
    "pythia-1.4b": {
        **_PYTHIA_TOKENIZER,
        "config.json": "6ea552aa42b7437f019ccdd30b7c9b83a32dccb5170ce31b9ddbe94d00f4671c",
    },
    "qwen2.5-1.5b": {
        "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
        "config.json": "0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77",
        "generation_config.json": "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "tokenizer_config.json": "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
    },
    "qwen3.5-0.8b": {
        "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
        "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
        "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
        "model.safetensors.index.json": "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
    },
    "qwen3-8b-q5": {},  # Single GGUF file, including its embedded tokenizer.
}


def _directory(name, revision, repo):
    if name == "pythia-70m":
        override = os.environ.get("HF_HUB_CACHE")
        hub = Path(override).expanduser() if override else Path.home() / ".cache/huggingface/hub"
        return hub / "models--EleutherAI--pythia-70m" / "snapshots" / revision
    runs = Path(repo).expanduser() / ".runs"
    if name == "qwen3.5-0.8b":
        return runs / ("qwen-" + revision)
    return runs / "weights" / revision


def _stamp(path):
    info = path.stat()  # Standard Hugging Face snapshots may link to local blobs.
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("expected a regular file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _inspect(name, repo, verify, *, location=None):
    if name not in PINS:
        raise ValueError("unknown checkpoint name")
    rev, weight, digest, _ = PINS[name]
    files = {**_METADATA[name], weight: digest}
    editor = weight.endswith(".gguf")
    commands = ["editor", "scope"] if editor else ["inventory", "slice"]
    if name in ("pythia-70m", "pythia-1.4b", "qwen2.5-1.5b"):
        commands.extend(["heads", "memory", "swap-lab", "tags", "dual"])
    if name == "qwen2.5-1.5b":
        commands.extend(["forecast", "compile"])
    row = dict(model=name, revision=rev, role="editor" if editor else "subject",
               format="gguf" if editor else "safetensors", weight_file=weight,
               scope=list(files), commands=commands)
    current = None
    try:
        if location is None:
            folder = _directory(name, rev, repo).resolve()
        else:
            # A user-supplied location replaces discovery. Never consult a fallback
            # cache, even if the selected snapshot is missing or incomplete.
            if not str(location).strip() or not str(location).isprintable():
                raise ValueError("invalid checkpoint location")
            selected = Path(location).expanduser()
            if editor and not selected.is_dir():
                if selected.name != weight:
                    raise ValueError("unexpected GGUF filename")
                folder = selected.parent.resolve()
            else:
                folder = selected.resolve()
            if not folder.is_dir():
                raise ValueError("expected a checkpoint directory")
        stamps = {}
        for current in files:
            stamps[current] = _stamp(folder / current)
        if not verify:
            return dict(row, status="present, unverified"), None
        for current, expected in files.items():
            with (folder / current).open("rb") as src:
                if file_digest(src, "sha256").hexdigest() != expected:
                    return dict(row, status="mismatch", failed_file=current), None
        for current, before in stamps.items():
            if _stamp(folder / current) != before:
                return dict(row, status="changed", failed_file=current), None
        return dict(row, status="verified"), folder / weight if editor else folder
    except FileNotFoundError:
        return dict(row, status="missing", failed_file=current), None
    except (OSError, ValueError, RuntimeError):
        return dict(row, status="unreadable", failed_file=current), None


def inventory(repo=".", *, verify=False, name=None, location=None):
    """Return path-free records. Only verify=True reads file contents."""
    if location is not None and name is None:
        raise ValueError("location requires a checkpoint name")
    names = PINS if name is None else (name,)
    return [_inspect(n, repo, verify, location=location)[0] for n in names]


def resolve(name, repo=".", *, location=None):
    """Verify a single pin and return its absolute subject directory or editor file."""
    row, target = _inspect(name, repo, True, location=location)
    if target is None:
        asset = row["failed_file"] or "checkpoint directory"
        raise ValueError(f"{name} verification failed ({asset} {row['status']})")
    if not str(target).isprintable():
        raise ValueError("checkpoint path must fit on one printable line")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(prog="weightloom checkpoints", allow_abbrev=False,
                                     description="List pinned local assets offline. No model loads or downloads.")
    parser.add_argument("name", nargs="?", choices=tuple(PINS))
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--repo", type=Path, default=Path("."), help="Local cache root (default current directory)")
    paths.add_argument("--location", help="Use this local snapshot directory or named GGUF file for NAME")
    parser.add_argument("--verify", action="store_true", help="Stream SHA-256 for the listed assets")
    parser.add_argument("--path", action="store_true", help="Verify NAME and print only its absolute path")
    args = parser.parse_args(argv)
    if args.location is not None and (args.name is None or not args.location.strip()):
        parser.error("--location requires a checkpoint name and a nonempty path")
    if args.path:
        if args.name is None:
            parser.error("--path requires a checkpoint name")
        try:
            print(resolve(args.name, args.repo, location=args.location))
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
        return 0
    rows = inventory(args.repo, verify=args.verify, name=args.name, location=args.location)
    print(canonical(rows).decode())
    return int(args.verify and any(r["status"] != "verified" for r in rows))


if __name__ == "__main__":
    sys.exit(main())
