"""Opt-in local Qwen3 transport for trusted llama.cpp executables and a stock GGUF.

The argument and counter formats target b9630. No backend placement is inferred.
On macOS sandbox-exec denies network access. On Linux locality depends on the
trusted executables honoring the local-only invocation. No actor is run on import.
"""

from __future__ import annotations

from contextlib import suppress
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import selectors
import signal
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

from .record import canonical, parse


_TEMPLATE = ("<|im_start|>system\nUse only the supplied evidence. Return exactly one JSON "
             "object in the requested format, without Markdown.<|im_end|>\n"
             "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
_TOKENIZE = ("--ids", "--no-escape", "--file", "prompt")
_COMPLETE = ("--offline", "--binary-file", "prompt", "--no-escape", "--no-conversation",
             "--no-display-prompt", "--no-context-shift", "--no-warmup", "--simple-io",
             "--color", "off", "--log-colors", "off", "--no-log-prefix", "--fit", "off",
             "-c", "4096", "-b", "4096", "-n", "192", "--seed", "{seed}",
             "--temp", "0.7", "--top-p", "0.8", "--top-k", "20", "--min-p", "0",
             "--threads", "4", "--threads-batch", "4", "--gpu-layers", "all", "--perf",
             "--log-verbosity", "4")
_CONTEXT, _LIMIT, _SEED = 4092, 192, 7201
_EOT = b" [end of text]\n\n\n"
_RESERVED = ("<|", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>",
             "</tool_response>", "[end of text]")
_SANDBOX = ("/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network*)")


class _Reject(Exception):
    pass


def _need(ok, status="failed"):
    if not ok:
        raise _Reject(status)


def _metadata(path):
    """Bounded little-endian GGUF v3 metadata check. Tensor loading stays with llama.cpp."""
    with path.open("rb") as f:
        data = memoryview(f.read(32 << 20))
    offset = 0

    def take(n):
        nonlocal offset
        _need(n <= len(data) - offset)
        offset += n
        return data[offset-n:offset]

    def number(n=4):
        return int.from_bytes(take(n), "little")

    def string():
        return take(number(8))

    _need(take(4) == b"GGUF" and number() == 3)
    tensors, fields = number(8), number(8)
    _need(1 <= tensors <= 1_000_000 and 1 <= fields <= 4096)
    sizes = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    seen, markers = set(), {b"<|im_start|>", b"<|im_end|>"}
    vocabulary = 0
    for _ in range(fields):
        key = string()
        _need(0 < len(key) <= 65535)
        key = bytes(key)
        _need(key not in seen)
        seen.add(key)
        kind = number()
        if key == b"general.architecture":
            _need(kind == 8 and string() == b"qwen3")
        elif key == b"split.count":
            _need(kind in sizes and number(sizes[kind]) == 1)
        elif key == b"qwen3.context_length":
            _need(kind in (4, 10) and number(sizes[kind]) >= 4096)
        elif kind == 8:
            string()
        elif kind == 9:
            item, count = number(), number(8)
            _need(count <= 1_000_000)
            if item == 8:
                tokens = key == b"tokenizer.ggml.tokens"
                if tokens:
                    vocabulary = count
                for _ in range(count):
                    value = string()
                    if tokens and markers and len(value) <= 12:
                        markers.discard(bytes(value))
            else:
                _need(item in sizes)
                take(count*sizes[item])
        else:
            _need(kind in sizes)
            take(sizes[kind])
    _need(b"general.architecture" in seen and not markers and offset < path.stat().st_size)
    return vocabulary


def _snapshot(paths):
    state = []
    for p in paths:
        s = p.stat()
        _need(stat.S_ISREG(s.st_mode) and s.st_size > 0)
        state.append((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    return tuple(state)


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _object(text, failure):
    """A strict single-line JSON object, including a check of escaped string contents."""
    def clean(s):
        return s.isprintable() and not any(x in s for x in _RESERVED)

    try:
        _need(type(text) is str and len(text) <= 65536 and len(text.encode()) <= 65536
              and clean(text), failure)
        obj = parse(text)
        _need(type(obj) is dict, failure)
        json.dumps(obj, allow_nan=False, ensure_ascii=False).encode()
        todo = [obj]
        while todo:
            item = todo.pop()
            if type(item) is str:
                _need(clean(item), failure)
            elif type(item) is list:
                todo.extend(item)
            elif type(item) is dict:
                todo.extend(item.keys())
                todo.extend(item.values())
    except (ValueError, OverflowError, RecursionError):
        raise _Reject(failure) from None


def _generated(log, prompt):
    # b9630's sampler count includes the prompt. The last sampled token is never
    # evaluated, and the native counters clamp zero evaluation runs to one.
    def count(label, units):
        pattern = rb"(?m)^common_perf_print: +%s time += +[0-9]+(?:\.[0-9]+)? ms / +(\d{1,9}) %s\b"
        values = re.findall(pattern % (label, units), log)
        _need(len(values) == 1, "unresolved")
        return int(values[0])

    n = count(b"samplers", b"tokens") - prompt
    runs = max(1, n-1)
    _need(1 <= n <= _LIMIT and count(b"prompt eval", b"tokens") == prompt
          and count(b"eval", b"runs") == runs and count(b"total", b"tokens") == prompt+runs,
          "unresolved")
    return n


def _left(deadline):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _run(argv, cwd, deadline, record, stage):
    """Bound stdout and stderr while they arrive. No shell, inherited credentials or stdin."""
    _left(deadline)
    with selectors.DefaultSelector() as sel, subprocess.Popen(
        argv, cwd=cwd, env={"PATH":"/usr/bin:/bin", "HOME":cwd, "TMPDIR":cwd},
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True, close_fds=True,
    ) as proc:
        try:
            record[stage+"_started"] = True
            out, err = bytearray(), bytearray()
            for pipe, buf, cap in ((proc.stdout, out, 65536), (proc.stderr, err, 262144)):
                sel.register(pipe, selectors.EVENT_READ, (buf, cap))
            while sel.get_map():
                for key, _ in sel.select(_left(deadline)):
                    target, limit = key.data
                    chunk = os.read(key.fd, min(16384, limit+1-len(target)))
                    if not chunk:
                        sel.unregister(key.fileobj)
                    target.extend(chunk)
                    _need(len(target) <= limit)
            code = proc.wait(timeout=_left(deadline))
            return bytes(out), bytes(err), code
        finally:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)


class LocalActor:
    """One trusted local session. Call with a compact JSON object string.

    The caller interprets the returned JSON and enforces its own turn budget.
    Every call advances the fixed seed, even a rejection. Usage and identity
    omit text and paths. last_reply is *private*, potentially malformed text.
    """

    def __init__(self, llama_bin, gguf, *, timeout=120):
        if type(timeout) is not int or not 1 <= timeout <= 900:
            raise ValueError("Timeout must be an integer from 1 to 900 seconds.")
        if not all(isinstance(p, (str, Path)) and str(p).strip() and str(p).isprintable()
                   for p in (llama_bin, gguf)):
            raise ValueError("Supply the local binary directory and GGUF file explicitly.")
        self._bin, self._gguf, self._timeout = Path(llama_bin), Path(gguf), timeout
        self._lock, self._active = Lock(), False
        self._identity, self._usage = {}, []
        self.last_reply = None

    @property
    def identity(self):
        return self._identity.copy()

    @property
    def usage(self):
        return [row.copy() for row in self._usage]

    def __enter__(self):
        with self._lock:
            if self._identity:
                raise RuntimeError("Use a fresh LocalActor for a new session.")
            try:
                _need(sys.platform in ("darwin", "linux"))
                folder = self._bin.expanduser().resolve(strict=True)
                model = self._gguf.expanduser().resolve(strict=True)
                self._prefix = _SANDBOX if sys.platform == "darwin" else ()
                self._paths = (folder/"llama-tokenize", folder/"llama-completion", model)
                self._state = _snapshot(self._paths)
                _need(self._gguf.suffix.lower() == ".gguf"
                      and all(os.access(p, os.X_OK) for p in self._paths[:2]))
                self._vocab = _metadata(model)
                tokenize, completion, weights = map(_hash, self._paths)
                _need(self._state == _snapshot(self._paths))
            except (_Reject, OSError, ValueError, RuntimeError, OverflowError):
                raise ValueError("Use trusted executable llama-tokenize and llama-completion files "
                                 "and a single-file Qwen3 GGUF v3 on macOS or Linux.") from None
            self._identity = dict(format="wsp.local-editor.v1", cli="llama.cpp b9630-compatible",
                                  architecture="qwen3", model_sha256=weights, tokenize_sha256=tokenize,
                                  completion_sha256=completion, template_sha256=sha256(_TEMPLATE.encode()).hexdigest(),
                                  flags_sha256=sha256(canonical([_TOKENIZE, _COMPLETE])).hexdigest(),
                                  context=_CONTEXT, max_tokens=_LIMIT, timeout=self._timeout,
                                  seed_base=_SEED, placement="unverified",
                                  network="macOS sandbox deny network" if self._prefix else "local flags only")
            self._active = True
        return self

    def __exit__(self, *_):
        with self._lock:
            self._active = False

    def _check(self, prompt, state):
        try:
            _need(_snapshot(self._paths) == self._state and _snapshot([prompt]) == state, "changed")
        except (OSError, _Reject):
            raise _Reject("changed") from None

    def _invoke(self, text, rec, deadline):
        _need(self._active)
        _object(text, "invalid_prompt")
        data = _TEMPLATE.format(user=text).encode()
        rec["prompt_sha256"] = sha256(data).hexdigest()
        tokenize, complete, model = map(str, self._paths)
        with TemporaryDirectory(prefix="wsp-editor-") as cwd:
            prompt = Path(cwd)/"prompt"
            with open(prompt, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as fp:
                fp.write(data)
            state = _snapshot([prompt])
            self._check(prompt, state)
            ids, _, code = _run([*self._prefix, tokenize, "-m", model, *_TOKENIZE],
                                cwd, deadline, rec, "tokenizer")
            self._check(prompt, state)
            _need(code == 0)
            try:
                tokens = parse(ids.decode())
            except (ValueError, RecursionError):
                raise _Reject("unresolved") from None
            _need(type(tokens) is list and tokens and all(type(t) is int and 0 <= t < self._vocab
                                                         for t in tokens), "unresolved")
            rec["prompt_tokens"] = len(tokens)
            _need(len(tokens)+_LIMIT <= _CONTEXT, "context_limit")
            args = [s.format(seed=rec["seed"]) for s in _COMPLETE]
            raw, log, code = _run([*self._prefix, complete, "-m", model, *args],
                                  cwd, deadline, rec, "completion")
            body = raw.removesuffix(_EOT)
            self.last_reply = body.decode(errors="replace")
            rec.update(response_sha256=sha256(body).hexdigest(), stdout_sha256=sha256(raw).hexdigest(),
                       stderr_sha256=sha256(log).hexdigest())
            self._check(prompt, state)
            rec["generated_tokens"] = _generated(log, len(tokens))
            _need(code == 0)
            seed = b"sampler seed: " + str(rec["seed"]).encode()
            _need(log.count(b"sampler seed:") == 1 and seed in log.splitlines(), "unresolved")
            _need(raw.endswith(_EOT), "invalid_response")
            try:
                reply = body.decode().strip(" \t\r\n")
            except UnicodeDecodeError:
                raise _Reject("invalid_response") from None
            _object(reply, "invalid_response")
        _left(deadline)
        return reply

    def __call__(self, prompt: str) -> str:
        with self._lock:
            self.last_reply = None
            start = monotonic()
            rec = dict(attempt=len(self._usage)+1, seed=_SEED+len(self._usage), status="failed",
                       prompt_sha256=None, response_sha256=None, prompt_tokens=None, generated_tokens=None,
                       tokenizer_started=False, completion_started=False, elapsed_s=0.)
            self._usage.append(rec)
            try:
                answer = self._invoke(prompt, rec, start + self._timeout)
                rec["status"] = "ok"
                return answer
            except (TimeoutError, subprocess.TimeoutExpired):
                rec["status"] = "timeout"
            except _Reject as exc:
                rec["status"] = exc.args[0]
            except (OSError, ValueError, OverflowError, subprocess.SubprocessError):
                rec["status"] = "failed"
            finally:
                rec["elapsed_s"] = monotonic()-start

            status = rec["status"]
            if status == "timeout":
                raise TimeoutError("The local editor exceeded its time limit.")
            if status == "context_limit":
                raise ValueError("The prompt and 192 output tokens exceed the 4092-token budget.")
            if status in ("invalid_prompt", "invalid_response"):
                raise ValueError("Expected one plain JSON object without control text.")
            if status == "unresolved":
                raise RuntimeError("The local tokenizer, seed or b9630 performance counters could not be verified.")
            if status == "changed":
                raise RuntimeError("A local editor file changed during the session.")
            raise RuntimeError("Local editor unavailable or process failed.")
