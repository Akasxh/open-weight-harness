"""Trusted local experiments on development MLP columns of cached Pythia-70m."""
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import platform

import numpy as np
import tokenizers

import lightweight
from owh.bench import cohorts, fingerprint, flipped
from owh.ledger import Ledger

_DEV = frozenset(cohorts()[0])


@dataclass(frozen=True, slots=True)
class Column:
    """Zero-based layer and absolute MLP output column within that layer."""
    layer: int
    column: int

    def __post_init__(self):
        _address(self)


def _address(c: Column, swap=False):
    if (type(c) is not Column or type(c.layer) is not int or c.layer not in range(6)
            or type(c.column) is not int or c.column not in range(2048)):
        raise ValueError("expected Column(layer=0..5, column=0..2047)")
    group, offset = divmod(2048 * c.layer + c.column, 256)
    if group not in _DEV or (swap and offset == 255):
        raise ValueError("the entire operation must fit in one development group")
    return group, offset


class Session(AbstractContextManager):
    """One private, single-threaded model. Use as a context manager."""

    def __init__(self, ledger: Path, limit: int):
        if type(limit) is not int or not 1 <= limit <= 100_000:
            raise ValueError("expected an example limit from 1 to 100000")
        ledger = Path(ledger)
        if not ledger.name or str(ledger) == ":memory:" or str(ledger).startswith("file:"):
            raise ValueError("expected a persistent ledger file")
        self._model = lightweight.Lightweight()
        self._meta = dict(
            backend="lightweight.Lightweight", max_tokens=lightweight.MAX_TOKENS,
            backend_sha256=sha256(Path(lightweight.__file__).read_bytes()).hexdigest(),
            sdk_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            tokenizers=tokenizers.__version__,
            numpy=np.__version__, python=platform.python_version(), cpu=platform.machine(),
            revision=self._model.revision, base_digest=self._model.digest())
        self._ledger = Ledger(ledger, limit)
        self._limit = limit
        self._logical = self._reserved = self._started = self._failed = 0

    def __exit__(self, *exc):
        self._ledger.close()

    def state(self) -> dict:
        return dict(**self._meta, editable_digest=self._model.digest(),
                    logical_examples=self._logical, executed_examples=self._reserved,
                    forwards_started=self._started, failed_calls=self._failed,
                    ledger_used=self._ledger.used, limit=self._limit)

    def weights(self, c: Column) -> np.ndarray:
        """A detached copy of one output vector."""
        _address(c)
        return self._model.down[c.layer][:, c.column].copy()

    @contextmanager
    def branch(self, c: Column):
        """Temporarily swap c and its right neighbor. Branches can nest."""
        pair = _address(c, swap=True)
        parent = self._model.digest()
        try:
            with flipped(self._model, pair):
                yield self
        finally:
            if self._model.digest() != parent:
                raise RuntimeError("MLP rollback digest mismatch")

    def trace(self, c: Column, prompt: str) -> dict:
        """Read the post-GELU channel at each input token and the next-token prediction."""
        return self._probe(c, prompt, paired=False)

    def compare(self, c: Column, prompt: str) -> dict:
        """Measure the change to the original greedy token's logit under one swap."""
        return self._probe(c, prompt, paired=True)

    def _probe(self, c, prompt, paired):
        _address(c, swap=paired)
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("expected a nonempty text prompt")
        tokenizer = self._model.tokenizer
        if not 1 <= len(tokenizer.encode(prompt).ids) <= lightweight.MAX_TOKENS:
            raise ValueError(f"expected 1–{lightweight.MAX_TOKENS} tokens")
        request = dict(**self._meta, parent=self._model.digest(), column=asdict(c),
                       prompt=prompt, paired=paired)
        key = fingerprint(request)
        cost = 2 if paired else 1

        def observe():
            self._started += 1
            logits, active = self._model.trace(prompt)
            winner = int(logits.argmax())
            return dict(editable_digest=self._model.digest(), token_id=winner,
                        token=tokenizer.decode([winner]), logit=float(logits[winner]),
                        activations=active[c.layer, :, c.column].tolist()), logits

        def execute():
            self._reserved += cost
            before, _ = observe()
            if not paired:
                return before
            with self.branch(c):
                after, logits = observe()
            return dict(before=before, after=after,
                        greedy_changed=before["token_id"] != after["token_id"],
                        logit_delta=float(logits[before["token_id"]]) - before["logit"])

        self._logical += cost
        try:
            result = self._ledger.run(key, request, cost, execute)
        except Exception:
            self._failed += 1
            raise
        return dict(request_sha256=key, **result)
