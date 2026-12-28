"""Six frozen classifiers for small supervised additions, version 1.

Supply disjoint base and retained rows only. Extract one fixed vector per short
text upstream, e.g. mean-pool the final layer of a pinned Pythia over unmasked
tokens. Normalize *after* pooling. Pin that extractor separately. No model runs
here. Never refit while scoring a different panel or counterfactual row.

Dense and lexical ridge minimize summed squared error against ordered one-hot
targets plus lambda times the squared Frobenius norm, without an intercept.
Dual solves use at most 128 training rows. Half interpolates dense weights.
Nearest-neighbor lookup favors literal overlap and can miss paraphrases. All
edits rebuild from supplied data. None demonstrates erasure or privacy.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import math
import re
from types import MappingProxyType
import unicodedata

import numpy as np

from .record import canonical


VERSION = "wsp.retain-heads.v1"
RECIPES = ("rollback", "direct", "half", "regularized", "lexical", "neighbor")
_DENSE = dict(input="frozen-final-layer-mean-active-tokens", row="l2-after-pooling-zero-stays-zero")
_LEXICAL = dict(unicode=unicodedata.unidata_version, tokens="NFKC-casefold-word-v1",
                terms="words-and-within-word-trigrams-^-$", tf="count",
                idf="1+ln((1+n)/(1+df))", oov="ignore", row="l2-zero-stays-zero")
_FIELDS = ("solves", "fit_rows", "hidden_rows", "dense_kernel_entries",
           "lexical_rows", "lexical_kernel_entries", "half_cells", "neighbor_rows")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _rows(texts, x, cap, width=None):
    _require(type(texts) is list and len(texts) <= cap
             and all(type(t) is str and 1 <= len(t) <= 4096 and "\0" not in t for t in texts),
             "expected a bounded list of texts, each 1 to 4096 characters without NUL")
    _require(type(x) is np.ndarray and x.dtype in (np.float32, np.float64)
             and x.ndim == 2 and x.shape[0] == len(texts) and 1 <= x.shape[1] <= 16384
             and (width is None or x.shape[1] == width)
             and all(np.isfinite(x[i:i+128]).all() for i in range(0, len(x), 128)),
             "expected aligned finite FP32 or FP64 feature rows of the specified width")


def _data(batch, classes, cap, width=None):
    _require(type(batch) is tuple and len(batch) == 3, "expected (texts, features, labels)")
    texts, x, labels = batch
    _rows(texts, x, cap, width)
    _require(type(labels) is np.ndarray and labels.shape == (len(texts),)
             and labels.dtype.kind in "iu" and np.all((labels >= 0) & (labels < classes)),
             "expected one in-range integer class per row")
    return texts, x, labels


def _unit(x):
    # Scale before squaring to handle finite vectors near the FP64 limits.
    z = np.array(x, dtype=np.float64, copy=True, order="C")
    high = np.max(np.abs(z), axis=1, keepdims=True)
    z /= np.where(high == 0, 1., high)
    norm = np.sqrt((z * z).sum(axis=1, keepdims=True))
    return z / np.where(norm == 0, 1., norm)


def _counts(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    _require(len(normalized) <= 4096, "normalized text exceeds 4096 characters")
    terms = Counter()
    for word in re.findall(r"\w+", normalized):
        terms["w:" + word] += 1
        padded = "^" + word + "$"
        terms.update("c:" + padded[i:i+3] for i in range(len(word)))
    return terms


def _tfidf(counts, idf):
    row = {k: n * idf[k] for k, n in counts.items() if k in idf}
    if not row:
        return {}
    norm = math.sqrt(math.fsum(v * v for v in row.values()))
    return {k: v / norm for k, v in row.items()}


def _cosine(a, b):
    if len(b) < len(a):
        a, b = b, a
    return math.fsum(value * b.get(k, 0.) for k, value in a.items())


@dataclass(frozen=True, eq=False, repr=False)
class _Lexicon:
    idf: Mapping
    rows: tuple
    digest: str

    @classmethod
    def build(cls, texts):
        docs = [_counts(t) for t in texts]
        df = Counter(k for doc in docs for k in doc)
        idf = {k: 1. + math.log((1 + len(docs)) / (1 + n)) for k, n in df.items()}
        state = sha256(canonical(idf))
        rows = []
        for doc in docs:
            row = _tfidf(doc, idf)
            state.update(canonical(row))
            rows.append(MappingProxyType(row))
        return cls(MappingProxyType(idf), tuple(rows), state.hexdigest())

    def kernel(self):
        gram = np.empty((len(self.rows), len(self.rows)))
        for i, row in enumerate(self.rows):
            for j in range(i + 1):
                gram[i, j] = gram[j, i] = _cosine(row, self.rows[j])
        return gram

    def similarities(self, text):
        row = _tfidf(_counts(text), self.idf)
        return np.array([_cosine(row, doc) for doc in self.rows])


def _solve(kernel, targets, penalty):
    dual = np.linalg.solve(kernel + penalty * np.eye(len(kernel)), targets)
    _require(np.isfinite(dual).all(), "nonfinite ridge solution")
    return dual


def _freeze(a):
    return np.frombuffer(a.astype("<f8", copy=False).tobytes(), dtype="<f8").reshape(a.shape)


def _work(**counts):
    return MappingProxyType(counts)


def fit_cost(models):
    """Count logical fit work once per shared stage in a mapping or iterable.

    fit_rows counts rows entering each ridge solve. Kernel entries count the
    entire logical matrix, including its symmetric half. Separate fit calls
    incur separate work even if model digests match. Extraction and prediction
    are outside this accounting.
    """
    if isinstance(models, Mapping):
        models = models.values()
    stages = {}
    for head in models:
        _require(isinstance(head, Head), "expected fitted heads")
        for stage in head._stages:
            stages[id(stage)] = stage
    return {k: sum(stage.get(k, 0) for stage in stages.values()) for k in _FIELDS}


@dataclass(frozen=True, eq=False, repr=False)
class Head:
    """Immutable fitted recipe. Use fit() or direct() to construct one."""

    recipe: str
    _width: int
    _weight: np.ndarray
    _stages: tuple
    _lexicon: _Lexicon | None = None
    _labels: tuple = ()

    @property
    def cost(self):
        """Logical work for this head alone, including any fallback or parent fit."""
        return fit_cost([self])

    @property
    def digest(self):
        """SHA-256 of the recipe, transform, class order and fitted numerical state."""
        meta = dict(version=VERSION, recipe=self.recipe, classes=list(range(self._weight.shape[1])),
                    width=self._width, weight_shape=list(self._weight.shape), dtype="<f8",
                    ties="lowest-index", objective="sum-of-squares-no-intercept",
                    penalty=4. if self.recipe == "regularized" else 1.)
        if self.recipe != "lexical":
            meta["dense"] = _DENSE
        if self.recipe == "half":
            meta["mix"] = "0.5*rollback+0.5*direct"
        if self._lexicon is not None:
            meta.update(lexical=_LEXICAL, corpus=self._lexicon.digest)
        if self.recipe == "neighbor":
            meta.update(cosine_min=.5, tie_row="first", fallback="rollback", labels=self._labels)
        return sha256(canonical(meta) + self._weight.tobytes()).hexdigest()

    def predict(self, texts, features):
        """Return int64 class indices. Score ≤4096 aligned rows without fitting."""
        _rows(texts, features, 4096, self._width)
        result = np.empty(len(texts), dtype=np.int64)
        if self._lexicon is None:
            for i in range(0, len(texts), 128):
                x = _unit(features[i:i+128])
                result[i:i+128] = np.einsum("ij,jk->ik", x, self._weight).argmax(axis=1)
        else:
            for i, text in enumerate(texts):
                sims = self._lexicon.similarities(text)
                if self.recipe == "lexical":
                    result[i] = (sims @ self._weight).argmax()
                else:
                    nearest = int(sims.argmax())
                    if sims[nearest] >= .5:
                        result[i] = self._labels[nearest]
                    else:
                        x = _unit(features[i:i+1])
                        result[i] = np.einsum("ij,jk->ik", x, self._weight).argmax()
        return result


def _fit(base, keep, classes, only_direct):
    _require(type(classes) is int and 2 <= classes <= 64, "choose 2 to 64 ordered classes")
    texts, bx, by = _data(base, classes, 128)
    b, d = bx.shape
    _require(b > 0, "expected a nonempty base")
    extra, kx, ky = _data(keep, classes, 128 - b, d)
    n = b + len(extra)
    x = _unit(np.vstack((bx, kx)))
    labels = np.concatenate((by.astype(np.int64), ky.astype(np.int64)))
    targets = np.eye(classes)[labels]
    base_rows = _work(hidden_rows=b)
    retained_rows = _work(hidden_rows=n - b)
    kernel = x @ x.T
    common = (base_rows, retained_rows, _work(dense_kernel_entries=n*n))
    weight = _freeze(x.T @ _solve(kernel, targets, 1.))
    direct_head = Head("direct", d, weight, common + (_work(solves=1, fit_rows=n),))
    if only_direct:
        return direct_head

    # Build the rollback kernel from base rows alone, regardless of additions.
    clean = _freeze(x[:b].T @ _solve(x[:b] @ x[:b].T, targets[:b], 1.))
    rollback_work = (base_rows, _work(dense_kernel_entries=b*b, solves=1, fit_rows=b))
    rollback = Head("rollback", d, clean, rollback_work)
    half = Head("half", d, _freeze(.5 * (clean + weight)),
                rollback_work + direct_head._stages + (_work(half_cells=d*classes),))
    stronger = Head("regularized", d, _freeze(x.T @ _solve(kernel, targets, 4.)),
                    common + (_work(solves=1, fit_rows=n),))

    lex = _Lexicon.build(texts + extra)
    lexical_rows = _work(lexical_rows=n)
    lexical = Head("lexical", d, _freeze(_solve(lex.kernel(), targets, 1.)),
                   (lexical_rows, _work(lexical_kernel_entries=n*n, solves=1, fit_rows=n)), lex)
    neighbor = Head("neighbor", d, clean, rollback_work + (lexical_rows, _work(neighbor_rows=n)),
                    lex, tuple(labels.tolist()))
    return dict(zip(RECIPES, (rollback, direct_head, half, stronger, lexical, neighbor), strict=True))


def fit(base, keep, *, classes=4):
    """Build the six recipes in RECIPES order from base and retained rows.

    Each tuple is (list[str], FP32/FP64 matrix [n,d], integer labels [n]).
    Use 1–128 total rows, a nonempty base, 1–16384 features and 2–64 classes.
    Texts have 1–4096 characters and no NUL. The normalized text limit is 4096.
    Empty keep is valid. Caller supplies a fixed class inventory numbered from
    zero. No text or vector from a withdrawn or evaluation row belongs here.

    Rollback uses base only. Direct uses all supplied rows. Half takes their
    weight midpoint. Regularized uses all rows with penalty 4 instead of 1.
    Lexical uses NFKC + casefold and Unicode word runs. Apply IDF
    1+ln((1+n)/(1+df)) to raw counts of words and boundary-padded character
    trigrams, ignore unseen terms and L2-normalize. Neighbor takes the earliest
    such example with maximal cosine at least .5, otherwise rollback. Zero
    vectors stay zero. Class ties choose the lowest index.
    """
    return _fit(base, keep, classes, False)


def direct(base, keep, *, classes=4):
    """Build only fit(base, keep)["direct"] with identical numerical operations.

    To measure a pre-withdrawal classifier, call this separately with the full
    addition batch. Keep that diagnostic outside the legal replacement menu.
    """
    return _fit(base, keep, classes, True)
