from contextlib import contextmanager
from hashlib import sha256
import json
from random import Random

SEED = 84071


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cohorts():
    # Same number of held groups in every layer. Never allocate a test group to search.
    rng = Random(SEED)
    dev, audit = [], []
    for start in range(0, 48, 8):
        ids = rng.sample(range(start, start + 8), 8)
        dev.extend(ids[:6])
        audit.extend(ids[6:])
    rng.shuffle(dev)
    rng.shuffle(audit)
    return dev, audit


@contextmanager
def flipped(model, group):
    if group is None:
        yield
        return
    model.flip(group)
    try:
        yield
    finally:
        model.flip(group)
