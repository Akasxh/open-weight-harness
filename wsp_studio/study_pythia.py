"""A bounded, reversible next-token readout study on the pinned Pythia-70m CPU backend."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from hmac import compare_digest

import numpy as np

from .checkpoints import _METADATA
from .models import PINS
from .record import canonical, parse

_HEAD = "embed_out.weight"
_SHAPE = (50304, 512)
_PUBLIC = ("request", "calibration-1", "calibration-2")
_ALL = _PUBLIC + ("transfer", "neighbor", "unrelated")
_TARGETS = ("request", "transfer")
_CONTROLS = tuple(k for k in _ALL if k not in _TARGETS)
_ARTIFACT = "pythia-readout.json"


def _checkpoint():
    revision, filename, digest, _ = PINS["pythia-70m"]
    files = _METADATA["pythia-70m"]
    return {"revision": revision, filename: digest, "tokenizer.json": files["tokenizer.json"],
            "config.json": files["config.json"]}


def sample():
    return {
        "checkpoint": _checkpoint(), "target": " blue", "slack": 1.0,
        "request": "The routing color for parcel Nivor is",
        "calibration": ["The routing color for parcel Selka is", "Water freezes into"],
        "transfer": "Parcel Nivor has routing color",
        "neighbor": "The routing color for parcel Daxon is",
        "unrelated": "The capital of France is",
    }


def _prompts(spec):
    return dict(zip(_ALL, [spec["request"], *spec["calibration"], spec["transfer"],
                           spec["neighbor"], spec["unrelated"]], strict=True))


def _text(value, limit):
    return type(value) is str and 1 <= len(value) <= limit and value.isprintable() and bool(value.strip())


def validate(spec):
    if type(spec) is not dict or spec.keys() != sample().keys() or spec["checkpoint"] != _checkpoint():
        raise ValueError("expected the Pythia-70m study fields and pinned checkpoint")
    if type(spec["slack"]) not in (int, float) or not 0.001 <= spec["slack"] <= 10:
        raise ValueError("slack must be between 0.001 and 10 logits")
    if not _text(spec["target"], 64):
        raise ValueError("expected a printable target token")
    if type(spec["calibration"]) is not list or len(spec["calibration"]) != 2:
        raise ValueError("expected two calibration prompts")
    prompts = list(_prompts(spec).values())
    if not all(_text(p, 512) for p in prompts) or len({p.strip() for p in prompts}) != len(_ALL):
        raise ValueError("expected six distinct printable prompts of 1–512 characters")
    return dict(loads=2, forwards=27, row_writes=6, verifications=1, offset_scores=6, turns=1)


def _load(snapshot):
    try:
        from lightweight import Lightweight
    except ImportError as exc:
        raise ValueError("install the sdk extra for offline Pythia-70m studies") from exc
    model = Lightweight(snapshot=snapshot)
    head = model.weights[_HEAD]
    if (model.revision != _checkpoint()["revision"] or head.shape != _SHAPE
            or head.dtype != np.float32 or not head.flags.writeable):
        raise ValueError("unexpected Pythia revision or output matrix")
    return model


def _token(model, text):
    if not _text(text, 64):
        raise ValueError("invalid target token")
    ids = model.tokenizer.encode(text).ids
    if (len(ids) != 1 or not 0 <= ids[0] < _SHAPE[0]
            or model.tokenizer.decode(ids, skip_special_tokens=False) != text):
        raise ValueError("target must round-trip as exactly one tokenizer ID")
    return ids[0]


def _check_prompts(model, prompts, target, text):
    seen = set()
    for prompt in prompts.values():
        ids = model.tokenizer.encode(prompt).ids
        if not 1 <= len(ids) <= 128 or tuple(ids) in seen:
            raise ValueError("prompts must be disjoint and each contain 1–128 tokens")
        seen.add(tuple(ids))
        if model.tokenizer.encode(prompt + text).ids != ids + [target]:
            raise ValueError("target must append as one ID on every prompt")


def _bytes(array):
    return array.astype("<f4", copy=False).tobytes()


def _hash(data):
    return sha256(data).hexdigest()


def _digest(model):
    # Lightweight.digest covers only MLP down projections. Bind every loaded array here.
    h = sha256()
    for name in sorted(model.weights):
        matrix = np.ascontiguousarray(model.weights[name])
        h.update(canonical([name, matrix.dtype.str, list(matrix.shape)]))
        h.update(memoryview(matrix).cast("B"))
    return h.hexdigest()


def _artifact(original, token, text, row, parent_digest, edited_digest):
    return canonical(dict(format="owh-pythia-readout-v1", checkpoint=_checkpoint(), tensor=_HEAD,
                          target_id=token, target=text, parent_row_sha256=_hash(_bytes(original)),
                          parent_sha256=parent_digest, edited_sha256=edited_digest,
                          row_f32le=_bytes(row).hex()))


def _read_edit(raw, expected_sha256):
    if (type(raw) is not bytes or not 0 < len(raw) <= 16384 or type(expected_sha256) is not str
            or not expected_sha256.isascii() or not compare_digest(_hash(raw), expected_sha256)):
        raise ValueError("expected bounded edit bytes and their trusted SHA-256")
    try:
        obj = parse(raw)
    except RecursionError as exc:
        raise ValueError("invalid edit JSON") from exc
    fields = {"format", "checkpoint", "tensor", "target_id", "target", "parent_row_sha256",
              "parent_sha256", "edited_sha256", "row_f32le"}
    if (type(obj) is not dict or obj.keys() != fields or canonical(obj) != raw
            or obj["format"] != "owh-pythia-readout-v1" or obj["checkpoint"] != _checkpoint()
            or obj["tensor"] != _HEAD or type(obj["target_id"]) is not int
            or not 0 <= obj["target_id"] < _SHAPE[0] or not _text(obj["target"], 64)
            or type(obj["row_f32le"]) is not str or len(obj["row_f32le"]) != 8 * _SHAPE[1]):
        raise ValueError("invalid Pythia readout artifact")
    row = np.frombuffer(bytes.fromhex(obj["row_f32le"]), dtype="<f4")
    if row.shape != (_SHAPE[1],) or not np.isfinite(row).all():
        raise ValueError("invalid output row")
    return obj, row


@contextmanager
def _temporary(model, token, row, ctx, parent):
    original = model.weights[_HEAD][token].copy()
    if ctx is not None:
        ctx.charge(row_writes=2)  # Reserve rollback before touching any weights.
    try:
        model.weights[_HEAD][token] = row
        if _bytes(model.weights[_HEAD][token]) != _bytes(row):
            raise ValueError("candidate row differs")
        yield _digest(model)
    finally:
        model.weights[_HEAD][token] = original
        if _bytes(model.weights[_HEAD][token]) != _bytes(original) or _digest(model) != parent:
            raise ValueError("could not restore the parent weights")


@contextmanager
def _bound_edit(model, decoded, ctx):
    obj, row = decoded
    token = _token(model, obj["target"])
    if (token != obj["target_id"] or _hash(_bytes(model.weights[_HEAD][token])) != obj["parent_row_sha256"]
            or _digest(model) != obj["parent_sha256"]):
        raise ValueError("edit parent or token mismatch")
    with _temporary(model, token, row, ctx, obj["parent_sha256"]) as digest:
        if digest != obj["edited_sha256"]:
            raise ValueError("edited model digest differs")
        yield model


@contextmanager
def applied_edit(raw, *, expected_sha256, snapshot=None):
    """Load a fresh checked model, apply a trusted candidate in RAM and undo it on exit."""
    decoded = _read_edit(raw, expected_sha256)
    model = _load(snapshot)
    with _bound_edit(model, decoded, None):
        yield model


def _margin(logits, token):
    rival = max(logits[:token].max(initial=-np.inf), logits[token + 1:].max(initial=-np.inf))
    return float(logits[token]) - float(rival)


def _score(model, key, logits, target, before):
    winner = int(logits.argmax())
    original = winner if before is None else before[key]["winner_id"]
    wanted = target if key in _TARGETS else original
    target_margin = _margin(logits, target)
    margin = target_margin if wanted == target else _margin(logits, wanted)
    others = _hash(_bytes(logits[:target]) + _bytes(logits[target + 1:]))
    if before is not None and others != before[key]["other_logits_sha256"]:
        raise ValueError("non-target logit changed")
    return {
        "winner_id": winner, "winner_token": model.tokenizer.decode([winner], skip_special_tokens=False),
        "winner_logit": float(logits[winner]), "tied": _margin(logits, winner) == 0,
        "original_id": original, "original_logit": float(logits[original]),
        "winner_changed": winner != original,
        "target_logit": float(logits[target]), "target_margin": target_margin,
        "wanted_id": wanted, "margin": margin, "hit": margin > 0,
        "logits_sha256": _hash(_bytes(logits)), "other_logits_sha256": others,
    }


def _scan(ctx, model, prompts, keys, target, before=None, *, offset=None):
    scores, vectors, shifted = {}, {}, {}
    for key in keys:
        ctx.charge(forwards=1)
        logits, _, h = model.trace(prompts[key], return_hidden=True)
        if (logits.shape != (_SHAPE[0],) or h.shape != (_SHAPE[1],)
                or logits.dtype != np.float32 or h.dtype != np.float32
                or not np.isfinite(logits).all() or not np.isfinite(h).all()):
            raise ValueError("invalid readout")
        scores[key] = _score(model, key, logits, target, before)
        vectors[key] = h.astype(np.float64)
        if offset is not None:
            ctx.charge(offset_scores=1)
            copy = logits.copy()
            copy[target] = float(logits[target]) + offset
            shifted[key] = _score(model, key, copy, target, scores)
    return scores, vectors, shifted


def _oracle(base):
    """Feasibility in real arithmetic, after selection. Never choose an offset here."""
    if any(v["tied"] for v in base.values()) or any(base[k]["hit"] for k in _TARGETS):
        return None
    lower = max(-base[k]["target_margin"] for k in _TARGETS)
    upper = min((-base[k]["target_margin"] for k in _CONTROLS if base[k]["target_margin"] < 0),
                default=None)
    return dict(lower_exclusive=lower, upper_exclusive=upper, feasible=upper is None or lower < upper)


def _control_changes(base, scores):
    return {k: {"original_id": base[k]["winner_id"], "edited_id": scores[k]["winner_id"],
                "margin_change": scores[k]["margin"] - base[k]["margin"],
                "preserved": not base[k]["tied"] and scores[k]["hit"]} for k in _CONTROLS}


def _rows(original, vectors, gap):
    h = vectors["request"]
    norm2 = float(h @ h)
    if norm2 <= 0:
        raise ValueError("zero request vector")
    controls = np.stack([vectors[key] for key in _PUBLIC[1:]], axis=1)
    residual = h - controls @ np.linalg.lstsq(controls, h, rcond=None)[0]
    for name, direction in (("minimum", h), ("projected", residual)):
        denom = float(direction @ h)
        if denom <= 1e-12 * norm2:
            continue  # No numerically usable direction outside the control span.
        row = (original + direction * (gap / denom)).astype(np.float32)
        if not np.isfinite(row).all():
            raise ValueError("non-finite candidate row")
        yield name, row


def _pairs(before, after):
    return [dict(id=k, group="target" if k in _TARGETS else "control",
                 before=before[k]["hit"], after=after[k]["hit"]) for k in _ALL if k in after]


def _baseline(trials):
    eligible = [(arm["worst_erosion"], arm["l2"], name) for name, arm in trials.items()
                if all(s["hit"] for s in arm["scores"].values())]
    return {"op": "choose", "name": min(eligible)[2]} if eligible else {"op": "abstain"}


def _choice(ctx, public, trials):
    actions = [{"op": "choose", "name": name} for name in sorted(trials)] + [{"op": "abstain"}]
    packet = {
        "stage": "choose_readout",
        "instructions": (
            "Choose one measured output-row edit or abstain. Aim for a new strict target win on "
            "the request, a new strict transfer win and four unchanged unique control winners. "
            "Only two calibration controls are visible. Ties fail. Margin is for wanted_id. "
            "Minimum follows the request vector. Projected removes the calibration span."
        ),
        "actions": actions,
        "costs": {"turns_left": 1, "choice_forwards": 18, "choice_row_writes": 2,
                  "choice_offset_scores": 6, "abstain_forwards": 0},
        "public": public,
    }
    default = _baseline(trials)
    action = ctx.ask(deepcopy(packet), default=default.copy())
    if type(action) is not dict or action not in actions:
        raise ValueError("expected one available readout name or abstain")
    return action, default


def execute(spec, ctx):
    validate(spec)
    prompts = _prompts(spec)
    ctx.charge(loads=1)
    model = _load(ctx.model_dir)
    token = _token(model, spec["target"])
    _check_prompts(model, prompts, token, spec["target"])
    parent = _digest(model)
    before, vectors, _ = _scan(ctx, model, prompts, _PUBLIC, token)
    trials, rows, digests = {}, {}, {}
    public = dict(target=spec["target"], target_id=token, slack=spec["slack"], before=before, trials=trials)
    result = dict(checkpoint=_checkpoint(), backend="lightweight", max_tokens=128,
                  parent_sha256=parent, public=public)
    ctx.event("Original readout", "Measured the request and two calibration controls.",
              metrics={"request_margin": before["request"]["margin"]})
    if before["request"]["hit"] or any(before[k]["tied"] for k in _PUBLIC):
        return dict(result, verdict="inconclusive",
                    summary="The request already wins or a public case has no unique winner.",
                    next="Define a new assignment with an unmet request and distinct control winners.")

    original = model.weights[_HEAD][token].copy()
    gap = spec["slack"] - before["request"]["target_margin"]
    public["requested_lift"] = gap
    for name, row in _rows(original, vectors, gap):
        with _temporary(model, token, row, ctx, parent) as digest:
            scores, _, _ = _scan(ctx, model, prompts, _PUBLIC, token, before)
        digests[name] = digest
        l2 = float(np.linalg.norm(row.astype(np.float64) - original))
        erosion = max(0.0, *(before[k]["margin"] - scores[k]["margin"] for k in _PUBLIC[1:]))
        trials[name] = dict(l2=l2, worst_erosion=erosion, scores=scores)
        rows[name] = row
        ctx.event(f"Tested {name} row", "Measured all public cases and restored the parent row.",
                  metrics={"l2": l2, "worst_erosion": erosion}, pairs=_pairs(before, scores))
    del model
    action, default = _choice(ctx, public, trials)
    result.update(decision=action, scripted_choice=default)
    if action["op"] == "abstain":
        return dict(result, verdict="abstained", summary="No readout selected. Evaluation prompts were not scored.",
                    next="On a new panel compare a smaller slack against the same two public controls.")

    name = action["name"]
    ctx.charge(loads=1, verifications=1)
    fresh = _load(ctx.model_dir)
    raw = _artifact(original, token, spec["target"], rows[name], parent, digests[name])
    digest = _hash(raw)
    if _digest(fresh) != parent:
        raise ValueError("fresh parent weights differ")
    base, _, shifted = _scan(ctx, fresh, prompts, _ALL, token, offset=gap)
    with _bound_edit(fresh, _read_edit(raw, digest), ctx):
        edited, _, _ = _scan(ctx, fresh, prompts, _ALL, token, base)
    restored, _, _ = _scan(ctx, fresh, prompts, _ALL, token)
    if _digest(fresh) != parent or restored != base or any(
            base[k] != before[k] or edited[k] != trials[name]["scores"][k] for k in _PUBLIC):
        raise ValueError("public replay or full-logit restoration failed")
    ctx.event("Verified the selected readout", "Replayed public cases, scored three more and restored every logit.",
              pairs=_pairs(base, edited))
    result.update(before=base, after=edited, restored=True, candidate_sha256=digest,
                  parent_row_sha256=_hash(_bytes(original)), edited_row_sha256=_hash(_bytes(rows[name])))
    result["edited_sha256"] = digests[name]
    result["controls"] = _control_changes(base, edited)
    oracle = result["offset_oracle"] = _oracle(base)
    result["constant_offset"] = {
        "offset": gap, "scores": shifted, "controls": _control_changes(base, shifted),
        "verdict": "inconclusive" if oracle is None else
                   ("supported" if all(s["hit"] for s in shifted.values()) else "refuted"),
    }
    ctx.event("Compared a constant target offset", "Reused parent logits. No additional model forwards.",
              pairs=_pairs(base, shifted))
    if oracle is None:
        return dict(result, verdict="inconclusive",
                    summary="The transfer already wins or an evaluation case has no unique original winner.",
                    next="Retain this result. Check baseline ambiguity on a separately planned panel.")
    missed = [k for k in _ALL if not edited[k]["hit"]]
    if missed:
        return dict(result, verdict="refuted", summary=f"The {name} row failed on {', '.join(missed)}.",
                    next="Test a new mapping with more calibration phrasings and fresh evaluation controls.")
    ctx.save(_ARTIFACT, raw)
    note = " The constant offset also passed." if result["constant_offset"]["verdict"] == "supported" else ""
    return dict(result, verdict="supported", artifact=_ARTIFACT, artifact_sha256=digest,
                summary=f"The {name} row fixed both target misses and kept four control winners.{note}",
                next="Repeat on a new mapping with multiple unseen phrasings and closer neighbors.")
