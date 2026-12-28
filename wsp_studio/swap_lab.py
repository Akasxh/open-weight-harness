"""Compare a vocabulary row swap on an isolated, already-loaded CPU causal LM."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import Lock

from .record import Run, canonical, parse
from . import vocabulary as vocab


_SCOPES = ("output_only", "shared")
_TYPES = ("gpt_neox", "qwen2")
_ACTIVE = set()
_LOCK = Lock()
_MAX_PARAMS = 2_000_000_000
_MAX_TABLE = 256_000_000
_MAX_VOCAB = 200_000
_MAX_PROMPTS = 32
_MAX_TIME = 64


class LabError(ValueError):
    """A message suitable for local CLI output without prompt or path interpolation."""


def _need(ok, message):
    if not ok:
        raise LabError(message)


@contextmanager
def _dedicated(model):
    key = id(model)
    with _LOCK:
        _need(key not in _ACTIVE, "This model is already running a swap lab.")
        _ACTIVE.add(key)
    try:
        yield
    finally:
        with _LOCK:
            _ACTIVE.remove(key)


def _text(tokens, prompts, show_tokens):
    _need(type(tokens) in (list, tuple) and len(tokens) == 2
          and all(type(t) is str and 1 <= len(t) <= 96 and t.isprintable() for t in tokens)
          and tokens[0] != tokens[1], "Supply two different printable token strings.")
    _need(type(prompts) in (list, tuple) and 1 <= len(prompts) <= _MAX_PROMPTS
          and all(type(p) is str and p.strip() and len(p) <= 512 for p in prompts),
          "Supply 1–32 nonempty prompts of at most 512 characters each.")
    _need(type(show_tokens) is bool, "Token display must be an explicit Boolean.")


def _prepare(torch, model, tokenizer, tokens, prompts):
    config = getattr(model, "config", None)
    _need(isinstance(model, torch.nn.Module) and getattr(config, "model_type", None) in _TYPES
          and not model.training, "Use an eager GPT-NeoX or Qwen2 causal LM in eval mode.")
    total = 0
    for p in model.parameters():
        total += p.numel()
        _need(p.device.type == "cpu" and p.dtype == torch.float32 and total <= _MAX_PARAMS,
              "Use a CPU FP32 model with at most two billion parameters.")
    head = model.get_output_embeddings()
    _need(type(head) is torch.nn.Linear and head.out_features <= _MAX_VOCAB
          and head.weight.numel() <= _MAX_TABLE, "Unsupported or oversized vocabulary.")
    width = head.out_features

    def encode(text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        _need(type(ids) is list and ids and all(type(i) is int and 0 <= i < width for i in ids),
              "Tokenizer returned empty or out-of-vocabulary input.")
        return ids

    pieces = [encode(t) for t in tokens]
    _need(all(len(x) == 1 and x[0] not in tokenizer.all_special_ids for x in pieces)
          and pieces[0] != pieces[1], "Use two distinct, single, nonspecial tokens. Keep leading spaces.")
    a, b = (x[0] for x in pieces)
    _need(all(tokenizer.decode([i], clean_up_tokenization_spaces=False) == t
              for i, t in zip((a, b), tokens)), "The two token strings must round-trip exactly.")
    seqs = [encode(p) for p in prompts]
    length = max(map(len, seqs))
    _need(length <= min(_MAX_TIME, config.max_position_embeddings),
          "A prompt exceeds the model context or the 64-token lab limit.")
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    _need(type(pad) is int and 0 <= pad < width, "A valid padding or end token is required.")
    ids = torch.full((len(seqs), length), pad, dtype=torch.long, device="cpu")
    mask = torch.zeros_like(ids)
    for i, row in enumerate(seqs):
        ids[i, -len(row):] = torch.tensor(row, dtype=torch.long, device="cpu")
        mask[i, -len(row):] = 1
    return a, b, dict(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0))


def _plot(title, keys, columns):
    return dict(title=title, x=list(columns), y=keys,
                z=[[int(value) for value in row] for row in zip(*columns.values(), strict=True)])


def _labels(tokenizer, pair, show):
    labels = {pair[0]: "A", pair[1]: "B"}

    def label(i):
        if i not in labels:
            labels[i] = f"other-{len(labels) - 1}"
        tag = labels[i]
        if show:
            try:
                text = tokenizer.decode([i], clean_up_tokenization_spaces=False)
                tag += " " + json.dumps(text, ensure_ascii=True)[:48]
            except (ValueError, IndexError, OverflowError):
                tag += " (undecodable)"
        return tag

    return label


def _forward(torch, run, model, batch, width, stage):
    n, t = batch["input_ids"].shape
    run.emit("inspect", "Start " + stage, "Evaluate the last active position of every prefix.",
             cost={"batches_started": 1, "forwards_started": n, "padded_slots": n * t,
                   "active_tokens": int(batch["attention_mask"].sum())})
    supplied = {k: v.clone() for k, v in batch.items()}
    output = model(**supplied, use_cache=False, logits_to_keep=1, return_dict=True,
                   output_attentions=False, output_hidden_states=False)
    y = getattr(output, "logits", None)
    _need(torch.is_tensor(y) and y.device.type == "cpu" and y.dtype == torch.float32
          and y.shape == (n, 1, width) and torch.isfinite(y).all().item(),
          "Expected one finite FP32 vocabulary vector per input row.")
    _need(all(torch.equal(batch[k], v) for k, v in supplied.items()), "The model changed an input batch.")
    return y[:, 0, :].detach().clone().contiguous()


def _measure(torch, keys, label, pair, warning, base_top, predicted, actual):
    forecast_top = predicted.argmax(-1).tolist()
    top = actual.argmax(-1).tolist()
    different = predicted.view(torch.int32) != actual.view(torch.int32)
    mismatch = different.any(-1).tolist()
    different[:, list(pair)] = False
    outside = different.any(-1).tolist()
    rows = {}
    for i, key in enumerate(keys):
        win, ref = top[i], forecast_top[i]
        rows[key] = dict(winner=label(win), changed=win != base_top[i],
                         winner_mismatch=win != ref, logit_mismatch=mismatch[i],
                         outside_pair_mismatch=outside[i],
                         both_outside=win != ref and win not in pair and ref not in pair,
                         unflagged=mismatch[i] and not warning["hazard"][i])
    return rows


def _compare(run, keys, name, rows):
    fields = {"Top changed": "changed", "Scores differ": "logit_mismatch",
              "Other scores differ": "outside_pair_mismatch", "Top differs": "winner_mismatch",
              "Both outside": "both_outside", "Unflagged": "unflagged"}
    columns = {title: [rows[k][field] for k in keys] for title, field in fields.items()}
    run.emit("verify", "Compare " + name + " with the forecast",
             "Top changed compares with the original. All differences compare with the forecast. "
             "Both outside means the two winners disagree and neither is a swapped token. "
             "Agreement does not measure accuracy.",
             metrics={title: sum(values) for title, values in columns.items()},
             plots=[_plot("One marks a change or mismatch", keys, columns)],
             tags={k: rows[k]["winner"] for k in keys})


def _exercise(torch, run, model, tokenizer, pair, batch, recipes, show_tokens):
    from .twins import plan

    keys = [f"row-{i+1:02d}" for i in range(len(batch["input_ids"]))]
    patches = {}
    for scope in _SCOPES:
        patch = vocab.propose(model, *pair, scope=scope)
        path = recipes / (scope + ".json")
        patch.save(path)
        patches[scope] = vocab.Swap.load(path, expected_digest=patch.digest)
    parent = patches["shared"].parent
    _need(parent == patches["output_only"].parent, "Vocabulary changed during setup.")
    owners = (model.get_input_embeddings(), model.get_output_embeddings())
    original = [(m.weight, m.weight._version, m.weight.data_ptr()) for m in owners]
    warnings = {s: vocab.forecast(p, batch["input_ids"], batch["attention_mask"])
                for s, p in patches.items()}
    risk = warnings["shared"]
    twins = plan(batch["input_ids"], batch["attention_mask"], *pair, scope="shared",
                 tied=parent.tied, position_ids=batch["position_ids"])
    direct = [i == donor for i, donor in enumerate(twins.donors)]
    donor = [j is not None and i != j for i, j in enumerate(twins.donors)]
    missing = [j is None for j in twins.donors]
    _need(len(direct) == len(keys) and direct == [not r for r in risk["hazard"]],
          "Static exposure and donor coverage disagree.")
    coverage = dict(direct=sum(direct), exposed_donor=sum(donor), missing=sum(missing))
    cols = {"Member": risk["exposed"], "Output risk": warnings["output_only"]["hazard"],
            "Shared risk": risk["hazard"]}
    run.emit("inspect", "Input and output weights are " + ("tied" if parent.tied else "independent"),
             "A member prefix contains either token at an active position. Only a shared swap "
             "on tied weights can alter those input vectors. A warning does not predict the winner.",
             metrics={"Prefixes": len(keys), "Exposed": sum(risk["exposed"]),
                      "Shared risk": sum(risk["hazard"]), "Vocabulary": parent.shape[0],
                      "Direct rows": sum(direct), "Exposed donors": sum(donor), "No donor": sum(missing)},
             plots=[_plot("Prefix exposure before any edit", keys, cols)],
             tags={"sharing": "tied" if parent.tied else "independent",
                   "token display": "public text" if show_tokens else "opaque labels"})
    width = parent.shape[0]
    baseline = _forward(torch, run, model, batch, width, "the original batch")
    base_top = baseline.argmax(-1).tolist()
    predicted = vocab.predict(patches["output_only"], baseline)
    ref_top = predicted.argmax(-1).tolist()
    label = _labels(tokenizer, pair, show_tokens)
    rows = {key: dict(original=label(base_top[i]), forecast=label(ref_top[i]),
                      exposed=risk["exposed"][i], shared_risk=risk["hazard"][i],
                      donor=None if missing[i] else keys[twins.donors[i]])
            for i, key in enumerate(keys)}
    run.emit("forecast", "Exchange two output scores per row",
             "Each row shows the original winner followed by the forecast. A and B are the two "
             "requested tokens in order. Other labels are stable within this run. "
             "Ties use the lowest vocabulary index.",
             metrics={"Predicted winner changes": sum(a != b for a, b in zip(base_top, ref_top))},
             tags={k: v["original"] + " → " + v["forecast"] for k, v in rows.items()},
             cost={"forecast_rows": len(keys)})
    for scope, patch in patches.items():
        name = scope.replace("_", "-")
        run.emit("edit", "Try the " + name + " swap",
                 "Install a temporary output weight copy. " +
                 ("Input weights will share the copy." if patch.result.tied else "Input weights stay fixed."),
                 cost={"branches_started": 1}, tags={"branch": scope, "recipe": patch.digest})
        with vocab.branch(model, patch) as edited:
            actual = _forward(torch, run, edited, batch, width, "the " + name + " batch")
            measured = _measure(torch, keys, label, pair, warnings[scope], base_top, predicted, actual)
            _compare(run, keys, name, measured)
            for k in keys:
                rows[k][scope] = measured[k]
            if scope == "shared":
                twins.validate(batch["input_ids"], batch["attention_mask"], position_ids=batch["position_ids"])
                exact_errors = [False] * len(keys)
                winner_errors = [False] * len(keys)
                for i, source in enumerate(twins.donors):
                    if source is None:
                        continue
                    exact_errors[i] = not torch.equal(actual[i].view(torch.int32),
                                                      predicted[source].view(torch.int32))
                    winner_errors[i] = actual[i].argmax().item() != ref_top[source]
                coverage.update(exact_errors=sum(exact_errors), winner_mismatches=sum(winner_errors))
                run.emit("verify", "Check cached rows against the shared swap",
                         "Direct rows use their own forecast. Exposed rows can reuse the forecast "
                         "of an exact input twin. Missing rows receive no twin score.",
                         metrics={"Direct": sum(direct), "Exposed donors": sum(donor),
                                  "No donor": sum(missing), "Exact errors": sum(exact_errors),
                                  "Winner mismatches": sum(winner_errors)},
                         plots=[_plot("Donor coverage and mismatches", keys,
                                      {"Direct": direct, "Twin": donor, "Missing": missing,
                                       "Scores differ": exact_errors, "Top differs": winner_errors})])
        restored = _forward(torch, run, model, batch, width, "the " + name + " restoration check")
        exact = torch.equal(restored.view(torch.int32), baseline.view(torch.int32))
        run.emit("restore" if exact else "fail", "Check restoration after " + name,
                 "Both original weight owners and table digests were verified. Compare every "
                 "restored FP32 logit byte against the unchanged batch.",
                 metrics={"Exact batch": int(exact)}, tags={"branch": scope})
        _need(exact, "Restored scores differ from the original batch. No further branches will run.")
    # The final forward itself must also leave the two vocabulary tables intact.
    current = (model.get_input_embeddings(), model.get_output_embeddings())
    _need(all(module is owner and module.weight is w and w._version == version and w.data_ptr() == pointer
              for module, owner, (w, version, pointer) in zip(current, owners, original, strict=True))
          and vocab.inspect(model) == parent, "Vocabulary drift after the verification forward.")
    missed = sum(row[s]["unflagged"] for row in rows.values() for s in _SCOPES)
    outside = sum(row["shared"]["both_outside"] for row in rows.values())
    held = bool(missed or coverage["exact_errors"] or coverage["winner_mismatches"])
    status = "held" if held else "verified"
    winners = {k: " → ".join((r["original"], r["forecast"], r["output_only"]["winner"],
                               r["shared"]["winner"])) for k, r in rows.items()}
    run.emit("decide", "Unexpected score differences" if held else "Both swaps restored exactly",
             "Rows show the original, two-column forecast, output-only and shared winners in order. "
             "An unflagged difference or a failed donor comparison holds the check. "
             "This compares predictions without accuracy labels.",
             metrics={"Unflagged differences": missed, "Shared disagreements outside pair": outside,
                      "Donor errors": coverage["exact_errors"], "Without donor": coverage["missing"]},
             tags={"decision": status, **winners})
    return status, {s: p.digest for s, p in patches.items()}, dict(tied=parent.tied, rows=rows, twins=coverage)


def _outputs(root, run_id, report):
    root = Path(root).resolve()
    _need(root.name and (not root.exists() or root.is_dir()), "Choose a dedicated display directory.")
    _need(run_id is None or (type(run_id) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", run_id)),
          "Use a short public run ID.")
    if run_id is not None:
        _need(not (root / (run_id + ".studio.jsonl")).exists()
              and not (root.with_name(root.name + ".swap-recipes") / run_id).exists(),
              "Choose an unused public run ID.")
    if report is not None:
        path = Path(report)
        _need(path.suffix.lower() == ".html" and path.parent.is_dir() and not path.exists()
              and not path.is_symlink(), "Choose a fresh .html file in an existing directory.")
    return root


def run_lab(model, tokenizer, *, tokens, prompts, root, run_id=None, show_tokens=False, report=None):
    """Compare two temporary swaps on a trusted loaded model. No implicit loading."""
    import torch

    _text(tokens, prompts, show_tokens)
    root = _outputs(root, run_id, report)
    with _dedicated(model), torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        a, b, batch = _prepare(torch, model, tokenizer, tokens, prompts)
        with Run(root, task="swap-lab", title="Does the input embedding change the winner?",
                 model="Local causal LM", actor="Script", kind="Local",
                 goal="Compare a two-column forecast with output-only and shared vocabulary swaps.",
                 run_id=run_id) as run:
            recipes = root.with_name(root.name + ".swap-recipes") / run.id
            recipes.parent.mkdir(mode=0o700, exist_ok=True)
            _need(not recipes.parent.is_symlink(), "Use a dedicated local recipe directory.")
            recipes.mkdir(mode=0o700)
            status, digests, summary = _exercise(torch, run, model, tokenizer, (a, b), batch,
                                                recipes, show_tokens)
    exported = None
    if report is not None:
        from .viewer import export

        # export() includes a whole directory. Limit it to this one verified stream.
        with TemporaryDirectory() as isolated:
            (Path(isolated) / run.path.name).write_bytes(run.path.read_bytes())
            exported = export(isolated, report)["sha256"]
    return dict(id=run.id, head=run.head, status=status, recipes=digests,
                report=exported, summary=summary)


def _bounded(path, limit):
    _need(path.is_file() and 0 < path.stat().st_size <= limit,
          "Missing or oversized local configuration, tokenizer or weight file.")
    return path.stat().st_size


def _configuration(path, limit=1 << 20):
    _bounded(path, limit)
    obj = parse(path.read_bytes())
    _need(type(obj) is dict and not set(obj).intersection(
        {"auto_map", "quantization_config", "configuration_files", "custom_pipelines"}),
        "Use a built-in local model without custom loaders or quantization.")
    return obj


def _preflight(folder):
    _need(folder.is_dir() and not (folder / "adapter_config.json").exists(),
          "Supply a local model directory without adapters.")
    config = _configuration(folder / "config.json")
    token_config = _configuration(folder / "tokenizer_config.json", 4 << 20)
    _bounded(folder / "tokenizer.json", 32 << 20)
    family = config.get("model_type")
    _need(family in _TYPES and token_config.get("tokenizer_class") in (
        None, "Qwen2Tokenizer", "Qwen2TokenizerFast", "GPTNeoXTokenizer", "GPTNeoXTokenizerFast"),
        "Only built-in GPT-NeoX and Qwen2 models and fast tokenizers are supported.")

    def size(name, maximum):
        n = config.get(name)
        _need(type(n) is int and 1 <= n <= maximum, "Unsupported model dimensions.")
        return n

    v = size("vocab_size", _MAX_VOCAB)
    h = size("hidden_size", 4096)
    layers = size("num_hidden_layers", 48)
    f = size("intermediate_size", 16384)
    heads = size("num_attention_heads", 64)
    size("max_position_embeddings", 131072)
    _need(h % heads == 0 and config.get("head_dim", h // heads) == h // heads
          and config.get("num_key_value_heads", heads) in range(1, heads + 1),
          "Unsupported attention dimensions.")
    blocks = layers * (4 * h * h + (3 if family == "qwen2" else 2) * h * f + 16 * h)
    _need(v * h <= _MAX_TABLE and 2 * v * h + blocks <= _MAX_PARAMS,
          "Model exceeds the two-billion-parameter lab budget.")
    single = folder / "model.safetensors"
    index = folder / "model.safetensors.index.json"
    _need(single.is_file() != index.is_file(), "Supply one safetensors checkpoint or one shard index.")
    names = {"model.safetensors"}
    mapping = None
    if index.is_file():
        mapping = _configuration(index, 4 << 20).get("weight_map")
        _need(type(mapping) is dict and mapping and all(
            type(name) is str and re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name)
            for name in mapping.values()), "Expected local safetensors shard names.")
        names = set(mapping.values())
    _need(len(names) <= 16 and sum(_bounded(folder / n, 8 << 30) for n in names) <= 8 << 30,
          "Checkpoint exceeds 16 shards or 8 GiB.")
    # Inspect only metadata before dispatching the built-in loader. A small
    # on-disk dtype can expand substantially when materialized in FP32.
    from safetensors import safe_open

    found = {}
    elements = 0
    for name in names:
        path = folder / name
        with path.open("rb") as f:
            _need(0 < int.from_bytes(f.read(8), "little") <= 8 << 20,
                  "Invalid or oversized safetensors header.")
        with safe_open(path, framework="numpy") as file:
            for key in file.keys():
                _need(key not in found and len(found) < 16384, "Duplicate or excessive checkpoint tensors.")
                found[key] = name
                elements += math.prod(file.get_slice(key).get_shape())
                _need(elements <= _MAX_PARAMS, "Checkpoint exceeds the tensor element limit.")
    _need(elements and (mapping is None or mapping == found), "Empty checkpoint or inconsistent shard index.")


def load_local(model_dir):
    """Load only a trusted local, bounded GPT-NeoX or Qwen2 safetensors snapshot."""
    folder = Path(model_dir).resolve()
    _preflight(folder)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(str(folder), use_fast=True, **options)
    _need(tokenizer.is_fast, "Use a built-in fast tokenizer.")
    with torch.device("cpu"), torch.no_grad():
        model, info = AutoModelForCausalLM.from_pretrained(
            str(folder), dtype=torch.float32, use_safetensors=True, attn_implementation="eager",
            output_loading_info=True, **options)
    _need(not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")),
          "Local checkpoint did not load completely.")
    return model.eval(), tokenizer


def add_arguments(parser):
    parser.add_argument("--model-dir", type=Path, required=True, help="local GPT-NeoX or Qwen2 safetensors snapshot")
    parser.add_argument("--token", action="append", required=True, help="repeat twice, preserving leading spaces")
    parser.add_argument("--prompt", action="append", required=True, help="repeat for 1–32 short public prompts")
    parser.add_argument("--root", required=True, type=Path, help="dedicated public Open Weight Harness directory")
    parser.add_argument("--run-id", help="optional public ID for the new stream")
    parser.add_argument("--report", type=Path, help="also create this run's self-contained .html report")
    parser.add_argument("--show-tokens", action="store_true", help="publish decoded winning tokens on trusted public text")
    return parser


def execute(args):
    try:
        _text(args.token, args.prompt, args.show_tokens)
        _outputs(args.root, args.run_id, args.report)
        model, tokenizer = load_local(args.model_dir)
        return run_lab(model, tokenizer, tokens=args.token, prompts=args.prompt, root=args.root,
                       run_id=args.run_id, show_tokens=args.show_tokens, report=args.report)
    except LabError:
        raise
    except ImportError:
        raise LabError("The disk loader requires local PyTorch and Transformers packages.") from None
    except Exception:
        raise LabError("Swap lab failed. Check the local snapshot, runtime and fresh output names.") from None


def main(argv=None):
    parser = add_arguments(argparse.ArgumentParser(description=__doc__))
    try:
        result = execute(parser.parse_args(argv))
    except LabError as exc:
        print(canonical({"error": str(exc)}).decode(), file=sys.stderr)
        return 2
    print(canonical(result).decode())
    return int(result["status"] == "held")


if __name__ == "__main__":
    sys.exit(main())
