"""Offline, forward-only Pythia-70m for CPU workers. Use owh.bench.flipped for rollback."""
from hashlib import sha256
from math import erf, sqrt
from pathlib import Path

import numpy as np
from huggingface_hub.constants import HF_HUB_CACHE
from safetensors.numpy import load
from tokenizers import Tokenizer

MAX_TOKENS = 128
_ERF = np.vectorize(erf, otypes=[np.float32])


def _checked(path, expected):
    if not path.is_file() or path.stat().st_size > 512 * 1024**2:
        raise ValueError(f"expected a regular checkpoint file up to 512 MiB: {path.name}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected checkpoint file {path.name}")
    return data


def _norm(x, weights, name):
    centered = x - x.mean(axis=-1, keepdims=True)
    scale = np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
    return (centered / scale) * weights[name + ".weight"] + weights[name + ".bias"]


def _linear(x, weights, name):
    return x @ weights[name + ".weight"].T + weights[name + ".bias"]


def _gelu(x):
    return (0.5 * x) * (1 + _ERF(x / sqrt(2)))


def _attention(qkv):
    n = len(qkv)
    # NeoX interleaves QKV by head. Rotate the first quarter of each head.
    q, k, v = qkv.reshape(n, 8, 3, 64).transpose(2, 1, 0, 3)
    freq = 1 / (10000 ** (np.arange(8, dtype=np.float32) / 8))
    angle = np.arange(n, dtype=np.float32)[:, None] * freq
    cos, sin = np.cos(angle), np.sin(angle)
    for x in (q, k):
        a, b = x[..., :8], x[..., 8:16]
        a[:], b[:] = a * cos - b * sin, b * cos + a * sin
    scores = (q @ k.swapaxes(-2, -1)) / 8
    scores[:, np.triu(np.ones((n, n), dtype=bool), 1)] = -np.inf
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return (probabilities @ v).transpose(1, 0, 2).reshape(n, 512)


class Lightweight:
    revision = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"

    def __init__(self, *, snapshot=None):
        """An explicit snapshot directory replaces cache discovery. All pins still apply."""
        if snapshot is None:
            cache = Path(HF_HUB_CACHE) / "models--EleutherAI--pythia-70m" / "snapshots" / self.revision
        else:
            if not isinstance(snapshot, (str, Path)) or not str(snapshot).strip():
                raise ValueError("expected a local snapshot directory")
            cache = Path(snapshot).expanduser()
        _checked(cache / "config.json", "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43")
        self.tokenizer = Tokenizer.from_buffer(_checked(
            cache / "tokenizer.json", "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"))
        tensors = load(_checked(
            cache / "model.safetensors", "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"))
        self.weights = {k: v.astype(np.float32) for k, v in tensors.items()
                        if k.endswith((".weight", ".bias")) and not k.endswith(".attention.bias")}
        self.down = [self.weights[f"gpt_neox.layers.{i}.mlp.dense_4h_to_h.weight"] for i in range(6)]

    def digest(self):
        h = sha256()
        for matrix in self.down:
            h.update(matrix)
        return h.hexdigest()

    def flip(self, pair):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("expected a group and starting column")
        group, j = pair
        if type(group) is not int or group not in range(48) or type(j) is not int or j not in range(255):
            raise ValueError("invalid pair")
        layer, section = divmod(group, 8)
        start = section * 256 + j
        columns = self.down[layer][:, start:start + 2]
        columns[:] = columns[:, ::-1].copy()

    def trace(self, prompt, *, return_hidden=False):
        """Return logits, six post-GELU arrays and optionally the final normalized vector."""
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("expected a nonempty text prompt")
        ids = self.tokenizer.encode(prompt).ids
        if not 1 <= len(ids) <= MAX_TOKENS:
            raise ValueError(f"expected 1–{MAX_TOKENS} tokens")
        w = self.weights
        x = w["gpt_neox.embed_in.weight"][ids]
        activations = []
        for i in range(6):
            base = f"gpt_neox.layers.{i}."
            a = _norm(x, w, base + "input_layernorm")
            qkv = _linear(a, w, base + "attention.query_key_value")
            attn = _linear(_attention(qkv), w, base + "attention.dense")
            m = _norm(x, w, base + "post_attention_layernorm")
            active = _gelu(_linear(m, w, base + "mlp.dense_h_to_4h"))
            activations.append(active)
            x = _linear(active, w, base + "mlp.dense_4h_to_h") + attn + x
        hidden = _norm(x[-1], w, "gpt_neox.final_layer_norm")
        logits = w["embed_out.weight"] @ hidden
        if not np.isfinite(logits).all():
            raise ValueError("non-finite logits")
        if return_hidden:
            return logits, np.stack(activations), hidden
        return logits, np.stack(activations)

    def logits(self, prompts: list[str]):
        # shortcut: unpadded independent passes for short diagnostics. Revalidate before batching.
        if not isinstance(prompts, list) or not prompts:
            raise ValueError("expected a nonempty list of prompts")
        return np.stack([self.trace(prompt)[0] for prompt in prompts])

    def predict(self, prompts: list[str]):
        return self.logits(prompts).argmax(axis=1).tolist()
