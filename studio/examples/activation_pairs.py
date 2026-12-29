"""Capture real CPU activations, run a patch study and check the saved logits."""
import argparse
import json
from math import fsum
from pathlib import Path

import torch
from torch import nn

from open_weight_harness import Study
from wsp_studio.torch_sites import Edit, Site, trace


class Sensors(nn.Module):
    """Two tokens encode two sensors. Predict one of three classes at the last token."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.tensor([
            [3, 0, 1, 0], [0, 0, -1, 0], [4, 0, 2, 0], [0, 0, -2, 0],
            [0, 3, 0, 1], [0, 0, 0, -1], [0, 4, 0, 2], [0, 0, 0, -2],
        ], dtype=torch.float64))
        self.readout = nn.Linear(4, 3, dtype=torch.float64)
        with torch.no_grad():
            self.readout.weight.copy_(torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, .25, .25]]))
            self.readout.bias.copy_(torch.tensor([-5, 0, -3]))

    def forward(self, input_ids):
        hidden = self.embedding(input_ids).cumsum(dim=1)
        return self.readout(hidden)[:, -1]


# Each assignment fixes its split, template and aligned clean/corrupt token IDs.
PAIRS = [
    ("d1", "discovery", "equal", [0, 4], [1, 5]),
    ("d2", "discovery", "equal", [2, 6], [3, 7]),
    ("t1", "transfer", "left-higher", [2, 4], [3, 5]),
    ("t2", "transfer", "right-higher", [0, 6], [1, 7]),
]
SITES = {"A": [0], "B": [1], "control": [2, 3]}


def capture(model, pair):
    key, split, template, clean, corrupt = pair
    if not clean or len(clean) != len(corrupt):
        raise ValueError("Each pair needs aligned, unpadded token lists")
    batches = {"clean": torch.tensor([clean]), "corrupt": torch.tensor([corrupt])}

    def run(side, edit=None):
        return trace(model, {"input_ids": batches[side]}, {"h": Site("readout", "input")},
                     row_ids=[key], edit=edit)

    base = {side: run(side) for side in batches}
    vectors = {side: t.states["h"][0, -1].tolist() for side, t in base.items()}
    case = dict(id=key, split=split, template=template, target=0, foil=1, **vectors)
    return case, batches, base, run


def check_live(model, output, case, batches, base, run):
    """Compare each live forward with the exported linear layer, then recheck both originals."""
    a, b, control = SITES["A"], SITES["B"], SITES["control"]
    groups = {"A": a, "B": b, "AB": a + b, "control_A": control[:len(a)],
              "control_B": control[len(a):], "control_AB": control}
    observed = {}

    def check(path, x, logits):
        expected = [fsum(w * h for w, h in zip(row, x, strict=True)) + bias
                    for row, bias in zip(output["weight"], output["bias"], strict=True)]
        if logits[0].tolist() != expected:
            raise ValueError(f"Exported readout disagrees on {case['id']} {path}")
        observed[path] = expected

    for side, donor, direction in (("corrupt", "clean", "restore"), ("clean", "corrupt", "noise")):
        check((side,), case[side], base[side].output)
        pos = [batches[side].shape[1] - 1]
        same = run(side, Edit("h", donor=base[side], positions=pos, features=groups["AB"]))
        check(("identity", side), case[side], same.output)
        for name, features in groups.items():
            edit = Edit("h", donor=base[donor], positions=pos, features=features,
                        allow_token_changes=True)
            patched = run(side, edit)
            mixed = case[side].copy()
            for i in features:
                mixed[i] = case[donor][i]
            check((direction, name), mixed, patched.output)
        torch.testing.assert_close(model(input_ids=batches[side]), base[side].output, rtol=0, atol=0)
    return observed


@torch.no_grad()
def run_study(model, pairs, root):
    """Run with an eager CPU classifier in eval mode and a fresh output path."""
    root = Path(root)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    output = dict(weight=model.readout.weight.tolist(), bias=model.readout.bias.tolist())
    captures = [capture(model, pair) for pair in pairs]
    cases = [case for case, *_ in captures]

    def measure(split):
        return {case["id"]: check_live(model, output, case, *live)
                for case, *live in captures if case["split"] == split}

    measured = measure("discovery")
    inputs = dict(sites=SITES, suffix=dict(kind="linear", output=output), cases=cases)
    study = Study.create(dict(template="patch", inputs=inputs), root)
    receipt = study.run()["receipt_sha256"]
    checked = Study.check(root, expected=receipt)
    result = json.loads((root / "result.json").read_text())["result"]

    # Only run live transfer patches after the discovery choice.
    if result["transfer"] is not None:
        measured.update(measure("transfer"))
    for split in ("discovery", "transfer"):
        if result[split] is None:
            continue
        for row in result[split]["rows"]:
            for path, expected in measured.pop(row["id"]).items():
                node = row
                for field in path:
                    node = node[field]
                if node["logits"] != expected:
                    raise ValueError(f"Study logits disagree on {row['id']} {path}")
    if measured:
        raise ValueError("Unmatched assignments")
    if any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        raise ValueError("Expected a dedicated model with no hooks left behind")
    torch.testing.assert_close(model.state_dict(), original, rtol=0, atol=0)
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="fresh private output directory")
    checked = run_study(Sensors().eval(), PAIRS, parser.parse_args().root)
    print(checked["summary"])
    print("Live logits and restored model checked. Receipt SHA-256", checked["receipt_sha256"])
