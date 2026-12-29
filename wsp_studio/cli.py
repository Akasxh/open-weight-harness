"""Task-oriented front door for Open Weight Harness. The original host CLI stays reproducible."""
from __future__ import annotations

import argparse
from importlib import import_module
import sys

from . import __main__ as core
from .record import canonical

# Only local subcommands. Import their optional dependencies when actually used.
EXTRA = {
    "editor": ("editor", "Ask a local Qwen3 GGUF or JSON client to edit a public classifier."),
    "watch": ("parallel", "Track active runs on one dashboard and pin an experiment."),
    "memory": ("withdrawal", "Withdraw examples from a new supervised language model output patch."),
    "text": ("text_lab", "Classify CSV text, remove training rows and verify the saved model."),
    "removal": ("removal", "Remove fixed-feature training rows and check the retained-only refit."),
    "swap-lab": ("swap_lab", "Compare shared and output-only swaps on a local causal language model."),
}
# Key, human task, where to start, scope of the result.
GUIDE = (
    ("watch", "Watch an edit live", "owh tour walk --watch", "Scripted, local, no downloads"),
    ("editor", "Connect an editor", "owh editor --help", "Local Qwen3 or JSON actor, public classifier and verifier"),
    ("parallel", "Monitor concurrent runs", "owh watch --root display --port 0", "Local live dashboard, choose a display folder"),
    ("memory", "Remove examples from an added output patch", "owh memory sample routes.json", "Unlearning for a new output patch only. Compare with a fresh fit."),
    ("text", "Text classifier unlearning", "owh text tour text-demo", "Hashed features, retained-only ridge check"),
    ("removal", "Unlearning with fixed features", "owh removal tour ridge-demo", "NumPy features, verified export or hold"),
    ("forgetting", "Evaluate forgetting and retention", "owh demo unlearn --root eval --html eval.html", "Synthetic training examples"),
    ("host", "Create a classifier task for an agent", "owh host-sample task.json", "Public linear head, sparse writes, JSONL"),
    ("trace", "Follow a running session", "owh view --root display --port 0", "Local operator events only"),
    ("models", "Check local checkpoints", "owh models --verify", "Hashes only, paths stay local"),
    ("inspect", "Inspect a large safetensors file", "owh inventory FILE", "Use owh slice for a read-only tensor window"),
    ("analyze", "Analyze predictions and interactions", "owh analyze --help", "Complete assignment IDs, including losses"),
    ("stats", "Inspect weights and singular values", "owh stats FILE TENSOR --spectrum 4", "Bounded arrays"),
    ("edit", "Edit or restore a small checkpoint", "owh edit --help", "New patches, apply, diff and revert"),
    ("vocabulary", "Diagnose a shared embedding", "owh swap-lab --help", "Optional local Torch and Transformers"),
    ("circuit", "Locate and repair a fault", "owh demo circuit --root signals --html signals.html", "Scripted intervention and weight repair"),
    ("merge", "Compose edits and test interference", "owh demo merge --root mix --html mix.html", "Example with protected cases"),
    ("compress", "Prune, quantize or truncate", "owh demo compress --root size --html size.html", "Dense simulations, no speed claim"),
    ("verify", "Check a receipt", "owh verify --root display", "Use --id and trusted --head for a pinned check"),
    ("export", "Share a local replay", "owh report --root display run.html", "Review all embedded data before sharing"),
)


def guide(argv):
    p=argparse.ArgumentParser(prog="owh guide",description="Pick a local task by name.")
    p.add_argument("term",nargs="?",help="Search for a task or operation")
    p.add_argument("--json",action="store_true",help="Machine-readable list")
    a=p.parse_args(argv)
    selected=[r for r in GUIDE if not a.term or a.term.casefold() in " ".join(r).casefold()]
    if not selected:
        p.error("no match, use owh guide for all tasks")
    if a.json:
        print(canonical([dict(id=i,task=t,command=c,scope=s) for i,t,c,s in selected]).decode())
        return 0
    print("Open Weight Harness\n")
    for key, title, command, scope in selected:
        print(f"{title}  ·  {scope}\n  {command}\n")
    print("Use fresh output folders. FILE and TENSOR stand for your local names.")
    print("Removal retains source data privately. It cannot certify erasure from a language model.")
    return 0


def main():
    argv=sys.argv[1:]
    if not argv or argv[0]=="guide":
        return guide(argv[1:])
    name=argv[0]
    if name in EXTRA:
        module=import_module("."+EXTRA[name][0],__package__)
        return module.main(argv[1:])
    if argv in (["-h"],["--help"]):
        print("owh guide [term] [--json]   Find a task and its first command.\n")
        for key, (_,desc) in EXTRA.items():
            print(f"owh {key:<10} {desc}")
        print("\nRun each command with --help for its full arguments.\n")
        core.parser().print_help()
        return 0
    if argv==["tasks"]:
        menu=core.execute(core.parser().parse_args(argv))
        menu.update(guide="guide --json", editor=["stdio","llama-bin"], watch="watch --root display", text=["sample","tour","run","check","predict"],
                    removal=["tour","run","check"], language_model=["swap-lab","memory"],
                    memory=["sample","run","check","predict"])
        menu["optional_torch"].extend(["vocabulary","swap_lab"])
        menu["python"].extend(["twins","text_lab","removal","choices","host","agent","editor","local_editor","memory","withdrawal","parallel"])
        print(canonical(menu).decode())
        return 0
    return core.main()


if __name__=="__main__":
    sys.exit(main())
