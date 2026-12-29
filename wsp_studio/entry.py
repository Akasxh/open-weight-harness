"""Open Weight Harness command catalog and local tool dispatcher."""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import sys

from . import cli
from .record import canonical
from .version import VERSION

EXTRA={
    "study":("study_cli","Run a controlled study with a script or agent and replay its decisions."),
    "desk":("desk","Create offline score comparison pages."),
    "tokens":("token_lab","Compare token ranks, scores and ties."),
    "pipeline":("pipeline_lab","Check how preprocessing changes a classifier after removing rows."),
    "example":("watch_example","Run a scripted classifier edit with a protected case."),
    "scores":("score_tables","Match scores by case and class and flag lost hits."),
    "digits":("digit_demo","Inspect a verified classifier deletion on handwritten digits."),
    "dual":("dual","Run the same rollback task on two local checkpoints and compare decisions."),
    "tags":("tag_lab","Build eight verified routing versions and inspect selective rollbacks."),
    "mcp":("mcp_bridge","Connect a stdio agent to a study, review, classifier or removal session."),
    "scope":("scope_lab","Check proposed unlearning IDs against a private operator grant before a refit."),
    "compile":("write_lab","Compile final MLP edits, test fresh paraphrases and check every saved patch."),
    "checkpoints":("checkpoints","Verify local model files and resolve a named checkpoint."),
    "forecast":("forecast_lab","Compare six rank-one forecasts with measured Qwen2 edits."),
    "heads":("head_lab","Ablate selected attention heads and replay six patches."),
    "solve":("linear_lab","Search for a verified one- or two-cell repair on a small classifier."),
    "withdrawal":("withdrawal_lab","Compare six replacements after withdrawing additions by ID."),
    **cli.EXTRA,
}
GUIDE=(
    ("study","Run a study with an agent","owh study run repair first-run",
     "Try repair, patch, heads, unlearn or pythia. Use owh study list for controls and owh study check to replay."),
    cli.GUIDE[0],
    ("desk","Compare edits against one baseline","owh desk score-desk",
     "Open score-desk/Start.html. No server required. Inspect protected losses or check one label."),
    ("example","Run a scripted classifier edit","owh example first-edit --watch",
     "A Python callback revises an edit after a protected loss. No model calls."),
    ("pipeline","Audit model unlearning through fitted preprocessing","owh pipeline sample fruit.csv",
     "Then pipeline run fruit.csv review. Check learned statistics, raw weights, individual predictions and losses."),
    ("tokens","Check the highest scoring token after an edit","owh tokens sample demo",
     "Then tokens compare demo/before.json demo/after.json review. Check pair gains, ties and changed protected answers."),
    ("scores","Audit changed predictions on your own model","owh scores sample example",
     "Compare class scores before and after an edit. Align CSV rows and columns. Flag ties and protected losses."),
    ("digits","Inspect classifier unlearning on handwritten digits","owh digits source",
     "Supply the public UCI archive to digits run INPUT.zip OUTPUT. Inspect changed predictions and pixel weights."),
    ("dual","Compare two models in parallel","owh dual run --help",
     "Use the tags sample, supply two different local snapshots and add --parallel --watch."),
    ("tags","Roll back several weight edits while preserving other answers","owh tags sample case.json",
     "Use tags run case.json out --model-dir SNAPSHOT --watch. Compare eight saved versions and check fresh messages."),
    ("scope","Review a model unlearning request","owh scope sample case.json",
     "Preview the records with scope preview case.json. Require a separate operator grant before a refit."),
    ("mcp","Connect an agent through MCP","owh mcp --help",
     "Choose one profile. Run a study, review traces, edit a classifier or propose a removal."),
    ("compile","Write a new answer and test transfer","owh compile sample cases",
     "Then compile run cases review --model-dir SNAPSHOT --watch. A local Qwen2, eight methods, disjoint transfer checks."),
    ("solve","Repair a tiny classifier without an editor","owh solve task.json solved",
     "First run owh host-sample task.json. Verified regrade and inverse patch."),
    ("withdrawal","Compare six model unlearning strategies","owh withdrawal sample museum.json",
     "Then withdrawal run museum.json comparison. Check losses against rollback and the full classifier."),
    ("heads","Find and test sensitive attention heads","owh heads sample pairs.json",
     "Run heads run pairs.json results --model-dir SNAPSHOT on a local GPT-NeoX or Qwen2 decoder."),
    ("checkpoints","Locate and verify local models","owh checkpoints --verify",
     "Add a model name and --path to print its verified directory or GGUF file. Never downloads."),
    ("forecast","Predict regressions from a rank-one edit","owh forecast sample edits.json",
     "Run forecast run edits.json review --model-dir SNAPSHOT. Uses a local Qwen2 and replays all six."),
    ("schema","Constrain local editor responses","owh editor --help",
     "Optional --schema and --brief for Qwen3. Computed proposals can still fail."),
    *cli.GUIDE[1:],
)


def search_text(key, title, command, scope):
    """The browser and CLI share one task catalog and vocabulary."""
    synonyms = {
        "study": "experiment template agent harness mechanistic interpretability activation patching unlearning",
        "pipeline": "csv scaler standardizer fitted features",
        "text": "csv rows document classifier", "removal": "numpy npz fixed features rows",
        "scores": "csv paired regression labels", "tokens": "logits argmax greedy top token vocabulary",
        "scope": "authorization approval consent", "heads": "mechanistic interpretability ablation",
        "merge": "combine composition", "stats": "svd matrix singular spectrum",
        "inspect": "safetensors slice parameters", "compress": "pruning quantization low rank",
        "dual": "transfer", "circuit": "mechanistic interpretability localization",
    }
    terms = [key, title, command, scope, synonyms.get(key, "")]
    if key in {"pipeline", "text", "removal", "digits", "memory", "scope", "forgetting", "withdrawal"}:
        terms.append("remove removal delete deletion withdraw forget unlearn unlearning")
    return " ".join(terms).casefold().strip()


def guide(args):
    p=argparse.ArgumentParser(prog="owh guide",description="Find a task and the first command.")
    p.add_argument("term",nargs="?",help="Filter by topic or command, e.g. unlearning")
    p.add_argument("--json",action="store_true",help="Return machine-readable entries")
    opts=p.parse_args(args)
    words=(opts.term or "").casefold().split()
    rows=[dict(id=i,task=t,command=c,scope=s) for i,t,c,s in GUIDE
          if all(word in search_text(i,t,c,s) for word in words)]
    if not rows:
        p.error("no match, use owh guide for the full list")
    if opts.json:
        print(canonical(rows).decode())
    else:
        print("Open Weight Harness "+VERSION+"\n")
        for row in rows:
            print("{task}\n  {command}\n  {scope}\n".format(**row))
        print("Use fresh output names. Keep original data private. "
              "A refit check cannot certify erasure from a language model.")
    return 0


def actor(args):
    from . import editor
    if not any(f in args for f in ("--schema","--brief","-h","--help")):
        return editor.main(args)
    parser=editor._Parser(prog="owh editor",allow_abbrev=False,
                          description="Run a bounded public task with a local model or JSON client.")
    parser.add_argument("task",type=Path)
    parser.add_argument("out",type=Path,help="new private session directory")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stdio",action="store_true",help="one JSON line per turn, original packet only")
    mode.add_argument("--llama-bin",type=Path,help="trusted local llama.cpp executable directory")
    parser.add_argument("--gguf",type=Path,help="trusted Qwen3 GGUF v3 checkpoint")
    parser.add_argument("--brief",action="store_true",help="local only, plain text and a fixed response prefix")
    parser.add_argument("--schema",action="store_true",help="local only, constrain output syntax with GBNF")
    parser.add_argument("--timeout",type=int,default=120,help="one deadline per call in seconds, 1 to 900")
    parser.add_argument("--watch",action="store_true",help="open the local read-only observer")
    opts=parser.parse_args(args)
    if opts.stdio or not opts.gguf or not 1<=opts.timeout<=900:
        parser.error("local arguments required")
    try:
        if opts.brief:
            from .operator_prompt import OperatorActor as Actor
        else:
            from .structured import StructuredActor as Actor
        variant="schema" if opts.schema else "plain"
        with Actor(opts.llama_bin,opts.gguf,variant=variant,timeout=opts.timeout) as local:
            r=editor.run(opts.task,opts.out,local,source="local",watch=opts.watch)
        info={k:r[k] for k in ("decision","failure","calls","trials","host_id","actor_id")}
        print(canonical(dict(info,decoder=variant,brief=opts.brief)).decode())
        return int(r["decision"]!="saved")
    except (Exception,KeyboardInterrupt):
        print("Editor setup or recording failed. Withhold any artifacts.",file=sys.stderr)
        return 2


def tasks():
    # Start from the stable core command manifest. Do not start a model for discovery.
    core=cli.core
    listing=core.execute(core.parser().parse_args(["tasks"]))
    listing.update(version=VERSION,desk=["offline"],example=["watch"],guide="guide --json",editor=["stdio","llama-bin","brief","schema"],
                   mcp=["manifest","review","edit","scope","study"],scope=["sample","preview","authorize","run","check"],
                   watch="watch --root display",solve=["cells","watch","check"],
                   withdrawal=["sample","run","check"],text=["sample","tour","run","check","predict"],
                   removal=["tour","run","check"],memory=["sample","run","check","predict"],
                   heads=["sample","run","watch"],forecast=["sample","run","check","watch"],
                   checkpoints=["verify","path","location"],compile=["sample","run","check","watch"],
                   tokens=["sample","compare","check"],pipeline=["sample","run","check","watch"],
                   study=["list","sample","plan","run","status","check","compare","stdio","watch"],
                   scores=["sample","fail-on-loss","out","provenance","before-checkpoint",
                           "after-checkpoint","evaluator-revision"],digits=["source","run","check"],
                   dual=["run","check","parallel","watch"],
                   tags=["sample","run","check","resolve","watch"],
                   language_model=["swap-lab","memory","heads","forecast","compile","tags","dual"])
    listing["optional_torch"].extend(["vocabulary","swap_lab","head_probe","head_edit","head_lab",
                                     "rank_patch","down_probe","forecast","forecast_lab",
                                     "writes","last_probe","last_patch","write_lab","tag_trials","tag_lab","dual"])
    listing["python"].extend(["twins","text_lab","removal","choices","host","agent","editor","local_editor",
                              "memory","withdrawal","parallel","linear_search","linear_lab","retain_heads",
                              "withdrawal_lab","structured","operator_prompt","head_rank","head_plot",
                              "checkpoints","interference","forecast_plot","menu","menu_actor",
                              "ray_fit","ray_rivals","write_score","write_plot","snapshot","edit_desk",
                              "scope","scope_actor","scope_refit","scope_case","scope_desk","scope_lab",
                              "scope_plot","scope_compare","mcp_bridge","study_desk","tag_plot","tag_patch","tag_routes","tag_sample","dual_plot",
                              "impact","score_tables","digit_data","digit_demo","digit_plot",
                              "token_audit","token_lab","token_plot",
                              "pipeline","pipeline_input","pipeline_lab","pipeline_plot","watch_example",
                              "study","study_view","study_repair","study_patch","matched_heads","study_unlearn","study_pythia"])
    print(canonical(listing).decode())
    return 0


def unlearn():
    if sys.argv[1:]==["--version"]:
        print(VERSION)
        return 0
    from .removal import main as remove
    return remove()


def main():
    args=sys.argv[1:]
    if not args or args[0]=="guide":
        return guide(args[1:])
    if args in (["-h"],["--help"]):
        print("Open Weight Harness "+VERSION)
        print("owh guide [term] [--json]   Find a task or workflow.\n")
        for name,(_,detail) in EXTRA.items():
            print(f"owh {name:<12} {detail}")
        print()
        cli.core.parser().print_help()
        return 0
    if args==["--version"]:
        print(VERSION)
        return 0
    if args==["tasks"]:
        return tasks()
    if args[0]=="editor":
        return actor(args[1:])
    if args[0] in EXTRA:
        return import_module("."+EXTRA[args[0]][0],__package__).main(args[1:])
    return cli.main()


if __name__=="__main__":
    sys.exit(main())
