"""Adapters for the Open Weight Harness SDK and provider-neutral JSON events."""
from __future__ import annotations

from contextlib import contextmanager
from .record import Run, inspect_run, tally


def receipt(run):
    return {"id":run.id,"head":run.head,"steps":run.step}


def dispatch(root, request):
    """One typed request. No shell, dynamic imports, registration of callbacks or model access."""
    if type(request) is not dict:
        raise ValueError("expected a JSON object")
    request = request.copy()
    op = request.pop("op",None)
    if op == "open":
        allowed = {"task","title","model","actor","goal","run_id"}
        if not allowed - {"run_id"} <= request.keys() <= allowed:
            raise ValueError("open needs task, title, model, actor, goal and optional run_id")
        return receipt(Run(root,kind="Self-reported",**request))
    if op == "read" and request.keys() == {"id"}:
        return inspect_run(root,request["id"])
    if op == "tally" and request.keys() == {"pairs","expected"}:
        if type(request["expected"]) is not dict or not request["expected"]:
            raise ValueError("supply a nonempty expected assignment manifest")
        return tally(**request)
    if op in ("emit","finish","fail"):
        if not {"id","head"} <= request.keys():
            raise ValueError("expected id and previous head")
        run = Run.attach(root,request.pop("id"),expected=request.pop("head"))
        if op == "emit":
            event = request.get("event")
            allowed = {"action","title","note","metrics","cost","changes","plots","pairs","tags","expected"}
            if (request.keys() != {"event"} or type(event) is not dict or
                    not {"action","title"} <= event.keys() <= allowed):
                raise ValueError("emit requires an event with action and title")
            if event.get("pairs") and not event.get("expected"):
                raise ValueError("include expected assignment IDs and groups for every paired observation")
            run.emit(**event)
        else:
            if request:
                raise ValueError("unexpected terminal fields")
            run.finish(failed=op=="fail")
        return receipt(run)
    raise ValueError("expected open, emit, finish, fail, read or tally")


class ObservedSession:
    """Wrap a trusted wsp.Session without changing ledger or access rules.

    It never loads a model, emits prompt text or decodes a prediction itself.
    Set detail=True only when layer summaries and token IDs may be displayed.
    """
    def __init__(self, session, run, *, detail=False):
        self.session, self.run, self.detail = session, run, detail

    @staticmethod
    def _label(c):
        return f"layer.{c.layer}.mlp_out.column.{c.column}"

    @staticmethod
    def _account(old,new):
        return {k:new[k]-old[k] for k in
                ("logical_examples","executed_examples","forwards_started","failed_calls")}

    def _observe(self, column, prompt, op):
        import numpy as np
        from .tensors import heatmap
        start = self.session.state()
        self.run.emit("propose", "Request a " + op, "The SDK checks the site, prompt length and ledger.",
                      tags={"site":self._label(column),"parent":start["editable_digest"]})
        try:
            out = getattr(self.session,op)(column,prompt)
        except Exception:
            end = self.session.state()
            self.run.emit("fail","Probe ended without a usable result",
                          "Review the ledger. Do not replay an unresolved reservation.",
                          cost=self._account(start,end), tags={"state":end["editable_digest"]})
            raise
        end = self.session.state()
        if start["editable_digest"] != end["editable_digest"]:
            self.run.emit("fail","Unexpected model state",cost=self._account(start,end))
            raise RuntimeError("session state changed after probe")
        costs = self._account(start,end)
        cached = costs["forwards_started"] == 0
        tags = {"site":self._label(column),"parent":start["editable_digest"],
                "execution":"cached" if cached else "measured",
                "request":out["request_sha256"],"revision":start["revision"]}
        plots = []
        obs = out if op == "trace" else out["before"]
        metrics = {"Ledger reserved":end["ledger_used"],"Limit":end["limit"]}
        if self.detail:
            tags["before token ID"] = str(obs["token_id"])
            plots = [heatmap("Post-GELU activation by position",np.asarray([obs["activations"]]),
                             y=[str(column.column)],cols=64,reduction="peak")]
        if op == "compare":
            tags.update({"candidate":out["after"]["editable_digest"],
                         "winner changed":str(out["greedy_changed"])})
            metrics["Original winner logit change"] = out["logit_delta"]
            if self.detail:
                tags["after token ID"] = str(out["after"]["token_id"])
            note = ("After minus before for the original winning token. A new winner alone says "
                    "nothing about correctness. The probed activation is upstream of this swap.")
        else:
            note = "Single-site activation trace. Token labels and prompt text are omitted."
        self.run.emit("inspect", "Read cached observation" if cached else "Measure " + op,
                      note, metrics=metrics, cost=costs, tags=tags, plots=plots)
        if op == "compare" and not cached:
            self.run.emit("restore", "Check the original column state",
                          "The SDK verified restoration of the immediate parent.",
                          tags={"restored":end["editable_digest"]})
        return out

    def trace(self, column, prompt):
        return self._observe(column,prompt,"trace")

    def compare(self, column, prompt):
        return self._observe(column,prompt,"compare")

    @contextmanager
    def branch(self,column):
        """Record the actual changed pair and verify exactly the incoming parent on exit."""
        import numpy as np
        from .tensors import change, delta_heatmap
        peer = type(column)(column.layer,column.column+1)
        parent = self.session.state()["editable_digest"]
        def pair():
            return np.column_stack([self.session.weights(c) for c in (column,peer)])
        before = pair()
        entered = False
        try:
            with self.session.branch(column):
                entered = True
                after = pair()
                tags = {"parent":parent,"branch":self.session.state()["editable_digest"],
                        "left":self._label(column),"right":self._label(peer)}
                details = {}
                if self.detail:
                    details["changes"] = [change(f"layer.{column.layer}.mlp_out.columns.{column.column}-{peer.column}",before,after)]
                    details["plots"] = [delta_heatmap("Both swapped columns · signed peak by row block",
                                        before,after,x=[str(column.column),str(peer.column)])]
                self.run.emit("edit","Swap two adjacent columns",
                              "This is a reversible in-memory branch.",tags=tags,**details)
                yield self
        finally:
            if entered:
                restored = self.session.state()["editable_digest"]
                if restored != parent:
                    self.run.emit("fail","Restoration digest mismatch")
                    raise RuntimeError("unverified branch restoration")
                self.run.emit("restore","Return to immediate parent",tags={"restored":restored})
