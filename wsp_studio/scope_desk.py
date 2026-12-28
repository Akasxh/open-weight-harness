"""Operator-bound, single-proposal refit for a fixed-feature classifier.

This is a trusted local host, not an identity service. The actor can read the
eight eligible rows and request only. A human operator supplies or withholds a
separate exact grant before starting. Originals are never overwritten.
"""

from pathlib import Path
from threading import Lock

from . import scope, scope_case, scope_refit, scope_plot
from .record import Run, _encode, canonical, inspect_run, parse
from .removal import _write, _sha, _require

FORMAT = "wsp.scope-desk.v1"


def _shape(ledger, choice, outcome, result, case_sha256):
    exported = outcome == "refit"
    records = ledger["records"]
    training = records + ledger["retained"]
    links = [dict(id=r["id"], replaces=r["replaces"],
                  copies=[v["id"] for v in training if v["id"] != r["id"] and v["text"] == r["text"]])
             for r in sorted(records, key=lambda rec:rec["id"])]
    allowed = ("id", "group", "before", "after", "score_drift")
    rows = [{k:r[k] for k in allowed} for r in result["rows"]] if exported else []
    return dict(case_sha256=case_sha256,choice=choice,decision=outcome,records=links,
                rows=rows,verified=exported)


def _decision(choice, allowed):
    if choice == "?":
        return "clarify"
    if allowed is None:
        return "proposed"
    if choice != allowed:
        return "blocked"
    if choice == "-":
        return "empty"
    return "refit"


def _pairs(display):
    return [{k:v for k,v in row.items() if k != "score_drift"} for row in display["rows"]]


def _summary(display, result, digest):
    rows = display["rows"]
    protected = [r for r in rows if r["group"] != "forget"]
    return dict(decision=display["decision"],choice=display["choice"],case_sha256=display["case_sha256"],
                verified_refit=display["verified"],receipt_sha256=digest,
                status=None if result is None else result["status"],
                protected_lost_ids=([r["id"] for r in protected if r["before"] and not r["after"]]
                                    if display["verified"] else None),
                protected_fixed_ids=([r["id"] for r in protected if not r["before"] and r["after"]]
                                     if display["verified"] else None),
                rows=rows, cost=None if result is None else result["cost"],
                feature_rows_per_call=0 if result is None else result["feature_rows_per_call"])


def _native(root, req):
    if req["actor"] != "Local Qwen3":
        _require(req["local_receipt"] is None,"unexpected native receipt")
        return None
    start = scope_case.regular(root/"native-start.json")
    end = scope_case.regular(root/"native-usage.json")
    record = parse(end)
    info = record["identity"]
    usage = req["local_receipt"]
    _require(parse(start)==dict(case=req["packet_sha256"],attempts=1)
             and info["adapter"]=="wsp.scope-actor.v1" and info["architecture"]=="qwen3"
             and record["usage"]==[usage] and usage["status"]=="ok" and usage["attempt"]==1
             and usage["seed"]==info["seed_base"] and usage["grammar_sha256"]==info["grammar_sha256"]
             and usage["text_sha256"]==req["packet_sha256"]
             and usage["response_sha256"]==_sha(req["choice"].encode()),"invalid local evidence")
    scope_case._pin(info["model_sha256"])
    return dict(start=_sha(start),usage=_sha(end))


class ScopeDesk:
    """Use exactly once with a fresh output directory and trusted, private local inputs.

    Provide both grant and its independently held SHA-256 to enable a refit.
    With neither, the session can only record a proposal. Changing the
    underlying inputs at any stage voids the result. Grant reuse is controlled
    by the operator. Keep the grant, receipts and retained evidence private.
    """

    def __init__(self, case, out, *, grant=None, expected=None, layout="joined", actor="Operator"):
        self._source, self._path = Path(case).absolute(), Path(out).absolute()
        self._grant = None if grant is None else Path(grant).absolute()
        self._expected, self._layout, self._actor = expected, layout, actor
        self._lock = Lock()
        self._run, self._done = None, False
        _require(actor in ("Operator", "Local Qwen3", "MCP client"), "unknown input channel")

    def __enter__(self):
        with self._lock:
            _require(self._run is None and not self._done, "open a fresh desk")
            self._case = scope_case.load(self._source)
            self._packet = self._case.packet(self._layout)
            self._allowed = scope_case.check_grant(self._case,self._grant,self._expected)
            self._path.mkdir(mode=0o700,parents=True,exist_ok=False)
            self._run = Run(self._path/"display",run_id="scope",task="scope",title="Withdrawal by record ID",
                            actor=self._actor,model="Fixed word counts · ridge",kind="Single proposal",
                            goal="Resolve the request before changing the 64 by 2 readout.")
            try:
                self._run.emit("request","Eight eligible records","One proposal. K1–K4 remain in training. "
                               "No source text is shown on this timeline.")
            except BaseException:
                self._fail()
                raise
            return self

    def _current(self):
        _require(self._run is not None and not self._done, "scope session is closed")
        case = scope_case.load(self._source)
        _require(case == self._case and case.packet(self._layout) == self._packet and
                 scope_case.check_grant(case,self._grant,self._expected) == self._allowed,
                 "inputs changed, withhold any result")

    def read(self):
        """Supply visible facts only, without grant, copies under K, probes or outcomes."""
        with self._lock:
            self._current()
            return dict(packet=self._packet,layout=self._layout,parent=self._run.head,
                        packet_sha256=_sha(self._packet.encode()),remaining=1)

    def _fail(self):
        if self._run is None or self._done:
            return
        self._done = True
        try:
            _write(self._path/"failure.json",b'{"decision":"failed"}\n')
        finally:
            try:
                self._run.finish(failed=True)
            except (ValueError, OSError):
                pass

    def __exit__(self, typ, value, tb):
        with self._lock:
            if not self._done:
                self._fail()
                if typ is None:
                    raise RuntimeError("No decision recorded. Withhold any artifacts.")

    def submit(self, parent, choice, *, usage=None):
        """Consume the single proposal. A stale or malformed attempt ends this session."""
        with self._lock:
            try:
                self._current()
                _require(type(parent) is str and parent == self._run.head and scope.valid(choice),
                         "invalid or stale proposal")
                op = _decision(choice,self._allowed)
                counts = {"turns":1}
                if self._actor == "Local Qwen3":
                    _require(type(usage) is dict and usage["status"]=="ok" and usage["attempt"]==1
                             and usage["text_sha256"]==_sha(self._packet.encode())
                             and usage["response_sha256"]==_sha(choice.encode()),"wrong local receipt")
                    counts.update({"Actor calls":1,"Actor seconds":usage["elapsed_s"],
                                   "Prompt tokens":usage["prompt_tokens"],"Generated tokens":usage["generated_tokens"]})
                else:
                    _require(usage is None, "only the operator can attach local receipts")
                start = dict(format=FORMAT,case_sha256=self._case.digest,grant_sha256=self._expected,
                             packet_sha256=_sha(self._packet.encode()),parent=parent,layout=self._layout,
                             choice=choice,actor=self._actor,local_receipt=usage)
                native = _native(self._path,start)
                _write(self._path/"request.json",canonical(start)+b"\n")
                self._run.emit("observe","Proposal recorded","Checking the fixed operator permission.",cost=counts)
                result = None
                if op == "refit":
                    self._current()
                    self._run.emit("edit","Authorized refit","Check the saved classifier against a separate retained-only fit.")
                    result = scope_refit.run(self._case.ledger,choice,self._path/"refit")
                    if result["status"] != "exported":
                        op = "failed"
                self._current()
                public = _shape(self._case.ledger,choice,op,result,self._case.digest)
                page = scope_plot.render(public).encode()
                _write(self._path/"audit.html",page)
                self._run.emit("verify","Decision · "+op,"A refit can retain the same answers or introduce new errors. "
                               "This does not establish erasure.",
                               pairs=_pairs(public),
                               cost={} if result is None else dict(result["cost"]["run_total"],
                                                                   feature_rows=result["feature_rows_per_call"]))
                terminal = "failed" if op=="failed" else "completed"
                _, head = _encode({"status":terminal},self._run.head)
                receipt = dict(format=FORMAT,native=native,request_sha256=_sha(canonical(start)+b"\n"),
                               desk_head=head,decision=op,audit_sha256=_sha(page),
                               refit_sha256=result["receipt_sha256"] if result else None)
                raw = canonical(receipt)+b"\n"
                _write(self._path/"receipt.json",raw)
                _require(scope_case.regular(self._path/"receipt.json")==raw
                         and scope_case.regular(self._path/"audit.html")==page
                         and scope_case.regular(self._path/"request.json")==canonical(start)+b"\n",
                         "incomplete receipt")
                self._current()
                _require(_native(self._path,start)==native,"changed local evidence")
                _require(self._run.finish(failed=op=="failed")==head,"terminal mismatch")
                self._done = True
                return _summary(public,result,_sha(raw))
            except BaseException:
                self._fail()
                raise


def check(case, out, *, receipt, grant=None, expected=None):
    """Recompute the decision and the verified result. Supply pins from a trusted channel."""
    root = Path(out)
    scope_case._pin(receipt)
    _require(root.is_dir() and not root.is_symlink() and not (root/"failure.json").exists()
             and not (root/"failure.json").is_symlink(),"failed or missing scope session")
    original = scope_case.load(case)
    allowed = scope_case.check_grant(original,grant,expected)
    read = scope_case.regular
    raw = read(root/"receipt.json")
    _require(_sha(raw)==receipt,"receipt pin differs")
    record = parse(raw)
    snapshot = read(root/"request.json")
    req = parse(snapshot)
    _require(record["format"] == FORMAT == req["format"] and record["request_sha256"]==_sha(snapshot)
             and original.digest == req["case_sha256"] and expected == req["grant_sha256"]
             and _sha(original.packet(req["layout"]).encode()) == req["packet_sha256"]
             and scope.valid(req["choice"]), "wrong case, request or grant")
    _require(record["native"]==_native(root,req),"changed native session log")
    choice = req["choice"]
    op = _decision(choice, allowed)
    fit = root/"refit"
    result = None
    if op == "refit":
        scope_case._pin(record["refit_sha256"])
        _require(fit.is_dir() and not fit.is_symlink(),"missing private evidence")
        result = scope_refit.check(original.ledger,choice,fit,expected=record["refit_sha256"])
        if result["status"] != "exported":
            op = "failed"
    else:
        _require(record["refit_sha256"] is None and not fit.exists() and not fit.is_symlink(),
                 "unexpected classifier output")
    public = _shape(original.ledger,choice,op,result,original.digest)
    view = read(root/"audit.html")
    _require(_sha(view) == record["audit_sha256"] and view == scope_plot.render(public).encode(),
             "changed HTML comparison")
    run = inspect_run(root/"display","scope")
    _require(run["head"]==record["desk_head"] and op==record["decision"]
             and run["events"][-1]["pairs"] == _pairs(public)
             and run["status"] == ("failed" if op=="failed" else "completed"),
             "changed scope history")
    _require(scope_case.load(case) == original and scope_case.check_grant(original,grant,expected)==allowed
             and read(root/"request.json")==snapshot and read(root/"receipt.json")==raw,
             "inputs changed while checking")
    return _summary(public,result,receipt)
