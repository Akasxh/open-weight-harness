"""One operator-pinned study and one outstanding decision at a time."""
from copy import deepcopy
from secrets import token_hex
from threading import Condition, Thread
from time import monotonic

from .record import parse
from .study import Study, _REPLY, _REPORT, _directory, _encoded, _model, _pin, _read, _receipt


class _MCPActor:
    """The study engine checks this transport and its per-packet deadline against the plan."""

    def __init__(self, ask, timeout):
        self._ask, self.timeout = ask, timeout

    def __call__(self, packet):
        return self._ask(packet)


class StudyDesk:
    """Open a fresh plan without executing it. Only start() launches a worker."""

    def __init__(self, root, *, expected_plan, model_dir=None):
        self._job = Study.open(root, expected_plan=expected_plan)
        plan = self._job.plan()
        actor = plan["actor"]
        if actor.get("transport") != "mcp" or actor["mode"] != "external":
            raise ValueError("expected a study planned for MCP")
        _model(plan, model_dir)
        root = self._job.root
        if ({p.name for p in root.iterdir()} != {"plan.json", "display"}
                or any(_directory(root / "display").iterdir())):
            raise ValueError("expected a fresh study")
        self._model_dir = model_dir
        self._actor = _MCPActor(self._ask, actor["timeout_seconds"])
        self._condition = Condition()
        self._worker = None
        self._closed = False
        self._turn = 0
        self._state = dict(state="ready", ok=True, done=False, verified=False,
                           template=plan["method"]["template"], turn_limit=plan["limits"]["turns"],
                           timeout_seconds=self._actor.timeout)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if self._worker is not None:
            self._worker.join()

    def _publish(self, state, **fields):
        self._state = dict(state=state, ok=state != "failed", done=state in ("recorded", "failed"),
                           verified=False, **fields)
        self._condition.notify_all()

    def _ask(self, packet):
        # Study.run has already reserved this turn. Reads never restart the timer.
        with self._condition:
            if self._closed:
                raise EOFError
            self._turn += 1
            self._reply = None
            self._deadline = monotonic() + self._actor.timeout
            self._publish("waiting", packet=packet, parent=token_hex(32), turn=self._turn,
                          timeout_seconds=self._actor.timeout)
            self._condition.wait_for(lambda: self._closed or self._reply is not None,
                                     timeout=self._deadline - monotonic())
            if self._reply is None:
                self._publish("running")
                if self._closed:
                    raise EOFError
                raise TimeoutError
            return self._reply

    def _run(self):
        try:
            result = self._job.run(actor=self._actor, model_dir=self._model_dir)
            # Check the recorded files and pin without a second model execution.
            status = Study.status(self._job.root)
            pin, verdict = result["receipt_sha256"], result["verdict"]
            receipt = _read(self._job.root / "receipt.json", 4096)
            _pin(receipt, pin, "receipt")
            recorded = _read(self._job.root / "result.json", _REPORT)
            _pin(recorded, _receipt(receipt)["result_sha256"], "result")
            if (status["status"] != "recorded" or status["plan_sha256"] != self._job.plan_sha256
                    or verdict not in ("supported", "refuted", "inconclusive", "abstained")
                    or parse(recorded)["result"]["verdict"] != verdict):
                raise ValueError("incomplete study")
        except BaseException:
            # Never forward private paths, journal entries or a backend exception.
            with self._condition:
                self._publish("failed", error="Study failed. Keep the journal and do not retry.")
        else:
            with self._condition:
                self._publish("recorded", verdict=verdict, receipt_sha256=pin)

    def _progress(self):
        # Keep the MCP event loop responsive even while loading a local checkpoint.
        self._condition.wait_for(lambda: self._state["state"] != "running", timeout=0.1)
        return deepcopy(self._state)

    def _reject(self):
        return dict(ok=False, verified=False, state=self._state["state"], done=self._state["done"],
                    error="Unexpected operation or stale parent. Read owh_study_status.")

    def status(self):
        with self._condition:
            return deepcopy(self._state)

    def start(self):
        with self._condition:
            if self._closed or self._state["state"] != "ready":
                return self._reject()
            self._publish("running")
            worker = Thread(target=self._run, name="owh-study")
            try:
                worker.start()
            except RuntimeError:
                self._publish("failed", error="Could not start study.")
            else:
                self._worker = worker
            return self._progress()

    def act(self, parent, action):
        with self._condition:
            if (self._closed or self._state["state"] != "waiting" or type(parent) is not str
                    or parent != self._state["parent"] or monotonic() >= self._deadline):
                return self._reject()
            try:
                self._reply = parse(_encoded(action, _REPLY)) if type(action) is dict else {}
            except (TypeError, ValueError, RecursionError):
                self._reply = {}  # Fail this charged turn through the study's ordinary validator.
            self._publish("running")
            return self._progress()
