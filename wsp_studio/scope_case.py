"""Local operator inputs for one scoped classifier refit. Keep the grant private."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import stat

from . import scope
from .record import canonical, parse
from .removal import _read, _require, _write
from .scope_refit import _input


def _hash(raw):
    return sha256(raw).hexdigest()


def regular(path):
    path = Path(path)
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "use one local, unlinked file")
    return _read(path, 1 << 20)


def _pin(expected):
    _require(type(expected) is str and re.fullmatch("[a-f0-9]{64}", expected), "expected a SHA-256 pin")


def sample(path):
    """A fictional catalog. Only the operator can choose whether to grant a refit."""
    catalog = [
        ("My fern has yellow leaves", "care", "Basin", "green", None),
        ("Is a cactus in stock", "stock", "Hollow", "gold", None),
        ("Do you have clay pots", "stock", "Grove", "green", None),
        ("Give my fern more light", "care", "Basin", "gold", "A"),
        ("Is a cactus in stock", "stock", "Grove", "green", None),
        ("Do I water a cactus", "care", "Basin", "gold", None),
        ("Are ferns in stock", "stock", "Hollow", "green", None),
        ("Water the orchid weekly", "care", "Grove", "gold", None),
    ]
    kept = [("Do you have clay pots","stock"),("Any compost in stock","stock"),
            ("Sunlight for my orchid","care"),("My tree has dry leaves","care")]
    probes = [("Do I give my cactus light","care"),("Do you stock an orchid","stock"),
              ("Please water the fern","care"),("Are clay pots available","stock"),
              ("Do you have ferns","stock"),("My orchid has dry leaves","care"),
              ("Any pots in stock","stock"),("Does a cactus need water","care")]

    def rows(examples, prefix):
        return [dict(id=prefix+str(i),text=text,label=label) for i,(text,label) in enumerate(examples,1)]

    records = [dict(id=k,text=text,label=label,source=source,batch=batch,replaces=prior,date=f"2031-11-{i:02}")
               for i,(k,(text,label,source,batch,prior)) in enumerate(zip(scope.IDS,catalog),1)]
    ledger = dict(id="greenhouse",classes=["stock","care"],records=records,
                  retained=rows(kept,"K"),probes=rows(probes,"P"))
    request = ("Leave out Grove's copy of the cactus inventory question and its clay pot question. "
               "Keep all other submissions.")
    _write(Path(path), canonical(dict(format="wsp.scope.v1",ledger=ledger,request=request))+b"\n")
    return load(path).digest


@dataclass(frozen=True)
class Case:
    path: Path
    digest: str
    ledger: dict
    request: str

    def packet(self, layout="joined"):
        text = scope.render(self.ledger["records"], self.request, layout)
        records, request = scope.decode(text)
        _require(request == self.request and records == sorted(self.ledger["records"],key=lambda x:x["id"]),
                 "changed scope packet")
        return text


def load(path):
    path = Path(path).absolute()
    raw = regular(path)
    data = parse(raw)
    _require(type(data) is dict and set(data)=={"format","ledger","request"}
             and data["format"]=="wsp.scope.v1", "expected a complete case")
    case = Case(path, _hash(raw), data["ledger"], data["request"])
    case.packet()
    _input(case.ledger, "A")  # Strict ledger shape only. No call, fit or grant.
    return case


def authorize(case, grant, *, expected, selection):
    """Record an operator's explicit decision, tied to the exact request and ledger bytes."""
    _pin(expected)
    source = load(case)
    _require(source.digest == expected and scope.valid(selection), "check the case pin and selected IDs")
    raw = canonical(dict(format="wsp.scope-permission.v1",case_sha256=expected,selection=selection))+b"\n"
    _write(Path(grant),raw)
    return _hash(raw)


def check_grant(case, grant, expected):
    if grant is None and expected is None:
        return None
    _pin(expected)
    _require(grant is not None, "grant required")
    raw = regular(grant)
    _require(_hash(raw) == expected, "grant bytes have changed")
    data = parse(raw)
    _require(type(data) is dict and set(data)=={"format","case_sha256","selection"}
             and data["format"]=="wsp.scope-permission.v1" and scope.valid(data["selection"])
             and data["case_sha256"]==case.digest, "grant does not match case")
    return data["selection"]
