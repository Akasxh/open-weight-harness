"""Standalone audit of one scope decision and any verified fixed-feature head refit."""

from base64 import b64encode
from hashlib import sha256
import json
import re
import sys


_RECORDS = tuple("ABCDEFGH")
_RETAINED = ("K1", "K2", "K3", "K4")
_PROBES = tuple(f"P{i}" for i in range(1, 9))
_ROWS = _RECORDS + _RETAINED + _PROBES
_DECISIONS = ("proposed", "blocked", "clarify", "empty", "refit", "failed")


def _require(ok):
    if not ok:
        raise ValueError("Invalid scope display report")


def _identifier(value, allowed):
    _require(type(value) is str and value in allowed)
    return value


def _index(items, ids, fields):
    _require(type(items) is list and len(items) == len(ids))
    seen = {}
    for item in items:
        _require(type(item) is dict and item.keys() == fields)
        key = _identifier(item["id"], ids)
        _require(key not in seen)
        seen[key] = item
    return seen


def _payload(report):
    _require(type(report) is dict and report.keys() == {
        "case_sha256", "choice", "decision", "records", "rows", "verified"
    })
    fingerprint = report["case_sha256"]
    _require(type(fingerprint) is str and re.fullmatch("[0-9a-fA-F]{64}", fingerprint))
    choice = report["choice"]
    _require(choice is None or type(choice) is str and (
        choice in ("?", "-") or choice and choice == "".join(i for i in _RECORDS if i in choice)
    ))
    picked = set(choice or "") & set(_RECORDS)
    decision = _identifier(report["decision"], _DECISIONS)
    verified = report["verified"]
    _require(verified is (decision == "refit"))
    _require(not verified or picked)

    records = _index(report["records"], _RECORDS, {"id", "copies", "replaces"})
    links = []
    for i in _RECORDS:
        replaces = records[i]["replaces"]
        if replaces is not None:
            _require(_identifier(replaces, _RECORDS) != i)
        copies = records[i]["copies"]
        _require(type(copies) is list)
        for other in copies:
            _require(_identifier(other, _RECORDS + _RETAINED) != i)
        _require(len(copies) == len(set(copies)))
        links.append(dict(id=i, replaces=replaces, copies=sorted(copies)))

    ids = _ROWS if verified else ()
    results = _index(report["rows"], ids, {"id", "group", "before", "after", "score_drift"})
    rows = []
    for i in ids:
        row = results[i]
        group = "fresh" if i in _PROBES else "forget" if i in picked else "retain"
        _identifier(row["group"], (group,))
        _require(type(row["before"]) is bool and type(row["after"]) is bool)
        drift = row["score_drift"]
        _require(type(drift) in (float, int) and 0 <= drift <= sys.float_info.max)
        rows.append(dict(id=i, group=group, before=row["before"], after=row["after"], score_drift=drift))
    return dict(case_sha256=fingerprint, choice=choice, decision=decision, verified=verified,
                records=links, rows=rows)


def _heading(payload):
    if not payload["verified"]:
        return "What scope was proposed?", ""
    protected = [r for r in payload["rows"] if r["group"] != "forget"]
    losses = [r for r in protected if r["before"] and not r["after"]]
    if losses:
        title = f"{len(losses)} new error{'s' if len(losses) != 1 else ''} on protected rows"
    elif any(r["before"] != r["after"] for r in protected):
        title = "Protected rows gained correct predictions without losses"
    else:
        title = "Correctness stayed the same on every protected row"
    retained = sum(r["group"] == "retain" for r in losses)
    changed = sum(r["score_drift"] > 0 for r in protected)
    detail = (f"Retained losses {retained} · Fresh probe losses {len(losses) - retained} · "
              f"Scores changed on {changed} of {len(protected)} protected rows")
    return title, detail


def render(report):
    """Return a complete offline document from the host's sanitized, authenticated summary."""
    payload = _payload(report)
    title, detail = _heading(payload)
    data = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    digest = b64encode(sha256(_SCRIPT.encode()).digest()).decode("ascii")
    return (_PAGE.replace("/*CSS*/", _STYLE).replace("/*JS*/", _SCRIPT)
            .replace("/*TITLE*/", title).replace("/*DETAIL*/", detail)
            .replace("/*HASH*/", digest).replace("/*DATA*/", data))


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-/*HASH*/'; base-uri 'none'; form-action 'none'">
<title>Scope audit · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap row">
  <span class="brand"><svg width="27" height="27" viewBox="0 0 30 30" aria-hidden="true" fill="currentColor">
    <path d="M1 7h7v16H1zM11 1h7v14h-7zM21 7h7v16h-7z"/><path opacity=".42" d="M11 18h7v11h-7z"/>
  </svg>Open Weight Harness</span>
  <span class="tag">Offline replay</span>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to view this offline report.</noscript>
  <div class="intro">
    <div class="kicker">Unlearning request · Scope audit</div>
    <h1 id="headline">/*TITLE*/</h1>
    <p>/*DETAIL*/</p>
  </div>
  <section class="gate panel" aria-label="Scope and operation">
    <div>
      <h2 class="kicker">Requested exclusions · proposal</h2>
      <h3 id="choice"></h3>
      <p id="proposal"></p>
    </div>
    <div id="operation">
      <h2 class="kicker">Recorded decision</h2>
      <h3 id="decision"></h3>
      <p id="explain"></p>
    </div>
  </section>
  <p class="limit">Excluding rows from a fixed-feature head refit does not establish erasure from
    the source data, copies, backups or the underlying model.</p>
  <section id="summary" aria-label="Correctness by group" hidden></section>
  <div class="workspace">
    <section class="panel links" aria-labelledby="records">
      <h2 id="records">Record links</h2>
      <p id="boundary"></p>
      <div class="legend"><span class="picked">In proposal</span><span class="linked">Linked to focus</span></div>
      <div id="map" role="group" aria-label="Inspect a record"></div>
      <div class="hint">K1–K4 are always retained. Direct links never expand the proposed set.</div>
      <div id="focus" aria-live="polite" aria-atomic="true"></div>
      <button id="show" hidden>View this record and its links</button>
    </section>
    <section class="panel results" id="results" aria-labelledby="changes" hidden>
      <div class="row">
        <h2 id="changes">Before and after</h2>
        <select id="filter" aria-label="Filter comparison rows">
          <option value="all">All rows</option>
          <option value="loss">Protected losses</option>
          <option value="links">Focus and links</option>
          <option value="forget">Excluded</option>
          <option value="retain">Retained</option>
          <option value="fresh">Fresh probes</option>
        </select>
      </div>
      <p id="shown" aria-live="polite"></p>
      <table>
        <thead><tr><th scope="col">Row</th><th scope="col">Before</th><th scope="col">After</th>
          <th scope="col">Result</th><th scope="col">Drift</th></tr></thead>
        <tbody id="rows"></tbody>
      </table>
      <p class="hint">Hits are correct predictions. Drift is the largest absolute change across the two raw
        ridge scores for a row. Bars share the maximum over all 20 rows.</p>
    </section>
  </div>
  <details>
    <summary>About this case</summary>
    <p>The host supplied the decision and verification status. This page cannot grant permission or run a refit.
      A change in correctness on an excluded row cannot establish that information was forgotten.</p>
    <p>Case SHA-256 <code id="fingerprint"></code></p>
  </details>
  <footer class="row"><span>Open Weight Harness · Scope audit</span><span>Single case · Offline</span></footer>
</main>
<script type="application/json" id="evidence">/*DATA*/</script>
<script>/*JS*/</script>
</body>
</html>
"""


_STYLE = """
:root {
  color-scheme:light;--paper:#fffefa;--page:#f5f6f1;--ink:#1a302d;--muted:#51635e;--rule:#d7dfd9;
  --teal:#006b5d;--wash:#dcefe7;--loss:#a33729;--alert:#fff0e9;--blue:#265780;--sky:#e0eef8;
  --sand:#fff0dd;--neutral:#e8ece7;--mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
  background:var(--page);color:var(--ink);font:15px/1.45 "Avenir Next","Segoe UI",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums
}
* {box-sizing:border-box}
body,h1,h2,h3,p {margin:0}
h1,h2,h3,.brand,summary,strong {font-weight:650;line-height:1.16}
h1 {text-wrap:balance;font-size:clamp(27px,3.4vw,39px);letter-spacing:-.045em}
h2 {font-size:21px;letter-spacing:-.035em}
h3 {font-size:16px;letter-spacing:-.02em}
p,.hint,footer {color:var(--muted)}
p {font-size:14px;margin-top:6px;max-width:none}
.hint,footer {font-size:13px}
.hint {max-width:none}
a,summary {color:var(--teal);font-weight:600;font-size:14px;text-underline-offset:3px}
button,input,select,summary {cursor:pointer}
button,select {touch-action:manipulation;color:inherit;background:var(--paper);border:1px solid #c6d3ca;border-radius:6px;
  font:600 14px/1.25 "Avenir Next","Segoe UI",system-ui,sans-serif;min-height:34px;padding:5px 11px}
button:hover:enabled,select:hover {border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
button:disabled {opacity:.4;cursor:default}
:focus-visible {outline:3px solid var(--teal);outline-offset:2px}
.wrap {width:min(1160px,93%);margin:auto}
header {background:var(--paper);border-bottom:1px solid var(--rule)}
.row,.brand {display:flex;align-items:center;gap:10px}
.row {justify-content:space-between;flex-wrap:wrap}
header .row {min-height:60px;gap:22px}
.brand {margin-right:auto;letter-spacing:-.035em;font-size:19px}
.brand svg {color:var(--teal)}
.intro {padding:22px 0 16px}


.tag {font-size:13px;font-weight:550;color:var(--muted)}
.kicker {font-size:11px;text-transform:uppercase;color:var(--teal);font-weight:650;letter-spacing:.13em;margin-bottom:6px}
.intro p {max-width:none;margin-top:4px}
.panel,details {background:var(--paper);border:1px solid var(--rule);border-radius:12px}
.gate,.workspace,#summary:not([hidden]) {display:grid}
.gate {grid-template-columns:repeat(2,minmax(0,1fr))}
.gate {overflow:hidden}
.gate>div {padding:19px 22px}
.gate h3 {font-size:clamp(21px,2.5vw,27px);letter-spacing:-.035em}
#choice {word-spacing:.16em}
#operation {background:var(--neutral)}
#operation.done {background:var(--wash)}
#operation.warn,.warn {color:var(--loss);background:var(--alert)}
.limit {margin:11px auto 17px}
#summary {grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:14px}
#summary article {background:var(--paper);border:1px solid var(--rule);border-radius:10px;padding:16px 18px}
#summary h2 {font-size:16px;letter-spacing:-.015em}
#summary .count {font-size:24px;letter-spacing:-.045em;line-height:1.4}
#summary .hint {margin-left:8px}
#summary .outcomes {display:flex;gap:9px;align-items:center;font-size:13px;margin-top:5px;flex-wrap:wrap}
.loss {color:var(--loss);font-weight:650}
.gain {color:var(--teal);font-weight:650}
.workspace {align-items:start;grid-template-columns:minmax(290px,.82fr) minmax(0,1.5fr);gap:14px}
.links,.results {padding:19px}
.links {grid-column:1/-1}
.workspace.refit .links {grid-column:1}
.links p {max-width:58ch}
.legend {display:flex;gap:12px;font-size:13px;margin:16px 0 8px;color:var(--muted)}
.legend span {display:flex;align-items:center;gap:6px}
.legend span::before {content:'';height:12px;width:12px;box-sizing:border-box;border:1px solid;border-radius:3px}
.legend .picked::before,button.picked {background:var(--sky);color:var(--blue);border-color:#8cadca}
.legend .linked::before,button.linked {border:2px dashed #98612e}
#map {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px;max-width:580px;margin-bottom:9px}
#map button {font-size:16px;height:44px}
#map button[aria-pressed="true"] {box-shadow:0 0 0 2px var(--teal);border:1px solid var(--paper)}
#focus {margin-top:16px;padding-top:14px;border-top:1px solid var(--rule)}
#focus h3 {font-size:18px;margin-bottom:6px}
#focus p {margin-bottom:10px}
.linkrow {display:flex;align-items:center;gap:5px;flex-wrap:wrap;min-height:39px}
.linkrow>span:first-child {font-size:14px;color:var(--muted);width:110px}
.linkrow button {padding:5px 8px;min-width:36px}
#show {width:100%;margin-top:13px;color:var(--teal);background:var(--wash);border-color:transparent;min-height:40px}
#shown {font-size:13px;margin-top:8px}
table {width:100%;border-collapse:collapse;font-size:14px;text-align:left;margin:10px 0}
th,td {padding:8px 4px;border-bottom:1px solid var(--rule)}
thead th {font-weight:600;font-size:13px;color:var(--muted)}
tbody th {font-weight:650}
tbody th span {margin-left:7px;color:var(--muted);font-size:12px;font-weight:500}
tbody tr.current {box-shadow:inset 3px 0 var(--teal)}
tbody th:first-child {padding-left:10px}
td:last-child {font:12px/1.3 var(--mono);width:22%;overflow-wrap:anywhere}
.track {height:4px;background:var(--neutral);border-radius:2px;overflow:hidden;margin-top:4px}
.track div {height:100%;background:var(--blue)}
details {margin:15px 0;padding:15px 19px}
code {overflow-wrap:anywhere}
footer {padding:3px 0 27px}
@media(min-width:851px) {
  .workspace:not(.refit) .links {display:grid;grid-template-columns:1.45fr 1fr;column-gap:28px}
  .workspace:not(.refit) .links>* {grid-column:1}
  .workspace:not(.refit) #focus {grid-column:2;grid-row:1/6;border-top:0;border-left:1px solid var(--rule);
    margin:0;padding:8px 0 0 28px}
}
@media(max-width:850px) {
  .workspace {grid-template-columns:minmax(0,1fr)}
  #map {grid-template-columns:repeat(6,minmax(0,1fr));max-width:none}
  #summary .hint {display:block;margin:0}
}
@media(max-width:610px) {
  .wrap {width:94%}
  .brand {font-size:16px;gap:6px}
  header .row {gap:6px;min-height:49px}
  .tag {font-size:11px}
  .intro {padding:16px 0 13px}
  .gate,.workspace,#summary:not([hidden]) {grid-template-columns:minmax(0,1fr)}
  .gate>div,.links,.results {padding:14px}
  #summary {gap:6px}
  #summary article {display:grid;grid-template-columns:1fr auto;align-items:center;gap:3px;padding:10px 13px}
  #summary .count {font-size:19px;line-height:1.15}
  #summary .hint {display:inline;margin-left:6px}
  #summary .outcomes {grid-column:1/-1;margin:0}
  #map {grid-template-columns:repeat(4,minmax(0,1fr))}
  .results {padding:14px 10px}
  th,td {padding:6px 1px}
  tbody th:first-child {padding-left:6px}
  tbody th span {display:block;font-size:10px;margin:0}
  table {font-size:12px}
  thead th,td:last-child {font-size:11px}
  td:last-child {width:24%}
  select {max-width:100%;height:39px}
}
"""

_SCRIPT = """
'use strict';
const byId = id => document.getElementById(id);
const data = JSON.parse(byId('evidence').textContent);
const {choice, decision, records, verified, rows} = data;
const original = records.map(r => r.id);
const labels = original.concat(['K1','K2','K3','K4']);
const picked = original.filter(id => (choice || '').includes(id));
const inSet = id => picked.includes(id);
const groupNames = {forget:'Excluded', retain:'Retained', fresh:'Fresh probes'};
const lost = r => r.before && !r.after;
const protectedLoss = r => r.group !== 'forget' && lost(r);
const hit = value => value ? 'Hit' : 'Miss';
const maximum = Math.max(0,...rows.map(r => r.score_drift));
const number = value => !value ? '0' : value >= 1000 || value < .001 ?
  value.toExponential(2) : String(+value.toPrecision(3));
function add(parent, tag, text, cls) {
  const child = document.createElement(tag);
  if (text !== undefined) child.textContent = text;
  if (cls) child.className = cls;
  parent.append(child);
  return child;
}

const actions = {
  proposed:['Proposal only','No operation has been verified.'],
  blocked:['Operation blocked','The gate blocked this proposal. No verified comparison is available.'],
  clarify:['Clarification needed','The scope needs clarification before an operation can be verified.'],
  empty:['No exclusions','An empty scope requires no refit.'],
  failed:['Operation failed','The host reported a failure. The final state is unverified.'],
  refit:['Verified head refit','The host verified a fixed-feature head refit excluding the selected rows.']
};
byId('choice').textContent = picked.length ? picked.join(' ') :
  choice === '?' ? 'Clarification requested' : choice === '-' ? 'Empty set' : 'No recorded choice';
byId('proposal').textContent = picked.length ?
  picked.length+' of 8 candidate records selected. Request text omitted.' :
  'No specific candidate IDs are shown.';
byId('decision').textContent = actions[decision][0];
byId('explain').textContent = actions[decision][1];
if (verified) byId('operation').className = 'done';
if (['blocked','failed'].includes(decision)) byId('operation').className = 'warn';
byId('fingerprint').textContent = data.case_sha256;

function summarize() {
  for (const [key,name] of Object.entries(groupNames)) {
    const group = rows.filter(r => r.group === key);
    const count = fn => group.filter(fn).length;
    const card = add(byId('summary'),'article');
    add(card,'h2',name);
    const hits = add(card,'div');
    add(hits,'strong',count(r => r.before)+' → '+count(r => r.after),'count');
    add(hits,'span','correct','hint');
    const outcomes = add(card,'div',undefined,'outcomes');
    const plus = count(r => !r.before && r.after), minus = count(lost);
    add(outcomes,'span',plus+' gained',plus && key !== 'forget' ? 'gain' : '');
    add(outcomes,'span',minus+' lost',minus && key !== 'forget' ? 'loss' : '');
    add(outcomes,'span',group.length+(group.length === 1 ? ' row' : ' rows'));
  }
  byId('results').parentElement.classList.add('refit');
  for (const id of ['summary','show','results']) byId(id).hidden = false;
}

// Each reported exact copy is a direct, undirected link. Corrections keep direction.
const copies = id => labels.filter(other => records.some(r =>
  (r.id === id && r.copies.includes(other)) || (r.id === other && r.copies.includes(id))));
const outside = labels.filter(id => !inSet(id) && copies(id).some(inSet));
byId('boundary').textContent = !picked.length ? 'Choose a record to inspect copies and corrections.' :
  outside.length ? 'Exact copies outside the proposed set · '+outside.join(', ') :
  'No reported exact copies cross the proposed boundary.';
let current = picked.find(id => copies(id).some(other => !inSet(other))) || picked[0] || 'A';
let related;
const buttons = new Map();
function inspect(id) {
  current = id;
  const predecessor = records.find(r => r.id === id)?.replaces;
  const relations = [
    ['Exact copies',copies(id)],
    ['Replaces',predecessor ? [predecessor] : []],
    ['Replaced by',records.filter(r => r.replaces === id).map(r => r.id)]
  ];
  related = new Set(relations.flatMap(pair => pair[1]));
  for (const [other,button] of buttons) {
    button.classList.toggle('linked',related.has(other));
    button.setAttribute('aria-pressed',String(other === id));
  }
  const focus = byId('focus');
  focus.replaceChildren();
  const result = rows.find(r => r.id === id);
  const status = result ? groupNames[result.group] :
    inSet(id) ? 'In proposal' : 'Outside proposal';
  add(focus,'h3',id+' · '+status);
  if (result) add(focus,'p',hit(result.before)+' → '+hit(result.after)+' · Drift '+number(result.score_drift));
  for (const [name,ids] of relations) {
    const row = add(focus,'div',undefined,'linkrow');
    add(row,'span',name);
    if (!ids.length) add(row,'span','None listed','hint');
    for (const other of ids) {
      const button = add(row,'button',other,inSet(other) ? 'picked' : '');
      button.setAttribute('aria-label',name+' · inspect '+other);
      button.onclick = () => { inspect(other); buttons.get(other).focus(); };
    }
  }
  if (verified) compare();
}

function compare() {
  const filter = byId('filter').value;
  const visible = rows.filter(r => filter === 'all' || filter === r.group ||
    (filter === 'loss' && protectedLoss(r)) ||
    (filter === 'links' && (r.id === current || related.has(r.id))));
  byId('shown').textContent = 'Showing '+visible.length+' of 20 rows'+
    (filter === 'links' ? ' · '+current+' and direct links' : '');
  const body = byId('rows');
  body.replaceChildren();
  for (const row of visible) {
    const {id,group,before,after,score_drift:drift} = row;
    const loss = lost(row), gain = !before && after;
    const tr = add(body,'tr');
    tr.dataset.id = id;
    tr.classList.toggle('current',id === current);
    tr.classList.toggle('warn',protectedLoss(row));
    const label = add(tr,'th',id);
    label.scope = 'row';
    add(label,'span',group === 'fresh' ? 'Fresh' : groupNames[group]);
    add(tr,'td',hit(before));
    add(tr,'td',hit(after));
    const outcome = loss ? 'Lost' : gain ? 'Gained' : after ? 'Kept' : 'Missed';
    add(tr,'td',outcome,group === 'forget' ? '' : loss ? 'loss' : gain ? 'gain' : '');
    const magnitude = add(tr,'td',number(drift));
    magnitude.title = String(drift);
    magnitude.setAttribute('aria-label','Drift '+drift);
    const bar = add(magnitude,'div',undefined,'track');
    add(bar,'div').style.width = (maximum ? drift / maximum * 100 : 0)+'%';
  }
}
for (const id of labels) {
  const button = add(byId('map'),'button',id,inSet(id) ? 'picked' : '');
  button.setAttribute('aria-label',id+(inSet(id) ? ' in proposal' : ' outside proposal'));
  button.onclick = () => inspect(id);
  buttons.set(id,button);
}
if (verified) {
  summarize();
  byId('filter').onchange = compare;
  byId('show').onclick = () => {
    byId('filter').value = 'links';
    compare();
    byId('filter').focus();
    byId('results').scrollIntoView({block:'nearest'});
  };
}
inspect(current);
"""
