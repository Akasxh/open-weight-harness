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
  <span class="brand">Open Weight Harness</span>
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
  color-scheme:light;--paper:#fff;--ink:#0a0a0a;--text:#2a2a2a;--muted:#616161;--rule:#dedede;--wash:#f5f5f5;
  background:var(--paper);color:var(--text);
  font:15px/1.5 Geist,Inter,-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;
  -webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums
}
* {box-sizing:border-box}
body,h1,h2,h3,p {margin:0}
h1,h2,h3,.brand,summary,strong {color:var(--ink);font-weight:550;line-height:1.18}
h1 {text-wrap:balance;font-size:clamp(30px,3.65vw,48px);font-weight:500;letter-spacing:-.04em;line-height:1.08}
h2 {font-size:23px;letter-spacing:-.035em}
h3 {font-size:18px;letter-spacing:-.025em}
p {font-size:14px;margin-top:7px}
.hint,footer,.tag,.kicker {color:var(--muted);font-size:13px}
.kicker {font-weight:500;letter-spacing:0;margin-bottom:8px}
button,select,summary {cursor:pointer}
button,select {
  touch-action:manipulation;color:var(--ink);background:var(--paper);border:1px solid var(--rule);
  border-radius:999px;font:inherit;font-size:14px;font-weight:500;line-height:1.25;min-height:40px;padding:7px 15px
}
button:hover:enabled,select:hover {border-color:var(--ink)}
:focus-visible {outline:2px solid var(--ink);outline-offset:3px}
.wrap {width:min(1240px,92%);margin:auto}
.row {display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header {background:var(--paper);border-bottom:1px solid var(--rule)}
header .row {min-height:63px;gap:8px}
.brand {letter-spacing:-.035em;font-size:19px}
.intro {padding:36px 0 26px}
.intro p {max-width:84ch;margin-top:12px;color:var(--muted);font-size:16px}
.intro p:empty {display:none}
.panel,details {background:var(--paper);border:1px solid var(--rule);border-radius:16px}
details {margin:14px auto;padding:17px 22px}
details p {max-width:86ch;margin-top:12px}
summary {font-size:15px;line-height:1.4}
footer {padding:12px 0 30px}
@media(max-width:610px) {
  .wrap {width:calc(100% - 32px)}
  .brand {font-size:16px}
  .tag {font-size:12px}
  .intro {padding:24px 0 20px}
  .intro p {font-size:14px}
  h2 {font-size:21px}
  details {padding:14px 16px}
  footer.row {gap:4px}
}

.gate,.workspace,#summary:not([hidden]) {display:grid}
.gate {grid-template-columns:repeat(2,minmax(0,1fr));overflow:hidden}
.gate>div {padding:20px 24px}
.gate h3 {font-size:clamp(22px,2.2vw,28px);letter-spacing:-.035em}
#choice {word-spacing:.16em}
#operation {background:var(--wash);border-left:1px solid var(--rule)}
#operation.done h3::before {content:"✓";margin-right:8px;font-size:.85em}
#operation.warn h3::before {content:"!";display:inline-grid;place-items:center;background:var(--ink);
  color:var(--paper);font-size:.66em;vertical-align:.12em;width:1.4em;height:1.4em;border-radius:50%;margin-right:8px}
.limit {margin:12px 0 24px;color:var(--muted)}
#summary {grid-template-columns:repeat(3,minmax(0,1fr));border-block:1px solid var(--rule);
  padding-block:18px;margin-bottom:24px}
#summary article {padding-inline:24px}
#summary article:first-child {padding-left:0}
#summary article+article {border-left:1px solid var(--rule)}
#summary h2 {font-size:15px;letter-spacing:-.015em}
#summary .count {font-size:28px;font-weight:500;letter-spacing:-.035em;line-height:1.55}
#summary .hint {margin-left:8px}
#summary .outcomes {display:flex;gap:4px 12px;align-items:center;font-size:13px;flex-wrap:wrap}
.loss,.gain {color:var(--ink);font-weight:600}
.loss::before {content:"−"}
.gain::before {content:"+"}
.workspace {align-items:start;grid-template-columns:minmax(320px,.82fr) minmax(0,1.5fr);gap:18px}
.links,.results {padding:22px}
.links {grid-column:1/-1}
.workspace.refit .links {grid-column:1}
.links p {max-width:58ch}
.legend {display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;margin:18px 0 12px;color:var(--muted)}
.legend span {display:flex;align-items:center;gap:6px}
.legend span::before {content:'';height:12px;width:20px;box-sizing:border-box;border-radius:999px}
.legend .picked::before,button.picked {background:var(--ink);color:var(--paper);border-color:var(--ink)}
.legend .linked::before,button.linked {border:2px dashed var(--ink)}
button.linked.picked {border-color:var(--paper);box-shadow:0 0 0 1px var(--ink)}
#map {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;max-width:580px;margin-bottom:12px}
#map button {font-size:16px;height:44px;padding:0}
#map button[aria-pressed="true"] {box-shadow:0 0 0 2px var(--paper),0 0 0 4px var(--ink);border-color:var(--ink)}
#map button:focus-visible {outline-offset:5px}
#map button:hover,.linkrow button:hover {text-decoration:underline;text-underline-offset:3px}
#focus {margin-top:18px;padding-top:18px;border-top:1px solid var(--rule)}
#focus h3 {margin-bottom:6px}
#focus p {margin-bottom:12px}
.linkrow {display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-height:44px}
.linkrow>span:first-child {font-size:14px;color:var(--muted);width:108px}
.linkrow button {padding:5px 8px;min-width:38px;min-height:38px}
#show {width:100%;margin-top:16px;color:var(--paper);background:var(--ink);border-color:var(--ink);min-height:44px}
#show:hover {background:var(--text)}
#shown {font-size:13px;color:var(--muted);margin-top:8px}
table {width:100%;border-collapse:collapse;font-size:14px;text-align:left;margin:12px 0}
th,td {padding:9px 5px;border-bottom:1px solid var(--rule)}
thead th {font-weight:500;font-size:13px;color:var(--muted)}
tbody th {font-weight:600}
tbody th span {margin-left:7px;color:var(--muted);font-size:12px;font-weight:400}
tbody tr.current {box-shadow:inset 3px 0 var(--ink)}
tbody tr.warn {background:var(--wash)}
tbody th:first-child {padding-left:10px}
td.gain::before,td.loss::before {margin-right:3px}
td:last-child {font-size:13px;line-height:1.3;width:22%;overflow-wrap:anywhere}
.track {height:4px;background:var(--rule);border-radius:2px;overflow:hidden;margin-top:4px}
.track div {height:100%;background:var(--ink)}
code {overflow-wrap:anywhere}
@media(min-width:901px) {
  .workspace:not(.refit) .links {display:grid;grid-template-columns:1.45fr 1fr;column-gap:28px}
  .workspace:not(.refit) .links>* {grid-column:1}
  .workspace:not(.refit) #focus {grid-column:2;grid-row:1/6;border-top:0;border-left:1px solid var(--rule);
    margin:0;padding:8px 0 0 28px}
}
@media(max-width:900px) {
  .workspace {grid-template-columns:minmax(0,1fr)}
  #map {grid-template-columns:repeat(6,minmax(0,1fr));max-width:none}
  #summary article {padding-inline:14px}
  #summary article:last-child {padding-right:0}
  #summary .outcomes {gap:3px 8px}
}
@media(max-width:690px) {
  .gate,.workspace,#summary:not([hidden]) {grid-template-columns:minmax(0,1fr)}
  .gate>div,.links,.results {padding:16px}
  #operation {border-left:none;border-top:1px solid var(--rule)}
  .limit {margin-bottom:16px}
  #summary {margin-bottom:16px;padding:0}
  #summary article {display:grid;grid-template-columns:1fr auto;align-items:center;gap:5px;padding:12px 0}
  #summary article+article {border-left:none;border-top:1px solid var(--rule)}
  #summary .count {font-size:20px;line-height:1.15}
  #summary .hint {margin-left:6px}
  #summary .outcomes {grid-column:1/-1;gap:12px}
  #map {grid-template-columns:repeat(4,minmax(0,1fr))}
  .results {padding-inline:12px}
  th,td {padding:7px 2px}
  tbody th:first-child {padding-left:6px}
  tbody th span {display:block;font-size:11px;margin:0}
  table {font-size:13px}
  thead th,td:last-child {font-size:12px}
  td:last-child {width:22%}
  select {max-width:100%}
}
@media(max-width:370px) {
  table,thead th,td:last-child {font-size:11px}
  th,td {padding-inline:1px}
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
