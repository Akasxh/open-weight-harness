"""Read-only comparison of constrained writes on fitted and transfer prompts."""

from base64 import b64encode
from hashlib import sha256
import json
from math import isfinite


_WRITES = ("target", "mean", "span", "sham", "free", "guarded", "anchor", "average")
_ROWS = ("T1", "T2", "T3", "P1", "P2", "P3", "P4", "P5")
_SIDES = ("fit", "transfer")


def _need(ok, reason):
    if not ok:
        # Rejected inputs may include private prompt data.
        raise ValueError("Invalid write report · "+reason)


def _number(x):
    return (type(x) is float and isfinite(x)) or (type(x) is int and abs(x) < 2**53)


def _vector(source, name, *, flags=False):
    values = source.get(name)
    _need(type(values) is list and len(values) == 8 and
          all(type(x) is bool if flags else _number(x) for x in values), "expected eight "+name+" values")
    return values[:]


def _observation(source, parent=None):
    _need(type(source) is dict, "missing observation")
    hits = _vector(source, "hits", flags=True)
    margins = _vector(source, "margins")
    ties = _vector(source, "ties", flags=True)
    # A reference below the leader may still face a tie between two other tokens.
    for hit,margin,tie in zip(hits,margins,ties,strict=True):
        _need((margin == 0 and tie) or (margin > 0 and hit and not tie) or (margin < 0 and not hit),
              "inconsistent margin, winner or tie")
    result = dict(hits=hits, margins=margins, ties=ties)
    if parent is None:
        _need(all(hits[3:]), "protected rows must start with their own winner")
        return result
    before = parent["hits"][:3]
    gained = sum(not a and b for a,b in zip(before,hits[:3],strict=True))
    lost = sum(a and not b for a,b in zip(before,hits[:3],strict=True))
    flips = hits[3:].count(False)
    return dict(result, gained=gained, lost=lost, flips=flips, passed=gained >= 2 and lost == flips == 0)


def _side(source, parent):
    _need(type(source) is dict, "missing side")
    forecast = _observation(source.get("forecast"), parent)
    actual = _observation(source.get("actual"), parent)
    changed = _vector(source, "changed", flags=True)
    for a,b,flip in zip(parent["hits"],actual["hits"],changed,strict=True):
        # Two misses can refer to different winners. A hit has exactly one reference.
        _need(not (a or b) or flip == (a != b), "inconsistent winner change")
    return dict(forecast=forecast, actual=actual, changed=changed, exposure=_vector(source, "exposure"))


def _write(source, key, parent):
    _need(type(source) is dict and type(source.get("id")) is str and source["id"] == key,
          "expected eight writes in menu order")
    status, relative, sides = source.get("status"), source.get("relative"), source.get("sides")
    _need(type(status) is str and status in ("verified","absent","over_cap"), "unknown write status")
    _need("relative" in source and (relative is None or _number(relative) and relative >= 0), "invalid relative norm")
    _need(type(sides) is dict and set(sides) == (set(_SIDES) if status == "verified" else set()),
          "incomplete or unverified results")
    result = {k:_side(sides[k],parent[k]) for k in _SIDES} if sides else {}
    return dict(status=status, relative=relative, sides=result)


def _matches(pairs):
    """Use fitted row ordinals only. Matching prefixes do not by themselves imply conflicting winners."""
    _need(type(pairs) is list, "missing prefix matches")
    seen, result = set(), []
    for pair in pairs:
        _need(type(pair) is list and len(pair) == 2 and all(type(k) is str and k in _ROWS for k in pair),
              "invalid fitted row")
        i,j = sorted(_ROWS.index(k) for k in pair)
        _need(i != j and (i,j) not in seen, "invalid or duplicate prefix match")
        seen.add((i,j))
        result.append([i,j])
    return result


def _payload(report):
    _need(type(report) is dict and type(report.get("jobs")) is list and 1 <= len(report["jobs"]) <= 12,
          "expected one to twelve jobs")
    seen, jobs = set(), []
    for job in report["jobs"]:
        _need(type(job) is dict and type(job.get("id")) is str and job["id"] and job["id"] not in seen,
              "missing or repeated job")
        seen.add(job["id"])
        source = job.get("parent")
        _need(type(source) is dict, "missing original results")
        parent = {k:_observation(source.get(k)) for k in _SIDES}
        items = job.get("writes")
        _need(type(items) is list and len(items) == len(_WRITES), "incomplete menu")
        writes = [_write(item,k,parent) for k,item in zip(_WRITES,items,strict=True)]
        jobs.append(dict(parent=parent, writes=writes, matches=_matches(job.get("conflicts"))))
    return jobs


def render(report):
    """Return one self-contained HTML document. Does not perform inference or read files.

    Exports row ordinals, boolean outcomes, numeric diagnostics and fixed status
    labels only. The caller authenticates the records and cold replay receipts.
    """
    data = json.dumps(_payload(report), allow_nan=False, separators=(",", ":"))
    digest = b64encode(sha256(_SCRIPT.encode()).digest()).decode("ascii")
    return (_PAGE.replace("/*CSS*/", _STYLE).replace("/*JS*/", _SCRIPT)
            .replace("/*HASH*/", digest).replace("/*DATA*/", data))

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-/*HASH*/'; base-uri 'none'; form-action 'none'">
<title>Write inspector · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap row">
  <span class="brand">Open Weight Harness</span>
  <span>Constrained writes · Offline replay</span>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to inspect this offline report.</noscript>
  <div class="intro">
    <h1 id="headline">Which changes transferred?</h1>
    <p id="scope"></p>
    <p>Each side needs at least two newly correct targets, no previous target hits lost and all five protected winners retained.
    Joint success requires both sides. A verified replay can still fail this test.</p>
  </div>
  <div id="counts"></div>
  <section id="inspect" aria-labelledby="selection">
    <div class="row">
      <div class="row nav">
        <button id="prev" aria-label="Previous job">‹</button>
        <select id="jobs" aria-label="Choose job"></select>
        <button id="next" aria-label="Next job">›</button>
        <h2 id="selection"></h2>
      </div>
      <a id="permalink">Link to cell</a>
    </div>
    <div class="columns">
      <div>
        <div class="row">
          <div id="sides" role="group" aria-label="Choose prompt group">
            <button data-side="fit">Fit</button>
            <button data-side="transfer">Transfer</button>
          </div>
          <span id="side-score"></span>
        </div>
        <p id="side-info"></p>
        <div id="matrix"></div>
        <div class="legend" id="legend"></div>
        <p class="hint">Select a cell to pin a prompt. Use the arrow keys to move within the grid.
          A changed miss is a different wrong winner.</p>
        <div class="prefix">
          <div class="row"><h3>Shared prefixes on fit</h3><span id="match-count"></span></div>
          <div id="matches"></div>
          <p class="hint" id="conflict"></p>
        </div>
      </div>
      <section id="detail" tabindex="-1" class="paper" aria-labelledby="method">
        <div class="row"><h2 id="method"></h2><span id="result"></span></div>
        <p id="contrast"></p>
        <div id="summary"></div>
        <div id="evidence-panel">
          <div class="row small"><h3 id="pin"></h3><span id="change"></span></div>
          <div id="plot"></div>
          <p class="hint" id="explain"></p>
          <div id="precise" aria-live="polite"></div>
        </div>
        <p id="weight" class="hint"></p>
        <a href="#inspect" class="back">Return to grid</a>
      </section>
    </div>
  </section>
  <section id="all" aria-labelledby="menu-title">
    <div class="row"><h2 id="menu-title">Across all jobs</h2><span id="n"></span></div>
    <p>Select a method to follow it across jobs. Fit, transfer and joint counts use verified writes.
      Missing or over-cap entries stay in the menu without receiving a grade.</p>
    <div id="comparison"></div>
    <div id="trail" aria-label="Jobs for the selected write"></div>
    <p class="hint" id="trail-key"></p>
  </section>
  <details>
    <summary>What the checks mean</summary>
    <p>Each job starts from the original weights. Fit contains three target prompts and five prompts whose
      original winners should survive. Transfer uses three new phrasings and five separate controls.
      T1 on transfer is a different prompt from T1 on fit.</p>
    <p>Fixed and lost count actual target changes. P flips count original protected winners lost.
      Forecast and replay each apply the same pass rule to their own winners.</p>
    <p>These writes share an output direction. Exposure is a local estimate from the factors. A zero response
      at the constrained site cannot guarantee preservation after the rest of the model runs. Margins are the
      reference logit minus the strongest alternative. For a tie the recorded winner decides the hit.
      Two other tokens can tie above the reference.</p>
    <p>Verified means the physical edit was reproduced from a fresh load. An absent candidate has no measured
      result. Over cap means the proposed write exceeded its limit. No score is imputed for either.
      Changes to protected winners are measured against the original, regardless of their quality.</p>
    <p>Results describe this sample. The same jobs recur across methods. Passing does not establish a
      saved checkpoint, an editor advantage or preservation on other inputs.</p>
  </details>
  <footer class="row"><span>Open Weight Harness · Write inspector</span><span>Numeric results only</span></footer>
</main>
<script type="application/json" id="evidence">/*DATA*/</script>
<script>/*JS*/</script>
</body>
</html>
"""


_STYLE = """
:root {
  color-scheme:light;--paper:#fff;--ink:#0a0a0a;--text:#2a2a2a;--muted:#616161;--rule:#dedede;--wash:#f5f5f5;
  --mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
  font:15px/1.45 Geist,Inter,-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;
  background:var(--paper);color:var(--text);font-variant-numeric:tabular-nums;overflow-wrap:anywhere;
  -webkit-font-smoothing:antialiased
}
* {box-sizing:border-box}
body,h1,h2,h3,p {margin:0}
.wrap {width:min(1240px,100% - clamp(32px,8vw,96px));margin:auto}
.row {display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header {background:var(--paper);border-bottom:1px solid var(--rule);color:var(--muted);font-size:14px}
header .row {min-height:64px;padding-block:12px}
.brand,h1,h2,h3,strong,summary {color:var(--ink);font-weight:550;line-height:1.16}
.brand {letter-spacing:-.035em;font-size:19px}
h1 {text-wrap:balance;font-size:clamp(29px,3.4vw,44px);letter-spacing:-.04em}
h2 {font-size:23px;letter-spacing:-.03em}
h3 {font-size:17px;letter-spacing:-.02em}
p {color:var(--muted);font-size:14px;margin-top:6px}
.hint,footer {color:var(--muted);font-size:13px}
a,summary {color:var(--ink);font-weight:500;font-size:14px;text-underline-offset:3px}
button,select,a,summary {cursor:pointer;touch-action:manipulation}
button,select,input {
  background:var(--paper);color:var(--ink);border:1px solid var(--rule);border-radius:999px;
  padding:7px 14px;min-height:38px;max-width:100%;font:inherit;font-size:14px;font-weight:500
}
button:hover:enabled,select:hover:enabled,input:hover {border-color:var(--ink)}
button:disabled,select:disabled {cursor:default;color:var(--muted);background:var(--wash);opacity:1}
:focus-visible {outline:2px solid var(--ink);outline-offset:3px}
.intro {padding:clamp(24px,3vw,42px) 0 22px}
.intro p {max-width:95ch}
#scope {font-size:16px;color:var(--text);margin-top:10px}
#counts {display:grid;grid-template-columns:repeat(6,minmax(0,1fr));border-block:1px solid var(--rule);
  padding:16px 0;margin-bottom:26px}
#counts div {padding-inline:22px;border:0;border-left:1px solid var(--rule);background:none;color:inherit}
#counts div:first-child {padding-left:0;border:0}
#counts strong {font-size:26px;letter-spacing:-.035em;display:block}
#counts span {font-size:13px;color:var(--muted)}
#inspect {scroll-margin-top:12px}
.nav {gap:6px}
.nav select {max-width:116px}
.nav button {font-size:22px;line-height:1;width:38px;padding:0 0 2px}
.nav h2 {margin-left:10px}
.columns {display:grid;grid-template-columns:minmax(0,1.08fr) minmax(0,1fr);gap:30px;margin-top:20px}
#sides {display:flex;gap:6px}
#sides button[aria-pressed=true] {background:var(--ink);color:var(--paper);border-color:var(--ink)}
#side-score,#match-count,#n {font-size:13px;color:var(--muted)}
#side-info {margin-top:10px}
#matrix {margin-top:12px}
.gridline {display:grid;align-items:center;grid-template-columns:32px repeat(8,minmax(0,1fr));gap:5px;
  margin-bottom:5px;text-align:center;font-size:12px;font-weight:500}
.gridline>span:first-child {text-align:left;font-family:var(--mono)}
.gridline.labels {color:var(--muted);padding:4px 0}
.gridline .active,.gridline.pinned>span {color:var(--ink);font-weight:600;text-decoration:underline;text-underline-offset:4px}
.gridline:nth-child(5) {border-top:1px solid var(--rule);padding-top:6px}
.cell {font-size:17px;line-height:1;padding:0;min-height:38px;border-radius:8px}
.cell[aria-pressed=true],#trail button[aria-current=true],#matches button[aria-pressed=true] {
  box-shadow:inset 0 0 0 2px var(--ink),inset 0 0 0 3px var(--paper);border-color:var(--ink)
}
.cell:focus-visible {position:relative;outline-offset:2px}
.gridline.grade {margin-top:8px}
.gridline.grade>span:not(:first-child) {border-radius:8px;padding:5px 0}
.legend,#matches,#trail {display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.legend {margin:16px 0 8px}
.legend span {border-radius:8px;font-size:12px;font-weight:500;padding:4px 7px}
.prefix {border-top:1px solid var(--rule);margin-top:18px;padding-top:16px}
#matches {margin-top:10px}
#matches button {font-size:13px;padding:6px 12px}
.paper {border:1px solid var(--rule);border-radius:18px;padding:22px}
#detail {align-self:start;scroll-margin-top:12px}
#result,#change {font-size:13px;font-weight:500;border-radius:999px;padding:5px 10px}
#summary {margin:16px 0}
table {border-collapse:collapse;width:100%;text-align:center;font-size:14px}
th {font-weight:500}
td,th {padding:7px 4px}
thead th {color:var(--muted);font-size:13px}
tbody tr {border-top:1px solid var(--rule)}
th:first-child,td:first-child {text-align:left;padding-left:0}
#summary td:last-child {font-weight:550}
#summary .selected th {text-decoration:underline;text-underline-offset:4px}
.small {margin:16px 0 10px}
#plot {display:grid;gap:8px}
.margin {display:grid;grid-template-columns:59px minmax(54px,1fr) 72px 54px;gap:10px;align-items:center;font-size:13px}
.margin .value {text-align:right;font-weight:550}
.mark {padding:4px 2px;border-radius:8px;text-align:center;font-size:12px;font-weight:500}
.track {height:24px;position:relative;background:var(--wash);border-radius:6px}
.track::before {content:"";height:100%;position:absolute;left:50%;width:1px;background:var(--muted)}
.track b {position:absolute;top:11px;border-top:2px solid var(--ink)}
.track i {position:absolute;width:10px;height:10px;top:7px;transform:translateX(-50%);
  border:2px solid var(--ink);background:var(--paper);border-radius:50%}
.margin.predicted b {border-top-style:dashed}
.margin.predicted i {border-radius:0}
.margin.actual i {border-radius:0;background:var(--ink);transform:translateX(-50%) rotate(45deg)}
#explain {margin-top:12px}
#precise {background:var(--wash);border-radius:12px;font-size:14px;padding:14px 16px;margin-top:16px}
#precise p {font-size:13px;margin-top:5px}
#weight {border-top:1px solid var(--rule);padding-top:12px;margin-top:16px}
.back {display:none}
#all,details,footer {border-top:1px solid var(--rule);margin:26px 0 20px;padding-top:22px}
#comparison {margin-top:14px}
#comparison tr.current {background:var(--wash);box-shadow:inset 3px 0 var(--ink)}
#comparison button {background:transparent;border:0;text-decoration:underline;
  text-underline-offset:3px;padding:4px 8px;min-height:32px}
#comparison button:hover {text-decoration-thickness:2px}
#comparison td,#comparison th {padding-block:4px}
#trail {margin-top:14px}
#trail button {min-width:48px;flex:1;padding:5px 3px;font-size:13px}
#trail-key {margin-top:8px}
.gain,.passed,#result.both,#trail .both {color:var(--paper);background:var(--ink);border-color:var(--ink)}
.lost {color:var(--ink);font-weight:700;
  background:repeating-linear-gradient(-45deg,var(--paper) 0 4px,var(--rule) 4px 5px)}
.cell.lost {font-weight:700;font-size:20px}
.kept,.neither,.failed,.over_cap {background:var(--wash)}
.miss,.absent {color:var(--muted)}
.absent {border:1px dashed var(--muted)}
.new,#result.fit,#result.transfer {border:1px solid var(--muted)}
details p {max-width:78ch;margin-top:10px}
@media(max-width:1060px) {
  .columns {gap:18px}
  .gridline {gap:4px;font-size:11px}
  .paper {padding:16px}
  #counts div {padding-inline:14px}
}
@media(max-width:900px) {
  .columns {grid-template-columns:minmax(0,1fr);gap:20px}
  .back {display:inline-block;margin-top:14px}
  #counts {grid-template-columns:repeat(3,minmax(0,1fr));row-gap:16px}
  #counts div:nth-child(4) {padding-left:0;border:0}
  #counts strong {font-size:22px}
}
@media(max-width:570px) {
  header {font-size:12px}
  header .row {min-height:54px;gap:6px}
  .brand {font-size:16px}
  h2 {font-size:20px}
  h3 {font-size:16px}
  .intro {padding:24px 0 18px}
  #scope {font-size:14px}
  .hint,#n,#side-score,#match-count {font-size:12px}
  #counts {margin-bottom:18px;row-gap:10px}
  #counts div {padding-inline:10px}
  #counts span {font-size:12px}
  .nav h2 {margin-left:4px;font-size:17px}
  .nav select {font-size:13px}
  #permalink,.back {font-size:13px}
  .gridline {grid-template-columns:24px repeat(8,minmax(0,1fr));gap:3px;font-size:11px}
  .gridline.grade>span:first-child {font-size:10px}
  .cell {font-size:15px}
  .legend {gap:5px}
  .legend span {font-size:12px;padding:3px 5px}
  .paper {padding:16px 12px}
  .margin {grid-template-columns:52px minmax(40px,1fr) 56px 46px;gap:5px;font-size:12px}
  td,th {padding:6px 2px}
  thead th,table,#comparison button {font-size:12px}
  #comparison button {padding-inline:5px}
  #trail {display:grid;grid-template-columns:repeat(auto-fit,minmax(55px,1fr))}
  #trail button {min-width:0}
  #result,#change,#pin {font-size:13px}
}
@media(max-width:370px) {
  #comparison thead th,#summary thead th {font-size:11px}
  .gridline {font-size:10px;gap:2px}
  .nav h2 {font-size:16px}
  #comparison button {font-size:11px}
}
@media(forced-colors:active) {
  button[aria-pressed=true],#trail button[aria-current=true] {outline:2px solid currentColor;outline-offset:-4px}
  .track::before,.track i,.track b {forced-color-adjust:none;--ink:CanvasText;--paper:Canvas;--muted:CanvasText}
}
"""

_SCRIPT = """
'use strict';
const $=id=>document.getElementById(id);
const jobs=JSON.parse($('evidence').textContent);
const names=['Target','Mean','Span','Sham','Free','Guarded','Anchor','Average'];
const codes=['Tgt','Mean','Span','Sham','Free','Guard','Anc','Avg'];
const methods=[
  'Minimum-norm joint response for the target prompts. No control constraint.',
  'Target responses plus zero response on the mean of the five protected inputs.',
  'Target responses plus zero response on every fitted protected input.',
  'A random direction orthogonal to the targets is added to match the Span key norm.',
  'Minimum norm sought at the requested winner boundaries. Ties and rounding can change the winner.',
  'Like Free, with extra slack required for the original winners.',
  'Scale a key from the first missed target prompt.',
  'Scale a key from the average of the three target inputs.'
];
const grades={
  gain:['+','Fixed'],lost:['−','Lost'],kept:['✓','Retained'],miss:['·','Missed'],
  new:['↔','Changed miss'],absent:['∅','Absent'],over_cap:['↑','Over cap']
};
const labels={both:'Both',fit:'Fit only',transfer:'Transfer only',neither:'Neither',absent:'Absent',over_cap:'Over cap'};
const initials={both:'✓',fit:'F',transfer:'T',neither:'×',absent:'∅',over_cap:'↑'};
const rows=['T1','T2','T3','P1','P2','P3','P4','P5'];
const el=(tag,cls='',text)=>{
  const x=document.createElement(tag);
  if(cls)x.className=cls;
  if(text!==undefined)x.textContent=text;
  return x;
};
const word=(n,s)=>n+' '+s+(n===1?'':'s');
const compact=x=>x===0?'0':Math.abs(x)<.001||Math.abs(x)>=1000?
  x.toExponential(1).replace('e+','e'):String(+x.toFixed(3));
const verified=w=>w.status==='verified';
const pass=(w,s)=>verified(w)&&w.sides[s].actual.passed;
const count=(items,fn)=>items.filter(fn).length;
function category(w){
  if(!verified(w))return w.status;
  return pass(w,'fit')?(pass(w,'transfer')?'both':'fit'):(pass(w,'transfer')?'transfer':'neither');
}
let job=0, method=2, side='fit', row=0;
const panel=()=>jobs[job];
function outcome(w,i){
  if(!verified(w))return w.status;
  const before=panel().parent[side].hits[i], record=w.sides[side];
  const hit=record.actual.hits[i];
  return before?(hit?'kept':'lost'):(hit?'gain':record.changed[i]?'new':'miss');
}
function table(target,head){
  const t=el('table'), top=el('thead'), line=el('tr'), body=el('tbody');
  for(const name of head)line.append(el('th','',name));
  top.append(line);t.append(top,body);target.replaceChildren(t);
  return body;
}
function overview(){
  const writes=jobs.flatMap(j=>j.writes);
  const n=count(writes,verified), fit=count(writes,w=>pass(w,'fit')), both=count(writes,w=>category(w)==='both');
  $('headline').textContent=!n?'No write reached verified replay':!fit?'No verified write passed fit':
    fit===1?(both?'The one fit pass transferred':'The one fit pass failed transfer'):
    both+' of '+fit+' fit passes also passed transfer';
  $('scope').textContent=word(jobs.length,'job')+' × eight methods. '+n+' of '+writes.length+
    ' entries had a verified cold replay. '+count(jobs,j=>j.writes.some(w=>category(w)==='both'))+
    ' of '+word(jobs.length,'job')+' had a joint pass.';
  for(const [k,name] of Object.entries(labels)){
    const card=el('div',k);
    card.append(el('strong','',count(writes,w=>category(w)===k)),el('span','',name));
    $('counts').append(card);
  }
  for(const [k,[symbol,name]] of Object.entries(grades))$('legend').append(el('span',k,symbol+' '+name));
  jobs.forEach((_,i)=>$('jobs').add(new Option('Job '+(i+1),i)));
  $('jobs').disabled=$('prev').disabled=$('next').disabled=jobs.length===1;
}
function grid(){
  const pack=panel(), board=$('matrix'), title=el('div','gridline labels');
  title.append(el('span','','Row'));
  codes.forEach((name,i)=>{
    const label=el('span',i===method?'active':'',name);
    label.title=names[i];
    title.append(label);
  });
  board.replaceChildren(title);
  rows.forEach((name,r)=>{
    const line=el('div','gridline'+(row===r?' pinned':''));
    line.append(el('span','',name));
    pack.writes.forEach((w,j)=>{
      const k=outcome(w,r), [symbol,desc]=grades[k];
      const b=el('button','cell '+k,symbol);
      const active=j===method&&row===r;
      b.dataset.row=r;b.dataset.method=j;
      b.title=names[j]+' · '+name+' · '+desc;
      b.setAttribute('aria-pressed',active);
      b.setAttribute('aria-label',b.title);
      b.tabIndex=active?0:-1;
      b.onclick=()=>{method=j;row=r;render('cell');};
      b.onkeydown=e=>{
        const shift={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key];
        if(!shift)return;
        e.preventDefault();
        row=Math.max(0,Math.min(7,r+shift[0]));method=Math.max(0,Math.min(7,j+shift[1]));
        render('grid');
      };
      line.append(b);
    });
    board.append(line);
  });
  const result=el('div','gridline grade');
  result.append(el('span','','Test'));
  for(const w of pack.writes){
    const ok=pass(w,side);
    result.append(el('span',!verified(w)?w.status:ok?'passed':'failed',!verified(w)?'—':ok?'Pass':'Fail'));
  }
  board.append(result);
  const physical=count(pack.writes,verified);
  $('side-score').textContent=physical?count(pack.writes,w=>pass(w,side))+' of '+physical+' verified passed':'No verified writes';
  $('side-info').textContent=side==='fit'?'T1–T3 are fitted targets. P1–P5 protect original winners.':
    'Three new phrasings and five separate controls. The row numbers restart here.';
}
function matches(){
  const pack=panel();
  const listed=pack.matches;
  const box=$('matches');
  box.replaceChildren();
  let conflicts=0;
  for(const [i,j] of listed){
    const cross=i<3&&j>=3;
    const clash=cross&&!pack.parent.fit.hits[i];
    conflicts+=+clash;
    const b=el('button',clash?'lost':'kept',rows[i]+' + '+rows[j]+' · '+(clash?'Clash':cross?'Aligned':'Shared'));
    b.setAttribute('aria-pressed',side==='fit'&&(row===i||row===j));
    b.onclick=()=>{side='fit';row=row===i?j:i;render('grid');};
    box.append(b);
  }
  $('match-count').textContent=listed.length?listed.length+' shared · '+word(conflicts,'conflict'):'';
  $('conflict').textContent=!listed.length?'No identical fitted prefixes reported. Other constraints may still compete.':
    'Select a pair to alternate between its fit rows. '+
    (conflicts?'A clash requires two different winners at one identical input. Fixing that target would change its protected winner. ':'')+
    (listed.length>conflicts?'An already correct target agrees with the original winner. ':'')+
    'These pairs alone do not grade the write.';
}
function detail(){
  const w=panel().writes[method], base=panel().parent[side], k=category(w);
  const label=side==='fit'?'Fit':'Transfer';
  $('method').textContent=names[method]+' · Job '+(job+1);
  $('contrast').textContent=methods[method];
  $('result').className=k;
  $('result').textContent=verified(w)?'Verified · '+labels[k]:labels[k];
  $('weight').textContent='Relative weight change · '+(w.relative===null?'unavailable':w.relative);
  $('evidence-panel').hidden=!verified(w);
  if(!verified(w)){
    $('plot').replaceChildren();
    $('precise').replaceChildren();
    $('summary').replaceChildren(el('p','',k==='absent'?'No candidate was available. No physical outcome is recorded.':
      'This proposal exceeded its limit. Both sides are ungraded.'));
    return;
  }
  const body=table($('summary'),['Side','Fixed','Lost','P flips','Forecast','Replay']);
  for(const s of ['fit','transfer']){
    const r=w.sides[s].actual, line=el('tr',s===side?'selected':'');
    line.append(el('th','',s==='fit'?'Fit':'Transfer'),el('td','',r.gained),el('td','',r.lost),el('td','',r.flips),
      el('td','',w.sides[s].forecast.passed?'Pass':'Fail'),el('td',r.passed?'passed':'failed',r.passed?'Pass':'Fail'));
    body.append(line);
  }
  const grade=outcome(w,row), result=w.sides[side];
  $('pin').textContent=label+' · '+rows[row]+' · '+(row<3?'Target':'Protected');
  $('change').textContent=grades[grade][1];
  $('change').className=grade;
  // Freeze the axis while stepping across writes for this prompt.
  const values=[base.margins[row]];
  for(const item of panel().writes){
    if(verified(item))values.push(item.sides[side].forecast.margins[row],item.sides[side].actual.margins[row]);
  }
  const bound=Math.max(...values.map(Math.abs))||1;
  const plot=$('plot');
  plot.replaceChildren();
  const raw=[], ties=[];
  for(const [key,name,obs] of [['base','Original',base],['predicted','Forecast',result.forecast],
    ['actual','Edited',result.actual]]){
    const m=obs.margins[row], hit=obs.hits[row], tie=obs.ties[row];
    const line=el('div','margin '+key),track=el('span','track');
    const end=50+46*(m/bound);
    const bar=el('b'),dot=el('i');
    bar.style.left=Math.min(50,end)+'%';
    bar.style.width=Math.abs(end-50)+'%';
    dot.style.left=end+'%';
    track.append(bar,dot);
    const verdict=(hit?'Hit':'Miss')+(tie?' *':'');
    const value=(m<0?'−':m>0?'+':'')+compact(Math.abs(m));
    line.append(el('span','',name),track,el('span','value',value),el('span','mark '+(hit?'passed':'failed'),verdict));
    line.title=name+' margin '+m+' · '+verdict+(tie?' tied top scores':'');
    plot.append(line);
    raw.push(String(m));
    if(tie)ties.push(name);
  }
  $('explain').textContent='Margins in logits. Positive favors the reference. The center is zero.'+
    (ties.length?' * Tied top scores on '+ties.join(' and ')+'. The recorded winner decides.':'');
  const same=result.actual.hits[row]===result.forecast.hits[row];
  $('precise').replaceChildren(
    el('strong','',same?'Forecast matched the hit status':'Forecast missed the hit status'),
    el('p','','Original → forecast → edited · '+raw.join(' → ')),
    el('p','','Predicted exposure from the factors · '+result.exposure[row]),
    el('p','',result.changed[row]?'The physical edit changed the original winner.':'The original winner stayed first.'));
}
function sample(){
  const body=table($('comparison'),['Method','Verified','Fit','Transfer','Both','Absent','Cap']);
  $('n').textContent=jobs.length+' per method';
  names.forEach((name,j)=>{
    const group=jobs.map(pack=>pack.writes[j]);
    const tr=el('tr',method===j?'current':'');
    const h=el('th'), b=el('button','',name);
    b.dataset.choose=j;
    b.setAttribute('aria-pressed',method===j);
    b.onclick=()=>{method=j;render('sample');};
    h.append(b);tr.append(h);
    for(const n of [count(group,verified),count(group,w=>pass(w,'fit')),count(group,w=>pass(w,'transfer')),
      ...['both','absent','over_cap'].map(k=>count(group,w=>category(w)===k))])tr.append(el('td','',n));
    body.append(tr);
  });
  $('trail').replaceChildren();
  jobs.forEach((pack,i)=>{
    const k=category(pack.writes[method]);
    const b=el('button',k,(i+1)+' '+initials[k]);
    b.dataset.job=i;
    b.title=names[method]+' · Job '+(i+1)+' · '+labels[k];
    b.setAttribute('aria-label',b.title);
    b.setAttribute('aria-current',i===job);
    b.onclick=()=>{job=i;render('jump');};
    $('trail').append(b);
  });
  $('trail-key').textContent=names[method]+' by job. ✓ both, F fit only, T transfer only, × neither, ∅ absent, ↑ over cap.';
}
function render(focus){
  $('jobs').value=job;
  $('selection').textContent=names[method]+' · '+rows[row];
  $('permalink').href='#job='+(job+1)+'&write='+names[method].toLowerCase()+'&side='+side+'&row='+rows[row];
  for(const b of $('sides').children)b.setAttribute('aria-pressed',b.dataset.side===side);
  grid();matches();detail();sample();
  if(focus==='sample')$('comparison').querySelector('[aria-pressed=true]').focus({preventScroll:true});
  if(focus==='cell'&&matchMedia('(max-width:900px)').matches){
    $('detail').focus({preventScroll:true});$('detail').scrollIntoView({block:'start'});
  }else if(['grid','cell','jump'].includes(focus)){
    $('matrix').querySelector('[aria-pressed=true]').focus({preventScroll:focus!=='grid'});
    if(focus==='jump')$('inspect').scrollIntoView({block:'start'});
  }
}
function fragment(){
  const m=/^#job=([1-9]|1[0-2])&write=([a-z]+)&side=(fit|transfer)&row=([TP][1-5])$/.exec(location.hash);
  if(!m)return;
  const j=names.findIndex(n=>n.toLowerCase()===m[2]), r=rows.indexOf(m[4]);
  if(+m[1]>jobs.length||j<0||r<0)return;
  job=Number(m[1])-1;method=j;side=m[3];row=r;
  render('jump');
}
$('jobs').onchange=()=>{job=+$('jobs').value;render();};
$('next').onclick=()=>{job=(job+1)%jobs.length;render();};
$('prev').onclick=()=>{job=(job+jobs.length-1)%jobs.length;render();};
for(const b of $('sides').children)b.onclick=()=>{side=b.dataset.side;render();};
window.addEventListener('hashchange',fragment);
overview();render();fragment();
"""
