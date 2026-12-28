"""Render a local, read-only comparison of six edit forecasts against physical replay."""

from base64 import b64encode
from hashlib import sha256
import json
from math import isfinite
import re


_RECIPES = ("T1R", "T1O", "T2R", "T2O", "T3R", "T3O")
_KINDS = ("held", "false", "missed", "neither")


def _need(ok, reason):
    # Do not echo rejected inputs. Names and identifiers may be private even in an error path.
    if not ok:
        raise ValueError("Invalid forecast report · "+reason)


def _number(x):
    return (type(x) is float and isfinite(x)) or (type(x) is int and abs(x) < 2**53)


def _scores(source, baseline=None):
    _need(type(source) is dict, "missing scores")
    hits, margins = source.get("hits"), source.get("margins")
    _need(type(hits) is list and len(hits) == 8 and all(type(h) is bool for h in hits),
          "expected eight recorded hit flags")
    _need(type(margins) is list and len(margins) == 8 and all(map(_number, margins)),
          "expected eight finite margins")
    # A zero margin can resolve either way. Use the recorded winner in that case.
    _need(all(m == 0 or (m > 0) == h for h,m in zip(hits, margins, strict=True)), "conflicting hit and margin")
    result = dict(hits=hits[:], margins=margins[:])
    if baseline is None:
        _need(all(hits[3:]), "the original protected winners must match")
        return result
    gain = sum(hits[:3])-sum(baseline["hits"][:3])
    lost = sum(before and not after for before,after in zip(baseline["hits"][:3], hits[:3], strict=True))
    flips = hits[3:].count(False)
    return dict(result, gain=gain, lost=lost, flips=flips, eligible=gain >= 2 and lost == flips == 0)


def _candidate(source, baseline):
    prediction = _scores(source.get("predicted"), baseline)
    actual = _scores(source.get("actual"), baseline)
    kind = (("held" if actual["eligible"] else "false") if prediction["eligible"]
            else ("missed" if actual["eligible"] else "neither"))
    change = source.get("change")
    _need(type(change) is dict and type(change.get("name")) is str and "relative" in change, "missing edit summary")
    changed, norm, relative = change.get("changed"), change.get("l2"), change["relative"]
    _need(type(changed) is int and 0 <= changed < 2**53 and _number(norm) and norm >= 0
          and (relative is None or _number(relative) and relative >= 0), "invalid edit summary")
    return dict(predicted=prediction, actual=actual, kind=kind, changed=changed, l2=norm, relative=relative)


def _payload(report):
    """Keep only the numeric measurements, typed flags and a closed set of status labels."""
    _need(type(report) is dict, "expected an object")
    identity = report.get("identity")
    _need(type(identity) is dict and type(identity.get("model_type")) is str and identity["model_type"]
          and type(identity.get("state_sha256")) is str and re.fullmatch("[a-fA-F0-9]{64}", identity["state_sha256"]),
          "missing model identity")
    jobs = report.get("jobs")
    _need(type(jobs) is list and 1 <= len(jobs) <= 12, "expected one to twelve jobs")
    seen, panels = set(), []
    counts = dict.fromkeys(_KINDS, 0)
    for job in jobs:
        _need(type(job) is dict and type(job.get("id")) is str and job["id"] and job["id"] not in seen,
              "missing or repeated job")
        seen.add(job["id"])
        baseline = _scores(job.get("baseline"))
        items = job.get("candidates")
        _need(type(items) is list and len(items) == 6, "expected six edits")
        recipes = {}
        for item in items:
            _need(type(item) is dict and type(item.get("id")) is str and item["id"] in _RECIPES
                  and item["id"] not in recipes, "unknown or repeated edit")
            recipes[item["id"]] = _candidate(item, baseline)
            counts[recipes[item["id"]]["kind"]] += 1
        panels.append(dict(baseline=baseline, candidates=[recipes[k] for k in _RECIPES]))
    return dict(jobs=panels, counts=counts)


def render(report):
    """Return self-contained HTML for a supplied replay report. No inference or file access.

    The page contains per-row numeric results and edit norms. Input names, job IDs,
    checkpoint hashes, token values and arbitrary extra fields are excluded. This
    checks internal consistency only. The caller authenticates the source record.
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
<title>Forecast check · Open Weight Harness</title>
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
  <noscript>Enable JavaScript to explore the recorded measurements.</noscript>
  <div class="intro">
    <div id="scope" class="kicker"></div>
    <h1 id="headline">Did the forecast hold up?</h1>
    <p id="summary"></p>
    <p>A pass requires at least two net target gains, every previous target hit retained and all five protected winners unchanged.</p>
  </div>
  <div id="kinds" role="group" aria-label="Jump to the next edit in a category"></div>
  <div class="columns">
    <section id="overview" aria-labelledby="overview-title">
      <div class="row"><h2 id="overview-title">All edits</h2><span id="total"></span></div>
      <p>Cells show forecast → measured net target gain. Choose a cell or use the counts above to cycle through a group.</p>
      <div id="matrix"></div>
      <p class="hint">T1–T3 choose the target anchor. R uses its raw activation. O removes the component along the mean of the protected activations when possible.</p>
      <details>
        <summary>Compare the two recipes</summary>
        <div id="recipes"></div>
        <p class="hint">Each job contributes three anchors per recipe. O can fall back to R. Matching edits still count as separate menu entries.</p>
      </details>
    </section>
    <section class="paper" id="inspect" tabindex="-1" aria-labelledby="selection">
      <div class="row">
        <h2 id="selection"></h2>
        <div class="row nav">
          <button id="prev" aria-label="Previous job">‹</button>
          <select id="job" aria-label="Select a job"></select>
          <button id="next" aria-label="Next job">›</button>
        </div>
      </div>
      <div id="choices" role="group" aria-label="Edit on this job"></div>
      <div id="note" aria-live="polite">
        <strong id="result"></strong>
        <p id="why"></p>
      </div>
      <div class="row small"><h3>Eight next-token margins</h3><span class="hint">Logits</span></div>
      <div id="grades">
        <div class="line legend">
          <span>Row</span>
          <span class="axis" id="bounds"></span>
          <span><i class="base"></i>Original</span>
          <span><i class="pred"></i>Forecast</span>
          <span><i class="meas"></i>Edited</span>
        </div>
        <div id="margins"></div>
      </div>
      <p class="hint" id="key">T rows track the requested token. P rows track their original winner. Positive margins favor that token.
        Select a row for exact values.</p>
      <div id="detail" aria-live="polite"></div>
      <div class="row small"><h3>Weight change</h3><span class="hint">Penultimate MLP</span></div>
      <div id="change"></div>
      <a href="#overview" class="back">Return to all edits</a>
    </section>
  </div>
  <details class="method">
    <summary>How to read the replay</summary>
    <p>The viewer opens on the first disagreement when there is one. Margin plots share a scale within each job.
      Each candidate starts from the same original weights for its job. The forecast estimates the final token scores
      while holding later computation and the final normalization denominator fixed. Physical replay measures a new
      forward pass after the down-projection edit. Only the recorded physical result decides eligibility.</p>
    <p>A margin is the reference logit minus its strongest alternative across the vocabulary. At zero, the
      recorded winner resolves the tie. A protected flip means the original winner changed, regardless of the
      alternative’s quality. These checks cover only the eight supplied rows per job.</p>
    <p>Counts describe candidate edits, including any duplicates. A pass establishes eligibility for this check.
      It does not certify a saved checkpoint, other model behavior or an editor’s ability to choose a candidate.</p>
  </details>
  <footer class="row"><span>Open Weight Harness · Forecast check</span><span>Numeric results only</span></footer>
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
  --purple:#654592;--lilac:#ede7fa;--mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
  background:var(--page);color:var(--ink);font:15px/1.45 "Avenir Next","Segoe UI",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums
}
* {box-sizing:border-box}
body,h1,h2,h3,p {margin:0}
h1,h2,h3,.brand,summary,strong {font-weight:650;line-height:1.16}
h1 {text-wrap:balance;font-size:clamp(27px,3.4vw,39px);letter-spacing:-.045em}
h2 {font-size:22px;letter-spacing:-.035em}
h3 {font-size:17px;letter-spacing:-.02em}
p,small,.muted,.hint,.usage,footer {color:var(--muted)}
p {font-size:14px;margin-top:6px;max-width:85ch}
.muted,.hint,.usage,small,footer {font-size:13px}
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


:root {--sand:#fff0dd;--amber:#8b4710;--neutral:#e8ece7;--forecast:#4264af}
.tag {font-size:13px;font-weight:550;color:var(--muted)}
.kicker {font-size:11px;text-transform:uppercase;color:var(--teal);font-weight:650;letter-spacing:.13em;margin-bottom:6px}
.intro p {max-width:none;margin-top:4px}
#summary {font-size:16px;color:var(--ink)}
.held {--fill:var(--wash);--tone:#005848}
.false {--fill:var(--alert);--tone:#912f20}
.missed {--fill:var(--lilac);--tone:#523480}
.neither {--fill:var(--neutral);--tone:#4b5b55}
#kinds {display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
#kinds button,.cell,#note {color:var(--tone);background:var(--fill)}
#kinds button {display:flex;align-items:center;text-align:left;border-color:transparent;gap:12px;
  padding:12px 16px;min-height:76px;border-radius:10px}
#kinds button:disabled {opacity:.72}
#kinds button b {font-size:32px;letter-spacing:-.045em}
#kinds button small {display:block;font-size:12px;font-weight:500;color:inherit;margin-top:3px}
#kinds button[aria-pressed=true],.cell[aria-pressed=true] {border-color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink)}
.columns {display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.3fr);gap:25px;align-items:start;margin:22px 0}
#overview,#inspect {scroll-margin-top:10px}
#overview {padding-top:6px}
#total {font-size:13px;color:var(--muted)}
#matrix {margin:13px 0}
.job {display:grid;grid-template-columns:32px repeat(6,minmax(0,1fr));gap:4px;margin-bottom:4px;text-align:center;
  align-items:center;color:var(--muted);font:550 12px/1.2 var(--mono)}
.job>span {padding:4px 0}
.job.active>span {color:var(--teal);font-weight:750}
.cell {font:600 12px/1 var(--mono);padding:3px 0;min-width:0;min-height:36px;border-color:transparent}
.cell .symbol {font:650 12px/1 system-ui,sans-serif;margin-right:3px}
.job .cell:nth-child(4),.job .cell:nth-child(6) {margin-left:3px}
details {margin-top:14px;padding-top:13px;border-top:1px solid var(--rule)}
details p {margin-top:10px}
#recipes table {width:100%;font-size:13px;border-collapse:collapse;margin-top:10px}
td,th {text-align:center;padding:5px}
td:first-child,th:first-child {text-align:left;padding-left:0}
thead th {font-weight:550;color:var(--muted)}
tbody tr {border-top:1px solid var(--rule)}
.paper {background:var(--paper);border:1px solid var(--rule);border-radius:14px;padding:18px 20px}
.nav {gap:4px}
.nav button {font:22px/1 system-ui;width:33px;padding:1px 2px 4px}
.nav select {padding-inline:6px;max-width:114px}
#choices {display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:4px;margin:13px 0}
#choices button {font:550 13px/1 var(--mono);padding:5px 2px}
#choices button[aria-pressed=true] {background:var(--teal);color:white;border-color:var(--teal)}
#choices button:nth-child(3),#choices button:nth-child(5) {margin-left:4px}
#note {padding:11px 13px;border-radius:8px}
#note p span {display:block}
#note p {margin-top:4px;font-size:13px;color:inherit;max-width:none}
.small {margin:16px 0 8px}
.line {display:grid;width:100%;grid-template-columns:33px minmax(70px,1fr) repeat(3,minmax(64px,76px));
  gap:5px;align-items:center;font:550 13px/1.2 var(--mono);text-align:center}
.legend {font:550 12px/1.3 "Avenir Next","Segoe UI",system-ui,sans-serif;color:var(--muted);padding-bottom:6px}
.legend>span {display:flex;align-items:center;justify-content:center;gap:5px}
.legend .axis {justify-content:space-between;font:500 11px/1.25 var(--mono)}
.legend i,.track i {display:inline-block;flex:none;pointer-events:none}
.base {height:16px;width:2px;background:#7d8a85}
.pred {width:10px;height:10px;background:var(--forecast);transform:rotate(45deg)}
.meas {border-radius:100%;width:10px;height:10px;background:var(--ink);border:1px solid var(--paper)}
#margins button {border:0;padding:0;min-height:36px;border-radius:0;border-top:1px solid var(--rule)}
#margins button:nth-child(4) {border-top:2px solid #b6c6bd}
#margins button[aria-pressed=true] {background:#f0f5ef}
#margins button[aria-pressed=true]>b {color:var(--teal);text-decoration:underline;text-underline-offset:4px}
.track {position:relative;align-self:stretch;margin:0 5px;
  background:linear-gradient(90deg,#fff5f0 0 50%,#f2f8f3 50% 100%)}
.track:before,.track:after {content:"";position:absolute;background:#d1dcd6}
.track:before {height:100%;left:50%;width:1px}
.track:after {height:1px;left:0;right:0;top:50%}
.track i {position:absolute;z-index:1;top:50%;translate:-50% -50%}
.track .gap {height:3px;background:#8999ac;translate:0 -50%}
.val {padding:5px 1px;border-radius:4px;white-space:nowrap}
.val.fixed {background:var(--wash);color:var(--teal)}
.val.lost {background:var(--alert);color:var(--loss)}
#key {max-width:none}
#detail {font-size:13px;padding:9px 11px;margin-top:7px;background:#f1f3ed;border-radius:6px;overflow-wrap:anywhere}
#detail p {font-size:13px;margin:3px 0 0;max-width:none}
#change {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}
#change div {padding-left:9px;border-left:2px solid var(--rule);overflow-wrap:anywhere}
#change strong {display:block;font-size:15px}
#change small {font-size:12px;color:var(--muted)}
.back {display:none}
.method {margin:4px 0 22px}
footer {padding:15px 0 26px;border-top:1px solid var(--rule)}
@media(max-width:1050px) {
  .wrap {width:96%}
  .columns {gap:15px;grid-template-columns:minmax(0,1fr) minmax(0,1.36fr)}
  .paper {padding:14px}
  .job {grid-template-columns:28px repeat(6,minmax(0,1fr));gap:3px}
  .cell {font-size:11px}
  .cell .symbol {margin-right:1px}
  #kinds button {gap:9px;padding:9px 12px}
  .line {grid-template-columns:30px minmax(58px,1fr) repeat(3,64px);gap:3px}
}
@media(max-width:890px) {
  .columns {grid-template-columns:1fr;gap:20px}
  .wrap {width:94%;max-width:710px}
  .cell {font-size:13px;min-height:37px}
  .line {grid-template-columns:32px minmax(62px,1fr) repeat(3,78px)}
  #kinds {grid-template-columns:1fr 1fr;gap:6px}
  #kinds button {min-height:60px;padding:8px 13px}
  .back {display:inline-block;margin-top:15px}
}
@media(max-width:570px) {
  .wrap {width:95%}
  header .row {min-height:52px;gap:6px}
  .brand {font-size:16px;gap:6px}
  .brand svg {width:21px}
  .tag {font-size:12px}
  .intro {padding:16px 0}
  #summary {font-size:14px}
  h1 {font-size:28px}
  h2 {font-size:20px}
  h3 {font-size:16px}
  .kicker {font-size:10px;letter-spacing:.09em}
  #kinds button {font-size:13px;gap:8px;padding:7px 9px}
  #kinds button b {font-size:25px}
  #kinds button small {font-size:11px}
  .columns {margin:15px 0}
  .job {grid-template-columns:24px repeat(6,minmax(0,1fr));gap:3px}
  .cell,.job {font-size:11px}
  .cell .symbol {font-size:10px}
  .paper {padding:12px 10px}
  .line {grid-template-columns:24px minmax(50px,1fr) repeat(3,57px);gap:2px;font-size:11px}
  .legend>span {gap:2px}
  .pred,.meas {width:8px;height:8px}
  .legend .axis {font-size:10px;gap:1px}
  #change strong {font-size:14px}
  #change div {padding-left:6px}
  #note {padding:10px 9px}
  #detail {padding:8px}
  .hint,#total {font-size:12px}
  .nav {gap:3px}
}
@media(max-width:370px) {
  .brand svg {display:none}
  #kinds button {font-size:12px;gap:6px}
  .nav button {width:27px}
  .nav select {font-size:13px}
  .job {gap:2px}
  .cell {font-size:10px}
  .job .cell:nth-child(4),.job .cell:nth-child(6) {margin-left:0}
  .line {font-size:10px;grid-template-columns:20px minmax(48px,1fr) repeat(3,53px)}
  .legend .axis {font-size:9px}
  #recipes table {font-size:12px}
  #change strong {font-size:13px}
}
"""

_SCRIPT = """
'use strict';
const $=id=>document.getElementById(id);
const {jobs,counts}=JSON.parse($('evidence').textContent);
const names=['T1R','T1O','T2R','T2O','T3R','T3O'];
const kinds={
  held:['✓','Held up','Pass → pass'],
  false:['!','False safe','Pass → fail'],
  missed:['◇','Missed','Fail → pass'],
  neither:['·','Neither','Fail → fail']
};
const all=jobs.flatMap(job=>job.candidates);
const el=(tag,cls='',text)=>{
  const x=document.createElement(tag);
  if(cls)x.className=cls;
  if(text!==undefined)x.textContent=text;
  return x;
};
const rowName=i=>i<3?'T'+(i+1):'P'+(i-2);
const jobName=i=>'Job '+(i+1);
const net=x=>x>0?'+'+x:String(x);
const word=(n,s)=>n+' '+s+(n===1?'':'s');
function short(x){
  if(x===0)return '0';
  if(Math.abs(x)>=.005 && Math.abs(x)<1000)return x.toFixed(2);
  const s=x.toExponential(1).replace('e+','e');
  return s.length>8?x.toExponential(0):s;
}
const norm=x=>x===null?'Unavailable':x>=1e307?String(x):String(+x.toPrecision(4));
let index=all.findIndex(c=>c.kind==='false'||c.kind==='missed');
if(index<0)index=Math.max(0,all.findIndex(c=>c.kind==='held'));
let row=0;
function overview(){
  const forecast=counts.held+counts.false, passed=counts.held+counts.missed;
  const n=jobs.filter(j=>j.candidates.some(c=>c.actual.eligible)).length;
  $('scope').textContent='Forecast check · '+word(jobs.length,'job')+' · 6 edits each';
  $('headline').textContent=forecast===0?'No edit was forecast to pass':
    forecast===1?(counts.held?'The single projected pass held up':'The single projected pass fell short'):
    counts.held+' of '+forecast+' forecast passes held up';
  const scope=jobs.length===1?' in this job':(passed?' in '+n+' of ':' across ')+jobs.length+' jobs';
  const exact=all.filter(c=>c.predicted.gain===c.actual.gain).length;
  $('summary').textContent='Replay found '+(passed?word(passed,'qualifying edit'):'no qualifying edits')+scope+
    '. Net gains matched on '+exact+' of '+all.length+' edits.';
  $('total').textContent=all.length+' measured';
  for(const [k,[symbol,name,desc]] of Object.entries(kinds)){
    const b=el('button',k), label=el('span','',symbol+' '+name);
    b.dataset.kind=k;
    label.append(el('small','',desc));
    b.append(el('b','',counts[k]),label);
    b.disabled=!counts[k];
    b.title=counts[k]?'Jump to next '+name.toLowerCase()+' edit':name;
    b.setAttribute('aria-label',name+', '+counts[k]+'. '+desc+'. '+(b.disabled?'':'Jump to next.'));
    b.onclick=()=>{
      for(let j=1;j<=all.length;j++){
        const target=(index+j)%all.length;
        if(all[target].kind===k){select(target,true);break;}
      }
    };
    $('kinds').append(b);
  }
  const heading=el('div','job');
  for(const s of ['Job',...names])heading.append(el('span','',s));
  $('matrix').append(heading);
  jobs.forEach((job,i)=>{
    $('job').add(new Option(jobName(i),i));
    const line=el('div','job');
    line.dataset.job=i;
    line.append(el('span','',i+1));
    job.candidates.forEach((c,j)=>{
      const [symbol,status]=kinds[c.kind];
      const b=el('button','cell '+c.kind);
      b.append(el('span','symbol',symbol),c.predicted.gain+'→'+c.actual.gain);
      b.dataset.index=6*i+j;
      b.title=jobName(i)+' · '+names[j]+' · '+status+'. Net target gain '+c.predicted.gain+' → '+
        c.actual.gain+'. Protected flips '+c.predicted.flips+' → '+c.actual.flips+'.';
      b.setAttribute('aria-label',b.title);
      b.onclick=()=>select(6*i+j,true);
      line.append(b);
    });
    $('matrix').append(line);
  });
  names.forEach((name,j)=>{
    const b=el('button','',name);
    b.onclick=()=>select(6*Math.floor(index/6)+j);
    b.dataset.recipe=j;
    $('choices').append(b);
  });
  const table=el('table'), top=el('thead'), tr=el('tr'), body=el('tbody');
  for(const label of ['Key','Edits','Held','False safe','Missed','Neither'])tr.append(el('th','',label));
  top.append(tr);
  for(const [i,label] of ['Raw','O'].entries()){
    const items=all.filter((_,j)=>j%2===i);
    const line=el('tr');
    line.append(el('th','',label),el('td','',items.length));
    for(const k of Object.keys(kinds))line.append(el('td','',items.filter(c=>c.kind===k).length));
    body.append(line);
  }
  table.append(top,body);
  $('recipes').append(table);
  $('recipes').parentElement.open=jobs.length<=4;
}
function select(n,focus=false){
  index=n;
  const i=Math.floor(index/6), j=index%6;
  const job=jobs[i], c=all[index];
  $('job').value=i;
  $('selection').textContent=jobName(i)+' · '+names[j];
  for(const b of $('kinds').children)b.setAttribute('aria-pressed',b.dataset.kind===c.kind);
  for(const line of document.querySelectorAll('[data-job]'))line.classList.toggle('active',+line.dataset.job===i);
  for(const b of document.querySelectorAll('[data-index]'))b.setAttribute('aria-pressed',+b.dataset.index===index);
  for(const b of document.querySelectorAll('[data-recipe]'))b.setAttribute('aria-pressed',+b.dataset.recipe===j);
  $('note').className=c.kind;
  $('result').textContent=kinds[c.kind][1]+' · '+kinds[c.kind][2];
  const summary=s=>net(s.gain)+' net, '+word(s.lost,'prior hit')+' lost, '+word(s.flips,'protected flip')+'.';
  $('why').replaceChildren(el('span','','Forecast '+summary(c.predicted)),el('span','','Edited '+summary(c.actual)));
  const metric=(name,value)=>{
    const m=el('div');
    m.append(el('strong','',value),el('small','',name));
    return m;
  };
  $('change').replaceChildren(metric('Cells changed',c.changed.toLocaleString('en-US')),
    metric('L2 of change',norm(c.l2)),metric('L2 / original L2',norm(c.relative)));
  const compare=c.actual.hits;
  row=compare.findIndex((h,k)=>h!==c.predicted.hits[k]);
  if(row<0)row=Math.max(0,compare.findIndex((h,k)=>h!==job.baseline.hits[k]));
  chart(job,c);
  if(focus && matchMedia('(max-width:890px)').matches){
    $('inspect').focus({preventScroll:true});
    $('inspect').scrollIntoView({block:'start'});
  }
}
function chart(job,c){
  const series=[job.baseline,c.predicted,c.actual];
  const scale=Math.max(...[...job.baseline.margins,...job.candidates.flatMap(v=>
    [...v.predicted.margins,...v.actual.margins])].map(Math.abs))||1;
  const label=short(scale).length<=5?short(scale):'';
  $('bounds').title='Scale −'+scale+' to +'+scale;
  $('bounds').replaceChildren(el('span','','−'+label),el('span','','0'),el('span','','+'+label));
  $('margins').replaceChildren();
  for(let i=0;i<8;i++){
    const item=el('button','line');
    item.dataset.row=i;
    const track=el('span','track');
    track.setAttribute('aria-hidden','true');
    const x=series.map(s=>50+46*(s.margins[i]/scale));
    const mark=(cls,left)=>{
      const m=el('i',cls);
      m.style.left=left+'%';
      track.append(m);
      return m;
    };
    mark('gap',Math.min(x[1],x[2])).style.width=Math.abs(x[2]-x[1])+'%';
    ['base','pred','meas'].forEach((cls,k)=>mark(cls,x[k]));
    item.append(el('b','',rowName(i)),track);
    const full=series.map((s,k)=>{
      const m=s.margins[i], hit=s.hits[i];
      const changed=hit!==job.baseline.hits[i];
      const val=el('span','val'+(changed?(hit?' fixed':' lost'):''),m===0?(hit?'0✓':'0×'):short(m));
      item.append(val);
      return ['Original','Forecast','Edited'][k]+' '+m+' ('+(hit?'hit':'miss')+')';
    });
    item.title=rowName(i)+' · '+full.join(' · ');
    item.setAttribute('aria-label',item.title);
    item.onclick=()=>inspect(i);
    $('margins').append(item);
  }
  function inspect(i){
    row=i;
    for(const b of $('margins').children)b.setAttribute('aria-pressed',+b.dataset.row===row);
    const [orig,pred,actual]=series.map(s=>s.hits[i]);
    const status=orig?(actual?'Kept':'Lost'):actual?'Gained':'Still missed';
    const verdict=pred===actual?'Forecast agreed':'Forecast disagreed';
    const exact=series.map(s=>String(s.margins[i]));
    $('detail').replaceChildren(el('strong','',rowName(i)+' · '+status+' · '+verdict),
      el('p','','Original '+exact[0]+' · Forecast '+exact[1]+' · Edited '+exact[2]+'.'+
        (series.some(s=>s.margins[i]===0)?' Zero is a tie. ✓ hit, × miss.':'')));
  }
  inspect(row);
}
$('job').onchange=()=>select(6*Number($('job').value)+index%6);
$('next').onclick=()=>select((index+6)%all.length);
$('prev').onclick=()=>select((index+all.length-6)%all.length);
$('next').disabled=$('prev').disabled=$('job').disabled=jobs.length===1;
overview();
select(index);
"""
