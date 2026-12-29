"""Render a checked token comparison as standalone HTML. No model or file I/O."""

from base64 import b64encode
from hashlib import sha256
import json
from math import isfinite
import re


_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_COUNTS = ("target", "protect", "pair_gains", "pair_losses", "top_gains", "top_losses",
           "pair_gains_without_top", "greedy_gains", "greedy_losses", "old_supported",
           "old_losses", "winner_changes")


def _need(condition):
    if not condition:
        raise ValueError("Invalid token comparison display")


def _name(text):
    _need(type(text) is str and _NAME.fullmatch(text))
    return text


def _integer(value, low, high):
    _need(type(value) is int and low <= value <= high)
    return value


def _side(side, width, new, old):
    _need(type(side) is dict)
    other = _integer(side.get("other_id"), 0, width-1)
    _need(other not in (new, old))
    winner = _integer(side.get("winner"), 0, width-1)
    _need(winner in (new, old, other) and type(side.get("tie")) is bool)
    item = dict(other_id=other, other_count=_integer(side.get("other_count"), 1, width-2),
                winner=winner, tie=side["tie"])
    for key in ("new_logit", "old_logit", "other_logit", "pair_gap", "top_gap"):
        value = side.get(key)
        limit = 2e20 if key.endswith("gap") else 1e20
        _need(type(value) in (int, float) and -limit <= value <= limit and isfinite(value))
        item[key] = value
    return item


def _categories(row):
    """Only group the reported outcomes for display. The caller owns scoring."""
    a, b = row["before"], row["after"]
    yield row["role"]
    if row["role"] == "protect":
        if a["old_logit"] > a["new_logit"]:
            yield "old_supported"
            if b["old_logit"] <= b["new_logit"]:
                yield "old_losses"
        if a["winner"] != b["winner"]:
            yield "winner_changes"
    else:
        pair_a, pair_b = (s["new_logit"] > s["old_logit"] for s in (a, b))
        top_a, top_b = (s["new_logit"] > max(s["old_logit"], s["other_logit"]) for s in (a, b))
        if not pair_a and pair_b and not top_b:
            yield "pair_gains_without_top"
        for prefix, before, after in (("pair", pair_a, pair_b), ("top", top_a, top_b),
                                      ("greedy", a["winner"] == row["new_id"],
                                       b["winner"] == row["new_id"])):
            if before != after:
                yield prefix + ("_gains" if after else "_losses")


def _display(report):
    _need(type(report) is dict and type(report.get("format")) is int and report["format"] == 1
          and report.get("release_authorized") is False)
    width = _integer(report.get("width"), 3, 2_000_000)
    vocabulary = _name(report.get("vocabulary"))
    records, counts = report.get("rows"), report.get("counts")
    _need(type(records) is list and 1 <= len(records) <= 4096)
    _need(type(counts) is dict and counts.keys() == set(_COUNTS))
    rows, seen = [], set()
    groups = {key:[] for key in _COUNTS}
    for i, r in enumerate(records):
        _need(type(r) is dict and type(r.get("role")) is str and r["role"] in ("target", "protect"))
        case = _name(r.get("id"))
        _need(case not in seen)
        seen.add(case)
        new, old = (_integer(r.get(k), 0, width-1) for k in ("new_id", "old_id"))
        _need(new != old)
        row = dict(id=case, role=r["role"], new_id=new, old_id=old,
                   before=_side(r.get("before"), width, new, old),
                   after=_side(r.get("after"), width, new, old))
        rows.append(row)
        for key in _categories(row):
            groups[key].append(i)
    for key in groups:
        _need(_integer(counts[key], 0, len(rows)) == len(groups[key]))
    return dict(vocabulary=vocabulary, width=width, rows=rows, groups=groups)


def _digest(source):
    return b64encode(sha256(source.encode()).digest()).decode("ascii")


def render(report: dict) -> str:
    """Build an offline viewer for a v1 report from the token comparison CLI."""
    data = json.dumps(_display(report), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    data = data.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    return (_PAGE.replace("/*STYLEHASH*/", _digest(_STYLE)).replace("/*HASH*/", _digest(_SCRIPT))
            .replace("/*CSS*/", _STYLE).replace("/*JS*/", _SCRIPT).replace("/*DATA*/", data))


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; base-uri 'none'; form-action 'none'; style-src 'sha256-/*STYLEHASH*/'; script-src 'sha256-/*HASH*/'">
<title>Next-token comparison · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap row">
  <span class="brand">Open Weight Harness</span>
  <span>Next-token comparison</span>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to inspect these saved scores offline.</noscript>
  <h1 id="headline"></h1>
  <p id="summary"></p>
  <div id="filters" role="group" aria-label="Filter cases">
    <select id="more" aria-label="More filters"><option value="">More filters</option></select>
  </div>
  <section id="inspect" aria-labelledby="selected" tabindex="-1">
    <div class="row toolbar">
      <div class="selection" role="status" aria-atomic="true">
        <div class="row"><h2 id="selected"></h2><span id="outcome"></span></div>
        <p id="explain"></p>
      </div>
      <div class="nav">
        <button id="prev" aria-label="Previous case">←</button>
        <button id="next" aria-label="Next case">→</button>
        <span id="position"></span>
        <a href="#" id="link">Link to this case</a>
      </div>
    </div>
    <div class="columns">
      <section aria-labelledby="axis-title">
        <h3 id="axis-title">Did the new token pull ahead?</h3>
        <div id="margins">
          <div class="axis">
            <span class="before">○ Before</span>
            <div class="ticks"><span>Behind</span><span>Tie</span><span>Ahead</span></div>
            <span class="after">◆ After</span>
          </div>
          <div id="pair"></div><div id="vocab"></div>
        </div>
        <p class="hint" id="scale"></p>
      </section>
      <section aria-labelledby="score-title">
        <h3 id="score-title">Which token won?</h3>
        <table id="scores" aria-labelledby="score-title">
          <thead><tr><th scope="col">Logits</th><th scope="col">Before</th><th scope="col">After</th></tr></thead>
          <tbody></tbody>
        </table>
        <p class="hint" id="winner-note"></p>
      </section>
    </div>
  </section>
  <section aria-labelledby="cases-title" id="list">
    <div class="row">
      <h2 id="cases-title">Cases</h2>
      <label>Find an ID <input id="search" type="search" maxlength="96" autocomplete="off" spellcheck="false"></label>
    </div>
    <p class="hint" id="range" role="status"></p>
    <table id="cases" aria-labelledby="cases-title">
      <thead><tr>
        <th scope="col">ID</th><th scope="col">Role</th><th scope="col">Pair margin</th>
        <th scope="col">Vocabulary margin</th><th scope="col">Winner ID</th><th scope="col">Result</th>
      </tr></thead>
      <tbody></tbody>
    </table>
    <div class="nav" id="pages">
      <button id="earlier">Previous page</button>
      <button id="later">Next page</button>
    </div>
  </section>
  <details>
    <summary>How to read these checks</summary>
    <p>For the pair, subtract the old token’s logit from the new one.
      For the vocabulary, subtract the strongest rival’s logit from the new one.
      Only a positive margin counts as a strict win. A gain moves from a tie or loss to a strict win.
      A loss includes dropping from a win to a tie.</p>
    <p>For targets, pair-only gains are new strict wins against the old token that fail to beat every rival.
      Greedy gains and losses follow the winner ID. For protected cases, old losses count prior strict
      old-over-new preferences that became ties or reversed.</p>
    <p>The other token is the strongest choice outside the pair in each pass. It can change.
      The winner is the highest scoring token, with ties resolved by lowest numeric token ID.
      A new winner on a protected case deserves inspection. Its correctness is unknown.</p>
    <p>This report relies on matching tokenizers, prompt boundaries and complete, unfiltered vocabulary searches
      in the supplied exports. It cannot check how the scores were produced or predict a whole answer.
      Keep this file private if the IDs or scores are sensitive.</p>
  </details>
  <footer class="row"><span id="source"></span><span>Offline diagnostic. No release authorized.</span></footer>
</main>
<template id="track">
  <svg viewBox="0 0 340 30" aria-hidden="true">
    <path d="M13 15H327 M13 10V20 M327 10V20" stroke="#dedede"/>
    <path d="M170 0V30" stroke="#616161"/>
    <line y1="15" y2="15" stroke="#0a0a0a" stroke-width="2.5"/>
    <circle cy="15" r="10" stroke-width="2.5" stroke="#0a0a0a" fill="#fff"/>
    <path class="end" d="M0 6 L9 15 L0 24 L-9 15Z" fill="#0a0a0a" stroke="#fff" stroke-width="1.5"/>
  </svg>
</template>
<script type="application/json" id="evidence">/*DATA*/</script>
<script>/*JS*/</script>
</body>
</html>
"""


_STYLE = """
:root {
  color-scheme:light;--paper:#fff;--ink:#0a0a0a;--text:#2a2a2a;--muted:#616161;--rule:#dedede;--wash:#f5f5f5;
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
#headline {margin-top:clamp(24px,3vw,42px)}
#summary {font-size:16px;margin-top:10px;max-width:90ch}
#filters,.nav {display:flex;align-items:center;flex-wrap:wrap;gap:8px}
#filters {margin:22px 0}
#filters b {font-weight:550;margin-left:8px}
#filters button[aria-pressed=true],#more.active {color:var(--paper);background:var(--ink);border-color:var(--ink)}
#more {width:144px}
#more.active {width:auto}
#inspect {border:1px solid var(--rule);border-radius:18px;scroll-margin-top:12px}
.toolbar {padding:22px 24px;gap:16px;border-bottom:1px solid var(--rule)}
.selection .row {justify-content:flex-start}
#outcome {padding:4px 10px;font-weight:550;border-radius:999px;font-size:13px}
.good {background:var(--ink);color:var(--paper)}
.caution {border:1px solid var(--ink);color:var(--ink)}
.change,.stable {background:var(--wash)}
.stable {color:var(--muted)}
#explain {font-size:15px}
.nav button {font-size:18px;line-height:1;width:38px;padding:0}
#position {margin-inline:3px 10px}
label,#position {color:var(--muted);font-size:13px}
.columns {display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:28px;padding:24px}
.columns section+section {padding-left:28px;border-left:1px solid var(--rule)}
#margins {margin-top:19px}
.axis,.track {display:grid;grid-template-columns:76px minmax(0,1fr) 76px;gap:10px;align-items:center}
.axis {font-size:13px}
.axis .ticks {display:grid;grid-template-columns:repeat(3,1fr);font-size:12px;color:var(--muted)}
.ticks span:nth-child(2) {text-align:center}
.ticks span:last-child,.before {text-align:right}
.before,.after {font-weight:550;color:var(--ink)}
.track svg {width:100%;display:block}
.label {font-size:14px;margin:14px 0 3px;font-weight:500}
#scale,#winner-note {margin-top:14px;max-width:72ch}
table {width:100%;border-collapse:collapse;text-align:right;table-layout:fixed;font-size:14px;margin-top:10px}
th {font-weight:500}
th,td {padding:8px}
thead th {font-size:13px;color:var(--muted)}
th:first-child {text-align:left}
#scores th:first-child {width:28%;padding-left:0}
#scores td:last-child,#scores th:last-child {padding-right:0}
tbody tr {border-top:1px solid var(--rule)}
#scores small {display:block;color:var(--muted);font-size:12px}
#scores tbody tr:last-child>* {font-weight:600;color:var(--ink)}
#list,details,footer {margin:28px 0}
#search {width:190px;margin-left:6px;font-weight:400}
#range {margin-top:4px}
#cases thead th:first-child {width:19%}
#cases thead th:nth-child(2) {width:11%}
#cases tbody tr[data-selected] {background:var(--wash);box-shadow:inset 3px 0 var(--ink)}
#cases button {font-size:14px;font-weight:550;text-decoration:underline;text-underline-offset:3px;
  color:var(--ink);background:transparent;padding:4px 6px;border:none;min-height:30px;text-align:left}
#cases button:hover {text-decoration-thickness:2px}
#cases td:last-child {font-weight:550}
#pages {justify-content:flex-end;margin-top:12px}
#pages button {width:auto;font-size:14px;padding-inline:14px}
[hidden] {display:none!important}
details,footer {border-top:1px solid var(--rule);padding-top:20px}
details p {max-width:78ch;margin:10px 0}
@media(max-width:1020px) {
  .columns {gap:16px;padding:18px}
  .columns section+section {padding-left:16px}
  .toolbar {padding:18px}
  .axis,.track {grid-template-columns:64px minmax(0,1fr) 64px;font-size:13px;gap:6px}
  #filters button,#more {font-size:13px;padding:6px 10px}
}
@media(max-width:830px) {
  .columns {grid-template-columns:minmax(0,1fr)}
  .columns section+section {padding:16px 0 0;border-left:0;border-top:1px solid var(--rule)}
  #summary,#explain {font-size:14px}
  #cases {font-size:13px}
  #cases td,#cases th {padding-inline:3px}
}
@media(max-width:660px) {
  #cases thead {position:absolute;width:1px;height:1px;clip-path:inset(50%);overflow:hidden}
  #cases tbody {display:block;width:100%}
  #cases tbody tr {display:grid;grid-template-columns:minmax(0,1fr) auto;gap:4px 12px;padding:12px}
  #cases th,#cases td,#cases button {padding:0}
  #cases button {min-height:32px}
  #cases td:nth-child(2) {align-self:center}
  #cases td:nth-child(n+3) {grid-column:1/-1;display:flex;justify-content:space-between;gap:8px}
  #cases td:nth-child(n+3)::before {content:attr(data-label);content:attr(data-label) / "";
    color:var(--muted);font-weight:400;text-align:left}
}
@media(max-width:530px) {
  header {font-size:12px}
  header .row {min-height:54px;gap:6px}
  .brand {font-size:16px}
  h2 {font-size:20px}
  h3 {font-size:16px}
  #filters {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;margin:18px 0}
  #filters button {display:flex;justify-content:space-between;align-items:center;text-align:left;font-size:12px}
  #filters b {margin-left:4px}
  #more,#more.active {font-size:12px;width:100%}
  .toolbar,.columns {padding:16px 13px}
  .toolbar .nav {width:100%;gap:6px}
  #link {margin-left:auto}
  #position,.hint,a {font-size:12px}
  #position {margin-inline:2px}
  .axis,.track {grid-template-columns:54px minmax(0,1fr) 54px;gap:5px;font-size:12px}
  .axis .ticks {font-size:11px}
  #margins {margin-top:12px}
  .label {font-size:13px;margin-top:12px}
  #search {width:142px}
  #scores td,#scores th {font-size:13px;padding-inline:4px}
  #list,details,footer {margin-block:20px}
}
@media(forced-colors:active) {
  button[aria-pressed=true],#more.active {outline:2px solid currentColor;outline-offset:-4px}
  #cases tr[data-selected] {outline:2px solid Highlight}
}
"""


_SCRIPT = """
'use strict';
const $ = id => document.getElementById(id);
const {rows,groups,vocabulary,width} = JSON.parse($('evidence').textContent);
groups.all = rows.map((r,i)=>i);
const labels = {
  all:'All cases', pair_gains_without_top:'Pair only', top_gains:'Vocabulary gains',
  old_losses:'Old losses', winner_changes:'Winner changes', target:'Targets', protect:'Protected cases',
  pair_gains:'Pair gains', pair_losses:'Pair losses', top_losses:'Vocabulary losses',
  greedy_gains:'Greedy gains', greedy_losses:'Greedy losses', old_supported:'Old favored before'
};
const quick = ['all','pair_gains_without_top','top_gains','old_losses','winner_changes'];
const count = k => groups[k].length;
const members = new Map(Object.entries(groups).map(([k,list])=>[k,new Set(list)]));
const has = (k,i) => members.get(k).has(i);
const PAGE = 16;
let filter='all', index=0, subset=[], page=0;

function el(tag,text='',cls='') {
  const n=document.createElement(tag);
  n.textContent=text;
  if(cls) n.className=cls;
  return n;
}
function heading(text) {
  const th=el('th',text);
  th.scope='row';
  return th;
}
function fixed(n) {
  if(!n) return '0';
  const v=Math.abs(n);
  return (n<0?'−':'+')+(v<0.001 || v>=1000 ? v.toExponential(2) : String(+v.toFixed(3)));
}
function outcome(i) {
  if(has('protect',i)) {
    if(has('old_losses',i)) return ['Old preference lost','caution'];
    if(has('winner_changes',i)) return ['Winner changed','change'];
    return ['Winner kept','stable'];
  }
  if(has('pair_gains_without_top',i)) return ['Pair only','caution'];
  if(has('top_losses',i)) return ['Vocabulary loss','caution'];
  if(has('top_gains',i)) return ['Vocabulary gain','good'];
  if(has('pair_losses',i)) return ['Pair loss','caution'];
  if(has('greedy_gains',i)) return ['Greedy gain','change'];
  if(has('greedy_losses',i)) return ['Greedy loss','change'];
  return [rows[i].after.top_gap>0?'Still wins':'Still misses','stable'];
}
function intro() {
  const pair=count('pair_gains'), only=count('pair_gains_without_top');
  const t=count('target'), p=count('protect'), changes=count('winner_changes');
  $('headline').textContent = pair ?
    only+' of '+pair+' pair '+(pair===1?'gain':'gains')+' fell short of a strict vocabulary win' :
    t ? 'No target gained a new pairwise win' : changes+' of '+p+' protected '+(p===1?'winner':'winners')+' changed';
  const summary=[];
  if(t) summary.push('Across '+t+' '+(t===1?'target':'targets')+', the new token gained '+count('top_gains')+
    ' strict vocabulary '+(count('top_gains')===1?'win':'wins')+' and lost '+count('top_losses')+'.');
  if(p) {
    if(t) summary.push(changes+' of '+p+' protected '+(p===1?'winner':'winners')+' changed.');
    summary.push(count('old_supported') ? count('old_losses')+' of '+count('old_supported')+' prior old '+
      (count('old_supported')===1?'preference':'preferences')+' disappeared.' :
      'No protected case initially preferred old to new.');
  }
  $('summary').textContent=summary.join(' ');
  $('source').textContent='Vocabulary '+vocabulary+' · '+width.toLocaleString('en-US')+' tokens';
  for(const [key,title] of Object.entries(labels)) {
    const n=count(key);
    if(quick.includes(key)) {
      const b=el('button',title);
      b.dataset.filter=key;
      b.append(' ',el('b',n));
      b.disabled=!n;
      b.onclick=()=>setFilter(key);
      $('filters').insertBefore(b,$('more'));
    } else {
      const opt=new Option(title+' · '+n,key);
      opt.disabled=!n;
      $('more').add(opt);
    }
  }
}
function explain(r) {
  const a=r.before,b=r.after;
  if(r.role==='protect') {
    const old = a.pair_gap<0 ? (b.pair_gap<0 ? 'Old still beats new.' :
      b.pair_gap===0 ? 'Old lost its lead to a tie.' : 'New now beats old.') :
      'There was no strict old preference to preserve.';
    const win = a.winner===b.winner ? 'Token '+b.winner+' still wins.' :
      'The winner changed from '+a.winner+' to '+b.winner+'. Check whether that change matters.';
    return old+' '+win;
  }
  if(has('pair_gains_without_top',index)) {
    return 'New now beats old. '+(b.top_gap===0 ?
      'It ties for first with token '+b.other_id+', so it has no strict win.' :
      'Token '+b.other_id+' outranks new by '+fixed(-b.top_gap).slice(1)+'.');
  }
  if(has('top_gains',index)) return (a.pair_gap>0?'New already beat old. ':'')+'New now beats every rival.';
  if(b.top_gap===0) return 'New ties for first. The smallest tied ID wins the greedy choice.';
  if(b.top_gap>0) return 'New beats every rival in both passes.';
  return (b.pair_gap>0?'New beats old. ':b.pair_gap===0?'New and old tie. ':'Old beats new. ')+
    'Token '+b.winner+' wins after the change.';
}
function margins(r) {
  const a=r.before,b=r.after;
  const limit=Math.max(...[a.pair_gap,a.top_gap,b.pair_gap,b.top_gap].map(Math.abs));
  const x=v=>170+157*(v/(limit||1));
  function plot(id,label,first,last) {
    const svg=$('track').content.firstElementChild.cloneNode(true);
    const start=x(first), end=x(last);
    const line=svg.querySelector('line');
    line.setAttribute('x1',start);
    line.setAttribute('x2',end);
    svg.querySelector('circle').setAttribute('cx',start);
    svg.querySelector('.end').setAttribute('transform','translate('+end+' 0)');
    const track=el('div','','track');
    const left=el('span',fixed(first),'before'),right=el('span',fixed(last),'after');
    left.title=String(first);
    right.title=String(last);
    track.append(left,svg,right);
    $(id).replaceChildren(el('div',label,'label'),track);
  }
  plot('pair','Pair · new minus old',a.pair_gap,b.pair_gap);
  plot('vocab','Vocabulary · new minus strongest rival',a.top_gap,b.top_gap);
  $('scale').textContent=limit ? 'Both lines share a scale of ±'+fixed(limit).slice(1)+
    ' logits. Positive means new wins. Displayed margins are rounded.' : 'All four margins are zero. New ties in both comparisons.';
}
function scores(r) {
  const body=$('scores').tBodies[0];
  body.replaceChildren();
  const add=(label,cell)=>{
    const tr=body.insertRow();
    tr.append(heading(label));
    for(const side of [r.before,r.after]) tr.insertCell().append(cell(side));
  };
  add('New · '+r.new_id,s=>String(s.new_logit));
  add('Old · '+r.old_id,s=>String(s.old_logit));
  add('Best other',s=>{
    const span=el('span',s.other_logit);
    span.append(el('small','ID '+s.other_id+(s.other_count>1?' · '+s.other_count+' tied':'')));
    return span;
  });
  add('Winner ID',s=>String(s.winner)+(s.tie?' · tie':''));
  $('winner-note').textContent=r.before.tie||r.after.tie ?
    'The lowest tied ID wins greedily. A tie never earns a strict win.' :
    'Best other excludes new and old. Its ID can differ between passes.';
}
function inspect() {
  const r=rows[index], [label,cls]=outcome(index);
  $('selected').textContent=(r.role==='target'?'Target':'Protected')+' · '+r.id;
  $('outcome').textContent=label;
  $('outcome').className=cls;
  $('explain').textContent=explain(r);
  $('position').textContent=(subset.indexOf(index)+1)+' of '+subset.length;
  $('prev').disabled=$('next').disabled=subset.length<2;
  margins(r);
  scores(r);
}
function list() {
  const body=$('cases').tBodies[0], start=page*PAGE, end=Math.min(start+PAGE,subset.length);
  body.replaceChildren();
  $('range').textContent=subset.length ? labels[filter]+' · '+(start+1)+'–'+end+' of '+subset.length+
    '. Values read before → after. Select an ID to inspect it.' : 'No ID matches this search. Clear the search or choose another filter.';
  $('cases').hidden=!subset.length;
  for(const i of subset.slice(start,end)) {
    const tr=body.insertRow(), r=rows[i], th=heading(''), b=el('button',r.id);
    b.setAttribute('aria-label',(r.role==='target'?'Target ':'Protected ')+r.id);
    b.onclick=()=>{selectCase(i);$('inspect').focus();};
    b.setAttribute('aria-pressed',String(i===index));
    if(i===index) tr.dataset.selected='';
    th.append(b);
    tr.append(th);
    tr.insertCell().textContent=r.role==='target'?'Target':'Protected';
    for(const key of ['pair_gap','top_gap','winner']) {
      const format=key==='winner'?String:fixed;
      tr.insertCell().textContent=format(r.before[key])+' → '+format(r.after[key]);
    }
    tr.insertCell().textContent=outcome(i)[0];
    for(const cell of tr.cells) cell.dataset.label=$('cases').tHead.rows[0].cells[cell.cellIndex].textContent;
  }
  $('pages').hidden=subset.length<=PAGE;
  $('earlier').disabled=!page;
  $('later').disabled=end>=subset.length;
}
function link() {
  const params=new URLSearchParams({id:rows[index].id,filter});
  if($('search').value) params.set('q',$('search').value);
  const hash='#'+params;
  $('link').setAttribute('href',hash);
  if(location.hash!==hash) {
    try { history.replaceState(null,'',hash); }
    catch { location.replace(hash); }
  }
}
function selectCase(i) {
  index=i;
  page=Math.floor(subset.indexOf(i)/PAGE);
  $('inspect').hidden=false;
  inspect();
  list();
  link();
}
function setFilter(key,preferred=index,query='') {
  filter=key;
  if($('search').value!==query) $('search').value=query;
  for(const b of $('filters').querySelectorAll('button')) {
    b.setAttribute('aria-pressed',String(b.dataset.filter===key));
  }
  $('more').value=quick.includes(key)?'':key;
  $('more').classList.toggle('active',!quick.includes(key));
  subset=groups[key].filter(i=>rows[i].id.toLowerCase().includes(query.toLowerCase()));
  if(subset.length) selectCase(subset.includes(preferred)?preferred:subset[0]);
  else {
    $('inspect').hidden=true;
    page=0;
    list();
  }
}
function restore() {
  const params=new URLSearchParams(location.hash.slice(1));
  const key=params.get('filter');
  const i=rows.findIndex(r=>r.id===params.get('id'));
  const initial=groups.pair_gains_without_top[0] ?? groups.old_losses[0] ?? groups.top_losses[0] ??
    groups.winner_changes[0] ?? 0;
  const q=params.get('q')||'';
  setFilter(members.has(key)&&count(key)?key:'all',i<0?initial:i,
    i>=0 && q.length<=96 && rows[i].id.toLowerCase().includes(q.toLowerCase()) ? q : '');
}
intro();
$('more').onchange=()=>setFilter($('more').value||'all');
$('search').oninput=()=>setFilter(filter,index,$('search').value);
for(const [id,step] of [['prev',-1],['next',1]]) {
  $(id).onclick=()=>selectCase(subset[(subset.indexOf(index)+step+subset.length)%subset.length]);
}
for(const [id,step] of [['earlier',-1],['later',1]]) {
  $(id).onclick=()=>{page+=step; list(); $('cases-title').scrollIntoView({block:'nearest'});};
}
window.addEventListener('hashchange',restore);
restore();
"""
