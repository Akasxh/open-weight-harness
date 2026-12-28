"""Offline inspection of verified seven-row tag patches. No source prompts or model access."""

from base64 import b64encode
from hashlib import sha256
import json
import re


_KEYS = tuple(f"{n:03b}" for n in range(8))


def _need(condition, reason):
    if not condition:
        raise ValueError("Invalid tag display · " + reason)


def _fields(value, keys):
    _need(type(value) is dict and value.keys() == keys, "unexpected fields")


def _label(value, limit):
    _need(type(value) is str and 0 < len(value) <= limit and value.isprintable() and value.strip(),
          "invalid display label")


def _tokens(values, size):
    _need(type(values) is list and len(values) == size and
          all(type(i) is int and 0 <= i <= 200_000 for i in values), "invalid token IDs")


def _score(key, ids, current, winners):
    # A physical exchange permutes the winners everywhere, including errors and stable rows.
    requested = [i for i, bit in enumerate(key) if bit == "1"]
    swap = {}
    for i in requested:
        swap[ids[i]] = ids[i+3]
        swap[ids[i+3]] = ids[i]
    _need(winners == [swap.get(w, w) for w in current], "inconsistent row exchange")
    goals = [swap.get(tag, tag) for tag in ids[3:]]
    fit = sum(w == goals[r//4] for r, w in enumerate(winners[:16]))
    _need(fit == 16, "incorrect fitted winner")

    restored, lost, changed = [0, 0, 0], [], []
    fresh = 0
    for r, (before, after) in enumerate(zip(current[16:], winners[16:], strict=True)):
        topic = r//2
        fresh += after == goals[topic]
        if topic not in requested:
            if before != after:
                changed.append(r)
        elif before == ids[topic+3] and after == ids[topic]:
            restored[topic] += 1
        elif before == ids[topic] and after != ids[topic]:
            lost.append(r)
    if not requested:
        status = "No change"
    elif all(restored[i] for i in requested) and not lost and not changed:
        status = "Eligible"
    else:
        status = "Blocked"
    return dict(status=status, goals=goals, fit=fit, fresh=fresh, restored=restored,
                lost=lost, changed=changed)


def _catalog(catalog, ids):
    _fields(catalog, {"id", "domain", "names", "parent", "branches"})
    _label(catalog["id"], 16)
    _label(catalog["domain"], 80)
    names = catalog["names"]
    _need(type(names) is list and len(names) == 4, "expected four topics")
    for name in names:
        _label(name, 80)
    parent = catalog["parent"]
    _need(type(parent) is str and re.fullmatch("[0-9a-fA-F]{64}", parent), "invalid parent digest")
    branches = catalog["branches"]
    _fields(branches, set(_KEYS))
    result, seen = {}, set()
    for key in _KEYS:
        branch = branches[key]
        _fields(branch, {"sha256", "winners", "verified"})
        digest = branch["sha256"]
        _need(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest) and digest not in seen,
              "invalid or repeated artifact digest")
        seen.add(digest)
        _need(branch["verified"] is True, "unverified branch")
        _tokens(branch["winners"], 24)
        current = branches["000"]["winners"]
        score = _score(key, ids, current, branch["winners"])
        result[key] = dict(branch, score=score)

    # Every edge is one fresh error. A changed winner on the far end matters even if still wrong.
    links = []
    for row, token in enumerate(current[16:]):
        if token in ids[:6]:
            source = ids.index(token) % 3
            if source != row//2:
                links.append(dict(source=source, row=row))
    return dict(catalog, branches=result, links=links)


def _payload(display):
    _fields(display, {"format", "model", "ids", "catalogs"})
    _need(type(display["format"]) is str and display["format"] == "wsp.tag-display.v1",
          "unsupported format")
    _label(display["model"], 64)
    ids = display["ids"]
    _tokens(ids, 7)
    _need(len(set(ids)) == 7, "repeated tag ID")
    items = display["catalogs"]
    _need(type(items) is list and 1 <= len(items) <= 6, "expected one to six catalogs")
    catalogs = [_catalog(c, ids) for c in items]
    _need(len({c["id"] for c in catalogs}) == len(items), "repeated catalog ID")
    return dict(display, catalogs=catalogs)


def render(display: dict) -> str:
    """Build a standalone display. The caller authenticates the artifacts and their replays."""
    data = json.dumps(_payload(display), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    # JSON is parsed from a non-executable script element. Escape HTML delimiters even in labels.
    data = data.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    digest = b64encode(sha256(_SCRIPT.encode()).digest()).decode("ascii")
    return (_PAGE.replace("/*CSS*/", _STYLE).replace("/*JS*/", _SCRIPT)
            .replace("/*HASH*/", digest).replace("/*DATA*/", data))


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-/*HASH*/'; base-uri 'none'; form-action 'none'">
<title>Tag rollback lab · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap row">
  <span class="brand"><svg width="27" height="27" viewBox="0 0 30 30" aria-hidden="true" fill="currentColor">
    <path d="M1 7h7v16H1zM11 1h7v14h-7zM21 7h7v16h-7z"/><path opacity=".42" d="M11 18h7v11h-7z"/>
  </svg>Open Weight Harness</span>
  <span>Tag rollback lab</span>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to inspect these offline records.</noscript>
  <div class="intro row">
    <div>
      <h1>Which tags can roll back together?</h1>
      <p>Switch a topic to its old tag. See what else changes across the recorded predictions.</p>
    </div>
    <label>Catalog <select id="catalog"></select></label>
  </div>
  <div class="workspace">
    <div class="desk">
      <section aria-labelledby="settings">
        <div class="row"><h2 id="settings">Tag settings</h2><button id="reset">Reset to current</button></div>
        <div class="pair labels" aria-hidden="true"><span>Topic</span><span>Current</span><span>Old</span></div>
        <div id="pairs"></div>
        <div class="fixed"><span id="stable"></span><span>Fixed at <b>7</b></span></div>
      </section>
      <section id="decision" role="status" aria-atomic="true">
        <div class="row"><h2 id="status"></h2><span id="state"></span></div>
        <p id="why"></p>
        <div id="counts"></div>
      </section>
    </div>
    <section class="paper" aria-labelledby="compare">
      <div class="row">
        <h2 id="compare">Winning tokens</h2>
        <div class="tabs" role="group" aria-label="Choose predictions">
          <button data-side="fresh">Fresh · 8</button><button data-side="fit">Fit · 16</button>
        </div>
      </div>
      <p id="side"></p>
      <table aria-labelledby="compare" aria-describedby="legend">
        <thead><tr><th scope="col">Row</th>
          <th scope="col">Current<span id="current-count"></span></th>
          <th scope="col" class="selected">Selected<span id="chosen-count"></span></th>
          <th scope="col">Old<span id="old-count"></span></th>
          <th scope="col">Effect</th>
        </tr></thead>
        <tbody id="winners"></tbody>
      </table>
      <p id="legend" class="hint">✓ correct &nbsp; × wrong &nbsp; # other token ID. Each column uses its own tags.
      Effects compare the selected winners with current winners.</p>
    </section>
  </div>
  <section class="options" aria-labelledby="requests">
    <div class="row"><h2 id="requests">All seven rollback requests</h2><p id="available"></p></div>
    <div id="menu"></div>
  </section>
  <div class="audit">
    <section aria-labelledby="link-title">
      <h2 id="link-title">Where swaps reach other topics</h2>
      <p>A swap exchanges two output rows wherever they win. A different wrong answer still breaks protection.</p>
      <div class="graph">
        <svg id="map" viewBox="0 0 280 168" aria-hidden="true"></svg>
        <div id="links"></div>
      </div>
    </section>
    <section aria-labelledby="identity">
      <div class="row"><h2 id="identity">Selected artifact</h2><strong id="branch"></strong></div>
      <p id="model"></p>
      <div class="fingerprint">Artifact SHA-256<code id="digest"></code></div>
      <details>
        <summary>Parent, reference artifacts and token IDs</summary>
        <div class="fingerprint">Parent SHA-256<code id="parent"></code></div>
        <div class="fingerprint">Current artifact · 000<code id="baseline"></code></div>
        <div class="fingerprint">Old artifact · 111<code id="original"></code></div>
        <div id="ids"></div>
      </details>
      <p class="hint">Each bit selects a pair in A, B, C order. A 1 requests its old tag.
      Each selection displays a recorded patch. This page never applies one.</p>
    </section>
  </div>
  <details class="rule">
    <summary>How does a request qualify?</summary>
    <p>All 16 fit rows must match their selected tags. Each requested topic needs at least one of its
    two fresh rows to move from the correct current tag to the correct old tag. A fresh row that already
    gives the requested old tag must keep it.</p>
    <p>All other topics keep their exact current fresh winners, including errors. Topic D is always protected.
    Matching the number of correct predictions alone can hide a change. The unchanged branch gets no credit.</p>
    <p>The host reports verified replays. This display checks the recorded winner exchanges and counts
    outcomes on this sample only. It cannot establish preservation on unseen prompts.</p>
  </details>
  <footer class="row"><span>Open Weight Harness</span><span>Offline replay</span></footer>
</main>
<script type="application/json" id="evidence">/*DATA*/</script>
<script>/*JS*/</script>
</body>
</html>
"""


_STYLE = """
:root {
  color-scheme:light;--paper:#fffefa;--page:#f5f6f1;--ink:#1a302d;--muted:#51635e;--rule:#d5ded7;
  --teal:#006b5d;--wash:#dcefe7;--loss:#983629;--alert:#ffece5;--blue:#295687;--sky:#e1edf8;
  --neutral:#e8ece7;--mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
  background:var(--page);color:var(--ink);font:15px/1.45 "Avenir Next","Segoe UI",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums;overflow-wrap:anywhere
}
* {box-sizing:border-box}
body,h1,h2,p {margin:0}
h1,h2,.brand,strong,summary {font-weight:650;line-height:1.16}
h1 {font-size:clamp(27px,3.4vw,39px);letter-spacing:-.045em;text-wrap:balance}
h2 {font-size:21px;letter-spacing:-.035em}
p,.hint,footer,header,label,.labels,.fingerprint {color:var(--muted)}
p {font-size:14px;margin-top:6px;max-width:72ch}
.hint,footer,header,label,.labels,.fingerprint {font-size:13px}
.wrap {width:min(1160px,93%);margin:auto}
header {background:var(--paper);border-bottom:1px solid var(--rule)}
.row,.brand,.tabs,.fixed,.topic,#ids {display:flex;align-items:center;gap:9px}
.row,.fixed {justify-content:space-between;flex-wrap:wrap}
header .row {min-height:58px}
.brand {font-size:19px;letter-spacing:-.035em;color:var(--ink)}
.brand svg,summary,#reset {color:var(--teal)}
.intro {padding:22px 0}
.intro p {font-size:15px}
button,select,summary {cursor:pointer;touch-action:manipulation}
button,select {background:var(--paper);border:1px solid #b9c8c0;border-radius:7px;
  color:inherit;font:600 14px/1.25 "Avenir Next","Segoe UI",system-ui,sans-serif;min-height:36px;padding:6px 11px}
button:hover:enabled,select:hover:enabled {border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
button:disabled {cursor:default;opacity:.65}
:focus-visible {outline:3px solid var(--teal);outline-offset:3px}
label {max-width:100%;font-weight:600}
select {display:block;color:var(--ink);margin-top:3px;max-width:min(100%,320px)}
.workspace,.audit,.desk,.pair,#counts,#menu,.graph {display:grid}
.workspace {grid-template-columns:minmax(0,.83fr) minmax(0,1.17fr);gap:25px;align-items:start}
.desk {gap:15px}
.pair {grid-template-columns:minmax(0,1fr) 78px 78px;align-items:center;gap:6px;width:100%;padding:7px 10px}
.pair.labels {text-align:center;font-weight:550;margin-top:5px}
.pair.labels span:first-child {text-align:left}
button.pair {text-align:left;min-height:57px;border-color:#cbd6cd;margin-bottom:7px}
button.pair[aria-pressed=true] {border-color:var(--teal);background:#f4fcf8}
.topic {min-width:0;font-size:15px;font-weight:600;letter-spacing:-.02em}
.letter {flex:none;color:var(--muted);font:600 14px/1 var(--mono);width:20px}
.slot,.fixed b {border:1px solid var(--rule);border-radius:5px;text-align:center;
  font-size:18px;line-height:1.9;font-weight:650;color:var(--muted);background:#f5f6f1}
.slot.chosen {background:var(--blue);color:white;border-color:var(--blue);box-shadow:0 2px 0 #163a5f}
[aria-pressed=true] .chosen {background:var(--teal);border-color:var(--teal);box-shadow:0 2px 0 #044239}
.chosen::before {content:"✓";font-size:13px;margin-right:5px}
.fixed {padding:4px 11px;color:var(--muted);flex-wrap:nowrap}
.fixed>span:last-child {flex-shrink:0;font-weight:550;font-size:13px}
.fixed b {font-size:15px;color:var(--ink);background:var(--neutral);padding:4px 11px;margin-left:5px}
#decision {border-radius:10px;padding:15px 16px;background:var(--neutral)}
#decision.eligible,.good {background:var(--wash);color:#005845}
#decision.blocked,.bad {background:var(--alert);color:var(--loss)}
#state,#branch {font:600 14px/1.2 var(--mono)}
#why {min-height:2.9em;color:var(--ink)}
#counts {grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;font-size:13px;
  margin-top:12px;border-top:1px solid #1938302c;padding-top:10px;color:var(--ink)}
#counts strong {display:block;font-size:18px}
.paper {background:var(--paper);border:1px solid var(--rule);border-radius:12px;padding:16px 18px}
.tabs {gap:4px}
.tabs [aria-pressed=true] {background:var(--teal);border-color:var(--teal);color:white}
table {border-collapse:collapse;width:100%;text-align:center;table-layout:fixed;margin:13px 0 10px}
th,td {padding:6px 3px;font-weight:550;font-size:14px}
thead th {color:var(--muted);font-size:13px}
th:first-child {text-align:left;width:13%;padding-left:0}
th:last-child,td:last-child {width:28%;text-align:right;padding-right:0}
thead span {display:block;font-size:12px;font-weight:500}
.selected {background:#edf5ef;color:var(--ink);font-weight:650}
thead .selected {border-radius:6px 6px 0 0}
tbody tr {border-top:1px solid #e5e9e3}
tbody .start {border-top:1px solid #bfcfc5}
tbody th {font-family:var(--mono)}
tbody td {height:34px}
tbody td:not(:last-child) {font-size:15px}
td .hit {color:var(--teal)}
td .miss {color:var(--loss)}
td small {font-size:12px}
.effect {border-radius:4px;padding:3px 6px;font-size:12px;display:inline-block}
.quiet {color:var(--muted)}
.info {color:var(--blue);background:var(--sky)}
.options,.audit,.rule,footer {border-top:1px solid var(--rule);margin-top:19px;padding-top:17px}
#available {margin:0;font-size:14px;font-weight:550}
#menu {grid-template-columns:repeat(7,minmax(0,1fr));gap:7px;margin-top:12px}
#menu button {padding:9px 4px;font-size:15px;border-color:transparent}
#menu button span {display:block;font-size:12px;font-weight:550;margin-top:3px}
#menu [aria-pressed=true] {border-color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink)}
.audit {grid-template-columns:minmax(0,1.15fr) minmax(0,.85fr);gap:25px}
.graph {grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px;align-items:center;margin-top:9px}
#map {width:100%;max-width:330px;margin:auto;fill:var(--ink);font-size:13px;font-weight:600}
#links p {font-size:13px;padding:5px 7px;border-radius:5px;color:var(--ink)}
.fingerprint {margin-top:10px}
code {display:block;color:var(--ink);font:13px/1.55 var(--mono);user-select:all;margin-top:3px}
#digest {padding:9px 10px;border:1px solid var(--rule);background:var(--paper);border-radius:6px}
#ids {gap:5px;flex-wrap:wrap;font-size:13px;margin-top:10px}
#ids span {background:var(--neutral);padding:4px 8px;border-radius:4px}
details {margin-top:13px}
summary {font-size:14px;padding:4px 0}
.rule p {margin-top:10px}
footer {padding-bottom:20px}
@media(max-width:1000px) {
  .wrap {width:96%}
  .workspace,.audit {gap:14px}
  .pair {grid-template-columns:minmax(0,1fr) 63px 63px}
  .paper {padding:13px}
  .graph {grid-template-columns:1fr;gap:3px}
}
@media(max-width:830px) {
  .wrap {width:94%;max-width:660px}
  .workspace,.audit {grid-template-columns:minmax(0,1fr)}
  .graph {grid-template-columns:1fr 1fr}
  .intro {padding:16px 0}
  select {display:inline-block;margin-left:5px;max-width:66vw}
  button.pair {min-height:49px;padding-block:4px}
  .desk {gap:9px}
  #why {min-height:0}
  #menu {grid-template-columns:repeat(4,minmax(0,1fr))}
}
@media(max-width:530px) {
  .brand {font-size:16px;gap:5px}
  .brand svg {width:21px}
  header .row {min-height:50px}
  h2 {font-size:18px}
  .topic,.intro p {font-size:14px}
  .pair {grid-template-columns:minmax(0,1fr) 54px 54px;padding-inline:7px}
  .fixed {padding-inline:8px}
  .letter {width:12px}
  .paper,#decision {padding:12px 9px}
  #counts,.hint,header {font-size:12px}
  th,td,thead th,tbody td:not(:last-child) {font-size:12px;padding-inline:1px}
  th:first-child {width:10%}
  th:last-child,td:last-child {width:29%}
  .effect {font-size:11px;padding:3px}
  thead span,td small {font-size:11px}
  .tabs button {padding-inline:7px;font-size:13px}
  .graph {grid-template-columns:1fr}
  .graph svg {max-width:290px}
}
@media(max-width:360px) {
  .brand svg {display:none}
  #menu {grid-template-columns:repeat(3,minmax(0,1fr))}
}
@media(forced-colors:active) {
  button[aria-pressed=true],.slot.chosen {outline:2px solid currentColor;outline-offset:-4px}
}
"""


_SCRIPT = """
'use strict';
const $=id=>document.getElementById(id);
const {catalogs,model,ids}=JSON.parse($('evidence').textContent);
const letters='ABCD', requests=['100','010','001','110','101','011','111'];
let catalog=catalogs[0], key='000', side='fresh';
const selected=i=>key[i]==='1';
const rowName=r=>letters[Math.floor(r/2)]+(1+r%2);
const tag=id=>ids.includes(id)?String(ids.indexOf(id)+1):'#'+id;
const request=k=>Array.from(letters).filter((_,i)=>k[i]==='1').join(' + ');
function el(name,text='',cls=''){
  const node=document.createElement(name);
  node.textContent=text;
  if(cls)node.className=cls;
  return node;
}
function topic(i){
  const node=el('span','','topic');
  node.append(el('span',letters[i],'letter'),el('span',catalog.names[i]));
  return node;
}
function init(){
  catalogs.forEach((c,i)=>$('catalog').add(new Option(c.domain+' · '+c.id,i)));
  $('catalog').disabled=catalogs.length===1;
  $('catalog').onchange=()=>{catalog=catalogs[+$('catalog').value];choose('000');};
  $('reset').onclick=()=>choose('000');
  for(const button of document.querySelectorAll('[data-side]')){
    button.onclick=()=>{side=button.dataset.side;table();};
  }
  for(let i=0;i<3;i++){
    const button=el('button','','pair');
    button.onclick=()=>choose(key.slice(0,i)+(selected(i)?'0':'1')+key.slice(i+1));
    $('pairs').append(button);
  }
  for(const k of requests){
    const button=el('button');
    button.dataset.key=k;
    button.onclick=()=>choose(k);
    $('menu').append(button);
  }
  ids.forEach((id,i)=>$('ids').append(el('span','Tag '+(i+1)+' = #'+id)));
  choose('000');
}
function settings(){
  Array.from($('pairs').children).forEach((button,i)=>{
    const active=selected(i);
    button.setAttribute('aria-pressed',active);
    button.setAttribute('aria-label','Restore '+letters[i]+' '+catalog.names[i]+
      ' from tag '+(i+4)+' to tag '+(i+1));
    button.replaceChildren(topic(i),el('span',i+4,'slot'+(active?'':' chosen')),
      el('span',i+1,'slot'+(active?' chosen':'')));
  });
  $('stable').replaceChildren(topic(3));
  $('reset').disabled=key==='000';
  let count=0;
  for(const button of $('menu').children){
    const k=button.dataset.key, status=catalog.branches[k].score.status;
    const ok=status==='Eligible';
    count+=Number(ok);
    button.className=ok?'good':'bad';
    button.setAttribute('aria-pressed',key===k);
    button.replaceChildren(request(k),el('span',status));
  }
  $('available').textContent=count?count+' of 7 eligible. Select any request to inspect it.':
    '0 of 7 eligible. Select a request to see what blocked it.';
}
function decision(){
  const s=catalog.branches[key].score;
  const reasons=[], missing=[], restored=[];
  for(let i=0;i<3;i++)if(selected(i)){
    if(!s.restored[i])missing.push(letters[i]);
    restored.push(letters[i]+' '+s.restored[i]+'/2');
  }
  if(!restored.length)reasons.push('Choose an old tag to test a rollback. The current branch gets no credit.');
  else reasons.push('Fresh restorations by topic · '+restored.join(', ')+'.');
  if(missing.length)reasons.push('No recovery on '+missing.join(', ')+'.');
  if(s.lost.length)reasons.push('Old hits lost on '+s.lost.map(rowName).join(', ')+'.');
  if(s.changed.length)reasons.push('Protected winners changed on '+s.changed.map(rowName).join(', ')+'.');
  if(s.status==='Eligible')reasons.push('No old hits lost. Every protected winner held.');
  $('decision').className=s.status==='Eligible'?'eligible':s.status==='Blocked'?'blocked':'';
  $('status').textContent=s.status;
  $('state').textContent='Branch '+key;
  $('why').textContent=reasons.join(' ');
  $('counts').replaceChildren();
  for(const [label,total] of [['Fit correct',s.fit+'/16'],['Fresh correct',s.fresh+'/8'],
    ['Protected flips',s.changed.length+'/'+(8-2*restored.length)]]){
    const cell=el('div');
    cell.append(el('strong',total),label);
    $('counts').append(cell);
  }
}
function effect(r,i,before,after,score){
  const changed=before!==after, right=after===score.goals[i];
  if(side==='fit')return changed?['Swapped','info']:['Kept','quiet'];
  if(score.changed.includes(r))return ['Protected flip','bad'];
  if(score.lost.includes(r))return ['Old hit lost','bad'];
  if(selected(i)&&right&&before===ids[i+3])return ['Restored','good'];
  if(changed)return ['Changed miss','info'];
  return [right?'Kept':'Kept error','quiet'];
}
function table(){
  const branches=catalog.branches, chosen=branches[key], base=branches['000'];
  const columns=[base,chosen,branches['111']];
  const fresh=side==='fresh', n=fresh?8:16, size=n/4;
  for(const b of document.querySelectorAll('[data-side]'))b.setAttribute('aria-pressed',b.dataset.side===side);
  $('side').textContent=fresh?'Two new prompts per topic. D must keep both current winners.':
    'Four training prompts per topic. All 16 must be right for each branch.';
  ['current','chosen','old'].forEach((id,j)=>$(id+'-count').textContent=columns[j].score[side]+'/'+n+' right');
  const body=$('winners');
  body.replaceChildren();
  for(let r=0;r<n;r++){
    const i=Math.floor(r/size), index=r+(fresh?16:0);
    const tr=el('tr','',i&&r%size===0?'start':'');
    const label=letters[i]+(1+r%size), th=el('th',label);
    th.scope='row';
    th.title=catalog.names[i]+(selected(i)?' · Requested':' · Protected');
    th.setAttribute('aria-label',label+' '+th.title);
    tr.append(th);
    columns.forEach((branch,j)=>{
      const winner=branch.winners[index], goal=branch.score.goals[i], hit=winner===goal;
      const cell=el('td','',j===1?'selected':'');
      cell.title='Winner #'+winner+' · Expected tag '+tag(goal)+' (#'+goal+')';
      cell.setAttribute('aria-label',cell.title+(hit?' · Correct':' · Wrong'));
      cell.append(el(ids.includes(winner)?'span':'small',tag(winner)),el('span',hit?' ✓':' ×',hit?'hit':'miss'));
      tr.append(cell);
    });
    const [text,cls]=effect(r,i,base.winners[index],chosen.winners[index],chosen.score);
    const status=el('td');
    status.append(el('span',text,'effect '+cls));
    tr.append(status);
    body.append(tr);
  }
}
function graph(){
  const map=$('map'), info=$('links'), links=catalog.links;
  map.replaceChildren();info.replaceChildren();
  function svg(type,attributes,text=''){
    const node=document.createElementNS(map.namespaceURI,type);
    for(const [k,v] of Object.entries(attributes))node.setAttribute(k,v);
    node.textContent=text;
    map.append(node);
  }
  function node(x,y,width,text,active){
    svg('rect',{x:x-width/2,y:y-13,width,height:26,rx:6,fill:active?'#dcefe7':'#fffefa',stroke:'#acbfb3'});
    svg('text',{x,y:y+5,'text-anchor':'middle'},text);
  }
  svg('text',{x:5,y:14},'Row swap');
  svg('text',{x:170,y:14},'Affected topic');
  for(let i=0;i<3;i++)node(49,47+45*i,94,letters[i]+'   '+(4+i)+' ↔ '+(1+i),selected(i));
  for(let i=0;i<4;i++)node(228,40+36*i,100,letters[i]+(selected(i)?' requested':' protected'),selected(i));
  function edge(i,j,example){
    const y=47+45*i, end=40+36*j;
    const color=example||!selected(i)?'#64766f':selected(j)?'#006b5d':'#983629';
    svg('path',{d:'M96 '+y+' C129 '+y+' 139 '+end+' 170 '+end,
      stroke:color,fill:'none','stroke-width':2.5,'stroke-dasharray':example?'4 4':'none'});
    svg('path',{d:'M167 '+(end-5)+' l10 5 -10 5z',fill:color});
  }
  if(!links.length){
    edge(0,3,true);
    info.append(el('p','No cross-topic links here. The dashed example shows how a mistaken 4 on D would become 1 when A rolls back. That would block A.'));
    return;
  }
  const seen=new Set();
  for(const {source:i,row:r} of links){
    const j=Math.floor(r/2), pair=letters[i]+' → '+letters[j];
    if(!seen.has(pair))edge(i,j,false);
    seen.add(pair);
    const before=catalog.branches['000'].winners[16+r];
    const after=catalog.branches[requests[i]].winners[16+r];
    const note=el('p','',selected(i)?(selected(j)?'good':'bad'):'quiet');
    const reason=!selected(i)?'Swap off.':selected(j)?'Both requested.':'Blocked by protection.';
    note.append(el('strong',pair+' · '),rowName(r)+' swaps '+tag(before)+' for '+tag(after)+'. '+reason);
    info.append(note);
  }
}
function choose(k){
  key=k;
  settings();decision();table();graph();
  $('branch').textContent=key+' · Verified';
  $('model').textContent=model+' · '+catalog.domain+' ('+catalog.id+')';
  $('digest').textContent=catalog.branches[key].sha256;
  $('parent').textContent=catalog.parent;
  $('baseline').textContent=catalog.branches['000'].sha256;
  $('original').textContent=catalog.branches['111'].sha256;
}
init();
"""
