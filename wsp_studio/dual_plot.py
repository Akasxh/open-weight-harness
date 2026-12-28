"""Offline comparison of one tag rollback request on two independently verified checkpoints."""

from base64 import b64encode
from hashlib import sha256
import json

from . import tag_plot


def _need(ok):
    if not ok:
        raise ValueError("Expected one matching catalog on two different checkpoints")


def _witness(key, score):
    """First failing fresh row in topic order. A missing recovery involves both rows."""
    for i in range(4):
        for row in (2*i, 2*i+1):
            if row in score["lost"]:
                return dict(kind="lost", row=row)
            if row in score["changed"]:
                return dict(kind="changed", row=row)
        if i < 3 and key[i] == "1" and not score["restored"][i]:
            return dict(kind="missing", row=2*i)
    return None


def _side(source):
    # All ID-level checks, including the preservation of unrecognized tokens, are local.
    display = tag_plot._payload(source)
    _need(len(display["catalogs"]) == 1)
    catalog = display["catalogs"][0]
    labels = {token:str(i) for i, token in enumerate(display["ids"], 1)}
    branches = {}
    for key, branch in catalog["branches"].items():
        score = branch["score"]
        witness = _witness(key, score)
        _need((witness is not None) == (score["status"] == "Blocked"))
        branches[key] = dict(
            sha256=branch["sha256"], status=score["status"], witness=witness,
            fit=score["fit"], fresh=score["fresh"], restored=score["restored"],
            changed=score["changed"], lost=score["lost"],
            goals=[labels[token] for token in score["goals"]],
            tags=[labels.get(token) for token in branch["winners"][16:]],
        )
    header = dict(model=display["model"], parent=catalog["parent"])
    return {k:catalog[k] for k in ("id", "domain", "names")}, header, branches


def _payload(report):
    _need(type(report) is dict and report.keys() == {"format", "left", "right"} and
          type(report["format"]) is str and report["format"] == "wsp.dual.v1")
    catalog, left, a = _side(report["left"])
    other, right, b = _side(report["right"])
    _need(catalog == other and left["parent"].lower() != right["parent"].lower())
    choices = {}
    for key in a:
        lhs, rhs = a[key], b[key]
        goals = lhs.pop("goals")
        _need(goals == rhs.pop("goals"))
        # Unknowns on both sides are still incomparable, even if the numeric IDs happened to match.
        same = [None if l is None or r is None else l == r
                for l,r in zip(lhs["tags"], rhs["tags"], strict=True)]
        status = "Eligible" if lhs["status"] == rhs["status"] == "Eligible" else "Blocked"
        choices[key] = dict(status="No change" if key == "000" else status, goals=goals,
                            left=lhs, right=rhs, same=same)
    return dict(catalog=catalog, left=left, right=right, choices=choices)


def render(report: dict) -> str:
    """Return a local HTML document. Host verification and checkpoint loading stay outside it."""
    data = json.dumps(_payload(report), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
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
<title>Rollback compatibility · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap row">
  <span class="brand"><svg width="27" height="27" viewBox="0 0 30 30" aria-hidden="true" fill="currentColor">
    <path d="M1 7h7v16H1zM11 1h7v14h-7zM21 7h7v16h-7z"/><path opacity=".42" d="M11 18h7v11h-7z"/>
  </svg>Open Weight Harness</span>
  <nav aria-label="Other local reports">
    <a href="left/tags.html">Left replay</a>
    <a href="right/tags.html">Right replay</a>
    <a href="timeline.html">Timeline</a>
  </nav>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to compare the two offline reports.</noscript>
  <div class="intro">
    <h1>Can both checkpoints restore the same tags?</h1>
    <p>Choose the exact request to test. Each checkpoint needs its own patch. No patch is applied here.</p>
  </div>
  <div class="workspace">
    <section aria-labelledby="catalog">
      <div class="row"><h2 id="catalog"></h2><span id="catalog-id"></span></div>
      <div class="pair labels" aria-hidden="true"><span>Topic</span><span>Current</span><span>Old</span></div>
      <div id="pairs"></div>
      <div class="fixed"><span id="stable"></span><span>Fixed at 7</span></div>
    </section>
    <section id="result" aria-labelledby="status" aria-live="polite" aria-atomic="true">
      <div id="verdict">
        <div class="row"><h2 id="status"></h2><span id="request"></span></div>
        <p id="rule"></p>
      </div>
      <div class="split" id="checks"></div>
    </section>
  </div>
  <div class="workspace readings">
    <section aria-labelledby="all">
      <h2 id="all">Request compatibility</h2>
      <p id="count"></p>
      <table aria-labelledby="all">
        <thead><tr><th scope="col">Request</th><th scope="col">Left</th>
          <th scope="col">Right</th><th scope="col">Both</th></tr></thead>
        <tbody id="menu"></tbody>
      </table>
      <p class="hint">Select a row to replace the current request. Adding a topic changes what must
      stay protected. It also changes the request.</p>
    </section>
    <section aria-labelledby="fresh">
      <h2 id="fresh">Fresh winners</h2>
      <p id="overlap"></p>
      <table aria-labelledby="fresh" aria-describedby="legend">
        <thead><tr><th scope="col">Row</th><th scope="col">Goal</th><th scope="col">Left</th>
          <th scope="col">Right</th><th scope="col">Selected tags</th></tr></thead>
        <tbody id="rows"></tbody>
      </table>
      <p class="hint" id="legend">Each arrow shows current → selected. A dash means the winner is outside
      the seven tags. Compare only the printed tags. Highlighted cells mark the first block on each side.</p>
    </section>
  </div>
  <div class="split notes">
    <section>
      <h2>What counts as a pass?</h2>
      <p>Each checkpoint must get all 16 fit rows right. For every requested topic, at least one of two
      fresh winners must move from the correct current tag to the correct old tag. A winner that already
      gives the requested old tag must keep it.</p>
      <p>Every retained fresh winner must stay identical, including errors and both D rows.
      The first block is shown in topic order. A pass requires both checkpoints to accept the same request.</p>
    </section>
    <section>
      <h2>Why accuracy stays fixed</h2>
      <p>Each swap exchanges two output rows and their expected tags. The same examples stay correct,
      so routed category accuracy cannot improve. On these recorded examples, simply relabeling the
      current top-1 tag produces the same winners.</p>
      <p>The same tag can have different token IDs on the two checkpoints. Never reuse output rows across
      checkpoints. Passing here says nothing about unseen prompts.</p>
    </section>
  </div>
  <details>
    <summary>Checkpoint and selected artifact hashes</summary>
    <div class="split" id="hashes"></div>
  </details>
  <footer>Offline comparison. This page contains operator labels, catalog names, tag outcomes and hashes.
    It contains no prompt text or model weights. The links open companion files in this export.</footer>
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
body,h1,h2,h3,p {margin:0}
h1,h2,h3,.brand,strong,summary {font-weight:650;line-height:1.18}
h1 {font-size:clamp(27px,3.4vw,39px);letter-spacing:-.045em;text-wrap:balance}
h2 {font-size:21px;letter-spacing:-.035em}
h3 {font-size:18px;letter-spacing:-.025em}
p,.hint,footer,.labels,#catalog-id,.quiet,.fixed,details {color:var(--muted)}
p {font-size:14px;margin-top:6px;max-width:76ch}
.hint,footer,.labels,#catalog-id,.fixed,details {font-size:13px}
.wrap {width:min(1160px,93%);margin:auto}
header,#result {background:var(--paper)}
header {border-bottom:1px solid var(--rule)}
.row,.brand,nav,.fixed,.topic {display:flex;align-items:center;gap:9px}
.row,.fixed {justify-content:space-between;flex-wrap:wrap}
header .row {min-height:58px;padding-block:10px}
.brand {font-size:19px;letter-spacing:-.035em}
.brand svg,summary,a {color:var(--teal)}
nav {gap:18px;flex-wrap:wrap}
a,summary {font-size:14px;font-weight:600;text-underline-offset:3px}
.intro {padding:22px 0}
.intro p {font-size:15px}
button,summary,#menu tr {cursor:pointer;touch-action:manipulation}
button {background:var(--paper);border:1px solid #c5d4c9;border-radius:7px;
  color:inherit;font:600 14px/1.25 "Avenir Next","Segoe UI",system-ui,sans-serif;padding:6px 11px}
button:hover,#menu tr:hover button {border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
:focus-visible {outline:3px solid var(--teal);outline-offset:3px}
.workspace,.pair,.split {display:grid}
.workspace {grid-template-columns:minmax(0,.83fr) minmax(0,1.17fr);gap:27px;align-items:start}
.split {grid-template-columns:repeat(2,minmax(0,1fr))}
.pair {grid-template-columns:minmax(0,1fr) 72px 72px;align-items:center;gap:6px;width:100%;padding:6px 9px}
.labels {text-align:center;font-weight:550;margin-top:5px}
.labels span:first-child {text-align:left}
button.pair {text-align:left;min-height:51px;margin-bottom:6px}
button.pair[aria-pressed=true] {border-color:var(--teal);background:#f4fcf8}
.topic {min-width:0;font-size:15px;font-weight:600;letter-spacing:-.02em}
.letter {color:var(--muted);font:600 14px/1 var(--mono);flex:0 0 16px}
.slot {border:1px solid var(--rule);border-radius:5px;text-align:center;
  font-size:17px;line-height:1.9;font-weight:650;color:var(--muted);background:var(--page)}
.chosen {background:var(--blue);color:white;border-color:var(--blue);box-shadow:0 2px 0 #163a5f}
[aria-pressed=true] .chosen {background:var(--teal);border-color:var(--teal);box-shadow:0 2px 0 #044239}
.chosen::before {content:"✓";font-size:13px;margin-right:5px}
.fixed {padding:4px 10px;flex-wrap:nowrap}
.fixed>span:last-child {flex-shrink:0;font-weight:600}
#result {border-radius:12px;border:1px solid var(--rule);overflow:hidden}
#verdict,#checks article {padding:15px 17px}
#verdict {background:var(--neutral)}
#verdict.ok,.ok {color:#005845;background:var(--wash)}
#verdict.fail,.fail {color:var(--loss);background:var(--alert)}
#request {font:600 14px/1.2 var(--mono)}
#rule,#checks p {color:var(--ink)}
#checks article+article {border-left:1px solid var(--rule)}
#checks h3 {margin:8px 0 5px}
#checks .hint {color:var(--muted);margin-top:8px}
#checks .reason {font-size:14px;min-height:3em}
.bad-text {color:var(--loss);font-weight:600}
.badge {display:inline-block;border-radius:4px;font-size:12px;line-height:1.4;padding:3px 7px;font-weight:600}
.readings,.notes,details,footer {border-top:1px solid var(--rule);margin-top:18px;padding-top:17px}
table {border-collapse:collapse;width:100%;table-layout:fixed;margin:10px 0;text-align:center;font-size:14px}
th,td {padding:3px 2px;font-weight:550}
th:first-child {text-align:left;padding-left:0}
thead th {font-size:13px;color:var(--muted);height:30px}
tbody tr {border-top:1px solid var(--rule);height:40px}
tbody th {font-family:var(--mono)}
#menu button {font-size:13px;min-height:32px;min-width:80px;padding:4px 6px}
#menu button[aria-pressed=true] {background:var(--ink);border-color:var(--ink);color:white}
#menu .active {background:#e5ede6}
#menu td:last-child {font-weight:700}
#rows th:first-child {width:12%}
#rows td {font-size:15px}
#rows td:last-child {font-size:13px}
#rows tr:nth-child(odd) {border-top-color:#b7c8be}
#rows td.fail {font-weight:650}
#rows td.fail::before {content:"! ";font-weight:800}
.notes,#hashes {gap:26px}
.notes h2 {font-size:18px}
.notes p {max-width:68ch}
details h3 {color:var(--ink);font-size:16px;margin-top:13px}
details p {font-size:13px}
summary {padding:5px 0}
code {display:block;color:var(--ink);font:13px/1.55 var(--mono);user-select:all;margin-top:3px}
footer {padding-bottom:20px}
@media(max-width:1040px) {
  .wrap {width:96%}
  .workspace {gap:16px}
  .pair {grid-template-columns:minmax(0,1fr) 59px 59px}
  #checks article {padding:12px}
  #menu button {min-width:65px}
  .badge {padding:3px 5px}
}
@media(max-width:830px) {
  .wrap {width:94%;max-width:660px}
  .workspace,.notes,#hashes {grid-template-columns:minmax(0,1fr);gap:18px}
  .intro {padding:16px 0}
  button.pair {min-height:47px;padding-block:4px}
  #checks .reason {min-height:0}
  .readings {gap:22px}
}
@media(max-width:520px) {
  .brand {font-size:17px;gap:6px}
  .brand svg {width:22px}
  nav {gap:14px}
  a {font-size:13px}
  h2 {font-size:18px}
  .topic,.intro p {font-size:14px}
  .pair {grid-template-columns:minmax(0,1fr) 54px 54px;padding-inline:7px}
  .fixed {padding-inline:8px}
  .letter {flex-basis:12px}
  #verdict,#checks article {padding:11px}
  #checks {grid-template-columns:minmax(0,1fr)}
  #checks article+article {border:0;border-top:1px solid var(--rule)}
  #checks h3 {font-size:17px;margin:3px 0}
  .hint,thead th,#rows td:last-child {font-size:12px}
  #menu button {font-size:12px;padding-inline:3px;min-width:61px}
  #rows td {font-size:13px}
  .badge {font-size:11px}
  #rows th:first-child {width:11%}
}
@media(forced-colors:active) {
  button[aria-pressed=true],.slot.chosen {outline:2px solid currentColor;outline-offset:-4px}
}
"""


_SCRIPT = """
'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('evidence').textContent);
const {catalog,choices}=data, letters='ABCD', sides=['left','right'];
const order=['000','100','010','001','110','101','011','111'];
let key='000';
const selected=i=>key[i]==='1';
const requested=k=>Array.from(letters).filter((_,i)=>k[i]==='1').join(' + ')||'Current';
const label=s=>s==='left'?'Left':'Right';
const rowName=r=>letters[Math.floor(r/2)]+(1+r%2);
const tag=t=>t===null?'–':t;
const grade=s=>s==='Eligible'?'ok':s==='Blocked'?'fail':'quiet';
function el(name,text='',cls=''){
  const node=document.createElement(name);
  if(cls)node.className=cls;
  node.textContent=text;
  return node;
}
function topic(i){
  const node=el('span','','topic');
  node.append(el('span',letters[i],'letter'),el('span',catalog.names[i]));
  return node;
}
function init(){
  $('catalog').textContent=catalog.domain;
  $('catalog-id').textContent=catalog.id;
  for(let i=0;i<3;i++){
    const button=el('button','','pair');
    button.setAttribute('aria-label','Restore '+letters[i]+' '+catalog.names[i]+
      ' from tag '+(i+4)+' to tag '+(i+1));
    button.onclick=()=>choose(key.slice(0,i)+(selected(i)?'0':'1')+key.slice(i+1));
    $('pairs').append(button);
  }
  $('stable').replaceChildren(topic(3));
  const n=order.filter(k=>choices[k].status==='Eligible').length;
  $('count').textContent=n+' of 7 requests pass on both. Current is the no-op.';
  for(const k of order){
    const tr=el('tr'), heading=el('th'), button=el('button',requested(k));
    heading.scope='row';
    button.dataset.key=k;
    heading.append(button);tr.append(heading);
    tr.onclick=()=>choose(k);
    for(const result of [choices[k].left,choices[k].right,choices[k]]){
      const cell=el('td');
      const status=result.status;
      cell.append(el('span',status==='Eligible'?'Pass':status==='Blocked'?'Blocked':'No-op','badge '+grade(status)));
      tr.append(cell);
    }
    $('menu').append(tr);
  }
  choose('000');
}
function settings(){
  Array.from($('pairs').children).forEach((button,i)=>{
    const on=selected(i);
    button.setAttribute('aria-pressed',on);
    button.replaceChildren(topic(i),el('span',i+4,'slot'+(on?'':' chosen')),
      el('span',i+1,'slot'+(on?' chosen':'')));
  });
  for(const button of $('menu').querySelectorAll('button')){
    const on=button.dataset.key===key;
    button.setAttribute('aria-pressed',on);
    button.closest('tr').className=on?'active':'';
  }
}
function why(side){
  const local=choices[key][side], before=choices['000'][side].tags;
  if(key==='000')return 'This is the current checkpoint. No old tags were requested.';
  if(!local.witness)return 'Every requested topic recovers a fresh winner. No old hits or protected winners were lost.';
  const {kind,row}=local.witness, topic=Math.floor(row/2);
  const a=before[row], b=local.tags[row], expected=choices[key].goals[topic];
  if(kind==='missing')return rowName(row)+' and '+rowName(row+1)+' need at least one '+(topic+4)+
    ' → '+expected+' recovery. Neither row makes that change.';
  if(kind==='lost')return rowName(row)+' already gave the requested old tag '+a+
    '. The swap loses it by returning '+b+'.';
  return rowName(row)+' changes from '+a+' to '+b+'. Both miss tag '+expected+
    '. This protected row must keep its original winner.';
}
function verdict(){
  const c=choices[key], blocked=sides.filter(s=>c[s].status==='Blocked');
  $('verdict').className=grade(c.status);
  $('status').textContent=key==='000'?'No change':blocked.length===2?'Blocked on both':
    blocked.length?'Blocked on the '+blocked[0]:'Eligible on both';
  $('request').textContent=requested(key)+' · '+key;
  $('rule').textContent=key==='000'?'Select an old tag to inspect the two independent replays.':
    blocked.length&&key==='111'?'All three old tags were requested. D still needs protection.':
    blocked.length?'Adding a topic would remove its protection and test a different request.':
    'Both replays pass this exact request on the recorded rows.';
  $('checks').replaceChildren();
  $('hashes').replaceChildren();
  for(const side of sides){
    const local=c[side], article=el('article'), top=el('div','','row');
    top.append(el('strong',label(side)),el('span',local.status,'badge '+grade(local.status)));
    article.append(top,el('h3',data[side].model),el('p',why(side),'reason'),
      el('p','Fit '+local.fit+'/16 · Fresh '+local.fresh+'/8 correct','hint'));
    if(key!=='000'){
      const perTopic=local.restored.map((n,i)=>selected(i)?letters[i]+' '+n+'/2':'').filter(Boolean);
      article.append(el('p','Restored '+perTopic.join(', ')+' · Old hits lost '+local.lost.length+
        ' · Protected changes '+local.changed.length,'hint'));
    }
    $('checks').append(article);
    const details=el('section');
    details.append(el('h3',label(side)+' · '+data[side].model),
      el('p','Parent SHA-256'),el('code',data[side].parent),el('p','Selected artifact SHA-256 · '+key),
      el('code',local.sha256));
    $('hashes').append(details);
  }
}
function evidence(){
  const c=choices[key], known=c.same.filter(x=>x!==null);
  $('overlap').textContent=known.length?known.filter(Boolean).length+' of '+known.length+
    ' comparable winners agree. '+(8-known.length)+' outside the comparison.':
    'No fresh row has a comparable tag on both sides.';
  $('rows').replaceChildren();
  for(let r=0;r<8;r++){
    const tr=el('tr'), topic=Math.floor(r/2), th=el('th',rowName(r));
    th.scope='row';th.title=catalog.names[topic];
    th.setAttribute('aria-label',rowName(r)+' '+th.title+(selected(topic)?' requested':' protected'));
    tr.append(th,el('td',c.goals[topic]));
    for(const side of sides){
      const w=c[side].witness, a=choices['000'][side].tags[r], b=c[side].tags[r];
      const flagged=w&&(r===w.row||(w.kind==='missing'&&r===w.row+1));
      const cell=el('td',tag(a)+' → '+tag(b),flagged?'fail':'');
      cell.setAttribute('aria-label',(flagged?'First block. ':'')+'Current '+(a||'off-tag')+
        ', selected '+(b||'off-tag'));
      tr.append(cell);
    }
    const match=c.same[r];
    tr.append(el('td',match===null?'Excluded':match?'Agree':'Differ',match===null?'quiet':''));
    $('rows').append(tr);
  }
}
function choose(k){
  key=k;
  settings();verdict();evidence();
}
init();
"""
