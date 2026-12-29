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
  <span class="brand">Open Weight Harness</span>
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
      the seven tags. Compare only the printed tags. An exclamation mark identifies the first block on each side.</p>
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


_STYLE = tag_plot._SELECTOR_STYLE + """
nav {display:flex;align-items:center;gap:20px;flex-wrap:wrap}
#catalog-id,details {color:var(--muted);font-size:13px}
.split {display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
#result {border-radius:18px;border:1px solid var(--rule);overflow:hidden}
#verdict,#checks article {padding:18px 20px}
#verdict {background:var(--wash)}
#verdict.ok #status::before {content:"✓ "}
#verdict.fail #status::before {content:"× "}
#request {font:500 14px/1.2 var(--mono)}
#rule,#checks .reason {color:var(--text)}
#checks article+article {border-left:1px solid var(--rule)}
#checks h3 {margin:10px 0 6px}
#checks .hint {margin-top:9px}
#checks .reason {min-height:3em}
.readings,.notes,details,footer {border-top:1px solid var(--rule);margin-top:26px;padding-top:22px}
th,td {padding:4px 2px}
thead th {height:32px}
tbody tr {height:44px}
#menu tr {cursor:pointer}
#menu tr:hover button {border-color:var(--ink)}
#menu th {font-family:inherit}
#menu button {font-size:13px;min-height:34px;width:90px;padding:5px 6px}
#menu button[aria-pressed=true] {background:var(--ink);border-color:var(--ink);color:var(--paper)}
#menu .active {background:var(--wash)}
#menu td:not(:last-child) .badge {padding:0;border:none;background:transparent;color:var(--text)}
#menu td:not(:last-child) .ok::before {content:"✓ "}
#menu td:not(:last-child) .fail::before {content:"× "}
#menu td:last-child .badge {font-weight:600}
#rows th:first-child {width:12%}
#rows td {font-size:15px}
#rows td:last-child {font-size:13px}
#rows tr:nth-child(odd) {border-top-color:var(--muted)}
#rows td.fail {font-weight:550;background:var(--ink);color:var(--paper)}
#rows td.fail::before {content:"! ";font-weight:700}
.notes,#hashes {gap:30px}
.notes h2 {font-size:19px}
.notes p {max-width:68ch}
details h3 {font-size:16px;margin-top:14px}
details p {font-size:13px}
@media(max-width:1040px) {
  #checks article {padding:14px}
  #menu button {width:76px;padding-inline:4px}
  .badge {padding-inline:5px}
}
@media(max-width:860px) {
  .notes,#hashes {grid-template-columns:minmax(0,1fr);gap:20px}
  #checks .reason {min-height:0}
}
@media(max-width:530px) {
  nav {gap:16px}
  a {font-size:13px}
  #verdict,#checks article {padding:14px}
  #checks {grid-template-columns:minmax(0,1fr)}
  #checks article+article {border:0;border-top:1px solid var(--rule)}
  #checks h3 {margin:5px 0}
  #rows td:last-child {font-size:12px}
  #menu button {font-size:12px;padding-inline:3px;width:68px;letter-spacing:-.03em}
  #rows td {font-size:13px}
  #rows th:first-child {width:11%}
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
