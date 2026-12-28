"""Offline explorer of a validated digit-removal run. No fitting, model loading or I/O."""

from base64 import b64encode
from hashlib import sha256
import json
from math import isfinite
import re


def _need(ok):
    if not ok:
        raise ValueError("Invalid digit impact display")


def _fields(obj, names):
    _need(type(obj) is dict and obj.keys() == set(names.split()))


def _array(values, size):
    _need(type(values) is list and len(values) == size)
    return values


def _number(value):
    return type(value) is float and isfinite(value) or type(value) is int and abs(value) < 2**53


def _images(rows, size):
    ids = []
    for item in _array(rows, size):
        _fields(item, "id label pixels")
        _need(type(item["id"]) is int and 0 <= item["id"] < 2**53 and
              type(item["label"]) is int and 0 <= item["label"] <= 9 and
              all(type(x) is int and 0 <= x <= 16 for x in _array(item["pixels"], 64)))
        ids.append(item["id"])
    _need(len(set(ids)) == size)
    return ids


def _hits(model, rows):
    for matrix, size in (("weights", 65), ("scores", 160)):
        for row in _array(model[matrix], size):
            _need(all(_number(x) for x in _array(row, 10)))
    hits = set()
    for item, scores in zip(rows, model["scores"], strict=True):
        gold = item["label"]
        if all(scores[gold] > s for j,s in enumerate(scores) if j != gold):
            hits.add(item["id"])
    return hits


def _validate(data):
    # Enforce the public display contract. The host verifies the retained-only fit and patch bytes.
    _fields(data, "format train test parent requests")
    _need(data["format"] == "wsp.digit-impact.v1")
    train = _images(data["train"], 384)
    test = _images(data["test"], 160)
    _fields(data["parent"], "weights scores")
    before = _hits(data["parent"], data["test"])
    removed = []
    for i, req in enumerate(_array(data["requests"], 48)):
        _fields(req, "id removed weights scores gains losses weight_error score_error patch_sha256")
        _need(req["id"] == f"D{i+1:02d}" and type(req["patch_sha256"]) is str and
              re.fullmatch("[0-9a-f]{64}", req["patch_sha256"]))
        _need(all(_number(req[k]) and req[k] >= 0 for k in ("weight_error", "score_error")))
        batch = _array(req["removed"], (1, 4, 19)[i//16])
        _need(all(type(j) is int for j in batch))
        removed.extend(batch)
        after = _hits(req, data["test"])
        for key, ids in (("gains", after-before), ("losses", before-after)):
            _need(req[key] == [j for j in test if j in ids] and all(type(j) is int for j in req[key]))
    _need(sorted(train) == sorted(removed))


def render(data: dict) -> str:
    """Return one self-contained HTML file from the host's checked, public feature counts and scores."""
    _validate(data)
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    digest = b64encode(sha256(_SCRIPT.encode()).digest()).decode("ascii")
    return (_PAGE.replace("/*CSS*/", _STYLE).replace("/*JS*/", _SCRIPT)
            .replace("/*HASH*/", digest).replace("/*DATA*/", payload))


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-/*HASH*/'; base-uri 'none'; form-action 'none'">
<title>Handwritten digit lab · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap row">
  <span class="brand"><svg width="27" height="27" viewBox="0 0 30 30" aria-hidden="true" fill="currentColor">
    <path d="M1 7h7v16H1zM11 1h7v14h-7zM21 7h7v16h-7z"/><path opacity=".42" d="M11 18h7v11h-7z"/>
  </svg>Open Weight Harness</span>
  <span>Handwritten digit lab</span>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to explore these recorded scores offline.</noscript>
  <div class="intro">
    <h1 id="headline">Can a steady score hide a loss?</h1>
    <p id="summary"></p>
  </div>
  <section class="paper" id="inspect" aria-label="Selected removal" tabindex="-1">
    <div class="toolbar row">
      <div class="nav">
        <button id="previous" aria-label="Previous request">‹</button>
        <select id="request" aria-label="Choose a removal request"></select>
        <button id="next" aria-label="Next request">›</button>
      </div>
      <div class="row" id="totals"></div>
      <div class="jump">
        <button id="show-all">All 48 requests</button><a id="link">Link to this example</a>
      </div>
    </div>
    <div class="selection row" role="status" aria-atomic="true">
      <h2 id="change"></h2><span id="badge"></span>
    </div>
    <div class="stage">
      <section class="removed" aria-labelledby="trained">
        <h3 id="trained"></h3>
        <div id="training"></div>
        <p class="hint">Train ID · true digit. Open a grid to see the 64 counts. Each removal starts from the same parent.</p>
      </section>
      <section class="sample" aria-labelledby="example">
        <div class="row"><h3 id="example"></h3><span id="outcome"></span></div>
        <button id="big" aria-label="Inspect all 64 test feature counts"></button>
        <div class="truth"><span id="label"></span><span>8 × 8 counts</span></div>
      </section>
      <section class="prediction" aria-labelledby="top">
        <h3 id="top">Classifier scores</h3>
        <div id="scores"></div>
        <div id="gap"></div>
        <p id="explain"></p>
        <details>
          <summary>All ten scores and exact gaps</summary>
          <div id="raw"></div>
        </details>
        <button class="text" id="inspect-weight">Explore the weight change</button>
      </section>
    </div>
    <section class="strip" aria-labelledby="inspect-title">
      <div class="row">
        <h3 id="inspect-title">Test examples</h3>
        <select id="test" aria-label="Jump to a test ID"></select>
      </div>
      <div class="row">
        <div id="filters" role="group" aria-label="Filter test examples"></div>
        <div class="nav">
          <button id="back" aria-label="Previous examples">‹</button>
          <span id="page"></span>
          <button id="forward" aria-label="More examples">›</button>
        </div>
      </div>
      <div id="tiles"></div>
      <p class="hint">Each tile shows a test ID and its true digit. Other changes keep the same correctness
        but change the winner or tie status. Stable results can still have different scores.</p>
    </section>
  </section>
  <section id="weights" tabindex="-1" aria-labelledby="weight-title">
    <div class="row">
      <h2 id="weight-title">Which weights moved?</h2>
      <label>Score for <select id="digit"></select></label>
    </div>
    <p id="weight-caption"></p>
    <div class="lens">
      <div>
        <div class="maps">
          <div><h3>Test counts</h3><div id="input-map"></div></div>
          <div><h3>Before</h3><div id="prior-map"></div></div>
          <div><h3>After</h3><div id="post-map"></div></div>
          <div><h3>Change</h3><div id="cells" role="group" aria-label="Choose a changed weight"></div></div>
        </div>
        <div class="scale"><span>Negative</span><i></i><span>Zero</span><i></i><span>Positive</span></div>
        <p class="hint" id="bounds"></p>
        <p class="hint">Select a square on the change map or use arrow keys, then compare that location
          on all four maps. The initial square contributes the largest absolute change to this test score.</p>
      </div>
      <section class="paper detail" aria-label="Weight at the selected location">
        <div class="row"><h3 id="position"></h3><button id="bias">Inspect intercept</button></div>
        <div id="calculation" role="status" aria-atomic="true"></div>
      </section>
    </div>
    <p class="hint">Weight change is after minus before. For a group removal the measured difference
      belongs to the whole set. It cannot assign responsibility to an individual training record.</p>
  </section>
  <section id="all" tabindex="-1" aria-labelledby="board-title">
    <div class="row">
      <h2 id="board-title">All 48 requests</h2>
      <button id="first"></button>
    </div>
    <p>Select a request to inspect it. Gains rise above the line and losses fall below it.
      Every bar uses the same scale and the same 160 test examples.</p>
    <div class="key"><span class="loss">− Lost</span><span class="gain">+ Gained</span><span class="masked">Masked loss</span></div>
    <div id="board"></div>
    <div id="rates"></div>
    <p class="hint">A masked loss means at least one strict loss with as many or more gains.
      Flat and up split those cases by the total correct. A dash means there was no qualifying denominator.
      Repeated losses count each occurrence. Distinct IDs count a test example only once within a row.</p>
    <p class="hint">Each request has a different training set removed. The 384 training IDs appear once each.
      The 48 requests share one parent and one test panel. These counts cannot isolate a size effect.</p>
  </section>
  <section class="methods">
    <h2>Reading the evidence</h2>
    <p>A strict hit needs the true digit to outscore every other digit. Its signed gap is its score minus
      the best rival score. Zero means a tie for first and counts as a miss. The displayed winner breaks
      ties toward the smaller digit. Raw classifier scores are not probabilities.</p>
    <p>Every displayed candidate was checked against a separate fit using only the retained rows.
      The report covers complete checks only. It makes no claim about individual writers or data erasure.</p>
    <details>
      <summary>Selected patch and verification differences</summary>
      <p id="errors"></p><code id="hash"></code>
    </details>
    <p class="source">Adapted from E. Alpaydin &amp; C. Kaynak,
      <a href="https://doi.org/10.24432/C50P49" rel="noreferrer">Optical Recognition of Handwritten Digits</a>,
      UCI Machine Learning Repository (1998),
      <a href="https://creativecommons.org/licenses/by/4.0/" rel="noreferrer">CC BY 4.0</a>.
      Selected rows retain their zero-based IDs within each split. Each grid cell counts marked pixels
      in one 4 × 4 block, from 0 to 16. The model uses these counts divided by 16 and a constant intercept.
      Model scores and weight comparisons were added.</p>
  </section>
  <footer class="row"><span>Open Weight Harness</span><span>Offline report</span></footer>
</main>
<dialog id="zoom" aria-labelledby="zoom-title">
  <div class="row"><h2 id="zoom-title"></h2><button id="close">Close</button></div>
  <p>Feature counts in reading order. Each row runs left to right.</p>
  <div id="count-map"></div>
</dialog>
<script type="application/json" id="evidence">/*DATA*/</script>
<script>/*JS*/</script>
</body>
</html>
"""


_STYLE = """
:root {
  color-scheme:light;--paper:#fffefa;--page:#f5f6f1;--ink:#1a302d;--muted:#51635e;--rule:#d3ddd7;
  --teal:#006b5d;--wash:#dcefe7;--loss:#973b2c;--alert:#ffebe4;--blue:#295687;--sky:#e1edf8;
  --neutral:#e8ece7;--mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
  background:var(--page);color:var(--ink);font:15px/1.45 "Avenir Next","Segoe UI",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums;overflow-wrap:anywhere
}
* {box-sizing:border-box}
body,h1,h2,h3,p {margin:0}
h1,h2,h3,.brand,strong,summary {font-weight:650;line-height:1.18}
h1 {font-size:clamp(27px,3.4vw,39px);letter-spacing:-.045em;text-wrap:balance}
h2 {font-size:22px;letter-spacing:-.035em}
h3 {font-size:17px;letter-spacing:-.025em}
p,.hint,footer,header,label,.truth,.source {color:var(--muted)}
p {font-size:14px;margin-top:6px;max-width:85ch}
.hint,footer,header,label,.truth,.source {font-size:13px}
.wrap {width:min(1160px,93%);margin:auto}
header,.paper,dialog {background:var(--paper)}
header {border-bottom:1px solid var(--rule)}
.row,.brand,.nav,.jump,.truth,.key,#filters,.scale {display:flex;align-items:center;gap:9px}
.row,.truth {justify-content:space-between}
.row,.jump,#filters,.key {flex-wrap:wrap}
header .row {min-height:55px}
.brand {font-size:19px;letter-spacing:-.035em;color:var(--ink)}
.brand svg,summary,a,.text {color:var(--teal)}
a,summary {font-size:14px;font-weight:600;text-underline-offset:3px}
.intro {padding:19px 0}
.intro p {font-size:15px;max-width:none}
button,select,summary,a {cursor:pointer;touch-action:manipulation}
button,select {background:var(--paper);border:1px solid #b8c9be;border-radius:7px;
  color:inherit;font:600 14px/1.25 "Avenir Next","Segoe UI",system-ui,sans-serif;min-height:34px;padding:6px 10px}
button:hover:enabled,select:hover,a.tile:hover {border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
button:disabled {opacity:.5;cursor:default}
:focus-visible {outline:3px solid var(--teal);outline-offset:3px}
section[tabindex] {scroll-margin-top:10px}
.paper {border:1px solid var(--rule);border-radius:13px}
.toolbar {padding:12px 17px;border-bottom:1px solid var(--rule)}
.nav {gap:5px}
.nav button {font-size:22px;line-height:1;width:34px;padding:0 0 3px}
#request {font-size:16px}
#totals {justify-content:flex-start;gap:7px;font-size:14px}
#totals strong {font-size:17px}
#totals span,.key span,#outcome,#badge {border-radius:5px;padding:4px 8px;font-weight:600;font-size:13px}
#totals span {font-size:14px}
.loss {background:var(--alert);color:var(--loss)}
.gain {background:var(--wash);color:#005746}
.other {background:var(--sky);color:var(--blue)}
.stable {background:var(--neutral);color:#455852}
.masked {background:#fff0c3;color:#704808}
.selection {padding:16px 19px 4px}
.stage,.lens,.maps,#training,#tiles,.band,.requests,#cells {display:grid}
.stage {grid-template-columns:minmax(0,1.05fr) minmax(0,.9fr) minmax(0,1.32fr);padding:14px 19px 18px;gap:23px}
.stage>section+section {border-left:1px solid var(--rule);padding-left:22px}
canvas {display:block;width:100%;height:auto;image-rendering:pixelated;border-radius:6px}
#training {gap:8px;margin:10px auto 8px}
#training.s1 {max-width:202px}
#training.s4 {grid-template-columns:repeat(2,minmax(0,1fr));max-width:222px}
#training.s19 {grid-template-columns:repeat(5,minmax(0,1fr));gap:6px}
.training {padding:2px;background:transparent;border-color:transparent;font-size:13px;line-height:1.18}
.training canvas {margin-bottom:4px}
.s19 .training {padding:1px;font-size:11px}
.s19 canvas {border-radius:4px}
.removed .hint {text-align:center}
#big {display:block;background:none;border-color:transparent;margin:11px auto 6px;padding:2px;max-width:228px;width:100%}
.truth {max-width:223px;margin:auto;font-weight:550}
#label {font-weight:650;color:var(--ink);font-size:16px}
table {border-collapse:collapse;text-align:right;width:100%;font-size:14px;margin-top:9px}
th,td {padding:5px}
th {font-weight:550}
thead th {font-size:13px;color:var(--muted)}
th:first-child {text-align:left;padding-left:0}
th:last-child,td:last-child {padding-right:0}
tbody tr {border-top:1px solid var(--rule)}
#scores td b {display:inline-block;min-width:24px;background:var(--neutral);border-radius:4px;text-align:center;
   margin-right:6px;padding:2px;font-size:16px}
#scores .correct b {color:var(--teal);background:var(--wash)}
#scores td {font-family:var(--mono);font-size:13px}
#scores tr:last-child td {font-size:14px;font-weight:650}
#gap {margin-top:8px}
.gap-line {display:grid;grid-template-columns:46px minmax(0,1fr);gap:7px;font-size:12px;align-items:center;margin-top:4px}
.track {height:14px;background:linear-gradient(to right,#fff0ea 50%,#edf8f0 50%);position:relative;border-radius:3px}
.track::before {content:"";position:absolute;height:100%;width:1px;background:#71817d;left:50%}
.track i {position:absolute;top:3px;height:8px;background:var(--teal);border-radius:3px}
.track .negative {background:var(--loss)}
#explain {font-size:14px;color:var(--ink);margin-top:10px}
summary {padding:7px 0}
details {margin-top:6px}
#raw table {font:12px/1.35 var(--mono);table-layout:fixed}
#raw th:first-child {width:15%}
#raw td {overflow-wrap:anywhere}
.text {background:transparent;border:0;text-decoration:underline;text-underline-offset:3px;padding:0}
.strip {padding:14px 18px;border-top:1px solid var(--rule)}
.strip>.row+.row {margin-top:10px}
#filters {gap:5px}
#filters button {font-size:13px;padding-inline:9px}
#filters [aria-pressed=true],#bias[aria-pressed=true] {background:var(--teal);border-color:var(--teal);color:white}
#page {font-size:13px;text-align:center;min-width:72px}
#tiles {gap:7px;grid-template-columns:repeat(12,minmax(0,1fr));margin:10px 0 7px}
.tile {padding:4px;border:1px solid transparent;border-radius:7px;text-decoration:none;text-align:center;font-size:12px}
.tile canvas {margin-bottom:4px;border-radius:4px}
.tile[aria-current=true],#board [aria-pressed=true] {border-color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink)}
#weights,#all,.methods,footer {margin-top:21px;padding-top:17px;border-top:1px solid var(--rule)}
#weights>p {max-width:none}
.lens {grid-template-columns:minmax(0,1.9fr) minmax(0,1fr);gap:20px;margin-top:15px;align-items:start}
.maps {grid-template-columns:repeat(4,minmax(0,1fr));gap:11px}
.maps h3 {font-size:15px;margin-bottom:6px}
#cells {aspect-ratio:1;grid-template-columns:repeat(8,1fr);grid-template-rows:repeat(8,1fr);gap:1px}
#cells button {border:0;border-radius:1px;min-height:0;min-width:0;padding:0}
#cells button:hover,#cells [aria-pressed=true] {box-shadow:inset 0 0 0 2px #16251e,inset 0 0 0 4px white}
#cells button:focus-visible {z-index:1}
.scale {font-size:12px;gap:7px;margin-top:10px}
.scale i {height:9px;border-radius:3px;flex:1;background:linear-gradient(to right,#ac4129,#efede6)}
.scale i:last-of-type {background:linear-gradient(to right,#efede6,#136b86)}
.detail {padding:13px 15px}
.detail h3 {font-size:16px}
#bias {font-size:13px}
#calculation td {font:13px var(--mono)}
#calculation p {color:var(--ink)}
.key {margin:10px 0}
.band {grid-template-columns:94px minmax(0,1fr);gap:8px;margin-bottom:7px;align-items:center}
.band h3 {font-size:14px}
.requests {grid-template-columns:repeat(16,minmax(0,1fr));gap:4px}
.requests button {font-size:12px;border-color:#c6d4cb;padding:5px 2px}
.requests small {display:block;font-size:12px;font-weight:500;margin-top:3px}
.requests b {color:var(--loss)}
.requests em {color:var(--teal);font-style:normal;font-weight:600}
.spark {display:block;position:relative;height:48px;margin:5px 1px}
.spark::before {content:"";position:absolute;left:0;right:0;top:50%;border-top:1px solid #94a69c}
.spark i {position:absolute;bottom:50%;left:30%;width:40%;background:var(--teal);border-radius:2px 2px 0 0}
.spark i+i {bottom:auto;top:calc(50% + 1px);background:#ba543e;border-radius:0 0 2px 2px}
#rates {max-width:740px;margin:17px 0 6px}
#rates table {table-layout:fixed}
.methods p {max-width:92ch;margin-top:11px}
code {display:block;font:13px var(--mono);user-select:all;margin-top:5px}
footer {padding-bottom:18px}
dialog {border:1px solid var(--rule);border-radius:13px;padding:16px;width:min(94%,470px);color:var(--ink)}
dialog::backdrop {background:#10282899}
#count-map table {border-collapse:separate;border-spacing:2px;table-layout:fixed;text-align:center;font:600 15px var(--mono)}
#count-map td {border-radius:3px;padding:10px 1px}
#count-map tr {border:0}
@media(max-width:1050px) {
  .wrap {width:96%}
  .stage {padding:13px;gap:15px}
  .stage>section+section {padding-left:14px}
  .selection,.strip,.toolbar {padding-inline:13px}
  #totals strong {font-size:15px}
  .lens {grid-template-columns:minmax(0,1.56fr) minmax(0,1fr);gap:13px}
  #tiles {grid-template-columns:repeat(6,minmax(0,1fr))}
  .requests {grid-template-columns:repeat(8,minmax(0,1fr))}
}
@media(max-width:875px) {
  .wrap {width:94%;max-width:700px}
  .stage {grid-template-columns:repeat(2,minmax(0,1fr))}
  .stage .removed {grid-column:1/-1;grid-row:2;border-top:1px solid var(--rule);padding-top:13px}
  .stage .sample {border:0;padding:0}
  .lens {grid-template-columns:minmax(0,1fr)}
  .toolbar .jump {width:100%;justify-content:space-between}
  #training.s19 {grid-template-columns:repeat(10,minmax(0,1fr))}
  #training.s4 {grid-template-columns:repeat(4,minmax(0,1fr));max-width:440px}
  .removed .hint {text-align:left}
  .removed #training {margin-inline:0}
  .maps {gap:7px}
  .toolbar #totals {order:2}
  .toolbar .jump {order:3}
}
@media(max-width:630px) {
  .brand {font-size:16px;gap:5px}
  .brand svg {width:21px}
  header .row {min-height:50px}
  header {font-size:12px}
  h2 {font-size:19px}
  h3 {font-size:16px}
  .intro {padding:14px 0}
  .intro p {font-size:14px}
  .stage {grid-template-columns:minmax(0,1fr)}
  .stage .removed {grid-row:3}
  .stage .prediction {border-left:0;border-top:1px solid var(--rule);padding:12px 0 0}
  #big {max-width:205px}
  #training.s19 {grid-template-columns:repeat(5,minmax(0,1fr))}
  #filters {gap:4px}
  #filters button {font-size:12px;padding-inline:6px}
  .jump a,.jump button {font-size:13px}
  #totals {gap:5px}
  #totals strong {font-size:14px}
  #totals span {font-size:12px;padding:4px}
  #tiles,.maps {grid-template-columns:repeat(4,minmax(0,1fr))}
  .maps {grid-template-columns:repeat(2,minmax(0,1fr));gap:13px}
  .band {grid-template-columns:minmax(0,1fr)}
  .requests {grid-template-columns:repeat(4,minmax(0,1fr))}
  #rates table,#rates th {font-size:11px}
  #rates th,#rates td {padding:5px 2px}
  .detail {padding:12px}
  .hint {font-size:12px}
}
@media(max-width:390px) {
  .brand svg {display:none}
  #tiles {grid-template-columns:repeat(3,minmax(0,1fr))}
  .selection,.stage,.toolbar,.strip {padding-inline:9px}
  .jump a,.jump button {font-size:12px}
  #test {max-width:140px}
  #totals span {font-size:12px}
}
@media(forced-colors:active) {
  button[aria-pressed=true],.tile[aria-current=true] {outline:2px solid currentColor;outline-offset:-4px}
}
"""


_SCRIPT = """
'use strict';
const $=id=>document.getElementById(id);
const {train,test,parent:baseline,requests}=JSON.parse($('evidence').textContent);
const training=new Map(train.map(t=>[t.id,t])), ordinals=new Map(test.map((t,i)=>[t.id,i]));
const digits=[0,1,2,3,4,5,6,7,8,9], filters={loss:'Losses',gain:'Gains',other:'Other changes',stable:'Stable',all:'All'};
const words={loss:'Loss',gain:'Gain',other:'Other change',stable:'Stable'};
const masks=r=>r.losses.length>0&&r.gains.length>=r.losses.length;
const hidden=requests.filter(masks);
const first=hidden[0]||requests.find(r=>r.losses.length)||requests[0];
const number=x=>x===0?'0':Math.abs(x)<.0001||Math.abs(x)>=1000?x.toExponential(3):x.toFixed(4);
const signed=x=>(x>0?'+':'')+number(x);
const delta=n=>(n>0?'+':'')+n;
const link=(r,id)=>'#request='+r.id+'&test='+id;
const plural=(n,w,s='s')=>n+' '+w+(n===1?'':s);
const el=(tag,text='',cls='')=>{
  const e=document.createElement(tag);
  e.textContent=text;
  if(cls)e.className=cls;
  return e;
};
function table(id,caption,labels,rows){
  const t=el('table'), top=t.createTHead().insertRow(), body=t.createTBody();
  t.setAttribute('aria-label',caption);
  for(const label of labels){const th=el('th',label);th.scope='col';top.append(th);}
  for(const values of rows){
    const tr=body.insertRow();
    values.forEach((value,i)=>{
      const td=el(i===0?'th':'td');
      if(i===0)td.scope='row';
      td.append(value);tr.append(td);
    });
  }
  $(id).replaceChildren(t);
}
function rank(scores,label){
  const order=digits.slice().sort((a,b)=>scores[b]-scores[a]||a-b);
  const [winner,second]=order, rival=winner===label?second:winner;
  const gap=scores[label]-scores[rival], tie=scores[winner]===scores[second];
  return {scores,winner,second,rival,gap,tie,hit:gap>0};
}
const before=test.map((item,i)=>rank(baseline.scores[i],item.label));
const correct=before.filter(row=>row.hit).length;
let req, rows, selected, filter, page=0, weight;
function compare(r){
  return test.map((item,i)=>{
    const a=before[i], b=rank(r.scores[i],item.label);
    const kind=a.hit!==b.hit?(a.hit?'loss':'gain'):a.winner!==b.winner||a.tie!==b.tie?'other':'stable';
    return {item,a,b,kind};
  });
}
function mix(a,b,t){
  return 'rgb('+a.map((x,i)=>Math.round(x+(b[i]-x)*t)).join(',')+')';
}
const ink=v=>mix([14,38,49],[241,255,222],v/16);
const heat=(v,limit)=>mix([239,237,230],v<0?[172,65,41]:[19,107,134],limit?Math.abs(v)/limit:0);
function grid(values,color,label,ring=-1){
  const c=el('canvas');
  c.width=c.height=320;c.setAttribute('role','img');c.setAttribute('aria-label',label);
  const ctx=c.getContext('2d');
  values.forEach((v,i)=>{
    const x=(i%8)*40,y=Math.floor(i/8)*40;
    ctx.fillStyle=color(v);ctx.fillRect(x,y,40,40);
    if(i===ring){
      ctx.strokeStyle='#132b2e';ctx.lineWidth=7;ctx.strokeRect(x+4,y+4,32,32);
      ctx.strokeStyle='white';ctx.lineWidth=3;ctx.strokeRect(x+4,y+4,32,32);
    }
  });
  return c;
}
function picture(item,side){
  return grid(item.pixels,ink,side+' '+item.id+', true digit '+item.label+', 8 by 8 feature counts');
}
function zoom(item,side){
  $('zoom-title').textContent=side+' '+item.id+' · True digit '+item.label;
  const t=el('table');
  t.setAttribute('aria-label','Eight rows of eight feature counts');
  for(let i=0;i<8;i++){
    const tr=t.insertRow();
    for(const v of item.pixels.slice(i*8,i*8+8)){
      const cell=tr.insertCell();
      cell.textContent=v;
      cell.style.background=ink(v);cell.style.color=v<7?'white':'#041117';
    }
  }
  $('count-map').replaceChildren(t);
  $('zoom').showModal();
}
function removed(){
  const n=req.removed.length;
  $('trained').textContent=plural(n,'training record')+' removed';
  const root=$('training');
  root.className='s'+n;root.replaceChildren();
  for(const id of req.removed){
    const item=training.get(id), b=el('button','','training');
    b.title='Train '+id+' · True digit '+item.label+' · Inspect feature counts';
    b.setAttribute('aria-label',b.title);
    b.append(picture(item,'Train'),(n===19?'':'Train ')+id+' · '+item.label);
    b.onclick=()=>zoom(item,'Train');
    root.append(b);
  }
}
function report(){
  const l=req.losses.length,g=req.gains.length, net=g-l;
  const index=requests.indexOf(req);
  $('request').value=req.id;
  $('previous').disabled=index===0;
  $('next').disabled=index===47;
  $('totals').replaceChildren(el('strong',correct+' → '+(correct+net)+' / 160 correct'),
    el('span','−'+l+' lost','loss'),el('span','+'+g+' gained','gain'));
  $('change').textContent=masks(req)?(net?'The total rose despite '+plural(l,'loss','es'):
    'Equal totals hide '+plural(l,'loss','es')):net<0?'The total fell by '+Math.abs(net):
    g?'The total rose by '+g:'No strict hits gained or lost';
  $('badge').className=masks(req)?'masked':l?'loss':g?'gain':'stable';
  $('badge').textContent=req.id+' · '+(masks(req)?'Masked loss':l?'Net loss':g?'Net gain':'No net change');
  $('errors').textContent=req.id+' · Maximum absolute difference from the independent fit. Weights '+
    req.weight_error+', scores '+req.score_error+'. Saved classifier SHA-256';
  $('hash').textContent=req.patch_sha256;
  removed();
  for(const b of $('board').querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset.req===req.id);
}
function scores(){
  const {a,b,item,kind}=selected;
  $('example').textContent='Test '+item.id;
  $('outcome').className=kind;
  $('outcome').textContent=kind==='stable'?(a.hit?'Kept hit':'Kept miss'):words[kind];
  $('big').replaceChildren(picture(item,'Test'));
  $('big').setAttribute('aria-label','Inspect 64 counts for test '+item.id+', digit '+item.label);
  $('label').textContent='True digit '+item.label;
  const leader=(row,key)=>{
    const d=row[key], cell=el('span','',d===item.label?'correct':'');
    cell.append(el('b',d),number(row.scores[d]));
    cell.title='Digit '+d+', score '+row.scores[d];
    return cell;
  };
  table('scores','Top scores and strict true-class gap',['Rank','Before','After'],[
    ['First',leader(a,'winner'),leader(b,'winner')],['Second',leader(a,'second'),leader(b,'second')],
    ['First tied?',a.tie?'Yes':'No',b.tie?'Yes':'No'],['True gap',signed(a.gap),signed(b.gap)]
  ]);
  const limit=Math.max(Math.abs(a.gap),Math.abs(b.gap))||1;
  $('gap').replaceChildren();
  for(const [key,row] of [['Before',a],['After',b]]){
    const line=el('div','','gap-line'), track=el('div','','track'), mark=el('i','',row.gap<0?'negative':'');
    line.setAttribute('aria-hidden','true');
    const size=50*Math.abs(row.gap)/limit;
    mark.style.left=(row.gap<0?50-size:50)+'%';mark.style.width=size+'%';
    track.append(mark);line.append(key,track);$('gap').append(line);
  }
  const message=kind==='loss'?(b.gap===0?'A new tie at the top costs a strict hit.':
      'Digit '+b.winner+' now outscores the true '+item.label+'.'):
    kind==='gain'?'The true '+item.label+' now beats every rival.':
    kind==='other'?'The result changed without changing strict correctness.':
    b.hit?'The correct digit stays ahead.':'The true digit still lacks a strict lead.';
  $('explain').textContent=message+' '+(a.winner===b.winner&&(a.tie||b.tie)?
    'The displayed winner stayed the same. ':'')+'The gap is the true score minus the best rival. Zero is a tie.';
  table('raw','Exact scores for test '+item.id,['Digit','Before','After'],
    [...digits.map(d=>[d,a.scores[d],b.scores[d]]),['Gap',a.gap,b.gap]]);
}
function jumpTo(id){
  const target=$(id);
  target.focus({preventScroll:true});
  target.scrollIntoView({block:'start'});
}
function choose(r,id,mode,move=false){
  if(r!==req){
    req=r;rows=compare(r);report();
    $('test').replaceChildren();
    for(const row of rows)$('test').add(new Option('Test '+row.item.id+' · '+words[row.kind],row.item.id));
  }
  selected=id!==undefined?rows[ordinals.get(id)]:rows.find(x=>x.kind==='loss')||rows.find(x=>x.kind!=='stable')||rows[0];
  $('test').value=selected.item.id;
  filter=mode||(selected.kind==='stable'?'all':selected.kind);
  page=Math.floor(pool().indexOf(selected)/12);
  $('link').href=link(req,selected.item.id);
  scores();tiles();maps();
  if(move)jumpTo('inspect');
}
function navigate(r,id,mode,move=false){
  choose(r,id,mode,move);
  const dest=link(req,selected.item.id);
  if(location.hash!==dest)location.hash=dest;
}
function fragment(){
  const match=/^#request=(D[0-9]{2})&test=([0-9]{1,16})$/.exec(location.hash);
  const r=match&&requests.find(x=>x.id===match[1]), id=match&&Number(match[2]);
  if(!r||!ordinals.has(id)){choose(first);return;}
  if(req!==r||selected.item.id!==id)choose(r,id);
}
function pool(){
  return filter==='all'?rows:rows.filter(row=>row.kind===filter);
}
function tiles(){
  const items=pool(), start=page*12;
  for(const button of $('filters').children){
    const k=button.dataset.kind;
    const n=k==='all'?160:rows.filter(row=>row.kind===k).length;
    button.disabled=n===0;
    button.textContent=filters[k]+' '+n;
    button.setAttribute('aria-pressed',filter===k);
  }
  $('back').disabled=page===0;
  $('forward').disabled=start+12>=items.length;
  $('page').textContent=(start+1)+'–'+Math.min(start+12,items.length)+' of '+items.length;
  $('tiles').replaceChildren();
  for(const {item,a,b,kind} of items.slice(start,start+12)){
    const tile=el('a','','tile '+kind);
    tile.href=link(req,item.id);
    tile.title='Test '+item.id+', true digit '+item.label+'. '+words[kind]+'. Winner '+a.winner+' → '+b.winner;
    tile.setAttribute('aria-label',tile.title);
    tile.setAttribute('aria-current',item===selected.item);
    tile.append(picture(item,'Test'),item.id+' · '+item.label);
    tile.onclick=e=>{
      if(e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return;
      e.preventDefault();
      navigate(req,item.id,filter,true);
    };
    $('tiles').append(tile);
  }
}

function maps(){
  const {item,a,b}=selected;
  const digit=$('digit').value==='true'?item.label:Number($('digit').value);
  const prior=baseline.weights.map(row=>row[digit]), post=req.weights.map(row=>row[digit]);
  const diff=post.map((n,i)=>n-prior[i]);
  const x=[...item.pixels.map(v=>v/16),1];
  const score=diff.map((d,i)=>x[i]*d);
  const max=Math.max(...prior.slice(0,64).map(Math.abs),...post.slice(0,64).map(Math.abs));
  const bound=Math.max(...diff.slice(0,64).map(Math.abs));
  weight={digit,prior,post,diff,x,score,max,bound};
  $('weight-caption').textContent=req.id+' · Test '+item.id+' · Digit '+digit+' score '+
    number(a.scores[digit])+' → '+number(b.scores[digit])+' ('+signed(b.scores[digit]-a.scores[digit])+').';
  $('bounds').textContent='Before and after share ±'+number(max)+'. The change map uses ±'+number(bound)+
    '. Both scales exclude the intercept.';
  for(const [i,cell] of Array.from($('cells').children).entries()){
    cell.style.backgroundColor=heat(diff[i],bound);
    cell.title='Row '+(1+Math.floor(i/8))+', column '+(1+i%8)+'. Weight change '+diff[i]+
      '. Score contribution '+score[i]+'.';
    cell.setAttribute('aria-label',cell.title);
  }
  const magnitudes=score.slice(0,64).map(Math.abs);
  inspect(magnitudes.indexOf(Math.max(...magnitudes)));
}
function inspect(i){
  const {prior,post,diff,x,score,max,digit}=weight;
  const {item,a,b}=selected;
  $('input-map').replaceChildren(grid(item.pixels,ink,'Counts for test '+item.id,i));
  for(const [name,values] of [['prior',prior],['post',post]]){
    $(name+'-map').replaceChildren(grid(values.slice(0,64),v=>heat(v,max),
      (name==='prior'?'Before':'After')+' weights for digit '+digit,i));
  }
  Array.from($('cells').children).forEach((cell,j)=>{
    cell.setAttribute('aria-pressed',i===j);
    cell.tabIndex=j===(i===64?0:i)?0:-1;
  });
  $('bias').setAttribute('aria-pressed',i===64);
  $('position').textContent=i===64?'Intercept':'Row '+(1+Math.floor(i/8))+' · Column '+(1+i%8);
  table('calculation','Weight and contribution',['Term','Value'],[
    ['Input',i===64?'Constant 1':item.pixels[i]+' / 16'],['Before weight',number(prior[i])],
    ['After weight',number(post[i])],['Weight change',signed(diff[i])],
    ['Input × change',signed(score[i])],['Total score change',signed(b.scores[digit]-a.scores[digit])]
  ]);
  $('calculation').append(el('p','The 64 feature contributions plus the intercept change sum to the score change, up to rounding.','hint'));
}
function setupMaps(){
  $('digit').add(new Option('True digit','true'));
  digits.forEach(d=>$('digit').add(new Option('Digit '+d,d)));
  $('digit').onchange=maps;
  $('bias').onclick=()=>inspect(64);
  for(let i=0;i<64;i++){
    const cell=el('button');
    cell.onclick=()=>inspect(i);
    cell.onkeydown=e=>{
      const j={ArrowLeft:i%8?i-1:i,ArrowRight:i%8<7?i+1:i,ArrowUp:Math.max(i-8,i%8),
        ArrowDown:Math.min(i+8,56+i%8),Home:0,End:63}[e.key];
      if(j===undefined)return;
      e.preventDefault();inspect(j);
      $('cells').children[j].focus({preventScroll:true});
    };
    $('cells').append(cell);
  }
}
function ratio(n,d){return d?n+'/'+d:'—';}
function rates(title,items){
  const masked=items.filter(masks), up=masked.filter(r=>r.gains.length>r.losses.length).length;
  const steady=items.filter(r=>r.gains.length>=r.losses.length);
  const losses=items.flatMap(r=>r.losses);
  return [title,ratio(masked.length,items.length),ratio(masked.length,steady.length),
    masked.length-up,up,losses.length,new Set(losses).size];
}
function board(){
  const flat=hidden.filter(r=>r.gains.length===r.losses.length).length;
  $('headline').textContent=hidden.length?hidden.length+' of 48 removals masked prediction losses':
    'No masked losses across 48 removals';
  $('summary').textContent=hidden.length?flat+' kept the same score while losing a correct answer and '+
    (hidden.length-flat)+' improved despite a loss. The first masked loss is '+first.id+'.':
    first.losses.length?'Every request with losses lowered the total. The first loss is '+first.id+'.':
    'No request lost a previously correct answer on this test panel.';
  $('first').textContent=hidden.length?'First masked loss · '+first.id:first.losses.length?'First loss · '+first.id:'Return to D01';
  $('first').onclick=()=>navigate(first,undefined,undefined,true);
  const totals=[], peak=Math.max(1,...requests.flatMap(r=>[r.losses.length,r.gains.length]));
  for(const [i,size] of [1,4,19].entries()){
    const items=requests.slice(16*i,16*i+16);
    const band=el('div','','band'), buttons=el('div','','requests');
    band.append(el('h3',plural(size,'record')),buttons);
    for(const r of items){
      const l=r.losses.length, g=r.gains.length;
      const cell=el('button',r.id,masks(r)?'masked':''), numbers=el('small');
      cell.dataset.req=r.id;
      cell.title=r.id+' · '+plural(size,'record')+' removed, '+l+' lost, '+g+' gained'+(masks(r)?', masked loss':'');
      cell.setAttribute('aria-label',cell.title);
      const plot=el('span','','spark');
      plot.setAttribute('aria-hidden','true');
      for(const value of [g,l]){
        const bar=el('i');
        bar.style.height=(48*value/peak)+'%';
        plot.append(bar);
      }
      numbers.append(el('b',l?'−'+l:'0'),' ',el('em',g?'+'+g:'0'));cell.append(plot,numbers);
      cell.onclick=()=>navigate(r,undefined,undefined,true);
      buttons.append(cell);
      $('request').add(new Option(r.id+' · '+plural(size,'record'),r.id));
    }
    $('board').append(band);
    totals.push(rates(size,items));
  }
  table('rates','Masked losses by removal size',
    ['Removed','Masked / all','Masked / flat or up','Flat','Up','Losses','Distinct IDs'],
    [...totals,rates('All',requests)]);
}
function init(){
  board();setupMaps();
  $('request').onchange=()=>navigate(requests[$('request').selectedIndex]);
  $('previous').onclick=()=>navigate(requests[requests.indexOf(req)-1]);
  $('next').onclick=()=>navigate(requests[requests.indexOf(req)+1]);
  $('test').onchange=()=>navigate(req,Number($('test').value),undefined,true);
  $('big').onclick=()=>zoom(selected.item,'Test');
  $('close').onclick=()=>$('zoom').close();
  $('show-all').onclick=()=>jumpTo('all');
  $('inspect-weight').onclick=()=>jumpTo('weights');
  $('back').onclick=()=>{page--;tiles();};
  $('forward').onclick=()=>{page++;tiles();};
  for(const k of Object.keys(filters)){
    const button=el('button');
    button.dataset.kind=k;
    button.onclick=()=>{
      if(k==='all'||selected.kind===k){filter=k;page=k==='all'?0:Math.floor(pool().indexOf(selected)/12);tiles();}
      else navigate(req,rows.find(r=>r.kind===k).item.id,k);
    };
    $('filters').append(button);
  }
  window.addEventListener('hashchange',fragment);
  fragment();
}
init();
"""
