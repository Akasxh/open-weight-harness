"""Build a standalone score inspector. Only the four-case example enters the file."""

import json
from pathlib import Path

from . import _browser


# Match the Open Weight Harness scores sample, including the shuffled rows and class columns.
_EXAMPLE = (
    "id,red,blue,green\n1,5,1,0\n03,4,1,0\n4,1,0,4\n01,3,2,0\n",
    "id,green,blue,red\n03,0,4,1\n01,1,3,3\n1,0,5,2\n4,5,0,0\n",
)


def render() -> str:
    """Only the built-in synthetic example enters the saved file."""
    sample = json.dumps(_EXAMPLE, separators=(",", ":"))
    return _browser.document(_PAGE, _CSS, _CORE + _APP.replace("/*EXAMPLE*/", sample))


def write(directory: Path) -> Path:
    """Create Inspect-scores.html once inside an existing directory."""
    return _browser.create(directory, "Inspect-scores.html", render())


# Standalone, pure scoring functions. Synthetic tests exercise this exact JavaScript.
_CORE = r"""
const MAX_BYTES=4*1024*1024, MAX_ROWS=4096, MAX_CLASSES=128, MAX_CELLS=131072;
const validName=/^[A-Za-z0-9_][A-Za-z0-9_.:/-]{0,95}$/;
const decimal=/^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?$/;
class InputError extends Error {}
function requireInput(ok,message) {
  if(!ok) throw new InputError(message);
}
// Normalize decimal digits and exponent without converting the significand to a number.
// JS and Python can print the same shortest decimal using different powers of ten.
function canonical(text) {
  const [mantissa,power='0']=text.toLowerCase().split('e');
  const [integer,fraction='']=mantissa.replace(/^[+-]/,'').split('.');
  const raw=(integer+fraction).replace(/^0+/,'');
  if(!raw) return '0';
  const digits=raw.replace(/0+$/,'');
  return (mantissa[0]==='-'?'-':'')+digits+'e'+(Number(power)-fraction.length+raw.length-digits.length);
}
function score(text,where) {
  requireInput(text.length<=64 && decimal.test(text),where+' needs a decimal score in every class column.');
  const x=Number(text);
  requireInput(Number.isFinite(x) && canonical(text)===canonical(String(x)),
    where+' has a score outside the supported precision or range.');
  return x;
}
function table(text,side) {
  requireInput(typeof text==='string' && text.length>0 && text.length<=MAX_BYTES,side+' must be a nonempty file up to 4 MiB.');
  if(text.charCodeAt(0)===0xfeff) text=text.slice(1);
  requireInput(!/[^\x20-\x7e\r\n]/.test(text) && !/\r(?!\n)/.test(text) && !text.includes('"'),
    side+' needs literal ASCII fields, no quotes, and LF or CRLF lines.');
  const lines=text.replace(/\r?\n$/,'').split(/\r?\n/,MAX_ROWS+2);
  const header=lines.shift().split(',',MAX_CLASSES+2), names=header.slice(1);
  requireInput(header[0]==='id' && names.length>=2 && names.length<=MAX_CLASSES,
    side+' must start with id and 2–128 class columns.');
  requireInput(new Set(header).size===header.length && names.every(n=>validName.test(n)),
    side+' needs unique class names in the supported format. The name id is reserved.');
  requireInput(lines.length && lines.length<=MAX_ROWS && lines.length*names.length<=MAX_CELLS,
    side+' must have 1–4,096 data rows and at most 131,072 scores.');
  const data=new Map();
  lines.forEach((line,i)=>{
    const where=side+' line '+(i+2), cells=line.split(',',names.length+2);
    requireInput(cells.length===header.length,where+' has the wrong number of fields.');
    const id=cells.shift();
    requireInput(validName.test(id) && !data.has(id),where+' has a repeated or unsupported ID.');
    const scores=cells.map(cell=>score(cell,where));
    requireInput(Number.isFinite(Math.max(...scores)-Math.min(...scores)),where+' has an unrepresentable margin.');
    data.set(id,scores);
  });
  return {names,data};
}
function snapshot(scores) {
  const top=Math.max(...scores), winner=scores.indexOf(top);
  const second=Math.max(...scores.filter((_,i)=>i!==winner));
  return {scores,top,winner,tie:second===top,gap:top-second,
    margins:scores.map((v,i)=>v-(i===winner?second:top))};
}
function align(before,after) {
  const a=table(before,'Before'), b=table(after,'After');
  const order=a.names.map(name=>b.names.indexOf(name));
  requireInput(a.names.length===b.names.length && !order.includes(-1),
    'The class names differ. Match both headers exactly, in any order.');
  requireInput(a.data.size===b.data.size && [...a.data.keys()].every(id=>b.data.has(id)),
    'The IDs differ. Include every case exactly once in both files.');
  const rows=[];
  for(const [id,prior] of a.data) {
    const later=b.data.get(id), left=snapshot(prior), right=snapshot(order.map(i=>later[i]));
    const changed=left.winner!==right.winner;
    rows.push({id,before:left,after:right,changed,tied:left.tie||right.tie,
      strict:!left.tie && (changed||right.tie),winner:changed});
  }
  return {names:a.names,rows};
}
function nominate(rows,mode) {
  requireInput(mode==='strict'||mode==='winner','Unknown comparison rule.');
  let chosen=null,eligible=0;
  for(const row of rows) {
    if(!row[mode]) continue;
    eligible++;
    if(!chosen || row.before.gap>chosen.before.gap) chosen=row;
  }
  return {chosen,eligible};
}
function verify(pair,mode,label) {
  const {chosen,eligible}=nominate(pair.rows,mode);
  const i=pair.names.indexOf(label);
  requireInput(chosen && i>=0,'Choose the independent class for the suggested ID.');
  function facts(side) {
    const margin=side.margins[i];
    return {winner:pair.names[side.winner],tie:side.tie,margin,hit:mode==='strict'?margin>0:side.winner===i};
  }
  const before=facts(chosen.before), after=facts(chosen.after);
  return {id:chosen.id,label,before,after,loss:before.hit&&!after.hit,unresolved:eligible-1};
}
"""


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-/*HASH*/'; style-src 'sha256-/*STYLEHASH*/'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="referrer" content="no-referrer">
<title>Inspect score changes · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap line">
  <a class="brand" href="Start.html"><svg width="25" height="25" viewBox="0 0 30 30" fill="currentColor" aria-hidden="true">
    <path d="M1 7h7v16H1zM11 1h7v16H11zM21 7h7v16H21z"/>
  </svg>Open Weight Harness</a>
  <a href="Compare-edits.html">Compare labeled edits</a>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to compare local CSV files. No network connection is needed.</noscript>
  <div class="intro">
    <h1>Which predictions could have lost a hit?</h1>
    <p>Compare two score tables for the same cases. Higher scores win. Use one independent label to check a possible loss.</p>
  </div>
  <section class="upload" aria-label="Local CSV input">
    <div class="slots">
      <label class="slot" id="before-slot">
        <input id="before" aria-label="Before CSV" type="file" accept=".csv,text/csv,text/plain" autocomplete="off">
        <b>Before CSV · baseline</b><span id="before-state">Choose or drop one file</span>
      </label>
      <label class="slot" id="after-slot">
        <input id="after" aria-label="After CSV" type="file" accept=".csv,text/csv,text/plain" autocomplete="off">
        <b>After CSV · update</b><span id="after-state">Choose or drop one file</span>
      </label>
      <div class="file-actions">
        <button id="compare" class="primary" disabled>Compare files</button>
        <button id="example">Load example</button>
        <button id="clear">Clear</button>
      </div>
    </div>
    <div id="orientation" hidden>
      <div class="line">
        <p>Losses are measured from the baseline to the update. Before also sets the tie order.</p>
        <button id="names" aria-expanded="false" aria-controls="filenames">Show file names</button>
      </div>
      <div id="filenames" hidden>
        <p>Before · <bdi id="before-name"></bdi></p>
        <p>After · <bdi id="after-name"></bdi></p>
        <p id="same-name" hidden>The names match. Check which copy belongs in each slot.</p>
      </div>
    </div>
    <div class="line info">
      <p id="status" role="status" aria-atomic="true"></p>
      <span>Local memory only. The page sends and saves nothing.</span>
    </div>
    <p id="error" role="alert" hidden></p>
    <details id="format">
      <summary>CSV format, limits and an example</summary>
      <div class="instructions">
        <div>
          <p>Use exact text IDs, one row per ID and one score per class.
            Rows and classes may appear in a different order. <code>01</code> and <code>1</code> are distinct.
            Use comparable score units across rows and supply pseudonymous IDs.</p>
          <p>This page accepts a subset of Open Weight Harness CSV. Start with lowercase <code>id</code>.
            Class names and IDs are case sensitive and 1–96 characters long.
            Start with an ASCII letter, digit or underscore. Later characters may also include
            <code>.</code>, <code>:</code>, <code>/</code> and <code>-</code>.
            No spaces, quotes, blank lines or duplicate names. Use LF or CRLF. A single UTF-8 BOM is allowed.</p>
          <p>Each file permits 4 MiB, 1–4,096 rows, 2–128 classes and 131,072 scores.
            Use finite decimals up to 64 characters, optionally with a sign and a one- to three-digit exponent.
            The decimal value must survive conversion to a binary64 number and its shortest decimal representation.
            All class margins must be finite.</p>
        </div>
        <div class="samples">
          <div><b>Before</b><pre id="before-csv"></pre></div>
          <div><b>After</b><pre id="after-csv"></pre></div>
        </div>
      </div>
    </details>
  </section>

  <section id="results" hidden aria-label="Comparison">
    <div class="line mode">
      <h2 id="panel"></h2>
      <div class="buttons" role="group" aria-label="Scoring rule">
        <button id="strict" aria-pressed="true">Strict lead</button>
        <button id="winner" aria-pressed="false">Resolved winner</button>
      </div>
    </div>
    <p id="rule"></p>
    <section class="check" aria-label="Optional independent check">
      <div>
        <h3 id="question"></h3>
        <p id="reason"></p>
        <p id="tip" hidden></p>
      </div>
      <div>
        <div id="answer">
          <label for="label">Independent class for <b id="nominee"></b></label>
          <div class="buttons">
            <select id="label" autocomplete="off"></select>
            <button id="check" class="primary" disabled>Check label</button>
            <button id="explore">Explore without a label</button>
          </div>
        </div>
        <div id="verdict" role="status" aria-atomic="true"></div>
        <p id="pending"><b id="unresolved"></b> unresolved <span id="eligible"></span></p>
      </div>
    </section>
    <div id="explorer" hidden>
      <div id="filters" role="group" aria-label="Filter cases"></div>
      <div class="columns">
        <section class="paper roster" aria-labelledby="case-title">
          <div class="line">
            <h2 id="case-title">Cases</h2>
            <label>Find ID <input type="search" id="search" maxlength="96" autocomplete="off" spellcheck="false"></label>
          </div>
          <p id="range" role="status"></p>
          <div id="case-list">
            <table id="cases" aria-label="Resolved winners in original row order">
              <thead><tr><th scope="col">ID</th><th scope="col">Before</th><th scope="col">After</th><th scope="col">Loss</th></tr></thead>
              <tbody></tbody>
            </table>
            <div class="buttons" id="pages">
              <button id="earlier">Previous page</button><button id="later">Next page</button>
            </div>
          </div>
          <p class="hint">Winners use the original class order. “Possible” means a hit could have been lost under the selected rule.</p>
        </section>
        <section class="paper inspect" id="inspect" aria-labelledby="selected" tabindex="-1">
          <div class="line">
            <h2 id="selected"></h2>
            <div class="buttons">
              <button id="prev" aria-label="Previous case">←</button>
              <button id="next" aria-label="Next case">→</button>
            </div>
          </div>
          <p id="explain" aria-live="polite"></p>
          <div id="chart" role="region" aria-label="Class scores and margins" tabindex="0">
            <table id="scores" aria-label="Scores with signed margins below">
              <thead><tr><th scope="col">Class</th><th scope="col" class="old">○ Before</th>
                <th scope="col" class="plot">Lower → higher</th><th scope="col" class="new">◆ After</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
          <p class="hint">Below each score, the margin is that class’s score minus its best rival’s.
            Positive means a unique lead. Zero means a tie for first. The plot spans this case’s scores.</p>
          <div class="buttons" id="shortcuts">
            <button id="return">Show suggested ID</button>
            <button id="tie-demo">Inspect example 01</button>
          </div>
        </section>
      </div>
    </div>
  </section>
  <footer>
    <p>A single check cannot establish overall accuracy or rule out losses on other unresolved cases.
      This page compares supplied numbers. It cannot verify how the scores were produced or whether training data was removed.</p>
    <p>Choose Clear when finished. Other people can see scores and labels on your screen.</p>
  </footer>
</main>
<template id="track">
  <svg viewBox="0 0 216 28" aria-hidden="true">
    <path d="M10 14H206" stroke="#c8d6d0" stroke-width="1.5"/>
    <line y1="14" y2="14" stroke="#67817b" stroke-width="3"/>
    <circle cy="14" r="8" stroke="#28547f" stroke-width="2.5" fill="white"/>
    <path d="M0 7 L7 14 L0 21 L-7 14Z" fill="#006853"/>
  </svg>
</template>
<script>/*JS*/</script>
</body>
</html>
"""


_CSS = """
:root {
  color-scheme:light;--page:#f3f7f4;--ink:#16352f;--sub:#4b645d;--line:#ccd9d2;--teal:#006550;
  --mint:#d9f2e8;--blue:#28547f;--sky:#e4eef8;--rust:#95391f;--peach:#fbe6db;
  font:15px/1.4 "Avenir Next","Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums;
  background:var(--page);color:var(--ink);overflow-wrap:anywhere
}
* {box-sizing:border-box}
[hidden] {display:none!important}
body,h1,h2,h3,p {margin:0}
.wrap {width:min(94%,1180px);margin:auto}
.line,.buttons,.brand,.file-actions,.slot,#filters {display:flex;align-items:center;gap:7px}
.line,.buttons,#filters {flex-wrap:wrap}
.line {justify-content:space-between}
header {background:white;border-bottom:1px solid var(--line)}
header .line {min-height:46px;padding:7px 0}
a,.brand,h1,h2,h3,b,strong,summary {font-weight:650}
a,summary {color:var(--teal);font-size:14px;text-underline-offset:3px}
.brand {font-size:18px;color:var(--ink);letter-spacing:-.03em;text-decoration:none}
.brand svg,.new {color:var(--teal)}
.old {color:var(--blue)}
h1,h2,h3 {letter-spacing:-.03em;line-height:1.16;text-wrap:balance}
h1 {font-size:clamp(28px,3vw,39px);letter-spacing:-.045em}
h2 {font-size:19px}
h3 {font-size:20px}
p {color:var(--sub);margin-top:5px}
label,.hint,.info,#range,footer,small {font-size:13px;color:var(--sub)}
.intro {margin:17px 0 13px}
button,select,input {
  background:white;border:1px solid #a8bdb3;border-radius:7px;color:var(--ink);
  font:600 14px/1.2 "Avenir Next","Segoe UI",system-ui,sans-serif;min-height:35px;padding:6px 10px;max-width:100%
}
button,select,summary,.slot {cursor:pointer;touch-action:manipulation}
button:hover:enabled,select:hover {border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
button:disabled {background:#edf1ef;color:#63776f;cursor:default;border-color:#d0ddd5}
.primary:enabled,button[aria-pressed=true] {background:var(--ink);color:white;border-color:var(--ink)}
.primary:enabled:hover,button[aria-pressed=true]:hover {background:var(--teal)}
:focus-visible,.slot:focus-within {outline:3px solid var(--blue);outline-offset:3px}
.slots,.columns,.check,.instructions,.samples {display:grid;gap:12px}
.slots {grid-template-columns:repeat(2,minmax(0,1fr)) auto}
.slot {position:relative;justify-content:center;border:1px dashed #77998d;background:white;
  border-radius:8px;padding:10px;min-height:48px;flex-wrap:wrap}
.slot b {color:var(--ink);font-size:15px}
.slot input {position:absolute;inset:0;width:100%;height:100%;cursor:pointer;opacity:0}
.slot input::file-selector-button {cursor:pointer}
.slot:hover,.slot.hover,.slot.ready {border-color:var(--teal);background:var(--mint)}
.slot.ready {border-style:solid}
#orientation {font-size:13px;margin-top:7px}
#orientation p {margin:0}
#names {font-size:13px;padding:4px 8px;min-height:31px}
#filenames {padding:7px 10px;margin-top:5px;border-left:3px solid var(--blue);background:white}
#filenames bdi {font-weight:600;color:var(--ink)}
#same-name {color:var(--rust)}
.info {margin:7px 0}
.info p {margin:0;color:var(--ink);font-weight:550}
#error {background:var(--peach);color:var(--rust);padding:9px 12px;border-radius:6px}
details {margin-top:7px}
summary {font-size:13px}
.instructions {grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);margin-top:9px;padding:13px;
  background:white;border-radius:8px;font-size:13px}
.instructions p:first-child {margin-top:0}
.samples {grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}
pre {white-space:pre-wrap;font-size:12px;padding:8px;background:var(--page);border-radius:6px;user-select:all}
.mode {margin-top:14px;border-top:1px solid var(--line);padding-top:13px}
#rule {font-size:14px}
.check {grid-template-columns:minmax(0,1.02fr) minmax(0,1fr);gap:20px;align-items:center;
  background:#e2f1e9;border-left:4px solid var(--teal);border-radius:0 9px 9px 0;padding:14px 17px;margin-top:12px}
.check h3 {font-size:21px}
.check .buttons {margin-top:5px}
.check p,#verdict {font-size:14px;color:#314f46}
#tip {font-size:13px}
#answer label {color:var(--ink);font-size:14px}
#label {max-width:min(100%,189px);min-width:105px}
#pending {margin-top:6px}
#pending b {color:var(--ink)}
#verdict strong {display:block;font-size:17px;color:var(--ink)}
#verdict .bad {color:var(--rust)}
#filters {margin:14px 0 9px}
#filters b {margin-left:6px}
.columns {grid-template-columns:minmax(0,.86fr) minmax(0,1.14fr);align-items:start}
.paper {background:white;border:1px solid var(--line);border-radius:10px;padding:14px 16px;min-width:0}
#search {width:143px;margin-left:5px;padding:5px 7px;font-weight:500}
#prev,#next {font-size:19px;line-height:1;min-width:35px;padding:5px 8px}
#inspect {scroll-margin-top:10px}
#explain {font-size:14px;max-width:82ch}
table {width:100%;border-collapse:collapse;table-layout:fixed;margin-top:9px;font-size:14px;text-align:right}
th,td {padding:7px 4px;vertical-align:middle}
th {font-weight:550}
th:first-child {text-align:left;padding-left:0}
th:last-child,td:last-child {padding-right:0}
thead th {font-size:13px;color:var(--sub);font-weight:600}
tbody tr {border-top:1px solid var(--line)}
tbody small {display:block;font-weight:450;font-size:12px}
#cases th:first-child {width:26%}
#cases th:last-child {width:20%}
#cases button {padding:4px 6px;min-height:29px;text-decoration:underline;text-underline-offset:3px;
  border-color:transparent;font-size:14px;color:var(--teal);background:transparent;text-align:left}
#cases button[aria-pressed=true] {background:var(--ink);color:white;text-decoration:none}
#cases tr[data-focus] {background:#e8f3ed}
#cases .possible {color:var(--rust);font-weight:600}
#cases td,#cases th {padding-block:4px}
#pages {margin:10px 0}
#chart {overflow:auto;max-height:420px;margin-top:8px;scrollbar-gutter:stable}
#scores {margin:0}
#scores thead th {position:sticky;top:0;background:white;z-index:1}
#scores th:first-child {width:19%}
#scores .plot {width:32%;text-align:center;font-size:12px}
#scores .plot svg {display:block;width:100%}
#scores td {font-size:14px}
#scores .lead,#scores .tied {font-weight:650}
#scores .lead {color:var(--teal)}
#scores .tied {color:var(--rust)}
#scores .lead small,#scores .tied small {color:inherit}
#scores tbody th {font-weight:600}
#shortcuts {margin-top:10px}
footer {margin:21px 0;padding:12px 0;border-top:1px solid var(--line)}
@media(max-width:1060px) {
  .wrap {width:96%}
  .slot {flex-direction:column;gap:1px;padding:7px 9px}
  .columns {gap:9px}
  .check {padding:12px;gap:13px}
  .paper {padding:12px}
  #scores .plot {width:26%}
  #scores td,#cases th,#cases td {font-size:13px}
  #chart {scrollbar-gutter:auto}
}
@media(max-width:850px) {
  .wrap {width:94%;max-width:675px}
  .slots {grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
  .file-actions {grid-column:1/-1;flex-wrap:wrap}
  .columns,.instructions,.check {grid-template-columns:minmax(0,1fr)}
  .check {gap:9px}
  #scores .plot {width:32%}
  #inspect {grid-row:1}
  .info {gap:3px}
  .samples {align-items:start}
  #cases button {min-height:35px}
  #filters {gap:5px}
}
@media(max-width:520px) {
  a,.info,label,.hint,#range,.check p,#verdict {font-size:12px}
  .brand {font-size:15px;gap:5px}
  .brand svg {width:20px}
  .intro {margin-top:13px}
  .intro p,#rule,#explain {font-size:14px}
  button,select,input {font-size:13px;padding-inline:8px}
  .slot span {text-align:center;font-size:11px}
  .slot b {font-size:14px}
  .file-actions {gap:5px}
  .file-actions button {padding-inline:7px;font-size:12px}
  .check h3 {font-size:18px}
  #filters {display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
  #filters button {font-size:12px;text-align:left}
  .paper {padding:10px}
  #search {width:115px}
  #scores td,#scores th,#cases th,#cases td {font-size:12px}
  #scores .plot {width:24%;font-size:10px}
  #scores th:first-child {width:20%}
  #cases button {font-size:12px;padding-inline:4px}
  #scores td,#scores th,#cases th,#cases td {padding-inline:2px}
  tbody small {font-size:11px}
  .samples {grid-template-columns:minmax(0,1fr)}
  .line {gap:5px}
}
@media(max-width:360px) {
  .brand {font-size:14px}
  a {font-size:11px}
  #shortcuts button {font-size:12px}
  #scores .plot {width:18%}
}
@media(forced-colors:active) {
  button[aria-pressed=true] {outline:2px solid currentColor;outline-offset:-4px}
}
"""


_APP = r"""
const $=id=>document.getElementById(id);
const example=/*EXAMPLE*/;
const sides=['before','after'];
const uploads={before:null,after:null};
const PAGE=8;
let epoch=0, pair=null, sample=false, mode='strict', nomination=null, checked=null;
let group='all', shown=[], selected=null, page=0;
function el(tag,text='',cls='') {
  const node=document.createElement(tag);
  node.textContent=text;
  if(cls) node.className=cls;
  return node;
}
function pressed(button,active) {
  button.setAttribute('aria-pressed',String(active));
}
function rowTitle(text) {
  const th=el('th',text);
  th.scope='row';
  return th;
}
function signed(x) { return x>0?'+'+x:String(x); }
function error(message='') {
  $('error').textContent=message;
  $('error').hidden=!message;
}
function forgetDetails() {
  shown=[];
  selected=null;
  page=0;
  group='all';
  $('search').value='';
  $('explorer').hidden=true;
  $('cases').tBodies[0].replaceChildren();
  $('scores').tBodies[0].replaceChildren();
  for(const key of ['selected','explain','filters','range']) $(key).replaceChildren();
}
function forgetResults() {
  $('results').hidden=true;
  pair=null;
  checked=null;
  sample=false;
  nomination=null;
  forgetDetails();
  for(const key of ['panel','question','nominee','tip','reason','verdict','label','eligible','unresolved']) {
    $(key).replaceChildren();
  }
  $('check').disabled=true;
  error();
}
function ready() {return Boolean(uploads.before&&uploads.after);}
function showNames(show) {
  const button=$('names');
  button.textContent=show?'Hide file names':'Show file names';
  button.setAttribute('aria-expanded',String(show));
  $('filenames').hidden=!show;
  for(const side of sides) {
    const file=uploads[side];
    $(side+'-name').textContent=!show?'':!file?'No file selected':
      file.name.split(/[\\/]/).pop().replace(/[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]/g,'�');
  }
  $('same-name').hidden=!show||!ready()||$('before-name').textContent!==$('after-name').textContent;
}
function slots() {
  showNames(false);
  $('orientation').hidden=!uploads.before&&!uploads.after;
  for(const side of sides) {
    const file=uploads[side];
    $(side+'-slot').classList.toggle('ready',!!file);
    $(side+'-state').textContent=file?'Ready · '+file.size.toLocaleString('en-US')+' bytes':'Choose or drop one file';
  }
}
function clearAll() {
  epoch++;
  forgetResults();
  mode='strict';
  for(const side of sides) {
    $(side).value='';
    uploads[side]=null;
    $(side+'-slot').classList.remove('hover');
  }
  slots();
  $('compare').disabled=true;
  $('status').textContent='Choose both CSVs or load the four-case example.';
}
function stage(side,list) {
  epoch++;
  forgetResults();
  const files=Array.from(list);
  $(side).value='';
  uploads[side]=null;
  if(files.length!==1) error('Choose one CSV for this slot.');
  else if(!files[0].size || files[0].size>MAX_BYTES) error('Each file must be nonempty and no larger than 4 MiB.');
  else uploads[side]=files[0];
  slots();
  $('compare').disabled=!ready();
  $('status').textContent=ready()?'Confirm the file order, then compare.':
    !uploads.before&&!uploads.after?'Choose both files.':
    uploads.before?'Add the after file.':'Add the before file.';
}
async function read(file,side) {
  try {
    const bytes=await file.arrayBuffer();
    requireInput(bytes.byteLength===file.size && bytes.byteLength<=MAX_BYTES,'File size changed.');
    return new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(bytes);
  } catch {
    throw new InputError('Could not read the '+side+' CSV. Choose a readable file with ASCII fields.');
  }
}
async function compare() {
  if(!ready()) return;
  const request=++epoch;
  showNames(false);
  forgetResults();
  $('compare').disabled=true;
  $('status').textContent='Checking both files locally…';
  try {
    const text=await Promise.all(sides.map(k=>read(uploads[k],k)));
    if(request!==epoch) return;
    const aligned=align(...text);
    activate(aligned,false);
  } catch(e) {
    if(request!==epoch) return;
    forgetResults();
    $('status').textContent='Files not compared. Replace either file and try again.';
    error(e instanceof InputError?e.message:'Unable to compare these files. Check the supported CSV format.');
    $('compare').disabled=!ready();
  }
}
function activate(data,demo) {
  pair=data;
  sample=demo;
  $('status').textContent=demo?'Showing the four-case example. Choose your own files to replace it.':
    'Both files matched by ID and class. Selecting a file clears these results.';
  $('panel').textContent=(demo?'Example':'Your files')+' · '+pair.rows.length+' '+
    (pair.rows.length===1?'case':'cases')+' · '+pair.names.length+' classes';
  endpoint(mode);
  $('results').hidden=false;
}
function loadExample() {
  clearAll();
  activate(align(...example),true);
}
function pending(n) {
  $('unresolved').textContent=n;
  $('eligible').textContent='of '+nomination.eligible+' original candidates.';
}
function endpoint(value) {
  if(!pair) return;
  mode=value;
  checked=null;
  forgetDetails();
  for(const key of ['strict','winner']) pressed($(key),key===mode);
  $('rule').textContent=(mode==='strict'?
    'A hit needs a unique lead. A tie after an earlier lead can lose a hit.':
    'A hit follows the resolved winner. The before header breaks ties in both files.')+
    ' Switching rules restarts the check.';
  nomination=nominate(pair.rows,mode);
  const {chosen,eligible}=nomination;
  $('verdict').replaceChildren();
  $('answer').hidden=!chosen;
  $('label').replaceChildren(new Option('Choose a class',''));
  $('check').disabled=true;
  $('explore').hidden=sample;
  $('nominee').textContent=chosen?chosen.id:'';
  $('tip').hidden=!sample;
  $('tip').textContent=sample?'In the example, the independent label is blue for ID 1. For ID 01 it is red.':'';
  pending(eligible);
  if(!chosen) {
    $('question').textContent='No possible loss under this rule';
    $('reason').textContent='With the same correct class per case, none could have lost a hit. This does not establish accuracy.';
  } else {
    $('question').textContent='Check ID '+chosen.id+' first';
    $('reason').textContent='It has the largest original lead among possible losses. Equal gaps follow the original row order. Use a label from a separate source.';
    for(const name of pair.names) $('label').add(new Option(name,name));
  }
  if(!chosen || sample) reveal();
}
function answer(skip) {
  if(!pair || !nomination.chosen || $('answer').hidden || checked) return;
  const verdict=$('verdict');
  if(skip) {
    verdict.replaceChildren(el('strong','Label check skipped.'),'The rows below show predictions only.');
  } else {
    if(!pair.names.includes($('label').value)) return;
    checked=verify(pair,mode,$('label').value);
    const fact=x=>(x.hit?'hit':'miss')+' ('+signed(x.margin)+')';
    verdict.replaceChildren(el('strong',(checked.loss?'Lost hit confirmed':'No lost hit')+' on ID '+
      checked.id+'.',checked.loss?'bad':''),'For '+checked.label+', before → after is '+
      fact(checked.before)+' → '+fact(checked.after)+'. Parentheses show the class margin.');
    pending(checked.unresolved);
  }
  $('question').textContent='Suggested ID '+nomination.chosen.id;
  $('reason').textContent='The original lead over the runner-up was '+nomination.chosen.before.gap+'. A large lead does not guarantee a real loss.';
  $('answer').hidden=true;
  $('check').disabled=true;
  $('label').value='';
  reveal();
}
function eligibleLabel(r) {
  if(checked && r.id===checked.id) return checked.loss?'Loss':'No loss';
  return r[mode]?'Possible':'No';
}
function reveal() {
  $('explorer').hidden=false;
  $('filters').replaceChildren();
  const choices=[
    ['all','All',()=>true],
    ['possible','Possible losses',r=>r[mode]],
    ['changed','Changed winners',r=>r.changed],
    ['ties','Top ties',r=>r.tied]
  ];
  for(const [key,label,predicate] of choices) {
    const n=pair.rows.filter(predicate).length;
    const b=el('button',label);
    b.dataset.filter=key;
    b.append(' ',el('b',n));
    if(key==='possible' && checked) b.append(' initially · 1 resolved');
    b.disabled=!n;
    b.onclick=()=>{ $('search').value=''; filter(key,selected); };
    $('filters').append(b);
  }
  $('return').hidden=!nomination.chosen;
  $('tie-demo').hidden=!sample;
  $('search').value='';
  filter('all',nomination.chosen);
}
function matches(row) {
  if(group==='possible') return row[mode];
  if(group==='ties') return row.tied;
  if(group==='changed') return row.changed;
  return true;
}
function filter(key,preferred) {
  group=key;
  const q=$('search').value.toLowerCase();
  shown=pair.rows.filter(r=>matches(r)&&r.id.toLowerCase().includes(q));
  for(const b of $('filters').children) pressed(b,b.dataset.filter===group);
  if(shown.length) select(shown.includes(preferred)?preferred:shown[0]);
  else {
    selected=null;
    page=0;
    $('inspect').hidden=true;
    $('scores').tBodies[0].replaceChildren();
    $('selected').textContent='';
    $('explain').textContent='';
    cases();
  }
}
function select(row) {
  selected=row;
  page=Math.floor(shown.indexOf(row)/PAGE);
  $('inspect').hidden=false;
  $('prev').disabled=$('next').disabled=shown.length<2;
  cases();
  chart();
}
function cases() {
  const first=page*PAGE, last=Math.min(first+PAGE,shown.length);
  const body=$('cases').tBodies[0];
  body.replaceChildren();
  $('case-list').hidden=!shown.length;
  $('range').textContent=shown.length?'Showing '+(first+1)+'–'+last+' of '+shown.length+'. Select an ID.':
    'No matching ID. Clear the search or choose another filter.';
  for(const row of shown.slice(first,last)) {
    const tr=body.insertRow(), th=rowTitle(''), button=el('button',row.id);
    button.dataset.id=row.id;
    button.onclick=()=>{select(row);$('inspect').focus();};
    pressed(button,row===selected);
    tr.toggleAttribute('data-focus',selected===row);
    th.append(button);
    tr.append(th);
    for(const side of [row.before,row.after]) {
      const cell=tr.insertCell();
      cell.textContent=pair.names[side.winner];
      if(side.tie) cell.append(el('small','Top tie'));
    }
    const outcome=tr.insertCell();
    outcome.textContent=eligibleLabel(row);
    if(row[mode] && outcome.textContent!=='No loss') outcome.className='possible';
  }
  $('pages').hidden=shown.length<=PAGE;
  $('earlier').disabled=!page;
  $('later').disabled=last===shown.length;
}
function chart() {
  const {before:a,after:b,id}=selected;
  $('selected').textContent='ID '+id;
  const old=pair.names[a.winner], now=pair.names[b.winner];
  const top=(name,x)=>name+(x.tie?' (top tie)':'');
  const rule=eligibleLabel(selected);
  let detail=rule==='Loss'?'The supplied class confirms a loss.':
    rule==='No loss'?'The supplied class confirms no loss here.':
    selected[mode]?'A hit could have been lost.':'A hit could not have been lost under this rule.';
  if(mode==='strict' && a.tie) detail='A top tie before the change cannot earn a strict hit.';
  if(mode==='strict' && !a.tie && b.tie && a.winner===b.winner && rule==='Possible') {
    detail='The winner stayed the same, but its unique lead disappeared.';
  }
  if(mode==='winner' && (a.tie||b.tie)) detail+=' Original column order resolves the tie.';
  $('explain').textContent=top(old,a)+' → '+top(now,b)+'. '+detail;
  const low=Math.min(...a.scores,...b.scores), high=Math.max(...a.scores,...b.scores);
  // The joint span can overflow even when all within-file margins are finite.
  const scale=Number.isFinite(high-low)?1:Math.max(Math.abs(high),Math.abs(low));
  const x=v=>high===low?108:10+196*((v/scale-low/scale)/(high/scale-low/scale));
  const body=$('scores').tBodies[0];
  body.replaceChildren();
  function cell(tr,s,i) {
    const td=tr.insertCell();
    const first=s.top===s.scores[i];
    td.textContent=String(s.scores[i]);
    if(first) td.className=s.tie?'tied':'lead';
    td.append(el('small',(first?(s.tie?'Tie · ':'Lead · '):'')+signed(s.margins[i])));
  }
  pair.names.forEach((name,i)=>{
    const tr=body.insertRow();
    tr.append(rowTitle(name));
    cell(tr,a,i);
    const td=tr.insertCell(), svg=$('track').content.firstElementChild.cloneNode(true);
    td.className='plot';
    const start=x(a.scores[i]), end=x(b.scores[i]);
    svg.children[1].setAttribute('x1',start);
    svg.children[1].setAttribute('x2',end);
    svg.children[2].setAttribute('cx',start);
    svg.children[3].setAttribute('transform','translate('+end+' 0)');
    td.append(svg);
    cell(tr,b,i);
  });
  $('chart').scrollTop=0;
}
for(const [i,side] of sides.entries()) {
  const slot=$(side+'-slot');
  $(side+'-csv').textContent=example[i];
  $(side).onchange=()=>stage(side,$(side).files);
  slot.ondragover=e=>{e.preventDefault();slot.classList.add('hover');};
  slot.ondragleave=()=>slot.classList.remove('hover');
  slot.ondrop=e=>{
    e.preventDefault();
    slot.classList.remove('hover');
    stage(side,e.dataTransfer.files);
  };
}
for(const name of ['dragover','drop']) document.addEventListener(name,e=>e.preventDefault());
$('names').onclick=()=>showNames($('filenames').hidden);
$('compare').onclick=compare;
$('clear').onclick=clearAll;
$('example').onclick=loadExample;
for(const key of ['strict','winner']) $(key).onclick=()=>{if(mode!==key) endpoint(key);};
$('label').onchange=()=>{ $('check').disabled=!$('label').value; };
$('check').onclick=()=>answer(false);
$('explore').onclick=()=>answer(true);
$('search').oninput=()=>{if(pair&&!$('explorer').hidden) filter(group,selected);};
for(const [id,step] of [['prev',-1],['next',1]]) {
  $(id).onclick=()=>select(shown[(shown.indexOf(selected)+step+shown.length)%shown.length]);
}
for(const [id,step] of [['earlier',-1],['later',1]]) {
  $(id).onclick=()=>{
    select(shown[(page+step)*PAGE]);
    $('case-title').scrollIntoView({block:'nearest'});
  };
}
function jump(row) {
  $('search').value='';
  filter('all',row);
  $('inspect').focus();
}
$('return').onclick=()=>jump(nomination.chosen);
$('tie-demo').onclick=()=>jump(pair.rows.find(r=>r.id==='01'));
window.addEventListener('pagehide',clearAll);
window.addEventListener('pageshow',e=>{if(e.persisted) clearAll();});
loadExample();
"""
