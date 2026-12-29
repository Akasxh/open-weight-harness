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
<title>Inspect scores · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap line">
  <a class="brand" href="Start.html">Open Weight Harness</a>
  <nav aria-label="Tools">
    <a href="Compare-edits.html">Compare edits</a>
    <span aria-current="page">Inspect scores</span>
  </nav>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to compare local CSV files offline.</noscript>
  <div class="intro line">
    <div>
      <p id="panel"></p>
      <h1 id="headline" aria-live="polite">Inspect scores</h1>
    </div>
    <div class="buttons">
      <button id="change" aria-expanded="true" aria-controls="upload" hidden>Change files</button>
      <button id="clear">Clear</button>
    </div>
  </div>
  <section class="upload" id="upload" aria-label="Local CSV input">
    <p>Use the same IDs and classes in both files. Higher scores win.</p>
    <div class="slots">
      <label class="slot" id="before-slot">
        <input id="before" aria-label="Before CSV" type="file" accept=".csv,text/csv,text/plain" autocomplete="off">
        <b>Before CSV</b><span id="before-state">Choose or drop one file</span>
      </label>
      <label class="slot" id="after-slot">
        <input id="after" aria-label="After CSV" type="file" accept=".csv,text/csv,text/plain" autocomplete="off">
        <b>After CSV</b><span id="after-state">Choose or drop one file</span>
      </label>
      <div class="file-actions">
        <button id="compare" class="primary" disabled>Compare files</button>
        <button id="example">Load example</button>
      </div>
    </div>
    <div id="orientation" hidden>
      <div class="line">
        <p>Before sets the baseline and the order for breaking ties.</p>
        <button id="names" aria-expanded="false" aria-controls="filenames">Show file names</button>
      </div>
      <div id="filenames" hidden>
        <p>Before · <bdi id="before-name"></bdi></p>
        <p>After · <bdi id="after-name"></bdi></p>
        <p id="same-name" hidden>The file names match. Check the order.</p>
      </div>
    </div>
    <div class="line info">
      <p id="status" role="status" aria-atomic="true"></p>
      <span>Files stay in your browser.</span>
    </div>
    <p id="error" role="alert" hidden></p>
    <details id="format">
      <summary>CSV format, limits and sample files</summary>
      <div class="instructions">
        <div>
          <p>Use exact text IDs, one row per ID and one score per class.
            Rows and classes may appear in a different order. <code>01</code> and <code>1</code> are distinct.
            Use comparable score units across rows and supply pseudonymous IDs.</p>
          <p>Start the header with lowercase <code>id</code>.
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
      <p id="rule"></p>
      <div class="buttons" role="group" aria-label="Scoring rule">
        <button id="strict" aria-pressed="true">Strict lead</button>
        <button id="winner" aria-pressed="false">Resolved winner</button>
      </div>
    </div>
    <section class="check" aria-label="Optional independent check">
      <div>
        <h2 id="question"></h2>
        <p id="reason"></p>
        <p id="tip" hidden></p>
      </div>
      <div>
        <div id="answer">
          <label for="label">Independent label for ID <b id="nominee"></b></label>
          <div class="buttons">
            <select id="label" autocomplete="off"></select>
            <button id="check" class="primary" disabled>Check label</button>
            <button id="explore">Skip label check</button>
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
            <table id="cases" aria-label="Top scores in original row order">
              <thead><tr><th scope="col">ID</th><th scope="col">Before</th><th scope="col">After</th><th scope="col">Loss</th></tr></thead>
              <tbody></tbody>
            </table>
            <div class="buttons" id="pages">
              <button id="earlier">Previous page</button><button id="later">Next page</button>
            </div>
          </div>
          <p class="hint">The “Changed winners” filter breaks ties in Before column order. “Possible” means a label could confirm a loss.</p>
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
          <div class="chart-controls line">
            <div class="buttons" role="group" aria-label="Plot values">
              <button id="raw" aria-pressed="true">Scores</button>
              <button id="margins" aria-pressed="false">Margins</button>
            </div>
            <span id="axis-note"></span>
          </div>
          <div id="chart" role="region" aria-label="Class scores and margins" tabindex="0">
            <table id="scores" aria-label="Scores with signed margins below">
              <thead><tr><th scope="col">Class</th><th scope="col" class="old">○ Before</th>
                <th scope="col" class="plot"><div class="axis"><span id="low"></span><span id="high"></span></div></th>
                <th scope="col" class="new">◆ After</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
          <p class="hint" id="key"></p>
          <div class="buttons" id="shortcuts">
            <button id="return">Show suggested ID</button>
            <button id="tie-demo">Inspect example 01</button>
          </div>
        </section>
      </div>
    </div>
  </section>
  <footer>
    <p>A label verifies one case. Other losses may remain. Scores alone cannot prove data removal.</p>
    <p>Keep scores and labels private. Select Clear when finished.</p>
  </footer>
</main>
<template id="track">
  <svg width="100%" height="42" aria-hidden="true">
    <g stroke="#dedede">
      <line x1="0" x2="100%" y1="21" y2="21"/>
      <line x1="0" x2="0" y1="16" y2="26"/>
      <line x1="25%" x2="25%" y1="18" y2="24"/>
      <line x1="50%" x2="50%" y1="16" y2="26"/>
      <line x1="75%" x2="75%" y1="18" y2="24"/>
      <line x1="100%" x2="100%" y1="16" y2="26"/>
    </g>
    <line class="zero" y1="0" y2="42" stroke="#616161" stroke-dasharray="2 3"/>
    <line class="shift" y1="21" y2="21" stroke="currentColor" stroke-width="2"/>
    <circle cy="21" r="6.5" stroke="currentColor" stroke-width="2" fill="white"/>
    <svg class="end" width="1" height="42" overflow="visible">
      <path d="M0 13 L8 21 L0 29 L-8 21Z" fill="currentColor" stroke="white"/>
    </svg>
  </svg>
</template>
<script>/*JS*/</script>
</body>
</html>
"""


# Both desk pages use the same class order, score precision and disclosure for large ties.
_TOP_CSS = """
.leaders details {margin:4px 0 0}
.leaders summary {font-size:inherit;text-decoration:underline;text-underline-offset:3px;padding:3px 2px}
.leaders summary:focus-visible {outline-offset:0}
.leaders .pair {display:inline-block;max-width:100%;vertical-align:top}
.leaders [role=region] {max-height:12em;overflow:auto;white-space:pre-line;text-align:left;
  padding:4px;margin-block:3px;border-block:1px solid var(--muted)}
.leaders [role=region]:focus-visible {outline-offset:-2px}
"""

_CSS = _TOP_CSS + """
:root {
  color-scheme:light;--ink:#0a0a0a;--text:#2a2a2a;--muted:#616161;--rule:#dedede;--wash:#f5f5f5;
  font:15px/1.5 Geist,Inter,-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;
  font-variant-numeric:tabular-nums;color:var(--text);background:#fff;overflow-wrap:anywhere
}
* {box-sizing:border-box}
[hidden] {display:none!important}
body,h1,h2,p {margin:0}
.wrap {width:min(1240px,100% - 48px);margin:auto}
.line,.buttons,nav,.file-actions,.slot,#filters {display:flex;align-items:center;gap:8px}
.line,.buttons,#filters,.file-actions {flex-wrap:wrap}
.line {justify-content:space-between}
.line>*,.buttons>*,.slots>*,.check>*,.columns>* {min-width:0;max-width:100%}
header {border-bottom:1px solid var(--rule)}
header .line {min-height:64px}
header a {text-decoration:none;color:inherit}
.brand {font-size:19px;font-weight:550;color:var(--ink);letter-spacing:-.03em}
nav {gap:24px;font-size:14px;color:var(--muted)}
nav span {color:var(--ink);font-weight:550}
a:hover,summary:hover {color:var(--ink);text-decoration:underline;text-underline-offset:4px}
h1,h2 {font-weight:500;color:var(--ink);letter-spacing:-.025em;line-height:1.16}
h1 {font-size:clamp(32px,4vw,50px);letter-spacing:-.024em}
h2 {font-size:22px}
strong,b {font-weight:600}
p {color:var(--muted)}
label,.hint,.info,#range,#panel,#tip,#pending,#axis-note,footer,small {font-size:13px;color:var(--muted)}
.intro {margin:30px 0 22px;gap:16px}
#panel:not(:empty) {margin-bottom:5px}
button,select,input {
  background:#fff;border:1px solid var(--rule);border-radius:10px;color:var(--text);font:inherit;
  font-size:14px;font-weight:500;line-height:1.25;min-height:38px;padding:8px 13px;max-width:100%
}
button {border-radius:99px}
button,select,summary,.slot {cursor:pointer;touch-action:manipulation}
button:enabled:hover,select:hover,input:hover {background:var(--wash);border-color:#999}
button:disabled {background:var(--wash);color:var(--muted);cursor:default}
.primary:enabled,button[aria-pressed=true] {background:var(--ink);color:#fff;border-color:var(--ink)}
.primary:enabled:hover,button[aria-pressed=true]:hover {background:var(--text);border-color:var(--text)}
:focus-visible,.slot:focus-within {outline:2px solid var(--ink);outline-offset:3px}
.slots,.columns,.check,.instructions,.samples {display:grid;gap:16px}
.upload,.paper,.check {border:1px solid var(--rule);border-radius:16px;padding:20px}
.upload {margin-bottom:24px}
.slots {grid-template-columns:repeat(2,minmax(0,1fr)) auto;margin-block:16px}
.slot {position:relative;flex-direction:column;gap:2px;justify-content:center;
  border:1px dashed #999;border-radius:12px;padding:16px;text-align:center}
.slot b {color:var(--ink);font-size:15px}
.slot input {position:absolute;inset:0;width:100%;height:100%;cursor:pointer;opacity:0}
.slot input::file-selector-button {cursor:pointer}
.slot:hover,.slot.hover,.slot.ready {border-color:var(--ink);background:var(--wash)}
.slot.ready {border-style:solid}
#orientation {font-size:13px;margin:12px 0}
#names {font-size:13px;min-height:34px}
#filenames,#error {padding:10px 14px;margin-top:8px;border-left:3px solid var(--ink);background:var(--wash)}
#filenames bdi,#same-name,#error {font-weight:550;color:var(--ink)}
.info p {color:var(--text)}
details {margin-top:12px}
summary {font-weight:500;font-size:14px}
.instructions {grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);margin-top:12px;font-size:14px}
.instructions p+p {margin-top:10px}
.samples {grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
pre {white-space:pre-wrap;font-size:12px;padding:10px;background:var(--wash);border-radius:8px;user-select:all}
.mode {margin-bottom:14px;flex-direction:row-reverse}
.mode .buttons,.chart-controls .buttons {gap:3px;padding:3px;border-radius:99px;background:var(--wash)}
.mode button,.chart-controls button {font-size:13px;min-height:32px;padding:6px 12px}
.mode button[aria-pressed=false],.chart-controls button[aria-pressed=false] {background:transparent;border-color:transparent}
.mode button[aria-pressed=false]:hover,.chart-controls button[aria-pressed=false]:hover {background:white}
#rule {font-size:14px;flex:1 1 360px;text-align:right}
.check {grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-items:center;gap:36px;background:var(--wash);border:0}
.check p {font-size:14px;margin-top:5px}
.check .buttons {margin-top:6px}
#answer label,#verdict {font-size:14px;color:var(--text)}
#label {width:min(100%,192px)}
#pending b {color:var(--ink)}
#verdict strong {display:block;font-size:19px;font-weight:550;letter-spacing:-.02em;color:var(--ink)}
#verdict .bad {border-left:3px solid var(--ink);padding-left:9px}
#filters {margin:24px 0 14px}
#filters b {margin-left:5px}
.columns {grid-template-columns:minmax(0,.8fr) minmax(0,1.2fr);align-items:start}
#search {width:140px;min-height:34px;margin-left:5px;padding:5px 9px;font-weight:400}
#prev,#next {font-size:18px;min-width:34px;min-height:34px;line-height:1;padding:6px}
#inspect {scroll-margin-top:12px}
#range,#explain {margin-top:6px}
#explain {font-size:14px}
table {width:100%;border-collapse:collapse;table-layout:fixed;margin-top:12px;font-size:14px;text-align:right}
th,td {padding:8px 5px;vertical-align:middle}
th {font-weight:500}
th:first-child {text-align:left;padding-left:0}
th:last-child,td:last-child {padding-right:0}
thead th {font-size:13px;color:var(--muted)}
tbody tr {border-top:1px solid var(--rule)}
tbody small {display:block;font-weight:400;font-size:12px}
#cases th:first-child {width:22%}
#cases th:last-child {width:24%;padding-right:8px}
#cases td:last-child {padding-right:8px}
#cases button {padding:4px 8px;min-width:32px;min-height:32px;margin-left:4px;border-color:transparent;
  text-decoration:underline;text-underline-offset:3px}
#cases button[aria-pressed=true] {text-decoration:none}
#cases tr[data-focus] {background:var(--wash)}
#cases button[aria-pressed=false] {background:transparent}
#cases button[aria-pressed=false]:hover {border-color:var(--ink)}
#cases .possible {font-weight:550;color:var(--ink)}
#pages {margin-top:12px}
.chart-controls {margin:16px 0 8px}
#chart {overflow:auto;max-height:420px}
#scores {margin:0;color:var(--ink)}
#scores thead th {position:sticky;top:0;background:white;z-index:1}
#scores th:first-child {width:17%}
#scores .new,#scores td:last-child {text-align:left}
#scores .plot {width:45%;padding-inline:19px}
.axis {display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:12px;text-align:left}
.axis span:last-child {text-align:right}
.axis .single {flex:1;text-align:center}
#scores .plot svg {display:block;overflow:visible}
#scores td {font-size:16px}
#scores .lead,#scores .tied {font-weight:600}
#scores .lead small,#scores .tied small {color:var(--text)}
#scores .tied small {text-decoration:underline dotted;text-underline-offset:3px}
#shortcuts,.hint {margin-top:14px}
#shortcuts button {min-height:34px;font-size:13px}
footer {margin:28px 0;padding:18px 0;border-top:1px solid var(--rule)}
footer p+p {margin-top:5px}
@media(max-width:1040px) {
  .paper,.check,.upload {padding:16px}
  .check {gap:20px}
  .slots {grid-template-columns:repeat(2,minmax(0,1fr))}
  .file-actions {grid-column:1/-1}
  #scores .plot {width:39%}
  #cases th,#cases td {font-size:13px}
}
@media(max-width:880px) {
  .columns,.instructions {grid-template-columns:minmax(0,1fr)}
  #inspect {grid-row:1}
  #scores .plot {width:44%}
  #label {width:min(100%,172px)}
  #rule {font-size:13px}
}
@media(max-width:670px) {
  .brand {font-size:17px}
  .wrap {width:calc(100% - 32px)}
  .intro {margin:22px 0 16px;gap:12px}
  .check {grid-template-columns:minmax(0,1fr);gap:14px}
  .mode {flex-direction:column-reverse;align-items:start;gap:8px}
  #rule {flex:auto;text-align:left}
  .slots {gap:8px}
  .slot {padding:12px 6px}
  .slot b {font-size:14px}
  button,select,input {font-size:13px;padding-inline:10px}
  #filters {gap:6px;margin:16px 0 12px}
  #scores .plot {width:36%;padding-inline:13px}
  #scores td,#scores th,#cases th,#cases td {padding-inline:2px}
  #scores td {font-size:14px}
  #scores th {font-size:12px}
  #scores th:first-child {width:19%}
  #cases button {margin-left:1px}
  #search {width:112px}
  tbody small {font-size:11px}
  #shortcuts button {font-size:12px}
  .samples {grid-template-columns:minmax(0,1fr)}
  /* Let long identifiers use a full line without hiding a distinguishing suffix. */
  #cases.long tr,#scores.long tr {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));align-items:center}
  #cases.long tr>:first-child,#scores.long tr>:first-child {grid-column:1/-1;width:auto;padding-block:5px}
  #cases.long th:last-child,#scores.long .plot {width:auto}
  #cases.long button {border-radius:12px;text-align:left}
  #scores.long thead {position:sticky;top:0;z-index:1;background:white}
  #scores.long thead th {position:static}
  .axis {flex-wrap:wrap;gap:2px}
  .axis span:last-child {margin-left:auto}
  .axis span:empty {display:none}
}
@media(max-width:490px) {
  header .line {padding:14px 0;gap:7px}
  nav {flex-basis:100%;gap:18px;font-size:13px}
  .paper,.check,.upload {padding:14px}
  #filters {display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
  #filters button {font-size:12px;padding-inline:5px}
  #filters b {margin-left:1px}
  #label {width:min(100%,150px)}
  #scores .plot {width:33%}
  #axis-note,.hint {font-size:12px}
}
@media(max-width:365px) {
  .wrap {width:calc(100% - 24px)}
  .paper,.check,.upload {padding:12px}
  #scores .plot {width:30%}
  #scores th {font-size:11px}
  #cases th,#cases td {font-size:12px}
  #shortcuts button {padding-inline:7px}
}
@media(forced-colors:active) {
  button[aria-pressed=true] {outline:2px solid currentColor;outline-offset:-4px}
  #scores .plot circle {fill:Canvas}
  #scores .plot path {stroke:Canvas}
}
"""


_TOP_SCORES = r"""
function leaders(names,side,resolve) {
  const high=side.scores[side.winner];
  const scores=names.filter((_,i)=>side.scores[i]===high).map(name=>name+' '+high);
  return {prefix:side.tie?'Tie · ':'',shown:scores.slice(0,3),more:scores.slice(3),
    resolved:resolve&&side.tie?names[side.winner]:''};
}
function topText(names,side,resolve) {
  const {prefix,shown,more,resolved}=leaders(names,side,resolve);
  return prefix+shown.join(', ')+(more.length?' (+'+more.length+' more)':'')+
    (resolved?' (resolved to '+resolved+')':'');
}
function topCell(names,side,resolve=false) {
  const {prefix,shown,more,resolved}=leaders(names,side,resolve);
  const cell=el('div','','leaders'), preview=el('div',prefix);
  function scrollable(node,label) {
    node.tabIndex=0;
    node.setAttribute('role','region');
    node.setAttribute('aria-label',label);
  }
  shown.forEach((text,i)=>{
    if(i) preview.append(', ');
    preview.append(el('span',text,'pair'));
  });
  if(resolved) preview.append(el('small','Resolved to '+resolved));
  if(preview.textContent.length>80) {
    const count=shown.length+more.length;
    const label=side.tie?'Tie · '+count+' classes at ':'Top score · ';
    cell.append(el('div',label+side.scores[side.winner]));
    scrollable(preview,'Top classes and scores');
  }
  cell.append(preview);
  if(more.length) {
    const details=el('details'), list=el('div',more.join('\n'));
    scrollable(list,'Additional tied classes and scores');
    details.append(el('summary',more.length+' more'),list);
    cell.append(details);
  }
  return cell;
}
"""

_APP = _TOP_SCORES + r"""
const $=id=>document.getElementById(id);
const example=/*EXAMPLE*/;
const sides=['before','after'];
const uploads={before:null,after:null};
const PAGE=8;
let epoch=0, pair=null, sample=false, mode='strict', nomination=null, checked=null;
let group='all', shown=[], selected=null, page=0, margins=false;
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
  $('cases').classList.remove('long');
  $('scores').classList.remove('long');
  $('low').classList.remove('single');
  $('cases').tBodies[0].replaceChildren();
  $('scores').tBodies[0].replaceChildren();
  for(const key of ['selected','explain','filters','range','low','high','key','axis-note']) $(key).replaceChildren();
}
function setup(open) {
  if(!open) showNames(false);
  $('upload').hidden=!open;
  $('change').hidden=!pair;
  $('change').textContent=open?'Hide files':'Change files';
  $('change').setAttribute('aria-expanded',String(open));
}
function forgetResults() {
  $('results').hidden=true;
  pair=null;
  margins=false;
  setup(true);
  $('headline').textContent='Inspect scores';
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
  $('example').hidden=!!(uploads.before||uploads.after);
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
  $('status').textContent='Labels are optional.';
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
  $('status').textContent=ready()?'Check the file order before comparing.':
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
    $('status').textContent='Check the files and try again.';
    error(e instanceof InputError?e.message:'Unable to compare these files. Check the supported CSV format.');
    $('compare').disabled=!ready();
  }
}
function activate(data,demo) {
  pair=data;
  sample=demo;
  $('status').textContent=demo?'Selecting a file clears the example.':
    'All IDs and classes matched. Selecting a file clears the results.';
  $('panel').textContent=(demo?'Synthetic example':'Your files')+' · '+pair.rows.length+' '+
    (pair.rows.length===1?'case':'cases')+' · '+pair.names.length+' classes';
  endpoint(mode);
  $('results').hidden=false;
  const returnFocus=$('upload').contains(document.activeElement);
  setup(false);
  if(returnFocus) $('change').focus();
}
function loadExample() {
  if(uploads.before||uploads.after) return;
  clearAll();
  activate(align(...example),true);
}
function pending(n) {
  $('headline').textContent=checked?
    (n===0?(checked.loss?'One confirmed loss':'No loss on this check'):n+' unresolved '+(n===1?'case':'cases')):
    (n===0?'No possible losses':n+' possible '+(n===1?'loss':'losses'));
  $('unresolved').textContent=n;
  $('eligible').textContent='of '+nomination.eligible+(nomination.eligible===1?' original candidate.':' original candidates.');
}
function endpoint(value) {
  if(!pair) return;
  mode=value;
  checked=null;
  forgetDetails();
  for(const key of ['strict','winner']) pressed($(key),key===mode);
  $('rule').textContent=(mode==='strict'?
    'A strict hit needs a unique lead.':
    'The before header breaks ties in both files.')+
    ' Changing the rule resets the check.';
  nomination=nominate(pair.rows,mode);
  const {chosen,eligible}=nomination;
  $('verdict').replaceChildren();
  $('answer').hidden=!chosen;
  $('label').replaceChildren(new Option('Choose a class',''));
  $('check').disabled=true;
  $('explore').hidden=sample;
  $('nominee').textContent=chosen?chosen.id:'';
  $('tip').hidden=!sample;
  $('tip').textContent=sample?'Example labels are blue for ID 1 and red for ID 01.':'';
  pending(eligible);
  if(!chosen) {
    $('question').textContent='No label check needed';
    $('reason').textContent='With unchanged labels, no hit could have been lost. Overall accuracy remains unknown.';
  } else {
    $('question').textContent='Check ID '+chosen.id;
    $('reason').textContent='Largest original lead among possible losses. Ties follow row order. Use an independent label.';
    for(const name of pair.names) $('label').add(new Option(name,name));
  }
  if(!chosen || sample) reveal();
}
function answer(skip) {
  if(!pair || !nomination.chosen || $('answer').hidden || checked) return;
  const verdict=$('verdict');
  if(skip) {
    verdict.replaceChildren(el('strong','Label check skipped.'),'Only predictions are shown.');
  } else {
    if(!pair.names.includes($('label').value)) return;
    checked=verify(pair,mode,$('label').value);
    const fact=x=>(x.hit?'hit':'miss')+' ('+signed(x.margin)+')';
    verdict.replaceChildren(el('strong',(checked.loss?'Lost hit confirmed':'No lost hit')+' on ID '+
      checked.id+'.',checked.loss?'bad':''),checked.label+' · '+
      fact(checked.before)+' → '+fact(checked.after)+'. Margins in parentheses.');
    if(nomination.chosen.tied) verdict.append(el('div',scoreChange(nomination.chosen)));
    pending(checked.unresolved);
  }
  $('question').textContent='Suggested ID '+nomination.chosen.id;
  $('reason').textContent='The original gap between the top two scores was '+nomination.chosen.before.gap+'.';
  $('answer').hidden=true;
  $('check').disabled=true;
  $('label').value='';
  reveal();
}
function scoreChange(row) {
  const top=side=>topText(pair.names,side,mode==='winner');
  return 'Before · '+top(row.before)+' → After · '+top(row.after);
}
function eligibleLabel(r) {
  if(checked && r.id===checked.id) return checked.loss?'Loss':'No loss';
  return r[mode]?'Possible':'No';
}
function reveal() {
  $('explorer').hidden=false;
  const longNames=pair.names.some(name=>name.length>8);
  $('cases').classList.toggle('long',longNames||pair.rows.some(row=>row.id.length>8));
  $('scores').classList.toggle('long',longNames);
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
    $('low').textContent=$('high').textContent='';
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
      tr.insertCell().append(topCell(pair.names,side,mode==='winner'));
    }
    const outcome=tr.insertCell();
    outcome.textContent=eligibleLabel(row);
    if(row[mode] && outcome.textContent!=='No loss') outcome.className='possible';
  }
  $('pages').hidden=shown.length<=PAGE;
  $('earlier').disabled=!page;
  $('later').disabled=last===shown.length;
}
// Raw scores share one scale per case. Signed margins share a symmetric scale.
function domain(a,b,margins) {
  let low=Math.min(...a,...b), high=Math.max(...a,...b);
  if(margins) {
    high=Math.max(Math.abs(low),Math.abs(high));
    low=-high;
  }
  // The joint span can overflow even when all within-file margins are finite.
  const scale=Number.isFinite(high-low)?1:Math.max(Math.abs(high),Math.abs(low));
  const position=v=>(high===low?50:100*((v/scale-low/scale)/(high/scale-low/scale)))+'%';
  return {low,high,position};
}
function chart() {
  const {before:a,after:b,id}=selected;
  $('selected').textContent='ID '+id;
  const rule=eligibleLabel(selected);
  let detail=rule==='Loss'?'The supplied label confirms a loss.':
    rule==='No loss'?'The supplied label rules out a loss here.':
    selected[mode]?'Possible loss.':'No possible loss under this rule.';
  if(mode==='strict' && a.tie) detail='The original tie earned no strict hit.';
  else if(mode==='strict' && b.tie) detail+=' A top tie earns no strict hit.';
  $('explain').textContent=scoreChange(selected)+'. '+detail;
  const key=margins?'margins':'scores';
  const {low,high,position}=domain(a[key],b[key],margins);
  pressed($('raw'),!margins);
  pressed($('margins'),margins);
  $('scores').setAttribute('aria-label',margins?'Signed margins with scores below':'Scores with signed margins below');
  const format=margins?signed:String;
  $('low').textContent=format(low);
  $('low').classList.toggle('single',high===low);
  $('high').textContent=high===low?'':format(high);
  $('axis-note').textContent=high===low?'All values equal':margins?'Zero at center':'Shared score scale';
  $('key').textContent=(margins?'Raw scores appear below each margin. ':'Signed margins appear below each score. ')+
    'Margin is the class score minus the highest other score. Positive means a unique lead. Zero means a tie for first.';
  const body=$('scores').tBodies[0];
  body.replaceChildren();
  function cell(tr,s,i) {
    const td=tr.insertCell();
    const first=s.top===s.scores[i];
    td.textContent=format(s[key][i]);
    if(first) td.className=s.tie?'tied':'lead';
    td.append(el('small',(first?(s.tie?'Tie · ':'Lead · '):'')+
      (margins?String(s.scores[i]):signed(s.margins[i]))));
  }
  pair.names.forEach((name,i)=>{
    const tr=body.insertRow();
    tr.append(rowTitle(name));
    cell(tr,a,i);
    const td=tr.insertCell(), svg=$('track').content.firstElementChild.cloneNode(true);
    td.className='plot';
    const start=position(a[key][i]), end=position(b[key][i]);
    const zero=svg.querySelector('.zero'), shift=svg.querySelector('.shift');
    if(margins && low!==high) {
      zero.setAttribute('x1','50%');
      zero.setAttribute('x2','50%');
    } else zero.remove();
    shift.setAttribute('x1',start);
    shift.setAttribute('x2',end);
    svg.querySelector('circle').setAttribute('cx',start);
    svg.querySelector('.end').setAttribute('x',end);
    if(a[key][i]===b[key][i]) svg.querySelector('path').setAttribute('d','M0 16 L5 21 L0 26 L-5 21Z');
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
$('change').onclick=()=>setup($('upload').hidden);
for(const key of ['raw','margins']) $(key).onclick=()=>{
  if(!selected) return;
  margins=key==='margins';
  chart();
};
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
clearAll();
"""
