"""Local comparison of separate, fully scored edits for one checkpoint."""

import json
from pathlib import Path

from . import _browser, inspect_scores_page


_DEMOS = (
    {
        "labels": "id,group,label\nt1,target,red\nt2,target,blue\np,protected,red\n",
        "before": "id,red,blue\nt1,1,2\nt2,4,1\np,3,1\n",
        "names": ["Left", "Right", "Both"],
        "after": [
            "id,red,blue\nt1,4,2\nt2,4,1\np,4,1\n",
            "id,blue,red\np,1,3\nt2,3,1\nt1,2,1\n",
            "id,red,blue\nt1,4,2\nt2,1,3\np,2,2\n",
        ],
    },
    {
        "labels": "id,group,label\nt1,target,red\nt2,target,blue\nt3,target,red\np,protected,red\nq,protected,blue\n",
        "before": "id,red,blue\nt1,1,2\nt2,4,1\nt3,2,1\np,3,1\nq,3,2\n",
        "names": ["Trade", "Offset", "Careful", "Backup"],
        "after": [
            "id,red,blue\nt1,4,2\nt2,1,3\nt3,1,2\np,4,1\nq,3,2\n",
            "id,red,blue\nt1,4,2\nt2,1,3\nt3,2,1\np,1,3\nq,1,4\n",
            "id,blue,red\nt1,1,3\nt3,2,5\nt2,3,1\nq,2,3\np,1,3\n",
            "id,red,blue\nq,3,5\nt2,2,4\nt3,4,2\np,2,1\nt1,5,2\n",
        ],
    },
)


def render() -> str:
    """Only the built-in synthetic examples enter the saved file."""
    data = json.dumps(_DEMOS, separators=(",", ":"))
    return _browser.document(_PAGE, _CSS, _CORE + _APP.replace("/*DEMOS*/", data))


def write(directory: Path) -> Path:
    """Create Compare-edits.html once inside an existing directory."""
    return _browser.create(directory, "Compare-edits.html", render())


# Keep the exact same decimal round trip, class ordering, snapshots and alignment
# as Inspect-scores.html. The only accepted hit rule on this page is strict.
_CORE = inspect_scores_page._CORE + r"""
const MAX_EDITS=16;
function threshold(text) {
  requireInput(typeof text==='string' && /^[1-9][0-9]{0,3}$/.test(text) && Number(text)<=4096,
    'Minimum net gain must be a whole number from 1 to 4,096.');
  return Number(text);
}
function labelTable(text) {
  requireInput(typeof text==='string' && text.length>0 && text.length<=MAX_BYTES,
    'Labels must be a nonempty CSV up to 4 MiB.');
  if(text.charCodeAt(0)===0xfeff) text=text.slice(1);
  requireInput(!/[^\x20-\x7e\r\n]/.test(text) && !/\r(?!\n)/.test(text) && !text.includes('"'),
    'Labels need literal ASCII fields, no quotes, and LF or CRLF lines.');
  const lines=text.replace(/\r?\n$/,'').split(/\r?\n/,MAX_ROWS+2);
  requireInput(lines.shift()==='id,group,label','Labels must start with the exact header id,group,label.');
  requireInput(lines.length>=2 && lines.length<=MAX_ROWS,'Labels need 2–4,096 data rows.');
  const labels=new Map();
  let targets=0;
  lines.forEach((line,i)=>{
    const cells=line.split(',',4), [id,group,label]=cells, where='Labels line '+(i+2);
    requireInput(cells.length===3,where+' must contain exactly three fields.');
    requireInput(validName.test(id) && !labels.has(id),where+' has an unsupported or repeated ID.');
    requireInput(group==='target' || group==='protected',where+' needs the group target or protected.');
    requireInput(validName.test(label),where+' needs a supported class name.');
    if(group==='target') targets++;
    labels.set(id,{group,label});
  });
  requireInput(targets && targets<labels.size,'Include at least one target and one protected case.');
  return labels;
}
function actionKey(i) {return 'edit'+String(i+1).padStart(2,'0');}
function result(side,index) {
  const margin=side.margins[index];
  return {margin,hit:margin>0,winner:side.winner,tie:side.tie,scores:side.scores};
}
function startJob(labels) {
  return {labels:labelTable(labels),rows:[],names:[],edits:[],targets:0,targetHits:0,protectedHits:0};
}
function addEdit(job,before,after) {
  const index=job.edits.length;
  requireInput(index<MAX_EDITS,'Choose no more than 16 after files.');
  let pair;
  try {pair=align(before,after);}
  catch(e) {
    if(e instanceof InputError) throw new InputError(actionKey(index)+' · '+e.message);
    throw e;
  }
  if(!index) {
    requireInput(pair.rows.length===job.labels.size && pair.rows.every(r=>job.labels.has(r.id)),
      'Labels and scores must have exactly the same IDs.');
    job.names=pair.names;
    job.rows=pair.rows.map(row=>{
      const {group,label}=job.labels.get(row.id);
      const gold=pair.names.indexOf(label);
      requireInput(gold>=0,'A label is missing from the score headers. Match class names exactly.');
      const prior=result(row.before,gold);
      if(group==='target') {
        job.targets++;
        if(prior.hit) job.targetHits++;
      } else if(prior.hit) job.protectedHits++;
      return {id:row.id,group,label,gold,before:prior};
    });
    job.labels.clear();
  }
  const edit={key:actionKey(index),gained:0,lost:0,broken:0,protectedGains:0,ties:0,after:[]};
  pair.rows.forEach((row,i)=>{
    const baseline=job.rows[i], post=result(row.after,baseline.gold);
    edit.after.push(post);
    if(post.tie) edit.ties++;
    if(post.hit===baseline.before.hit) return;
    if(baseline.group==='target') edit[post.hit?'gained':'lost']++;
    else edit[post.hit?'protectedGains':'broken']++;
  });
  edit.net=edit.gained-edit.lost;
  job.edits.push(edit);
}
function compareJob(labels,before,afters) {
  requireInput(Array.isArray(afters) && afters.length>=1 && afters.length<=MAX_EDITS,
    'Choose 1–16 after files.');
  const job=startJob(labels);
  for(const after of afters) addEdit(job,before,after);
  return job;
}
function passes(edit,minimum) {return edit.net>=minimum && edit.broken===0;}
function assess(job,minimum) {
  requireInput(Number.isInteger(minimum) && minimum>=1 && minimum<=MAX_ROWS,'Invalid minimum gain.');
  const eligible=job.edits.filter(e=>passes(e,minimum));
  const intact=job.edits.filter(e=>!e.broken);
  const best=intact.length?Math.max(...intact.map(e=>e.net)):null;
  return {eligible,best,capacity:job.targets-job.targetHits,vacuous:job.protectedHits===0};
}
function exportPanel(job,minimum) {
  assess(job,minimum);
  // Object.fromEntries preserves even the literal ID "__proto__" as an own key.
  const base=group=>Object.fromEntries(job.rows.filter(r=>r.group===group).map(r=>[r.id,+r.before.hit]));
  const actions=Object.fromEntries(job.edits.map(e=>[e.key,
    Object.fromEntries(job.rows.map((r,i)=>[r.id,+e.after[i].hit]))]));
  const data={schema:'owh-panel-1',independent:true,min_gain:minimum,sign_test:false,
    jobs:{job:{target:base('target'),protected:base('protected'),actions}},
    rivals:{hold:{hits:[],margin:1}}};
  const payload=JSON.stringify(data)+'\n';
  requireInput(payload.length<=8*1024*1024,'The private JSON exceeds the 8 MiB panel limit.');
  return payload;
}
"""


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-/*HASH*/'; style-src 'sha256-/*STYLEHASH*/'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="referrer" content="no-referrer">
<title>Compare edits · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap line">
  <a class="brand" href="Start.html">Open Weight Harness</a>
  <nav aria-label="Score tools">
    <h1 aria-current="page">Compare edits</h1>
    <a href="Inspect-scores.html">Inspect scores</a>
  </nav>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to compare these local files offline.</noscript>
  <section class="upload" aria-label="Comparison controls">
    <div class="toolbar">
      <div class="options" role="group" aria-label="Synthetic examples">
        <button id="example">Split fixes example</button>
        <button id="positive">Passing example</button>
      </div>
      <div class="minimum">
        <label for="min-gain">Minimum net gain</label>
        <div class="stepper">
          <button id="less" aria-label="Decrease minimum net gain">−</button>
          <input id="min-gain" type="text" inputmode="numeric" value="2" autocomplete="off" spellcheck="false"
            aria-describedby="gain-help">
          <button id="more" aria-label="Increase minimum net gain">+</button>
        </div>
      </div>
      <div class="buttons actions">
        <button id="clear">Clear</button>
        <button id="change" class="primary" aria-expanded="false" aria-controls="uploads">Change files</button>
      </div>
    </div>
    <div id="uploads" hidden>
      <p>Use labels and a single original file for every edit. Choose the minimum net gain before comparing.
        Files stay in your browser. Selecting a file replaces the example.</p>
      <div class="slots">
      <label class="slot" id="labels-slot">
        <input id="labels" type="file" aria-label="Labels CSV" aria-describedby="labels-state"
          accept=".csv,text/csv,text/plain" autocomplete="off">
        <b>Labels CSV</b><span id="labels-state"></span>
      </label>
      <label class="slot" id="before-slot">
        <input id="before" type="file" aria-label="Before CSV" aria-describedby="before-state"
          accept=".csv,text/csv,text/plain" autocomplete="off">
        <b>Before CSV</b><span id="before-state"></span>
      </label>
      <label class="slot" id="after-slot">
        <input id="after" type="file" multiple aria-label="After CSVs" aria-describedby="after-state"
          accept=".csv,text/csv,text/plain" autocomplete="off">
        <b>After CSVs</b><span id="after-state"></span>
      </label>
        <button id="compare" class="primary" disabled>Compare files</button>
      </div>
      <div class="line">
        <details id="format">
          <summary>CSV format, input limits and the split fixes example</summary>
      <div class="paper instructions">
        <div>
          <p>Prepare one complete job. Use independent labels with exactly three columns,
            <code>id,group,label</code>. Each ID belongs to either <code>target</code> or <code>protected</code>.
            Include both groups. Every label must name a score column.</p>
          <p>Use <code>id</code> and the same 2–128 class columns in each score file. Include every ID exactly once.
            Row and class order can differ. Scores must be finite. Only a unique top score for the labeled class
            earns a hit. The before header determines which class to display on ties.</p>
          <p>Use 2–4,096 rows, at most 131,072 scores per file and up to 4 MiB per file. Use literal ASCII
            fields and LF or CRLF lines. One UTF-8 BOM is allowed. No quotes, spaces or blank lines.
            Use finite decimal scores up to 64 characters with optional signed exponents of 1–3 digits.
            Values must survive a binary64 shortest-decimal round trip. Class margins must be finite.</p>
          <p>IDs and class names are case sensitive, 1–96 characters. Start with an ASCII letter, digit or
            underscore. Later characters can also include <code>. : / -</code>. The class name <code>id</code>
            is reserved. Keep <code>01</code> distinct from <code>1</code>.</p>
          <p id="gain-help">Use a whole-number threshold from 1 to 4,096. Set it before testing.
            Changing the threshold asks a different question. Keep each after file tied to one complete edit.</p>
        </div>
        <div class="sample-files" id="samples"></div>
      </div>
        </details>
        <button id="names" aria-expanded="false" aria-controls="filenames" hidden>Show file names</button>
      </div>
      <div id="filenames" hidden></div>
    </div>
    <p id="status" role="status" aria-atomic="true"></p>
    <p id="error" role="alert" hidden></p>
  </section>

  <section id="results" aria-label="Single edit comparison" hidden>
    <div class="overview">
      <section class="reading">
        <div id="decision" role="status" aria-atomic="true">
          <p id="total"></p>
          <h2 id="verdict"></h2>
          <p id="why"></p>
          <p id="vacuous" hidden>No protected answer was a strict hit before editing.
            The protection check has nothing to preserve. Passing gives no evidence of preserving a correct answer.</p>
        </div>
        <button id="see-edit"></button>
      </section>
      <figure aria-label="Net gain and protected losses for each edit">
        <div id="effect">
          <svg id="grid" aria-hidden="true"></svg>
          <div id="points" role="group" aria-label="Select an edit by outcome" aria-describedby="plot-help"></div>
        </div>
        <figcaption id="plot-help"></figcaption>
      </figure>
    </div>
    <div class="line heading"><h2>Edit outcomes</h2><p class="hint" id="counts"></p></div>
    <div id="edits"></div>
    <p class="hint">Net gain is target fixes minus lost target hits. Each edit must keep every protected hit.
      Select an edit to inspect its cases.</p>

    <div class="columns">
      <section class="paper" aria-labelledby="case-title">
        <div class="line">
          <h2 id="case-title">Case by case</h2>
          <label>Find ID <input type="search" id="search" maxlength="96" autocomplete="off"
            autocorrect="off" autocapitalize="none" spellcheck="false"></label>
        </div>
        <p id="scope" class="hint"></p>
        <div id="filters" role="group" aria-label="Filter cases for the selected edit"></div>
        <p id="range" role="status"></p>
        <p class="hint" id="scroll-note" hidden>Scroll sideways to see every file. The first score column is Before.</p>
        <div id="matrix" role="region" aria-label="Hit matrix for the matching IDs" aria-describedby="scroll-note" tabindex="0">
          <table id="cases"><thead></thead><tbody></tbody></table>
        </div>
        <div id="pages" class="buttons">
          <button id="earlier">Previous page</button><button id="later">Next page</button>
        </div>
        <p class="hint">Select an ID for all its scores. Each column stands alone.
          Reading the best answer across a row would mix edits.</p>
      </section>
      <section class="paper" id="inspect" aria-labelledby="selected" tabindex="-1">
        <div class="line">
          <h2 id="selected"></h2>
          <div class="buttons">
            <button id="prev" aria-label="Previous case">‹</button>
            <button id="next" aria-label="Next case">›</button>
          </div>
        </div>
        <p id="truth"></p>
        <div id="detail"></div>
        <p id="explain" class="hint"></p>
        <details id="full">
          <summary>All class scores for the selected edit</summary>
          <div id="scores" class="scroll" role="region" aria-label="All supplied class scores" tabindex="0"></div>
        </details>
      </section>
    </div>

    <div class="save line">
      <div>
        <h2>Check the same job with the CLI</h2>
        <p id="save-note">Private <code>owh-panel-1</code> JSON contains IDs and hit flags for this one job.
          Actions are numbered in after-file order. It omits scores, class names and file names.
          Hold is the only rival, with zero hits and a margin of one. The sign test is off.</p>
        <p id="save-status" class="hint" role="status"></p>
      </div>
      <button id="save" aria-describedby="save-note">Save private JSON</button>
    </div>
  </section>
  <footer>
    <p>This check covers only the supplied scored files. It cannot verify their origin, that all edits share a
      parent, or that the menu is complete. Keep failed and pending attempts in your separate records.
      An unscored option could change the answer.</p>
    <p>Use trusted development files and anonymous IDs. Keep scores and exports away from future editors.
      Choose Clear when finished. Clearing the page does not remove downloaded files.</p>
  </footer>
</main>
<script>/*JS*/</script>
</body>
</html>
"""


_CSS = """
:root {
  color-scheme:light;--ink:#0a0a0a;--text:#2a2a2a;--muted:#616161;--line:#dedede;--wash:#f5f5f5;
  font:15px/1.48 Geist,Inter,-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;
  background:#fff;color:var(--ink);font-variant-numeric:tabular-nums lining-nums;overflow-wrap:anywhere
}
* {box-sizing:border-box}
[hidden] {display:none!important}
body,h1,h2,p,figure {margin:0}
.visually-hidden {position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
.wrap {width:min(1240px,100% - 48px);margin:auto}
.line,nav,.buttons,.minimum,.options,.stepper,#filters,.slot {display:flex;align-items:center;gap:8px}
.line,.buttons,#filters {flex-wrap:wrap}
.line {justify-content:space-between}
header {border-bottom:1px solid var(--line)}
header .line {min-height:64px;padding-block:12px}
nav {gap:24px}
a {color:var(--muted);text-decoration:none}
a:hover,summary:hover {text-decoration:underline;text-underline-offset:4px;color:var(--ink)}
.brand {font-size:19px;color:var(--ink);letter-spacing:-.03em;font-weight:550}
nav,h1 {font-size:14px;font-weight:500}
h2 {font-size:24px;letter-spacing:-.025em;font-weight:500;line-height:1.2}
p {color:var(--muted);margin-top:6px}
.hint,small,#range,footer,figcaption,#status {font-size:13px;color:var(--muted)}
button,input {font:inherit;font-size:14px;font-weight:500;font-variant-numeric:tabular-nums;
  color:var(--ink);background:white;min-height:38px;max-width:100%;border:1px solid var(--line);padding:7px 15px}
button,summary,.slot {cursor:pointer;touch-action:manipulation}
button {border-radius:30px}
input {border-radius:12px;min-width:0}
button:disabled {color:var(--muted);opacity:.58;cursor:default}
button:hover:enabled {background:var(--wash);border-color:var(--muted)}
.primary:enabled,button[aria-pressed=true] {color:#fff;background:var(--ink);border-color:var(--ink)}
.primary:enabled:hover,button[aria-pressed=true]:hover {color:white;background:var(--text)}
:focus-visible,.slot:focus-within {outline:2px solid var(--ink);outline-offset:3px}
.toolbar {display:flex;align-items:center;justify-content:space-between;gap:16px;padding:22px 0}
.options {gap:1px;padding:4px;background:var(--wash);border-radius:32px}
.options button {min-height:35px;border:0;padding:6px 14px;background:transparent;color:var(--muted)}
.options button[aria-pressed=true] {background:white;color:var(--ink);box-shadow:0 0 0 1px var(--line)}
.options button:hover:enabled {color:var(--ink);background:white}
.minimum {margin-left:auto;gap:12px;font-size:14px}
.stepper {border:1px solid var(--line);border-radius:16px;gap:0}
.stepper button,#min-gain {border:0;padding:4px;text-align:center}
.stepper :focus-visible {outline-offset:-2px}
.stepper button {width:35px;min-height:36px;font-size:18px;line-height:1}
#min-gain {width:49px;min-height:36px;font-size:16px;font-weight:550}
#min-gain[aria-invalid=true] {box-shadow:inset 0 0 0 2px var(--ink)}
.actions {gap:4px}
#clear {color:var(--muted);border-color:transparent}
#uploads {padding:18px 22px;border:1px solid var(--line);border-radius:18px;margin-bottom:18px}
#uploads p {margin-top:0;font-size:14px}
.slots,.instructions,.sample-files {display:grid;gap:12px}
.slots {grid-template-columns:repeat(3,minmax(0,1fr)) auto;margin:16px 0;align-items:center}
.slot {position:relative;flex-direction:column;justify-content:center;border:1px dashed var(--muted);
  border-radius:12px;padding:12px;text-align:center;gap:0}
.slot b {font-weight:550}
.slot span {font-size:13px;color:var(--muted)}
.slot input {position:absolute;inset:0;width:100%;height:100%;cursor:pointer;opacity:0}
.slot input::file-selector-button {cursor:pointer}
.slot:hover,.slot.hover,.slot.ready {background:var(--wash);border-color:var(--ink)}
.slot.ready {border-style:solid}
#status:not(.visually-hidden),#error {margin:0 0 18px}
#filenames {margin-top:12px}
#filenames bdi {font-weight:550;color:var(--ink)}
#error,#vacuous {padding:12px 16px;border-left:3px solid var(--ink);color:var(--ink);background:var(--wash)}
summary {color:var(--text);font-size:14px;font-weight:500}
.instructions {grid-template-columns:repeat(2,minmax(0,1fr));margin-top:12px}
.instructions p+p {padding-top:10px}
.sample-files {grid-template-columns:repeat(3,minmax(0,1fr));align-content:start}
.sample-files div:first-child {grid-column:span 2}
pre {white-space:pre-wrap;font-size:13px;padding:12px;background:var(--wash);border-radius:12px;user-select:all;margin:5px 0}
.overview {display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);align-items:center;gap:5%;
  border-block:1px solid var(--line);padding:32px 0}
#total {color:var(--muted);font-size:14px;margin:0}
#verdict {font-size:clamp(32px,4vw,50px);line-height:1.05;letter-spacing:-.024em;text-wrap:balance;margin:14px 0}
#verdict.long {white-space:pre-line;font-size:18px;letter-spacing:-.015em;line-height:1.45}
#verdict.long::first-line {font-size:clamp(32px,4vw,50px);letter-spacing:-.024em;line-height:1.3}
#why {font-size:17px;color:var(--text);letter-spacing:-.012em;max-width:48ch}
#vacuous {font-size:14px;margin-top:12px}
#see-edit {margin-top:22px}
figure {min-width:0}
#effect {height:246px;position:relative;overflow:clip}
#grid {display:block;width:100%;height:100%;overflow:visible}
#grid text {font-size:13px;fill:var(--muted)}
#grid .title,#grid .name,#grid .current {font-weight:500;fill:var(--text)}
#grid .name,#grid .current {font-size:14px;paint-order:stroke;stroke:white;stroke-width:6px}
#grid .current {font-weight:550;fill:var(--ink)}
#grid .rule {stroke:var(--line)}
#grid .boundary {stroke:var(--ink);stroke-dasharray:4 5}
#grid .qualifying {stroke:var(--ink);stroke-width:4}
button.point {position:absolute;display:grid;place-items:center;transform:translate(-50%,-50%);background:none;
  border:0;width:40px;height:40px;padding:0;color:var(--ink);line-height:1}
button.point span {display:block;border:2px solid var(--ink);background:white;border-radius:50%;width:15px;height:15px}
button.point span:not(:empty) {height:26px;width:26px;font-size:13px;font-weight:550;line-height:22px}
button.point:hover:enabled {background:none;color:var(--ink);z-index:2}
button.point[aria-pressed=true] {z-index:1}
button.point[aria-pressed=true] span {background:var(--ink);color:white;box-shadow:0 0 0 3px white,0 0 0 4px var(--ink)}
button.point:hover span {outline:1px solid var(--ink);outline-offset:4px}
figcaption {margin-top:10px}
.heading {margin:27px 0 9px}
.heading .hint {margin:0}
table {width:100%;border-collapse:collapse;table-layout:fixed;margin-top:8px;font-size:14px;text-align:right}
th,td {padding:7px 4px;vertical-align:middle}
th,b,strong {font-weight:550}
th:first-child {text-align:left;padding-left:0}
th:last-child,td:last-child {padding-right:0}
thead th {font-size:13px;color:var(--muted);font-weight:500}
tbody tr {border-top:1px solid var(--line)}
tbody small {display:block;font-weight:400;font-size:12px}
.pick {border:1px solid transparent;background:transparent;color:var(--ink);text-decoration:underline;
  text-underline-offset:3px;text-align:left;min-height:31px;padding:4px 9px;font-size:14px}
.pick[aria-pressed=true] {text-decoration:none}
.active {background:var(--wash)}
#edits {margin-bottom:12px}
#edits th:first-child {width:18%;padding-left:9px}
#edits th:last-child {width:19%}
#edits td:last-child,#edits th:last-child {padding-right:14px}
#edits th small {display:inline;margin-left:7px}
#edits th,.entry {font-weight:500}
#edits td .pick {text-underline-offset:4px;padding-inline:7px;margin-right:-7px}
#edits td:nth-child(4) {font-size:16px}
.neutral {color:var(--muted)}
#edits .bad,#edits .good {font-weight:550}
.columns {display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:26px;
  border-top:1px solid var(--line);padding-top:24px;margin-top:27px}
.paper {min-width:0}
#search {width:133px;margin-left:6px;padding:6px 9px;font-weight:400}
#filters {flex-wrap:wrap;margin-top:13px;gap:5px}
#filters button {font-size:13px;min-height:33px;padding:5px 10px}
#range {margin-top:10px}
#matrix,.scroll {overflow:auto;max-height:425px;scrollbar-color:var(--muted) transparent}
#cases {table-layout:auto;width:100%;border-collapse:separate;border-spacing:3px;text-align:center}
#cases th {min-width:80px;padding:3px 2px}
#cases th:first-child {min-width:101px;max-width:176px;position:sticky;left:0;background:white;z-index:1}
#cases thead th {position:sticky;top:0;background:white;z-index:2}
#cases thead th:first-child {z-index:3}
#cases tbody th,#cases td {border-top:1px solid var(--line)}
#cases td {border-radius:9px;padding:5px;font-size:13px;min-width:76px;font-weight:500}
#cases .hit {background:var(--wash)}
#cases .miss {color:var(--muted)}
#cases .good {background:var(--line)}
#cases .bad,#detail .bad {color:white;background:var(--ink)}
#cases .tie {display:block;font-size:12px;font-weight:500;color:inherit}
#cases .focus {box-shadow:inset 0 0 0 2px var(--ink)}
#cases tr.current th {background:var(--wash)}
#cases th small {padding-left:8px}
#cases .pick {font-size:13px}
#pages {margin-top:9px}
#inspect {scroll-margin-top:10px}
#truth {font-size:14px}
#prev,#next {font-size:21px;line-height:1;min-width:38px;padding:3px 7px 6px}
#detail td,#scores td {font-size:14px}
#detail th:first-child {width:23%}
#detail tr:first-child th {padding-left:9px}
#detail .entry {font-size:13px;padding:4px 8px}
#detail small {color:var(--text)}
#scores thead th {position:sticky;top:0;background:white}
#scores .label {font-weight:550;background:var(--wash)}
#full {margin-top:14px}
.save,footer {border-top:1px solid var(--line);margin-top:28px;padding-top:22px}
.save div {flex:1;min-width:min(100%,340px)}
.save p {max-width:94ch;font-size:13px}
footer {padding-bottom:34px;margin-top:20px}
@media(max-width:960px) {
  .toolbar {flex-wrap:wrap;gap:10px}
  .options button {font-size:13px;padding-inline:9px}
  .minimum {gap:7px;font-size:13px}
  .actions button {font-size:13px;padding-inline:11px}
  .columns,.instructions {grid-template-columns:minmax(0,1fr)}
  .slot {padding:10px 6px}
  .slot span {font-size:12px}
  .overview {gap:3%}
  #why {font-size:16px}
  #edits td,#edits th {font-size:13px}
  #edits th small {display:block;margin:2px 0 0 9px}
}
@media(max-width:790px) {
  .overview {grid-template-columns:minmax(0,1fr);gap:22px;padding-block:25px}
  .toolbar {display:grid;grid-template-columns:minmax(0,1fr) auto}
  .options {justify-self:start}
  .minimum {grid-column:1/-1;grid-row:2;margin-left:0}
  .slots {grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
  #compare {grid-column:1/-1}
  #edits thead th {font-size:12px}
  #effect {height:220px}
  #why {max-width:none}
  #see-edit {margin-top:12px}
}
@media(max-width:630px) {
  .brand {font-size:17px}
  .wrap {width:calc(100% - 32px)}
  header .line {min-height:58px;gap:12px}
  nav {gap:14px}
  nav,h1 {font-size:13px}
  .toolbar {padding:15px 0;gap:10px;grid-template-columns:1fr auto;align-items:end}
  .options {grid-column:1/-1;justify-self:stretch}
  .options button {flex:1}
  .minimum {grid-column:1;align-items:flex-start;flex-direction:column;gap:4px}
  .actions {grid-column:2;grid-row:2;justify-content:flex-end}
  #uploads {padding:14px}
  #uploads p,summary {font-size:13px}
  .slot {padding:6px 3px;font-size:13px}
  .slot span {font-size:11px}
  .sample-files {grid-template-columns:repeat(2,minmax(0,1fr))}
  .heading {margin:21px 0 6px}
  #edits thead {position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
  #edits tbody {display:block}
  #edits tbody tr {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));align-items:center;
    padding:10px 4px;row-gap:6px}
  #edits th:first-child {width:auto;grid-column:1;grid-row:1;padding:0}
  #edits th small {display:none}
  #edits td {padding:0;text-align:left}
  #edits td::before {content:attr(data-caption);display:block;font-size:12px;color:var(--muted)}
  #edits td:nth-child(4) {font-size:13px}
  #edits td:nth-child(5) .pick {min-height:0;padding:0}
  #edits td:last-child {grid-column:2/-1;grid-row:1;padding:0;text-align:right}
  #edits td:last-child::before {display:none}
  #detail .entry,#detail .pick,#detail td,#detail th,#scores td,#scores th {font-size:13px}
  #detail .pick {padding-inline:3px}
  #cases th,#cases td {min-width:66px}
  #cases th:first-child {min-width:90px;max-width:112px}
  #search {width:109px}
}
@media(max-width:480px) {
  header .line {align-items:flex-start;flex-direction:column;gap:8px}
  nav {gap:22px}
  .toolbar {padding-block:12px}
  .overview {padding-block:20px}
  #grid text,#grid .title {font-size:12px}
  #grid .name,#grid .current {font-size:13px}
  #total {font-size:13px}
  #verdict {margin-block:10px}
  #why {font-size:15px}
  h2 {font-size:22px}
}
@media(max-width:355px) {
  .stepper button {width:30px}
  .actions button {padding-inline:8px}
  .options button {padding-inline:5px}
  .minimum label {font-size:12px}
}
@media(forced-colors:active) {
  button[aria-pressed=true] {outline:2px solid currentColor;outline-offset:-4px}
  #grid text {fill:CanvasText}
  #grid line {stroke:CanvasText}
}
"""


_APP = r"""
const $=id=>document.getElementById(id);
const demos=/*DEMOS*/;
const slots=['labels','before','after'], files={labels:[],before:[],after:[]};
const filters={all:'All',target:'Targets',protected:'Protected',gain:'Fixed',loss:'Target lost',
  broken:'Protected lost',ties:'Ties'};
const downloads=new Set(), PAGE=8;
let job=null, example=null, edit=0, minimum=2, filter='all', shown=[], selected=-1, page=0;
let epoch=0, busy=false;
function el(tag,text='',cls='') {
  const e=document.createElement(tag);
  e.textContent=text;
  if(cls) e.className=cls;
  return e;
}
function signed(x) {return x>0?'+'+x:String(x);}
function nameOf(i) {return example?example.names[i]:job.edits[i].key;}
function problem(message='') {
  $('error').textContent=message;
  $('error').hidden=!message;
}
function pressed(node,active) {node.setAttribute('aria-pressed',active);}
function pick(text,i,fn) {
  const b=el('button',text,'pick');
  b.dataset.edit=String(i);
  b.onclick=fn;
  pressed(b,i===edit);
  return b;
}
function rowHead(text) {
  const th=el('th');
  th.scope='row';th.append(text);
  return th;
}
function createTable(id,caption,headers) {
  const t=el('table'), head=t.createTHead().insertRow(), body=t.createTBody();
  t.setAttribute('aria-label',caption);
  for(const text of headers) {
    const th=el('th',text);th.scope='col';head.append(th);
  }
  $(id).replaceChildren(t);
  return (values,cls='')=>{
    const tr=body.insertRow();
    tr.className=cls;
    tr.append(rowHead(values[0]));
    values.slice(1).forEach((v,i)=>{
      const td=tr.insertCell();td.dataset.caption=headers[i+1];td.append(v);
    });
    return tr;
  };
}
function forgetDisplay() {
  $('results').hidden=true;
  $('save').disabled=true;
  $('search').value='';
  $('full').open=false;
  for(const id of ['verdict','why','total','counts','edits','filters','scope','range','selected','truth',
                   'detail','scores','explain','save-status','see-edit','grid','points','plot-help']) $(id).replaceChildren();
  $('cases').tHead.replaceChildren();
  $('cases').tBodies[0].replaceChildren();
  shown=[];selected=-1;filter='all';page=0;edit=0;
}
function forgetJob() {
  ++epoch;busy=false;job=null;example=null;
  forgetDisplay();problem();sourceButtons();
}
function ready() {return slots.every(k=>files[k].length>0);}
function showNames(show) {
  const area=$('filenames');
  area.replaceChildren();area.hidden=!show;
  $('names').textContent=show?'Hide file names':'Show file names';
  $('names').setAttribute('aria-expanded',show);
  if(!show) return;
  const seen=new Set();
  let repeated=false;
  for(const side of slots) files[side].forEach((file,i)=>{
    const name=file.name.split(/[\\/]/).pop().replace(/[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]/g,'�');
    const title=side==='after'?actionKey(i):side==='before'?'Before':'Labels';
    const p=el('p',title+' · ');
    p.append(el('bdi',name));area.append(p);
    if(seen.has(name)) repeated=true;
    seen.add(name);
  });
  if(repeated) area.append(el('p','Repeated file names. Check the order of these copies.','negative'));
}
function buttons() {
  $('less').disabled=minimum===1;
  $('more').disabled=minimum===MAX_ROWS;
  $('compare').disabled=busy||!ready()||minimum===null;
  $('save').disabled=!job||minimum===null;
}
function refreshSlots() {
  showNames(false);
  $('names').hidden=!slots.some(k=>files[k].length);
  for(const side of slots) {
    const n=files[side].length;
    $(side+'-slot').classList.toggle('ready',!!n);
    $(side+'-state').textContent=n?n+(n===1?' file ready':' files ready'):
      side==='after'?'Choose or drop 1–16':'Choose or drop one';
  }
  buttons();
}
function fileTray(open) {
  $('uploads').hidden=!open;
  $('change').setAttribute('aria-expanded',open);
  $('change').textContent=open?'Hide files':'Change files';
  if(!open) showNames(false);
}
function sourceButtons() {
  pressed($('example'),example===demos[0]);
  pressed($('positive'),example===demos[1]);
  $('status').classList.toggle('visually-hidden',!!example);
}
function clearAll() {
  forgetJob();
  for(const side of slots) {
    files[side]=[];$(side).value='';
    $(side+'-slot').classList.remove('hover');
  }
  for(const url of downloads) URL.revokeObjectURL(url);
  downloads.clear();
  $('min-gain').value='2';minimum=2;
  $('min-gain').removeAttribute('aria-invalid');
  fileTray(true);
  $('status').textContent='Choose all three inputs or load an example.';
  refreshSlots();
}
function stage(side,list) {
  const chosen=Array.from(list);
  fileTray(true);
  forgetJob();
  $(side).value='';files[side]=[];
  if(!chosen.length || chosen.length>(side==='after'?MAX_EDITS:1)) {
    problem(side==='after'?'Choose 1–16 after files together.':'Choose one CSV for this slot.');
  } else if(chosen.some(f=>!f.size||f.size>MAX_BYTES)) {
    problem('Each CSV must be nonempty and no larger than 4 MiB.');
  } else files[side]=chosen;
  refreshSlots();
  if(minimum===null) problem('Set a whole-number minimum net gain from 1 to 4,096.');
  $('status').textContent=ready()?'Check file order and the threshold, then compare all files together.':
    'Choose labels, one before file and all after files. A new selection replaces that slot.';
}
async function read(file,side) {
  try {
    const bytes=await file.arrayBuffer();
    requireInput(bytes.byteLength===file.size && bytes.byteLength<=MAX_BYTES,'File size changed.');
    return new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(bytes);
  } catch {
    throw new InputError('Could not read '+side+'. Choose a readable CSV with ASCII fields.');
  }
}
async function compare() {
  if(!ready()||busy||minimum===null) return;
  forgetJob();showNames(false);
  const attempt=epoch, labels=files.labels[0], before=files.before[0], after=files.after.slice();
  busy=true;buttons();
  $('status').textContent='Reading labels and the shared baseline locally…';
  try {
    const labelText=await read(labels,'labels');
    if(attempt!==epoch) return;
    const baseline=await read(before,'before');
    if(attempt!==epoch) return;
    const checked=startJob(labelText);
    for(const [i,file] of after.entries()) {
      $('status').textContent='Checking '+actionKey(i)+' of '+after.length+' locally…';
      const scores=await read(file,actionKey(i));
      if(attempt!==epoch) return;
      addEdit(checked,baseline,scores);
    }
    busy=false;
    activate(checked,null);
  } catch(e) {
    if(attempt!==epoch) return;
    forgetJob();buttons();
    problem(e instanceof InputError?e.message:'Could not compare the complete set. Check the CSV format.');
    $('status').textContent='No result published. Check all files and compare again.';
  }
}
function loadDemo(i) {
  clearAll();
  const demo=demos[i];
  activate(compareJob(demo.labels,demo.before,demo.after),demo);
}
function activate(checked,demo) {
  job=checked;example=demo;
  sourceButtons();
  if(demo) fileTray(false);
  $('status').textContent=demo?'Synthetic example · '+(demo===demos[0]?'Split fixes':'Target and protection tradeoffs')+
    '. Selecting a file clears it.':'Your files · Matched every ID and class. Edit numbers follow after-file order.';
  display();
}
function changeThreshold() {
  problem();
  try {
    minimum=threshold($('min-gain').value);
    $('min-gain').removeAttribute('aria-invalid');
  } catch(e) {
    minimum=null;
    $('min-gain').setAttribute('aria-invalid','true');
    problem(e.message);
  }
  if(busy) {
    ++epoch;busy=false;
    $('status').textContent='Threshold changed. Compare the files again.';
  }
  if(job) {
    forgetDisplay();
    if(minimum!==null) display();
  }
  buttons();
}
function display() {
  const result=assess(job,minimum);
  const {eligible,best,capacity,vacuous}=result;
  const passNames=eligible.map(e=>nameOf(job.edits.indexOf(e)));
  $('decision').className=eligible.length?'':'blocked';
  $('verdict').textContent=!eligible.length?'No single edit qualifies':
    eligible.length===1?passNames[0]+' qualifies':eligible.length===2?passNames.join(' and ')+' qualify':
    eligible.length+' edits qualify\n'+passNames.join(', ');
  $('verdict').classList.toggle('long',eligible.length>2);
  $('total').textContent=eligible.length+' of '+job.edits.length+(eligible.length===1?' qualifies':' qualify')+' · Minimum +'+minimum;
  let why;
  if(eligible.length) {
    why='Each passing edit meets the target and keeps every protected hit.';
    if(example===demos[1] && minimum===2) why+=' Trade fixes two targets but loses t3. Offset gains q but loses p.';
  } else if(minimum>capacity) {
    why='The original misses '+capacity+' target'+(capacity===1?'':'s')+'. This threshold exceeds that limit.';
  } else if(example===demos[0] && minimum===2) {
    why='Left fixes t1. Right fixes t2. The combined edit fixes both, but turns the protected answer p into a tie.';
  } else if(best===null) {
    why='Every supplied edit loses at least one protected hit.';
  } else {
    why='The best net gain among edits that keep every protected hit is '+signed(best)+'. ';
    why+=job.edits.some(e=>e.net>=minimum)?'Every edit meeting the target loses a protected hit.':
      'No supplied edit reaches the target.';
  }
  $('why').textContent=why;
  $('vacuous').hidden=!vacuous;
  $('counts').textContent='Before · '+job.targetHits+'/'+job.targets+' target hits · '+
    job.protectedHits+'/'+(job.rows.length-job.targets)+' protected hits · '+job.names.length+' classes';
  const focal=eligible[0]||job.edits.find(e=>e.net>=minimum)||job.edits.reduce((a,b)=>b.net>a.net?b:a);
  edit=job.edits.indexOf(focal);
  $('results').hidden=false;
  buttons();menu();resetFilter();
}
function menu() {
  const add=createTable('edits','Separate edit outcomes against one original',
    ['Edit','Fixed','Lost','Net gain','Protected lost','Protected new','After ties','Verdict']);
  job.edits.forEach((e,i)=>{
    const meets=e.net>=minimum;
    const verdict=passes(e,minimum)?'Pass':e.broken?(meets?'Protection failed':'Both failed'):'Below target';
    const head=el('span');
    head.append(pick(nameOf(i),i,()=>chooseEdit(i)));
    if(example) head.append(el('small',e.key));
    const broken=e.broken?el('button',e.broken,'pick'):'0';
    if(e.broken) {
      broken.setAttribute('aria-label','Inspect '+e.broken+' protected losses for '+nameOf(i));
      broken.dataset.broken=String(i);
      broken.onclick=()=>{chooseEdit(i,'broken');$('inspect').focus();};
    }
    const row=add([head,e.gained,e.lost,el('b',signed(e.net),meets?'positive':e.net<0?'negative':''),
      broken,e.protectedGains,e.ties,el('span',verdict,'entry '+(passes(e,minimum)?'good':e.broken?'bad':'neutral'))]);
    row.dataset.index=i;
  });
}
// Aggregate only exact coordinate matches. The original edit indices still select
// complete candidates in the outcome table and the case inspector.
function effectGroups(edits,minimumGain) {
  const points=new Map();
  for(const [index,option] of edits.entries()) {
    const {net,broken}=option, key=net+','+broken;
    if(!points.has(key)) points.set(key,{net,broken,indices:[],qualifies:passes(option,minimumGain)});
    points.get(key).indices.push(index);
  }
  return Array.from(points.values());
}
function nextMember(indices,current) {
  return indices[(indices.indexOf(current)+1)%indices.length];
}
function effectPlot() {
  if(!job || minimum===null || $('results').hidden) return;
  const groups=effectGroups(job.edits,minimum);
  const root=$('effect'), grid=$('grid'), buttons=$('points');
  const width=root.clientWidth, height=root.clientHeight;
  const keepFocus=buttons.contains(document.activeElement);
  grid.replaceChildren();buttons.replaceChildren();
  const possible=minimum<=job.targets-job.targetHits;
  const low=Math.min(0,...groups.map(p=>p.net)), high=Math.max(possible?minimum:1,...groups.map(p=>p.net));
  const losses=Math.max(1,...groups.map(p=>p.broken));
  const left=losses>99?52:32, right=width-12, top=54, bottom=height-56;
  // Keep space for the label on the qualifying ray, even at the largest observed gain.
  const x=n=>left+(right-left-(width<410?72:98))*(n-low)/(high-low);
  const y=n=>bottom-n*(bottom-top)/losses;
  function draw(kind,attrs,text='') {
    const node=document.createElementNS(grid.namespaceURI,kind);
    for(const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
    node.textContent=text;
    grid.append(node);
  }
  const line=(x1,y1,x2,y2,cls)=>draw('line',{x1,y1,x2,y2,class:cls});
  const label=(text,x,y,anchor='middle',cls='')=>draw('text',{x,y,'text-anchor':anchor,class:cls},text);
  const tickCount=Math.min(3,losses);
  for(let i=0;i<=tickCount;i++){
    const n=Math.round(i*losses/tickCount);
    line(left,y(n),right,y(n),'rule');
    label(n,left-17,y(n)+4,'end');
  }
  label('Protected losses',0,15,'start','title');
  label('Net target gain',right,height-4,'end','title');
  if(possible) {
    const boundary=x(minimum), middle=Math.max(181,boundary);
    line(boundary,top-26,boundary,bottom,'boundary');
    if(middle>boundary) line(boundary,top-26,middle,top-26,'boundary');
    label('Minimum +'+minimum,middle,15,'middle','title');
    line(boundary,bottom,right,bottom,'qualifying');
    label('Qualifies',right,bottom-12,'end','title');
  } else {
    label('Minimum +'+minimum+' off scale',right,15,'end','title');
  }
  const ticks=new Set([possible?minimum:high,0,low,high]);
  for(let i=1;i<=5;i++) ticks.add(Math.round(low+i*(high-low)/6));
  const placed=[];
  for(const n of ticks) {
    if(placed.some(other=>Math.abs(x(other)-x(n))<(width<410?39:48))) continue;
    placed.push(n);
    label(signed(n),x(n),bottom+27);
  }
  const shared=groups.some(g=>g.indices.length>1);
  const chosen=job.edits[edit];
  const crowded=groups.length>3 || groups.some((p,i)=>groups.slice(i+1).some(q=>
    Math.abs(x(p.net)-x(q.net))<75 && Math.abs(y(p.broken)-y(q.broken))<54));
  const detail=nameOf(edit)+' · '+signed(chosen.net)+' net gain · '+chosen.broken+' protected '+
    (chosen.broken===1?'loss':'losses')+'. ';
  $('plot-help').textContent=(crowded?detail:'')+(shared?'A numbered point groups edits with the same result. Select it again to switch.':
    'Select a point or use the table to inspect each edit.');
  $('see-edit').textContent=chosen.broken?'Inspect '+nameOf(edit)+' · '+chosen.broken+' protected '+(chosen.broken===1?'loss':'losses'):
    'Inspect cases for '+nameOf(edit);
  for(const {net,broken,indices,qualifies} of groups) {
    const active=indices.includes(edit), next=nextMember(indices,edit);
    const px=x(net), py=y(broken), names=indices.map(nameOf).join(', ');
    const title=names+' · '+signed(net)+' net gain · '+broken+' protected '+(broken===1?'loss':'losses')+
      (qualifies?' · Qualifies':' · Does not qualify');
    const b=el('button','','point');
    b.style.left=px+'px';b.style.top=py+'px';
    b.title=title;
    b.setAttribute('aria-label',title+'. Select '+nameOf(next)+'.');
    pressed(b,active);
    b.append(el('span',indices.length===1?'':indices.length));
    b.onclick=()=>chooseEdit(next);
    buttons.append(b);
    if(!crowded) {
      const text=names.length<=17?names:nameOf(active?edit:indices[0])+' +'+(indices.length-1);
      const side=broken>0 && px+text.length*8+23<=right;
      const center=Math.max(12+text.length*3.5,Math.min(px,right-text.length*3.5));
      label(text,side?px+23:center,side?py+5:py-33,side?'start':'middle',active?'current':'name');
    }
  }
  if(keepFocus) buttons.querySelector('[aria-pressed=true]').focus({preventScroll:true});
}

function focusEdit() {
  effectPlot();
  for(const tr of $('edits').querySelectorAll('tbody tr')) {
    const on=+tr.dataset.index===edit;
    pressed(tr.querySelector('[data-edit]'),on);tr.classList.toggle('active',on);
  }
  $('scope').textContent='Filters apply to '+nameOf(edit)+' against Before. Ties include either side.';
}
function chooseEdit(i,mode='all') {
  edit=i;
  $('search').value='';
  resetFilter(mode);
}
function flags(i) {
  const r=job.rows[i], a=r.before, b=job.edits[edit].after[i], target=r.group==='target';
  return {all:true,target,protected:!target,gain:target&&!a.hit&&b.hit,
    loss:target&&a.hit&&!b.hit,broken:!target&&a.hit&&!b.hit,ties:a.tie||b.tie};
}
function resetFilter(mode='all') {
  focusEdit();
  const lists=job.rows.map((_,i)=>flags(i));
  $('filters').replaceChildren();
  for(const [k,name] of Object.entries(filters)) {
    const n=lists.filter(r=>r[k]).length, button=el('button',name+' '+n);
    button.dataset.filter=k;button.disabled=!n;
    button.onclick=()=>applyFilter(k,selected);
    $('filters').append(button);
  }
  const first=lists.findIndex(x=>x.broken);
  const loss=lists.findIndex(x=>x.loss);
  const gain=lists.findIndex(x=>x.gain);
  applyFilter(mode,first>=0?first:loss>=0?loss:gain);
}

function applyFilter(key,preferred) {
  filter=key;
  const q=$('search').value;
  shown=[];
  job.rows.forEach((r,i)=>{if(flags(i)[filter]&&r.id.includes(q)) shown.push(i);});
  for(const b of $('filters').children) pressed(b,b.dataset.filter===filter);
  selectCase(shown.includes(preferred)?preferred:shown[0]??-1);
}
function selectCase(i) {
  selected=i;
  const pos=shown.indexOf(selected);
  page=pos<0?0:Math.floor(pos/PAGE);
  $('prev').disabled=pos<=0;
  $('next').disabled=pos<0||pos+1>=shown.length;
  matrix();
  $('inspect').hidden=pos<0;
  if(pos>=0) detail();
  else for(const id of ['selected','truth','detail','scores','explain']) $(id).replaceChildren();
}
function effect(a,b) {
  if(!a) return b.hit?['Hit','hit']:['Miss','miss'];
  if(a.hit&&!b.hit) return ['Loss','bad'];
  if(!a.hit&&b.hit) return ['Gain','good'];
  return b.hit?['Kept','hit']:['Miss','miss'];
}
function scrollHint() {
  const root=$('matrix');
  $('scroll-note').hidden=root.scrollWidth<=root.clientWidth;
}
function matrix() {
  const first=page*PAGE, last=Math.min(shown.length,first+PAGE);
  $('range').textContent=shown.length?'Showing '+(first+1)+'–'+last+' of '+shown.length+' matching IDs.':
    'No matching IDs. Clear the search or change the filter.';
  $('matrix').hidden=!shown.length;
  $('pages').hidden=shown.length<=PAGE;
  $('earlier').disabled=first===0;$('later').disabled=last>=shown.length;
  const tableNode=$('cases'), top=tableNode.tHead, body=tableNode.tBodies[0];
  top.replaceChildren();body.replaceChildren();
  if(!shown.length) {scrollHint();return;}
  const headers=top.insertRow();
  function column(content) {
    const th=el('th');th.scope='col';th.append(content);headers.append(th);
    return th;
  }
  column('ID · group');column('Before');
  let marker;
  job.edits.forEach((e,i)=>{
    const button=pick(nameOf(i),i,()=>{
      chooseEdit(i);
      $('cases').tHead.querySelector('[aria-pressed=true]').focus({preventScroll:true});
    });
    const th=column(button);
    if(i===edit) marker=th;
  });
  for(const n of shown.slice(first,last)) {
    const r=job.rows[n], tr=body.insertRow(), button=el('button',r.id,'pick');
    button.dataset.row=n;pressed(button,n===selected);
    button.onclick=()=>{selectCase(n);$('inspect').focus();};
    const head=rowHead(button);
    head.append(el('small',r.group));
    tr.append(head);tr.classList.toggle('current',n===selected);
    for(const [i,b] of [r.before,...job.edits.map(e=>e.after[n])].entries()) {
      const [text,cls]=effect(i?r.before:null,b);
      const cell=tr.insertCell();cell.className=cls;
      cell.textContent=text;
      if(b.tie) cell.append(el('span','Top tie','tie'));
      if(i===edit+1&&n===selected) cell.classList.add('focus');
    }
  }
  const root=$('matrix'), bounds=root.getBoundingClientRect(), active=marker.getBoundingClientRect();
  if(active.right>bounds.right||active.left<bounds.left+headers.cells[0].offsetWidth) {
    root.scrollLeft=edit===0?0:root.scrollLeft+active.left-bounds.left-headers.cells[0].offsetWidth-5;
  }
  scrollHint();
}
function detail() {
  const row=job.rows[selected], prior=row.before, candidate=job.edits[edit].after[selected];
  $('selected').textContent='ID '+row.id;
  $('truth').textContent=(row.group==='target'?'Target':'Protected')+' · Independent label '+row.label;
  const add=createTable('detail','The same ID on every edit',['File','Winner','Label gap','Result']);
  function scoreRow(s,i) {
    const [text,cls]=effect(i<0?null:prior,s);
    const name=i<0?'Before':pick(nameOf(i),i,()=>{
      const keep=selected;
      chooseEdit(i);
      selectCase(keep);
      $('detail').querySelector('[aria-pressed=true]').focus({preventScroll:true});
    });
    const top=el('span',job.names[s.winner]);
    if(s.tie) top.append(el('small','Top tie'));
    const tr=add([name,top,signed(s.margin),el('span',text,'entry '+cls)],i===edit?'active':'');
    tr.cells[2].title='Label score minus best rival · '+s.margin;
  }
  scoreRow(prior,-1);
  job.edits.forEach((e,i)=>scoreRow(e.after[selected],i));
  $('explain').textContent=(prior.hit&&candidate.tie?'A tie costs this hit even if the displayed winner stays the same. ':
    prior.tie||candidate.tie?'A top tie earns no hit. Before column order resolves the displayed winner. ':'')+
    'Label gap is its score minus its strongest rival. Only a positive gap earns a hit.';
  const scores=createTable('scores','Class scores for this ID',['Class','Before',nameOf(edit)]);
  job.names.forEach((name,i)=>scores([name,prior.scores[i],candidate.scores[i]],i===row.gold?'label':''));
  $('scores').scrollTop=0;
}
function save() {
  if(!job||minimum===null) return;
  try {
    const text=exportPanel(job,minimum);
    const blob=new Blob([text],{type:'application/json'});
    const url=URL.createObjectURL(blob);
    downloads.add(url);
    const link=el('a');
    link.href=url;link.download='owh-panel-1.json';
    document.body.append(link);
    try {link.click();}
    finally {
      link.remove();
      setTimeout(()=>{if(downloads.delete(url)) URL.revokeObjectURL(url);},15000);
    }
    $('save-status').textContent='Download requested. Keep the JSON private and retain the file order separately.';
  } catch(e) {
    $('save-status').textContent=e instanceof InputError?e.message:'This browser could not save the panel.';
  }
}
function init() {
  for(const side of slots) {
    const area=$(side+'-slot');
    $(side).onchange=()=>stage(side,$(side).files);
    area.ondragover=e=>{e.preventDefault();area.classList.add('hover');};
    area.ondragleave=()=>area.classList.remove('hover');
    area.ondrop=e=>{
      e.preventDefault();area.classList.remove('hover');
      stage(side,e.dataTransfer.files);
    };
  }
  for(const event of ['dragover','drop']) document.addEventListener(event,e=>e.preventDefault());
  const sample=demos[0];
  [sample.labels,sample.before,...sample.after].forEach((csv,i)=>{
    const box=el('div');
    box.append(el('b',['Labels','Before',...sample.names][i]),el('pre',csv));
    $('samples').append(box);
  });
  $('change').onclick=()=>fileTray($('uploads').hidden);
  $('see-edit').onclick=()=>{
    chooseEdit(edit,job.edits[edit].broken?'broken':'all');
    $('inspect').focus();
  };
  for(const [id,step] of [['less',-1],['more',1]]) {
    $(id).onclick=()=>{
      $('min-gain').value=String(Math.min(MAX_ROWS,Math.max(1,(minimum??1)+step)));
      changeThreshold();
    };
  }
  $('min-gain').oninput=changeThreshold;
  $('compare').onclick=compare;
  $('clear').onclick=clearAll;
  $('names').onclick=()=>showNames($('filenames').hidden);
  $('example').onclick=()=>loadDemo(0);
  $('positive').onclick=()=>loadDemo(1);
  $('save').onclick=save;
  $('search').oninput=()=>{if(job&&minimum!==null) applyFilter(filter,selected);};
  for(const [id,step] of [['prev',-1],['next',1]]) {
    $(id).onclick=()=>selectCase(shown[shown.indexOf(selected)+step]);
  }
  for(const [id,step] of [['earlier',-1],['later',1]]) {
    $(id).onclick=()=>{selectCase(shown[(page+step)*PAGE]);$('case-title').scrollIntoView({block:'nearest'});};
  }
  window.addEventListener('resize',scrollHint);
  if('ResizeObserver' in window) new ResizeObserver(effectPlot).observe($('effect'));
  else window.addEventListener('resize',effectPlot);
  window.addEventListener('pagehide',clearAll);
  window.addEventListener('pageshow',e=>{if(e.persisted) clearAll();});
  loadDemo(0);
}
init();
"""
