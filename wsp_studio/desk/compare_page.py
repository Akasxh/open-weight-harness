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
  <a class="brand" href="Start.html"><svg width="25" height="25" viewBox="0 0 30 30" fill="currentColor" aria-hidden="true">
    <path d="M1 7h7v16H1zM11 1h7v14h-7zM21 7h7v16h-7z"/>
  </svg>Open Weight Harness</a>
  <a href="Inspect-scores.html">Inspect two score files</a>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to compare these local files offline.</noscript>
  <div class="intro">
    <h1>Which single edit meets both requirements?</h1>
    <p>Gain enough correct targets and keep every protected hit. Each edit starts from the same before file.</p>
  </div>
  <section class="upload" aria-label="Local CSV files">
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
      <label class="minimum">Minimum net gain
        <input id="min-gain" type="text" inputmode="numeric" value="2" autocomplete="off" spellcheck="false"
          aria-describedby="gain-help">
      </label>
      <button id="compare" class="primary" disabled>Compare files</button>
    </div>
    <div class="line actions">
      <div class="buttons">
        <button id="example">Split fixes example</button>
        <button id="positive">Passing example</button>
        <button id="clear">Clear</button>
        <button id="names" aria-expanded="false" aria-controls="filenames" hidden>Show file names</button>
      </div>
      <span class="hint">Scores stay in this browser. Save exports private JSON.</span>
    </div>
    <div id="filenames" hidden></div>
    <p id="status" role="status" aria-atomic="true"></p>
    <p id="error" role="alert" hidden></p>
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
  </section>

  <section id="results" aria-label="Single edit comparison" hidden>
    <div id="decision" role="status" aria-atomic="true">
      <div class="line"><h2 id="verdict"></h2><span id="total"></span></div>
      <p id="why"></p>
      <p id="vacuous" hidden>No protected answer was a strict hit before editing.
        The protection check has nothing to preserve. Passing gives no evidence of preserving a correct answer.</p>
    </div>
    <div class="line heading"><h2>Each edit against the original</h2><p class="hint" id="counts"></p></div>
    <div id="edits"></div>
    <p class="hint">Net gain is targets fixed minus target hits lost. A new protected hit cannot offset a lost one.
      Select an edit to filter its cases below.</p>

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
  color-scheme:light;--page:#f3f7f4;--ink:#16352f;--sub:#4b645d;--line:#ccd9d2;--teal:#006550;
  --mint:#d9f2e8;--blue:#28547f;--sky:#e4eef8;--rust:#95391f;--peach:#fbe6db;
  font:15px/1.4 "Avenir Next","Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums;
  background:var(--page);color:var(--ink);overflow-wrap:anywhere
}
* {box-sizing:border-box}
[hidden] {display:none!important}
body,h1,h2,h3,p {margin:0}
.wrap {width:min(94%,1180px);margin:auto}
.line,.buttons,.brand,.slot,#filters {display:flex;align-items:center;gap:7px}
.line,.buttons,#filters {flex-wrap:wrap}
.line {justify-content:space-between}
header {background:white;border-bottom:1px solid var(--line)}
header .line {min-height:46px;padding:7px 0}
a,.brand,h1,h2,h3,b,strong,summary {font-weight:650}
a,summary {color:var(--teal);font-size:14px;text-underline-offset:3px}
.brand {font-size:18px;color:var(--ink);letter-spacing:-.03em;text-decoration:none}
.brand svg {color:var(--teal)}
h1,h2,h3 {letter-spacing:-.03em;line-height:1.16;text-wrap:balance}
h1 {font-size:clamp(28px,3vw,39px);letter-spacing:-.045em}
h2 {font-size:19px}
p {color:var(--sub);margin-top:5px}
label,.hint,#range,footer,small,#status,summary {font-size:13px;color:var(--sub)}
summary {color:var(--teal)}
.intro {margin:17px 0 13px}
button,input {
  background:white;border:1px solid #a8bdb3;border-radius:7px;color:var(--ink);
  font:600 14px/1.2 "Avenir Next","Segoe UI",system-ui,sans-serif;min-height:35px;padding:6px 10px;max-width:100%
}
button,summary,.slot {cursor:pointer;touch-action:manipulation}
button:hover:enabled {border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
button:disabled {background:#edf1ef;color:#60746c;cursor:default;border-color:#d0ddd5}
.primary:enabled,button[aria-pressed=true] {background:var(--ink);color:white;border-color:var(--ink)}
.primary:enabled:hover,button[aria-pressed=true]:hover {background:var(--teal)}
:focus-visible,.slot:focus-within {outline:3px solid var(--blue);outline-offset:3px}
.slots,.columns,.instructions,.sample-files {display:grid;gap:11px}
.slots {grid-template-columns:repeat(3,minmax(0,1fr)) auto auto}
.slot {position:relative;flex-direction:column;justify-content:center;border:1px dashed #77998d;
  background:white;border-radius:8px;padding:8px;text-align:center;gap:2px}
.slot b {color:var(--ink);font-size:15px}
.slot input {position:absolute;inset:0;width:100%;height:100%;cursor:pointer;opacity:0}
.slot input::file-selector-button {cursor:pointer}
.slot:hover,.slot.hover,.slot.ready {border-color:var(--teal);background:var(--mint)}
.slot.ready {border-style:solid}
.minimum {display:flex;flex-direction:column;justify-content:center;gap:3px;font-weight:550}
#min-gain {width:100%;max-width:126px;font-size:16px}
#min-gain[aria-invalid=true] {border-color:var(--rust)}
.actions {margin-top:9px}
.actions button,#filters button {font-size:13px;min-height:32px;padding:5px 8px}
#status {margin-top:7px;color:var(--ink);font-weight:550}
#filenames {border-left:3px solid var(--blue);padding:8px 11px;background:white;margin-top:7px}
#filenames p {font-size:13px;margin:2px 0}
#filenames bdi {font-weight:600;color:var(--ink)}
#error {background:var(--peach);color:var(--rust);padding:9px 12px;border-radius:6px}
details {margin-top:7px}
.instructions {grid-template-columns:minmax(0,1fr) minmax(0,1fr);font-size:13px;margin-top:7px}
.sample-files {grid-template-columns:repeat(3,minmax(0,1fr))}
.sample-files div:first-child {grid-column:span 2}
pre {white-space:pre-wrap;font-size:12px;padding:8px;background:var(--page);border-radius:6px;user-select:all;margin:5px 0}
#decision {border-left:4px solid var(--teal);background:var(--mint);border-radius:0 9px 9px 0;margin-top:15px;padding:13px 16px}
#decision.blocked {background:var(--peach);border-color:var(--rust)}
#decision h2 {font-size:21px}
#decision p,#total {color:var(--ink);font-size:14px}
#decision #vacuous {font-weight:650;color:#793416}
#total {font-weight:600}
.heading {margin-top:16px}
.heading .hint {margin:0}
table {width:100%;border-collapse:collapse;table-layout:fixed;margin-top:8px;font-size:14px;text-align:right}
th,td {padding:5px 4px;vertical-align:middle}
th {font-weight:550}
th:first-child {text-align:left;padding-left:0}
th:last-child,td:last-child {padding-right:0}
thead th {font-size:13px;color:var(--sub);font-weight:600}
tbody tr {border-top:1px solid var(--line)}
tbody small {display:block;font-weight:450;font-size:12px}
.pick {border:1px solid transparent;background:transparent;color:var(--teal);text-decoration:underline;
  text-underline-offset:3px;text-align:left;min-height:29px;padding:4px 6px;font-size:14px}
.pick[aria-pressed=true] {text-decoration:none}
.active {background:#e7f1ec}
#edits th:first-child {width:18%}
#edits th:last-child {width:20%}
#edits td:last-child {font-size:13px}
#edits th small {display:inline;margin-left:5px}
#edits td,#edits th {padding-block:4px}
#edits td .pick {font-size:14px;color:var(--rust)}
.entry {display:inline-block;font-size:13px;font-weight:600;border-radius:5px;padding:3px 7px}
.good {color:#005a46;background:var(--mint)}
.bad {color:var(--rust);background:var(--peach)}
.neutral {color:var(--blue);background:var(--sky)}
.positive {color:var(--teal);font-weight:650}
.negative {color:var(--rust);font-weight:650}
.columns {grid-template-columns:minmax(0,1.22fr) minmax(0,1fr);align-items:start;margin-top:17px;gap:14px}
.paper {background:white;border:1px solid var(--line);border-radius:10px;padding:14px 16px;min-width:0}
#search {width:128px;margin-left:5px;padding:5px 7px;font-weight:500}
#filters {margin-top:9px;gap:5px}
#filters button {font-size:12px;min-height:31px}
#range {margin-top:7px}
#matrix,.scroll {overflow:auto;max-height:425px;scrollbar-color:#91a7a0 transparent}
#cases {table-layout:auto;width:100%;border-collapse:separate;border-spacing:3px;text-align:center}
#cases th {min-width:80px;padding:3px 2px}
#cases th:first-child {min-width:101px;max-width:176px;position:sticky;left:0;background:white;z-index:1}
#cases thead th {position:sticky;top:0;background:white;z-index:2}
#cases thead th:first-child {z-index:3}
#cases tbody th,#cases td {border-top:1px solid #e2ebe6}
#cases td {border-radius:5px;padding:5px;font-size:13px;min-width:76px;font-weight:600}
#cases .hit {background:#e9f3ee}
#cases .miss {color:#4b645d;background:#f0f3f1}
#cases .tie {display:block;font-size:11px;font-weight:600;color:inherit}
#cases .focus {box-shadow:inset 0 0 0 2px var(--ink)}
#cases tr.current th {background:var(--mint)}
#cases th small {padding-left:6px}
#cases .pick {font-size:13px}
#pages {margin-top:9px}
#inspect {scroll-margin-top:10px}
#truth {font-size:14px}
#prev,#next {font-size:21px;line-height:1;min-width:35px;padding:3px 7px 6px}
#detail td,#scores td {font-size:13px}
#detail th:first-child {width:23%}
#detail tr:first-child th {padding-left:7px;color:var(--blue)}
#detail .entry {font-size:12px;padding-inline:5px}
#detail small {color:var(--rust)}
#detail tr:first-child {background:var(--sky)}
#scores thead th {position:sticky;top:0;background:white}
#scores .label {font-weight:650;background:var(--mint)}
.save,footer {border-top:1px solid var(--line);margin-top:16px;padding-top:13px}
.save div {flex:1;min-width:min(100%,340px)}
.save p {max-width:94ch;font-size:13px}
footer {padding-bottom:24px}
@media(max-width:960px) {
  .wrap {width:96%}
  .slots {gap:7px}
  .columns {grid-template-columns:minmax(0,1fr)}
  .instructions {grid-template-columns:minmax(0,1fr)}
  #edits th small {display:block;margin:0}
  .slot {padding:6px 4px}
  .slot span {font-size:12px}
}
@media(max-width:760px) {
  .wrap {width:94%}
  .slots {grid-template-columns:repeat(6,minmax(0,1fr))}
  .slot {grid-column:span 2}
  .minimum,#compare {grid-column:span 3}
  .minimum {flex-direction:row;align-items:center;justify-content:flex-start;font-size:12px}
  #min-gain {max-width:65px}
  .slot b {font-size:14px}
  #edits th:first-child {width:16%}
  #edits th:last-child {width:21%}
  #edits thead th,#edits .entry {font-size:12px}
  .paper {padding:12px}
}
@media(max-width:550px) {
  .brand {font-size:15px}
  .brand svg {width:20px}
  a {font-size:12px}
  h1 {font-size:26px}
  h2,#decision h2 {font-size:18px}
  .intro p,#decision p,#total {font-size:14px}
  .intro {margin:13px 0}
  .hint,#status,#range {font-size:12px}
  .actions .buttons {gap:5px}
  .actions button,#filters button {font-size:12px;padding-inline:6px}
  .slot b {font-size:13px}
  .slot span {font-size:11px}
  .sample-files {grid-template-columns:repeat(2,minmax(0,1fr))}
  #decision {padding:11px}
  #edits thead {position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
  #edits tbody {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
  #edits tbody tr {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));border:1px solid var(--line);
    border-radius:8px;padding:6px 8px;background:white;align-content:start}
  #edits tbody tr.active {border-color:var(--teal);background:#e7f1ec}
  #edits th:first-child {width:auto;grid-column:1/-1}
  #edits th small {display:inline;margin-left:4px;font-size:10px}
  #edits td,#edits th {padding:2px 0;text-align:left;font-size:13px}
  #edits td::before {content:attr(data-caption);display:block;font-size:11px;color:var(--sub);font-weight:500}
  #edits td:last-child {grid-column:1/-1;padding-top:4px}
  #edits td:last-child::before {display:none}
  #edits .entry {padding:3px 5px}
  #edits td .pick {min-height:22px;padding:1px 4px;font-size:13px}
  .paper {padding:11px 9px}
  #detail .entry,#detail .pick,#detail td,#detail th,#scores td,#scores th {font-size:12px}
  #detail .pick {padding-inline:2px}
  #cases th,#cases td {min-width:66px}
  #cases th:first-child {min-width:90px;max-width:112px}
  #search {width:109px}
}
@media(max-width:365px) {
  .brand svg {display:none}
  .actions .buttons button {padding-inline:4px;font-size:11px}
  #edits .pick {font-size:12px}
  #edits td::before {font-size:10px}
  #min-gain {max-width:54px}
}
@media(forced-colors:active) {
  button[aria-pressed=true] {outline:2px solid currentColor;outline-offset:-4px}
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
                   'detail','scores','explain','save-status']) $(id).replaceChildren();
  $('cases').tHead.replaceChildren();
  $('cases').tBodies[0].replaceChildren();
  shown=[];selected=-1;filter='all';page=0;edit=0;
}
function forgetJob() {
  ++epoch;busy=false;job=null;example=null;
  forgetDisplay();problem();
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
  $('status').textContent='Choose all three inputs or load an example.';
  refreshSlots();
}
function stage(side,list) {
  const chosen=Array.from(list);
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
    eligible.length===1?passNames[0]+' qualifies':'Each qualifies separately · '+passNames.join(', ');
  $('total').textContent=eligible.length+' of '+job.edits.length+(eligible.length===1?' qualifies':' qualify')+' · Minimum +'+minimum;
  let why;
  if(eligible.length) {
    why='Each passing edit gains at least '+minimum+' net on targets without losing a protected hit.';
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
function focusEdit() {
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
  window.addEventListener('pagehide',clearAll);
  window.addEventListener('pageshow',e=>{if(e.persisted) clearAll();});
  loadDemo(0);
}
init();
"""
