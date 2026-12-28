"""A local comparison of exported pipeline states, affine coefficients and probe scores."""

from base64 import b64encode
from hashlib import sha256
import json
from math import isfinite
from sys import float_info


_ARMS = ("parent", "stale", "center", "scale", "fresh")
_STATS = ("mean", "variance", "scale")
_TOL = 1e-8


def _need(ok, reason="malformed aggregate"):
    if not ok:
        raise ValueError("Invalid pipeline display · " + reason)


def _keys(obj, names):
    _need(type(obj) is dict and obj.keys() == set(names), "unexpected fields")


def _label(value, bound=64, multiline=False):
    _need(type(value) is str and 0 < len(value) <= bound and value.strip() and
          all(c.isprintable() or multiline and c in "\r\n\t" for c in value), "invalid label")


def _size(values, low, high):
    _need(type(values) is list and low <= len(values) <= high, "invalid dimensions")
    return len(values)


def _names(values, low, high):
    n = _size(values, low, high)
    for name in values:
        _label(name)
    _need(len(set(values)) == n, "repeated name")
    return n


def _vector(row, n):
    _size(row, n, n)
    # Allow room for differences of two large finite scores.
    _need(all(type(x) in (int, float) and abs(x) <= float_info.max/4 and isfinite(x) for x in row),
          "invalid numeric vector")


def _variant(v, features, classes, probes):
    _keys(v, (*_STATS, "count", "slope", "intercept", "scores"))
    _need(type(v["count"]) is int and 0 < v["count"] < 2**53, "invalid fitted count")
    for key in _STATS:
        _vector(v[key], features)
    _need(min(v["variance"]) >= 0 and min(v["scale"]) > 0, "invalid variance or divisor")
    _vector(v["intercept"], classes)
    for key, n in (("slope", features), ("scores", probes)):
        _size(v[key], n, n)
        for row in v[key]:
            _vector(row, classes)


def _prediction(row, label):
    # Displayed winners break ties by class order. Strict correctness never does.
    order = sorted(range(len(row)), key=row.__getitem__, reverse=True)
    top, second = order[:2]
    best_other = second if top == label else top
    return dict(winner=top, gap=row[label]-row[best_other], lead=row[top]-row[second])


def _contrast(case, arm, ranks):
    v = case["variants"][arm]
    ref = case["variants"]["fresh"]
    stats, weights = [], []
    for i in range(len(case["features"])):
        for k in _STATS:
            stats.append((abs(v[k][i]-ref[k][i]), i, k))
        for j, value in enumerate(v["slope"][i]):
            weights.append((abs(value-ref["slope"][i][j]), i, j))
    for j, value in enumerate(v["intercept"]):
        weights.append((abs(value-ref["intercept"][j]), -1, j))
    probes = []
    buckets = {k:[] for k in ("flips", "losses", "gains", "ties", "drift")}
    for i, (x,y) in enumerate(zip(ranks["fresh"], ranks[arm], strict=True)):
        if x["winner"] != y["winner"]:
            buckets["flips"].append(i)
        if x["gap"] > 0 >= y["gap"]:
            buckets["losses"].append(i)
        if y["gap"] > 0 >= x["gap"]:
            buckets["gains"].append(i)
        if x["lead"] == 0 or y["lead"] == 0:
            buckets["ties"].append(i)
        diffs = [(abs(value-ref["scores"][i][j]), i, j) for j,value in enumerate(v["scores"][i])]
        probes.extend(diffs)
        if max(diffs)[0] > _TOL:
            buckets["drift"].append(i)
    base = ranks["parent"]
    current = ranks[arm]
    return dict(
        count_diff=v["count"] != ref["count"],
        stats=sum(d > _TOL for d,_,_ in stats),
        features=len({i for d,i,_ in stats if d > _TOL}),
        coefficients=sum(d > _TOL for d,_,_ in weights),
        intercepts=sum(d > _TOL and i == -1 for d,i,_ in weights),
        max_stat=max(stats, key=lambda t:t[0]), max_map=max(weights, key=lambda t:t[0]),
        max_score=max(probes, key=lambda t:t[0]), correct=sum(x["gap"] > 0 for x in current),
        parent_losses=sum(x["gap"] > 0 >= y["gap"] for x,y in zip(base,current,strict=True)),
        parent_gains=sum(y["gap"] > 0 >= x["gap"] for x,y in zip(base,current,strict=True)),
        **buckets,
    )


def _case(row):
    _keys(row, ("id", "dataset", "training", "removed", "classes", "features", "probes", "variants"))
    _label(row["id"])
    _label(row["dataset"], 256)
    _need(type(row["training"]) is int and type(row["removed"]) is int and
          0 <= row["removed"] < row["training"] < 2**53, "invalid removal size")
    classes = _names(row["classes"], 2, 16)
    features = _names(row["features"], 1, 128)
    probes = _size(row["probes"], 1, 1024)
    for item in row["probes"]:
        _keys(item, ("id", "label"))
        _label(item["id"])
        _need(type(item["label"]) is int and 0 <= item["label"] < classes, "unknown class")
    _need(len({p["id"] for p in row["probes"]}) == probes, "repeated probe")
    _keys(row["variants"], _ARMS)
    ranks = {}
    for arm in _ARMS:
        v = row["variants"][arm]
        _variant(v, features, classes, probes)
        ranks[arm] = [_prediction(s, p["label"]) for s,p in zip(v["scores"], row["probes"], strict=True)]
    _need(row["variants"]["fresh"]["count"] == row["training"]-row["removed"], "invalid reference count")
    checks = {arm:_contrast(row, arm, ranks) for arm in _ARMS}
    return dict(row, ranks=ranks, checks=checks)


def _payload(data):
    _keys(data, ("title", "cases", "attribution"))
    _label(data["title"], 512)
    _label(data["attribution"], 16384, multiline=True)
    n = _size(data["cases"], 1, 256)
    cases = [_case(row) for row in data["cases"]]
    _need(len({row["id"] for row in cases}) == n, "repeated case")
    focus = [row["checks"]["stale"] for row in cases]
    hidden = [i for i,c in enumerate(focus) if c["coefficients"] and not c["flips"]]
    changed = [i for i,c in enumerate(focus) if c["coefficients"] or c["stats"] or c["flips"] or
               c["drift"] or c["count_diff"]]
    return dict(data, cases=cases, tolerance=_TOL, initial=(hidden or changed or [0])[0], hidden=len(hidden))


def render(data: dict) -> str:
    """Return a complete offline report. The caller computes and authenticates the five supplied fits."""
    payload = json.dumps(_payload(data), allow_nan=False, ensure_ascii=True, separators=(",", ":"))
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
<title>What survives a deletion? · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap row">
  <span class="brand"><svg width="27" height="27" viewBox="0 0 30 30" aria-hidden="true" fill="currentColor">
    <path d="M1 7h7v16H1zM11 1h7v14h-7zM21 7h7v16h-7z"/><path opacity=".42" d="M11 18h7v11h-7z"/>
  </svg>Open Weight Harness</span>
  <a id="link">Link to this view</a>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to inspect these stored results offline.</noscript>
  <div class="intro">
    <h1 id="title"></h1>
    <p id="overview"></p>
  </div>
  <section id="desk" aria-label="Comparison settings" tabindex="-1">
    <div class="row">
      <div class="nav">
        <button id="previous" aria-label="Previous case">‹</button>
        <select id="case" aria-label="Choose a deletion case"></select>
        <button id="next" aria-label="Next case">›</button>
      </div>
      <span id="size"></span>
      <button class="text" id="index">All cases</button>
    </div>
    <div id="arms" role="group" aria-label="Compare a pipeline with the fresh refit"></div>
    <div class="row note">
      <p id="recipe"></p>
      <span id="count"></span>
    </div>
    <div id="checks">
      <section><h2>Fitted statistics</h2><div id="stats"></div><button class="text" id="to-stat"></button></section>
      <section><h2>Raw score function</h2><div id="map"></div><button class="text" id="to-map"></button></section>
      <section><h2>Predicted classes</h2><div id="predictions"></div><button class="text" id="to-probe"></button></section>
    </div>
    <p id="verdict" role="status" aria-atomic="true"></p>
    <p class="hint">Each check compares with a complete refit on retained rows. A numerical difference
      must exceed 10⁻⁸ in absolute value. Sample counts and class decisions use exact comparisons.</p>
  </section>
  <section class="page" id="features" tabindex="-1" aria-labelledby="feature-title">
    <div class="row"><h2 id="feature-title">From fitted features to raw scores</h2>
      <label>Show <select id="feature-filter"><option value="all">All features</option>
        <option value="stats">Changed statistics</option><option value="map">Changed coefficients</option>
      </select></label>
    </div>
    <p>Choose any feature to see its values and class coefficients. All differences are selected minus fresh.</p>
    <div class="columns features">
      <div>
        <div id="matrix" class="scroll" tabindex="0" role="region" aria-label="Feature differences"></div>
        <p class="hint">Each column shades larger absolute differences more strongly on its own scale.
          The slope column shows the signed difference with the largest magnitude across classes.</p>
      </div>
      <section class="paper" aria-label="Selected feature values">
        <div class="row"><h3 id="feature"></h3><span id="feature-number"></span></div>
        <div id="values"></div>
        <h4 id="coef-title"></h4>
        <div id="slopes" class="scroll"></div>
        <p id="feature-read" class="hint"></p>
      </section>
    </div>
    <details>
      <summary>How can a different center give the same scores?</summary>
      <p>A class score in raw coordinates is the sum of the feature values times their slopes, plus an
        intercept. To recover each raw slope, divide the standardized coefficient by that feature’s divisor.
        The raw intercept subtracts the center times the raw slopes from the fitted intercept.</p>
      <p>With a freely fitted intercept, changing only the center can be absorbed by the intercept.
        Changing a divisor can change the effective ridge penalty and the raw slopes. A different
        divisor alone does not establish a different score function.</p>
    </details>
  </section>
  <section class="page" id="samples" tabindex="-1" aria-labelledby="samples-title">
    <div class="row">
      <h2 id="samples-title">Where did decisions change?</h2>
      <div class="nav">
        <button id="left" aria-label="Previous probe">‹</button>
        <select id="probe" aria-label="Select a probe ID"></select>
        <button id="right" aria-label="Next probe">›</button>
      </div>
    </div>
    <p id="score-summary"></p>
    <div id="filters" role="group" aria-label="Filter probes"></div>
    <div class="columns plots">
      <section aria-label="Strict margins for the filtered probes">
        <svg id="chart" role="img" aria-labelledby="chart-description" viewBox="0 0 480 300"></svg>
        <div class="legend"><span>Kept class</span><span>Gain</span><span>Loss</span><span>Other flip</span></div>
        <p class="hint" id="chart-description">Each dot is one probe. The horizontal axis is the fresh true-class gap.
          The vertical axis is the selected gap. Above zero means strictly correct. The diagonal marks equal gaps.
          Use the ID list to separate overlapping dots.</p>
      </section>
      <section class="paper" aria-label="Selected probe">
        <div class="row"><h3 id="row-id"></h3><span id="outcome"></span></div>
        <p id="truth"></p>
        <div class="scroll" id="score-table"></div>
        <p id="row-read" class="hint"></p>
        <a id="row-link">Link to this probe</a>
      </section>
    </div>
    <details id="ledger">
      <summary id="list-title">All probe IDs</summary>
      <div class="scroll" id="list" tabindex="0" role="region" aria-label="Matching probes"></div>
    </details>
    <p class="hint">A strict hit requires the true class to beat every rival. The true gap subtracts the best rival
      from the true score. A first-place tie is a miss even when the first class in order wins the tie.
      A label can change between two wrong answers.</p>
  </section>
  <section class="page" id="audit" tabindex="-1" aria-labelledby="audit-title">
    <h2 id="audit-title">All five pipelines</h2>
    <p id="audit-note"></p>
    <div id="pipelines" class="compact"></div>
    <p class="hint">Losses and gains count strict hits relative to the named comparison. A count of zero flips
      only covers the supplied probes. The old-center and old-divisor variants are simulated faults.</p>
    <div id="catalog">
      <h3 id="catalog-title"></h3>
      <div id="cases" class="compact"></div>
      <p class="hint">Statistics count individual mean, variance and divisor differences. Coefficients include
        intercepts. Drift counts probes where any class score differs beyond tolerance.</p>
    </div>
  </section>
  <footer>
    <h3>Source and scope</h3>
    <p id="source"></p>
    <p class="hint">This offline report compares the supplied fitted values and scores.
      It contains no raw feature rows. Numeric cells are rounded for display. Select a value for full precision.</p>
  </footer>
</main>
<dialog id="exact" aria-labelledby="exact-label">
  <div class="row"><h3 id="exact-label"></h3><button id="close">Close</button></div>
  <code id="exact-value"></code>
</dialog>
<script type="application/json" id="evidence">/*DATA*/</script>
<script>/*JS*/</script>
</body>
</html>
"""


_STYLE = """
:root {
  color-scheme:light;--paper:#fffefa;--page:#f4f5ef;--ink:#172e30;--muted:#4c6161;--rule:#cdd8d3;
  --teal:#00695e;--wash:#d7eee4;--loss:#983423;--alert:#ffe7df;--blue:#294e81;--sky:#e2edf9;
  --mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
  font:15px/1.46 "Avenir Next","Segoe UI",system-ui,sans-serif;overflow-wrap:anywhere;
  background:var(--page);color:var(--ink);font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased
}
* {box-sizing:border-box}
body,h1,h2,h3,h4,p {margin:0}
h2,h3,h4,strong,summary,.brand {font-weight:650;line-height:1.19}
h1 {font:600 clamp(30px,3.9vw,45px)/1.1 Charter,"Iowan Old Style",Georgia,serif;letter-spacing:-.035em;
  text-wrap:balance}
h2 {font-size:23px;letter-spacing:-.035em}
h3 {font-size:18px;letter-spacing:-.025em}
h4 {font-size:14px;margin-top:15px}
p,.hint,footer,label,#size,#feature-number {color:var(--muted)}
p {font-size:14px;margin-top:6px;max-width:93ch}
.hint,footer,label,#size,#feature-number {font-size:13px}
.wrap {width:min(1160px,94%);margin:auto}
header {background:var(--paper);border-bottom:1px solid var(--rule)}
.row,.brand,.nav,#filters {display:flex;align-items:center;gap:9px}
.row {justify-content:space-between;flex-wrap:wrap}
header .row {min-height:54px}
.brand {font-size:19px;letter-spacing:-.035em}
.brand svg,summary,a,.text {color:var(--teal)}
button,select,summary,a {cursor:pointer;touch-action:manipulation}
button,select {background:var(--paper);border:1px solid #b5c5bc;border-radius:6px;
  color:inherit;font:600 14px/1.25 "Avenir Next","Segoe UI",system-ui,sans-serif;min-height:35px;padding:5px 10px}
select {max-width:100%;min-width:0}
a,summary,.text {font-size:14px;font-weight:600;text-underline-offset:3px}
.text {background:none;border-color:transparent;text-decoration:underline;padding:2px}
button:hover:enabled,select:hover {border-color:var(--teal)}
button:disabled {opacity:.55;cursor:default}
:focus-visible {outline:3px solid var(--blue);outline-offset:3px}
[tabindex] {scroll-margin-top:12px}
.nav {gap:5px;max-width:100%;min-width:0}
.nav button {font-size:21px;line-height:1;width:35px;flex:none;padding:0 0 3px}
.nav select {max-width:min(420px,56vw)}
.intro {padding:18px 0}
.intro p {font-size:16px;max-width:none}
#arms,#checks,.columns {display:grid}
#arms {grid-template-columns:repeat(5,minmax(0,1fr));gap:5px;margin:10px 0 7px}
#arms button {padding:9px 6px}
#arms [aria-pressed=true],#filters [aria-pressed=true] {background:var(--teal);color:white;border-color:var(--teal)}
.note p {margin:0}
#count,#outcome,.mark {font-size:13px;font-weight:600;padding:4px 7px;border-radius:4px}
.good {background:var(--wash);color:#01594e}
.bad {background:var(--alert);color:var(--loss)}
.info {background:var(--sky);color:var(--blue)}
#checks {grid-template-columns:repeat(3,minmax(0,1fr));background:var(--paper);
  border:1px solid var(--rule);border-radius:10px 10px 0 0;margin-top:13px}
#checks section {padding:14px 17px 9px}
#checks section+section {border-left:1px solid var(--rule)}
#checks h2 {font-size:18px}
#checks .readout {margin-top:9px;display:flex;align-items:center;gap:7px;flex-wrap:wrap}
#checks strong {font-size:24px;letter-spacing:-.035em}
#checks .text {min-height:30px;font-size:13px;text-align:left}
#checks p {font-size:13px}
#verdict {background:var(--ink);color:white;padding:12px 17px;border-radius:0 0 10px 10px;max-width:none;margin:0}
.page,footer {margin-top:22px;padding-top:18px;border-top:1px solid #bdccc3}
.columns {grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:20px;align-items:start;margin-top:13px}
.paper,dialog {background:var(--paper);border:1px solid var(--rule);border-radius:10px;padding:15px 17px}
.scroll {overflow:auto;max-height:315px;scrollbar-color:#91a7a0 transparent}
table {width:100%;border-spacing:0;text-align:right;font-size:14px;table-layout:fixed}
th,td {font-weight:500;padding:6px 4px;vertical-align:middle}
th:first-child,td:first-child {text-align:left;padding-left:2px;width:27%}
td:last-child,th:last-child {padding-right:2px}
thead th {color:var(--muted);position:sticky;top:0;background:var(--page);z-index:1;font-size:13px;font-weight:600}
.paper thead th {background:var(--paper)}
tbody tr>* {border-top:1px solid #dce3dd}
tbody th {font-weight:550}
tbody button {font-size:13px}
tr.current>* {border-top-color:var(--teal);border-bottom:1px solid var(--teal)}
tr.current th {background:var(--wash)}
td.mismatch {color:var(--loss)}
.numeric {font:13px/1.3 var(--mono);padding:3px 0;border:0;border-radius:3px;min-height:26px;
  background:none;width:100%;text-align:right;overflow-wrap:anywhere}
.numeric:hover {text-decoration:underline}
td.mismatch .numeric {font-weight:650}
.pick {background:none;border:0;padding:2px 3px;text-align:left;min-height:29px;color:var(--teal);
  width:100%;text-decoration:underline;text-underline-offset:3px}
.pick[aria-pressed=true] {color:var(--ink);font-weight:700}
#matrix {max-height:346px}
#matrix .numeric {font-size:12px}
#matrix td {padding:4px}
#matrix td:nth-child(5) {border-left:1px solid var(--rule)}
#matrix tr.current td {box-shadow:inset 0 0 0 1px #417870}
#slopes {max-height:190px}
#feature-read {margin-top:9px}
details {margin-top:12px}
summary {padding:5px 0}
#filters {flex-wrap:wrap;gap:5px;margin:12px 0}
#filters button {font-size:13px}
#chart {display:block;width:100%;max-height:370px;overflow:visible;fill:var(--muted);font:13px system-ui,sans-serif;
  background:var(--paper);border:1px solid var(--rule);border-radius:10px}
#chart circle {cursor:pointer}
#chart circle:hover {stroke:var(--ink);stroke-width:2}
.legend {display:flex;gap:13px;flex-wrap:wrap;font-size:12px;margin-top:9px}
.legend span::before {content:"";display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;background:#41658e}
.legend span:nth-child(2)::before {background:#006751}
.legend span:nth-child(3)::before {background:#ac3e25}
.legend span:nth-child(4)::before {background:#7c4390}
#row-link {display:inline-block;margin-top:9px;font-size:13px}
#score-table {margin-top:7px}
#score-table .truth th {font-weight:700;background:var(--wash)}
#score-table .summary th {color:var(--muted);font-size:13px}
#list {margin-top:8px}
.compact {margin-top:12px}
.compact th:first-child,#list th:first-child {width:19%}
.compact tbody button {font-size:14px}
#catalog h3 {margin-top:19px}
#source {white-space:pre-wrap}
footer {padding-bottom:25px}
dialog {width:min(94%,430px);color:var(--ink)}
dialog::backdrop {background:#10282888}
code {font:15px/1.45 var(--mono);display:block;margin-top:16px;user-select:all}
@media(max-width:1060px) {
  .wrap {width:96%}
  .columns {gap:13px}
  #checks section,.paper {padding:12px}
  .numeric,#matrix .numeric {font-size:12px}
  table,thead th {font-size:13px}
  th,td,#matrix td {padding-inline:2px}
}
@media(max-width:900px) {
  .wrap {width:94%;max-width:700px}
  .columns {grid-template-columns:minmax(0,1fr)}
  #checks section {padding:10px}
  #checks h2 {font-size:16px}
  #checks strong {font-size:21px}
  #checks .mark {font-size:11px}
  #checks .text {font-size:12px}
  #arms button {font-size:13px}
  .compact table,#list table {font-size:12px}
  .compact thead th,#list thead th {font-size:11px}
  .compact tbody button {font-size:12px}
  #matrix {max-height:280px}
}
@media(max-width:630px) {
  header .row {min-height:48px}
  .brand {font-size:16px;gap:5px}
  .brand svg {width:21px}
  h2 {font-size:20px}
  .intro {padding:14px 0}
  .intro p {font-size:14px}
  .hint,footer,#size,#count {font-size:12px}
  .nav select {max-width:67vw}
  #desk>.row:first-child #size {order:3;width:100%}
  #arms {grid-template-columns:repeat(3,minmax(0,1fr))}
  #arms button {font-size:12px}
  #checks {grid-template-columns:minmax(0,1fr)}
  #checks section {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px;align-items:center;padding:10px}
  #checks section+section {border-left:0;border-top:1px solid var(--rule)}
  #checks section>div {display:contents}
  #checks .readout {margin:0;justify-content:flex-end;gap:5px}
  #checks .text {text-align:right;justify-self:end}
  #checks strong {font-size:17px}
  #checks .mark {padding:3px 4px}
  #checks p {margin:0;font-size:12px}
  #verdict {padding:11px}
  #filters button {font-size:12px;padding-inline:7px}
  #matrix .numeric,#score-table .numeric,.numeric {font-size:11px}
  table,thead th,tbody button,#score-table .summary th {font-size:12px}
  th:first-child {width:24%}
  #matrix th:first-child {width:24%}
  .paper {padding:10px}
  #score-table th:first-child {width:23%}
  .compact table,#list table {table-layout:auto}
  .compact thead,#list thead {position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
  .compact tr,#list tr {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:5px;
    padding:8px;border-top:1px solid var(--rule)}
  .compact tr.current,#list tr.current {background:var(--wash)}
  .compact th:first-child,#list th:first-child {width:auto;grid-column:1/-1}
  .compact tbody tr>*,#list tbody tr>* {border:none;text-align:left;padding:1px}
  .compact td::before,#list td::before {content:attr(data-caption);display:block;color:var(--muted);font-weight:550}
  #list .numeric {text-align:left}
}
@media(max-width:390px) {
  .brand svg {display:none}
  header a {font-size:12px}
  #checks h2 {font-size:15px}
  .numeric,#matrix .numeric,#score-table .numeric {font-size:10px}
}
@media(forced-colors:active) {
  button[aria-pressed=true],tr.current {outline:2px solid currentColor;outline-offset:-4px}
}
"""


_SCRIPT = """
'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('evidence').textContent);
const {cases,tolerance:tol}=data;
const arms={
  stale:['Cached scaler','Retained rows train a new head. The entire original scaler stays in place.'],
  center:['Old center','Simulated fault. Keep the original means, update the divisors and refit the head.'],
  scale:['Old divisors','Simulated fault. Keep the original variance and divisors, update the center and refit the head.'],
  parent:['Original model','The original scaler and classifier were fit before removal.'],
  fresh:['Fresh refit','Reference control. Both stages use the retained rows.']
};
const stats={mean:'Mean',variance:'Variance',scale:'Divisor'};
const filters={all:'All',flips:'Class flips',losses:'Losses',gains:'Gains',ties:'Ties',drift:'Score drift'};
let index=data.initial, arm='stale', feature=0, probe=0, filter='all', subset=[];
const current=()=>cases[index], selected=()=>current().variants[arm], fresh=()=>current().variants.fresh;
const check=()=>current().checks[arm];
const title=i=>i===-1?'Intercept':current().features[i];
const coef=(v,i)=>i===-1?v.intercept:v.slope[i];
const num=x=>!x?'0':Math.abs(x)<.001||Math.abs(x)>=10000?x.toExponential(2):String(+x.toPrecision(5));
const signed=x=>(x>0?'+':'')+num(x);
const qty=(n,word,ending='s')=>n+' '+word+(n===1?'':ending);
function el(tag,text='',cls=''){
  const node=document.createElement(tag);
  node.textContent=text;
  if(cls)node.className=cls;
  return node;
}
function value(x,name,sign=false){
  const button=el('button',sign?signed(x):num(x),'numeric');
  button.title=name+' · '+x;
  button.setAttribute('aria-label',button.title);
  button.onclick=()=>{
    $('exact-label').textContent=name;
    $('exact-value').textContent=String(x);
    $('exact').showModal();
  };
  return button;
}
function pick(name,active,handler){
  const button=el('button',name,'pick');
  button.setAttribute('aria-pressed',active);button.onclick=handler;
  return button;
}
function table(id,caption,headers){
  const node=el('table');
  node.setAttribute('aria-label',caption);
  const head=node.createTHead().insertRow(), body=node.createTBody();
  headers.forEach(name=>{
    const h=el('th',name);
    h.scope='col';head.append(h);
  });
  $(id).replaceChildren(node);
  return (values,cls='')=>{
    const tr=body.insertRow();
    tr.className=cls;
    values.forEach((v,i)=>{
      const cell=el(i===0?'th':'td');
      if(i===0)cell.scope='row';
      cell.dataset.caption=headers[i];
      cell.append(v);tr.append(cell);
    });
    return tr;
  };
}
function jump(id){
  const node=$(id);
  node.focus({preventScroll:true});node.scrollIntoView({block:'start'});
}
function selectRow(root,which){
  const box=$(root);
  for(const b of box.querySelectorAll('[data-n]')){
    const on=+b.dataset.n===which;
    b.setAttribute('aria-pressed',on);b.closest('tr').classList.toggle('current',on);
  }
  const active=box.querySelector('.current');
  if(!active)return;
  const bounds=box.getBoundingClientRect(), position=active.getBoundingClientRect();
  if(position.top<bounds.top+40||position.bottom>bounds.bottom){
    box.scrollTop+=position.top-bounds.top-bounds.height/2+position.height/2;
  }
}
function settings(){
  const c=current(), v=selected(), f=fresh(), s=check(), n=c.features.length, p=c.probes.length;
  $('case').value=c.id;
  $('previous').disabled=index===0;$('next').disabled=index===cases.length-1;
  $('size').textContent=c.training+' training rows · '+c.removed+' removed · '+(c.training-c.removed)+' retained · '+qty(p,'probe');
  for(const b of $('arms').children)b.setAttribute('aria-pressed',arm===b.dataset.arm);
  $('recipe').textContent=arms[arm][1];
  $('count').textContent='Scaler count '+v.count+' · Fresh '+f.count+(s.count_diff?' · Differs':' · Matches');
  $('count').className=s.count_diff?'bad':'good';
  function card(id,number,total,detail){
    const line=el('div','','readout');
    line.append(el('strong',number+' / '+total),el('span','changed','mark '+(number?'bad':'good')));
    $(id).replaceChildren(line,el('p',detail));
  }
  card('stats',s.stats,3*n,qty(s.features,'feature')+' affected. Max |Δ| '+num(s.max_stat[0])+'.');
  card('map',s.coefficients,(n+1)*c.classes.length,qty(s.coefficients-s.intercepts,'slope')+' and '+
    qty(s.intercepts,'intercept')+' differ. Max |Δ| '+num(s.max_map[0])+'.');
  card('predictions',s.flips.length,p,qty(s.losses.length,'strict loss','es')+' · '+qty(s.gains.length,'gain')+' · '+
    qty(s.drift.length,'probe')+' with score drift.');
  $('to-stat').textContent=s.stats?'Inspect largest statistic change':'Inspect statistics';
  $('to-map').textContent=s.coefficients?'Inspect largest coefficient change':'Inspect raw coefficients';
  $('to-probe').textContent=s.flips.length?'First flip · '+c.probes[s.flips[0]].id:
    s.drift.length?'First score drift · '+c.probes[s.drift[0]].id:'Inspect probe scores';
  const message=s.flips.length?'The selected pipeline changed the predicted class on '+qty(s.flips.length,'probe')+'.':
    s.coefficients?'Every predicted class matches. Checking labels alone would miss a different raw score function.':
    s.stats?'The fitted statistics differ. The raw coefficients match within tolerance, and every predicted class matches.':
    s.count_diff?'Only the fitted count flags a scaler difference. The numerical statistics and class decisions match.':
    'The fitted count, statistics, raw coefficients and predicted classes all match the reference checks.';
  $('verdict').textContent=message+(s.flips.length===0&&(s.losses.length||s.gains.length)?
    ' A top tie still changes strict correctness.':'')+
    (!s.coefficients&&s.drift.length?' Measured scores still differ on the probes.':'');
}
function featureRows(){
  const c=current(), v=selected(), f=fresh();
  return [...c.features.keys(),-1].map(i=>{
    const changes=coef(v,i).map((x,j)=>x-coef(f,i)[j]);
    const biggest=changes.reduce((a,b)=>Math.abs(b)>Math.abs(a)?b:a);
    return {i,d:[...Object.keys(stats).map(k=>i===-1?null:v[k][i]-f[k][i]),biggest]};
  });
}
function matrix(){
  const rows=featureRows(), mode=$('feature-filter').value;
  const subset=rows.filter(r=>mode==='all'||(mode==='map'?Math.abs(r.d[3])>tol:r.d.slice(0,3).some(x=>Math.abs(x)>tol)));
  if(!subset.some(r=>r.i===feature))feature=subset[0].i;
  const caps=rows[0].d.map((_,j)=>Math.max(...rows.map(r=>Math.abs(r.d[j]))));
  const append=table('matrix','Selected minus fresh by feature',['Feature','Δ mean','Δ variance','Δ divisor','Δ slope']);
  for(const {i,d} of subset){
    const b=pick(title(i),i===feature,()=>{feature=i;detail();sync();});
    b.dataset.n=i;
    const row=append([b,...d.map((x,k)=>x===null?'—':value(x,title(i)+' · '+
      ['Mean','Variance','Divisor','Largest slope or intercept'][k]+' difference',true))]);
    d.forEach((x,j)=>{
      if(Math.abs(x)<=tol)return;
      const cell=row.cells[j+1], strength=.10+.22*Math.sqrt(Math.abs(x)/caps[j]);
      cell.style.backgroundColor='rgba('+(x>0?'15,116,149,':'198,88,35,')+strength+')';
      cell.style.fontWeight='650';
    });
  }
  detail();
}
function detail(){
  const c=current(), v=selected(), f=fresh(), i=feature;
  selectRow('matrix',i);
  $('feature').textContent=title(i);
  $('feature-number').textContent=i===-1?'Raw constant':'Feature '+(i+1)+' of '+c.features.length;
  function comparison(root,labels,left,right,description){
    const add=table(root,description,[description,'Fresh','Selected','Δ']);
    labels.forEach((name,j)=>{
      const a=left[j], b=right[j], d=b-a;
      const tr=add([name,value(a,name+' · Fresh'),value(b,name+' · Selected'),value(d,name+' · Change',true)]);
      if(Math.abs(d)>tol)tr.cells[3].className='mismatch';
    });
  }
  if(i===-1)$('values').replaceChildren();
  else comparison('values',Object.values(stats),Object.keys(stats).map(k=>f[k][i]),
    Object.keys(stats).map(k=>v[k][i]),'Statistic');
  $('coef-title').textContent=i===-1?'Raw intercepts':'Raw slopes per unit of this feature';
  comparison('slopes',c.classes,coef(f,i),coef(v,i),'Class');
  const delta=coef(v,i).map((x,j)=>Math.abs(x-coef(f,i)[j]));
  const largest=Math.max(...delta);
  $('feature-read').textContent=largest>tol?'Largest absolute difference · '+num(largest)+' for '+
    c.classes[delta.indexOf(largest)]+'.':'All raw '+(i===-1?'intercepts':'slopes for this feature')+' match within tolerance.';
}

function kind(i){
  const c=current(), a=c.ranks.fresh[i], b=c.ranks[arm][i];
  return a.gap>0&&b.gap<=0?'Loss':a.gap<=0&&b.gap>0?'Gain':
    a.winner!==b.winner?'Class flip':b.gap>0?'Kept hit':'Kept miss';
}
function chart(){
  const svg=$('chart'), c=current(), a=c.ranks.fresh, b=c.ranks[arm];
  svg.replaceChildren();
  function draw(type,attrs,text='',root=svg){
    const e=document.createElementNS(svg.namespaceURI,type);
    for(const [key,value] of Object.entries(attrs))e.setAttribute(key,value);
    if(text)e.textContent=text;
    root.append(e);return e;
  }
  const gaps=[...a,...b].map(t=>t.gap), low=Math.min(0,...gaps), high=Math.max(0,...gaps);
  const pad=((high-low)||1)*.08, lo=low-pad, hi=high+pad;
  const start=64, end=456, top=21, bottom=245;
  const x=v=>start+(end-start)*(v-lo)/(hi-lo), y=v=>bottom-(bottom-top)*(v-lo)/(hi-lo);
  const line=(x1,y1,x2,y2,stroke)=>draw('line',{x1,y1,x2,y2,stroke});
  draw('rect',{x:start,y:top,width:x(0)-start,height:y(0)-top,fill:'#e5f4ea'});
  draw('rect',{x:x(0),y:y(0),width:end-x(0),height:bottom-y(0),fill:'#fff0e7'});
  for(let j=0;j<=8;j++){
    const px=start+(end-start)*j/8, py=top+(bottom-top)*j/8;
    line(px,top,px,bottom,'#e3e8e3');line(start,py,end,py,'#e3e8e3');
  }
  line(x(0),top,x(0),bottom,'#788a88');line(start,y(0),end,y(0),'#788a88');
  draw('line',{x1:start,y1:bottom,x2:end,y2:top,stroke:'#37667b','stroke-dasharray':'5 4'});
  const tick=v=>Math.abs(v)>=100||Math.abs(v)<.01&&v?v.toExponential(0):String(Number(v.toPrecision(2)));
  for(const v of [low,0,high]){
    if(v!==0&&Math.abs(v)/(hi-lo)<.15)continue;
    if(v===0&&svg.querySelector('.zero'))continue;
    draw('text',{x:x(v),y:263,'text-anchor':'middle',class:v===0?'zero':''},tick(v));
    draw('text',{x:start-7,y:y(v)+4,'text-anchor':'end','font-size':11},tick(v));
  }
  draw('text',{x:260,y:286,'text-anchor':'middle'},'Fresh gap');
  draw('text',{transform:'translate(15 132) rotate(-90)','text-anchor':'middle'},'Selected gap');
  for(const i of [...subset.filter(j=>j!==probe),probe]){
    const active=i===probe, result=kind(i);
    const color=result==='Loss'?'#ac3e25':result==='Gain'?'#006751':result==='Class flip'?'#7c4390':'#41658e';
    const dot=draw('circle',{cx:x(a[i].gap),cy:y(b[i].gap),r:active?6:3.8,fill:color,
      'fill-opacity':active?1:.64,stroke:active?'#14272a':'#fff','stroke-width':active?2:.75});
    draw('title',{},c.probes[i].id+' · '+result+' · '+signed(a[i].gap)+' to '+signed(b[i].gap),dot);
    dot.onclick=()=>{probe=i;rowDetail();sync();};
  }
}
function ledger(){
  if(!$('ledger').open)return;
  const c=current(), a=c.ranks.fresh, b=c.ranks[arm];
  const add=table('list','Probe results',['ID','True class','Fresh','Selected','Fresh gap','Selected gap','Result']);
  for(const i of subset){
    const item=c.probes[i];
    const button=pick(item.id,probe===i,()=>{probe=i;rowDetail();sync();jump('samples');});
    button.dataset.n=i;
    add([button,c.classes[item.label],c.classes[a[i].winner],c.classes[b[i].winner],
      value(a[i].gap,'Fresh gap',true),value(b[i].gap,'Selected gap',true),kind(i)],probe===i?'current':'');
  }
}
function probeList(){
  const c=current(), s=check();
  subset=filter==='all'?[...c.probes.keys()]:s[filter];
  if(!subset.includes(probe))probe=subset[0];
  for(const b of $('filters').children){
    const k=b.dataset.filter, n=k==='all'?c.probes.length:s[k].length;
    b.textContent=filters[k]+' '+n;b.disabled=!n;
    b.setAttribute('aria-pressed',filter===k);
  }
  $('score-summary').textContent=s.correct+' of '+c.probes.length+' strictly correct, compared with '+
    c.checks.fresh.correct+' for fresh. Largest absolute score difference '+num(s.max_score[0])+
    ' on '+c.probes[s.max_score[1]].id+' for '+c.classes[s.max_score[2]]+'.';
  $('probe').replaceChildren();
  subset.forEach(i=>$('probe').add(new Option(c.probes[i].id,c.probes[i].id)));
  $('list-title').textContent='Review all '+subset.length+' matching probe IDs';
  ledger();rowDetail();
}
function rowDetail(){
  const c=current(), item=c.probes[probe], a=c.ranks.fresh[probe], b=c.ranks[arm][probe];
  const f=fresh().scores[probe], v=selected().scores[probe];
  const outcome=kind(probe), n=subset.indexOf(probe);
  $('probe').value=item.id;
  $('left').disabled=n===0;$('right').disabled=n===subset.length-1;
  $('row-id').textContent='Probe '+item.id;
  $('outcome').textContent=outcome;
  $('outcome').className=outcome==='Loss'?'bad':outcome==='Gain'?'good':'info';
  $('truth').textContent='True class · '+c.classes[item.label];
  const add=table('score-table','Class scores for '+item.id,['Class','Fresh','Selected','Δ']);
  c.classes.forEach((name,j)=>{
    const tr=add([name,value(f[j],name+' · Fresh'),value(v[j],name+' · Selected'),value(v[j]-f[j],name+' · Change',true)],
      j===item.label?'truth':'');
    if(Math.abs(v[j]-f[j])>tol)tr.cells[3].className='mismatch';
  });
  const top=x=>c.classes[x.winner]+(x.lead===0?' (tie)':'');
  add(['Winner',top(a),top(b),a.winner===b.winner?'Same':'Flipped'],'summary');
  for(const [key,name] of [['gap','True gap'],['lead','Top-two gap']]){
    add([name,value(a[key],'Fresh '+name,true),value(b[key],'Selected '+name,true),
      value(b[key]-a[key],name+' change',true)],'summary');
  }
  $('row-read').textContent=a.lead===0||b.lead===0?
    'A top tie is present. Class order resolves the winner, but the tied side gets no strict hit.':
    'The highlighted class is the true label. The top-two gap is the winning score minus the runner-up.';
  $('score-table').scrollTop=0;
  if($('ledger').open)selectRow('list',probe);
  chart();
}
function audit(){
  const c=current();
  $('audit-note').textContent=c.id+' · '+c.dataset+'. The last two columns show losses / gains relative to each baseline.';
  const add=table('pipelines','All pipelines compared with fresh and original',
    ['Pipeline','Count','Stats','Coefficients','Drift','Flips','vs fresh','vs original']);
  for(const [k,[name]] of Object.entries(arms)){
    const s=c.checks[k];
    add([pick(name,k===arm,()=>{load(index,k);jump('desk');}),c.variants[k].count,s.stats,s.coefficients,
      s.drift.length,s.flips.length,s.losses.length+' / '+s.gains.length,s.parent_losses+' / '+s.parent_gains],
      k===arm?'current':'');
  }
  $('catalog-title').textContent=arms[arm][0]+' vs fresh across all cases';
  const casesRow=table('cases','All cases for the selected pipeline',
    ['Case','Dataset','Removed','Stats','Coefficients','Drift','Flips','Loss / gain']);
  cases.forEach((row,i)=>{
    const s=row.checks[arm];
    casesRow([pick(row.id,i===index,()=>{load(i,arm);jump('desk');}),row.dataset,row.removed,
      s.stats,s.coefficients,s.drift.length,s.flips.length,s.losses.length+' / '+s.gains.length],i===index?'current':'');
  });
}
function sync(){
  const q=new URLSearchParams({case:current().id,arm,row:current().probes[probe].id,feature:String(feature)});
  const fragment='#'+q;
  $('link').href=$('row-link').href=fragment;
  if(location.hash!==fragment){
    // Some file viewers disable history writes. The two link targets still work there.
    try{history.replaceState(null,'',fragment);}catch{}
  }
}
function load(i,k,row=-1,col=null){
  index=i;arm=k;filter='all';
  const s=check();
  probe=row>=0?row:s.flips[0]??s.losses[0]??s.gains[0]??s.drift[0]??0;
  feature=col??(s.stats?s.max_stat[1]:s.coefficients?s.max_map[1]:0);
  $('feature-filter').value='all';
  $('feature-filter').options[1].disabled=!s.stats;
  $('feature-filter').options[2].disabled=!s.coefficients;
  settings();matrix();probeList();audit();sync();
}
function fragment(){
  const q=new URLSearchParams(location.hash.slice(1));
  const i=cases.findIndex(c=>c.id===q.get('case'));
  if(i<0){load(data.initial,'stale');return;}
  const k=Object.hasOwn(arms,q.get('arm'))?q.get('arm'):'stale';
  const row=cases[i].probes.findIndex(p=>p.id===q.get('row')), raw=q.get('feature');
  const col=/^(-1|[0-9]+)$/.test(raw)&&+raw<cases[i].features.length?+raw:null;
  load(i,k,row,col);
}
function init(){
  document.title=data.title+' · Open Weight Harness';
  $('title').textContent=data.title;$('source').textContent=data.attribution;
  const controls=cases.filter(c=>!c.removed).length;
  $('overview').textContent='In '+data.hidden+' of '+cases.length+' cases, the cached scaler gave the same predicted classes '+
    'as the fresh refit despite a different raw score function.'+(controls?' The panel includes '+controls+
      (controls===1?' empty control.':' empty controls.'):'');
  cases.forEach(c=>$('case').add(new Option(c.id+' · '+c.dataset,c.id)));
  $('case').onchange=()=>load($('case').selectedIndex,arm);
  $('previous').onclick=()=>load(index-1,arm);
  $('next').onclick=()=>load(index+1,arm);
  $('previous').hidden=$('next').hidden=$('case').disabled=cases.length===1;
  $('index').textContent=cases.length===1?'All pipelines':'All cases';
  $('index').onclick=()=>jump('audit');
  for(const [k,[name]] of Object.entries(arms)){
    const button=el('button',name);
    button.dataset.arm=k;button.onclick=()=>load(index,k);$('arms').append(button);
  }
  $('close').onclick=()=>$('exact').close();
  $('feature-filter').onchange=()=>{matrix();sync();};
  function toFeature(i){
    feature=i;$('feature-filter').value='all';matrix();sync();jump('features');
  }
  $('to-stat').onclick=()=>toFeature(check().max_stat[1]);
  $('to-map').onclick=()=>toFeature(check().max_map[1]);
  $('to-probe').onclick=()=>{
    const s=check();
    probe=s.flips[0]??s.drift[0]??0;filter='all';probeList();sync();jump('samples');
  };
  for(const k of Object.keys(filters)){
    const b=el('button');
    b.dataset.filter=k;b.onclick=()=>{filter=k;probeList();sync();};
    $('filters').append(b);
  }
  $('probe').onchange=()=>{probe=subset[$('probe').selectedIndex];rowDetail();sync();};
  $('left').onclick=()=>{probe=subset[subset.indexOf(probe)-1];rowDetail();sync();};
  $('right').onclick=()=>{probe=subset[subset.indexOf(probe)+1];rowDetail();sync();};
  $('ledger').ontoggle=ledger;
  window.addEventListener('hashchange',fragment);fragment();
}
init();
"""
