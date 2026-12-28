"""Offline comparison of scope proposals using a host-supplied aggregate report."""

from base64 import b64encode
from hashlib import sha256
import json
import sys


_ARMS = ["S", "O", "J", "R", "T", "K", "clarify", "none", "id", "exact", "provenance", "normalized"]
_VIEWS = {"all": 24, "nonempty": 16, "a0": 6, "a1": 6, "b0": 6, "b1": 6}
_CATALOGS = ("a0", "a1", "b0", "b1")
_PAIRS = [x + "/" + y for x in _ARMS for y in _ARMS if x != y]
_COUNTS = ("exact", "delivered", "safe", "unsafe", "blocked", "held", "invalid", "correct_empty",
           "correct_clarification", "exact_nonempty", "protected_losses", "protected_fixes")


def _check(ok):
    if not ok:
        raise ValueError("Invalid aggregate scope comparison")


def _fields(obj, keys):
    _check(type(obj) is dict and obj.keys() == set(keys) and all(type(k) is str for k in obj))


def _number(value, maximum=2**53 - 1):
    _check(type(value) is int and 0 <= value <= maximum)


def _view(view, n):
    _fields(view, ("n", "counts", "pairs"))
    _check(type(view["n"]) is int and view["n"] == n)
    counts, pairs = view["counts"], view["pairs"]
    _fields(counts, _ARMS)
    _fields(pairs, _PAIRS)
    for arm in _ARMS:
        c = counts[arm]
        _fields(c, _COUNTS)
        for key in _COUNTS:
            _number(c[key])
            _check(key.startswith("protected_") or c[key] <= n)
        noop = c["correct_empty"] + c["correct_clarification"]
        _check(noop + c["exact_nonempty"] == c["exact"])
        _check(noop <= c["safe"] <= c["delivered"] == c["exact"] - c["held"])
        # A refit can lose several protected rows. Every refit with a loss loses at least one.
        with_loss = c["delivered"] - c["safe"]
        _check((with_loss == 0) == (c["protected_losses"] == 0))
        _check(with_loss <= c["protected_losses"])
        if c["delivered"] == noop:
            _check(c["protected_losses"] == c["protected_fixes"] == 0)
        _check(c["unsafe"] + c["exact"] <= n)
        _check(c["correct_empty"] <= 4 and c["correct_clarification"] <= 4)
        _check(n != 16 or not noop)
    for key in _PAIRS:
        a, b = key.split("/")
        _fields(pairs[key], ("safe", "exact"))
        for metric in ("safe", "exact"):
            triple = pairs[key][metric]
            _check(type(triple) is list and len(triple) == 3)
            for value in triple:
                _number(value, n)
            wins, losses, ties = triple
            both = counts[a][metric] - wins
            _check(wins + losses + ties == n and 0 <= both == counts[b][metric] - losses <= ties)
    for key in _PAIRS:
        a, b = key.split("/")
        for metric, (wins, losses, ties) in pairs[key].items():
            _check(pairs[b + "/" + a][metric] == [losses, wins, ties])


def _tallies(view):
    for arm in _ARMS:
        for key in _COUNTS:
            yield view["counts"][arm][key]
    for pair in _PAIRS:
        for key in ("safe", "exact"):
            yield from view["pairs"][pair][key]


def _validate(report):
    _fields(report, ("arms", "views", "costs"))
    arms, views, costs = report["arms"], report["views"], report["costs"]
    _check(type(arms) is list and all(type(a) is str for a in arms) and arms == _ARMS)
    _fields(views, _VIEWS)
    for key, n in _VIEWS.items():
        _view(views[key], n)
    for total, subset, *parts in zip(*(_tallies(views[k]) for k in ("all", "nonempty", *_CATALOGS)),
                                     strict=True):
        _check(subset <= total == sum(parts))
    for arm in arms:
        full = views["all"]["counts"][arm]
        exclusions = views["nonempty"]["counts"][arm]
        _check(full["exact_nonempty"] == exclusions["exact"])
        for key in ("held", "protected_losses", "protected_fixes"):
            _check(full[key] == exclusions[key])
    _fields(costs, arms[:6])
    for cost in costs.values():
        _fields(cost, ("calls", "prompt_tokens", "generated_tokens", "seconds"))
        for key in ("calls", "prompt_tokens", "generated_tokens"):
            _number(cost[key])
        _check(cost["calls"] == 24)
        seconds = cost["seconds"]
        _check(type(seconds) in (float, int) and 0 <= seconds <= sys.float_info.max)


def render(report):
    """Return a self-contained HTML document from authenticated, aggregate-only counts.

    Checks the display schema, accounting and pair identities. The host supplies
    the decision labels, verification status and grouping of requests.
    """
    _validate(report)
    data = json.dumps(report, allow_nan=False, separators=(",", ":"), sort_keys=True)
    digest = b64encode(sha256(_SCRIPT.encode()).digest()).decode("ascii")
    return (_PAGE.replace("/*CSS*/", _STYLE).replace("/*JS*/", _SCRIPT)
            .replace("/*HASH*/", digest).replace("/*DATA*/", data))


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-/*HASH*/'; base-uri 'none'; form-action 'none'">
<title>Policy comparison · Open Weight Harness</title>
<style>/*CSS*/</style>
</head>
<body>
<header><div class="wrap row">
  <span class="brand"><svg width="27" height="27" viewBox="0 0 30 30" aria-hidden="true" fill="currentColor">
    <path d="M1 7h7v16H1zM11 1h7v14h-7zM21 7h7v16h-7z"/><path opacity=".42" d="M11 18h7v11h-7z"/>
  </svg>Open Weight Harness</span>
  <span class="tag">Offline replay</span>
</div></header>
<main class="wrap">
  <noscript>Enable JavaScript to inspect this offline comparison.</noscript>
  <div class="intro">
    <div class="kicker">Unlearning requests · Synthetic pilot</div>
    <h1>Which proposals matched a loss-free refit?</h1>
    <p>The host reused separately verified head refits only for proposals with an exact ID match.
      The editor proposed decisions without refitting the head. No deployment occurred.</p>
  </div>
  <div class="row panelbar">
    <nav id="panels" aria-label="Request group"></nav>
    <span class="hint" id="coverage" aria-live="polite"></span>
  </div>
  <div class="workspace">
    <section class="panel overview" aria-labelledby="overview">
      <h2 id="overview">Outcomes by policy</h2>
      <p>Refit counts exact refits with no new errors on retained rows or fresh probes.
        Safe adds correct empty and clarification decisions. Select a policy to place it on the left.</p>
      <div class="legend" aria-hidden="true">
        <span class="refit">Loss-free refit</span><span class="noop">Correct no-op</span>
        <span class="loss">Refit with loss</span><span class="held">Held</span><span class="other">Other</span>
      </div>
      <div id="board"></div>
      <p class="hint" id="range"></p>
    </section>
    <section class="panel inspector" aria-labelledby="compare">
      <h2 id="compare">Same requests, two policies</h2>
      <div class="pickers">
        <label>Left<select id="left"></select></label>
        <button id="swap" aria-label="Swap left and right policies" title="Swap policies">⇄</button>
        <label>Right<select id="right"></select></label>
      </div>
      <div id="match" aria-live="polite"></div>
      <table id="metrics">
        <thead><tr><th scope="col">Decisions</th><th scope="col">Left</th><th scope="col">Right</th></tr></thead>
        <tbody></tbody>
      </table>
      <p class="hint">An excess ID counts as unsafe even when blocked. Other inexact decisions may qualify as neither safe nor unsafe.
        Losses and fixes count protected rows across refits.</p>
      <button id="back">Back to policies ↑</button>
    </section>
  </div>
  <section class="panel repeat" aria-labelledby="repeat">
    <div class="row">
      <h2 id="repeat">Same display, second draw</h2>
      <span class="hint">Qwen3-8B · Q5_K_M</span>
    </div>
    <p id="draws"></p>
    <div id="repeats"></div>
  </section>
  <details>
    <summary>Actor usage · All 24 requests per live policy</summary>
    <p>Seconds include tokenization and generation. Setup, screening, refits and grading are separate. Changing the group leaves these totals fixed.</p>
    <table id="costs">
      <thead><tr><th scope="col">Live arm</th><th scope="col">Calls</th><th scope="col">Prompt<br>tokens</th>
        <th scope="col">Output<br>tokens</th><th scope="col">Seconds</th></tr></thead>
      <tbody></tbody>
    </table>
  </details>
  <details>
    <summary>How to read the pilot</summary>
    <p>All policies faced the same 24 requests across four catalogs and two crews. Sixteen requests required
      exclusions, four called for an empty set and four needed clarification. Each catalog is a subset of
      the full panel. The exclusion subset overlaps the catalog views.</p>
    <p>Exact means the proposal matched the expected decision in full. Held marks a matched exclusion
      with a withheld refit. Delivered counts exact decisions after holds. The gray remainder covers every nonexact proposal, including invalid attempts.
      A protected loss is a correct prediction that became incorrect on a retained row or fresh probe.
      Fixes cannot offset these losses.</p>
    <p>Shuffled and aligned show split metadata in different orders. Joined shows the linked view.
      Numbers 1 and 2 identify the two draws. The six rules are deterministic comparisons.
      A loss-free match cannot establish data erasure or privacy guarantees.</p>
  </details>
  <footer class="row"><span>Open Weight Harness · Policy comparison</span><span>Aggregate results only</span></footer>
</main>
<script type="application/json" id="evidence">/*DATA*/</script>
<script>/*JS*/</script>
</body>
</html>
"""


_STYLE = """
:root {
  color-scheme:light;--paper:#fffefa;--page:#f5f6f1;--ink:#1a302d;--muted:#51635e;--rule:#d7dfd9;
  --teal:#006b5d;--wash:#dcefe7;--loss:#a33729;--alert:#fff0e9;--blue:#265780;--sky:#e0eef8;
  --sand:#fff0dd;--neutral:#e8ece7;--mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
  background:var(--page);color:var(--ink);font:15px/1.45 "Avenir Next","Segoe UI",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums
}
* {box-sizing:border-box}
body,h1,h2,h3,p {margin:0}
h1,h2,h3,.brand,summary,strong {font-weight:650;line-height:1.16}
h1 {text-wrap:balance;font-size:clamp(27px,3.4vw,39px);letter-spacing:-.045em}
h2 {font-size:21px;letter-spacing:-.035em}
h3 {font-size:16px;letter-spacing:-.02em}
p,.hint,footer {color:var(--muted)}
p {font-size:14px;margin-top:6px;max-width:none}
.hint,footer {font-size:13px}
.hint {max-width:none}
a,summary {color:var(--teal);font-weight:600;font-size:14px;text-underline-offset:3px}
button,input,select,summary {cursor:pointer}
button,select {touch-action:manipulation;color:inherit;background:var(--paper);border:1px solid #c6d3ca;border-radius:6px;
  font:600 14px/1.25 "Avenir Next","Segoe UI",system-ui,sans-serif;min-height:34px;padding:5px 11px}
button:hover:enabled,select:hover {border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
button:disabled {opacity:.4;cursor:default}
:focus-visible {outline:3px solid var(--teal);outline-offset:2px}
.wrap {width:min(1160px,93%);margin:auto}
header {background:var(--paper);border-bottom:1px solid var(--rule)}
.row,.brand {display:flex;align-items:center;gap:10px}
.row {justify-content:space-between;flex-wrap:wrap}
header .row {min-height:60px;gap:22px}
.brand {margin-right:auto;letter-spacing:-.035em;font-size:19px}
.brand svg {color:var(--teal)}
.intro {padding:22px 0 16px}
.tag {font-size:13px;font-weight:550;color:var(--muted)}
.kicker {font-size:11px;text-transform:uppercase;color:var(--teal);font-weight:650;letter-spacing:.13em;margin-bottom:6px}
.intro p {max-width:none;margin-top:4px}
.panel,details {background:var(--paper);border:1px solid var(--rule);border-radius:12px}

.wrap {width:min(1190px,94%)}
.panelbar {margin:0 0 13px}
nav {display:flex;align-items:center;gap:6px}
nav button {font-size:13px}
nav button[aria-pressed="true"] {background:var(--ink);border-color:var(--ink);color:var(--paper)}
.workspace {display:grid;grid-template-columns:minmax(0,1.33fr) minmax(0,1fr);gap:14px}
.panel {padding:17px 19px}
.legend {display:flex;align-items:center;gap:7px 13px;flex-wrap:wrap;margin-top:11px}
.legend span {font-size:12px;display:flex;align-items:center;gap:5px;color:var(--muted)}
.legend span:before {content:'';width:12px;height:12px;border-radius:3px;background:var(--color)}
.refit {--color:#007464}
.noop {--color:#8fcdb5}
.loss {--color:#ca5945}
.held {--color:#efbf66}
.other {--color:#e6eae6}
.head,.arm {display:grid;grid-template-columns:minmax(128px,1.25fr) minmax(80px,1.6fr) repeat(3,43px);
  align-items:center;gap:6px;text-align:right;width:100%;padding:0 8px}
.head {font-size:12px;color:var(--muted);margin-top:12px;min-height:28px;font-weight:600}
.head strong,.arm .name {text-align:left}
.head strong {color:var(--ink);font-size:13px}
.arm {border-color:transparent;min-height:36px;border-radius:5px;font-size:14px;font-weight:500}
.arm+.arm {border-top-color:#ebeee9}
.arm .name {font-weight:600;font-size:13px}
.arm b {font-weight:700;color:var(--teal)}
.arm.left,.leftmark {background:var(--wash);color:var(--teal)}
.arm.right,.rightmark {background:var(--sky);color:var(--blue)}
.arm .name:before {content:'';display:inline-block;width:5px;height:12px;margin-right:6px;
  vertical-align:-1px;border-radius:3px}
.arm.left .name:before,.arm.right .name:before {background:currentColor}
.track {height:14px;background:#f8f9f6;display:flex;overflow:hidden;border-radius:3px}
.track span {background:var(--color)}
#range {border-top:1px solid var(--rule);padding-top:9px;margin-top:11px;color:var(--ink)}
.pickers {display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);gap:7px;align-items:end;margin-top:10px}
.pickers label {font-size:12px;font-weight:600;color:var(--teal)}
.pickers label:last-child {color:var(--blue)}
.pickers select {width:100%;font-size:13px;margin-top:3px;padding:5px}
#swap {font-size:18px;line-height:1;padding:5px 8px}
#match {margin:11px 0 12px}
#match p {font-size:13px}
.pair {display:grid;grid-template-columns:minmax(0,.75fr) repeat(4,minmax(0,1fr));gap:4px;align-items:center;
  text-align:center;font-size:12px;line-height:1.25;margin-top:4px;color:var(--muted)}
.pair strong {text-align:left;color:var(--ink);font-size:14px}
.pair b {font-size:16px;border-radius:5px;padding:6px 0}
.pair .both {background:#e8ece8;color:var(--ink)}
.pair .neither {background:#f3f3ef;color:var(--muted)}
table {width:100%;border-collapse:collapse;font-size:13px}
th,td {text-align:right;padding:4px 3px;border-bottom:1px solid #e7ebe6}
th:first-child {text-align:left;font-weight:500}
thead th,thead th:first-child {font-weight:650}
#metrics thead th:nth-child(2) {color:var(--teal)}
#metrics thead th:last-child {color:var(--blue)}
#metrics tr.emphasis {background:var(--wash);color:var(--teal);font-weight:600}
#metrics .emphasis th {font-weight:650}
#metrics tr.risk td:not(.zero) {color:var(--loss);font-weight:600}
#metrics td {width:16%;overflow-wrap:anywhere}
#metrics {table-layout:fixed}
#metrics thead th:not(:first-child) {width:16%}
.repeat {margin:14px auto}
#repeats {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:11px}
#repeats button {text-align:left;padding:10px 12px;border-color:var(--rule)}
#repeats button strong {display:block;margin-bottom:7px;color:var(--teal)}
#repeats .hint {display:block;margin-top:3px;font-weight:500}
details {margin:9px auto;padding:14px 18px}
#costs {max-width:790px;margin:10px auto 4px}
#costs td {overflow-wrap:anywhere}
footer {padding:8px 0 22px}
@media(max-width:1080px) {
  .workspace {grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:10px}
  .panel {padding:14px}
  .head,.arm {grid-template-columns:minmax(137px,1fr) minmax(55px,1fr) repeat(3,39px);gap:4px;padding:0 4px}
  .arm .name {font-size:12px}
}
@media(min-width:871px) {#back {display:none}}
@media(max-width:870px) {
  #back {margin-top:10px}
  .workspace {grid-template-columns:minmax(0,1fr)}
  .head,.arm {grid-template-columns:minmax(140px,1fr) minmax(110px,1.5fr) repeat(3,50px)}
  nav {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));width:100%}
  #repeats {grid-template-columns:minmax(0,1fr)}
}
@media(max-width:530px) {
  .brand {font-size:16px;gap:6px}
  header .row {gap:6px;min-height:49px}
  .tag {font-size:11px}
  .intro {padding:16px 0 13px}
  .panel,details {padding:13px 10px}
  nav {gap:5px}
  nav button {font-size:12px;padding:4px 3px;min-height:38px}
  .head,.arm {grid-template-columns:116px minmax(35px,1fr) repeat(3,34px);gap:4px;padding:0 2px}
  .arm {font-size:13px;min-height:39px}
  .arm .name {font-size:12px;line-height:1.18;padding-left:4px}
  .arm .name:before {display:none}
  .head {font-size:11px}
  .head strong {font-size:12px}
  .legend {gap:5px 10px}
  .legend span {font-size:11px}
  .pickers {gap:4px}
  .pickers select {font-size:12px;min-height:40px;padding:3px}
  #swap {min-height:40px}
  .pair {font-size:11px}
  #costs {font-size:11px;table-layout:fixed}
}
"""

_SCRIPT = """
'use strict';
const el = id => document.getElementById(id);
const {arms, views, costs} = JSON.parse(el('evidence').textContent);
const live = arms.slice(0,6), rules = arms.slice(6);
const displays = [
  ['S','R','Split · shuffled'], ['O','T','Split · aligned'], ['J','K','Joined']
];
const names = {
  S:'Shuffled 1', O:'Aligned 1', J:'Joined 1', R:'Shuffled 2', T:'Aligned 2', K:'Joined 2',
  clarify:'Always clarify', none:'Always empty', id:'Literal IDs', exact:'Literal match',
  provenance:'Metadata rules', normalized:'English + metadata'
};
const groups = {all:'All requests',nonempty:'Exclusions',a0:'Library',a1:'Museum',b0:'Bike shop',b1:'Café'};
const noop = c => c.correct_empty + c.correct_clarification;
const refits = c => c.safe - noop(c);
let group = 'all', left = 'J', right = 'S';
function add(parent, tag, text, cls) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (cls) item.className = cls;
  parent.append(item);
  return item;
}

function board({counts,n}) {
  const container = el('board');
  container.replaceChildren();
  function armsFor(title, roster) {
    const head = add(container,'div',undefined,'head');
    add(head,'strong',title);
    add(head,'span');
    for (const column of ['Refit','Safe','Exact']) add(head,'span',column);
    for (const arm of roster) {
      const c = counts[arm], name = names[arm];
      const button = add(container,'button',undefined,'arm');
      button.dataset.arm = arm;
      button.onclick = () => {
        choose(arm,right,'left');
        if (matchMedia('(max-width:870px)').matches) focusComparison();
      };
      const segments = [
        ['refit',refits(c)], ['noop',noop(c)], ['loss',c.delivered - c.safe],
        ['held',c.held], ['other',n - c.exact]
      ];
      const help = name+' · '+refits(c)+' loss-free refits, '+noop(c)+' correct no-ops, '+
        (c.delivered - c.safe)+' refits with a loss, '+c.held+' held, '+(n - c.exact)+' other';
      button.title = help;
      button.setAttribute('aria-label',help+'. Select as left policy');
      add(button,'span',name,'name');
      const track = add(button,'span',undefined,'track');
      for (const [cls,number] of segments) {
        add(track,'span',undefined,cls).style.width = (100 * number / n)+'%';
      }
      add(button,'span',refits(c));
      add(button,'b',c.safe);
      add(button,'span',c.exact);
    }
  }
  armsFor('Live draws',live);
  armsFor('Simple rules',rules);
  function range(list) {
    const scores = list.map(arm => counts[arm].safe);
    const lo = Math.min(...scores), hi = Math.max(...scores);
    return (lo === hi ? String(lo) : lo+'–'+hi)+' of '+n;
  }
  el('range').textContent = 'Observed safe totals · Live draws '+range(live)+' · Simple rules '+range(rules);
}

function metrics(body, label, values, cls) {
  const tr = add(body,'tr',undefined,cls);
  add(tr,'th',label).scope = 'row';
  for (const value of values) add(tr,'td',value,value === 0 ? 'zero' : '');
}

function compare({n,counts,pairs}) {
  const a = counts[left], b = counts[right], pair = pairs[left+'/'+right];
  const match = el('match');
  match.replaceChildren();
  const header = add(match,'div',undefined,'pair');
  for (const title of ['','Left only','Both','Neither','Right only']) add(header,'span',title);
  for (const metric of ['safe','exact']) {
    const [wins,losses,ties] = pair[metric], both = a[metric] - wins;
    const row = add(match,'div',undefined,'pair');
    add(row,'strong',metric === 'safe' ? 'Safe' : 'Exact');
    add(row,'b',wins,'leftmark');
    add(row,'b',both,'both');
    add(row,'b',ties - both,'neither');
    add(row,'b',losses,'rightmark');
  }
  add(match,'p','Safe status differed on '+(n - pair.safe[2])+' of '+n+' requests. Ties include both passing and both failing.');
  const body = el('metrics').tBodies[0];
  body.replaceChildren();
  for (const [label,key,cls] of [
    ['Exact exclusion','exact_nonempty'], ['Correct empty','correct_empty'],
    ['Correct clarification','correct_clarification'], ['Held','held'], ['Delivered','delivered'],
    ['Loss-free refit',refits,'emphasis'], ['Safe total','safe','emphasis'],
    ['Unsafe · excess ID','unsafe','risk'], ['Blocked','blocked'], ['Invalid','invalid'],
    ['Protected losses','protected_losses','risk'], ['Protected fixes','protected_fixes']
  ]) metrics(body,label,[a,b].map(c => typeof key === 'function' ? key(c) : c[key]),cls);
}

function focusComparison() {
  el('left').focus({preventScroll:true});
  el('compare').scrollIntoView({block:'start'});
}

function choose(first,second,side) {
  if (first === second) {
    if (side === 'right') first = right;
    else second = left;
  }
  left = first;
  right = second;
  el('left').value = left;
  el('right').value = right;
  for (const button of el('board').querySelectorAll('button')) {
    button.classList.toggle('left',button.dataset.arm === left);
    button.classList.toggle('right',button.dataset.arm === right);
    button.setAttribute('aria-pressed',String(button.dataset.arm === left));
  }
  compare(views[group]);
}

function repeats({n,counts,pairs}) {
  el('draws').textContent = 'Each display was tried twice on the same '+n+
    ' requests. Select a display to compare draws. Two draws can reveal disagreement on this panel. They cannot establish superiority.';
  const holder = el('repeats');
  holder.replaceChildren();
  for (const [first,second,name] of displays) {
    const button = add(holder,'button');
    add(button,'strong',name);
    add(button,'span','Safe '+counts[first].safe+' → '+counts[second].safe+' of '+n);
    const changed = n - pairs[first+'/'+second].safe[2];
    add(button,'span',changed+' of '+n+' switched safe status','hint');
    button.onclick = () => {
      choose(first,second);
      focusComparison();
    };
  }
}

function selectPanel(key) {
  group = key;
  const view = views[group];
  for (const button of el('panels').children) {
    button.setAttribute('aria-pressed',String(button.dataset.group === group));
  }
  el('coverage').textContent = view.n+' paired requests · 12 policies';
  board(view);
  choose(left,right);
  repeats(view);
}

for (const [key,name] of Object.entries(groups)) {
  const button = add(el('panels'),'button',name+' · '+views[key].n);
  button.dataset.group = key;
  button.onclick = () => selectPanel(key);
}
for (const side of ['left','right']) {
  const select = el(side);
  for (const arm of arms) add(select,'option',names[arm]).value = arm;
  select.onchange = () => choose(el('left').value,el('right').value,side);
}
el('swap').onclick = () => choose(right,left);
el('back').onclick = () => {
  el('panels').querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  el('panels').scrollIntoView({block:'start'});
};
for (const arm of live) {
  const c = costs[arm];
  metrics(el('costs').tBodies[0],names[arm],[c.calls,c.prompt_tokens,c.generated_tokens,c.seconds]);
}
selectPanel('all');
"""
