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
  <span class="brand">Open Weight Harness</span>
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
        Safe adds correct empty and clarification decisions. Select a row for the left policy (L).
        Choose the right policy (R) from the menu.</p>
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
      with a withheld refit. Delivered counts exact decisions after holds. Other covers every nonexact proposal, including invalid attempts.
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
  color-scheme:light;--paper:#fff;--ink:#0a0a0a;--text:#2a2a2a;--muted:#616161;--rule:#dedede;--wash:#f5f5f5;
  background:var(--paper);color:var(--text);
  font:15px/1.5 Geist,Inter,-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;
  -webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums
}
* {box-sizing:border-box}
body,h1,h2,h3,p {margin:0}
h1,h2,h3,.brand,summary,strong {color:var(--ink);font-weight:550;line-height:1.18}
h1 {text-wrap:balance;font-size:clamp(30px,3.65vw,48px);font-weight:500;letter-spacing:-.04em;line-height:1.08}
h2 {font-size:23px;letter-spacing:-.035em}
h3 {font-size:18px;letter-spacing:-.025em}
p {font-size:14px;margin-top:7px}
.hint,footer,.tag,.kicker {color:var(--muted);font-size:13px}
.kicker {font-weight:500;letter-spacing:0;margin-bottom:8px}
button,select,summary {cursor:pointer}
button,select {
  touch-action:manipulation;color:var(--ink);background:var(--paper);border:1px solid var(--rule);
  border-radius:999px;font:inherit;font-size:14px;font-weight:500;line-height:1.25;min-height:40px;padding:7px 15px
}
button:hover:enabled,select:hover {border-color:var(--ink)}
:focus-visible {outline:2px solid var(--ink);outline-offset:3px}
.wrap {width:min(1240px,92%);margin:auto}
.row {display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header {background:var(--paper);border-bottom:1px solid var(--rule)}
header .row {min-height:63px;gap:8px}
.brand {letter-spacing:-.035em;font-size:19px}
.intro {padding:36px 0 26px}
.intro p {max-width:84ch;margin-top:12px;color:var(--muted);font-size:16px}
.intro p:empty {display:none}
.panel,details {background:var(--paper);border:1px solid var(--rule);border-radius:16px}
details {margin:14px auto;padding:17px 22px}
details p {max-width:86ch;margin-top:12px}
summary {font-size:15px;line-height:1.4}
footer {padding:12px 0 30px}
@media(max-width:610px) {
  .wrap {width:calc(100% - 32px)}
  .brand {font-size:16px}
  .tag {font-size:12px}
  .intro {padding:24px 0 20px}
  .intro p {font-size:14px}
  h2 {font-size:21px}
  details {padding:14px 16px}
  footer.row {gap:4px}
}

.panelbar {margin-bottom:18px}
nav {display:flex;align-items:center;gap:6px;flex-wrap:wrap}
nav button {font-size:13px}
nav button[aria-pressed="true"] {background:var(--ink);border-color:var(--ink);color:var(--paper)}
.workspace {display:grid;grid-template-columns:minmax(0,1.33fr) minmax(0,1fr);gap:18px}
.panel {padding:22px}
.legend {display:flex;align-items:center;gap:7px 14px;flex-wrap:wrap;margin-top:16px}
.legend span {font-size:12px;display:flex;align-items:center;gap:6px;color:var(--text)}
.legend span::before {content:'';width:15px;height:13px;border-radius:3px;background:var(--fill)}
.refit {--fill:var(--ink)}
.noop {--fill:#888}
.loss {--fill:repeating-linear-gradient(135deg,var(--ink) 0 2px,var(--paper) 2px 4px)}
.held {--fill:repeating-linear-gradient(90deg,var(--muted) 0 1px,var(--paper) 1px 3px)}
.other {--fill:var(--rule)}
.head,.arm {display:grid;grid-template-columns:minmax(163px,1.1fr) minmax(80px,1.6fr) repeat(3,44px);
  align-items:center;gap:6px;text-align:right;width:100%;padding:0 8px}
.head {font-size:12px;color:var(--muted);margin-top:16px;min-height:30px;font-weight:500}
.head strong,.arm .name {text-align:left}
.head strong {font-size:14px}
.arm {border-color:transparent;min-height:39px;border-radius:10px;font-size:14px;font-weight:400}
.arm .name {display:flex;align-items:center;gap:7px;font-size:13px;font-weight:500}
.arm b {font-weight:600}
.arm.left,.arm.right {background:var(--wash)}
.arm .name::before {content:'';display:inline-grid;place-items:center;flex:none;height:19px;width:19px;
  border-radius:50%;font-size:11px;font-weight:600;box-sizing:border-box}
.arm.left .name::before {content:"L";background:var(--ink);color:var(--paper)}
.arm.right .name::before {content:"R";background:var(--paper);border:1px solid var(--ink)}
.track {height:14px;background:var(--wash);display:flex;overflow:hidden;border-radius:4px}
.track span {background:var(--fill)}
#range {border-top:1px solid var(--rule);padding-top:13px;margin-top:14px;color:var(--text)}
.pickers {display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);gap:8px;align-items:end;margin-top:16px}
.pickers label {font-size:13px;font-weight:500;min-width:0}
.pickers select {width:100%;font-size:13px;margin-top:5px;padding:6px 9px}
#swap {font-size:19px;line-height:1;padding:0;width:40px}
#match {margin:18px 0}
#match p {color:var(--muted);font-size:13px;margin-top:10px}
.pair {display:grid;grid-template-columns:minmax(0,.75fr) repeat(4,minmax(0,1fr));gap:4px;align-items:center;
  text-align:center;font-size:12px;line-height:1.3;margin-top:5px;color:var(--muted)}
.pair strong {text-align:left;font-size:14px}
.pair b {border:1px solid transparent;font-weight:550;font-size:16px;border-radius:8px;padding:7px 0;color:var(--ink)}
.pair .leftmark {background:var(--ink);color:var(--paper)}
.pair .rightmark {border-color:var(--ink)}
.pair .both {background:var(--wash)}
.pair .neither {color:var(--muted)}
table {width:100%;border-collapse:collapse;font-size:13px}
th,td {text-align:right;padding:6px 7px;border-bottom:1px solid var(--rule)}
th:first-child {text-align:left;font-weight:400}
thead th,thead th:first-child {font-weight:500;color:var(--muted)}
#metrics tr.emphasis {background:var(--wash);color:var(--ink);font-weight:600}
#metrics .emphasis th {font-weight:600}
#metrics tr.risk td:not(.zero) {color:var(--ink);font-weight:600}
#metrics tr.risk td:not(.zero)::before {content:"!";display:inline-grid;place-items:center;
  background:var(--ink);color:var(--paper);border-radius:50%;width:14px;height:14px;font-size:11px;
  line-height:1;margin-right:5px;vertical-align:1px}
#metrics td {overflow-wrap:anywhere}
#metrics {table-layout:fixed}
#metrics thead th:not(:first-child) {width:19%}
.repeat {margin:18px auto}
#repeats {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:16px}
#repeats button {text-align:left;padding:16px;border-radius:12px}
#repeats button strong {display:block;margin-bottom:8px;font-size:16px;letter-spacing:-.02em}
#repeats .hint {display:block;margin-top:4px;font-weight:400}
#costs {max-width:820px;margin:14px 0 4px}
#costs td {overflow-wrap:anywhere}
@media(max-width:1120px) {
  .workspace {grid-template-columns:minmax(0,1.18fr) minmax(0,1fr);gap:14px}
  .panel {padding:16px}
  .head,.arm {grid-template-columns:minmax(145px,1fr) minmax(64px,1fr) repeat(3,39px);gap:4px;padding:0 4px}
  .arm .name {font-size:12px}
  .pickers {gap:5px}
  .pickers select {padding-inline:6px}
}
@media(min-width:871px) {#back {display:none}}
@media(max-width:870px) {
  #back {margin-top:14px}
  .workspace {grid-template-columns:minmax(0,1fr)}
  .head,.arm {grid-template-columns:minmax(153px,1fr) minmax(88px,1.5fr) repeat(3,45px)}
  .arm .name {font-size:13px}
  nav {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));width:100%}
  #repeats {grid-template-columns:minmax(0,1fr)}
}
@media(max-width:530px) {
  nav {gap:6px;align-items:stretch}
  nav button {font-size:12px;padding:5px 4px;min-height:42px}
  .panelbar {gap:10px;margin-bottom:12px}
  .panel {padding:16px 13px}
  .head,.arm {grid-template-columns:minmax(0,1fr) repeat(3,36px);gap:4px;padding:0 4px}
  .head span:first-of-type {display:none}
  .head {font-size:11px}
  .head strong {font-size:13px}
  .arm {min-height:52px;padding-block:7px;row-gap:6px}
  .arm .name {font-size:12px;gap:5px}
  .track {grid-column:1/-1;grid-row:2;height:11px}
  .legend {gap:5px 10px}
  .legend span {font-size:11px}
  .pair {font-size:11px}
  th,td {padding:6px 3px}
  #costs {font-size:11px;table-layout:fixed}
  #costs th:first-child {width:23%}
}
@media(max-width:530px),(min-width:871px) and (max-width:980px) {
  .pickers {grid-template-columns:minmax(0,1fr) auto;gap:8px}
  .pickers label {display:grid;grid-template-columns:40px minmax(0,1fr);align-items:center}
  .pickers select {margin:0}
  #swap {grid-column:2;grid-row:1/3;align-self:center}
}
@media(max-width:380px) {
  nav {grid-template-columns:repeat(2,minmax(0,1fr))}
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
