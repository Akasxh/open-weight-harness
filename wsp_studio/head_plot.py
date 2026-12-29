"""Self-contained, read-only HTML for one attention-head sensitivity report."""

from base64 import b64encode
from hashlib import sha256
import json
import math
import re


_RULES = ("gradient", "attention", "activation", "weight", "fixed", "product")


def _need(ok):
    if not ok:
        raise ValueError("invalid head sensitivity report")


def _number(value):
    _need(type(value) in (int, float) and math.isfinite(value))
    return float(value)


def _public(report):
    """Whitelist numerical evidence and replace private assignment IDs with ordinals."""
    layout, identity = report["layout"], report["identity"]
    arch = identity["model_type"]
    _need(arch in ("gpt_neox", "qwen2") and layout.get("architecture", layout.get("model_type")) == arch)
    digest = identity["state_sha256"]
    _need(type(digest) is str and re.fullmatch("[0-9a-fA-F]{64}", digest))
    shape = {k: layout[k] for k in ("layers", "query_heads", "head_dim", "vocab")}
    _need(all(type(n) is int and 1 <= n < 2**53 for n in shape.values()))
    layers, heads = shape["layers"], shape["query_heads"]
    _need(layers * heads <= 65536)
    maps, nominees, effects, sites = {}, {}, {}, {}
    ids = None
    for name in _RULES:
        if name != "fixed":
            matrix = report["maps"][name]
            _need(len(matrix) == layers and all(len(row) == heads for row in matrix))
            maps[name] = [[_number(v) for v in row] for row in matrix]
        pick = report["nominees"][name]
        layer, head, ties = (pick[k] for k in ("layer", "head", "ties"))
        _need(type(layer) is int and 0 <= layer < layers and type(head) is int and 0 <= head < heads)
        _need(type(ties) is int and 1 <= ties <= layers * heads)
        score = None if name == "fixed" else _number(pick["score"])
        calibration = {k: _number(pick["calibration"][k]) for k in ("first_abs", "repeat", "selective")}
        nominees[name] = dict(layer=layer, head=head, ties=ties, score=score, calibration=calibration)
        rows = {}
        for item in report["effects"][name]:
            key, family = item["id"], item["family"]
            _need(type(key) is str and key.strip() and key not in rows)
            _need(family in ("stdlib", "numpy", "sample"))
            entry = {k: _number(item[k]) for k in ("first_drop", "repeat_drop", "selective")}
            _need(math.isclose(entry["repeat_drop"] - abs(entry["first_drop"]), entry["selective"],
                               abs_tol=1e-12, rel_tol=1e-10))
            for k in ("first_flip", "repeat_flip"):
                _need(type(item[k]) is bool)
                entry[k] = item[k]
            rows[key] = dict(entry, family=family)
        if ids is None:
            ids = {k: r["family"] for k, r in rows.items()}
            _need(1 <= len(ids) <= 128)
        _need(ids == {k: r["family"] for k, r in rows.items()})
        effects[name] = [dict(rows[k], pair=j) for j, k in enumerate(ids, 1)]
        site = layer, head
        _need(sites.setdefault(site, effects[name]) == effects[name])
    return dict(architecture=arch, state_sha256=digest, **shape, maps=maps, nominees=nominees, effects=effects)


def render(report) -> str:
    """Return a standalone string. No files, network access or model imports."""
    try:
        data = json.dumps(_public(report), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    except (KeyError, TypeError, AttributeError, OverflowError, ValueError):
        raise ValueError("invalid head sensitivity report") from None
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    script = _JS.replace("__REPORT__", data)
    digest = b64encode(sha256(script.encode("utf8")).digest()).decode("ascii")
    return _PAGE.replace("__DIGEST__", digest).replace("__SCRIPT__", script)


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; base-uri 'none'; form-action 'none'; style-src 'unsafe-inline'; script-src 'sha256-__DIGEST__'">
<title>Attention head sensitivity · Open Weight Harness</title>
<style>
:root {
  color-scheme:light;--paper:#fff;--ink:#0a0a0a;--text:#2a2a2a;--muted:#616161;--rule:#dedede;--wash:#f5f5f5;
  --sans:Geist,Inter,-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;
  --mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
  font:15px/1.48 var(--sans);font-variant-numeric:tabular-nums;overflow-wrap:anywhere;
  background:var(--paper);color:var(--text);-webkit-font-smoothing:antialiased
}
*{box-sizing:border-box}
body,h1,h2,h3,p,figure,dl,dd{margin:0}
button,select{font:inherit;color:inherit;cursor:pointer;min-width:0}
button{border:0;background:none;padding:0}
select{color:var(--ink);background:var(--paper);padding:8px 13px;border:1px solid var(--rule);max-width:100%;border-radius:999px}
button:focus-visible,select:focus-visible{outline:2px solid var(--ink);outline-offset:3px;z-index:5}
[hidden]{display:none!important}
.wrap {width:min(1240px,92%);margin:auto}
header{border-bottom:1px solid var(--rule);background:var(--paper)}
.brand,.mast,.intro,.line,.filters,.legend,.rule-name,.scale{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.mast,.intro,.line,.scale{justify-content:space-between}
.mast {min-height:64px;gap:12px}
.brand {font-size:19px;font-weight:550;letter-spacing:-.04em;color:var(--ink)}
.small,.hint,.legend,dt,th,.scale{font-size:13px;color:var(--muted)}
.intro {align-items:flex-end;padding:30px 0 23px}
h1,h2,h3{font-weight:550;line-height:1.2;letter-spacing:-.035em;color:var(--ink)}
h1 {font:500 clamp(30px,3.45vw,46px)/1.09 var(--sans);letter-spacing:-.04em;text-wrap:balance;color:var(--ink)}
h2{font-size:23px}h3{font-size:16px}
.intro p{margin-top:7px;color:var(--muted);max-width:74ch}
#coverage{text-align:right;font-size:14px;line-height:1.5}
#coverage strong{font-size:19px;display:block;font-weight:550;letter-spacing:-.03em}
.surface{border-radius:8px;background:var(--paper);border:1px solid var(--rule);overflow:hidden;margin-bottom:18px}
.duo{display:grid;grid-template-columns: minmax(0,43%) minmax(0,57%)}
section{padding:22px;min-width:0}
.duo section+section{border-left:1px solid var(--rule)}
section>.hint{margin-top:7px}
.line select{font-size:14px;font-weight:500}
.filters{gap:5px;margin:16px 0 12px}
.filters button{padding:6px 12px;font-weight:500;border:1px solid var(--rule);border-radius:999px;font-size:14px}
.filters button:hover,select:hover{border-color:var(--ink)}
.filters button[aria-pressed=true]{color:var(--paper);background:var(--ink);border-color:var(--ink)}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:currentColor;margin:0 7px 0 0;vertical-align:1px}
.numpy{border-radius:1px;background:transparent;border:2px solid;transform:rotate(45deg)}
.sample{border-radius:1px}
.grid-scroll{overflow:auto;max-height:475px;margin-top:10px;scroll-padding:24px 4px 4px 31px}
#matrix{display:grid;grid-template-columns:26px repeat(var(--heads),minmax(24px,1fr));gap:2px;
 min-width:min-content;padding:3px}
#matrix span{text-align:center;font-size:11px;line-height:1.2;color:var(--muted);display:grid;place-items:center;
 position:sticky;top:0;background:var(--paper);z-index:3;padding:3px 0}
#matrix .layer{left:0;top:auto}
#matrix span:first-child{left:0;z-index:4}
.cell{position:relative;border-radius:2px;min-height:var(--cell);isolation:isolate;font-size:14px;font-weight:550;line-height:1}
.cell:hover,.cell:focus-visible{outline:2px solid var(--ink);outline-offset:0;z-index:2}
.cell.tested:after,.marker{content:"";border-radius:50%;display:block;width:5px;height:5px;background:currentColor}
.cell.tested:after{position:absolute;left:4px;top:4px}
.cell[aria-pressed=true]{outline:2px solid var(--ink);outline-offset:1px;box-shadow:inset 0 0 0 2px white;z-index:1}
.axis{color:var(--muted);font-size:12px;text-align:center;margin-top:12px}
.scale{gap:7px;font-size:12px}
#bar{height:9px;flex:1;border-radius:2px}
.legend{display:grid;grid-template-columns:9px 1fr;gap:7px;padding:8px 1px}
#inspect{margin-top:10px;padding:11px 13px;background:var(--wash);border-left:3px solid var(--ink)}
#cell-score{font-size:17px;font-weight:550}
#cell-description{font-size:13px;color:var(--muted);margin-top:3px}
#map-detail{min-height:39px}
#chart{height:270px;position:relative;margin-top:4px}
canvas,#points{position:absolute;inset:0;width:100%;height:100%}
.point{width:20px;height:20px;position:absolute;transform:translate(-50%,-50%);border-radius:50%;display:grid;place-items:center}
.point .dot{margin:0;color:var(--ink);box-shadow:0 0 0 1px var(--paper)}
.point .numpy{background:var(--paper)}
.point:hover,.point:focus-visible,.point.active{z-index:4;outline:2px solid var(--ink);outline-offset:0}
#pair-read{min-height:40px;font-size:13px;color:var(--muted)}
#pair-read strong{color:var(--ink)}
.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-top:1px solid var(--rule);padding-top:12px;gap:10px}
dd{font-size:20px;font-weight:550;letter-spacing:-.025em}
#unmeasured{padding:48px 0;color:var(--muted)}
#unmeasured button{display:block;background:var(--ink);color:var(--paper);border-radius:999px;margin-top:12px;padding:8px 13px}
table{border-collapse:collapse;width:100%;margin-top:12px;font-size:14px}
th,td{padding:10px 8px;border-bottom:1px solid var(--rule);text-align:right}
th{font-weight:550}th:first-child,td:first-child{text-align:left}
tbody tr:last-child td{border-bottom:none}
tbody tr.active{background:var(--wash)}
td button{font-weight:550;text-decoration:underline;text-underline-offset:3px;text-decoration-color:var(--muted)}
td button:hover{color:var(--ink);text-decoration-thickness:2px}
#policies td:first-child{min-width:102px}
#policies td span{display:block;color:var(--muted);font-size:12px}
#policies td:last-child{white-space:nowrap}
.alert{color:var(--ink);font-weight:550}
#pair-section .filters{margin:0}
footer{padding:0 4px 30px;color:var(--muted);font-size:13px}
footer p{max-width:100ch;margin:8px 0}
code{font:12px/1.5 var(--mono);overflow-wrap:anywhere}
@media(max-width:1000px){
 .duo{grid-template-columns:minmax(0,45%) minmax(0,55%)}
 section{padding:16px}
 #coverage{text-align:left}
 #coverage strong{font-size:15px}
 th,td{padding:8px 5px;font-size:13px}
}
@media(max-width:800px){
 .duo{display:block}.duo section+section{border-left:0;border-top:1px solid var(--rule)}
 .mast{min-height:0;padding:11px 0;gap:4px 12px}
 #chart{height:260px}
 #map-detail{min-height:0}
 .intro{padding:18px 1px 16px;gap:8px}
 #policies thead,#pairs thead{display:none}
 table,tbody{display:block}
 tbody tr{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-bottom:1px solid var(--rule);padding:8px}
 tbody tr:last-child{border-bottom:0}
 td,td:first-child{display:block;text-align:left;border:0;padding:5px;min-width:0;overflow-wrap:anywhere}
 td:before{content:attr(data-label);display:block;font-size:12px;color:var(--muted)}
 #policies td:first-child,#policies td:last-child{min-width:0;white-space:normal}
 #pairs tr{grid-template-columns:repeat(3,minmax(0,1fr))}
}
@media(max-width:490px){
 .wrap{width:94%}
 .brand{font-size:17px}
 #matrix{gap:1.5px}
 .cell{min-height:max(34px,var(--cell))}
 section{padding:14px 12px}
 .summary{grid-template-columns:repeat(2,1fr)}
 h2{font-size:19px}
 #policies tr{grid-template-columns:repeat(2,minmax(0,1fr))}
 #pairs tr{grid-template-columns:repeat(2,minmax(0,1fr))}
 #coverage{font-size:13px}
 .line{gap:7px}
 #chart{height:236px}
 .filters button{font-size:13px}
}
</style>
</head>
<body>
<header><div class="mast wrap">
<div class="brand">Open Weight Harness</div>
<div id="model" class="small"></div>
</div></header>
<main class="wrap">
<div class="intro">
<div><h1>Attention head sensitivity</h1>
<p>How does removing one head change the probability of a token on its first and repeated appearances?</p></div>
<div id="coverage"></div>
</div>
<div class="surface duo">
<section aria-labelledby="map-heading">
<div class="line"><h2 id="map-heading">Calibration scores</h2><select id="metric" aria-label="Calibration score"></select></div>
<p class="hint" id="map-detail"></p>
<div class="axis">Query head</div>
<div class="grid-scroll"><div id="matrix" aria-label="Layers by query heads"></div></div>
<div class="scale"><span id="low"></span><span id="bar"></span><span id="high"></span></div>
<p class="hint">Darker cells indicate larger magnitudes. + and − show the sign. A centered dot means zero.</p>
<div class="legend"><i class="marker"></i>Corner dot = physically tested. Select a cell to inspect it.</div>
<div id="inspect" aria-live="polite"><div class="line"><strong id="cell-title"></strong><span id="cell-score"></span></div>
<p id="cell-description"></p></div>
</section>
<section aria-labelledby="physical-heading">
<div class="line"><h2 id="physical-heading">Physical ablation</h2><select id="policy" aria-label="Nominating policy"></select></div>
<p class="hint" id="nomination"></p>
<div class="filters" id="families" aria-label="Filter physical measurements"></div>
<div id="unmeasured" hidden>This head has a calibration score only. No physical effect was measured.
<button id="return">Show gradient nominee</button></div>
<div id="measured">
<figure><div class="small">Repeat drop (nats)</div>
<div id="chart"><canvas aria-hidden="true"></canvas><div id="points"></div></div>
<figcaption class="hint">Above the diagonal, the repeat drop exceeds the absolute first-use change. The dashed line marks the 0.10 nat reference.</figcaption>
</figure>
<p id="pair-read" aria-live="polite"></p>
<dl class="summary" id="stats"></dl>
<p id="estimates" class="hint"></p>
</div>
</section>
</div>
<section class="surface" aria-labelledby="compare-heading">
<div class="line"><h2 id="compare-heading">Six nominations</h2><span class="small family-label"></span></div>
<p class="hint">Contrast is repeat drop minus absolute first-use change. Predictions use the gradient estimate on all calibration pairs, regardless of which rule selected the head. Measurements use the selected test pairs. All changes are in nats.</p>
<table id="policies"><thead><tr><th>Rule</th><th>Layer / head</th><th>Predicted contrast</th><th>Measured contrast</th><th>Mean repeat</th><th>Max |first|</th><th>Above line</th><th>Top-1 flips <br>first / repeat</th></tr></thead><tbody></tbody></table>
<p class="hint">Two rules selecting the same head share a measurement. A flip means the highest-scoring token changed. It can occur in either direction.</p>
</section>
<section class="surface" id="pair-section" aria-labelledby="pairs-heading">
<div class="line"><h2 id="pairs-heading">Matched pairs</h2><div id="pair-filter" class="filters"></div></div>
<p class="hint" id="pair-caption"></p>
<table id="pairs"><thead><tr><th>Pair</th><th>Family</th><th>First drop</th><th>Repeat drop</th><th>Contrast</th><th>Top-1 changed</th></tr></thead><tbody></tbody></table>
</section>
<footer>
<p>Each drop is the original target log probability minus its value with one head’s output columns zeroed at every position. A positive drop means a lower target probability. Negative values mean a higher probability.</p>
<p>These measurements describe the supplied pairs. They do not establish a copying mechanism or predict behavior on other inputs.</p>
<p id="dimensions"></p><p>Model state SHA-256 <code id="digest"></code></p>
</footer>
</main>
<noscript>This local report needs JavaScript to draw its charts.</noscript>
<script>__SCRIPT__</script>
</body></html>
"""


_JS = r"""
'use strict';
const data=__REPORT__;
const $=s=>document.querySelector(s);
const make=(tag,text='',cls='')=>{
  const node=document.createElement(tag);
  node.textContent=text;
  node.className=cls;
  return node;
};
const names={gradient:'Gradient',attention:'Attention',activation:'Activation',weight:'Weight',fixed:'Fixed',product:'Product'};
const ruleList=items=>new Intl.ListFormat('en').format(items.map(n=>names[n]));
const notes={
  gradient:'Mean gradient estimate of repeat drop minus absolute first-use change, in nats.',
  attention:'Mean attention from the final repeat query to the earlier token.',
  activation:'Mean repeat activation RMS over valid positions and head channels.',
  weight:'Frobenius norm of this head’s output-projection columns.',
  product:'Mean of repeat attention times activation RMS, multiplied by the output weight norm.'
};
const labels={all:'All families',stdlib:'Standard library',numpy:'NumPy',sample:'Sample'};
const rules=Object.keys(names);
const families=['stdlib','numpy','sample'].filter(f=>data.effects.gradient.some(r=>r.family===f));
const sites=new Map();
const loc=(l,h)=>'Layer '+l+' / Head '+h;
const key=(l,h)=>l*data.query_heads+h;
const number=x=>x===0?'0.000':Math.abs(x)<.0005 || Math.abs(x)>=1000?x.toExponential(2):x.toFixed(3);
const signed=x=>(x>0?'+':'')+number(x);
const flips=r=>r.first_flip?(r.repeat_flip?'Both':'First'):(r.repeat_flip?'Repeat':'Neither');
const dot=f=>make('i','','dot '+f);
const rowsFor=name=>data.effects[name].filter(r=>family==='all'||r.family===family);
const average=(rows,field)=>rows.reduce((s,r)=>s+r[field]/rows.length,0);
const above=rows=>rows.filter(r=>r.selective>0).length+' / '+rows.length;
const changes=rows=>['first_flip','repeat_flip'].map(k=>rows.filter(r=>r[k]).length);
const familiesText=()=>labels[family]+' · '+rowsFor('gradient').length+' test pairs';
const picks=data.nominees;
let metric='gradient',policy='gradient',family=families.length>1?'all':families[0];
let selected,activePair=null;
const cells=[];
for(const rule of rules){
  const {layer,head}=picks[rule],k=key(layer,head);
  if(!sites.has(k))sites.set(k,[]);
  sites.get(k).push(rule);
  if(rule!=='fixed')$('#metric').add(new Option(names[rule],rule));
  $('#policy').add(new Option(names[rule]+' · L'+layer+' H'+head,rule));
}
$('#policy').add(new Option('Untested head',''));
$('#policy').lastChild.disabled=true;
$('#model').textContent=(data.architecture==='gpt_neox'?'GPT-NeoX':'Qwen2')+' · '+data.layers+' layers · '+data.query_heads+' heads per layer';
$('#coverage').append(make('strong',sites.size+' of '+(data.query_heads*data.layers)+' heads tested '),make('span','Six policies · '+data.effects.gradient.length+' matched pairs'));
$('#dimensions').textContent='Query head width '+data.head_dim+' · Vocabulary '+data.vocab.toLocaleString('en-US')+' · Layer and head indices start at zero.';
$('#digest').textContent=data.state_sha256;

function describe(k){
  const l=Math.floor(k/data.query_heads),h=k%data.query_heads;
  const choices=sites.get(k);
  $('#cell-title').textContent=loc(l,h);
  $('#cell-score').textContent=names[metric]+' '+signed(data.maps[metric][l][h]);
  $('#cell-description').textContent=choices?'Nominated by '+ruleList(choices)+'.':'Calibration only. No physical test.';
}
function heatmap(){
  const matrix=$('#matrix'), values=data.maps[metric].flat();
  const lo=Math.min(...values), hi=Math.max(...values);
  // Use a common absolute scale so opposite values of equal magnitude have equal weight.
  const bound=Math.max(Math.abs(lo),Math.abs(hi));
  const shade=v=>Math.round(245-235*(bound?Math.abs(v)/bound:0));
  const paint=v=>{const level=shade(v);return 'rgb('+level+','+level+','+level+')'};
  $('#metric').value=metric;
  $('#map-detail').textContent=notes[metric];
  $('#low').textContent=bound?'Magnitude 0':'All scores are zero';
  $('#high').textContent=bound?number(bound):'';
  $('#bar').style.background='linear-gradient(90deg,'+paint(0)+','+paint(bound)+')';
  matrix.style.setProperty('--heads',data.query_heads);
  matrix.style.setProperty('--cell',Math.min(42,Math.max(26,305/data.layers))+'px');
  matrix.replaceChildren(make('span','L'));
  cells.length=0;
  for(let h=0;h<data.query_heads;h++)matrix.append(make('span',h));
  for(let i=0;i<values.length;i++){
    const l=Math.floor(i/data.query_heads),h=i%data.query_heads;
    if(!h)matrix.append(make('span',l,'layer'));
    const picksHere=sites.get(i);
    const cell=make('button','','cell'+(picksHere?' tested':''));
    const v=values[i];
    cell.textContent=v===0?'·':v<0?'−':'+';
    cell.style.background=paint(v);
    cell.style.color=shade(v)<118?'#fff':v===0?'#616161':'#0a0a0a';
    cell.tabIndex=i===selected?0:-1;
    cell.title=loc(l,h)+' · '+names[metric]+' '+values[i]+(picksHere?' · '+picksHere.map(r=>names[r]).join(', '):' · Untested');
    cell.setAttribute('aria-label',cell.title);
    cell.setAttribute('aria-pressed',String(i===selected));
    cell.onmouseenter=cell.onfocus=()=>describe(i);
    cell.onblur=cell.onmouseleave=()=>describe(selected);
    cell.onclick=()=>{
      const choice=picksHere?.includes(policy)?policy:picksHere?.[0];
      select(choice||'',i);
    };
    cell.onkeydown=e=>{
      const offset={ArrowUp:-data.query_heads,ArrowDown:data.query_heads,ArrowLeft:-1,ArrowRight:1}[e.key];
      if(!offset)return;
      e.preventDefault();
      cells[i+offset]?.focus();
    };
    matrix.append(cell);
    cells.push(cell);
  }
}

function filters(id){
  const root=$(id);root.replaceChildren();
  for(const f of families.length>1?['all',...families]:families){
    const button=make('button');
    if(f!=='all')button.append(dot(f));
    button.append(labels[f]);
    button.setAttribute('aria-pressed',String(f===family));
    button.onclick=()=>{
      family=f;activePair=null;refresh();
      root.querySelector('[aria-pressed=true]').focus({preventScroll:true});
    };
    root.append(button);
  }
}
function pairRead(row){
  const target=$('#pair-read');
  const formatted=row?'First '+signed(row.first_drop)+' · Repeat '+signed(row.repeat_drop)+' · Contrast '+signed(row.selective)+' · Top-1 changed on '+flips(row).toLowerCase()+'.':'Choose a point to read both changes and top-1 flips.';
  target.replaceChildren();
  if(row)target.append(make('strong',labels[row.family]+' '+row.pair+' · '));
  target.append(formatted);
  for(const node of document.querySelectorAll('[data-pair]'))node.classList.toggle('active',Number(node.dataset.pair)===row?.pair);
}
function selectPair(row){
  activePair=activePair?.pair===row.pair?null:row;
  pairRead(activePair);
}
function chart(){
  if(!policy)return;
  const rows=rowsFor(policy);
  const c=$('canvas'), container=$('#chart');
  const w=container.clientWidth,h=container.clientHeight;
  if(!w||!h)return;
  const ratio=window.devicePixelRatio||1;
  c.width=Math.round(w*ratio);c.height=Math.round(h*ratio);
  const ctx=c.getContext('2d');
  ctx.scale(ratio,ratio);
  ctx.font='12px '+getComputedStyle(container).fontFamily;
  const left=56,right=w-18,top=25,bottom=h-45;
  const xmax=Math.max(.12,...rows.map(r=>Math.abs(r.first_drop)*1.08));
  const maxRepeat=Math.max(.10,...rows.map(r=>r.repeat_drop));
  const minRepeat=Math.min(0,...rows.map(r=>r.repeat_drop));
  const pad=(maxRepeat-minRepeat)*.08;
  const ymax=maxRepeat+pad,ymin=minRepeat-pad;
  const X=x=>left+(right-left)*(x/xmax);
  const Y=y=>bottom-(bottom-top)*(y-ymin)/(ymax-ymin);
  function line(x1,y1,x2,y2,color,dash=[]){
    ctx.beginPath();ctx.strokeStyle=color;ctx.setLineDash(dash);
    ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();
  }
  function label(s,x,y,align='center',color='#616161'){
    ctx.fillStyle=color;ctx.textAlign=align;ctx.fillText(s,x,y);
  }
  function ticks(lo,hi,n){
    const raw=(hi-lo)/n,unit=10**Math.floor(Math.log10(raw));
    const step=[1,2,2.5,5,10].find(m=>m*unit>=raw)*unit;
    const result=[];
    for(let i=Math.ceil(lo/step);i<=Math.floor(hi/step);i++)result.push(i*step);
    return result;
  }
  function axis(v,sign=false){
    if(v===0)return '0';
    return (sign&&v>0?'+':'')+(Math.abs(v)>=1000?v.toExponential(1):String(Number(v.toFixed(4))));
  }
  ctx.fillStyle='#fff';ctx.fillRect(left,top,right-left,bottom-top);
  for(const y of ticks(ymin,ymax,Math.floor((bottom-top)/22))){
    line(left,Y(y),right,Y(y),y===0?'#616161':'#dedede');
    label(axis(y,true),left-7,Y(y)+4,'right');
  }
  for(const x of ticks(0,xmax,w<380?3:w<500?5:7)){
    line(X(x),top,X(x),bottom,'#dedede');
    const text=axis(x);
    label(text,Math.min(X(x),w-ctx.measureText(text).width/2-1),bottom+17);
  }
  const end=Math.min(xmax,ymax);
  line(left,Y(0),X(end),Y(end),'#616161');
  line(X(.10),top,X(.10),bottom,'#0a0a0a',[5,3]);
  label('0.10 nat',Math.max(left+23,Math.min(right-24,X(.10))),top-8,'center','#0a0a0a');
  label('Absolute first-use change (nats)',(left+right)/2,h-3);
  const points=$('#points');points.replaceChildren();
  for(const row of rows){
    const point=make('button','','point');
    point.dataset.pair=row.pair;
    point.append(dot(row.family));
    point.style.left=X(Math.abs(row.first_drop))+'px';
    point.style.top=Y(row.repeat_drop)+'px';
    point.title=labels[row.family]+' pair '+row.pair+', first '+row.first_drop+', repeat '+row.repeat_drop;
    point.setAttribute('aria-label',point.title);
    point.onfocus=point.onmouseenter=()=>pairRead(row);
    point.onblur=point.onmouseleave=()=>pairRead(activePair);
    point.onclick=()=>selectPair(row);
    points.append(point);
  }
  pairRead(activePair);
}

function writeRow(selector,values,active){
  const row=make('tr','',''+(active?'active':''));
  const headings=document.querySelectorAll(selector+' th');
  values.forEach((v,index)=>{
    const field=make('td');
    field.dataset.label=headings[index].innerText.replace(/\s+/g,' ');
    field.append(v);
    row.append(field);
  });
  $(selector+' tbody').append(row);
  return row;
}
function compare(){
  $('#policies tbody').replaceChildren();
  for(const rule of rules){
    const p=picks[rule],rows=rowsFor(rule),link=make('button',names[rule]);
    link.onclick=()=>{chooseRule(rule);$('#policy').focus()};
    const peak=Math.max(...rows.map(r=>Math.abs(r.first_drop)));
    const row=writeRow('#policies',[link,'L'+p.layer+' H'+p.head,signed(p.calibration.selective),
      signed(average(rows,'selective')),signed(average(rows,'repeat_drop')),number(peak),
      above(rows),changes(rows).join(' / ')],rule===policy);
    if(peak>.10)row.cells[5].className='alert';
    if(sites.get(key(p.layer,p.head)).length>1)row.cells[1].append(make('span','Shared'));
  }
}
function details(){
  $('#pairs tbody').replaceChildren();
  const p=picks[policy],rows=rowsFor(policy);
  $('#pair-caption').textContent=names[policy]+' · '+loc(p.layer,p.head)+' · '+familiesText()+'. Pair numbers follow the original assignment order.';
  for(const r of rows){
    const button=make('button','Pair '+r.pair);
    const familyName=make('span',labels[r.family]);familyName.prepend(dot(r.family));
    const row=writeRow('#pairs',[button,familyName,signed(r.first_drop),signed(r.repeat_drop),signed(r.selective),flips(r)],false);
    row.dataset.pair=r.pair;
    button.onclick=()=>{
      activePair=r;pairRead(r);
      $('#points [data-pair="'+r.pair+'"]').focus();
    };
  }
  const stats=$('#stats');stats.replaceChildren();
  const firstAbs=rows.reduce((sum,r)=>sum+Math.abs(r.first_drop)/rows.length,0);
  $('#estimates').textContent='Calibration estimated a mean absolute first-use change of '+number(p.calibration.first_abs)
    +' and mean repeat drop of '+signed(p.calibration.repeat)+'. The selected test pairs measured '
    +number(firstAbs)+' and '+signed(average(rows,'repeat_drop'))+' nats, respectively.';
  for(const [name,value] of [
    ['Predicted contrast',signed(p.calibration.selective)],['Measured contrast',signed(average(rows,'selective'))],
    ['Above diagonal',above(rows)],['Top-1 flips',changes(rows).reduce((a,b)=>a+b,0)+' / '+(2*rows.length)]]){
    const item=make('div');item.append(make('dt',name),make('dd',value));stats.append(item);
  }
}
function refresh(){
  filters('#families');filters('#pair-filter');
  $('.family-label').textContent=familiesText();
  $('#policy').value=policy;
  $('#unmeasured').hidden=!!policy;
  $('#measured').hidden=$('#pair-section').hidden=!policy;
  compare();
  if(!policy){
    $('#nomination').textContent=loc(Math.floor(selected/data.query_heads),selected%data.query_heads);
    return;
  }
  const p=picks[policy],others=sites.get(selected).filter(r=>r!==policy);
  let note=policy==='fixed'?'Fixed reference at the first head.':
    names[policy]+' score '+number(p.score)+'. '+(p.ties>1?p.ties+' heads tied for this score.':'');
  if(others.length)note+=' Also chosen by '+ruleList(others)+'.';
  $('#nomination').textContent=note;
  details();
  chart();
}
function select(rule,k){
  if(cells[selected]){cells[selected].setAttribute('aria-pressed','false');cells[selected].tabIndex=-1}
  selected=k;policy=rule;activePair=null;
  cells[k].setAttribute('aria-pressed','true');cells[k].tabIndex=0;
  const box=$('.grid-scroll'), bounds=box.getBoundingClientRect(), cell=cells[k].getBoundingClientRect();
  if(cell.top<bounds.top+22||cell.bottom>bounds.bottom-4)box.scrollTop+=cell.top-bounds.top-bounds.height/2+cell.height/2;
  if(cell.left<bounds.left+31||cell.right>bounds.right-4)box.scrollLeft+=cell.left-bounds.left-bounds.width/2+cell.width/2;
  describe(k);refresh();
}
function chooseRule(rule){
  if(rule!=='fixed')metric=rule;
  const p=picks[rule];
  heatmap();
  select(rule,key(p.layer,p.head));
}
$('#metric').onchange=e=>chooseRule(e.target.value);
$('#policy').onchange=e=>chooseRule(e.target.value);
$('#return').onclick=()=>{chooseRule('gradient');$('#policy').focus()};
chooseRule('gradient');
new ResizeObserver(chart).observe($('#chart'));
"""
