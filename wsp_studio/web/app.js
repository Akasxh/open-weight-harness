(() => {
  'use strict';

  const $ = id => document.getElementById(id);
  function node(tag, className = '', ...children) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    element.append(...children);
    return element;
  }
  const text = (value, className) => node('span', className, String(value));
  const hint = value => node('p', 'hint', value);
  function button(label, action, style = '') {
    const control = node('button', style, label);
    control.type = 'button';
    control.addEventListener('click', action);
    return control;
  }
  function select(label, entries, selected, change) {
    const control = node('select');
    control.setAttribute('aria-label', label);
    for (const [value, name] of entries) control.add(new Option(name, value));
    control.value = selected;
    control.addEventListener('change', () => change(control.value));
    return control;
  }
  function table(headers) {
    const head = node('tr');
    for (const title of headers) {
      const column = node('th', '', title);
      column.scope = 'col';
      head.append(column);
    }
    const body = node('tbody');
    return [node('table', '', node('thead', '', head), body), body];
  }
  function scrollArea(label, content) {
    const region = node('div', 'scroll-area', content);
    region.setAttribute('role', 'region');
    region.setAttribute('aria-label', label);
    region.tabIndex = 0;
    return region;
  }

  const format = new Intl.NumberFormat('en-US', {maximumSignificantDigits: 6});
  function number(value) {
    if (!Number.isFinite(value)) return '—';
    if (value === 0) return '0';
    if (Number.isSafeInteger(value)) return value.toLocaleString('en-US');
    if (Math.abs(value) < .0001 || Math.abs(value) >= 1e10) return value.toExponential(4);
    return format.format(value);
  }
  function numeric(value, sign = false) {
    const content = text((sign && value > 0 ? '+' : '') + number(value), 'num');
    if (Number.isFinite(value)) content.title = String(value);
    return content;
  }
  function time(value, date = false) {
    const parsed = new Date(value);
    if (!Number.isFinite(parsed.getTime())) return 'Time unavailable';
    const iso = parsed.toISOString();
    return (date ? iso.slice(0, 10) + ' ' : '') + iso.slice(11, 19);
  }
  const capitalize = value => value.charAt(0).toUpperCase() + value.slice(1);
  const counted = (n, description) => number(n) + ' ' + description + (n === 1 ? '' : 's');
  const status = (message, style = '') => text(message, 'status ' + style);

  // Pair membership and both booleans are required to infer a transition.
  const labels = {fixed: 'Fixed', lost: 'Lost', kept: 'Retained', missed: 'Missed', invalid: 'Invalid'};
  function outcome(pair) {
    if (typeof pair.before !== 'boolean' || typeof pair.after !== 'boolean') return 'invalid';
    if (pair.before) return pair.after ? 'kept' : 'lost';
    return pair.after ? 'fixed' : 'missed';
  }
  function tally(pairs) {
    const counts = {fixed: 0, lost: 0, kept: 0, missed: 0, invalid: 0};
    for (const pair of pairs) counts[outcome(pair)]++;
    return counts;
  }

  let runs = [], current = null, cursor = 0, live = false, follow = false;
  let timer = 0, selectedMetric = null, rendered = '';
  let pinned = null, pendingLink = null;
  function clearLink() {
    pendingLink = null;
    $('link-warning').hidden = true;
    $('link-warning').textContent = '';
  }
  function linkWarning(message) {
    const notice = $('link-warning');
    if (notice.textContent !== message) notice.textContent = message;
    notice.hidden = false;
  }
  function resolveLink() {
    if (!pendingLink) return;
    const {id, step} = pendingLink;
    const run = runs.find(item => item.id === id);
    if (!run || step > run.events.length) {
      const missing = !run ? 'Run “' + id + '” is unavailable.' :
        'Step ' + step + ' is unavailable in “' + id + '”. This run has ' + counted(run.events.length, 'step') + '.';
      const waiting = live && (!run || run.status === 'running');
      linkWarning(missing + (waiting ? ' Waiting for the live feed.' : ' Check the link or select another run.'));
      if (!waiting) pendingLink = null;
      return;
    }
    clearLink();
    $('run').value = $('run').title = run.id;
    pinned = null;
    choose(run, step ?? run.events.length);
    // A live header may arrive before the first batch of events.
    if (live && !step && !run.events.length && run.status === 'running') pendingLink = {id, step};
  }
  function readLink() {
    clearLink();
    const hash = location.hash;
    if (!hash || hash === '#detail') return;
    // Match the recorder's slug grammar. A fragment is a selection, never a path.
    const match = /^#run=([a-zA-Z0-9][a-zA-Z0-9._-]{0,95})(?:&step=([1-9][0-9]{0,15}))?$/.exec(hash);
    if (!match || (match[2] && !Number.isSafeInteger(Number(match[2])))) {
      linkWarning('Invalid step link. Use #run=ID or #run=ID&step=1 with a positive whole step number.');
      return;
    }
    follow = false;
    stop();
    pendingLink = {id: match[1], step: match[2] ? Number(match[2]) : null};
    resolveLink();
  }
  function jump(index) {
    clearLink();
    if (!current || !current.events.length) return;
    follow = false;
    stop();
    move(index);
    const detail = $('detail');
    if (detail.getBoundingClientRect().top < $('transport').offsetHeight - 2) {
      detail.scrollIntoView({block: 'start'});
    }
  }
  function choose(run, step = run.events.length) {
    if (run.id !== current?.id) pinned = null;
    current = run;
    cursor = Math.max(0, step - 1);
    selectedMetric = null;
    rendered = '';
    overview();
    activity();
    move(cursor);
  }
  function overview() {
    const {kind, task, title, model, actor, goal, started} = current;
    const state = current.status;
    const label = state === 'running' && !live ? 'Running at capture' : capitalize(state);
    const badges = node('div', 'badges', status(kind, 'kind'), status(label, state), text(task, 'task'));
    $('run-heading').replaceChildren(badges, node('h1', '', title));
    if (goal) $('run-heading').append(node('p', 'goal', goal));

    const facts = node('dl', 'facts');
    for (const [name, value] of [['Model', model], ['Actor', actor], ['Started', time(started, true) + ' UTC']]) {
      facts.append(node('div', '', node('dt', '', name), node('dd', '', value)));
    }
    $('run-facts').replaceChildren(facts);

    // These are counts of steps across the run, never sums of repeated cases.
    const losses = [], invalids = [], failures = [];
    current.events.forEach((event, i) => {
      const counts = tally(event.pairs);
      if (counts.lost) losses.push(i);
      if (counts.invalid) invalids.push(i);
      if (event.action === 'fail') failures.push(i);
    });
    const warnings = $('run-warning');
    warnings.replaceChildren();
    if (state === 'failed') warnings.append(text('Run failed. Results may be incomplete.', 'danger'));
    for (const [indices, message] of [[failures, 'reporting failure'], [losses, 'with losses'], [invalids, 'with invalid pairs']]) {
      if (!indices.length) continue;
      const control = button(counted(indices.length, 'step') + ' ' + message, () => {
        jump(indices.find(i => i > cursor) ?? indices[0]);
      }, 'issue');
      control.title = 'Go to the next flagged step';
      warnings.append(control);
    }
  }
  function activity() {
    const list = $('activity');
    const scroll = list.scrollTop;
    list.replaceChildren();
    current.events.forEach((event, index) => {
      const line = node('span', 'event-line', text(capitalize(event.action)), text(time(event.at), 'clock'));
      const copy = node('span', 'event-copy', line, text(event.title, 'event-title'));
      const counts = tally(event.pairs);
      const markers = node('span', 'markers');
      if (counts.fixed) markers.append(text(number(counts.fixed) + ' fixed', 'gain'));
      if (counts.lost) markers.append(text(number(counts.lost) + ' lost', 'danger'));
      if (counts.invalid) markers.append(text(number(counts.invalid) + ' invalid', 'danger'));
      if (event.action === 'fail') markers.append(text('Failure', 'danger'));
      if (markers.childNodes.length) copy.append(markers);
      const control = button(text(event.step, 'step-index'), () => jump(index), 'event');
      control.append(copy);
      control.title = event.title;
      list.append(node('li', '', control));
    });
    list.scrollTop = scroll;
  }
  function costs(events) {
    const box = $('cost');
    const ledger = node('details', 'ledger', node('summary', '', 'Recorded costs'));
    ledger.open = box.firstChild?.open ?? matchMedia('(min-width: 951px)').matches;
    box.replaceChildren(ledger);
    const totals = new Map();
    for (const event of events) {
      for (const [key, value] of Object.entries(event.cost)) {
        totals.set(key, (totals.get(key) ?? 0) + value);
      }
    }
    if (!totals.size) {
      ledger.append(hint('No cost entries through this step.'));
      return;
    }
    const [grid, body] = table(['Unit', 'Step', 'To date']);
    const now = events.at(-1).cost;
    for (const [unit, total] of totals) {
      body.append(node('tr', '', node('th', '', unit),
        node('td', '', numeric(now[unit])), node('td', '', numeric(total))));
    }
    ledger.append(grid, hint('Totals through step ' + events.at(-1).step + '. A dash means unreported.'));
  }

  function controls() {
    const count = current?.events.length || 0;
    const playing = Boolean(timer);
    $('play').disabled = $('speed').disabled = $('scrub').disabled = count < 2;
    $('prev').disabled = !cursor;
    $('next').disabled = cursor >= count - 1;
    $('play-icon').toggleAttribute('hidden', playing);
    $('pause-icon').toggleAttribute('hidden', !playing);
    const verb = playing ? 'Pause' : 'Play';
    $('play').setAttribute('aria-label', verb);
    $('play').title = verb + ' (Space)';
    $('scrub').max = Math.max(1, count);
    $('scrub').value = cursor + 1;
    const progress = count > 1 ? cursor / (count - 1) : 0;
    $('scrub').style.setProperty('--progress', (100 * progress) + '%');
    const position = count ? 'Step ' + (cursor + 1) + ' of ' + count : 'No steps';
    $('position').textContent = position;
    const link = $('permalink');
    link.hidden = !count;
    if (count) link.setAttribute('href', '#run=' + current.id + '&step=' + (cursor + 1));
    else link.removeAttribute('href');
    $('scrub').setAttribute('aria-valuetext', position);
    const latest = $('latest');
    latest.disabled = !live && cursor >= count - 1;
    if (live) {
      latest.setAttribute('aria-pressed', String(follow));
      latest.textContent = follow ? 'Following latest' : 'Follow latest';
      latest.title = follow ? 'Stay on this step' : 'Track the newest run and its newest step';
    }
  }
  function revealActivity(rail, active) {
    // Scroll only the local rail. Live updates never move the document.
    const bounds = active.getBoundingClientRect(), frame = rail.getBoundingClientRect();
    if (bounds.bottom > frame.bottom) rail.scrollTop += bounds.bottom - frame.bottom;
    if (bounds.top < frame.top) rail.scrollTop += bounds.top - frame.top;
    if (bounds.right > frame.right - 10) rail.scrollLeft += bounds.right - frame.right + 10;
    if (bounds.left < frame.left + 10) rail.scrollLeft += bounds.left - frame.left - 10;
  }
  window.addEventListener('resize', () => {
    const active = $('activity').querySelector('[aria-current]');
    if (current && active) revealActivity($('activity'), active);
  });
  function move(index) {
    const all = current.events;
    cursor = Math.max(0, Math.min(index, all.length - 1));
    controls();
    const rail = $('activity');
    rail.querySelector('[aria-current]')?.removeAttribute('aria-current');
    if (!all.length) {
      $('detail').replaceChildren(node('h2', '', live && current.status === 'running' ?
        'Waiting for the first step' : 'No steps recorded'));
      $('cost').replaceChildren();
      return;
    }
    const active = rail.children[cursor].firstChild;
    active.setAttribute('aria-current', 'step');
    revealActivity(rail, active);

    const events = all.slice(0, cursor + 1);
    const key = JSON.stringify([current.id, events]);
    if (key === rendered) {
      if (pinned !== null && $('case-history')?.querySelectorAll('tbody tr').length !== all.length) caseHistory();
      return;
    }
    rendered = key;
    const event = events.at(-1);
    $('announcement').textContent = 'Step ' + event.step + '. ' + event.title;
    costs(events);
    inspector(events);
    caseHistory();
  }
  function stop() {
    clearTimeout(timer);
    timer = 0;
    controls();
  }
  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (cursor + 1 >= current.events.length - 1) stop();
      else schedule();
      move(cursor + 1);
    }, 2000 / Number($('speed').value));
  }
  function play() {
    clearLink();
    if (timer) return stop();
    if (!current || current.events.length < 2) return;
    follow = false;
    schedule();
    move(cursor === current.events.length - 1 ? 0 : cursor);
  }

  const grade = value => value === true ? 'Correct' : value === false ? 'Wrong' : 'Unknown';

  // A pin follows one explicit ID within one run, including steps without that ID.
  function caseHistory() {
    $('case-history')?.remove();
    if (pinned === null) return;
    const panel = node('section', 'case-history');
    panel.id = 'case-history';
    panel.setAttribute('aria-label', 'Case history for ' + pinned);
    const title = node('h3', '', 'Case history ', node('code', '', pinned));
    const unpin = button('Unpin', () => {
      const origin = Array.from(document.querySelectorAll('.case-link')).find(link => link.textContent === pinned);
      pinned = null;
      panel.remove();
      origin?.removeAttribute('aria-current');
      (origin || document.querySelector('.case-search') || $('detail')).focus();
    }, 'unpin');
    const [grid, body] = table(['Step and comparison', 'Group', 'Before', 'After', 'Outcome']);
    let active;
    current.events.forEach((event, index) => {
      const pair = event.pairs.find(item => item.id === pinned);
      const key = pair ? outcome(pair) : null;
      const group = pair ? pair.group : 'Unknown';
      const result = key ? labels[key] : 'Not listed';
      const link = button('Step ' + event.step + ' · ' + event.title, () => {
        jump(index);
        $('detail').focus({preventScroll: true});
        $('detail').scrollIntoView({block: 'start'});
      }, 'step-link');
      const label = node('th', '', link, text(event.tags.comparison || event.tags.contrast || 'Comparison unspecified', 'comparison'),
        text(group + ' · ' + result, 'compact-result ' + (key || '')));
      label.scope = 'row';
      const row = node('tr', '', label, node('td', '', group), node('td', '', grade(pair?.before)),
        node('td', '', grade(pair?.after)), node('td', key || '', result));
      if (index === cursor) {
        link.setAttribute('aria-current', 'step');
        active = row;
      }
      body.append(row);
    });
    const frame = scrollArea('All steps for case ' + pinned, grid);
    panel.append(node('div', 'section-title', title, unpin),
      hint('All recorded steps. Compare before and after within each row. The reference can change.'),
      frame);
    $('detail').querySelector('.intro').after(panel);
    if (active) {
      const bounds = active.getBoundingClientRect();
      const viewport = frame.getBoundingClientRect();
      if (bounds.bottom > viewport.bottom) frame.scrollTop += bounds.bottom - viewport.bottom;
    }
  }

  function caseLink(id) {
    const link = button(id, () => {
      clearLink();
      follow = false;
      stop();
      document.querySelector('.case-link[aria-current]')?.removeAttribute('aria-current');
      pinned = id;
      link.setAttribute('aria-current', 'true');
      caseHistory();
      const panel = $('case-history');
      panel.querySelector('.step-link[aria-current]').focus({preventScroll: true});
      panel.scrollIntoView({block: 'start'});
    }, 'case-link');
    link.title = 'Pin ' + id + ' across this run';
    if (pinned === id) link.setAttribute('aria-current', 'true');
    return link;
  }

  function pairsPanel(event) {
    const panel = node('section', 'pairs');
    const top = node('div', 'section-title', node('h3', '', 'Paired outcomes'));
    const search = node('input', 'case-search');
    search.type = 'search';
    search.placeholder = 'Find case ID';
    search.setAttribute('aria-label', 'Search case IDs');
    search.addEventListener('input', show);
    const tools = node('div', 'case-tools', search);
    top.append(tools);
    const groups = Array.from(new Set(event.pairs.map(pair => pair.group)));
    const allGroups = [['', 'All groups'], ...groups.map((group, i) => [String(i), group])];
    let pairs = event.pairs, filter = 'all';
    const summary = node('div', 'pair-summary');
    const bar = node('div', 'case-bar');
    bar.setAttribute('aria-hidden', 'true');
    const filters = node('div', 'filters');
    filters.setAttribute('role', 'group');
    filters.setAttribute('aria-label', 'Filter cases by outcome');
    const results = node('div', 'results');
    const message = hint('');
    message.setAttribute('aria-live', 'polite');
    function show() {
      const query = search.value.toLowerCase();
      const shown = pairs.filter(pair => (filter === 'all' || outcome(pair) === filter) &&
        pair.id.toLowerCase().includes(query));
      for (const control of filters.children) {
        control.setAttribute('aria-pressed', String(control.value === filter));
      }
      const [grid, body] = table(['Case ID', 'Group', 'Before', 'After', 'Outcome']);
      for (const pair of shown) {
        const key = outcome(pair);
        const id = node('th', '', node('span', 'case-id', caseLink(pair.id)),
          text(pair.group + ' · ' + labels[key], 'compact-result ' + key));
        body.append(node('tr', '', id, node('td', '', pair.group),
          node('td', '', grade(pair.before)), node('td', '', grade(pair.after)),
          node('td', key, labels[key])));
      }
      message.textContent = shown.length ?
        'Showing ' + number(shown.length) + ' of ' + counted(pairs.length, 'pair') + '. Select an ID to follow it through the run.' :
        'No matching IDs. Clear the search or change the filters.';
      results.replaceChildren(scrollArea('Paired outcomes by case ID', grid));
    }
    function update() {
      const counts = tally(pairs);
      // Match record.tally: count known correct labels over every assigned ID.
      const before = pairs.filter(pair => pair.before === true).length;
      const after = pairs.filter(pair => pair.after === true).length;
      filter = 'all';
      const lead = node('div', 'correct', text(counts.invalid ? 'Known correct ' : 'Correct '),
        numeric(before), text(' → '), numeric(after), text(' of ' + number(pairs.length) + ' assigned'));
      summary.replaceChildren(lead);
      if (counts.lost) summary.append(text(counted(counts.lost, 'correct case') + ' lost', 'loss-flag'));
      if (counts.invalid) summary.append(text(number(counts.invalid) + ' invalid or abstained', 'loss-flag'));
      bar.replaceChildren();
      filters.replaceChildren();
      for (const [key, count] of Object.entries({all: pairs.length, ...counts})) {
        if (key !== 'all' && count) {
          const segment = text('', key);
          segment.style.flexGrow = count;
          bar.append(segment);
        }
        const control = button(key === 'all' ? 'All' : labels[key], () => {
          filter = key;
          show();
        }, 'filter ' + key);
        control.append(numeric(count));
        control.value = key;
        control.disabled = !count;
        filters.append(control);
      }
      show();
    }
    if (groups.length > 1) {
      tools.append(select('Filter pairs by group', allGroups, '', index => {
        pairs = index === '' ? event.pairs : event.pairs.filter(pair => pair.group === groups[index]);
        update();
      }));
    }
    panel.append(top, summary, bar, filters, results, message);
    update();
    return panel;
  }

  function changesPanel(event) {
    const changes = node('section', 'changes', node('h3', '', 'Tensor changes'));
    const [grid, body] = table(['Tensor / shape', 'Changed', 'L2', 'Relative L2', 'Max |Δ|']);
    for (const item of event.changes) {
      const details = node('details', 'digest');
      const name = node('summary', '', item.name, text(item.shape.join(' × ') || 'scalar', 'shape'));
      details.append(name);
      for (const key of ['before', 'after']) {
        details.append(node('div', '', text(capitalize(key)), node('code', '', item[key])));
      }
      const relative = numeric(item.relative);
      if (item.relative == null) relative.title = 'Undefined at zero reference norm';
      body.append(node('tr', '', node('th', '', details), node('td', '', numeric(item.changed)),
        node('td', '', numeric(item.l2)), node('td', '', relative), node('td', '', numeric(item.max_abs))));
    }
    changes.append(scrollArea('Tensor measurements and digests', grid),
      hint('Expand a tensor to compare its fingerprints. Relative L2 is undefined at zero reference norm.'));
    return changes;
  }

  // Each line joins only adjacent reported observations. A missing value is a gap.
  function trajectory(events, key) {
    const points = events.filter(event => Object.hasOwn(event.metrics, key));
    const values = points.map(event => event.metrics[key]);
    const low = Math.min(...values), high = Math.max(...values);
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 380 121');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', key + ' by step. Values in the history table below.');
    function shape(name, attrs, value) {
      const element = document.createElementNS(svg.namespaceURI, name);
      for (const [attr, data] of Object.entries(attrs)) element.setAttribute(attr, data);
      if (value != null) element.textContent = value;
      svg.append(element);
      return element;
    }
    const x = step => 94 + 265 * (step - 1) / Math.max(1, events.length - 1);
    const scale = Math.max(Math.abs(low), Math.abs(high)) || 1;
    const y = value => high === low ? 52 :
      89 - 74 * (value / scale - low / scale) / (high / scale - low / scale);
    for (const value of new Set([low, high])) {
      shape('line', {x1: 94, y1: y(value), x2: 359, y2: y(value), class: 'gridline'});
      shape('text', {x: 84, y: y(value) + 4, 'text-anchor': 'end'}, number(value));
    }
    const stride = Math.max(1, Math.ceil(events.length / 7));
    for (const event of events) {
      if (event.step !== events.length &&
          ((event.step - 1) % stride || event.step > events.length - stride)) continue;
      shape('text', {x: x(event.step), y: 112, 'text-anchor': 'middle'}, event.step);
    }
    shape('text', {x: 84, y: 112, 'text-anchor': 'end'}, 'Step');
    let previous;
    for (const point of points) {
      const step = point.step, value = point.metrics[key];
      if (previous && previous.step + 1 === step) {
        shape('line', {x1: x(previous.step), y1: y(previous.metrics[key]), x2: x(step), y2: y(value), class: 'trace'});
      }
      const dot = shape('circle', {cx: x(step), cy: y(value), r: step === events.length ? 4.5 : 3, class: 'point'});
      const title = document.createElementNS(svg.namespaceURI, 'title');
      title.textContent = 'Step ' + step + ' · ' + value;
      dot.append(title);
      previous = point;
    }
    return svg;
  }
  function metricsPanel(events) {
    const keys = Array.from(new Set(events.flatMap(event => Object.keys(event.metrics))));
    const currentMetrics = events.at(-1).metrics;
    const records = keys.map(key => ({
      key, points: events.filter(event => Object.hasOwn(event.metrics, key))
    }));
    const panel = node('section', 'metrics', node('h3', '', 'Step metrics'));
    const graph = node('div', 'graph');
    const repeated = records.filter(row => row.points.length > 1);
    const comparable = repeated.some(row => Object.hasOwn(currentMetrics, row.key));
    const [grid, body] = table(comparable ? ['Metric', 'Value', 'Change'] : ['Metric', 'Value']);
    const series = select('Metric history', keys.map(key => [key, key]), '', pick);
    const controls = new Map();
    function pick(key) {
      selectedMetric = key;
      series.value = key;
      for (const [id, control] of controls) control.setAttribute('aria-pressed', String(id === key));
      const record = records.find(row => row.key === key);
      const [history, rows] = table(['Step', key]);
      for (const event of events) {
        rows.append(node('tr', '', node('th', '', String(event.step)), node('td', '', numeric(event.metrics[key]))));
      }
      const details = node('details', 'history', node('summary', '', 'Values by step'),
        scrollArea('Values for ' + key, history));
      const note = record.points.length === 1 ?
        'One value reported at step ' + record.points[0].step + '.' : 'Gaps indicate unreported values.';
      graph.replaceChildren(trajectory(events, key), hint(note), details);
    }
    for (const {key, points} of records) {
      if (!Object.hasOwn(currentMetrics, key)) continue;
      const previous = points.at(-2);
      const delta = previous ? currentMetrics[key] - previous.metrics[key] : null;
      const control = button(key, () => pick(key), 'metric-choice');
      controls.set(key, control);
      const change = node('td', '', numeric(delta, true));
      if (previous) change.append(text(' vs step ' + previous.step, 'from'));
      const row = node('tr', '', node('th', '', control), node('td', '', numeric(currentMetrics[key])));
      if (comparable) row.append(change);
      body.append(row);
    }
    panel.append(grid);
    if (comparable) panel.append(hint('Compared with each metric’s previous reported step.'));
    if (events.length > 1) {
      const history = node('details', 'series', node('summary', '', 'Metric history'), series, graph);
      history.open = !!repeated.length;
      series.addEventListener('change', () => { history.open = true; });
      for (const control of controls.values()) {
        control.addEventListener('click', () => { history.open = true; });
      }
      panel.append(history);
      pick(keys.includes(selectedMetric) && Object.hasOwn(currentMetrics, selectedMetric) ? selectedMetric :
        repeated.find(row => Object.hasOwn(currentMetrics, row.key))?.key ??
        repeated[0]?.key ?? Object.keys(currentMetrics)[0] ?? keys[0]);
    } else {
      for (const control of controls.values()) control.replaceWith(text(control.textContent));
    }
    return panel;
  }

  function heatmap(plot) {
    const panel = node('section', 'heatmap', node('h3', '', plot.title));
    const values = plot.z.flat().filter(Number.isFinite);
    if (!values.length || !plot.x.length || !plot.y.length) {
      panel.append(hint('No values were supplied for this map.'));
      return panel;
    }
    const min = Math.min(...values), max = Math.max(...values);
    const compact = values.every(value => Number.isInteger(value) && String(value).length <= 3);
    const bound = Math.max(Math.abs(min), Math.abs(max));
    const signed = min < 0 && max > 0;
    const light = [236, 240, 235], positive = [1, 108, 96], negative = [190, 73, 54];
    const low = signed ? -bound : min === max ? Math.min(0, min) : min;
    const high = signed ? bound : min === max ? Math.max(0, max) : max;
    function color(value) {
      if (!Number.isFinite(value)) return 'transparent';
      const target = value < 0 ? negative : positive;
      const amount = signed ? Math.abs(value) / bound :
        high === low ? 0 : (value < 0 ? high - value : value - low) / (high - low);
      return 'rgb(' + light.map((v, i) => Math.round(v + (target[i] - v) * amount)).join(',') + ')';
    }
    const top = node('tr', '', node('td'));
    const body = node('tbody');
    const grid = node('table', 'matrix', node('thead', '', top), body);
    grid.setAttribute('aria-label', plot.title);
    grid.style.setProperty('--columns', plot.x.length);
    grid.style.setProperty('--label-width', Math.max(36, Math.floor(330 / plot.x.length)) + 'px');
    const readout = node('output', 'readout');
    const legend = node('div', 'legend', numeric(low));
    const scale = text('', 'scale');
    scale.style.background = 'linear-gradient(to right,' + color(low) + ',' +
      (signed ? color(0) + ',' : '') + color(high) + ')';
    legend.append(scale, numeric(high));
    if (signed) legend.append(text('Centered at zero', 'hint'));
    for (const x of plot.x) {
      const label = text(x);
      label.title = x;
      const header = node('th', '', label);
      header.scope = 'col';
      top.append(header);
    }

    const tiles = [];
    let selected;
    function inspect(tile) {
      if (selected === tile) return;
      if (selected) {
        selected.tabIndex = -1;
        selected.classList.remove('active');
      }
      selected = tile;
      tile.classList.add('active');
      tile.tabIndex = 0;
      readout.textContent = tile.title;
    }
    let peak;
    plot.y.forEach((y, row) => {
      const rowLabel = text(y);
      rowLabel.title = y;
      const header = node('th', '', rowLabel);
      header.scope = 'row';
      const line = node('tr', '', header);
      const rowTiles = [];
      plot.x.forEach((x, col) => {
        const value = plot.z[row]?.[col];
        const cell = button('', () => inspect(cell), 'tile');
        cell.title = y + ' / ' + x + ' = ' + (Number.isFinite(value) ? value : 'Unreported');
        cell.setAttribute('aria-label', cell.title);
        cell.tabIndex = -1;
        const fill = color(value);
        cell.style.backgroundColor = fill;
        if (Number.isFinite(value)) {
          const short = Number(value.toPrecision(3)).toString();
          const [r, g, b] = fill.slice(4, -1).split(',').map(v => Number(v) / 255);
          const linear = n => n <= .04045 ? n / 12.92 : ((n + .055) / 1.055) ** 2.4;
          const luminance = .2126 * linear(r) + .7152 * linear(g) + .0722 * linear(b);
          cell.style.color = luminance < .18 ? 'white' : '#071511';
          cell.append(text(short, compact ? 'cell-value short' : 'cell-value'));
        }
        cell.addEventListener('focus', () => inspect(cell));
        cell.addEventListener('pointerenter', () => {
          if (!grid.contains(document.activeElement)) inspect(cell);
        });
        cell.addEventListener('keydown', event => {
          const offsets = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]};
          if (!Object.hasOwn(offsets, event.key)) return;
          const [dx, dy] = offsets[event.key];
          event.preventDefault();
          tiles[row + dx]?.[col + dy]?.focus();
        });
        if (!peak && Math.abs(value) === bound) peak = cell;
        line.append(node('td', '', cell));
        rowTiles.push(cell);
      });
      tiles.push(rowTiles);
      body.append(line);
    });
    inspect(peak || tiles[0][0]);
    panel.append(legend, node('div', 'matrix-frame', grid), readout);
    return panel;
  }

  function inspector(events) {
    const event = events.at(-1);
    const detail = $('detail');
    const heading = node('div', 'event-meta',
      text('Step ' + event.step), status(capitalize(event.action), event.action === 'fail' ? 'failed' : 'action'),
      text(time(event.at) + ' UTC', 'clock'));
    const intro = node('div', 'intro', heading, node('h2', '', event.title));
    if (event.note) intro.append(node('p', 'note', event.note));
    if (event.pairs.length) {
      const counts = tally(event.pairs);
      const summary = button(text(number(counts.fixed) + ' fixed', 'gain'), () => {
        const cases = detail.querySelector('.pairs');
        cases.scrollIntoView({block: 'start'});
        cases.querySelector('.filter[aria-pressed=true]').focus({preventScroll: true});
      }, 'outcomes-jump');
      summary.append(text(number(counts.lost) + ' lost', counts.lost ? 'danger' : ''),
        text(number(counts.invalid) + ' invalid', counts.invalid ? 'danger' : ''));
      summary.title = 'Jump to all paired outcomes';
      intro.append(summary);
    }
    const tags = Object.entries(event.tags);
    if (tags.length) {
      const tagList = node('dl', 'tags');
      for (const [key, value] of tags) tagList.append(node('dt', '', key), node('dd', '', value));
      intro.append(node('details', 'tag-list', node('summary', '', counted(tags.length, 'tag')), tagList));
    }
    detail.replaceChildren(intro);
    const evidence = new Map();
    for (const kind of ['plots', 'pairs', 'changes']) {
      const source = [...events].reverse().find(step => step[kind].length);
      if (!source) continue;
      if (!evidence.has(source)) evidence.set(source, []);
      evidence.get(source).push(kind);
    }
    function section(source, kinds, metrics = false) {
      const container = node('div', 'evidence');
      if (source !== event) {
        const link = button('Step ' + source.step + ' · ' + source.title,
          () => jump(source.step - 1), 'origin');
        container.append(link);
      }
      const plots = kinds.includes('plots') ? source.plots.map(heatmap) : [];
      if (metrics) plots.push(metricsPanel(events));
      if (kinds.includes('pairs') && plots.length === 1 && !metrics) plots.push(pairsPanel(source));
      else if (kinds.includes('pairs')) container.append(pairsPanel(source));
      if (plots.length) {
        const visuals = node('div', 'visuals', ...plots);
        container.insertBefore(visuals, container.querySelector('.pairs'));
      }
      if (kinds.includes('changes')) container.append(changesPanel(source));
      detail.append(container);
    }
    const measured = Object.keys(event.metrics).length > 0;
    if (evidence.has(event) || measured) section(event, evidence.get(event) || [], measured);
    if (!event.pairs.length && measured) intro.append(hint('No paired outcomes reported at this step.'));
    evidence.delete(event);
    if (evidence.size) {
      detail.append(node('div', 'earlier', node('h2', '', 'Earlier evidence'),
        hint('The results below apply only to their linked steps.')));
      for (const [source, kinds] of evidence) {
        section(source, kinds);
      }
    }
  }

  function apply(payload) {
    if (payload.version !== 1 || !Array.isArray(payload.runs)) throw new Error('Unsupported data');
    const nextRuns = payload.runs;
    if (current && JSON.stringify(runs) === JSON.stringify(nextRuns)) return;
    const menuChanged = runs.length !== nextRuns.length || runs.some((run, i) =>
      run.id !== nextRuns[i].id || run.title !== nextRuns[i].title);
    runs = nextRuns;
    $('empty').hidden = !!runs.length;
    $('workspace').hidden = !runs.length;
    if (!runs.length) {
      current = null;
      stop();
      $('empty-title').textContent = live ? 'Waiting for a run' : 'No runs in this replay';
      $('empty-message').textContent = live ?
        'Start a recorded run. Its steps will appear here as they arrive.' :
        'Open an export containing recorded steps to inspect the run.';
      return;
    }
    const picker = $('run');
    if (menuChanged) picker.replaceChildren(...runs.map(run => {
      const name = /^[a-f0-9]{32}$/.test(run.id) ? run.title + ' / ' + run.id : run.id + ' · ' + run.title;
      return new Option(name, run.id);
    }));
    const next = (follow ? null : runs.find(run => run.id === current?.id)) ?? runs.at(-1);
    picker.value = next.id;
    picker.title = next.id;
    if (!current || current.id !== next.id) {
      stop();
      choose(next);
    } else if (JSON.stringify(current) !== JSON.stringify(next)) {
      current = next;
      overview();
      activity();
      move(follow ? current.events.length - 1 : cursor);
    }
    resolveLink();
  }

  function connection(error = false) {
    $('source').textContent = error ? 'Disconnected' : live ? 'Live feed' : 'Offline replay';
    $('source').className = error ? 'danger' : live ? 'connected' : '';
    $('alert').hidden = !error;
    if (error) $('alert').textContent =
      'Live updates stopped. Showing the last received data while reconnecting.';
  }
  async function poll() {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 6000);
    try {
      const response = await fetch('/api/runs', {cache: 'no-store', signal: controller.signal});
      if (!response.ok) throw new Error('Update failed');
      const packet = await response.json();
      if (packet.live !== true) throw new Error('Unexpected feed');
      apply(packet);
      connection();
    } catch {
      connection(true);
    } finally {
      clearTimeout(timeout);
      setTimeout(poll, 1000);
    }
  }

  window.addEventListener('hashchange', () => {
    $('step-address').close();
    readLink();
    if (location.hash && location.hash !== '#detail') window.scrollTo(0, 0);
  });
  $('permalink').addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    $('fragment').value = $('permalink').getAttribute('href');
    $('step-address').showModal();
    $('fragment').select();
  });
  $('close-address').addEventListener('click', () => $('step-address').close());
  $('run').addEventListener('change', () => {
    clearLink();
    follow = false;
    stop();
    choose(runs.find(run => run.id === $('run').value));
    $('run').title = current.id;
  });
  $('play').addEventListener('click', play);
  $('prev').addEventListener('click', () => jump(cursor - 1));
  $('next').addEventListener('click', () => jump(cursor + 1));
  $('speed').addEventListener('change', () => { if (timer) schedule(); });
  $('scrub').addEventListener('input', () => jump(Number($('scrub').value) - 1));
  $('latest').addEventListener('click', () => {
    clearLink();
    if (!live) return jump(current.events.length - 1);
    follow = !follow;
    stop();
    if (follow) {
      const newest = runs.at(-1);
      $('run').value = $('run').title = newest.id;
      choose(newest);
    }
  });
  $('help').addEventListener('click', () => $('shortcuts').showModal());
  $('close-help').addEventListener('click', () => $('shortcuts').close());
  document.addEventListener('keydown', event => {
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || $('shortcuts').open || $('step-address').open) return;
    if (event.target.closest('input, select')) return;
    if (event.key === '?') {
      $('shortcuts').showModal();
      return;
    }
    if (!current || (event.target.closest('.scroll-area') && !event.target.matches('.step-link'))) return;
    if (event.key === ' ' && event.target.closest('button, summary')) return;
    const actions = {
      ' ': play, ArrowLeft: () => jump(cursor - 1), ArrowRight: () => jump(cursor + 1),
      Home: () => jump(0), End: () => jump(current.events.length - 1)
    };
    if (Object.hasOwn(actions, event.key)) {
      event.preventDefault();
      actions[event.key]();
    }
  });
  try {
    const initial = JSON.parse(document.getElementById('studio-data').textContent);
    live = initial.live === true;
    follow = live;
    apply(initial);
    readLink();
    connection();
    if (live) setTimeout(poll, 1000);
  } catch {
    $('workspace').hidden = true;
    $('source').textContent = 'Unavailable';
    $('alert').hidden = false;
    $('alert').textContent = 'Unable to read this report. Open a complete Open Weight Harness export.';
  }
})();
