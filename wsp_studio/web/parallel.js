  // Runs and transport live in the viewer closure. This separate lock selects
  // a run for the live edge. It never replaces the viewer's pinned case ID.
  const watch = (() => {
    let lock = null;
    const entries = new Map();
    const list = node('ul', 'watch-list');
    list.id = 'watch-runs';
    list.setAttribute('aria-label', 'All runs and cumulative costs');
    const count = text('', 'watch-count');
    const mode = text('', 'watch-mode');
    mode.setAttribute('role', 'status');
    const automatic = button('Auto follow', () => track(null), 'watch-auto');
    automatic.title = 'Unpin and follow the most recently active running job';
    const expand = button('Live runs', () => {
      list.hidden = !list.hidden;
      expand.setAttribute('aria-expanded', String(!list.hidden));
    }, 'watch-expand');
    expand.setAttribute('aria-expanded', 'true');
    expand.setAttribute('aria-controls', list.id);
    const warning = node('p', 'warning');
    warning.setAttribute('role', 'alert');
    warning.hidden = true;
    const panel = node('section', 'watch-board',
      node('div', 'watch-head', node('h2', '', expand), count, mode, automatic), warning, list);
    panel.setAttribute('aria-label', 'Concurrent runs');
    panel.hidden = true;
    $('workspace').before(panel);

    function target() {
      if (lock !== null) return runs.find(run => run.id === lock);
      const active = runs.filter(run => run.status === 'running');
      // The recorder stamps UTC ISO times to microsecond precision. Keep the
      // full timestamp, with a stable tie break in the feed's start order.
      const when = run => run.events.at(-1)?.at ?? run.started;
      return (active.length ? active : runs).reduce((best, run) =>
        !best || when(run) >= when(best) ? run : best, null);
    }

    function track(id) {
      clearLink();
      lock = id;
      follow = true;
      stop();
      const run = target();
      if (!run) return;
      $('run').value = $('run').title = run.id;
      choose(run);
    }

    // The regular picker is also an explicit request to watch that run.
    $('run').addEventListener('change', () => {
      lock = current.id;
      follow = true;
      controls();
    });

    function sync() {
      // A resolved step link may deliberately change the run while paused.
      if (!follow && lock && current && !pendingLink && entries.has(current.id)) lock = current.id;
      const missing = lock !== null && !entries.has(lock);
      panel.hidden = !runs.length && !missing;
      if (runs.length) $('workspace').hidden = missing;
      warning.hidden = !missing;
      if (missing) warning.textContent = 'Pinned run ' + lock + ' left the display. Waiting for it to return. Choose Auto follow to switch.';
      const automaticLabel = runs.some(run => run.status === 'running') ? 'Most recent active run' : 'Latest activity';
      const message = missing ? 'Run unavailable' :
        !follow ? (lock ? 'Paused · pinned' : 'Paused') : lock ? 'Pinned · ' + lock : automaticLabel;
      if (mode.textContent !== message) mode.textContent = message;
      automatic.setAttribute('aria-pressed', String(!lock && follow));
      automatic.disabled = !lock && follow;
      const latest = $('latest');
      if (lock) latest.textContent = follow ? 'Following run' : 'Follow run';
      latest.title = follow ? 'Stay on this step' :
        lock ? 'Resume the pinned run' : 'Follow the most recently active run';
      for (const [id, entry] of entries) {
        const active = current?.id === id;
        const held = id === lock;
        entry.row.toggleAttribute('data-selected', active);
        entry.pin.setAttribute('aria-pressed', String(held));
        entry.pin.textContent = held ? 'Unpin' : 'Pin';
        entry.pin.setAttribute('aria-label', (held ? 'Unpin run ' : 'Pin run ') + id);
        entry.pin.title = held ? 'Resume automatic following' : 'Follow this run even when other runs start';
      }
    }

    function makeRow(id) {
      const name = node('strong', 'watch-name');
      const model = text('', 'watch-model');
      const identity = node('div', 'watch-identity', name, model, node('code', '', id));
      const state = node('span');
      const action = node('div', 'watch-action');
      const totals = node('div', 'watch-costs');
      totals.title = 'Cumulative costs through the latest event';
      const pin = button('Pin', () => track(lock === id ? null : id), 'watch-pin');
      const row = node('li', 'watch-row', identity, state, action, totals, pin);
      return {row, name, model, state, action, totals, pin};
    }

    function updateRow(entry, run) {
      if (entry.head === run.head && run.head) return;
      entry.head = run.head;
      entry.name.textContent = run.title;
      entry.model.textContent = run.model + ' · ';
      entry.state.className = 'status ' + run.status;
      entry.state.textContent = capitalize(run.status);
      const last = run.events.at(-1);
      if (last) {
        const label = 'Step ' + last.step + ' · ' + last.action + ' · ' + time(last.at) + ' UTC';
        entry.action.replaceChildren(text(label, 'watch-time'), text(last.title, 'watch-title'));
      } else {
        entry.action.replaceChildren(text(run.status === 'running' ? 'Waiting for first event' : 'No events recorded', 'watch-time'));
      }
      const sums = new Map();
      for (const event of run.events) {
        for (const [unit, amount] of Object.entries(event.cost)) {
          sums.set(unit, (sums.get(unit) ?? 0) + amount);
        }
      }
      const costs = Array.from(sums, ([unit, value]) => node('span', 'watch-unit', unit + ' ', numeric(value)));
      const expanded = entry.totals.querySelector('details')?.open;
      const hadFocus = entry.totals.contains(document.activeElement);
      entry.totals.replaceChildren(...costs.slice(0, 2));
      if (costs.length) entry.totals.prepend(text('Totals', 'watch-total'));
      if (!costs.length) entry.totals.append(text('No costs logged', 'watch-time'));
      if (costs.length > 2) {
        const more = node('details', '', node('summary', '', '+' + (costs.length - 2) + ' more'), ...costs.slice(2));
        more.open = Boolean(expanded);
        entry.totals.append(more);
        if (hadFocus) more.firstChild.focus({preventScroll: true});
      }
    }

    function update() {
      const ids = new Set(runs.map(run => run.id));
      for (const [id, entry] of entries) {
        if (ids.has(id)) continue;
        entry.row.remove();
        entries.delete(id);
      }
      for (const run of runs) {
        if (!entries.has(run.id)) {
          const entry = makeRow(run.id);
          entries.set(run.id, entry);
          list.append(entry.row);
        }
        updateRow(entries.get(run.id), run);
      }
      // Keep running jobs above the archive without moving a control on each event.
      const running = runs.filter(run => run.status === 'running');
      const archive = runs.filter(run => run.status !== 'running').reverse();
      const focused = list.contains(document.activeElement) && document.activeElement;
      [...running, ...archive].forEach((run, index) => {
        const row = entries.get(run.id).row;
        if (row !== list.children[index]) list.insertBefore(row, list.children[index]);
      });
      if (focused && focused.isConnected && document.activeElement !== focused) focused.focus({preventScroll: true});
      const active = running.length;
      const failed = runs.filter(run => run.status === 'failed').length;
      count.textContent = active + ' running · ' + runs.length + ' total' + (failed ? ' · ' + failed + ' failed' : '');
      count.classList.toggle('danger', failed > 0);
      sync();
    }

    return {target, update, sync};
  })();
