/* Daily scan counts on the admin page. dashboard.js calls renderUsage(data.usage, data.storage_is_ephemeral). */
window.renderUsage = (usage, countsAreTemporary) => {
  'use strict';
  const SOURCES = [['app', 'Phone app'], ['web', 'Website'], ['other', 'Other']];
  const NO_RESULT = [['poor_photo', 'Photo not clear enough'], ['no_face', 'No face found'], ['error', 'Server error'], ['busy', 'Server was full']];
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  // "2026-12-30" is a calendar day, so it is read and shown in UTC to keep the day as it is
  const dayName = (day, options = {day: 'numeric', month: 'short'}) => new Date(day + 'T00:00:00Z').toLocaleDateString(undefined, {...options, timeZone: 'UTC'});
  const share = (n, total) => total ? Math.round(100 * n / total) + '%' : '—';
  const root = el('section', 'usage'), body = el('div');
  let range = 30;

  function tile(label, value, note) {
    const card = el('article', 'stat-card');
    card.append(el('span', '', label), el('strong', '', value), el('small', '', note));
    return card;
  }

  // The top of the axis: the next 2, 4 or 10 (then 20, 40, 100 ...), always even so the middle line is a whole number.
  function axisTop(max) {
    for (let step = 1; ; step *= 10) for (const n of [2, 4, 10]) if (n * step >= max) return n * step;
  }

  function chart(days) {
    const card = el('article', 'dash-card usage-card'), heading = el('div', 'card-heading');
    const legend = el('div', 'usage-legend');
    for (const [key, label] of SOURCES) {
      const item = el('span');
      item.append(el('i', 'usage-key usage-' + key), document.createTextNode(label));
      legend.append(item);
    }
    heading.append(el('h2', '', 'Scans per day'), legend);
    const top = axisTop(Math.max(...days.map(d => d.total)));
    const plot = el('div', 'usage-plot'), tip = el('div', 'usage-tip');
    plot.tabIndex = 0;
    plot.setAttribute('role', 'group');
    plot.setAttribute('aria-label', 'Scans per day. Use the left and right arrow keys to read each day.');
    tip.hidden = true;
    tip.setAttribute('role', 'status');
    for (const at of [1, .5, 0]) {
      const line = el('div', 'usage-line');
      line.style.bottom = at * 100 + '%';
      line.append(el('span', '', String(top * at)));
      plot.append(line);
    }
    const columns = days.map(day => {
      const column = el('div', 'usage-day'), stack = el('div', 'usage-stack');
      stack.style.height = 100 * day.total / top + '%';
      for (const [key] of [...SOURCES].reverse()) if (day[key]) {
        const part = el('i', 'usage-' + key);
        part.style.flexGrow = day[key];
        stack.append(part);
      }
      column.append(stack);
      plot.append(column);
      return column;
    });
    let active = -1;
    function show(index) {
      if (index === active) return;
      columns[active]?.classList.remove('active');
      active = index;
      tip.hidden = index < 0;
      if (index < 0) return;
      const day = days[index], column = columns[index];
      column.classList.add('active');
      tip.replaceChildren(el('b', '', dayName(day.day, {weekday: 'short', day: 'numeric', month: 'short'})));
      const rows = [[day.total, 'Scans'], ...SOURCES.map(([key, label]) => [day[key], label, key]), [day.total - day.ok, 'Without a result']];
      for (const [value, label, key] of rows) {
        const row = el('span');
        row.append(el('i', key ? 'usage-key usage-' + key : 'usage-key'), el('strong', '', String(value)), document.createTextNode(' ' + label));
        tip.append(row);
      }
      const middle = column.offsetLeft + column.offsetWidth / 2, half = tip.offsetWidth / 2;
      tip.style.left = Math.max(half, Math.min(plot.offsetWidth - half, middle)) + 'px';
    }
    plot.addEventListener('pointermove', event => {
      const box = columns[0].getBoundingClientRect(), x = event.clientX - box.left;
      show(Math.max(0, Math.min(days.length - 1, Math.floor(x / (plot.getBoundingClientRect().right - box.left) * days.length))));
    });
    plot.addEventListener('pointerleave', () => show(-1));
    plot.addEventListener('blur', () => show(-1));
    plot.addEventListener('focus', () => { if (active < 0) show(days.length - 1); });
    plot.addEventListener('keydown', event => {
      const move = {ArrowLeft: -1, ArrowRight: 1}[event.key];
      if (!move) return;
      event.preventDefault();
      show(Math.max(0, Math.min(days.length - 1, active + move)));
    });
    plot.append(tip);
    const axis = el('div', 'usage-axis');
    for (const day of [days[0], days[Math.floor((days.length - 1) / 2)], days.at(-1)]) axis.append(el('span', '', dayName(day.day)));

    const more = el('details', 'usage-table'), wrap = el('div', 'usage-scroll'), table = el('table', 'compare-table');
    const head = el('tr'), columnsShown = [['total', 'Scans'], ...SOURCES, ['ok', 'With a result'], ...NO_RESULT];
    head.append(el('th', '', 'Day'), ...columnsShown.map(([, label]) => el('th', '', label)));
    table.append(head);
    for (const day of [...days].reverse()) {
      const row = el('tr');
      row.append(el('td', '', dayName(day.day)), ...columnsShown.map(([key]) => el('td', '', String(day[key]))));
      table.append(row);
    }
    wrap.append(table);
    more.append(el('summary', '', 'See the numbers'), wrap);
    card.append(heading, plot, axis, more);
    return card;
  }

  function reasons(total) {
    const card = el('article', 'dash-card'), missing = total.total - total.ok, heading = el('div', 'card-heading'), rows = el('div', 'metric-rows');
    heading.append(el('h2', '', 'Scans without a result'), el('span', '', `${missing} of ${total.total}`));
    for (const [key, label] of NO_RESULT) {
      const row = el('div', 'metric-row');
      row.append(el('span', '', label), el('strong', '', total[key] ? `${total[key]} · ${share(total[key], total.total)}` : '0'));
      rows.append(row);
    }
    card.append(heading, rows);
    return card;
  }

  function draw() {
    const total = usage['last_' + range], tiles = el('div', 'overview-stats');
    if (!usage.last_30.total) {
      const card = el('article', 'dash-card');
      card.append(el('h2', '', 'No scans counted yet'), el('p', 'admin-note', 'Counting starts with the next scan.'));
      body.replaceChildren(card);
      return;
    }
    tiles.append(
      tile('Scans', String(total.total), SOURCES.map(([key, label]) => `${label} ${total[key]}`).join(' · ')),
      tile('With a result', share(total.ok, total.total), `${total.ok} of ${total.total} scans`),
      tile('Average time', total.avg_seconds === null ? '—' : total.avg_seconds + ' s', 'From upload to result, waiting included'));
    body.replaceChildren(tiles, chart(usage.days.slice(-range)), reasons(total));
  }

  const bar = el('div', 'usage-range');
  bar.setAttribute('role', 'group');
  bar.setAttribute('aria-label', 'Period');
  for (const n of [7, 30]) {
    const button = el('button', '', `${n} days`);
    button.type = 'button';
    button.setAttribute('aria-pressed', String(n === range));
    button.onclick = () => {
      range = n;
      for (const other of bar.children) other.setAttribute('aria-pressed', String(other === button));
      draw();
    };
    bar.append(button);
  }
  root.append(bar, body, el('p', 'admin-note', `Counts only: no names, photos or scores. A day starts at midnight, ${usage.timezone}. The source is a guess from the program that sent the scan.${countsAreTemporary ? ' This server loses its counts when it restarts.' : ''}`));
  draw();
  return root;
};
