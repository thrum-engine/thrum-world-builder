// The Sheets page: draw the character sheets, see what the checks say, accept them, and make normals and depth from them.
// The server decides what may be done (thrum_pipeline/playground/sheet_studio.py); this page only shows it.

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const clock = (iso) => new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
const lasts = (s) => (s < 90 ? `${Math.max(5, Math.round(s / 5) * 5)} s` : `${Math.round(s / 60)} min`);
const money = (usd) => (usd < 0.01 ? 'under 1 cent' : usd < 1 ? `${Math.round(usd * 100)} cent${Math.round(usd * 100) === 1 ? '' : 's'}` : `$${usd.toFixed(2)}`);
const megapixels = (c) => `${(c.width * c.height / 1e6).toFixed(c.width * c.height < 2e7 ? 1 : 0)} MP`;
const amount = (v) => (Array.isArray(v) ? `${v[0]} to ${v[1]}` : v === true ? 'yes' : v === false ? 'no' : String(v ?? '–'));

export function createSheetsPage({ mountEl, getProject, isSfw = () => false, openCasting = null, api, fileUrl, toast, confirmAction, openGpu, onJob }) {
  const at = { over: null, sheet: null, run: null, rec: null, order: 0, view: 'picture', field: null, job: null, tries: 3, limit: 3, error: '' };
  let timer = null;
  let shown = false;
  const url = (path = '') => `/api/projects/${encodeURIComponent(getProject().id)}/sheets${path}`;
  const file = (rel) => fileUrl(getProject().id, rel);
  const post = (path, body = {}) => api(url(path), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

  async function refresh() {
    const project = getProject();
    if (!project) return;
    try {
      const over = await api(url());
      if (getProject()?.id !== project.id) return;
      at.over = over;
      at.error = '';
      if (at.owner !== project.id) Object.assign(at, { owner: project.id, sheet: null, run: null, rec: null, field: null, order: 0, view: 'picture' });
      const row = over.sheets.find((s) => s.id === at.sheet) || over.sheets.find((s) => !s.accepted && !s.waits_for) || over.sheets[0];
      if (row) await choose(row.id, at.run, false);
      const { jobs } = await api('/api/jobs');
      follow(jobs.find((j) => j.stage === 'sheets' && j.character_id === project.id && ['running', 'queued'].includes(j.status)));
    } catch (err) {
      at.error = err.message;
    }
    draw();
  }

  async function choose(sheet, run = null, redraw = true) {
    const row = at.over?.sheets.find((s) => s.id === sheet);
    if (!row) return;
    const sheetChanged = sheet !== at.sheet;
    if (sheetChanged) Object.assign(at, { sheet, order: 0, field: null, view: 'picture' });
    const known = row.runs.find((r) => r.id === run) || row.runs.find((r) => r.id === row.accepted) || row.runs[0];
    const runChanged = known?.id !== at.run;
    if (runChanged) Object.assign(at, { order: 0, field: null });
    at.run = known?.id || null;
    at.rec = known ? await api(url(`/${sheet}/runs/${known.id}`)) : null;
    if (at.view !== 'picture' && at.rec?.maps?.status !== 'done') at.view = 'picture';
    // For the internal bare sculpt sheet, default to Normals once extracted so raw bare images stay out of sight.
    if (row.sensitive && (sheetChanged || runChanged) && at.rec?.maps?.status === 'done') {
      at.view = 'normal';
    }
    if (redraw) draw();
  }

  function follow(job) {
    at.job = job || null;
    clearTimeout(timer);
    if (!job || !shown) return;
    timer = setTimeout(async () => {
      try {
        const { job: now } = await api(`/api/jobs/${job.id}`);
        if (['running', 'queued'].includes(now.status)) {
          const further = now.completed !== at.job.completed;
          at.job = now;
          if (further) {
            await refresh();
            return;
          }
          drawJob();
          follow(now);
          return;
        }
        at.job = null;
        toast(now.progress_detail || 'Done', now.status === 'done' && !/failed/.test(now.progress_detail || '') ? 'ok' : now.status === 'cancelled' ? 'info' : 'err');
        at.run = null;
        await refresh();
      } catch (err) {
        at.job = null;
        toast(`Lost sight of the job: ${err.message}`, 'err');
        draw();
      }
    }, 1500);
  }

  async function act(call, { job = false } = {}) {
    try {
      const got = await call();
      if (job) {
        follow(got.job);
        onJob?.(got.job);
        draw();
      } else {
        await refresh();
      }
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  function status(s) {
    if (s.stale) return ['warn', 'Out of date'];
    if (s.accepted) return ['ok', s.maps && !s.runs.find((r) => r.id === s.accepted)?.maps?.ok ? 'Accepted, no maps yet' : 'Accepted'];
    if (s.waits_for) return ['', 'Waiting'];
    const last = s.runs[0];
    if (!last) return ['accent', 'Ready to draw'];
    if (last.status === 'error') return ['bad', 'Went wrong'];
    if (last.status !== 'done') return ['', last.status === 'stopped' ? 'Stopped' : 'Drawing'];
    if (!last.ok) return ['bad', `${last.failed} check${last.failed === 1 ? '' : 's'} failed`];
    return last.size === 'final' ? ['accent', 'Passed, accept it'] : ['accent', 'Draft passed'];
  }

  const chip = ([kind, text]) => `<span class="mini-badge ${kind}">${esc(text)}</span>`;

  function drawJob() {
    const el = mountEl.querySelector('[data-job]');
    if (!el) return;
    el.hidden = !at.job;
    if (!at.job) return;
    const { completed = 0, total = 1, progress_detail: text = '' } = at.job;
    el.innerHTML = `<span class="spinner spinner-xs"></span><span class="sheets-job-text">${esc(text)}</span>
      ${total > 1 ? `<span class="muted-xs">${completed} of ${total} done</span>` : ''}
      <button type="button" class="btn btn-sm" data-stop>Stop</button>`;
    el.querySelector('[data-stop]').addEventListener('click', () => act(() => api(`/api/jobs/${at.job.id}`, { method: 'DELETE' })));
  }

  function listHtml() {
    return at.over.sheets.map((s) => `
      <button type="button" class="sheets-row ${s.id === at.sheet ? 'active' : ''}" data-sheet="${s.id}" aria-pressed="${s.id === at.sheet}">
        <span class="step-num">${s.number}</span>
        <span class="sheets-row-text"><strong>${esc(s.title)}</strong><span class="muted-xs">${s.views} ${s.views === 1 ? 'view' : 'views'}${s.single ? ', one picture each' : ' in one picture'}</span></span>
        ${chip(status(s))}
      </button>`).join('');
  }

  function sourcesHtml(s) {
    const order = at.rec?.orders[at.order];
    if (order?.references?.length) {
      return order.references.map((r) => `<li>${esc(r.why[0].toUpperCase() + r.why.slice(1))}</li>`).join('');
    }
    const from = s.needs.map((n) => at.over.sheets.find((x) => x.id === n)).filter(Boolean);
    return `<li><strong>Your locked bare master</strong> <span class="muted-xs">canonical face, hair, build and skin — used as reference for every sheet</span></li><li><strong>A ${s.sensitive ? 'bare ' : ''}clay figure with the same proportions</strong> <span class="muted-xs">where each view stands and which way it faces</span></li>${from.map((x) => `<li><strong>${esc(x.title)}</strong> <span class="muted-xs">accepted sheet ${x.number}</span></li>`).join('')}`;
  }

  function drawButtons(s) {
    const busy = Boolean(at.job);
    const why = s.waits_for || (at.over.card.connected ? '' : 'Start a GPU first. The 48 GB one, about $0.59 an hour, is enough for every sheet.');
    const button = (size, name, extra) => {
      const c = s.cost[size];
      const no = busy || why || extra;
      return `<button type="button" class="btn ${size === 'final' ? 'btn-accent' : ''}" data-draw="${size}" ${no ? 'disabled' : ''} title="${esc(why || extra || `${c.width} × ${c.height}`)}">
        ${name} <span class="muted-xs">${megapixels(c)}${c.pictures > 1 ? ` × ${c.pictures}` : ''} · ${lasts(c.seconds)} · ${money(c.usd)}</span></button>`;
    };
    return `<div class="sheets-actions">${button('draft', 'Draw draft', '')}${button('final', 'Draw full size', s.draft_passed ? '' : 'Draw a draft that passes first.')}
      <label class="muted-xs">Tries <input type="number" min="1" max="6" value="${at.tries}" data-tries class="text-clean sheets-num"></label></div>
      ${why ? `<p class="sheets-note">${esc(why)}</p>` : !s.draft_passed ? '<p class="muted-xs">A draft is quick and cheap. Full size opens once a draft passes its checks.</p>' : ''}`;
  }

  function checksNow() {
    const order = at.rec?.orders[at.order];
    if (!order) return [];
    return (at.view === 'picture' ? order.check?.checks : at.rec.maps?.reports?.[order.name]?.checks) || [];
  }

  function checksHtml() {
    const order = at.rec.orders[at.order];
    const all = checksNow().filter((c) => !at.field || c.field === at.field);
    const name = (id) => order.fields.find((f) => f.id === id)?.label || id;
    const line = (c) => `<li class="${c.ok ? 'ok' : 'bad'}"><span class="sheets-mark" aria-hidden="true">${c.ok ? '✓' : '✕'}</span>
      <div><strong>${esc(c.title)}</strong>${c.field && !at.field ? ` <button type="button" class="sent-link" data-field="${esc(c.field)}">${esc(name(c.field))}</button>` : ''}
      <span class="muted-xs mono">${esc(amount(c.value))} (limit ${esc(amount(c.limit))})</span><div class="muted-xs">${esc(c.meaning)}</div></div></li>`;
    const bad = all.filter((c) => !c.ok);
    const good = all.filter((c) => c.ok);
    const kinds = [...new Set(good.map((c) => c.id))].map((id) => good.filter((c) => c.id === id));
    const kind = (cs) => (at.field || cs.length === 1 ? line(cs[0]) : `<li class="ok"><span class="sheets-mark" aria-hidden="true">✓</span><details><summary><strong>${esc(cs[0].title)}</strong> <span class="muted-xs">${cs.length} views</span></summary><ul class="sheets-checks">${cs.map(line).join('')}</ul></details></li>`);
    return `<div class="row-between"><span class="section-kicker">${at.field ? esc(name(at.field)) : 'Checks'}</span>${at.field ? '<button type="button" class="btn btn-sm" data-field="">Whole sheet</button>' : ''}</div>
      ${bad.length ? `<ul class="sheets-checks">${bad.map(line).join('')}</ul>` : `<p class="sheets-good">${all.length ? `All ${all.length} checks passed.` : 'No checks yet.'}</p>`}
      ${good.length ? `<details ${bad.length ? '' : 'open'}><summary class="muted-xs">${good.length} passed</summary><ul class="sheets-checks">${kinds.map(kind).join('')}</ul></details>` : ''}`;
  }

  function pictureHtml(s) {
    const order = at.rec.orders[at.order];
    const mapped = at.rec.maps?.status === 'done';
    const src = at.view === 'picture' ? order.look : mapped ? `maps/${order.name}/${at.view}.png` : '';
    const bad = new Set(checksNow().filter((c) => !c.ok).map((c) => c.field));
    const f = order.fields.find((x) => x.id === at.field);
    const box = (q) => `left:${(100 * q.x) / order.width}%;top:${(100 * q.y) / order.height}%;width:${(100 * q.w) / order.width}%;height:${(100 * q.h) / order.height}%`;
    if (!src) return `<div class="empty-inline">There is no picture.</div>`;
    const shield = Boolean(s?.sensitive && at.view === 'picture');
    let move = '';
    if (f) {
      const k = Math.min(order.width / f.w, order.height / f.h);
      move = `transform:scale(${k}) translate(${-(100 * (f.x + f.w / 2 - order.width / k / 2)) / order.width}%,${-(100 * (f.y + f.h / 2 - order.height / k / 2)) / order.height}%)`;
    }
    return `<div class="sheets-frame" style="aspect-ratio:${order.width}/${order.height};--ratio:${order.width / order.height}"><div class="sheets-canvas" style="${move}">
      <img src="${file(at.rec.base.replace(/\/?$/, '/') + src)}" alt="${esc(at.sheet)} sheet" class="${shield ? 'sfw-blur' : ''}">
      ${f ? '' : order.fields.map((q) => `<button type="button" class="sheets-field ${bad.has(q.id) ? 'bad' : ''}" style="${box(q)}" data-field="${esc(q.id)}" aria-label="${esc(q.label)}"><span>${esc(q.label)}</span></button>`).join('')}
    </div>${shield && isSfw() ? `<div class="sheets-sfw-pill">🛡 Bare sculpt source shielded (SFW on) · ${mapped ? 'Switch to Normals / Depth or toggle SFW off to inspect' : 'Toggle SFW off to inspect'}</div>` : ''}</div>`;
  }

  function runHtml(s) {
    if (!at.rec) return '<div class="empty-inline">Nothing drawn yet.</div>';
    if (at.rec.status === 'error') return `<p class="sheets-note bad">This run went wrong: ${esc(at.rec.error)}</p>${removeHtml()}`;
    if (!at.rec.orders.length) return `<div class="empty-inline">${at.rec.status === 'drawing' ? 'Being drawn…' : 'Stopped before anything was finished.'}</div>${at.rec.status === 'drawing' ? '' : removeHtml()}`;
    const order = at.rec.orders[Math.min(at.order, at.rec.orders.length - 1)];
    const maps = at.rec.maps;
    const tab = (id, name) => `<button type="button" class="seg-btn ${at.view === id ? 'active' : ''}" data-view="${id}" ${id !== 'picture' && maps?.status !== 'done' ? 'disabled' : ''} aria-pressed="${at.view === id}">${name}</button>`;
    return `<div class="sheets-viewbar"><div class="sheets-seg">${tab('picture', s.sensitive ? 'Bare Source' : 'Picture')}${tab('normal', 'Normals')}${tab('depth', 'Depth')}</div>
        ${at.rec.orders.length > 1 ? `<select class="select-clean compact-select" data-order aria-label="Picture">${at.rec.orders.map((o, i) => `<option value="${i}" ${i === at.order ? 'selected' : ''}>${o.check?.ok ? '✓' : '✕'} ${esc(o.name.replace(/_/g, ' '))}</option>`).join('')}</select>` : ''}
        <span class="muted-xs mono">${order.width} × ${order.height} · seed ${order.seed}${order.attempts.length > 1 ? ` · try ${order.attempts.length}` : ''}</span></div>
      <div class="sheets-look"><div>${pictureHtml(s)}</div><div class="composer-card sheets-side">${checksHtml()}</div></div>
      ${actionsHtml(s, maps)}
      <details class="accordion-card"><summary><span>Exact prompt sent to the model</span></summary><div class="accordion-body"><pre class="compiled-pre">${esc(order.prompt)}</pre></div></details>`;
  }

  const removeHtml = () => (at.rec.accepted || at.job ? '' : '<div class="sheets-actions"><button type="button" class="btn btn-sm btn-danger" data-delete>Delete this run</button></div>');

  function actionsHtml(s, maps) {
    const r = at.rec;
    const busy = at.job ? 'disabled' : '';
    const where = at.over.card.connected ? 'on the GPU' : 'on this Mac, slower';
    const large = r.size === 'draft' && r.ok && !r.stale;
    const said = !s.maps ? 'Not needed for this sheet.' : !maps ? '' : maps.status === 'done' ? (maps.ok ? 'Ready, all checks passed.' : 'Made, but some checks failed. Open Normals or Depth to see which.') : maps.status === 'error' ? `Went wrong: ${maps.error}` : maps.status === 'stopped' ? 'Stopped.' : 'Being made…';
    return `<div class="sheets-actions">
        ${r.accepted ? '<span class="mini-badge ok">Accepted</span>' : large ? `<button type="button" class="btn btn-accent" data-large ${busy || (at.over.card.connected ? '' : 'disabled')}>Draw the sheet at full size</button>` : `<button type="button" class="btn btn-ok" data-accept ${r.may_accept && !at.job ? '' : 'disabled'} title="${esc(r.why_not)}">Accept this sheet</button>${r.may_accept ? '' : `<span class="muted-xs">${esc(r.why_not)}</span>`}`}
        <span class="sheets-gap"></span>
        <button type="button" class="btn btn-sm" data-check ${busy}>Check again</button>
        ${r.accepted ? '' : `<button type="button" class="btn btn-sm btn-danger" data-delete ${busy}>Delete</button>`}
      </div>
      <div class="composer-card sheets-maps"><div class="row-between"><div><span class="section-kicker">Normals and depth</span><div class="muted-xs">${esc(said || 'Read from this sheet, one map per view.')}</div></div>
        ${s.maps ? `<div class="sheets-actions"><button type="button" class="btn btn-sm" data-maps="quick" ${busy}>Quick look</button><button type="button" class="btn btn-sm btn-accent" data-maps="full" ${busy}>${maps?.status === 'done' ? 'Make again' : 'Make'} <span class="muted-xs">${where}</span></button></div>` : ''}</div></div>`;
  }

  function draw() {
    if (!shown || !mountEl) return;
    if (at.error) {
      mountEl.innerHTML = `<div class="empty-inline">The sheets could not be loaded: ${esc(at.error)}</div>`;
      return;
    }
    if (!at.over) {
      mountEl.innerHTML = '<div class="empty-inline">Loading…</div>';
      return;
    }
    const s = at.over.sheets.find((x) => x.id === at.sheet);
    const card = at.over.card;
    const left = at.over.sheets.filter((x) => !x.accepted || x.stale || (x.maps && !x.runs.find((r) => r.id === x.accepted)?.maps?.ok));
    const keep = mountEl.querySelector('.sheets-detail')?.scrollTop || 0;
    mountEl.innerHTML = `
      <div class="sheets-head">
        <div><strong>Character sheets</strong><div class="muted-xs">All views of a sheet are drawn in one go, so they show the same person in the same light. The checks decide whether a sheet is good enough.</div></div>
        <div class="sheets-actions">
          <button type="button" class="btn btn-sm" data-gpu>${card.connected ? `GPU on · $${card.usd_per_hour.toFixed(2)}/h` : 'Start a GPU'}</button>
          <label class="muted-xs">Spend at most $<input type="number" min="0.1" max="20" step="0.5" value="${at.limit}" data-limit class="text-clean sheets-num"></label>
          <button type="button" class="btn btn-primary btn-sm" data-all ${at.job || !card.connected || !at.over.master || !left.length ? 'disabled' : ''} title="Draft, full size, checks, accepting, normals and depth, one sheet after the other. Stops at the first sheet that does not pass.">${left.length ? `Make everything (${left.length} left)` : 'Everything is made'}</button>
        </div>
      </div>
      <div class="sheets-job" data-job hidden></div>
      <div class="sheets-body">
        <div class="sheets-list" role="group" aria-label="Sheets">
          <div class="sheets-master">${at.over.master ? (() => {
            const sfw = isSfw();
            const showDisp = sfw && at.over.display_master;
            const thumb = showDisp ? at.over.display_master : at.over.master;
            return `<img src="${file(thumb.relpath)}" alt="Locked bare master" class="${sfw && !showDisp ? 'sfw-blur' : ''}"><div><strong>Locked bare master</strong><div class="muted-xs">Canonical reference for every sheet.${showDisp ? ' (SFW grey preview shown)' : ''}</div>${at.over.figure ? `<a class="sent-link" href="${file(at.over.figure.look)}" target="_blank" rel="noopener">Proportions ${at.over.figure.ok ? `read, ${at.over.figure.outline_mm} mm off` : 'not read well'}</a>` : ''}</div>`;
          })() : `<div><div class="muted-xs">Lock a validated <strong>Bare</strong> full-body picture in Casting first.</div>${openCasting ? '<button type="button" class="btn btn-sm mt-6" data-open-casting>Go to Casting →</button>' : ''}</div>`}</div>
          ${listHtml()}
        </div>
        ${s ? `<div class="sheets-detail">
          <div class="row-between"><h2>${s.number}. ${esc(s.title)}</h2>${chip(status(s))}</div>
          <p class="muted-xs">${esc(s.what_for)}</p>
          <div class="sheets-top"><div class="composer-card"><span class="section-kicker">Drawn from</span><ul class="sheets-sources">${sourcesHtml(s)}</ul></div>
          <div class="composer-card"><span class="section-kicker">Draw</span>${drawButtons(s)}</div></div>
          ${s.runs.length ? `<div class="sheets-runs">${s.runs.map((r) => `<button type="button" class="sheets-run ${r.id === at.run ? 'active' : ''}" data-run="${r.id}" aria-pressed="${r.id === at.run}">
            ${r.look ? `<img src="${file(r.look)}" alt="" loading="lazy" class="${s.sensitive ? 'sfw-blur' : ''}">` : '<span class="sheets-none"></span>'}<span>${r.size === 'final' ? 'Full size' : 'Draft'} ${clock(r.created_at)}</span>
            ${chip(r.accepted ? ['ok', 'Accepted'] : r.status !== 'done' ? ['', r.status] : r.ok ? ['ok', 'Passed'] : ['bad', `${r.failed} failed`])}</button>`).join('')}</div>` : ''}
          ${runHtml(s)}
        </div>` : ''}
      </div>`;
    drawJob();
    const detail = mountEl.querySelector('.sheets-detail');
    if (detail) detail.scrollTop = keep;
    listen();
  }

  function listen() {
    const on = (sel, what, type = 'click') => mountEl.querySelectorAll(sel).forEach((el) => el.addEventListener(type, () => what(el)));
    on('[data-sheet]', (el) => choose(el.dataset.sheet));
    on('[data-run]', (el) => choose(at.sheet, el.dataset.run));
    on('[data-view]', (el) => { at.view = el.dataset.view; draw(); });
    on('[data-field]', (el) => { at.field = el.dataset.field || null; draw(); });
    on('[data-order]', (el) => { at.order = Number(el.value); at.field = null; draw(); }, 'change');
    on('[data-tries]', (el) => { at.tries = Math.min(6, Math.max(1, Number(el.value) || 1)); }, 'change');
    on('[data-limit]', (el) => { at.limit = Math.min(20, Math.max(0.1, Number(el.value) || 3)); }, 'change');
    on('[data-gpu]', () => openGpu());
    on('[data-open-casting]', () => openCasting?.());
    on('[data-draw]', (el) => act(() => post(`/${at.sheet}/draw`, { size: el.dataset.draw, tries: at.tries }), { job: true }));
    on('[data-large]', () => act(() => post(`/${at.sheet}/draw`, { size: 'final', tries: at.tries }), { job: true }));
    on('[data-check]', () => act(() => post(`/${at.sheet}/runs/${at.run}/check`), { job: true }));
    on('[data-maps]', (el) => act(() => post(`/${at.sheet}/runs/${at.run}/maps`, { quick: el.dataset.maps === 'quick' }), { job: true }));
    on('[data-accept]', () => act(() => post(`/${at.sheet}/runs/${at.run}/accept`)));
    on('[data-all]', () => act(() => post('/draw-all', { tries: at.tries, most_usd: at.limit }), { job: true }));
    on('[data-delete]', async () => {
      if (await confirmAction({ title: 'Delete this run?', body: 'The picture, its checks and its maps are deleted. This cannot be undone.', confirmLabel: 'Delete', danger: true })) act(() => api(url(`/${at.sheet}/runs/${at.run}`), { method: 'DELETE' }));
    });
  }

  // For the studio's overview: how many sheets are accepted, without opening the page.
  const count = {};
  function summary(id) {
    return count[id] || '';
  }
  async function look() {
    const project = getProject();
    if (!project) return '';
    try {
      const { sheets } = await api(url());
      count[project.id] = `${sheets.filter((s) => s.accepted && !s.stale).length} of ${sheets.length} Sheets Accepted`;
    } catch {
      return '';
    }
    return count[project.id];
  }

  return {
    summary,
    look,
    show() {
      if (shown && at.owner === getProject()?.id) return;
      shown = true;
      draw();
      refresh();
    },
    hide() { shown = false; clearTimeout(timer); },
    refresh,
    redraw: draw,
  };
}
