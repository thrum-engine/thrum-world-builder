// The Sheets page: draw the character sheets, see what the checks say, accept them, and make normals and depth from them.
// The server decides what may be done (thrum_pipeline/playground/sheet_studio.py); this page only shows it.

import { sized } from './casting.js';
import { cents, ending, latestEnd, short, span, when } from './machines.js';
import { ABOUT_HER, besideHtml, byNeed, factsHtml, listenBeside, MARK, verdict, viewsHtml } from './beside.js';
import { itemOf, nowHtml, overHtml, runningItem, secondsLeft, sheetState, stamp, tick, whyNot } from './sheet-progress.js';

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const amount = (v) => (Array.isArray(v) ? `${v[0]} to ${v[1]}` : v === true ? 'yes' : v === false ? 'no' : String(v ?? '–'));

const ACTIVE = ['running', 'queued'];
const AWAY = 'thrum_sheets_read'; // the last job whose result was put away

// What has to change in a job before the whole page is drawn again. Everything else is only a clock.
const shape = (job) => JSON.stringify([job?.id, job?.status, (job?.items || []).map((i) => [i.status, (i.steps || []).map((s) => [s.status, s.tries.length])])]);

export function createSheetsPage({ mountEl, getProject, isSfw = () => false, openCasting = null, api, fileUrl, toast, confirmAction, openGpu, onJob, getGpu = () => null, gpuChanged = () => {} }) {
  const at = { over: null, sheet: null, run: null, rec: null, order: 0, view: '', field: null, job: null, last: null, limit: 3, error: '', open: false, earlier: false, whole: false, zoom: null };
  let timer = null;
  let clock = null;
  let shown = false;
  let drawn = '';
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
      if (at.owner !== project.id) Object.assign(at, { owner: project.id, sheet: null, run: null, rec: null, field: null, order: 0, view: '', earlier: false });
      // While something is being made the page shows that, until another sheet or an older run is chosen.
      const live = at.own ? null : over.sheets.find((s) => s.id === runningItem(at.job)?.view);
      if (live) at.run = live.runs[0]?.id || null;
      const row = live || over.sheets.find((s) => s.id === at.sheet) || over.sheets.find((s) => !s.accepted && !s.waits_for) || over.sheets[0];
      if (row) await choose(row.id, at.run, false);
    } catch (err) {
      at.error = err.message;
    }
    draw();
  }

  // The job of this character is followed wherever it was started: here, in another window, or before the page was opened.
  async function watch() {
    clearTimeout(timer);
    const project = getProject();
    if (!shown || !project) return;
    const before = at.job;
    try {
      if (before) {
        at.job = (await api(`/api/jobs/${before.id}`)).job;
      } else {
        const mine = (await api('/api/jobs')).jobs.filter((j) => j.stage === 'sheets' && j.character_id === project.id);
        at.job = mine.find((j) => ACTIVE.includes(j.status)) || null;
        at.last = at.job ? null : mine[0] || null;
      }
      if (getProject()?.id !== project.id) return;
      if (at.job && !ACTIVE.includes(at.job.status)) {
        at.last = at.job; // the panel says how it ended, until that is put away
        at.job = null;
      }
      if (shape(at.job) !== shape(before)) await refresh();
      else drawNow();
    } catch (err) {
      if (before && /not found/i.test(err.message)) at.job = null; // the studio was started again meanwhile
    }
    clearTimeout(timer);
    if (shown) timer = setTimeout(watch, at.job ? 1500 : 5000);
  }

  async function choose(sheet, run = null, redraw = true) {
    const row = at.over?.sheets.find((s) => s.id === sheet);
    if (!row) return;
    if (sheet !== at.sheet) Object.assign(at, { sheet, order: 0, field: null, view: '', whole: false, zoom: null });
    // What is under way comes before an accepted sheet of an earlier casting.
    const known = row.runs.find((r) => r.id === run) || row.runs.find((r) => r.id === row.accepted && !r.stale) || row.runs.find((r) => !r.stale) || row.runs[0];
    if (known?.id !== at.run) Object.assign(at, { order: 0, field: null });
    at.run = known?.id || null;
    at.rec = known ? await api(url(`/${sheet}/runs/${known.id}`)) : null;
    if (redraw) draw();
  }

  // Chosen by hand: the page stays there while the work goes on, until the sheet that is being made is chosen again.
  function pick(sheet, run = null) {
    const live = at.over.sheets.find((s) => s.id === runningItem(at.job)?.view);
    at.own = sheet !== live?.id || Boolean(run && run !== live.runs[0]?.id);
    choose(sheet, run || (at.own ? null : live.runs[0]?.id));
  }

  async function act(call, { job = false } = {}) {
    try {
      const got = await call();
      if (job) {
        Object.assign(at, { job: got.job, last: null, own: false });
        onJob?.(got.job);
        draw();
        watch();
      } else {
        await refresh();
      }
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  const chip = ([kind, text, title = '']) => `<span class="mini-badge ${kind === 'live' ? 'accent' : kind}" ${title ? `title="${esc(title)}"` : ''}>${kind === 'live' ? '<span class="spinner spinner-xs"></span> ' : ''}${esc(text)}</span>`;
  const mapped = (s) => Boolean(s.runs.find((r) => r.id === s.accepted)?.maps?.ok);
  const sheetNow = () => at.over?.sheets.find((x) => x.id === at.sheet);
  const orderNow = () => at.rec?.orders[Math.min(at.order, at.rec.orders.length - 1)];
  const price = (c) => (c ? `<span class="btn-price">${span(c.seconds)} · ${cents(c.usd)}</span>` : '');

  // What can be looked at. A bare sheet is shown by its grey version, and until there is one by the covered picture; the bare picture itself only with SFW off.
  function views(s) {
    if (!s.sensitive) return [['picture', 'Picture'], ...(s.maps ? [['normal', 'Normals'], ['depth', 'Depth']] : [])];
    return [...(isSfw() ? [] : [['picture', 'Bare']]), ['grey', 'Grey'], ['normal', 'Normals'], ['depth', 'Depth']];
  }

  function viewNow(s) {
    const ready = at.rec?.maps?.status === 'done';
    const may = views(s).map(([id]) => id).filter((id) => ready || !['normal', 'depth'].includes(id));
    return may.includes(at.view) ? at.view : may[0];
  }

  // The machine that draws, and how it ends: whether its latest end comes before the sheets are done.
  function gpuNow() {
    const pod = getGpu();
    if (!pod) return null;
    const end = ending(pod);
    const at_ = latestEnd(pod);
    const done = at.job ? Date.now() / 1000 + secondsLeft(at.job) : 0;
    const early = Boolean(at_ && done && at_ < done + 300);
    const name = `${short(pod.gpu)}, $${Number(pod.total_per_hr || 0).toFixed(2)}/h`;
    return { id: pod.id, name, ok: end.ok && !early, extend: early, text: early ? `${name}. It ends at ${when(at_)}, before the sheets are done.` : `${name}. ${end.text}` };
  }

  function drawNow() {
    const el = mountEl.querySelector('[data-now]');
    if (!el) return;
    const last = at.last && at.last.id !== localStorage.getItem(AWAY) ? at.last : null;
    el.hidden = !at.job && !last;
    el.classList.toggle('is-over', !at.job);
    if (el.hidden) return;
    const row = at.over?.sheets.find((s) => s.id === runningItem(at.job)?.view);
    el.innerHTML = at.job ? nowHtml(at.job, { gpu: gpuNow(), hide: Boolean(row?.sensitive) && isSfw() }) : overHtml(last);
    const on = (sel, what) => el.querySelectorAll(sel).forEach((b) => b.addEventListener('click', () => what(b)));
    on('[data-stop]', () => act(() => api(`/api/jobs/${at.job.id}`, { method: 'DELETE' })));
    on('[data-away]', () => { localStorage.setItem(AWAY, last.id); drawNow(); });
    on('[data-try]', (b) => window.open(file(b.dataset.try), '_blank', 'noopener'));
    on('[data-sheet]', (b) => pick(b.dataset.sheet));
    on('[data-extend]', () => act(async () => {
      await api(`/api/runpod/pods/${encodeURIComponent(gpuNow().id)}/lease`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ lease_minutes: 720 }) });
      await gpuChanged();
    }));
  }

  function headHtml() {
    const { sheets, card, master } = at.over;
    const left = sheets.filter((s) => !s.accepted || s.stale || (s.maps && !mapped(s)));
    const sum = at.over.everything;
    const gpu = gpuNow();
    const no = !master ? 'Lock a picture in Casting first.' : !card.connected ? 'Choose a GPU first.' : '';
    if (at.job) return `<div class="sheets-head"><div><strong>Character sheets</strong> <span class="muted-xs">${sheets.length - left.length} of ${sheets.length} done</span></div></div>`;
    return `<div class="sheets-head"><div><strong>Character sheets</strong> <span class="muted-xs">${sheets.length - left.length} of ${sheets.length} done</span></div>
      <div class="sheets-actions">
        ${card.connected && gpu ? `<span class="muted-xs ${gpu.ok ? '' : 'is-warn'}">${esc(gpu.text)}</span>` : ''}
        ${card.connected ? '' : '<button type="button" class="btn btn-sm" data-gpu>Choose a GPU…</button>'}
        ${left.length ? `<label class="muted-xs" title="Nothing more is drawn once this much is spent.">Stop at $<input type="number" min="0.1" max="20" step="0.5" value="${at.limit}" data-limit class="text-clean sheets-num"></label>
        <button type="button" class="btn btn-primary btn-sm" data-all ${no ? 'disabled' : ''} title="${esc(no || 'Draft, full size, checks, normals and depth, one sheet after the other. A sheet that does not pass is left open and the rest goes on.')}">Make everything ${sum?.seconds ? price(sum) : ''}</button>` : '<span class="mini-badge ok">Everything is made</span>'}
      </div></div>`;
  }

  function masterHtml() {
    const { master, display_master: grey, face, figure } = at.over;
    if (!master) return `<div class="sheets-master"><div><div class="muted-xs">Nothing is locked yet.</div>${openCasting ? '<button type="button" class="btn btn-sm mt-6" data-open-casting>Go to Casting</button>' : ''}</div></div>`;
    const src = face ? file(face) : grey ? sized(file(grey.relpath), 1100) : '';
    const read = figure ? (figure.ok ? `Proportions read, ${figure.outline_mm} mm off` : 'Proportions not read well') : 'Proportions are read with the first sheet';
    return `<div class="sheets-master">${src ? `<img src="${src}" alt="The locked face">` : '<span class="sheets-none"></span>'}<div><strong>Locked picture</strong>
      <div class="muted-xs">${figure && !isSfw() ? `<a class="sent-link" href="${file(figure.look)}" target="_blank" rel="noopener">${read}</a>` : read}</div></div></div>`;
  }

  function listHtml() {
    return at.over.sheets.map((s) => `
      <button type="button" class="sheets-row ${s.id === at.sheet ? 'active' : ''}" data-sheet="${s.id}" aria-pressed="${s.id === at.sheet}">
        <span class="step-num">${s.number}</span>
        <span class="sheets-row-text"><strong>${esc(s.title)}</strong><span class="muted-xs">${s.views} views${s.single ? ', one by one' : ''}</span></span>
        ${chip(sheetState(s, at.job, at.over.sheets))}
      </button>`).join('');
  }

  function runsHtml(s) {
    const pill = (r) => {
      const look = (s.sensitive && r.grey) || r.look; // without a grey version the server sends the bare one covered
      const mark = r.accepted ? '★' : r.status !== 'done' ? '' : r.ok ? '✓' : '✕';
      const word = r.status === 'done' ? (r.person === 'lost' ? 'not her' : r.ok ? '' : `${r.failed} failed`) : { drawing: 'being drawn', stopped: 'stopped', error: 'went wrong' }[r.status] || r.status;
      const tip = r.accepted ? 'Accepted' : r.error || (r.status !== 'done' ? '' : r.ok ? 'All checks passed' : `${r.failed} checks failed`);
      return `<button type="button" class="sheets-run ${r.id === at.run ? 'active' : ''}" data-run="${r.id}" aria-pressed="${r.id === at.run}" title="${esc(tip)}">
        ${look ? `<img src="${sized(file(look), 1100)}" alt="" loading="lazy">` : ''}<span>${r.size === 'final' ? 'Full' : 'Draft'} ${stamp(r.created_at)}</span>${word ? `<span class="muted-xs">${esc(word)}</span>` : ''}${mark ? `<span class="sheets-mark ${r.ok ? 'ok' : 'bad'}">${mark}</span>` : ''}</button>`;
    };
    const old = s.runs.filter((r) => r.stale_why === 'casting');
    const open = at.earlier || old.some((r) => r.id === at.run);
    const more = old.length ? `<button type="button" class="sheets-run is-old" data-earlier aria-expanded="${open}">${old.length} from an earlier casting ${open ? '‹' : '›'}</button>` : '';
    return s.runs.length ? `<div class="sheets-runs">${s.runs.filter((r) => !old.includes(r)).map(pill).join('')}${more}${open ? old.map(pill).join('') : ''}</div>` : '';
  }

  // While a sheet is being drawn: what has come of it so far, in place of a picture.
  function underWayHtml(s) {
    const mine = itemOf(at.job, s.id);
    const step = mine?.steps?.find((x) => x.status === 'running' && x.tries.length);
    const tries = (step?.tries || []).filter((x) => !x.ok && x.look).map((x) => `<figure class="sheets-try"><img src="${sized(file(x.look), 1100)}" alt="Try ${x.n}" loading="lazy"><figcaption><strong>Try ${x.n}${x.parts > 1 ? ` of picture ${x.part}` : ''}</strong> ${esc(whyNot(x))}</figcaption></figure>`).join('');
    const wait = mine ? 'The picture appears here as soon as it is drawn and checked.' : 'Being drawn…';
    return tries ? `<p class="sheets-note">${wait}</p><div class="sheets-tries">${tries}</div>` : `<div class="empty-inline">${wait}</div>`;
  }

  // A picture of an earlier casting must not pass for the present one.
  function oldHtml(s, r) {
    if (!r.stale) return '';
    const again = ACTIVE.includes(itemOf(at.job, s.id)?.status) ? 'The new one is on its way.' : 'Draw it again.';
    return `<p class="sheets-note sheets-old">${r.stale_why === 'casting' ? `This is from ${stamp(r.created_at)}, drawn from an earlier casting.` : `“${esc(r.stale_why)}” has changed since this was drawn.`} ${again}</p>`;
  }

  // One step is the next one, and it is the coloured button; whatever else can be done stands beside it.
  function actionsHtml(s) {
    if (s.waits_for) return `<p class="sheets-note">${esc(s.waits_for)}</p>`;
    const { card } = at.over;
    const r = at.rec;
    const no = at.job ? 'Something is being made already.' : '';
    const draws = no || (card.connected ? '' : 'Choose a GPU first.');
    const buttons = [];
    const add = (name, data, cost, why, first = false) => buttons.push(`<button type="button" class="btn ${first ? 'btn-accent' : ''}" ${data} ${why ? 'disabled' : ''} title="${esc(why)}">${name} ${price(cost)}</button>`);
    const good = r?.status === 'done' && r.ok && !r.stale;
    const accept = good && r.size === 'final' && !r.accepted;
    const read = good && r.accepted && s.maps && !r.maps?.ok;
    const next = accept ? 'accept' : read ? 'maps' : s.accepted && !s.stale ? '' : s.draft_passed ? 'final' : 'draft';
    if (accept) buttons.push(`<button type="button" class="btn btn-primary" data-accept ${r.may_accept && !at.job ? '' : 'disabled'} title="${esc(r.why_not)}">Accept this sheet</button>`);
    if (s.maps && good && r.size === 'final') add(r.maps?.status === 'done' ? 'Normals and depth again' : 'Make normals and depth', 'data-maps="full"', null, no, next === 'maps');
    if (s.draft_passed) add(next === 'final' ? 'Draw full size' : 'Full size again', 'data-draw="final"', s.cost.final, draws, next === 'final');
    add(s.runs.length ? 'New draft' : 'Draw draft', 'data-draw="draft"', s.cost.draft, draws, next === 'draft');
    return `<div class="sheets-actions">${buttons.join('')}</div>${next === 'draft' || next === 'final' ? `<p class="muted-xs">${esc(s.tries[1])}</p>` : ''}`;
  }

  function checksNow(s) {
    const order = orderNow();
    if (!order) return [];
    return (['picture', 'grey'].includes(viewNow(s)) ? order.check?.checks : at.rec.maps?.reports?.[order.name]?.checks) || [];
  }

  const nameOf = (id) => orderNow().fields.find((f) => f.id === id)?.label || id;

  // What is wrong, in as few lines as it takes: first whether it is still her, then how well the picture is drawn.
  function verdictHtml(s) {
    const all = checksNow(s);
    if (!all.length) return '';
    const maps = ['normal', 'depth'].includes(viewNow(s));
    const her = maps ? null : verdict(orderNow());
    const bad = all.filter((c) => !c.ok);
    const kinds = [...new Set(bad.map((c) => c.id))].map((id) => bad.filter((c) => c.id === id));
    const where = (c) => (c.field ? `<button type="button" class="sent-link" data-field="${esc(c.field)}">${esc(nameOf(c.field))}</button>` : '');
    const row = (cs) => `<div>${cs.length === 1 ? `${where(cs[0])} ${esc(cs[0].meaning)}` : `<strong>${esc(cs[0].title)}</strong>: ${cs.map(where).join(', ')}`}</div>`;
    const old = !maps && !her && at.rec.cast?.head && !orderNow().identity ? '<div class="muted-xs">This run was made before views were compared with the locked picture. “Check again” compares it.</div>' : '';
    return `<div class="sheets-verdict"><div class="row-between"><span>${her ? `<strong class="beside-said is-${her.level}">${MARK[her.level]} ${esc(her.text)}</strong>${her.where ? ` <span class="muted-xs">${esc(her.where)}</span>` : ''} · ` : ''}<strong class="${bad.length ? 'is-bad' : 'is-ok'}">${bad.length ? `✕ ${bad.length} of ${all.length} checks failed` : `✓ All ${all.length} checks passed`}</strong></span>
      <button type="button" class="btn btn-sm" data-open aria-expanded="${at.open}">${at.open ? 'Hide details' : 'Details'}</button></div>${old}
      ${[...kinds.filter((cs) => ABOUT_HER.has(cs[0].id)), ...kinds.filter((cs) => !ABOUT_HER.has(cs[0].id))].map(row).join('')}</div>`;
  }

  const PRESENT = { her: 'figure', 'her head': 'portrait', 'her profile': 'profile' };
  // The very pictures the model was given, so that one that is missing is seen to be missing.
  function sentHtml(order) {
    if (!order.sent?.length) return '';
    return `<section><strong>What was sent</strong><div class="beside-sent">${order.sent.map((a) => `<figure title="${esc(a.why)}"><img src="${sized(file(a.relpath), 1100)}" alt="${esc(a.why)}" loading="lazy"><figcaption>${esc(PRESENT[a.label] || a.label)}</figcaption></figure>`).join('')}</div>
      <div class="muted-xs mono">${order.width} × ${order.height} · seed ${order.seed}</div><details><summary class="muted-xs">Exact words</summary><pre class="compiled-pre">${esc(order.prompt)}</pre></details></section>`;
  }

  function triesHtml(s, order) {
    const tries = (order.attempts || []).filter((a) => a.look);
    if (tries.length < 2 || (s.sensitive && isSfw() && !tries.every((a) => a.look))) return '';
    return `<section><strong>${tries.length} tries</strong><div class="beside-tries">${order.attempts.map((a, i) => {
      const now = a.seed === order.seed;
      const word = a.person === 'lost' ? 'not her' : a.ok ? 'passed' : `${a.failed.length} failed`;
      return a.look ? `<button type="button" class="beside-try ${now ? 'active' : ''}" data-take="${i + 1}" ${now || at.rec.accepted || at.job ? 'disabled' : ''} title="${now ? 'The one shown' : at.rec.accepted ? 'This run is accepted; its other tries are gone' : 'Show this try in its place'}"><img src="${sized(file(at.rec.base.replace(/\/?$/, '/') + a.look), 1100)}" alt="Try ${i + 1}" loading="lazy"><span>${i + 1}: ${word}</span></button>` : '';
    }).join('')}</div></section>`;
  }

  // The locked picture beside one view. Only for pictures of her head and figure, and only where the casting sheet has been compared.
  const canCompare = (s) => Boolean(orderNow()?.identity?.views?.some((v) => v.beside)) && ['picture', 'grey'].includes(viewNow(s)) && !hidden(s, orderNow());
  function compareHtml(s) {
    const order = orderNow();
    const grey = viewNow(s) === 'grey' && order.grey?.ok ? order.grey : null;
    const cast = (isSfw() && at.rec.cast_grey) || at.rec.cast;
    const wide = at.zoom?.k > 1.6 ? 5504 : 2752;
    const shot = sized(file(at.rec.base.replace(/\/?$/, '/') + (grey || order).picture), wide);
    return `${viewsHtml(order, at.field)}<div class="beside-row">${besideHtml({ order, field: at.field, photo: (n) => cast?.[n] && sized(file(cast[n]), wide), shot, sheetName: s.title })}
      <aside class="beside-facts">${factsHtml(order, at.field)}${triesHtml(s, order)}${sentHtml(order)}</aside></div>
      <p class="muted-xs beside-help">Scroll to enlarge both · drag to move · hold Space to lay the locked picture over the view · ← → for the next view · Esc for the whole sheet</p>`;
  }

  function detailsHtml(s) {
    const order = orderNow();
    const all = checksNow(s).filter((c) => !at.field || c.field === at.field);
    const kinds = [...new Set(all.map((c) => c.id))].map((id) => all.filter((c) => c.id === id));
    const line = (c) => `<li class="${c.ok ? 'ok' : 'bad'}"><span class="sheets-mark" aria-hidden="true">${c.ok ? '✓' : '✕'}</span><div>${c.field && !at.field ? `<button type="button" class="sent-link" data-field="${esc(c.field)}">${esc(nameOf(c.field))}</button> ` : `<strong>${esc(c.title)}</strong> `}<span class="muted-xs">${esc(c.meaning)} <span class="mono">${esc(amount(c.value))}, limit ${esc(amount(c.limit))}</span></span></div></li>`;
    const kind = (cs) => (cs.length === 1 ? line(cs[0]) : `<li class="${cs.every((c) => c.ok) ? 'ok' : 'bad'}"><span class="sheets-mark" aria-hidden="true">${cs.every((c) => c.ok) ? '✓' : '✕'}</span><details><summary><strong>${esc(cs[0].title)}</strong> <span class="muted-xs">${cs.filter((c) => c.ok).length} of ${cs.length}</span></summary><ul class="sheets-checks">${cs.map(line).join('')}</ul></details></li>`);
    return `<aside class="sheets-side"><ul class="sheets-checks">${kinds.map(kind).join('')}</ul>
      <div class="section-kicker">Drawn from</div><ul class="sheets-sources">${order.references.map((r) => `<li>${esc(r.why[0].toUpperCase() + r.why.slice(1))}</li>`).join('')}</ul>
      <div class="muted-xs mono">${order.width} × ${order.height} · seed ${order.seed}${order.attempts.length > 1 ? ` · try ${order.attempts.length}` : ''}</div>
      <details><summary class="muted-xs">Exact words</summary><pre class="compiled-pre">${esc(order.prompt)}</pre></details>
      <div class="sheets-actions"><button type="button" class="btn btn-sm" data-check ${at.job ? 'disabled' : ''}>Check again</button>
        ${s.sensitive && order.grey ? `<button type="button" class="btn btn-sm" data-grey ${at.job || !at.over.card.connected ? 'disabled' : ''}>Make the grey version again</button>` : ''}
        ${at.rec.accepted ? '' : removeButton()}</div></aside>`;
  }

  const removeButton = () => `<button type="button" class="btn btn-sm btn-danger" data-delete ${at.job ? 'disabled' : ''}>Delete</button>`;

  // Sheet 6 holds pictures of the bare body as well. The programs read them; with SFW on nobody sees them.
  const hidden = (s, order) => isSfw() && s.id === 'skin' && order?.fields[0]?.group === 'body';

  // While there is no grey version the picture has black bars, and this says why and offers to make one.
  function greyOfferHtml(s) {
    const order = orderNow();
    if (!s.sensitive || !isSfw() || viewNow(s) !== 'grey' || order?.grey?.ok) return '';
    const cost = s.cost[at.rec.size === 'final' ? 'grey_final' : 'grey_draft'];
    return `<div class="sheets-offer"><span>${order?.grey ? 'The grey version did not cover everything, so this is the sheet with black bars.' : 'No grey version yet, so this is the sheet with black bars.'}</span>
      <button type="button" class="btn btn-sm btn-accent" data-grey ${at.job || !at.over.card.connected ? 'disabled' : ''}>Make the grey version ${order?.grey ? 'again ' : ''}${price(cost)}</button></div>`;
  }

  function pictureHtml(s) {
    const order = orderNow();
    const view = viewNow(s);
    if (hidden(s, order)) return '<div class="empty-inline">Bare skin, only read by the programs. The checks below say how it came out.</div>';
    const f = order.fields.find((x) => x.id === at.field);
    const grey = order.grey?.ok ? order.grey : null;
    const shot = view === 'grey' && grey ? grey : order;
    const drawn = ['picture', 'grey'].includes(view);
    const src = !drawn ? `maps/${order.name}/${view}.png` : f ? shot.picture : shot.look;
    if (!src) return '<div class="empty-inline">There is no picture.</div>';
    const path = file(at.rec.base.replace(/\/?$/, '/') + src);
    const bad = new Set(checksNow(s).filter((c) => !c.ok).map((c) => c.field));
    const box = (q) => `left:${(100 * q.x) / order.width}%;top:${(100 * q.y) / order.height}%;width:${(100 * q.w) / order.width}%;height:${(100 * q.h) / order.height}%`;
    let move = '';
    if (f) {
      const k = Math.min(order.width / f.w, order.height / f.h);
      move = `transform:scale(${k}) translate(${-(100 * (f.x + f.w / 2 - order.width / k / 2)) / order.width}%,${-(100 * (f.y + f.h / 2 - order.height / k / 2)) / order.height}%)`;
    }
    return `<div class="sheets-frame" style="aspect-ratio:${order.width}/${order.height};--ratio:${order.width / order.height}"><div class="sheets-canvas" style="${move}">
      <img src="${drawn && f ? sized(path, 5504) : path}" alt="${esc(s.title)}">
      ${f ? '' : order.fields.map((q) => `<button type="button" class="sheets-field ${bad.has(q.id) ? 'bad' : ''}" style="${box(q)}" data-field="${esc(q.id)}" aria-label="${esc(q.label)}"><span>${esc(q.label)}</span></button>`).join('')}
    </div></div>`;
  }

  function runHtml(s) {
    const r = at.rec;
    if (!r) return s.waits_for ? '' : `<div class="empty-inline">Nothing drawn yet.${s.draft_passed ? '' : ' A draft is quick and shows whether the sheet works; full size opens once one passes.'}</div>`;
    if (r.status === 'error') return `<div class="sheets-viewbar">${runsHtml(s)}</div><p class="sheets-note bad">This run went wrong: ${esc(r.error)}</p><div class="sheets-actions">${removeButton()}</div>`;
    if (!r.orders.length) return r.status === 'drawing' ? `<div class="sheets-viewbar">${runsHtml(s)}</div>${underWayHtml(s)}` : `<div class="sheets-viewbar">${runsHtml(s)}</div><div class="empty-inline">Stopped before anything was finished.</div><div class="sheets-actions">${removeButton()}</div>`;
    const view = viewNow(s);
    const compare = canCompare(s) && !at.whole;
    if (compare && !at.field) at.field = byNeed(orderNow())[0].id;
    const ready = r.maps?.status === 'done';
    const tab = ([id, name]) => `<button type="button" class="seg-btn ${view === id ? 'active' : ''}" data-view="${id}" ${!ready && ['normal', 'depth'].includes(id) ? 'disabled' : ''} aria-pressed="${view === id}">${name}</button>`;
    const said = r.maps?.status === 'error' ? `<p class="sheets-note bad">Normals and depth went wrong: ${esc(r.maps.error)}</p>` : '';
    return `<div class="sheets-viewbar"><div class="sheets-seg">${views(s).map(tab).join('')}</div>
        ${r.orders.length > 1 ? `<select class="select-clean compact-select" data-order aria-label="Picture">${r.orders.map((o, i) => `<option value="${i}" ${i === at.order ? 'selected' : ''}>${o.check?.ok ? '✓' : '✕'} ${esc(o.name.replace(/_/g, ' '))}</option>`).join('')}</select>` : ''}
        ${canCompare(s) ? `<div class="sheets-seg"><button type="button" class="seg-btn ${at.whole ? '' : 'active'}" data-whole="" aria-pressed="${!at.whole}">Beside the locked picture</button><button type="button" class="seg-btn ${at.whole ? 'active' : ''}" data-whole="1" aria-pressed="${at.whole}">Whole sheet</button></div>` : ''}
        ${at.field && !compare ? `<button type="button" class="btn btn-sm" data-step="-1" aria-label="Previous view">‹</button><strong>${esc(nameOf(at.field))}</strong><button type="button" class="btn btn-sm" data-step="1" aria-label="Next view">›</button><button type="button" class="btn btn-sm" data-field="">Whole sheet</button>` : ''}<span class="sheets-gap"></span>${runsHtml(s)}</div>
      ${said}${oldHtml(s, r)}<div class="sheets-look ${at.open ? 'is-open' : ''}"><div>${greyOfferHtml(s)}${compare ? `${verdictHtml(s)}${compareHtml(s)}` : `${pictureHtml(s)}${verdictHtml(s)}`}</div>${at.open ? detailsHtml(s) : ''}</div>`;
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
    const s = sheetNow();
    const keep = mountEl.querySelector('.sheets-detail')?.scrollTop || 0;
    const html = `${headHtml()}
      <section class="sheets-now" data-now aria-live="off" hidden></section>
      <div class="sheets-body">
        <div class="sheets-list" role="group" aria-label="Sheets">${masterHtml()}${listHtml()}</div>
        ${s ? `<div class="sheets-detail">
          <div class="row-between"><div><h2>${esc(s.title)}</h2><p class="muted-xs">${esc(s.what_for)}</p></div>${actionsHtml(s)}</div>
          ${runHtml(s)}
        </div>` : ''}
      </div>`;
    const same = html === drawn && mountEl.querySelector('.sheets-body');
    if (!same) mountEl.innerHTML = drawn = html; // what has not changed stays, or a click would fall on a button that was just replaced
    drawNow();
    if (same) return;
    const detail = mountEl.querySelector('.sheets-detail');
    if (detail) detail.scrollTop = keep;
    listen();
  }

  function step(by) {
    const fields = at.whole || !canCompare(sheetNow()) ? orderNow().fields : byNeed(orderNow());
    const i = fields.findIndex((f) => f.id === at.field);
    at.field = fields[(i + by + fields.length) % fields.length].id;
    draw();
  }

  document.addEventListener('keydown', (e) => {
    if (!shown || !at.field || !mountEl.offsetParent || e.metaKey || e.ctrlKey || e.altKey || e.target.closest?.('input, textarea, select, [role="dialog"]')) return;
    const over = mountEl.querySelector('.beside');
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') step(e.key === 'ArrowRight' ? 1 : -1);
    else if (e.key === ' ' && over && !e.target.closest?.('button, a, summary')) over.classList.add('is-over');
    else if (e.key === 'Escape') { at.field = null; at.whole = true; draw(); } else return;
    e.preventDefault();
  });
  const apart = () => mountEl.querySelector('.beside.is-over')?.classList.remove('is-over');
  document.addEventListener('keyup', (e) => { if (e.key === ' ') apart(); });
  window.addEventListener('blur', apart);

  function listen() {
    const on = (sel, what, type = 'click') => mountEl.querySelectorAll(sel).forEach((el) => el.addEventListener(type, () => what(el)));
    on('[data-sheet]', (el) => pick(el.dataset.sheet));
    on('[data-run]', (el) => pick(at.sheet, el.dataset.run));
    on('[data-view]', (el) => { at.view = el.dataset.view; draw(); });
    on('[data-field]', (el) => { at.field = el.dataset.field || null; if (at.field && canCompare(sheetNow())) at.whole = false; draw(); mountEl.querySelector('.beside')?.focus({ preventScroll: true }); });
    on('[data-whole]', (el) => { at.whole = Boolean(el.dataset.whole); at.field = null; draw(); });
    on('[data-take]', (el) => act(() => post(`/${at.sheet}/runs/${at.run}/tries/${orderNow().name}/${el.dataset.take}`)));
    listenBeside(mountEl, at);
    on('[data-step]', (el) => step(Number(el.dataset.step)));
    on('[data-open]', () => { at.open = !at.open; draw(); });
    on('[data-earlier]', () => { at.earlier = !at.earlier; draw(); });
    on('[data-order]', (el) => { at.order = Number(el.value); at.field = null; draw(); }, 'change');
    on('[data-limit]', (el) => { at.limit = Math.min(20, Math.max(0.1, Number(el.value) || 3)); }, 'change');
    on('[data-gpu]', () => openGpu());
    on('[data-open-casting]', () => openCasting?.());
    on('[data-draw]', (el) => act(() => post(`/${at.sheet}/draw`, { size: el.dataset.draw, tries: at.over.sheets.find((s) => s.id === at.sheet).tries[0] }), { job: true }));
    on('[data-check]', () => act(() => post(`/${at.sheet}/runs/${at.run}/check`), { job: true }));
    on('[data-grey]', () => act(() => post(`/${at.sheet}/runs/${at.run}/grey`), { job: true }));
    on('[data-maps]', () => act(() => post(`/${at.sheet}/runs/${at.run}/maps`, { quick: false }), { job: true }));
    on('[data-accept]', () => act(() => post(`/${at.sheet}/runs/${at.run}/accept`)));
    on('[data-all]', () => act(() => post('/draw-all', { most_usd: at.limit }), { job: true }));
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
      clearInterval(clock);
      clock = setInterval(() => tick(mountEl), 1000);
      draw();
      refresh().then(watch);
    },
    hide() { shown = false; clearTimeout(timer); clearInterval(clock); },
    gpu() { if (shown) refresh(); },
    refresh,
    redraw: draw,
  };
}
