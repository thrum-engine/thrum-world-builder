// Casting as a board: one wording to a row, one seed to a column, so that from one roll to the next only one thing ever changes.
// The same words, seed and size give the same picture, and a few changed words on the same seed keep the person. Nothing here sends a reference.

import { SHEET, SIZES, cropsOf, fieldsOf, isSheet, sized, tierOf } from './casting.js';
import { cents, span } from './machines.js';
import { MARK, listenBeside, placed } from './beside.js';

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const tidy = (s) => String(s || '').trim().replace(/[ \t]+/g, ' ').replace(/\s*\n\s*/g, '\n');
export const wordsOf = (g) => tidy(g?.prompt);

// What is between two wordings, as pieces: {same|gone|new: text}. Word by word.
export function changes(before, after) {
  const a = tidy(before).split(/(\s+|[.,;:])/).filter(Boolean);
  const b = tidy(after).split(/(\s+|[.,;:])/).filter(Boolean);
  let s = 0;
  while (s < a.length && s < b.length && a[s] === b[s]) s += 1;
  let e = 0;
  while (e < a.length - s && e < b.length - s && a[a.length - 1 - e] === b[b.length - 1 - e]) e += 1;
  const x = a.slice(s, a.length - e);
  const y = b.slice(s, b.length - e);
  const out = [];
  const put = (kind, text) => { if (!text) return; if (out.at(-1)?.[0] === kind) out.at(-1)[1] += text; else out.push([kind, text]); };
  put('same', a.slice(0, s).join(''));
  if (x.length * y.length > 250000) {
    put('gone', x.join(''));
    put('new', y.join(''));
  } else {
    const dp = Array.from({ length: x.length + 1 }, () => new Uint16Array(y.length + 1));
    for (let i = x.length - 1; i >= 0; i -= 1) for (let j = y.length - 1; j >= 0; j -= 1) dp[i][j] = x[i] === y[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    let i = 0;
    let j = 0;
    while (i < x.length || j < y.length) {
      if (i < x.length && j < y.length && x[i] === y[j]) { put('same', x[i]); i += 1; j += 1; }
      else if (i < x.length && (j >= y.length || dp[i + 1][j] >= dp[i][j + 1])) { put('gone', x[i]); i += 1; }
      else { put('new', y[j]); j += 1; }
    }
  }
  put('same', e ? a.slice(a.length - e).join('') : '');
  return out;
}

// Only what changed, with a few words around it, so that a row says how it differs and not what all rows have in common.
export function shortDiff(before, after, around = 3) {
  const parts = changes(before, after);
  if (parts.every(([k]) => k === 'same')) return '';
  const cut = (text, at, last) => {
    const w = text.trim().split(/\s+/);
    if (w.length <= 2 * around + 1) return text.trim();
    const head = w.slice(0, around).join(' ');
    const tail = w.slice(-around).join(' ');
    return at === 0 ? `… ${tail}` : last ? `${head} …` : `${head} … ${tail}`;
  };
  return parts.map(([k, t], i) => (k === 'same' ? `<span>${esc(cut(t, i, i === parts.length - 1))}</span>` : t.trim() ? (k === 'gone' ? `<del>${esc(t.trim())}</del>` : `<ins>${esc(t.trim())}</ins>`) : '')).filter(Boolean).join(' ');
}

// The rolls as rows and columns. `shared`: the seeds that were rolled with more than one wording; the other rolls of a row stand behind them.
export function boardOf(rolls, pending = []) {
  const rows = new Map();
  const row = (words) => rows.get(words) || rows.set(words, { words, rolls: [], pending: [], at: '' }).get(words);
  for (const r of rolls) {
    const w = row(wordsOf(r.gen));
    w.rolls.push(r);
    if (r.gen.created_at > w.at) w.at = r.gen.created_at;
  }
  for (const p of pending) { const w = row(tidy(p.words)); w.pending.push(p); w.at = '9'; }
  const seen = new Map();
  for (const w of rows.values()) for (const seed of new Set([...w.rolls.map((r) => r.gen.seed), ...w.pending.map((p) => p.seed)])) seen.set(seed, (seen.get(seed) || 0) + 1);
  const newest = (seed) => rolls.reduce((t, r) => (r.gen.seed === seed && r.gen.created_at > t ? r.gen.created_at : t), '');
  const shared = [...seen].filter(([, n]) => n > 1).sort((a, b) => b[1] - a[1] || (newest(b[0]) > newest(a[0]) ? 1 : -1)).map(([seed]) => seed);
  const sorted = [...rows.values()].sort((a, b) => (b.at > a.at ? 1 : b.at < a.at ? -1 : 0));
  return { rows: sorted, shared };
}

// A roll that was grown out of a draft carries that draft with it: it is not made from its words alone.
export const fromWords = (g) => !g.parent_id || g.coverage_mode === 'minimal_neutral_cover';

// What the next press of the button draws. `known` is the roll that would only be drawn again.
export function orderOf({ change, words, seed, tier, count }, rolls) {
  const same = change === 'words';
  const known = same ? rolls.find((r) => r.gen.seed === seed && tierOf(r.gen.quality_tier) === tier && wordsOf(r.gen) === tidy(words) && fromWords(r.gen)) : null;
  return { known, count: same ? 1 : count, body: { stage: 'explore', framing: SHEET, views: ['front'], count: same ? 1 : count, quality_tier: tier, seed, seed_locked: same, seed_mode: same ? 'same' : 'random', use_pose_guide: false, coverage_mode: 'unobstructed_anatomy', include_studio_wear: false, dual_grey_and_nude: false, custom_positive: String(words).trim(), custom_negative: '' } };
}

const VIEWS = ['face', 'whole', 'front', 'side', 'back', 'profile', 'hands'];
const NAMES = { face: 'Face', whole: 'Whole sheet', front: 'Front', side: 'Side', back: 'Back', profile: 'Profile', hands: 'Hands' };

export function createBoard({ mountEl, getProject, getRolls, getPending, getCost, fileUrl, api, roll, lock, star, remove, openOld, oldCount = () => 0, lastError = () => '', clearError = () => {}, cancel, toast, onOpen = () => {} }) {
  const kept = (() => { try { return JSON.parse(localStorage.getItem('thrum_board') || '{}'); } catch { return {}; } })();
  const at = { owner: null, words: '', change: 'seeds', tier: 'master', count: 4, view: kept.view || 'face', only: false, picked: null, base: null, zoom: { k: 1, x: 0, y: 0 }, facts: {}, all: new Set(), typing: null };
  let shown = false;
  let drawn = '';

  const keep = () => {
    try {
      const all = JSON.parse(localStorage.getItem('thrum_board') || '{}');
      localStorage.setItem('thrum_board', JSON.stringify({ ...all, view: at.view, [at.owner]: { words: at.words, change: at.change, tier: at.tier, count: at.count, picked: at.picked, base: at.base } }));
    } catch { /* private window */ }
  };
  const find = (id) => getRolls().find((r) => r.ids.includes(id)) || null;
  const picked = () => find(at.picked);
  const ofTier = () => getRolls().filter((r) => tierOf(r.gen.quality_tier) === at.tier && (!at.only || r.starred || r.locked));

  function open() {
    const proj = getProject();
    if (!proj || at.owner === proj.id) return;
    let mine = {};
    try { mine = JSON.parse(localStorage.getItem('thrum_board') || '{}')[proj.id] || {}; } catch { /* as new */ }
    Object.assign(at, { owner: proj.id, change: 'seeds', tier: 'master', count: 4, picked: null, base: null, words: '', facts: {}, all: new Set(), only: false }, mine);
    at.words ||= (proj.positive_template || '').trim() || wordsOf(getRolls()[0]?.gen);
    if (!picked()) at.picked = null;
    if (!getRolls().some((r) => tierOf(r.gen.quality_tier) === at.tier) && getRolls().length) at.tier = tierOf(getRolls()[0].gen.quality_tier);
  }

  // What a roll is laid beside: what was chosen for it, or else the same seed with the wording before, or else the locked one.
  function baseOf(r) {
    const chosen = find(at.base);
    if (chosen && chosen.gen.id !== r.gen.id) return chosen;
    const older = getRolls().filter((q) => q.gen.id !== r.gen.id && q.gen.created_at < r.gen.created_at && tierOf(q.gen.quality_tier) === tierOf(r.gen.quality_tier));
    return older.find((q) => q.gen.seed === r.gen.seed) || getRolls().find((q) => q.locked && q.gen.id !== r.gen.id) || older[0] || null;
  }

  // ---------- pictures ----------

  const boxOf = (g, view) => {
    if (view === 'whole' || !isSheet(g)) return { x: 0, y: 0, w: 1, h: 1 };
    return cropsOf(g).find((c) => c.id === view)?.box || { x: 0, y: 0, w: 1, h: 1 };
  };
  // One shape of window for a view, so that both pictures stand in the same place at the same size.
  const shapeOf = (g, view) => { const b = boxOf(g, view); return (b.w * g.width) / (b.h * g.height); };
  const fitted = (g, view, ratio) => { // the piece, widened or heightened to the shape of the window
    const b = boxOf(g, view);
    const own = (b.w * g.width) / (b.h * g.height);
    const w = own < ratio ? (b.w * ratio) / own : b.w;
    const h = own > ratio ? (b.h * own) / ratio : b.h;
    return [b.x - (w - b.w) / 2, b.y - (h - b.h) / 2, w, h];
  };
  const src = (r, w) => { const url = fileUrl(at.owner, r.shown.image_relpath); return w && r.shown.width > w ? sized(url, w) : url; };
  const piece = (r, view, ratio, width, alt) => `<img src="${src(r, width)}" style="${placed(fitted(fieldsOf(r.shown) ? r.shown : r.gen, view, ratio), [1, 1])}" alt="${esc(alt)}" loading="lazy" draggable="false">`;
  const nameOf = (r) => `seed ${r.gen.seed}`;

  // ---------- the board ----------

  function cellHtml(r) {
    const ratio = at.view === 'whole' ? 2 : 0.8;
    const marks = `${r.locked ? '<b title="Locked">🔒</b>' : ''}${r.starred ? '<b title="Shortlisted">★</b>' : ''}`;
    const grown = !fromWords(r.gen);
    return `<button type="button" class="board-cell ${r.gen.id === picked()?.gen.id ? 'is-picked' : ''} ${r.gen.id === find(at.base)?.gen.id ? 'is-base' : ''}" style="aspect-ratio:${ratio}" data-pick="${esc(r.gen.id)}" aria-label="Roll with ${nameOf(r)}${r.starred ? ', shortlisted' : ''}">
      ${piece(r, at.view, ratio, 1100, '')}<span class="board-seed">${r.gen.seed}</span>${marks ? `<span class="board-marks">${marks}</span>` : ''}${grown ? '<span class="board-grown" title="Grown out of a draft, not from its words alone">from a draft</span>' : ''}</button>`;
  }
  const pendingHtml = (p) => `<div class="board-cell is-pending" style="aspect-ratio:${at.view === 'whole' ? 2 : 0.8}"><span>${p.running ? '<i class="spinner spinner-xs"></i> Drawing' : 'Waiting'}</span>${p.seed ? `<span class="board-seed">${p.seed}</span>` : ''}<button type="button" class="link-btn" data-cancel="${esc(p.job)}" data-item="${esc(p.item || '')}">Cancel</button></div>`;

  function boardHtml() {
    const pending = getPending().filter((p) => tierOf(p.tier) === at.tier);
    const { rows, shared } = boardOf(ofTier(), pending);
    if (!rows.length) return `<div class="empty-inline">${at.only ? 'Nothing is shortlisted at this size.' : `No rolls at ${SIZES[at.tier].label} size yet. Describe the character above and roll a few seeds.`}</div>`;
    const cols = shared.slice(0, 12);
    const cost = getCost();
    const one = cost?.[at.tier]?.seconds;
    const price = one ? `${span(one)}${cost.usd_per_hour ? ` · ${cents((one / 3600) * cost.usd_per_hour)}` : ''}` : '';
    return rows.map((row, i) => {
      const before = rows[i + 1];
      const diff = before ? shortDiff(before.words, row.words) : '';
      const open_ = at.all.has(row.words);
      const on = (seed) => row.rolls.filter((r) => r.gen.seed === seed);
      const loose = row.rolls.filter((r) => !cols.includes(r.gen.seed));
      const most = open_ ? loose.length : Math.max(4, 12 - cols.length);
      const waits = row.pending.filter((p) => !cols.includes(p.seed));
      return `<section class="board-row"><div class="board-words">
          <strong>Wording ${rows.length - i}</strong><span class="muted-xs">${row.rolls.length} ${row.rolls.length === 1 ? 'roll' : 'rolls'}</span>
          <p class="board-short">${diff || esc(row.words.length > 150 ? `${row.words.slice(0, 150)}…` : row.words)}</p>
          <button type="button" class="link-btn" data-words="${i}">Use these words</button></div>
        <div class="board-cells">
          ${cols.map((seed) => { const r = on(seed); const p = row.pending.find((q) => q.seed === seed); return r.length ? cellHtml(r[0]) : p ? pendingHtml(p) : `<button type="button" class="board-cell is-open" style="aspect-ratio:${at.view === 'whole' ? 2 : 0.8}" data-fill="${i}" data-seed="${seed}" title="Draw these words on seed ${seed}"><span>+</span><small>${seed}</small><small>${price}</small></button>`; }).join('')}
          ${cols.length && (loose.length || waits.length) ? '<span class="board-gap" aria-hidden="true"></span>' : ''}
          ${waits.map(pendingHtml).join('')}${loose.slice(0, most).map(cellHtml).join('')}
          ${loose.length > most || (open_ && loose.length > 12) ? `<button type="button" class="board-more" data-all="${i}">${open_ ? 'Fewer' : `${loose.length - most} more`}</button>` : ''}
        </div></section>`;
    }).join('');
  }

  // ---------- two rolls side by side ----------

  function stageHtml() {
    const r = picked();
    if (!r) return '';
    const b = baseOf(r);
    const ratio = Math.min(2, Math.max(0.42, shapeOf(r.shown, at.view)));
    const wide = at.zoom.k > 1.6 ? 5504 : 2752;
    const pane = (q, title, extra = '') => `<figure class="beside-pane"><figcaption>${title}</figcaption><div class="beside-window" style="aspect-ratio:${ratio};--ratio:${ratio.toFixed(4)}" data-window><div class="beside-move"><div class="beside-piece">${piece(q, at.view, ratio, wide, `Roll with ${nameOf(q)}`)}</div>${extra}</div></div></figure>`;
    const over = b ? `<div class="beside-over" aria-hidden="true"><div class="beside-piece">${piece(b, at.view, ratio, wide, '')}</div></div>` : '';
    const same = b && b.gen.seed === r.gen.seed;
    const words = b ? shortDiff(wordsOf(b.gen), wordsOf(r.gen), 5) : '';
    const facts = b && at.facts[`${r.gen.id} ${b.gen.id}`];
    const isBase = find(at.base)?.gen.id === r.gen.id;
    const whyNot = tierOf(r.gen.quality_tier) !== 'master' ? 'Only a Master can be locked: the same words at another size are another person.' : !fromWords(r.gen) ? 'This one was grown out of a draft. Draw it from its words alone first, then lock that.' : '';
    return `<div class="board-stage ${at.view === 'whole' ? 'is-wide' : ''}"><div class="beside" tabindex="0" aria-label="Two rolls side by side. Scroll to enlarge both, drag to move, hold Space to lay the baseline over this roll.">
        ${b ? pane(b, `${find(at.base)?.gen.id === b.gen.id ? 'Baseline' : b.locked ? 'Locked' : same ? 'Before the change' : 'Another roll'}, ${nameOf(b)}`) : '<div class="beside-none">Nothing to compare with yet.</div>'}
        ${pane(r, `This roll, ${nameOf(r)}`, over)}</div>
      <aside class="beside-facts">
        <div class="board-acts">
          <button type="button" class="btn btn-sm" data-star aria-pressed="${r.starred}">${r.starred ? '★ Shortlisted' : '☆ Shortlist'}</button>
          <button type="button" class="btn btn-sm" data-base aria-pressed="${isBase}">${isBase ? 'Baseline ✓' : 'Make baseline'}</button>
          <button type="button" class="btn btn-sm btn-primary" data-tweak>Change a word</button>
          <button type="button" class="btn btn-sm btn-ok" data-lock ${whyNot && !r.locked ? 'disabled' : ''} title="${esc(whyNot)}">${r.locked ? 'Go to Sheets' : 'Lock this person'}</button>
        </div>
        ${whyNot && !r.locked ? `<p class="beside-fault">${esc(whyNot)} ${!fromWords(r.gen) ? '<button type="button" class="link-btn" data-alone>Draw it from words</button>' : ''}</p>` : ''}
        ${b ? `<section><strong>What changed</strong><p class="board-diff">${same ? 'Same seed. ' : `Other seed. `}${words || 'The same words.'}</p></section>
        <section><strong>What held</strong>${facts ? (facts.length ? `<dl>${facts.map((l) => `<div class="beside-line is-${l.level}"><dt>${esc(l.title)}</dt><dd>${esc(l.said)} <i aria-hidden="true">${MARK[l.level]}</i></dd></div>`).join('')}</dl>` : '<p class="muted-xs">The portraits could not be read.</p>') : '<p class="muted-xs">Comparing…</p>'}</section>` : ''}
        <details><summary class="muted-xs">All words</summary><p class="board-all">${esc(wordsOf(r.gen))}</p></details>
        <p class="muted-xs">${SIZES[tierOf(r.gen.quality_tier)].label}, ${r.gen.width} × ${r.gen.height}${fromWords(r.gen) ? ', from words and seed' : ', grown out of a draft'}. ${(r.gen.sheet_check?.items || []).filter((i) => !i.ok).map((i) => esc(i.meaning)).join(' ')}</p>
        <div class="row-between"><button type="button" class="link-btn" data-close>Close</button><button type="button" class="link-btn is-bad" data-remove>Delete</button></div>
      </aside></div>`;
  }

  async function compareNow() {
    const r = picked();
    const b = r && baseOf(r);
    if (!b) return;
    const key = `${r.gen.id} ${b.gen.id}`;
    if (at.facts[key]) return;
    try {
      at.facts[key] = (await api(`/api/projects/${encodeURIComponent(at.owner)}/generations/${r.gen.id}/beside/${b.gen.id}`)).lines;
    } catch {
      at.facts[key] = [];
    }
    draw();
  }

  // ---------- the one place to write in ----------

  const seedNow = () => picked()?.gen.seed ?? find(at.base)?.gen.seed ?? getRolls()[0]?.gen.seed ?? null;
  function composerHtml() {
    const seed = seedNow();
    const change = seed == null ? 'seeds' : at.change;
    const many = change === 'words' ? 1 : at.count;
    const cost = getCost();
    const one = cost?.[at.tier]?.seconds;
    const price = one ? `<span class="btn-price">${span(many * one)}${cost.usd_per_hour ? ` · ${cents((many * one * cost.usd_per_hour) / 3600)}` : ''}</span>` : '';
    return `<div class="board-compose"><textarea data-text rows="4" class="textarea-clean" aria-label="Description of the character" placeholder="Describe the person: age, height, build, skin, face, hair, and what shows from the side and from behind. Pose, clothing, light and camera are added for you.">${esc(at.words)}</textarea>
      <div class="board-side"><div class="sheets-seg" role="group" aria-label="What changes in the next roll">
          <button type="button" class="seg-btn ${change === 'words' ? 'active' : ''}" data-change="words" aria-pressed="${change === 'words'}" ${seed == null ? 'disabled' : ''}>Change words${seed == null ? '' : `, keep seed ${seed}`}</button>
          <button type="button" class="seg-btn ${change === 'seeds' ? 'active' : ''}" data-change="seeds" aria-pressed="${change === 'seeds'}">Keep words, new seeds</button></div>
        <div class="board-go">
          <div class="sheets-seg" role="group" aria-label="Size">${['master', 'draft'].map((t) => `<button type="button" class="seg-btn ${at.tier === t ? 'active' : ''}" data-tier="${t}" aria-pressed="${at.tier === t}" title="${esc(SIZES[t].size)}. The same words and seed at another size are another person.">${SIZES[t].label}</button>`).join('')}</div>
          ${change === 'seeds' ? `<select class="select-clean compact-select" data-count aria-label="How many seeds">${[1, 2, 4, 8, 16].map((n) => `<option value="${n}" ${n === at.count ? 'selected' : ''}>${n} ${n === 1 ? 'seed' : 'seeds'}</option>`).join('')}</select>` : ''}
          <button type="button" class="btn btn-primary" data-roll title="⌘↵">Roll ${price}</button></div>
        <div class="board-live" data-live>${liveHtml()}</div></div></div>`;
  }
  // While writing: what is different from the roll these words will be laid beside.
  function liveHtml() {
    const r = picked() || find(at.base);
    if (!r) return '';
    const d = shortDiff(wordsOf(r.gen), at.words, 2);
    return d ? `<span class="muted-xs">Changed:</span> ${d}` : '<span class="muted-xs">The words of this roll, nothing changed yet.</span>';
  }

  function html() {
    const rolls = getRolls();
    const n = (t) => rolls.filter((r) => tierOf(r.gen.quality_tier) === t).length;
    const old = oldCount();
    const bad = lastError();
    return `${composerHtml()}${bad ? `<div class="board-error" role="alert"><span>${esc(bad)}</span><button type="button" class="link-btn" data-clear>Put away</button></div>` : ''}
      <div class="board-body ${picked() ? 'has-stage' : ''}">
      <div class="board-bar"><div class="sheets-seg" role="group" aria-label="What is shown">${VIEWS.map((v) => `<button type="button" class="seg-btn ${at.view === v ? 'active' : ''}" data-view="${v}" aria-pressed="${at.view === v}">${NAMES[v]}</button>`).join('')}</div>
        <label class="toggle-mini"><input type="checkbox" data-only ${at.only ? 'checked' : ''}> Shortlist only</label>
        <span class="muted-xs">${n(at.tier)} ${SIZES[at.tier].label} rolls${n(at.tier === 'master' ? 'draft' : 'master') ? `, ${n(at.tier === 'master' ? 'draft' : 'master')} at the other size` : ''}</span><span class="sheets-gap"></span>
        ${old ? `<button type="button" class="link-btn" data-old>${old} older single ${old === 1 ? 'picture' : 'pictures'}</button>` : ''}</div>
      ${stageHtml()}<div class="board-rows" data-rows>${boardHtml()}</div></div>`;
  }

  function draw() {
    if (!shown || !getProject()) return;
    open();
    const next = html();
    if (next === drawn && mountEl.firstChild) return;
    const text = mountEl.querySelector('[data-text]');
    const caret = text && document.activeElement === text ? [text.selectionStart, text.selectionEnd, text.scrollTop] : null;
    const scroll = mountEl.querySelector('.board-body')?.scrollTop || 0;
    const had = Boolean(mountEl.querySelector('.beside'));
    mountEl.innerHTML = drawn = next;
    const body = mountEl.querySelector('.board-body');
    if (body) body.scrollTop = had === Boolean(picked()) ? scroll : 0;
    if (caret) {
      const t = mountEl.querySelector('[data-text]');
      t.focus({ preventScroll: true });
      t.setSelectionRange(caret[0], caret[1]);
      t.scrollTop = caret[2];
    }
    listen();
    compareNow();
  }

  function pick(id, focus = true) {
    at.picked = id;
    keep();
    draw();
    onOpen(id);
    if (focus) mountEl.querySelector('.beside')?.focus({ preventScroll: true });
  }

  async function go(body, known) {
    if (!body.custom_positive) { toast('Describe the person first', 'err'); mountEl.querySelector('[data-text]')?.focus(); return; }
    if (known) { toast('These words were already drawn on this seed: here it is. Drawing it again would give the same picture.', 'ok'); pick(known.gen.id); return; }
    await roll(body, { baseline: body.seed_locked ? picked()?.gen.id || at.base : null });
  }

  function rollNow() {
    const seed = seedNow();
    const change = seed == null ? 'seeds' : at.change;
    const o = orderOf({ change, words: at.words, seed: change === 'words' ? seed : Math.floor(1e5 + Math.random() * 9e8), tier: at.tier, count: at.count }, getRolls());
    go(o.body, o.known);
  }

  function step(dx, dy) {
    const cells = [...mountEl.querySelectorAll('[data-pick]')];
    const now = cells.find((c) => c.dataset.pick === picked()?.gen.id);
    if (!now) return;
    let next = null;
    if (dx) next = cells[cells.indexOf(now) + dx];
    else { // the same seed in another wording comes before whatever stands above or below
      const rows = [...mountEl.querySelectorAll('.board-row')];
      const seed = picked().gen.seed;
      for (let i = rows.indexOf(now.closest('.board-row')) + dy; i >= 0 && i < rows.length && !next; i += dy) next = [...rows[i].querySelectorAll('[data-pick]')].find((c) => find(c.dataset.pick)?.gen.seed === seed);
    }
    if (next) { pick(next.dataset.pick); mountEl.querySelector('.board-cell.is-picked')?.scrollIntoView({ block: 'nearest', inline: 'nearest' }); }
  }

  function listen() {
    const on = (sel, what, type = 'click') => mountEl.querySelectorAll(sel).forEach((el) => el.addEventListener(type, (e) => what(el, e)));
    const set = (more) => { Object.assign(at, more); keep(); draw(); };
    const { rows } = boardOf(ofTier(), getPending().filter((p) => tierOf(p.tier) === at.tier));
    on('[data-text]', (el) => { at.words = el.value; keep(); mountEl.querySelector('[data-live]').innerHTML = liveHtml(); drawn = ''; }, 'input');
    on('[data-text]', (el, e) => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); rollNow(); } }, 'keydown');
    on('[data-change]', (el) => set({ change: el.dataset.change }));
    on('[data-tier]', (el) => set({ tier: el.dataset.tier }));
    on('[data-count]', (el) => set({ count: Number(el.value) }), 'change');
    on('[data-view]', (el) => set({ view: el.dataset.view, zoom: { k: 1, x: 0, y: 0 } }));
    on('[data-only]', (el) => set({ only: el.checked }), 'change');
    on('[data-roll]', rollNow);
    on('[data-pick]', (el) => pick(el.dataset.pick));
    on('[data-all]', (el) => { const w = rows[el.dataset.all].words; if (!at.all.delete(w)) at.all.add(w); draw(); });
    on('[data-words]', (el) => { set({ words: rows[el.dataset.words].words }); mountEl.querySelector('[data-text]').focus(); });
    on('[data-fill]', (el) => { const o = orderOf({ change: 'words', words: rows[el.dataset.fill].words, seed: Number(el.dataset.seed), tier: at.tier, count: 1 }, getRolls()); go(o.body, o.known); });
    on('[data-cancel]', (el) => cancel(el.dataset.cancel, el.dataset.item));
    on('[data-old]', () => openOld());
    on('[data-clear]', () => { clearError(); draw(); });
    on('[data-close]', () => pick(null, false));
    on('[data-star]', () => star(picked()));
    on('[data-base]', () => set({ base: find(at.base)?.gen.id === picked().gen.id ? null : picked().gen.id }));
    on('[data-tweak]', () => { set({ words: wordsOf(picked().gen), change: 'words', tier: tierOf(picked().gen.quality_tier) }); const t = mountEl.querySelector('[data-text]'); t.focus(); });
    on('[data-alone]', () => { const g = picked().gen; const o = orderOf({ change: 'words', words: wordsOf(g), seed: g.seed, tier: 'master', count: 1 }, getRolls()); go(o.body, o.known); });
    on('[data-lock]', () => lock(picked()));
    on('[data-remove]', () => { const r = picked(); at.picked = null; keep(); remove(r); });
    listenBeside(mountEl, at);
  }

  document.addEventListener('keydown', (e) => {
    if (!shown || !at.picked || !mountEl.offsetParent || e.metaKey || e.ctrlKey || e.altKey || e.target.closest?.('input, textarea, select, [role="dialog"]')) return;
    const over = mountEl.querySelector('.beside');
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') step(e.key === 'ArrowRight' ? 1 : -1, 0);
    else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') step(0, e.key === 'ArrowDown' ? 1 : -1);
    else if (e.key === ' ' && over && !e.target.closest?.('button, a, summary')) over.classList.add('is-over');
    else if (e.key === 'Escape') pick(null, false);
    else return;
    e.preventDefault();
  });
  const apart = () => mountEl.querySelector('.beside.is-over')?.classList.remove('is-over');
  document.addEventListener('keyup', (e) => { if (e.key === ' ') apart(); });
  window.addEventListener('blur', apart);

  return {
    show() { shown = true; draw(); },
    hide() { shown = false; },
    draw,
    pick,
    picked: () => at.picked,
    // A roll has come: it is shown beside what it was changed from, unless something else is being looked at or written.
    came(id, baseline) { if (baseline && (!at.picked || at.picked === baseline)) { const r = find(id); if (r) pick(r.gen.id, false); } else draw(); },
  };
}
