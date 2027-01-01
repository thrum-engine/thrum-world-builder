// A view of a sheet beside the photograph of the casting sheet that shows the same side of her: same piece, same size, one zoom for both.
// The server says what belongs together and how far the two are apart (thrum_pipeline/playground/sheets/identity.py); this only shows it.

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const ORDER = { lost: 0, look: 1, ok: 2, '': 3 };
export const MARK = { lost: '✕', look: '!', ok: '✓', '': '·' };
export const SAID = { lost: 'Not her any more', look: 'Worth a look', ok: 'Still her', '': 'Look for yourself' };
const PHOTOS = { front: 'front', side: 'left side', back: 'back', head: 'portrait', profile: 'profile' };

// Faults of the person and faults of the picture are told apart: a light that is uneven can be drawn again, somebody else cannot be used.
export const ABOUT_HER = new Set(['person', 'shape', 'build', 'tone']);

// The title of the sheet says what it shows; of a view only its side is said.
export const sideOf = (label) => String(label).replace(/^head with hair, /, '').replace(/^whole figure, /, 'body, ');

const factOf = (order, id) => order.identity?.views?.find((v) => v.field === id);

// How a view came out: what the comparison says, and never better than the checks about the person.
export function levelOf(order, id) {
  const bad = (order.check?.checks || []).some((c) => !c.ok && c.field === id && ABOUT_HER.has(c.id));
  return bad ? 'lost' : factOf(order, id)?.level || '';
}
export const faultsOf = (order, id) => (order.check?.checks || []).filter((c) => !c.ok && c.field === id && !ABOUT_HER.has(c.id));

// The views, worst first: lost, then those with a fault of the picture, then the rest as they stand on the sheet.
export function byNeed(order) {
  const rank = (f) => 2 * ORDER[levelOf(order, f.id)] - (faultsOf(order, f.id).length ? 1 : 0);
  return order.fields.map((f, i) => [rank(f), i, f]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(([, , f]) => f);
}

// Where a picture lies behind a window that shows only one piece of it, in per cent of the window.
export function placed([x, y, w, h], [W, H]) {
  const p = (v) => `${(100 * v).toFixed(3)}%`;
  return `left:${p(-x / w)};top:${p(-y / h)};width:${p(W / w)};height:${p(H / h)}`;
}

// One sentence on the whole sheet.
export function verdict(order) {
  const views = (order.identity?.views || []).filter((v) => v.level);
  if (!views.length) return null;
  const name = (v) => sideOf(order.fields.find((f) => f.id === v.field)?.label || v.field);
  const worst = ['lost', 'look'].map((l) => views.filter((v) => v.level === l)).find((v) => v.length);
  if (!worst) return { level: 'ok', text: `Still her in all ${views.length} views that can be measured` };
  const what = [...new Set(worst.flatMap((v) => v.lines.filter((l) => l.level === worst[0].level).map((l) => l.title.toLowerCase())))];
  return { level: worst[0].level, text: `${worst[0].level === 'lost' ? 'Lost' : 'Worth a look'}: ${what.join(', ')}`, where: worst.map(name).join(', ') };
}

export function besideHtml({ order, field, photo, shot, sheetName = 'This sheet' }) {
  const f = order.fields.find((q) => q.id === field);
  const b = factOf(order, field)?.beside;
  const pane = (kind, title, inner) => `<figure class="beside-pane" data-pane="${kind}"><figcaption>${title}</figcaption><div class="beside-window" style="aspect-ratio:${f.w}/${f.h};--ratio:${(f.w / f.h).toFixed(4)}" data-window><div class="beside-move">${inner}</div></div></figure>`;
  const img = (src, box, size, turned, alt) => `<div class="beside-piece ${turned ? 'is-mirrored' : ''}"><img src="${src}" style="${placed(box, size)}" alt="${esc(alt)}" draggable="false"></div>`;
  const hers = b && photo(b.photo);
  const left = hers ? img(hers, b.box, b.size, b.mirrored, `The locked picture, ${PHOTOS[b.photo]}`) : '<div class="beside-none">The casting sheet does not show this from so near.</div>';
  const mine = img(shot, [f.x, f.y, f.w, f.h], [order.width, order.height], false, f.label);
  return `<div class="beside" tabindex="0" aria-label="The locked picture beside this view. Scroll to enlarge both, drag to move, hold Space to lay one over the other.">
    ${pane('master', `Locked picture${b ? `, ${PHOTOS[b.photo]}${b.mirrored ? ', mirrored' : ''}` : ''}`, left)}
    ${pane('sheet', `${esc(sheetName)}, ${esc(sideOf(f.label))}`, `${mine}${hers ? `<div class="beside-over" aria-hidden="true">${left}</div>` : ''}`)}</div>`;
}

export function viewsHtml(order, field) {
  return `<div class="beside-views" role="group" aria-label="Views, worst first">${byNeed(order).map((f) => {
    const level = levelOf(order, f.id);
    const faults = faultsOf(order, f.id).length;
    return `<button type="button" class="beside-view is-${level || 'none'} ${f.id === field ? 'active' : ''}" data-field="${esc(f.id)}" aria-pressed="${f.id === field}" title="${esc(SAID[level] + (faults ? `, and ${faults} ${faults === 1 ? 'fault' : 'faults'} of the picture` : ''))}"><i aria-hidden="true">${MARK[level]}</i>${esc(sideOf(f.label))}${faults ? '<b aria-hidden="true">●</b>' : ''}</button>`;
  }).join('')}</div>`;
}

export function factsHtml(order, field) {
  const v = factOf(order, field);
  const level = levelOf(order, field);
  const her = (order.check?.checks || []).filter((c) => !c.ok && c.field === field && ABOUT_HER.has(c.id));
  const faults = faultsOf(order, field);
  const lines = (v?.lines || []).map((l) => `<div class="beside-line is-${l.level}"><dt>${esc(l.title)}</dt><dd>${esc(l.said)} <i aria-hidden="true">${MARK[l.level]}</i></dd></div>`).join('');
  return `<section><strong class="beside-said is-${level || 'none'}">${SAID[level]}</strong>${lines ? `<dl>${lines}</dl>` : '<p class="muted-xs">Nothing can be measured from this side.</p>'}${her.map((c) => `<p class="beside-fault">${esc(c.meaning)}</p>`).join('')}</section>
    ${faults.length ? `<section><strong>Faults of the picture</strong>${faults.map((c) => `<p class="beside-fault">${esc(c.meaning)}</p>`).join('')}</section>` : ''}`;
}

// Near enough, the larger copies take the place of the small ones, each once it is there.
export function bigger(el) {
  el.querySelectorAll('img[src*="w=2752"]').forEach((img) => {
    if (img.dataset.asked) return;
    img.dataset.asked = '1';
    const big = new Image();
    big.onload = () => { img.src = big.src; };
    big.src = img.src.replace('w=2752', 'w=5504');
  });
}

// One zoom for both windows: wheel or pinch enlarges at the pointer, dragging moves, Space lays the locked picture over the view while it is held.
export function listenBeside(root, at, { bigger: more = bigger } = {}) {
  const el = root.querySelector('.beside');
  if (!el) return;
  at.zoom ||= { k: 1, x: 0, y: 0 };
  const z = at.zoom;
  const show = () => {
    const most = 1 - 1 / z.k; // never past the edge
    z.x = Math.min(most, Math.max(0, z.x));
    z.y = Math.min(most, Math.max(0, z.y));
    el.querySelectorAll('.beside-move').forEach((m) => { m.style.transform = `scale(${z.k}) translate(${-100 * z.x}%,${-100 * z.y}%)`; });
    el.classList.toggle('is-near', z.k > 1);
    if (z.k > 1.6) more(el);
  };
  const to = (k, px, py) => {
    const next = Math.min(12, Math.max(1, k));
    z.x += px / z.k - px / next;
    z.y += py / z.k - py / next;
    z.k = next;
    show();
  };
  el.querySelectorAll('[data-window]').forEach((w) => {
    const at_ = (e) => { const r = w.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; };
    w.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (e.ctrlKey || !e.deltaX || Math.abs(e.deltaY) > Math.abs(e.deltaX)) to(z.k * Math.exp(-e.deltaY * (e.ctrlKey ? 0.012 : 0.003)), ...at_(e));
    }, { passive: false });
    w.addEventListener('dblclick', (e) => (z.k > 1 ? to(1, 0, 0) : to(3, ...at_(e))));
    w.addEventListener('pointerdown', (e) => {
      if (e.button || z.k === 1) return;
      w.setPointerCapture(e.pointerId);
      let [x, y] = at_(e);
      const move = (m) => { const [a, b] = at_(m); z.x -= (a - x) / z.k; z.y -= (b - y) / z.k; [x, y] = [a, b]; show(); };
      const up = () => { w.removeEventListener('pointermove', move); w.removeEventListener('pointerup', up); w.removeEventListener('pointercancel', up); };
      w.addEventListener('pointermove', move);
      w.addEventListener('pointerup', up);
      w.addEventListener('pointercancel', up);
    });
  });
  show();
}
