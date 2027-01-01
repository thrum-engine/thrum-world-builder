// Is a casting roll one that the character sheets can be drawn from? The answer comes with the roll (sheet_casting.py). This file only shows it.

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

export const SHEETS = 'sheets'; // the visual style made for the sheets, and the size

// The look a roll was made in. Older rolls are known by their words, as in sheet_casting.style_of.
export function styleOf(g) {
  return g?.style_preset || ((g?.compiled_prompt || '').includes('Candid unretouched') ? 'cinematic_photo' : 'photoreal');
}

// The look of a picture that follows from a roll, as in sheet_casting.look_for: the window look of older rolls is not handed on.
export function lookFor(g, project) {
  const own = g ? styleOf(g) : null;
  return !own || own === 'photoreal' ? (project?.style_preset || SHEETS) : own;
}

export function lightLabel(style) {
  return style === SHEETS ? 'Even light' : (style === 'cinematic_photo' ? 'Candid' : 'Window light');
}

// A picture that goes along as a reference hands its light on, whatever the words say.
export function lampWarning(g, canLeaveItOut) {
  const light = g?.sheet_check?.items.find((i) => i.id === 'light');
  if (!light || light.ok) return '';
  return ` This picture is not evenly lit, and the new one will copy that from it.${canLeaveItOut ? ' Take it out of the references for even light; another person may come then.' : ''}`;
}

// One line on a roll's card.
export function rollLineHtml(g) {
  const c = g?.sheet_check;
  if (!c) return '';
  const why = c.items.filter((i) => !i.ok).map((i) => i.meaning).join(' ') || 'Even light, whole figure, good stance, plain ground.';
  return `<div class="sent-line muted-xs sheet-line ${c.ok ? 'is-ok' : 'is-not'}" data-tip="${esc(why)}">${c.ok ? '✓ Ready' : `△ ${esc(c.short)}`}</div>`;
}

// The front picture of a roll that is locked, and that the sheets take their light, stance and size from.
export function masterOf(cand, getGen) {
  const front = cand?.slots?.front || {};
  return ['bare', 'studio_grey', 'clothed'].map((l) => getGen(front[l])).find(Boolean) || null;
}

// Under the picture: one line when all is well, otherwise only what is wrong. Everything else is behind Details. `g` is null when there is nothing to judge.
export function statusHtml(g, greyMissing) {
  const c = g?.sheet_check;
  const bad = c ? c.items.filter((i) => !i.ok) : [];
  const say = !g ? '' : (!c ? `<span class="muted-xs">${g.unread ? 'This picture could not be read.' : 'Reading the picture…'}</span>`
    : (bad.map((i) => `<span class="is-not"><strong>△ ${esc(i.short || i.title)}.</strong> ${esc(i.meaning)}</span>`).join('') || '<span class="is-ok">✓ Ready for the sheets</span>'));
  return `<div class="wb-say">${say}</div><div class="wb-say-end">${greyMissing ? '<button type="button" class="link-btn" data-cast-grey data-tip="The same person with grey underwear added">+ Grey version</button>' : ''}<button type="button" class="link-btn" data-wb-details>Details</button></div>`;
}

export function checkHtml(g) {
  if (!g) return '<span class="muted-xs">There is no front picture of this roll yet.</span>';
  const c = g.sheet_check;
  if (!c) return `<span class="muted-xs">${g.unread ? 'This picture could not be read.' : 'Reading the picture…'}</span>`;
  const size = c.large ? '' : `<li class="is-not"><span class="sheets-mark">△</span><span><strong>Drawn small</strong><span class="muted-xs">The head is ${c.head_px || '?'} pixels high. A casting sheet at Master gives the sheets a sharper face. It is another person, though, so choose the person there.</span></span></li>`;
  return `<ul class="sheets-checks sheet-check">${c.items.map((i) => `<li class="${i.ok ? 'ok' : 'is-not'}"><span class="sheets-mark">${i.ok ? '✓' : '△'}</span><span><strong>${esc(i.title)}</strong><span class="muted-xs">${esc(i.meaning)}</span></span></li>`).join('')}${size}</ul>`;
}

// Puts the check into the workbench's card about the picture, and has it made for rolls from before there was one.
export function showInWorkbench({ host, project, cand, getGen, api, again }) {
  if (!host) return;
  let box = host.querySelector('[data-sheet-check]');
  if (!box) {
    box = document.createElement('div');
    box.dataset.sheetCheck = '';
    box.className = 'mt-8';
    host.appendChild(box);
  }
  const g = masterOf(cand, getGen);
  const c = g?.sheet_check;
  box.innerHTML = `<div class="row-between"><span class="section-kicker">FOR THE SHEETS</span>${c ? `<span class="mini-badge ${c.ok && c.large ? 'ok' : ''}">${esc(c.ok && !c.large ? 'Good, but drawn small' : c.short)}</span>` : ''}</div><div class="mt-4">${checkHtml(g)}</div>`;
  if (g && !c && !g.asked) {
    g.asked = true;
    api(`/api/projects/${encodeURIComponent(project.id)}/generations/${encodeURIComponent(g.id)}/sheet-check`)
      .then((res) => { g.sheet_check = res.check; g.unread = !res.check; again(); })
      .catch(() => { g.unread = true; again(); });
  }
}

// What to say once an identity is locked.
export function lockedText(forSheets) {
  const c = forSheets?.check;
  if (!c) return ['Identity locked! Ready for Looks or Agent Handoff.', 'ok'];
  if (!c.ok) return [`Identity locked, but look at this before you draw the sheets. ${c.items.find((i) => !i.ok).meaning}`, 'info'];
  return [c.large ? 'Identity locked. It is good for the character sheets.' : 'Identity locked. It is a small picture: a casting sheet at Master gives the sheets a sharper face.', c.large ? 'ok' : 'info'];
}
