// What a job of the Sheets page is doing, in words: for the panel on top of the page, the list of sheets and the studio's banner.
// The server reports every step of every sheet (thrum_pipeline/playground/telling.py); nothing here asks the server anything.

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const mmss = (s) => {
  const t = Math.max(0, Math.round(s));
  return t < 3600 ? `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}` : `${Math.floor(t / 3600)}:${String(Math.floor((t % 3600) / 60)).padStart(2, '0')}:${String(t % 60).padStart(2, '0')}`;
};
const about = (s) => (s < 90 ? 'a minute' : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);
const timeOf = (seconds) => new Date(1000 * seconds).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
const nth = (n) => (n === 1 ? 'Next' : `${n}${['', '', 'nd', 'rd'][n] || 'th'} in line`);

// A time with its day where that is not today, so that yesterday's 23:45 does not look like the newest.
export function stamp(iso, now = Date.now()) {
  const d = new Date(iso);
  const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  return d.toDateString() === new Date(now).toDateString() ? time : `${d.toLocaleDateString([], { day: 'numeric', month: 'short' })} ${time}`;
}

const stepOf = (item) => item?.steps?.find((s) => s.status === 'running');
export const itemOf = (job, sheet) => job?.items?.find((i) => i.view === sheet);
export const runningItem = (job) => job?.items?.find((i) => i.status === 'running');

// Seconds a step still takes if the next try passes. `now` in seconds.
function restOf(step, now) {
  const usual = step.usual_s || 60;
  if (step.status === 'waiting') return usual;
  if (step.status !== 'running') return 0;
  const parts = Math.max(1, ...step.tries.map((t) => t.parts || 1));
  const good = new Set(step.tries.filter((t) => t.ok).map((t) => t.part)).size;
  const since = step.tries.at(-1)?.at || step.began;
  return Math.max(0.1 * usual, usual * (1 - good / parts) - (now - since));
}

export const secondsLeft = (job, now = Date.now() / 1000) => (job.items || []).flatMap((i) => i.steps || []).reduce((n, s) => n + restOf(s, now), 0);

// What is being done at this moment: words, its clock, and how far it is (0 to 1, or nothing).
export function doingNow(job, now = Date.now() / 1000) {
  const n = job.now || {};
  if (job.status === 'queued') return { text: job.queue_position > 1 ? `Waiting for ${job.queue_position - 1} other ${job.queue_position === 2 ? 'job' : 'jobs'} of this studio` : 'About to start' };
  const for_ = n.began ? now - n.began : 0;
  if (n.held) return { text: `${n.text || 'The next step'}: waiting for room on this Mac`, began: n.began, why: 'Other work is using its memory. This goes on by itself.' };
  const share = n.share ?? (n.usual_s ? Math.min(0.97, for_ / n.usual_s) : null);
  return { text: [n.text || 'Starting', n.note].filter(Boolean).join(': '), began: n.began, usual: n.usual_s || null, share, late: Boolean(n.usual_s) && for_ > 1.6 * n.usual_s + 20 };
}

// Which step and which try, as "Full size, picture 3 of 14, try 2 of 3".
export function place(job) {
  const n = job.now || {};
  const step = stepOf(runningItem(job));
  return [step?.title, n.parts > 1 ? `picture ${n.part} of ${n.parts}` : '', n.tries > 1 && n.try > 1 ? `try ${n.try} of ${n.tries}` : ''].filter(Boolean).join(', ');
}

const sentence = (s) => { const t = String(s || '').trim(); return t && `${t[0].toUpperCase()}${t.slice(1)}${/[.!?]$/.test(t) ? '' : '.'}`; };

// Why a try was not good, in a few sentences. The same fault in several views is said once.
export function whyNot(t) {
  const kinds = [...new Set(t.failed.map((c) => c.id))].map((id) => t.failed.filter((c) => c.id === id));
  const said = kinds.slice(0, 2).map((cs) => `${sentence(cs[0].meaning || `not ${cs[0].title}`)}${cs.length > 1 ? ` The same in ${cs.length - 1} other ${cs.length === 2 ? 'view' : 'views'}.` : ''}`);
  const rest = kinds.slice(2).map((cs) => `“${cs[0].title}”`);
  return `${t.checks > 1 ? `${t.bad} of ${t.checks} checks failed. ` : ''}${said.join(' ')}${rest.length ? ` Also failed: ${rest.join(', ')}.` : ''}`;
}

// The state of one sheet for the list: [kind, words, title].
export function sheetState(s, job, sheets) {
  const item = ['running', 'queued'].includes(job?.status) ? itemOf(job, s.id) : null;
  if (item?.status === 'running') {
    const n = job.now || {};
    return ['live', [stepOf(item)?.title || 'Starting', n.try > 1 ? `try ${n.try}` : ''].filter(Boolean).join(', '), ''];
  }
  if (item?.status === 'queued') return ['', nth(job.items.filter((i) => i.status === 'queued').indexOf(item) + 1), ''];
  if (item?.status === 'error') return ['bad', 'Left open', item.error || ''];
  if (s.stale) return ['warn', s.stale_why === 'casting' ? 'Earlier casting' : 'To draw again', s.stale_why === 'casting' ? 'Drawn from another casting than the one that is locked now.' : `“${s.stale_why}” has changed since.`];
  if (s.accepted) {
    const mapped = Boolean(s.runs.find((r) => r.id === s.accepted)?.maps?.ok);
    return s.maps && !mapped ? ['accent', 'No normals yet', ''] : ['ok', 'Done', ''];
  }
  if (s.waits_for) {
    const first = (s.needs || []).map((id) => sheets.find((x) => x.id === id)).find((x) => x && (!x.accepted || x.stale));
    return ['', first ? `After ${first.number}` : 'Waiting', s.waits_for];
  }
  const last = s.runs[0];
  if (!last || last.stale) return ['', 'To draw', ''];
  if (last.status === 'error') return ['bad', 'Went wrong', last.error];
  if (last.status !== 'done') return ['', last.status === 'stopped' ? 'Stopped' : 'Drawing', last.error || ''];
  if (!last.ok) return ['bad', `${last.failed} failed`, ''];
  return last.size === 'final' ? ['accent', 'Accept it', ''] : ['accent', 'Draft passed', ''];
}

// ---------- the panel ----------

const SIGN = { done: '✓', failed: '✕', stopped: '–', skipped: '–' };

function stepsHtml(item) {
  return (item?.steps || []).filter((s) => s.status !== 'skipped').map((s) => {
    const bad = s.tries.filter((t) => !t.ok).length;
    const more = s.status === 'done' && bad ? `, ${s.tries.length} tries` : '';
    return `<span class="sheets-step is-${s.status}" ${s.note ? `title="${esc(s.note)}"` : ''}><i aria-hidden="true">${SIGN[s.status] || ''}</i>${esc(s.title)}${s.took_s ? ` <small>${mmss(s.took_s)}${more}</small>` : ''}</span>`;
  }).join('');
}

// `gpu`: {text, ok, extend} about the machine that draws. `hide`: the tries must not be shown, because they are bare and SFW is on.
export function nowHtml(job, { gpu = null, hide = false, now = Date.now() / 1000 } = {}) {
  const item = runningItem(job);
  const d = doingNow(job, now);
  const left = secondsLeft(job, now);
  const many = job.items.length;
  const step = stepOf(item);
  const bad = (step?.tries || []).filter((t) => !t.ok).at(-1);
  const look = bad?.look && !hide ? `<button type="button" class="sent-link" data-try="${esc(bad.look)}">Look at it</button>` : '';
  const where = place(job);
  const foot = [
    many > 1 && item ? `Sheet ${job.items.indexOf(item) + 1} of ${many}` : '',
    left > 20 ? `about ${about(left)} left, done about ${timeOf(now + left)} if nothing has to be drawn again` : '',
    job.most_usd ? `$${(job.spent_usd || 0).toFixed(2)} of $${Number(job.most_usd).toFixed(2)} spent` : '',
  ].filter(Boolean);
  return `<div class="sheets-now-head"><span class="spinner spinner-xs"></span><strong>${esc(item?.label || job.items[0]?.label || 'Sheets')}</strong>${where ? `<span>${esc(where)}</span>` : ''}
      <span class="sheets-now-doing" ${d.why ? `title="${esc(d.why)}"` : ''}>${esc(d.text)}${d.began ? ` <b data-clock="${d.began}">${mmss(now - d.began)}</b>` : ''}${d.usual ? ` <span class="muted-xs">of about ${mmss(d.usual)}</span>` : ''}</span>
      <button type="button" class="btn btn-sm" data-stop>Stop</button></div>
    <div class="sheets-bar ${d.share == null ? 'is-open' : ''}"><i ${d.began && d.usual && job.now?.share == null ? `data-fill="${d.began},${d.usual}"` : ''} style="width:${Math.round(100 * (d.share ?? 1))}%"></i></div>
    ${d.late ? `<p class="sheets-why">This takes longer than usual. Nothing is lost: it goes on, or says what went wrong.</p>` : ''}
    ${bad ? `<p class="sheets-why">Try ${bad.n}${bad.parts > 1 ? ` of picture ${bad.part}` : ''} was not good: ${esc(whyNot(bad))} ${look}</p>` : ''}
    <div class="sheets-steps">${stepsHtml(item)}</div>
    <div class="sheets-now-foot"><span>${foot.map(esc).join(' · ')}</span>${gpu ? `<span class="${gpu.ok ? '' : 'is-warn'}">${esc(gpu.text)}${gpu.extend ? ' <button type="button" class="sent-link" data-extend>Move its end 12 hours on</button>' : ''}</span>` : ''}</div>`;
}

// What became of the last job, until it is put away.
export function overHtml(job) {
  const good = job.status === 'done';
  const open = (job.items || []).filter((i) => i.status === 'error');
  const early = (job.items || []).some((i) => ['queued', 'cancelled'].includes(i.status)); // it did not get to all of them
  const mark = good ? '✓' : job.status === 'cancelled' ? '–' : '✕';
  const at = job.ended ? ` at ${timeOf(job.ended)}` : '';
  const head = good ? 'Finished' : job.status === 'cancelled' ? 'Stopped by you' : open.length && early ? `Stopped: “${open[0].label}” did not work` : open.length && job.items.length > 1 ? 'Finished, with something left open' : 'This did not work';
  const list = open.length && !early && job.items.length > 1;
  const said = list ? String(job.progress_detail || '').replace(/\s*Still open: .*$/s, '') : job.progress_detail || ''; // what is open stands below
  const why = (i) => { const t = String(i.error || ''); return t.startsWith(`${i.label}: `) ? sentence(t.slice(i.label.length + 2)) : t; };
  return `<div class="sheets-now-head"><i class="sheets-mark ${good ? 'ok' : job.status === 'cancelled' ? '' : 'bad'}">${mark}</i><strong>${head}${at}</strong>
      <span class="sheets-now-doing">${job.status === 'cancelled' ? '' : esc(said)}</span><button type="button" class="btn btn-sm" data-away aria-label="Put this message away">OK</button></div>
    ${list ? `<ul class="sheets-open">${open.map((i) => `<li><button type="button" class="sent-link" data-sheet="${esc(i.view)}">${esc(i.label)}</button> ${esc(why(i))}</li>`).join('')}</ul>` : ''}`;
}

// The one line of the studio's banner, on every other page.
export function bannerLine(job, now = Date.now() / 1000) {
  const item = runningItem(job);
  const d = doingNow(job, now);
  const many = job.items?.length || 1;
  const left = secondsLeft(job, now);
  return [item ? `${item.label}${place(job) ? `, ${place(job).toLowerCase()}` : ''}` : '', `${d.text}${d.began ? ` ${mmss(now - d.began)}` : ''}${d.usual ? ` of about ${mmss(d.usual)}` : ''}`,
    many > 1 && item ? `sheet ${job.items.indexOf(item) + 1} of ${many}` : '', left > 60 ? `about ${about(left)} left` : ''].filter(Boolean).join(' · ');
}

// Keep the clocks and bars going between two answers of the server.
export function tick(root, now = Date.now() / 1000) {
  for (const el of root.querySelectorAll('[data-clock]')) el.textContent = mmss(now - Number(el.dataset.clock));
  for (const el of root.querySelectorAll('[data-fill]')) {
    const [began, usual] = el.dataset.fill.split(',').map(Number);
    el.style.width = `${Math.round(100 * Math.min(0.97, (now - began) / usual))}%`;
  }
}
