// The rented GPUs: which machines run, which one this studio draws on, and an interactive workflow-aware picker
// with real per-datacenter stock, region scoping, VRAM fit filters, sortable columns, and what each may cost at most.
// Every machine shows how it ends: by itself after a while without work, and at the latest at a set time.

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const short = (gpu) => String(gpu || '').replace('NVIDIA ', '').replace('GeForce ', '').replace(' Generation', '').replace(' 80GB', '').replace('-80GB', '');
const usd = (v) => (v == null ? '' : `$${Number(v).toFixed(2)}`);
export const cents = (v) => (v < 0.01 ? '< 1 ¢' : (v < 1 ? `${(100 * v).toFixed(v < 0.1 ? 1 : 0)} ¢` : usd(v)));
export function span(s) {
  if (s < 90) return `${Math.max(1, Math.round(s))} s`;
  if (s < 600) return `${(s / 60).toFixed(1).replace('.0', '')} min`;
  return s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;
}
const minutes = (m) => (m < 100 ? `${Math.max(1, Math.round(m))} min` : `${(m / 60).toFixed(1)} h`);

const LEASES = [[120, '2 hours'], [360, '6 hours'], [720, '12 hours'], [1440, '1 day'], [4320, '3 days']];
const IDLES = [[5, '5 min'], [10, '10 min'], [15, '15 min'], [30, '30 min'], [60, '1 hour'], [0, 'never']];
const ALONE = 360; // minutes: the longest a machine gets that cannot end itself
const PHASES = { waiting_ssh: 'Starting', uploading: 'Setting up', downloading: 'Loading the model', starting_comfy: 'Starting the image engine', connecting_tunnel: 'Connecting' };

const H3_CLEAR_DCS = new Set([
  'CA-MTL-1', 'CA-MTL-3', 'CA-MTL-4', 'CA-WPG-1',
  'EUR-IS-1', 'EUR-IS-2', 'EUR-IS-3', 'EUR-IS-4', 'EUR-IS-5',
  'EUR-NO-1', 'EUR-NO-2', 'AP-JP-1', 'AP-IN-1', 'AP-IN-2', 'OC-AU-1',
]);

const REGION_SCOPES = [
  ['ANY', 'All regions (global)'],
  ['EUROPE', 'Europe (EU / IS / NO)'],
  ['NORTH_AMERICA', 'North America (CA / US)'],
  ['H3_GLOBAL', 'H3 License-Clear (CA / IS / NO / JP / AU)'],
  ['APAC', 'Asia-Pacific (JP / IN / AU)'],
];

function dcMatchesScope(dc, scope) {
  if (!scope || scope === 'ANY') return true;
  if (scope === 'H3_GLOBAL') return H3_CLEAR_DCS.has(dc);
  if (scope === 'EUROPE') return dc.startsWith('EU-') || dc.startsWith('EUR-');
  if (scope === 'NORTH_AMERICA') return dc.startsWith('CA-') || dc.startsWith('US-');
  if (scope === 'APAC') return dc.startsWith('AP-') || dc.startsWith('OC-');
  return dc === scope;
}

// A time of day, with the day where it is not today.
export function when(seconds, now = Date.now()) {
  const d = new Date(1000 * seconds);
  const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  return d.toDateString() === new Date(now).toDateString() ? time : `${d.toLocaleDateString([], { weekday: 'short' })} ${time}`;
}

// When a machine ends at the latest, in seconds since 1970: what it knows itself, or else RunPod's own stop time.
export const latestEnd = (pod) => pod.end_at || (pod.stop_at ? Date.parse(pod.stop_at) / 1000 : null);

// How a machine ends, and whether that can be relied on.
export function ending(pod, now = Date.now()) {
  const at = latestEnd(pod);
  const latest = at ? `at ${when(at, now)} at the latest` : '';
  const idle = pod.limit_min > 0 ? `after ${minutes(pod.limit_min)} without work` : '';
  if (pod.ends_by === 'itself') return { ok: true, text: `Ends itself ${[idle, latest].filter(Boolean).join(', ') || 'never: both stops are off'}`, why: 'A watchdog on the machine does this, so it also works while this Mac is asleep or off.' };
  const stop = at ? `RunPod stops it at ${when(at, now)}.` : 'RunPod has no stop time for it either.';
  if (pod.ends_by === 'studio') return { ok: false, text: `Only this Mac ends it, ${idle}. ${stop}`, why: 'It has no watchdog of its own. While the Mac sleeps nobody notices that it stands still.' };
  return pod.ends_by ? { ok: false, text: `Nobody notices when it stands still. ${stop}`, why: pod.watchdog_said || 'The studio cannot ask it what it is doing.' } : { ok: true, text: `Looking at it… ${at ? stop : ''}`, why: '' };
}

// Three cards that differ in what they are good for, out of those that can be had: the cheapest for all sheets, the fastest at a usual price, and the one between them
// that loses least on both. Anything else is a choice between cards that are worse at everything.
export function threeOf(gpus, most = 3.5) {
  const can = (gpus || []).filter((g) => g.stock !== 'none' && g.sheets?.seconds && g.price <= most);
  if (!can.length) return [];
  const least = (key) => can.reduce((a, b) => (key(b) < key(a) ? b : a));
  const cheap = least((g) => g.sheets.usd + g.sheets.seconds / 1e7);
  const fast = least((g) => g.sheets.seconds + g.sheets.usd / 1e3);
  const rest = can.filter((g) => g !== cheap && g !== fast && g.sheets.seconds < cheap.sheets.seconds && g.sheets.usd < fast.sheets.usd);
  const worth = (g) => g.sheets.seconds * g.sheets.usd;
  const between = rest.length ? rest.reduce((a, b) => (worth(b) < worth(a) ? b : a)) : null;
  if (cheap === fast) return [{ name: 'Best now', g: cheap }]; // one card is the cheapest for the work and the fastest
  return [['Cheap', cheap], ['Balanced', between], ['Fast', fast]].filter(([, g], i, all) => g && all.findIndex(([, q]) => q === g) === i).map(([name, g]) => ({ name, g }));
}

// What the machines cost at this moment and what comes of it, as short pieces.
export function meter(ov, now = Date.now()) {
  const run = (ov.pods || []).filter((p) => p.status === 'RUNNING');
  const rate = run.reduce((n, p) => n + Number(p.total_per_hr || 0), 0);
  const here = run.find((p) => p.drawn_here);
  const up = here?.started_at ? (now - Date.parse(here.started_at)) / 1000 : 0;
  return {
    rate,
    here,
    spent: here?.est_session_usd ?? null,
    share: here?.drew_s != null && up > 300 ? Math.min(1, here.drew_s / up) : null,
    hours: rate > 0 && ov.balance_usd != null ? ov.balance_usd / rate : null,
    others: run.filter((p) => !p.drawn_here),
  };
}

// What a machine does at this moment, in a few words.
export function doing(pod, ov) {
  const t = ov.gpu_telemetry;
  if (ov.bootstrap?.active && ov.bootstrap.pod_id === pod.id) return `${PHASES[ov.bootstrap.phase] || 'Setting up'}, ${span(ov.bootstrap.elapsed_s || 0)}`;
  if (pod.drawn_here && t?.reachable && t.queue_running) return t.queue_pending ? `Drawing, ${t.queue_pending} more waiting` : 'Drawing';
  if (pod.state === 'ending') return 'Ending itself';
  if (pod.state === 'working') return 'Working';
  if (pod.state === 'idle') return pod.idle_min < 1 ? 'Nothing to do' : `Nothing to do for ${minutes(pod.idle_min)}${pod.idle_ends_min == null ? '' : `, ends in ${minutes(pod.idle_ends_min)}`}`;
  return pod.drawn_here ? 'Ready' : 'Running';
}

// The choices with the present value among them, should that be another one.
const withNow = (choices, now, name) => (choices.some(([v]) => v === now) ? choices : [...choices, [now, name(now)]].sort((a, b) => (a[0] || 1e9) - (b[0] || 1e9)));

export function createMachines({ mountEl, api, toast, confirmAction, refresh, onBound }) {
  let ov = null;
  let cat = null;
  let catFetchedAt = 0;
  let catError = '';
  let lease = Number(localStorage.getItem('thrum_gpu_latest_end')) || 0; // 0: as the server has it
  let fitFilter = localStorage.getItem('thrum_gpu_fit') || 'all'; // all | noswap | budget | value
  let regionScope = localStorage.getItem('thrum_gpu_region') || 'ANY';
  let sortBy = localStorage.getItem('thrum_gpu_sort') || 'recommended'; // recommended | price | stock | draft | master_cost | master_speed | sheets_time | sheets_cost | vram
  let sortDir = localStorage.getItem('thrum_gpu_sort_dir') || 'asc';
  let includeSoldOut = localStorage.getItem('thrum_gpu_soldout') === '1';
  let searchQuery = '';
  let busy = ''; // what was pressed last, until it is answered
  let failed = '';

  const send = (path, method, body) => api(path, { method, headers: { 'Content-Type': 'application/json' }, body: body ? JSON.stringify(body) : undefined });

  async function act(key, work, done) {
    if (busy) return;
    busy = key;
    failed = '';
    draw();
    try {
      await work();
      if (done) toast(done, 'ok');
    } catch (err) {
      failed = err.message;
    }
    busy = '';
    await refresh();
    draw();
  }

  async function loadCards(force = false) {
    try {
      cat = await api(force ? '/api/runpod/catalog?refresh=1' : '/api/runpod/catalog');
      catFetchedAt = Date.now();
      catError = '';
    } catch (err) {
      catError = err.message;
    }
    draw();
  }

  const button = (key, label, cls = '', extra = '') => `<button type="button" class="btn btn-sm ${cls}" data-do="${key}" ${busy ? 'disabled' : ''} ${extra}>${busy === key ? '<span class="spinner spinner-xs"></span> ' : ''}${label}</button>`;

  function machineHtml(p) {
    const on = p.status === 'RUNNING';
    const memory = cat?.gpus.find((g) => g.id === p.gpu)?.memory_gb || p.gpu_memory_gb;
    const hasGlobalShare = ((p.mounts || {}).global || []).length > 0 || (ov?.global_volumes || []).some((v) => v.name === 'thrum-h3-models');
    const setting = Boolean(ov.bootstrap?.active && ov.bootstrap.pod_id === p.id);
    const otherSetting = Boolean(ov.bootstrap?.active && ov.bootstrap.pod_id && ov.bootstrap.pod_id !== p.id);
    const metaParts = [memory ? `${memory} GB` : '', p.datacenter || '', p.name || ''].filter(Boolean).join(' · ');
    const facts = on
      ? [`${usd(p.total_per_hr)}/h`, `${usd(p.est_session_usd)} so far`]
      : [`${usd(p.cost_per_hr)}/h when it runs`];
    const who = (p.users || []).map((u) => `<span class="mini-badge warn">${esc(u)}</span>`).join('');
    let drawBtn = '';
    if (!p.drawn_here) {
      if (setting) {
        drawBtn = '<span class="mini-badge accent"><span class="spinner spinner-xs"></span> Setting up · connects automatically</span>';
      } else {
        drawBtn = button(`bind:${p.id}`, 'Draw here', p.ours === false ? '' : 'btn-primary', otherSetting ? 'disabled data-tip="Wait for the current machine setup to finish first"' : '');
      }
    }
    const buttons = on
      ? [drawBtn, button(`log:${p.id}`, 'Log'), button(`end:${p.id}`, 'Shut down', 'btn-danger')]
      : [button(`wake:${p.id}`, 'Start again', '', 'data-tip="It was emptied when it stopped, so this takes as long as a new one. Its place may be taken, too."'), button(`end:${p.id}`, 'Delete', 'btn-danger')];
    const bootDetail = setting && ov.bootstrap?.message ? `<div class="muted-xs">${esc(ov.bootstrap.message)}</div>` : '';
    return `
      <div class="machine ${p.drawn_here ? 'is-here' : ''} ${on ? '' : 'is-off'}">
        <div class="machine-head">
          <strong>${esc(short(p.gpu))}</strong><span class="muted-xs">${esc(metaParts)}</span>
          ${p.drawn_here ? '<span class="mini-badge ok">This studio draws here</span>' : on && p.ours === false ? '<span class="mini-badge warn" data-tip="It was not started by this studio. Shutting it down ends whatever it does.">Other work</span>' : ''}
          ${on && hasGlobalShare ? '<span class="mini-badge" data-tip="Mounted cross-region Global Volume /workspace/thrum-models">Global cache</span>' : ''}${who}
        </div>
        <div class="muted-xs">${on ? `<span class="${setting || p.state === 'working' ? 'machine-busy' : ''}">${esc(doing(p, ov))}</span> · ` : ''}${facts.join(' · ')}</div>
        ${bootDetail}
        ${on ? endHtml(p) : ''}
        <div class="machine-actions">${buttons.join('')}</div>
      </div>`;
  }

  // The line that says how this machine ends, with the latest end to move.
  function endHtml(p) {
    const e = ending(p);
    const own = p.ends_by === 'itself' || p.ours;
    const give = !e.ok && !p.ours ? button(`guard:${p.id}`, 'Let it end itself', '', 'data-tip="Puts a watchdog on this machine"') : '';
    return `<div class="machine-end ${e.ok ? '' : 'is-open'}"><span class="machine-end-text" ${e.why ? `data-tip="${esc(e.why)}"` : ''}>${e.ok ? (e.why ? '✓' : '') : '⚠'} ${esc(e.text)}</span>
      <select class="select-clean compact-select" data-end="${esc(p.id)}" aria-label="Move the latest end" ${busy ? 'disabled' : ''}><option value="">${busy === `move:${p.id}` ? 'Moving…' : 'Move the latest end'}</option>${LEASES.filter(([m]) => own || m <= ALONE).map(([m, l]) => `<option value="${m}">in ${l}</option>`).join('')}</select>${give}</div>`;
  }

  function scopedCard(g) {
    const rawRegions = g.regions || [];
    if (!rawRegions.length && regionScope === 'ANY') return g;
    const filtered = rawRegions.filter((dc) => dcMatchesScope(dc, regionScope));
    const stock = rawRegions.length === 0 && g.stock !== 'none' && regionScope === 'ANY'
      ? g.stock
      : (filtered.length === 0 ? 'none' : (g.stock === 'plenty' && regionScope === 'ANY' ? 'plenty' : (filtered.length >= 5 ? 'plenty' : (filtered.length >= 3 ? 'some' : 'few'))));
    return {
      ...g,
      regions: filtered,
      region_count: filtered.length,
      stock,
    };
  }

  function matchesFilters(g) {
    if (fitFilter === 'noswap' && g.memory_gb < 80) return false;
    if (fitFilter === 'budget' && g.price > 1.50) return false;
    if (fitFilter === 'value' && ((g.warn_tags || []).length > 0 || g.price > 3.50)) return false;
    if (searchQuery) {
      const q = searchQuery.toLowerCase();
      const hay = `${g.name} ${g.id} ${g.memory_gb}gb ${g.vram_note || ''} ${(g.regions || []).join(' ')} ${(g.tags || []).join(' ')}`.toLowerCase();
      if (!q.split(/\s+/).every((term) => hay.includes(term))) return false;
    }
    return true;
  }

  function sortCards(list) {
    if (sortBy === 'recommended') return list;
    const mult = sortDir === 'desc' ? -1 : 1;
    const num = (v, fallback) => (v == null || Number.isNaN(Number(v)) ? fallback : Number(v));
    return [...list].sort((a, b) => {
      // Keep in-stock above sold-out unless includeSoldOut is explicitly comparing prices/speeds
      if (!includeSoldOut && (a.stock === 'none') !== (b.stock === 'none')) {
        return a.stock === 'none' ? 1 : -1;
      }
      let va = 0;
      let vb = 0;
      switch (sortBy) {
        case 'price':
          va = num(a.price, 999);
          vb = num(b.price, 999);
          break;
        case 'stock':
          va = num(a.region_count, a.stock !== 'none' ? 1 : 0);
          vb = num(b.region_count, b.stock !== 'none' ? 1 : 0);
          break;
        case 'vram':
          va = num(a.memory_gb, 0);
          vb = num(b.memory_gb, 0);
          break;
        case 'draft':
          va = num(a.draft?.seconds, 99999);
          vb = num(b.draft?.seconds, 99999);
          break;
        case 'master_speed':
          va = num(a.master?.seconds, 99999);
          vb = num(b.master?.seconds, 99999);
          break;
        case 'master_cost':
          va = num(a.master?.usd, 999);
          vb = num(b.master?.usd, 999);
          break;
        case 'sheets_time':
          va = num(a.sheets?.seconds, 999999);
          vb = num(b.sheets?.seconds, 999999);
          break;
        case 'sheets_cost':
          va = num(a.sheets?.usd, 999);
          vb = num(b.sheets?.usd, 999);
          break;
        default:
          return 0;
      }
      if (va !== vb) return (va - vb) * mult;
      return (num(a.price, 999) - num(b.price, 999));
    });
  }

  const cell = (v, tip = '') => (v?.seconds ? `<td ${tip ? `data-tip="${esc(tip)}"` : ''}><strong>${v.known === 'estimate' ? '~ ' : ''}${span(v.seconds)}</strong><span class="muted-xs">${cents(v.usd)}</span></td>` : '<td class="muted-xs">not tried yet</td>');

  function stockHtml(g) {
    if (g.stock === 'none') return '<span class="stock is-none">Sold out</span>';
    const regions = g.regions || [];
    const n = g.region_count || regions.length;
    if (n > 0) {
      const cls = g.stock === 'plenty' || n >= 5 ? 'plenty' : (g.stock === 'some' || n >= 3 ? 'some' : 'few');
      const head = g.stock === 'plenty' ? `Plenty · ${n} ${n === 1 ? 'region' : 'regions'}` : `${n} ${n === 1 ? 'region' : 'regions'}`;
      const preview = regions.length <= 2 ? regions.join(', ') : `${regions.slice(0, 2).join(', ')} +${regions.length - 2}`;
      const tip = `In stock in (${regions.length}): ${regions.join(', ')}`;
      return `<span class="stock is-${cls}" data-tip="${esc(tip)}">${esc(head)}</span><span class="muted-xs" data-tip="${esc(tip)}">${esc(preview)}</span>`;
    }
    const label = { plenty: 'Plenty', some: 'Some', few: 'Few left', none: 'Sold out' }[g.stock] || 'Unknown';
    return `<span class="stock is-${g.stock || 'unknown'}">${label}</span>`;
  }

  function cardHtml(g) {
    const fit = g.vram_note ? `${g.memory_gb} GB · ${g.vram_note}` : `${g.memory_gb} GB`;
    const goodBadges = (g.tags || []).map((t) => `<span class="mini-badge ok">${esc(t)}</span>`).join('');
    const warnBadges = (g.warn_tags || []).map((t) => `<span class="mini-badge warn">${esc(t)}</span>`).join('');
    const most = (g.price * lease) / 60;
    const span_ = LEASES.find(([m]) => m === lease)?.[1] || minutes(lease);
    const draftTip = g.draft?.seed_seconds && g.prompt_swap_s > 0
      ? `~${span(g.draft.seconds)} when editing prompt (includes ~${Math.round(g.prompt_swap_s)}s 46 GB model swap); ~${span(g.draft.seed_seconds)} when rolling more seeds of the unchanged prompt`
      : 'Both models stay resident in VRAM — no model-swap delay when editing prompts';
    return `
      <tr class="${g.stock === 'none' ? 'is-out' : ''}">
        <td><strong>${esc(g.name)}</strong><span class="muted-xs">${esc(fit)}</span>${goodBadges}${warnBadges}</td>
        <td><strong>${usd(g.price)}</strong><span class="muted-xs" data-tip="Only if it has work for the whole ${span_}. It ends itself earlier when the work is done.">at most $${most < 10 ? most.toFixed(2) : Math.round(most)}</span></td>
        <td>${stockHtml(g)}</td>
        ${cell(g.draft, draftTip)}${cell(g.master)}${cell(g.sheets)}
        <td>${button(`rent:${g.id}`, 'Start', (g.tags || []).length && g.stock !== 'none' ? 'btn-primary' : '', g.stock === 'none' || ov?.bootstrap?.active ? 'disabled' : '')}</td>
      </tr>`;
  }

  function sortTh(colKey, label, defaultDir = 'asc', tip = '') {
    const active = sortBy === colKey;
    const arrow = active ? (sortDir === 'asc' ? ' ↑' : ' ↓') : '';
    return `<th><button type="button" class="gpu-th-sort ${active ? 'is-active' : ''}" data-sort="${colKey}" data-default-dir="${defaultDir}" ${tip ? `data-tip="${esc(tip)}"` : ''}>${label}${arrow}</button></th>`;
  }

  const tableHtml = (rows) => `
    <table class="card-table">
      <thead>
        <tr>
          ${sortTh('vram', 'Card &amp; VRAM fit', 'desc', 'Sort by GPU VRAM capacity')}
          ${sortTh('price', 'An hour', 'asc', 'Sort by hourly GPU price')}
          ${sortTh('stock', 'Global stock', 'desc', 'Sort by number of regions with live stock')}
          ${sortTh('draft', 'Draft', 'asc', 'Sort by 6 MP draft render speed')}
          ${sortTh('master_speed', 'Master', 'asc', 'Sort by 61 MP master render time')}
          ${sortTh('sheets_time', 'All 7 sheets', 'asc', 'Sort by total time to render all 7 character sheets')}
          <th></th>
        </tr>
      </thead>
      <tbody>${rows.map(cardHtml).join('')}</tbody>
    </table>`;

  function freshnessText() {
    if (!catFetchedAt) return '';
    const sec = Math.max(0, Math.round((Date.now() - catFetchedAt) / 1000));
    return sec < 5 ? 'checked just now' : `checked ${sec}s ago`;
  }

  function globalShareBanner() {
    const gvols = ov?.global_volumes || [];
    const found = gvols.find((v) => v.name === 'thrum-h3-models');
    if (found) {
      return `<span class="mini-badge ok" data-tip="Cross-region RunPod Global Volume (${esc(found.id)}) mounts at /workspace/thrum-models in every datacenter worldwide — staging all 49 GB MiniMax H3 weights onto local NVMe without re-downloading from HuggingFace.">✓ Global Model Share · all regions</span>`;
    }
    return button('mkvol:global', 'Create Global Model Share', '', 'data-tip="Provision the cross-region thrum-h3-models Global Volume (first 100 GB free on RunPod)"');
  }

  function draw() {
    if (!mountEl || !ov) return;
    if (!ov.configured) {
      mountEl.innerHTML = '<div class="gpu-inline-alert">Put <code>RUNPOD_API_KEY</code> into <code>world-builder/craft/.env</code> to rent GPUs.</div>';
      return;
    }
    const activeSearchFocused = mountEl.contains(document.activeElement) && document.activeElement?.dataset?.gpuSearch !== undefined;
    const caretPos = activeSearchFocused ? document.activeElement.selectionStart : null;

    const run = ov.pods.filter((p) => p.status === 'RUNNING').sort((a, b) => Number(b.drawn_here) - Number(a.drawn_here));
    const off = ov.pods.filter((p) => p.status !== 'RUNNING' && p.actions?.includes('start'));
    const boot = ov.bootstrap || {};

    const scopedAll = (cat?.gpus || []).map(scopedCard);
    const filteredAll = scopedAll.filter(matchesFilters);
    const sortedAll = sortCards(filteredAll);

    const availableCards = sortedAll.filter((g) => g.stock !== 'none');
    const soldOutCards = sortedAll.filter((g) => g.stock === 'none');
    const mainRows = includeSoldOut ? sortedAll : availableCards;

    // Counts across fit modes (on current regionScope, in-stock count)
    const inStockInScope = scopedAll.filter((g) => g.stock !== 'none');
    const countAll = inStockInScope.length;
    const countNoSwap = inStockInScope.filter((g) => g.memory_gb >= 80).length;
    const countBudget = inStockInScope.filter((g) => g.price <= 1.50).length;
    const countValue = inStockInScope.filter((g) => !(g.warn_tags || []).length && g.price <= 3.50).length;

    const guard = ov.auto_shutoff || {};
    lease ||= guard.hard_cutoff_min || 720;
    const open = [...mountEl.querySelectorAll('details[open]')].map((d) => d.dataset.keep);

    const fitChip = (id, label, count, tip) => `<button type="button" class="gpu-chip ${fitFilter === id ? 'is-active' : ''}" data-fit="${id}" data-tip="${esc(tip)}">${esc(label)} <span class="gpu-chip-count">${count}</span></button>`;

    mountEl.innerHTML = `
      ${failed ? `<div class="gpu-inline-alert">${esc(failed)}</div>` : ''}
      ${boot.phase === 'error' ? `<div class="gpu-inline-alert">The machine could not be set up: ${esc(boot.message)}</div>` : ''}
      ${meterHtml(meter(ov))}
      <section>
        ${run.map(machineHtml).join('')}
        ${run.length > 1 ? '<p class="muted-xs">Pictures of this studio go to the machine marked green. A picture that is being drawn is finished where it began.</p>' : ''}
      </section>
      <section>
        <div class="row-between gpu-head-row">
          <div class="gpu-title-cluster">
            <h4>Start ${run.length ? 'another' : 'one'}</h4>
          </div>
        </div>
        ${threeHtml()}
        <div class="machine-rules">
          <span class="machine-rules-sign" aria-hidden="true">⏻</span>
          <label>Ends itself after <select class="select-clean compact-select" data-idle>${withNow(IDLES, guard.idle_timeout_min ?? 15, minutes).map(([m, l]) => `<option value="${m}" ${m === (guard.idle_timeout_min ?? 15) ? 'selected' : ''}>${l}</option>`).join('')}</select> without work,</label>
          <label>at the latest after <select class="select-clean compact-select" data-lease>${withNow(LEASES, lease, minutes).map(([m, l]) => `<option value="${m}" ${m === lease ? 'selected' : ''}>${l}</option>`).join('')}</select></label>
          <span class="muted-xs">Both clocks run on the machine itself, so this Mac can sleep.</span>
        </div>

        <details class="advanced-details" data-keep="all" ${open.includes('all') ? 'open' : ''}><summary><span>All cards</span><span class="mini-badge">${availableCards.length} can be had</span></summary><div class="advanced-details-body">
        <div class="row-between"><span class="muted-xs">${esc(freshnessText())}</span><span>${globalShareBanner()} ${button('refresh:stock', '↻ Refresh', '', 'data-tip="Look at all data centres again"')}</span></div>
        ${cat ? `
        <div class="gpu-toolbar">
          <div class="gpu-chip-bar" role="group" aria-label="Filter GPUs by workflow fit">
            ${fitChip('all', 'All fits', countAll, 'Every GPU suited to 48–61 MP MiniMax H3 Image (32 GB RTX 5090 + all 48–180 GB cards)')}
            ${fitChip('value', 'Best tradeoffs', countValue, 'Hide dominated cards (slower & costlier/pic) and >$3.50/h emergency tiers')}
            ${fitChip('noswap', 'No-swap 80 GB+', countNoSwap, 'Keep both Qwen3-VL (25 GB) and H3 Image (20 GB) in VRAM simultaneously — fastest for 7-sheet batches')}
            ${fitChip('budget', '≤ $1.50/h', countBudget, 'Low hourly burn for interactive prompt exploration')}
          </div>
          <div class="gpu-controls-row">
            <input type="search" class="input-clean compact-input gpu-search-input" data-gpu-search placeholder="Filter card or region (e.g. 6000, EU-RO-1)…" value="${esc(searchQuery)}" aria-label="Filter GPUs or datacenters">
            <select class="select-clean compact-select" data-region aria-label="Datacenter region filter" data-tip="Filter stock to a region or H3 license-clear territory and launch there">
              ${REGION_SCOPES.map(([val, lbl]) => `<option value="${val}" ${val === regionScope ? 'selected' : ''}>${esc(lbl)}</option>`).join('')}
            </select>
            <select class="select-clean compact-select" data-sort-select aria-label="Sort GPUs">
              <option value="recommended:asc" ${sortBy === 'recommended' ? 'selected' : ''}>Sort: Recommended</option>
              <option value="master_cost:asc" ${sortBy === 'master_cost' && sortDir === 'asc' ? 'selected' : ''}>Sort: Cheapest / master</option>
              <option value="sheets_cost:asc" ${sortBy === 'sheets_cost' && sortDir === 'asc' ? 'selected' : ''}>Sort: Cheapest / 7 sheets</option>
              <option value="sheets_time:asc" ${sortBy === 'sheets_time' && sortDir === 'asc' ? 'selected' : ''}>Sort: Fastest 7 sheets</option>
              <option value="master_speed:asc" ${sortBy === 'master_speed' && sortDir === 'asc' ? 'selected' : ''}>Sort: Fastest master</option>
              <option value="price:asc" ${sortBy === 'price' && sortDir === 'asc' ? 'selected' : ''}>Sort: Lowest $/hour</option>
              <option value="stock:desc" ${sortBy === 'stock' && sortDir === 'desc' ? 'selected' : ''}>Sort: Most regions in stock</option>
              <option value="vram:desc" ${sortBy === 'vram' && sortDir === 'desc' ? 'selected' : ''}>Sort: Highest VRAM</option>
            </select>
            <button type="button" class="gpu-chip ${includeSoldOut ? 'is-active' : ''}" data-toggle-soldout data-tip="Mix sold-out cards inline to compare against usual reference prices like L40S">Sold out (${soldOutCards.length})</button>
          </div>
        </div>
        ` : ''}

        ${cat ? (mainRows.length ? tableHtml(mainRows) : `<p class="muted-xs">No in-stock GPUs match your active filter${soldOutCards.length && !includeSoldOut ? ` (${soldOutCards.length} matching cards are currently sold out — click “Sold out (${soldOutCards.length})” to compare)` : ''}.</p>`) : `<p class="muted-xs">${catError ? esc(catError) : 'Checking live stock across all 37 RunPod regions…'}</p>`}
        ${cat && !includeSoldOut && soldOutCards.length ? `<details class="advanced-details" data-keep="soldout" ${open.includes('soldout') ? 'open' : ''}><summary><span>Sold out in this filter</span><span class="mini-badge">${soldOutCards.length} cards · expand to compare reference prices</span></summary><div class="advanced-details-body">${tableHtml(soldOutCards)}</div></details>` : ''}
        <p class="muted-xs">Click any column header to sort. 80 GB+ cards hold both Qwen3-VL (25 GB) and H3 Image (20 GB) in VRAM together with zero model swaps across multi-reference sheets.</p></div></details>
      </section>
      ${off.length ? `<details class="advanced-details" data-keep="off" ${open.includes('off') ? 'open' : ''}><summary><span>Stopped machines</span><span class="mini-badge">${off.length}</span></summary><div class="advanced-details-body"><div class="row-between"><span class="muted-xs">They were emptied when they stopped. They cost nothing and are of no more use than a new one.</span>${button('purge:stopped', `Delete all ${off.length} stopped`, 'btn-danger')}</div>${off.map(machineHtml).join('')}</div></details>` : ''}
      <pre class="compiled-pre" data-log hidden></pre>`;

    mountEl.querySelector('[data-lease]')?.addEventListener('change', (e) => {
      lease = Number(e.target.value);
      localStorage.setItem('thrum_gpu_latest_end', String(lease));
      draw();
    });
    mountEl.querySelector('[data-idle]')?.addEventListener('change', (e) => {
      const m = Number(e.target.value);
      act('idle', () => send('/api/runpod/auto-shutoff', 'PUT', { idle_timeout_min: m }), m ? `Machines end themselves after ${minutes(m)} without work` : 'Machines no longer end for lack of work');
    });
    for (const el of mountEl.querySelectorAll('[data-end]')) {
      el.addEventListener('change', () => {
        const [id, m] = [el.dataset.end, Number(el.value)];
        el.blur();
        if (m) act(`move:${id}`, async () => {
          const { end_at: at } = await send(`/api/runpod/pods/${encodeURIComponent(id)}/lease`, 'PATCH', { lease_minutes: m });
          toast(`Ends at ${when(at)} at the latest`, 'ok');
        });
      });
    }
    mountEl.querySelector('[data-region]')?.addEventListener('change', (e) => {
      regionScope = e.target.value;
      localStorage.setItem('thrum_gpu_region', regionScope);
      draw();
    });
    mountEl.querySelector('[data-sort-select]')?.addEventListener('change', (e) => {
      const [col, dir] = e.target.value.split(':');
      sortBy = col;
      sortDir = dir || 'asc';
      localStorage.setItem('thrum_gpu_sort', sortBy);
      localStorage.setItem('thrum_gpu_sort_dir', sortDir);
      draw();
    });
    const searchEl = mountEl.querySelector('[data-gpu-search]');
    if (searchEl) {
      searchEl.addEventListener('input', (e) => {
        searchQuery = e.target.value;
        draw();
      });
      if (activeSearchFocused) {
        searchEl.focus();
        if (caretPos != null) searchEl.setSelectionRange(caretPos, caretPos);
      }
    }
  }

  function meterHtml(m) {
    if (!m.rate) return `<div class="gpu-meter is-off"><strong>Nothing is running</strong><span>No money is being spent${ov.balance_usd == null ? '' : `. ${usd(ov.balance_usd)} left`}</span></div>`;
    const low = m.hours != null && m.hours < 2;
    return `<div class="gpu-meter"><div><strong>${usd(m.rate)}</strong><span>an hour now${m.others.length + (m.here ? 1 : 0) > 1 ? `, ${m.others.length + (m.here ? 1 : 0)} machines` : m.here ? '' : ', for other work'}</span></div>
      ${m.spent == null ? '' : `<div><strong>${usd(m.spent)}</strong><span>spent on this studio's card</span></div>`}
      ${m.share == null ? '' : `<div class="${m.share < 0.25 ? 'is-warn' : ''}" title="The rest of the time it was being set up, waiting for checks on this Mac, or for you."><strong>${Math.round(100 * m.share)} %</strong><span>of that time it was drawing</span></div>`}
      ${m.hours == null ? '' : `<div class="${low ? 'is-warn' : ''}"><strong>${m.hours < 1.5 ? minutes(60 * m.hours) : `${m.hours.toFixed(1)} h`}</strong><span>until the ${usd(ov.balance_usd)} are gone</span></div>`}</div>`;
  }

  function threeHtml() {
    const three = threeOf((cat?.gpus || []).map(scopedCard));
    const why = { 'Best now': 'Lowest cost for the work and the shortest wait', Cheap: 'Lowest cost for the work', Balanced: 'Little slower than the fastest', Fast: 'Shortest wait' };
    if (!three.length) return `<p class="muted-xs">${cat ? 'None of the usual cards can be had at the moment. All cards are listed below.' : esc(catError) || 'Looking for cards that can be had…'}</p>`;
    const first = three.some((t) => t.name === 'Balanced') ? 'Balanced' : three[0].name;
    return `<div class="gpu-three">${three.map(({ name, g }) => `<div class="gpu-pick ${name === first ? 'is-first' : ''}"><div><strong>${name}</strong><span class="muted-xs">${why[name]}</span></div>
      <div class="gpu-pick-card">${esc(g.name)}<span>${usd(g.price)} an hour</span></div>
      <dl><div><dt>One Master roll</dt><dd>${span(g.master?.seconds || 0)} · ${cents(g.master?.usd || 0)}</dd></div><div><dt>All 7 sheets</dt><dd>${span(g.sheets.seconds)} · ${cents(g.sheets.usd)}</dd></div></dl>
      ${button(`rent:${g.id}`, 'Start', name === first ? 'btn-primary' : '', ov?.bootstrap?.active ? 'disabled' : '')}</div>`).join('')}</div>
      <p class="muted-xs">Drawing time alone. Setting up takes 3 to 5 minutes, and the checks on this Mac come on top.</p>`;
  }

  const podOf = (id) => ov.pods.find((p) => p.id === id);
  const inUse = (p) => (p.users || []).length > 0;

  async function pressed(key) {
    const [what, id] = [key.slice(0, key.indexOf(':') < 0 ? undefined : key.indexOf(':')), key.slice(key.indexOf(':') + 1)];
    const p = podOf(id);
    if (what === 'refresh') {
      act(key, () => loadCards(true), 'Refreshed global GPU stock');
    } else if (what === 'mkvol') {
      act(key, () => send('/api/runpod/global-volumes', 'POST'), 'Global Model Share ready');
    } else if (what === 'purge') {
      const off = (ov?.pods || []).filter((x) => x.status !== 'RUNNING' && x.actions?.includes('start'));
      if (!off.length) return;
      if (!(await confirmAction({ title: `Delete all ${off.length} stopped machines?`, body: 'They are empty. Your pictures are on this Mac, and the model stays on its shared disk.', confirmLabel: `Delete ${off.length} machines`, danger: true }))) return;
      act(key, async () => {
        for (const item of off) {
          await send(`/api/runpod/pods/${encodeURIComponent(item.id)}/action`, 'POST', { action: 'terminate' });
        }
      }, `Deleted ${off.length} stopped machines`);
    } else if (what === 'bind') {
      if (inUse(p) && !(await confirmAction({ title: `Draw on this ${short(p.gpu)} too?`, body: `${p.users.join(' and ')} is on it now. A card draws one picture at a time, so you would wait for each other.`, confirmLabel: 'Draw here' }))) return;
      act(key, async () => {
        const got = await send(`/api/runpod/pods/${encodeURIComponent(id)}/connect`, 'POST');
        if (got.ready) {
          toast(`This studio draws on the ${short(p.gpu)} now`, 'ok');
          await onBound();
        }
      });
    } else if (what === 'guard') {
      act(key, () => send(`/api/runpod/pods/${encodeURIComponent(id)}/watchdog`, 'POST'), `This ${short(p.gpu)} ends itself now`);
    } else if (what === 'end') {
      const on = p.status === 'RUNNING';
      const warn = [p.ours === false ? `It was not started by this studio: “${p.name}” belongs to other work, and what it is doing would be lost.` : '', inUse(p) ? `${p.users.join(' and ')} is on it now.` : '', p.state === 'working' ? 'It is working at this moment.' : '', 'Its disk is deleted. Your pictures are on this Mac.'].filter(Boolean).join(' ');
      if (!(await confirmAction({ title: `${on ? 'Shut down' : 'Delete'} this ${short(p.gpu)}?`, body: warn, confirmLabel: on ? (p.ours === false ? 'End the other work' : 'Shut down') : 'Delete', danger: true }))) return;
      act(key, () => send(`/api/runpod/pods/${encodeURIComponent(id)}/action`, 'POST', { action: 'terminate' }), on ? 'Shut down' : 'Deleted');
    } else if (what === 'wake') {
      act(key, () => send('/api/runpod/start', 'POST', { pod_id: id, gpu_id: p.gpu, lease_minutes: lease }), `Starting the ${short(p.gpu)} again`);
    } else if (what === 'rent') {
      const g = (cat?.gpus || []).map(scopedCard).find((x) => x.id === id) || cat.gpus.find((x) => x.id === id);
      const agreed = g.approval !== 'explicit' || (await confirmAction({ title: `Start a ${g.name} for ${usd(g.price)} an hour?`, body: `It ends itself when its work is done. If it had work all the time, it would cost ${usd((g.price * lease) / 60)} until its latest end. This card is above the standard hourly tier.`, confirmLabel: `Start for ${usd(g.price)}/h` }));
      if (!agreed) return;
      const scopeLabel = regionScope !== 'ANY' ? ` (${regionScope})` : '';
      act(key, () => send('/api/runpod/start', 'POST', { gpu_id: id, lease_minutes: lease, datacenter_id: regionScope, price_agreed: g.approval === 'explicit' }).then(() => loadCards(true)), `Starting ${g.name}${scopeLabel}, ready in ~3–5 minutes`);
    } else if (what === 'log') {
      const pre = mountEl.querySelector('[data-log]');
      pre.hidden = false;
      pre.textContent = 'Loading…';
      try {
        pre.textContent = (await api(`/api/runpod/pods/${encodeURIComponent(id)}/logs`)).logs || 'Nothing yet.';
      } catch (err) {
        pre.textContent = err.message;
      }
      pre.scrollIntoView({ block: 'nearest' });
    }
  }

  mountEl?.addEventListener('click', (e) => {
    const fitBtn = e.target.closest('[data-fit]');
    if (fitBtn) {
      fitFilter = fitBtn.dataset.fit;
      localStorage.setItem('thrum_gpu_fit', fitFilter);
      draw();
      return;
    }
    const soldBtn = e.target.closest('[data-toggle-soldout]');
    if (soldBtn) {
      includeSoldOut = !includeSoldOut;
      localStorage.setItem('thrum_gpu_soldout', includeSoldOut ? '1' : '0');
      draw();
      return;
    }
    const sortBtn = e.target.closest('[data-sort]');
    if (sortBtn) {
      const col = sortBtn.dataset.sort;
      if (sortBy === col) {
        sortDir = sortDir === 'asc' ? 'desc' : 'asc';
      } else {
        sortBy = col;
        sortDir = sortBtn.dataset.defaultDir || 'asc';
      }
      localStorage.setItem('thrum_gpu_sort', sortBy);
      localStorage.setItem('thrum_gpu_sort_dir', sortDir);
      draw();
      return;
    }
    const b = e.target.closest('[data-do]');
    if (b && !b.disabled) pressed(b.dataset.do);
  });

  return {
    show(next) {
      const log = mountEl?.querySelector('[data-log]:not([hidden])')?.textContent;
      ov = next;
      if (!mountEl || (mountEl.contains(document.activeElement) && ['SELECT', 'INPUT'].includes(document.activeElement.tagName))) return;
      draw();
      if (log) {
        const pre = mountEl.querySelector('[data-log]');
        pre.hidden = false;
        pre.textContent = log;
      }
    },
    loadCards,
  };
}
