/**
 * Thrum Character Creation Playground — Interactive Studio Frontend
 * Unified top-bar Model Switcher, context-aware per-stage studio rail,
 * side-by-side roll comparison, 10-point rotation rig, and live RunPod H3 control.
 */

import {
  createThemeController,
  initAccessibleTooltips,
  pushToast,
  runUndoableAction,
  confirmActionModal,
  copyWithButtonFeedback,
  initCollapsibleRail,
  initComposerSplitter,
  openManagedOverlay,
  closeManagedOverlay,
  closeTopManagedOverlay,
  formatTurnaroundMetricBadge,
} from './studio/ui-kit.js';
import { createComparator } from './studio/comparator.js';
import {
  mountPromptRecipeBar,
  assembleOrderedTraitProse,
  evaluateScopedTraits,
  loadRecipePrefs,
  saveRecipePrefs,
  renderFriendlyBindingsHtml,
} from './studio/prompt-recipe.js';
import {
  createTweakThreadsStudio,
  applyContiguousSelection,
} from './studio/threads.js';
import {
  createSculptStageController,
  matchBakedSculptCharacter,
} from './studio/sculpt-bridge.js';
import { createSheetsPage } from './studio/sheets.js';
import { SHEETS, styleOf, lightLabel, rollLineHtml, showInWorkbench, lockedText } from './studio/sheet-casting.js';

let themeController = null;
let promptRecipeController = null;
let threadsStudio = null;
let wbComparator = null;
let compareModalComparator = null;
let wardrobeComparator = null;
let turnComparator = null;
let sculptController = null;
let sheetsPage = null;

const HAIR_COLOR_SWATCHES = [
  { label: 'Deep Mahogany', hex: '#3d1e17', value: 'deep mahogany brown with warm copper highlights' },
  { label: 'Jet Blue-Black', hex: '#141923', value: 'glossy jet blue-black' },
  { label: 'Espresso', hex: '#261a14', value: 'rich natural espresso dark brown' },
  { label: 'Warm Chestnut', hex: '#6c3e26', value: 'warm sunlit chestnut brown' },
  { label: 'Copper Auburn', hex: '#9e4122', value: 'vivid natural copper-auburn red' },
  { label: 'Honey Blonde', hex: '#c8a165', value: 'natural honey dirty blonde with darker roots' },
  { label: 'Platinum Buzz', hex: '#e2dcd2', value: 'bleached platinum blonde with natural dark roots' },
  { label: 'Silver-Grey', hex: '#adb5bd', value: 'weathered silver-grey salt-and-pepper' },
];

function escapeHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

const state = {
  lastTurnError: null,
  allJobs: [],
  queuePollTimer: null,
  bootstrap: null,
  projects: [],
  characters: [],
  project: null,
  view: 'library', // library | studio
  sfwMode: localStorage.getItem('thrum_sfw_mode') !== '0',
  newVersionSourceId: null,
  stage: 'explore', // explore | confirm | wardrobe | turnaround | handoff
  framing: 'full_body', // portrait | full_body (Explore & Confirm)
  wardrobeFraming: 'full_body', // portrait | full_body (Looks)
  quality: 'draft', // draft | confirm | master
  exploreFilter: 'all',
  groupByPrompt: localStorage.getItem('thrum_group_by_prompt') !== '0',
  selectMode: false,
  selectedRollIds: [],
  compareMode: false,
  compareIds: [],
  selectedGenId: null,
  inspectGenId: null,
  activeTurnView: 'front',
  turnChannel: 'photo', // photo | normal | depth | guide
  guideOpacity: 0,
  inspectZoom: 1,
  inspectPan: { x: 0, y: 0 },
  activeCandidateId: null,
  wbView: 'front',
  wbLayer: 'studio_grey',
  wbStageIntent: 'tweak', // tweak | layer | angle | confirm | master
  wbStageLayer: null,
  wbStageView: null,
  wbStageUseParentRef: true,
  wbStageUseFaceCrop: true,
  wbPreviewSeq: 0,
  wbCompare: false,
  wbMaximized: false,
  wbBaselineKey: 'auto',
  librarySearch: '',
  libraryFilter: 'all',
  rangeAnchorGroupKey: null,
  hiddenGenIds: new Set(),
  hiddenCandIds: new Set(),
  wardrobeCompareOpen: false,
  wardrobeSelectedGenId: null,
  turnCompareTarget: 'none', // none | guide | hero
  overviewHeroLayer: null,
  hiddenLookIds: new Set(),
  hiddenRefIds: new Set(),
  pendingThreadByJobId: new Map(),
  activeJobId: null,
  activeJob: null,
  activeJobs: [],
  lastJobError: null,
  lastJobErrorObj: null,
  saveTimer: null,
  runpodOverview: null,
  runpodCatalog: null,
  runpodPollTimer: null,
  wasBootstrapping: false,
  lastGpuError: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || JSON.stringify(err);
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function toast(msg, kind = 'info') {
  pushToast(msg, kind);
}

function fileUrl(charId, relpath) {
  return `/api/files/${encodeURIComponent(charId)}/${relpath.split('/').map(encodeURIComponent).join('/')}`;
}

function guideUrl(style, viewId) {
  const s = style === 'auto'
    ? (state.project?.active_provider === 'minimax_h3' ? 'mono' : 'stick')
    : style;
  return `/api/guides/${encodeURIComponent(s === 'none' ? 'mono' : s)}/${encodeURIComponent(viewId)}`;
}

function getProviderMeta(pid) {
  return (state.bootstrap?.providers || []).find((p) => p.id === pid) || null;
}

function getGen(id) {
  return (state.project?.generations || []).find((g) => g.id === id) || null;
}

// The roll a picture belongs to. Not by seed: several rolls can share one.
function rollOf(g, cands = state.project?.candidates || []) {
  for (let at = g, n = 0; at && n < 8; at = getGen(at.parent_id), n += 1) {
    const cand = cands.find((c) => c.id === at.candidate_id
      || c.root_generation_id === at.id
      || (at.pair_id && getGen(c.root_generation_id)?.pair_id === at.pair_id)
      || Object.values(c.slots || {}).some((layers) => Object.values(layers || {}).includes(at.id)));
    if (cand) return cand;
  }
  return null;
}

const layerIdOf = (g) => g.layer || (isSensitiveGen(g) ? 'bare' : (g.coverage_mode === 'minimal_neutral_cover' ? 'studio_grey' : 'clothed'));

// ---------- Unsaved Prompt Draft Persistence (Hot-Reload & Refresh Safe) ----------

const DRAFT_STORAGE_KEY = 'thrum_unsaved_drafts_v1';

function _readAllDrafts() {
  try {
    return JSON.parse(sessionStorage.getItem(DRAFT_STORAGE_KEY) || '{}') || {};
  } catch (_) {
    return {};
  }
}

function saveDraftText(scopeKey, value, serverBaseline = '') {
  if (!scopeKey) return;
  try {
    const all = _readAllDrafts();
    const valStr = String(value ?? '');
    const baseStr = String(serverBaseline ?? '');
    if (!valStr.trim() || valStr.trim() === baseStr.trim()) {
      delete all[scopeKey];
    } else {
      all[scopeKey] = { value: valStr, baseline: baseStr, at: Date.now() };
    }
    sessionStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(all));
  } catch (_) {}
}

function loadDraftText(scopeKey, serverBaseline = '') {
  if (!scopeKey) return null;
  const entry = _readAllDrafts()[scopeKey];
  if (!entry || typeof entry.value !== 'string') return null;
  if (String(entry.baseline ?? '').trim() !== String(serverBaseline ?? '').trim()) {
    return null;
  }
  return entry.value;
}

function clearDraftText(scopeKey) {
  if (!scopeKey) return;
  try {
    const all = _readAllDrafts();
    if (scopeKey in all) {
      delete all[scopeKey];
      sessionStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(all));
    }
  } catch (_) {}
}

function hasFocusedTextEditor() {
  const el = document.activeElement;
  if (!el) return false;
  if (el.tagName === 'TEXTAREA') return true;
  if (el.tagName === 'INPUT') {
    const t = (el.type || 'text').toLowerCase();
    return ['text', 'search', 'url', 'number'].includes(t);
  }
  return Boolean(el.isContentEditable);
}

// Every picture that went to the model with the prompt, also those the studio adds by itself. null = not recorded.
function picturesSent(g) {
  if (!Array.isArray(g?.drawn_with)) return null;
  const proj = state.project;
  const cand = rollOf(g);
  const candHasBare = Boolean(
    cand && Object.values(cand.slots || {}).some((lmap) => Boolean(lmap?.bare || lmap?.bald_sculpt))
  );
  return g.drawn_with.map((sent) => {
    const src = sent.generation_id ? getGen(sent.generation_id) : null;
    const layer = (src && WB_LAYERS.find((l) => l.id === layerIdOf(src))?.short) || '';
    const isRoll = src && sent.role && sent.role.startsWith('anchor_');
    const isFaceCrop = sent.role === 'face' && sent.added_by !== 'user';
    const name = isFaceCrop
      ? `${cand?.label || (src && rollOf(src)?.label) || 'Candidate'} Face Crop`
      : ((isRoll && [rollOf(src)?.label, layer].filter(Boolean).join(' ')) || sent.label);
    const sizeText = isFaceCrop ? '1:1 crop' : (src ? `${src.width}×${src.height}` : '');
    const size = sizeText ? `, ${sizeText}` : '';
    const by = sent.added_by === 'user' ? 'attached by you' : 'added by studio';
    let thumbUrl = '';
    if (proj && isFaceCrop) {
      const crop = src?.face_crop_relpath || cand?.face_crop_relpath || proj.sculpt_face_crop_relpath;
      if (crop) thumbUrl = fileUrl(proj.id, crop);
      else if (src?.image_relpath) thumbUrl = fileUrl(proj.id, src.image_relpath);
    } else if (proj && src?.image_relpath) {
      thumbUrl = fileUrl(proj.id, src.image_relpath);
    } else if (proj && sent.added_by === 'user') {
      const sLbl = String(sent.label || '').trim();
      const refMatch = (proj.references || []).find(
        (r) => r.label === sLbl
          || r.filename === sLbl
          || (r.filename && sLbl && r.filename.startsWith(`${sLbl}.`))
          || (r.relpath && r.relpath.includes(sLbl))
      );
      if (refMatch?.filename) thumbUrl = fileUrl(proj.id, `refs/${refMatch.filename}`);
      else if (refMatch?.relpath) thumbUrl = fileUrl(proj.id, refMatch.relpath);
    } else if (proj && sent.role === 'pose_guide') {
      thumbUrl = guideUrl(proj.guide_style || 'auto', g.view || 'front');
    }
    const isSens = Boolean(
      (src && isSensitiveGen(src))
      || (isFaceCrop && (candHasBare || isSensitiveGen(g)))
    );
    return {
      id: src?.id || '',
      name,
      roleLabel: sent.label || '',
      sizeText,
      addedBy: by,
      thumbUrl,
      sensitive: isSens,
      detail: `${name === sent.label ? name : `${sent.label} ${name}`}${size} (${by})`,
    };
  });
}

function sentLineHtml(g) {
  const sent = picturesSent(g);
  if (!sent) return '';
  const text = sent.length
    ? `${sent.length === 1 ? '1 ref' : `${sent.length} refs`}: ${sent.map((s) => s.name).join(' + ')}`
    : 'No refs: prompt and seed only';
  const tip = sent.length ? `Drawn with ${sent.map((s) => s.detail).join(' and ')}` : 'No picture was sent along with the prompt';
  return `<div class="sent-line muted-xs" data-tip="${escapeHtml(tip)}">${escapeHtml(text)}</div>`;
}

function sentDetailHtml(g) {
  const sent = picturesSent(g);
  if (!sent) return 'not recorded for this picture';
  if (!sent.length) return 'none, prompt and seed only';
  return sent.map((s) => (s.id
    ? `<button type="button" class="sent-link" data-open-sent="${s.id}" data-tip="Open this picture">${escapeHtml(s.detail)}</button>`
    : escapeHtml(s.detail))).join(' and ');
}

function applySfwMode({ rerender = false } = {}) {
  document.body.classList.toggle('sfw-mode', state.sfwMode);
  const btn = $('#sfwToggleBtn');
  if (btn) {
    btn.classList.toggle('active', state.sfwMode);
    btn.innerHTML = state.sfwMode ? '<span>🛡 SFW</span>' : '<span>👁 SFW Off</span>';
  }
  sculptController?.syncLiveStateToIframe?.();
  try {
    localStorage.setItem('thrum_sfw_mode', state.sfwMode ? '1' : '0');
  } catch (_) {}
  if (rerender && state.project) {
    // Swap paired SFW/NSFW cards in place immediately!
    if (state.stage === 'sheets') sheetsPage?.redraw?.();
    if (!$('#inspectModal').hidden && state.inspectGenId) {
      const grp = findPairGroupForGen(state.inspectGenId);
      if (grp?.hasPair) {
        const nextG = state.sfwMode ? grp.sfw : grp.nsfw;
        if (nextG) openInspectModal(nextG.id, { preserveZoom: true });
      }
    }
    if (state.stage === 'confirm' && state.selectedGenId) {
      const grp = findPairGroupForGen(state.selectedGenId);
      if (grp?.hasPair) {
        const nextG = state.sfwMode ? grp.sfw : grp.nsfw;
        if (nextG) state.selectedGenId = nextG.id;
      }
      renderConfirm();
    }
    if (state.stage === 'overview') renderOverview();
    if (state.activeCandidateId) renderWorkbench();
    renderExplore();
  }
}

const _CLOTHED_PROMPT_RE = /\b(studio wardrobe|wardrobe:|wearing |dressed in |two-piece|one-piece|singlet|compression|underwear|briefs|shorts|trousers|jeans|pants|suit|jacket|coat|shirt|dress|hoodie|sweater|tank|cobalt-blue)\b/i;

function isSensitiveGen(g) {
  if (!g || g.framing === 'portrait') return false;
  if (g.coverage_mode === 'unobstructed_anatomy') return true;
  if (g.coverage_mode === 'minimal_neutral_cover' || g.coverage_mode === 'feathered_blue_pigment') return false;
  const p = `${g.compiled_prompt || ''} ${g.prompt || ''}`;
  return !_CLOTHED_PROMPT_RE.test(p);
}

function buildExploreRollGroups(proj) {
  if (!proj) return [];
  // Iterate oldest -> newest so every pair's grid slot is permanently anchored to its
  // first-created layer (e.g. Grey #1..#4) and NEVER jumps position when Bare arrives later!
  const raw = (proj.generations || []).filter(
    (g) => g.stage !== 'turnaround' && !state.hiddenGenIds.has(g.id)
  );
  const byKey = new Map();
  const order = [];

  for (const g of raw) {
    const sens = isSensitiveGen(g);
    let key = null;
    if (g.pair_id) {
      key = `pair:${g.pair_id}`;
    } else if (g.framing === 'full_body') {
      // Auto-pair legacy same-seed Grey + Bare rolls on the same stage/view
      const seedKey = `seed:${g.stage}:${g.view}:${g.seed}`;
      const existing = byKey.get(seedKey);
      if (existing && ((sens && existing.sfw && !existing.nsfw) || (!sens && existing.nsfw && !existing.sfw))) {
        key = seedKey;
      } else if (!existing) {
        key = seedKey;
      }
    }
    if (!key || (byKey.has(key) && ((sens && byKey.get(key).nsfw) || (!sens && byKey.get(key).sfw)))) {
      key = `single:${g.id}`;
    }

    if (!byKey.has(key)) {
      const grp = { key, sfw: null, nsfw: null, allIds: [], hasPair: false, active: g };
      byKey.set(key, grp);
      order.push(grp);
    }
    const grp = byKey.get(key);
    if (sens) {
      if (!grp.nsfw) grp.nsfw = g;
    } else {
      if (!grp.sfw) grp.sfw = g;
    }
    grp.allIds.push(g.id);
    grp.hasPair = Boolean(grp.sfw && grp.nsfw);
    grp.active = grp.hasPair ? (state.sfwMode ? grp.sfw : grp.nsfw) : (grp.sfw || grp.nsfw);
  }
  return order.reverse();
}

function findPairGroupForGen(genId) {
  if (!state.project || !genId) return null;
  return buildExploreRollGroups(state.project).find((grp) => grp.allIds.includes(genId)) || null;
}

async function generateOppositePair(genId) {
  if (!state.project) return;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/generations/${encodeURIComponent(genId)}/pair`, {
      method: 'POST',
    });
    const label = res.target_coverage === 'unobstructed_anatomy' ? 'bare anatomy' : 'grey studio wear';
    toast(`Queued matching ${label} layer (same seed)…`, 'ok');
    if (res.job) watchJob(res.job, { framing: 'full_body' });
    refreshJobsQueue({ quiet: true });
  } catch (err) {
    toast(err.message, 'err');
  }
}

function sfwBarsHtml(g) {
  if (!isSensitiveGen(g)) return '';
  const v = g.view || 'front';
  const viewCls = (v === 'back' || v === 'back_west' || v === 'back_east')
    ? 'view-rear'
    : (v === 'above' ? 'view-above' : (v === 'below' ? 'view-below' : ''));
  return `<div class="sfw-bars ${viewCls}" aria-hidden="true"><div class="sfw-bar sfw-bar-top"></div><div class="sfw-bar sfw-bar-pelvis"></div></div>`;
}

const STAGE_TO_SLUG = {
  overview: 'overview',
  explore: 'casting',
  confirm: 'casting',
  wardrobe: 'looks',
  sheets: 'sheets',
  turnaround: 'turnaround',
  sculpt: 'sculpt',
  handoff: 'overview',
};
const SLUG_TO_STAGE = {
  overview: 'overview',
  casting: 'explore',
  concept: 'explore',
  'high-res': 'explore',
  looks: 'wardrobe',
  sheets: 'sheets',
  turnaround: 'turnaround',
  sculpt: 'sculpt',
  export: 'overview',
};

function parseCurrentRoute() {
  const path = window.location.pathname.replace(/\/+$/, '') || '/';
  const params = new URLSearchParams(window.location.search);
  const m = path.match(/^\/characters\/([^/]+)(?:\/([^/]+))?$/);
  if (m) {
    const projectId = decodeURIComponent(m[1]);
    const stageSlug = m[2] ? decodeURIComponent(m[2]).toLowerCase() : null;
    return {
      view: 'studio',
      projectId,
      stage: stageSlug && SLUG_TO_STAGE[stageSlug] ? SLUG_TO_STAGE[stageSlug] : null,
      viewId: params.get('view') || null,
      takeId: params.get('take') || null,
      candidateId: params.get('candidate') || null,
    };
  }
  const legacyId = params.get('project');
  if (legacyId) {
    return { view: 'studio', projectId: legacyId, stage: null, viewId: params.get('view'), takeId: params.get('take'), candidateId: params.get('candidate') || null };
  }
  return { view: 'library', projectId: null, stage: null, viewId: null, takeId: null, candidateId: null };
}

function syncStudioUrl({ push = false } = {}) {
  try {
    let url = '/characters';
    if (state.view === 'studio' && state.project) {
      const slug = STAGE_TO_SLUG[state.stage] || 'casting';
      url = `/characters/${encodeURIComponent(state.project.id)}/${slug}`;
      const qs = new URLSearchParams();
      if (state.stage === 'turnaround' && state.activeTurnView && state.activeTurnView !== 'front') {
        qs.set('view', state.activeTurnView);
      }
      if (state.stage === 'explore' && state.activeCandidateId) {
        qs.set('candidate', state.activeCandidateId);
      }
      const qStr = qs.toString();
      if (qStr) url += `?${qStr}`;
    }
    const curFull = window.location.pathname + window.location.search;
    if (curFull === url) return;
    if (push) window.history.pushState({}, '', url);
    else window.history.replaceState({}, '', url);
  } catch (_) {}
}

// ---------- Bootstrap & Project Lifecycle ----------

function formatCompactTopbarVersionLabel(v, siblings = []) {
  const base = v.version_label || 'v1';
  const sameLabelCount = siblings.filter((x) => (x.version_label || 'v1') === base).length;
  let originTag = '';
  if (sameLabelCount > 1) {
    const idLower = String(v.id || '').toLowerCase();
    originTag = idLower.startsWith('cohort_') ? ' · cohort' : ' · studio';
  }
  return `${base}${originTag}`;
}

function formatDisambiguatedVersionLabel(v, siblings = []) {
  const base = v.version_label || 'v1';
  const sameLabelCount = siblings.filter((x) => (x.version_label || 'v1') === base).length;
  let originTag = '';
  if (sameLabelCount > 1) {
    const idLower = String(v.id || '').toLowerCase();
    if (idLower.startsWith('cohort_')) originTag = ' · cohort';
    else originTag = ` · ${v.id}`;
  }
  const rolls = Number(v.generation_count || 0);
  const turn = Number(v.turnaround_count || 0);
  const stats = [];
  if (turn > 0) stats.push(`${turn}/10`);
  stats.push(`${rolls}r`);
  return `${base}${originTag} (${stats.join(' · ')})`;
}

function pickPrimaryStudioVersion(versions = []) {
  if (!versions.length) return null;
  const scored = versions.map((v) => {
    const idLower = String(v.id || '').toLowerCase();
    const isStudio = !idLower.startsWith('cohort_') ? 1 : 0;
    const rolls = Number(v.generation_count || 0);
    const turn = Number(v.turnaround_count || 0);
    return { v, score: isStudio * 100000 + rolls * 10 + turn * 25 };
  });
  scored.sort((a, b) => b.score - a.score);
  return scored[0].v;
}

async function init() {
  initAccessibleTooltips();
  themeController = createThemeController({
    mountEl: $('#themePickerMount'),
    onThemeResolved: () => {
      sculptController?.syncLiveStateToIframe?.();
    },
  });
  initCollapsibleRail($('#studioRail'));
  initComposerSplitter($('#castingComposerDock'), $('#positiveInput'));
  applySfwMode();

  state.bootstrap = await api('/api/bootstrap');
  state.projects = state.bootstrap.projects || [];
  state.characters = state.bootstrap.characters || [];

  promptRecipeController = mountPromptRecipeBar({
    containerEl: $('#promptRecipeMount'),
    textareaEl: $('#positiveInput'),
    getProject: () => state.project,
    getFraming: () => state.framing,
    getDualWear: () => {
      const useSw = state.project?.default_studio_wear !== false;
      const dual = Boolean($('#dualGreyNudeToggle')?.checked);
      return dual ? 'Grey + Bare' : (useSw ? 'Studio Grey' : 'Bare');
    },
    getPoseLabel: () => {
      const pm = (state.bootstrap?.pose_presets || []).find((p) => p.id === state.project?.active_pose);
      return pm?.short_label || 'Forward-W';
    },
    onSyncPromptText: async (text, { isTraitRecipe = false } = {}) => {
      const ta = $('#positiveInput');
      if (ta) {
        ta.value = text;
        if (!ta.dataset.userResized) {
          ta.style.height = 'auto';
          ta.style.height = `${Math.min(180, Math.max(54, ta.scrollHeight))}px`;
        }
      }
      await patchProject({ positive_template: isTraitRecipe ? '' : text });
      renderHeaderAndRail();
    },
    onOpenVariablesTab: (dnaField = '') => {
      openCastingToolsDrawer('dna');
      if (dnaField) {
        setTimeout(() => {
          const inp = document.querySelector(`[data-dna="${dnaField}"]`);
          if (inp) {
            inp.scrollIntoView({ behavior: 'smooth', block: 'center' });
            inp.focus();
          }
        }, 60);
      }
    },
  });

  sheetsPage = createSheetsPage({
    mountEl: $('#sheetsMount'),
    getProject: () => state.project,
    isSfw: () => state.sfwMode,
    openCasting: () => switchStage('explore'),
    api,
    fileUrl,
    toast,
    confirmAction: confirmActionModal,
    openGpu: () => openProvidersDrawer('runpod'),
    onJob: () => refreshJobsQueue({ quiet: true }),
  });

  threadsStudio = createTweakThreadsStudio({
    mountEl: $('#tweakThreadsMount'),
    getProject: () => state.project,
    getRollGroups: () => buildExploreRollGroups(state.project),
    fileUrlFn: fileUrl,
    sfwBarsFn: sfwBarsHtml,
    onOpenWorkbench: (genId) => {
      const cand = findCandidateForGen(genId);
      if (cand) openCandidateWorkbench(cand.id, { genId });
      else openInspectModal(genId);
    },
    onRollNextStep: async ({
      threadId,
      seed,
      framing,
      posePreset,
      qualityTier,
      usePoseGuide,
      parentId,
      prompt,
    }) => {
      if (!state.project) return;
      const job = await runGeneration({
        stage: 'explore',
        framing: framing || 'full_body',
        views: ['front'],
        count: 1,
        quality_tier: qualityTier || state.quality || 'draft',
        seed,
        seed_locked: true,
        seed_mode: 'same',
        pose_preset: posePreset || undefined,
        parent_id: parentId,
        use_pose_guide: Boolean(usePoseGuide),
        include_studio_wear: Boolean($('#studioWearToggle')?.checked ?? true),
        dual_grey_and_nude: Boolean($('#dualGreyNudeToggle')?.checked),
        style_preset: parentId ? styleOf(getGen(parentId)) : undefined,
        custom_positive: prompt,
        custom_negative: $('#negativeInput')?.value || '',
      });
      if (job?.id && threadId) {
        state.pendingThreadByJobId.set(job.id, threadId);
      }
    },
  });

  wbComparator = createComparator($('#wbComparatorMount'), { defaultMode: 'blink' });
  wardrobeComparator = createComparator($('#wardrobeComparatorWrap'), { defaultMode: 'blink', compact: true });
  turnComparator = createComparator($('#turnComparatorMount'), { defaultMode: 'blink', compact: true });
  sculptController = createSculptStageController({
    mountEl: $('#sculptStageMount'),
    getProject: () => state.project,
    getSculptCharacters: () => state.bootstrap?.sculpt_characters || [],
    getResolvedTheme: () => themeController?.getResolved() || 'light',
    getSfwMode: () => state.sfwMode,
    getActiveView: () => state.activeTurnView || 'front',
    onExportPackage: () => {
      switchStage('overview');
      setTimeout(() => $('#exportSculptBtn')?.click(), 60);
    },
    onJumpTurnaround: () => switchStage('turnaround'),
  });

  populateStaticControls();
  bindEvents();

  const route = parseCurrentRoute();
  if (route.view === 'studio' && route.projectId && state.projects.some((p) => p.id === route.projectId)) {
    await loadProject(route.projectId, {
      stage: route.stage,
      viewId: route.viewId,
      takeId: route.takeId,
      candidateId: route.candidateId,
      pushUrl: false,
    });
  } else {
    showLibrary({ pushUrl: false });
  }

  // Handle browser Back / Forward navigation cleanly
  window.addEventListener('popstate', async () => {
    const r = parseCurrentRoute();
    if (r.view === 'library' || !r.projectId) {
      showLibrary({ pushUrl: false });
      return;
    }
    if (!state.project || state.project.id !== r.projectId) {
      await loadProject(r.projectId, { stage: r.stage, viewId: r.viewId, takeId: r.takeId, candidateId: r.candidateId, pushUrl: false });
    } else {
      if (r.stage) state.stage = r.stage;
      if (r.viewId) state.activeTurnView = r.viewId;
      if (r.takeId) state.selectedGenId = r.takeId;
      state.activeCandidateId = r.candidateId || null;
      showStudioView();
      renderAll();
    }
  });

  // Silently preload live RunPod overview, GPU catalog, and any in-flight backend jobs
  refreshRunpodOverview({ quiet: true });
  loadRunpodCatalog();
  resumeRunningJobs();
}

function showLibrary({ pushUrl = true } = {}) {
  state.view = 'library';
  $('#libraryView').hidden = false;
  $('#studioShell').hidden = true;
  $('#stageNav').hidden = true;
  $('#studioProjectBar').hidden = true;
  $('#studioHeaderDivider').hidden = true;
  syncStudioUrl({ push: pushUrl });
  renderTopModelPill();
  renderCharacterLibrary();
}

function showStudioView() {
  state.view = 'studio';
  $('#libraryView').hidden = true;
  $('#studioShell').hidden = false;
  $('#stageNav').hidden = false;
  $('#studioProjectBar').hidden = false;
  $('#studioHeaderDivider').hidden = false;
}

function formatShortDate(iso) {
  if (!iso) return '';
  try {
    const d = new Date(iso);
    const now = new Date();
    const diffDays = Math.floor((now - d) / 86400000);
    if (diffDays <= 0) return 'Updated today';
    if (diffDays === 1) return 'Updated yesterday';
    return `Updated ${d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}`;
  } catch (_) {
    return '';
  }
}

function renderCharacterLibrary() {
  const grid = $('#characterLibraryGrid');
  if (!grid) return;
  grid.innerHTML = '';

  const q = String(state.librarySearch || '').trim().toLowerCase();
  const filt = state.libraryFilter || 'all';
  const sculptChars = state.bootstrap?.sculpt_characters || [];

  const filteredChars = (state.characters || []).filter((ch) => {
    const versions = ch.versions || [];
    const hasSculpt = Boolean(matchBakedSculptCharacter({ id: ch.group || ch.name, character_name: ch.name }, sculptChars));
    const hasLocked = versions.some((v) => Boolean(v.hero_front_id || v.locked_candidate_id || v.turnaround_count > 0));
    const hasTurn10 = Number(ch.best_turnaround_count || 0) >= 10;
    if (filt === 'locked' && !hasLocked) return false;
    if (filt === 'turnaround' && !hasTurn10) return false;
    if (filt === 'sculpt' && !hasSculpt) return false;
    if (q) {
      const hay = [ch.name, ch.group, ...versions.map((v) => `${v.id} ${v.version_label}`)].join(' ').toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (!filteredChars.length && (q || filt !== 'all')) {
    const empty = document.createElement('div');
    empty.className = 'empty-inline';
    empty.style.gridColumn = '1 / -1';
    empty.innerHTML = `No characters match your filter. <button type="button" class="link-btn" id="resetLibFilterBtn">Show all characters</button>`;
    grid.appendChild(empty);
    empty.querySelector('#resetLibFilterBtn')?.addEventListener('click', () => {
      state.librarySearch = '';
      state.libraryFilter = 'all';
      if ($('#librarySearchInput')) $('#librarySearchInput').value = '';
      for (const b of $$('#libraryFilterSeg button')) b.classList.toggle('active', b.dataset.libFilter === 'all');
      renderCharacterLibrary();
    });
    return;
  }

  for (const ch of filteredChars) {
    const card = document.createElement('div');
    card.className = 'char-card';
    const versions = ch.versions || [];
    const primaryVer = pickPrimaryStudioVersion(versions) || versions[0];
    const hasSculpt = Boolean(matchBakedSculptCharacter({ id: primaryVer?.id || ch.name, character_name: ch.name }, sculptChars));
    const initials = (ch.name || '?').trim().slice(0, 2).toUpperCase();
    const coverProjId = primaryVer?.thumb_relpath ? primaryVer.id : ch.thumb_project_id;
    const coverRel = primaryVer?.thumb_relpath || ch.thumb_relpath;
    const coverSens = primaryVer?.thumb_relpath ? Boolean(primaryVer.thumb_sensitive) : Boolean(ch.thumb_sensitive);
    const coverHtml = (coverRel && coverProjId)
      ? `<img src="${fileUrl(coverProjId, coverRel)}" alt="${escapeHtml(ch.name)}" loading="lazy" class="${coverSens ? 'sfw-blur' : ''}">`
      : `<div class="char-card-placeholder">${escapeHtml(initials)}</div>`;

    const verLabelCount = `${ch.version_count} version${ch.version_count === 1 ? '' : 's'}`;
    const statsParts = [];
    if (hasSculpt) statsParts.push('3D Sculpt Baked');
    if (ch.best_turnaround_count > 0) statsParts.push(`${ch.best_turnaround_count}/10 turnaround`);
    statsParts.push(`${ch.total_generations} roll${ch.total_generations === 1 ? '' : 's'}`);
    const dateStr = formatShortDate(ch.updated_at);
    if (dateStr) statsParts.push(dateStr);

    card.innerHTML = `
      <div class="char-card-cover" tabindex="0" role="button" aria-label="Open ${escapeHtml(ch.name)}" data-open-id="${primaryVer?.id || ''}">
        ${coverHtml}
      </div>
      <div class="char-card-body">
        <div class="char-card-title-row" data-open-id="${primaryVer?.id || ''}">
          <strong>${escapeHtml(ch.name)}</strong>
          <div style="display:flex;gap:4px;align-items:center;">
            ${hasSculpt ? '<span class="mini-badge ok">3D</span>' : ''}
            <span class="mini-badge ${ch.version_count > 1 ? 'accent' : ''}">${verLabelCount}</span>
          </div>
        </div>
        <div class="char-card-stats">${escapeHtml(statsParts.join(' · '))}</div>
        <div class="char-version-section">
          <div class="char-version-chips"></div>
        </div>
      </div>
    `;

    card.querySelectorAll('[data-open-id]').forEach((el) => {
      el.addEventListener('click', () => {
        if (el.dataset.openId) loadProject(el.dataset.openId);
      });
    });

    const chipsWrap = card.querySelector('.char-version-chips');
    for (const v of versions) {
      const chip = document.createElement('button');
      chip.type = 'button';
      const isPrimary = primaryVer && v.id === primaryVer.id && versions.length > 1;
      chip.className = `char-version-chip ${isPrimary ? 'is-primary-ver' : ''}`;
      const disambig = formatDisambiguatedVersionLabel(v, versions);
      chip.innerHTML = `<span>${escapeHtml(disambig)}</span>`;
      chip.dataset.tip = `Open ${ch.name} — ${disambig} on Overview`;
      chip.addEventListener('click', (e) => {
        e.stopPropagation();
        loadProject(v.id);
      });
      chipsWrap.appendChild(chip);
    }

    if (primaryVer) {
      const addChip = document.createElement('button');
      addChip.type = 'button';
      addChip.className = 'char-version-chip add-chip';
      addChip.textContent = '+ Version';
      addChip.dataset.tip = `Create or branch a new version of ${ch.name}`;
      addChip.addEventListener('click', (e) => {
        e.stopPropagation();
        openNewVersionModal(primaryVer.id, ch.name, primaryVer.version_label || 'v1', ch.version_count);
      });
      chipsWrap.appendChild(addChip);
    }

    grid.appendChild(card);
  }

  // "+ New Character" card at the end of the grid
  const newCard = document.createElement('button');
  newCard.type = 'button';
  newCard.className = 'char-card-new';
  newCard.innerHTML = `
    <div class="char-card-new-plus">+</div>
    <strong>New Character</strong>
    <span class="muted-xs">Start blank or from a starter template</span>
  `;
  newCard.addEventListener('click', openNewCharModal);
  grid.appendChild(newCard);
}

function openNewCharModal() {
  $('#newCharName').value = '';
  $('#newCharVersionLabel').value = 'v1';
  openManagedOverlay($('#newCharModal'), { initialFocusSelector: '#newCharName' });
}

function openNewVersionModal(sourceId, charName, currentLabel, existingCount = 1) {
  state.newVersionSourceId = sourceId;
  $('#newVersionModalTitle').textContent = `New Version for ${charName}`;
  $('#newVersionLabelInput').value = `v${existingCount + 1}`;
  const branchRadio = document.querySelector('input[name="newVersionMode"][value="branch"]');
  if (branchRadio) branchRadio.checked = true;
  const branchLabel = branchRadio?.parentElement?.querySelector('strong');
  if (branchLabel) branchLabel.textContent = `Branch from ${currentLabel}`;
  openManagedOverlay($('#newVersionModal'), { initialFocusSelector: '#newVersionLabelInput' });
  requestAnimationFrame(() => $('#newVersionLabelInput')?.select());
}

function renderTopModelPill() {
  const activeProvId = state.project?.active_provider || state.bootstrap?.providers?.[0]?.id;
  const prov = getProviderMeta(activeProvId) || state.bootstrap?.providers?.[0];
  if (!prov) return;
  const shortProv = {
    nano_banana: 'Nano Banana 3',
    minimax_h3: 'MiniMax H3',
    openai_imagegen: 'OpenAI ImageGen',
    custom_http: 'Custom HTTP',
    mock_studio: 'Studio Simulator',
  }[prov.id] || prov.name;
  $('#providerPillLabel').textContent = shortProv;
  const dot = $('#providerStatusDot');
  dot.className = `status-dot ${prov.status?.ready ? 'ready' : 'warn'}`;
}

function populateStaticControls() {
  const presetSel = $('#newCharPreset');
  presetSel.innerHTML = '';
  for (const p of Object.values(state.bootstrap.starter_presets)) {
    const opt = document.createElement('option');
    opt.value = p.id;
    opt.textContent = p.label;
    presetSel.appendChild(opt);
  }

  for (const selId of ['#poseSelect', '#turnPoseSelect']) {
    const sel = $(selId);
    sel.innerHTML = '';
    for (const pose of state.bootstrap.pose_presets) {
      const opt = document.createElement('option');
      opt.value = pose.id;
      opt.textContent = pose.short_label || pose.label;
      sel.appendChild(opt);
    }
  }

  const varSel = $('#insertVarSelect');
  varSel.innerHTML = '<option value="">+ Insert variable…</option>';
  for (const tk of state.bootstrap.prompt_tokens) {
    const opt = document.createElement('option');
    opt.value = tk.token;
    opt.textContent = `${tk.token} — ${tk.label}`;
    varSel.appendChild(opt);
  }

  const swWrap = $('#hairColorSwatches');
  swWrap.innerHTML = '';
  for (const sw of HAIR_COLOR_SWATCHES) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'color-swatch';
    b.style.background = sw.hex;
    b.title = sw.label;
    b.addEventListener('click', () => {
      $('#lookHairColor').value = sw.value;
      toast(`Hair color set to ${sw.label}`);
    });
    swWrap.appendChild(b);
  }
}

async function refreshProjectsList() {
  const [projData, charData] = await Promise.all([api('/api/projects'), api('/api/characters')]);
  state.projects = projData.projects || [];
  state.characters = charData.characters || [];
  if (state.view === 'library') {
    renderCharacterLibrary();
  }
  const sel = $('#versionSelect');
  if (!sel || !state.project) return;
  const groupId = state.project.character_group || state.project.id;
  const charName = state.project.character_name || state.project.title;
  $('#activeCharName').textContent = charName;
  const siblings = state.projects.filter((p) => (p.character_group || p.id) === groupId);
  sel.innerHTML = '';
  for (const p of siblings) {
    const opt = document.createElement('option');
    opt.value = p.id;
    opt.textContent = formatCompactTopbarVersionLabel(p, siblings);
    opt.dataset.fullLabel = formatDisambiguatedVersionLabel(p, siblings);
    if (p.id === state.project.id) {
      opt.selected = true;
      sel.dataset.tip = `Active version: ${formatDisambiguatedVersionLabel(p, siblings)}`;
    }
    sel.appendChild(opt);
  }
}

async function reloadProjectInPlace() {
  if (!state.project) return;
  await loadProject(state.project.id, {
    stage: state.stage,
    viewId: state.activeTurnView,
    takeId: state.selectedGenId,
    candidateId: state.activeCandidateId,
    pushUrl: false,
  });
}

async function loadProject(charId, { stage = null, viewId = null, takeId = null, candidateId = null, pushUrl = true } = {}) {
  state.project = await api(`/api/projects/${encodeURIComponent(charId)}`);
  sculptController?.resetOverride?.();
  showStudioView();
  await refreshProjectsList();
  state.selectedGenId = (takeId && state.project.generations.some((g) => g.id === takeId) ? takeId : null)
    || state.project.hero_front_id
    || state.project.generations.slice().reverse().find((g) => g.stage === 'confirm')?.id
    || state.project.generations.slice().reverse().find((g) => g.starred)?.id
    || state.project.generations.slice().reverse()[0]?.id
    || null;
  state.activeCandidateId = (candidateId && (state.project.candidates || []).some((c) => c.id === candidateId))
    ? candidateId
    : null;
  if (viewId) state.activeTurnView = viewId;
  // Predictable landing rule: clicking any existing character always lands on Overview Hub;
  // only a brand-new blank character (0 generations & 0 turnaround views) jumps straight to Casting.
  if (stage) {
    state.stage = stage;
  } else {
    const hasAnyWork = (state.project.generations || []).length > 0
      || Object.keys(state.project.turnaround_slots || {}).length > 0
      || Boolean(state.project.locked_candidate_id || state.project.hero_front_id);
    state.stage = hasAnyWork ? 'overview' : 'explore';
  }
  syncStudioUrl({ push: pushUrl });
  renderAll();
  resumeRunningJobs();
}

async function patchProject(patch, { silent = true } = {}) {
  if (!state.project) return;
  state.project = await api(`/api/projects/${encodeURIComponent(state.project.id)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  });
  if (!silent) toast('Saved', 'ok');
  renderHeaderAndRail();
}

function scheduleProjectSave(patchBuilder) {
  $('#dnaSaveState').textContent = 'Saving…';
  state.pendingSaveBuilder = patchBuilder;
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(() => {
    flushProjectSave();
  }, 420);
}

async function flushProjectSave() {
  const builder = state.pendingSaveBuilder;
  if (!builder) return;
  clearTimeout(state.saveTimer);
  state.saveTimer = null;
  state.pendingSaveBuilder = null;
  try {
    await patchProject(builder());
    $('#dnaSaveState').textContent = 'Saved';
    if ($('#compiledDetails').open) refreshCompiledPrompt();
  } catch (err) {
    toast(err.message, 'err');
  }
}

function insertToken(token) {
  const ta = $('#positiveInput');
  const start = ta.selectionStart ?? ta.value.length;
  const end = ta.selectionEnd ?? ta.value.length;
  ta.value = ta.value.slice(0, start) + token + ta.value.slice(end);
  ta.focus();
  ta.selectionStart = ta.selectionEnd = start + token.length;
  scheduleProjectSave(() => ({ positive_template: ta.value }));
}

// ---------- Unified Model Switcher Popover ----------

function toggleModelPopover(forceOpen = null) {
  const pop = $('#modelPopover');
  const btn = $('#modelSwitcherBtn');
  const nextOpen = forceOpen !== null ? forceOpen : pop.hidden;
  if (nextOpen) {
    renderModelPopover();
    pop.hidden = false;
    btn.setAttribute('aria-expanded', 'true');
  } else {
    pop.hidden = true;
    btn.setAttribute('aria-expanded', 'false');
  }
}

const MODEL_SHORT_DESC = {
  nano_banana: 'Google Cloud API · 1K–4K · Normal/Depth maps',
  minimax_h3: 'RunPod GPU · 16–48 MP → ½ Lanczos · Seed lock',
  openai_imagegen: 'OpenAI API (gpt-image-1)',
  custom_http: 'Flux, Qwen-Image, fal, or RunPod Serverless',
  mock_studio: 'Local MakeHuman preview · zero API cost',
};

function renderModelPopover() {
  const list = $('#modelPopoverList');
  list.innerHTML = '';
  const activeId = state.project?.active_provider;
  const all = state.bootstrap?.providers || [];

  const mainModels = all.filter((p) => p.id !== 'mock_studio' && (p.status?.configured || p.id === 'minimax_h3'));
  const unconfigured = all.filter((p) => p.id !== 'mock_studio' && !p.status?.configured && p.id !== 'minimax_h3');
  const simulator = all.filter((p) => p.id === 'mock_studio');

  const appendGroup = (label, items, muted = false) => {
    if (!items.length) return;
    const hdr = document.createElement('div');
    hdr.className = 'popover-group-label';
    hdr.textContent = label;
    list.appendChild(hdr);

    for (const p of items) {
      const isSel = p.id === activeId;
      const isH3 = p.id === 'minimax_h3';
      const isReady = Boolean(p.status?.ready);

      let badgeText = 'Ready';
      let badgeCls = 'ok';
      let dotCls = 'ready';
      if (p.id === 'mock_studio') {
        badgeText = 'Offline';
        badgeCls = '';
        dotCls = 'ready';
      } else if (isH3) {
        if (isReady) {
          badgeText = 'GPU Live';
          badgeCls = 'ok';
          dotCls = 'ready';
        } else if (state.runpodOverview?.running_count > 0) {
          badgeText = 'Pod Running';
          badgeCls = 'warn';
          dotCls = 'warn';
        } else {
          badgeText = 'GPU Off';
          badgeCls = 'warn';
          dotCls = 'warn';
        }
      } else if (!isReady) {
        badgeText = p.id === 'custom_http' ? 'Set URL' : 'Add Key';
        badgeCls = '';
        dotCls = '';
      }

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `model-option ${isSel ? 'active' : ''} ${muted ? 'is-muted' : ''}`;
      btn.innerHTML = `
        <div class="model-option-top">
          <span class="model-option-name">
            <span class="status-dot ${dotCls}"></span>
            <span>${p.name}</span>
            ${isSel ? '<span class="model-option-check">✓</span>' : ''}
          </span>
          <span class="mini-badge ${badgeCls}">${badgeText}</span>
        </div>
        <div class="model-option-sub">${MODEL_SHORT_DESC[p.id] || p.tagline}</div>
      `;
      btn.addEventListener('click', async () => {
        await patchProject({ active_provider: p.id });
        toggleModelPopover(false);
        toast(`Selected ${p.name}`, 'ok');
        renderAll();
      });
      list.appendChild(btn);
    }
  };

  appendGroup('Image Models', mainModels, false);
  appendGroup('Needs Configuration', unconfigured, true);
  appendGroup('Dry-Run / Testing', simulator, true);
}

function formatPresetLabel(tierKey, qInfo, framing) {
  const tierName = { sketch: 'Fast Sketch', draft: 'Draft', sheets: 'For the Sheets', confirm: 'Confirm', master: 'Master' }[tierKey] || tierKey;
  const dims = qInfo?.[framing];
  if (Array.isArray(dims) && dims.length === 2) {
    const factor = Number(qInfo?.downscale_factor || 1);
    if (factor > 0 && factor < 0.999) {
      const natMp = ((dims[0] * dims[1]) / 1e6).toFixed(1);
      const outW = Math.round(dims[0] * factor);
      const outH = Math.round(dims[1] * factor);
      return `${tierName} (${natMp}MP → ${outW}×${outH})`;
    }
    return `${tierName} (${dims[0]}×${dims[1]})`;
  }
  if (typeof dims === 'string' && qInfo?.image_size) {
    return `${tierName} (${qInfo.image_size} · ${dims})`;
  }
  if (typeof dims === 'string') {
    return `${tierName} (${dims})`;
  }
  return qInfo?.label || tierName;
}

function setGenerationButtonsReady(prov) {
  const ready = Boolean(prov?.status?.ready);
  const reason = ready ? '' : (prov?.status?.detail || `${prov?.name || 'Model'} is not ready yet`);
  const genBtnIds = [
    '#confirm2kBtn', '#confirm4kBtn',
    '#rollLookBtn', '#rollLook2Btn',
  ];
  for (const id of genBtnIds) {
    const el = $(id);
    if (!el) continue;
    el.disabled = !ready;
    if (!ready) el.title = reason;
    else el.removeAttribute('title');
  }
  // Keep Casting & Turnaround render buttons clickable when GPU/model needs setup so clicking
  // opens the GPU/Provider drawer cleanly instead of silently doing nothing.
  for (const id of ['#roll4Btn', '#roll2Btn', '#roll1Btn', '#emptyRoll4Btn', '#emptyRoll1Btn', '#runWave1Btn', '#runWave2Btn', '#runAll10Btn', '#rerollAngleBtn']) {
    const el = $(id);
    if (!el) continue;
    el.disabled = false;
    el.classList.toggle('is-needs-setup', !ready);
    if (!ready) el.title = `${reason} — click to open setup`;
    else el.removeAttribute('title');
  }
}

function renderContextualReadiness(prov) {
  const boxes = [$('#composerReadinessBox'), $('#wardrobeReadinessBox'), $('#turnReadinessBox')];
  if (!prov) {
    boxes.forEach((b) => { if (b) b.hidden = true; });
    return;
  }

  let html = '';
  let isLive = false;

  if (prov.id === 'minimax_h3') {
    const ov = state.runpodOverview;
    const runningPod = (ov?.pods || []).find((p) => p.status === 'RUNNING');
    const stoppedPod = (ov?.pods || []).find((p) => p.actions?.includes('start'));
    const boot = ov?.bootstrap;

    if (prov.status?.ready && runningPod) {
      isLive = true;
      const telem = ov?.gpu_telemetry;
      const vramTxt = telem?.reachable ? ` · VRAM ${Math.round(telem.vram_pct)}%` : '';
      const vramWarn = telem?.vram_pressure === 'critical';
      html = `
        <div class="row-between">
          <strong>● ${runningPod.gpu} Ready · $${runningPod.total_per_hr.toFixed(2)}/hr${vramTxt}</strong>
          <button type="button" class="link-btn" data-open-runpod>Stop / Manage</button>
        </div>
        ${vramWarn ? '<div class="readiness-inline-actions"><button type="button" class="btn btn-sm" data-quick-free-vram>🧹 Reset Tight VRAM</button></div>' : ''}
      `;
    } else if (boot?.active) {
      html = `
        <div><strong>Preparing MiniMax H3…</strong> ${boot.message || 'Starting model on GPU…'}</div>
        <div class="readiness-inline-actions">
          <button type="button" class="btn btn-sm" data-open-runpod>View Progress</button>
        </div>
      `;
    } else if (runningPod) {
      html = `
        <div><strong>${runningPod.gpu} is running</strong> ($${runningPod.total_per_hr.toFixed(2)}/hr) — connect MiniMax H3 to generate.</div>
        <div class="readiness-inline-actions">
          <button type="button" class="btn btn-sm btn-primary" data-quick-connect="${runningPod.id}">⚡ Connect MiniMax H3</button>
          <button type="button" class="btn btn-sm" data-open-runpod>Stop / Manage</button>
        </div>
      `;
    } else if (stoppedPod) {
      html = `
        <div><strong>MiniMax H3 GPU is off.</strong> Ready to start ${stoppedPod.gpu} ($${stoppedPod.cost_per_hr.toFixed(2)}/hr · 60m auto-stop).</div>
        <div class="readiness-inline-actions">
          <button type="button" class="btn btn-sm btn-primary" data-quick-start="${stoppedPod.id}">▶ Start GPU (60m)</button>
          <button type="button" class="btn btn-sm" data-open-runpod>Options</button>
        </div>
      `;
    } else {
      html = `
        <div><strong>MiniMax H3 needs a cloud GPU</strong> ($0.59/hr · auto-stops in 60m).</div>
        <div class="readiness-inline-actions">
          <button type="button" class="btn btn-sm btn-primary" data-open-runpod>Start Cloud GPU…</button>
        </div>
      `;
    }
  } else if (!prov.status?.ready && prov.id !== 'mock_studio') {
    html = `
      <div><strong>${prov.name} isn't ready yet:</strong> ${prov.status?.detail || 'Configuration required.'}</div>
      <div class="readiness-inline-actions">
        <button type="button" class="btn btn-sm btn-accent" data-open-providers>Configure Model…</button>
      </div>
    `;
  }

  for (const box of boxes) {
    if (!box) continue;
    if (!html) {
      box.hidden = true;
      continue;
    }
    box.hidden = false;
    box.classList.toggle('is-live', isLive);
    box.innerHTML = html;

    box.querySelector('[data-open-runpod]')?.addEventListener('click', () => openProvidersDrawer('runpod'));
    box.querySelector('[data-open-providers]')?.addEventListener('click', () => openProvidersDrawer('providers'));
    const qStart = box.querySelector('[data-quick-start]');
    if (qStart) {
      qStart.addEventListener('click', async () => {
        qStart.disabled = true;
        qStart.textContent = 'Starting GPU…';
        await startH3GpuOneClick({ openDrawer: true });
      });
    }
    const qConnect = box.querySelector('[data-quick-connect]');
    if (qConnect) {
      qConnect.addEventListener('click', async () => {
        qConnect.disabled = true;
        qConnect.textContent = 'Connecting…';
        await smartConnectPod(qConnect.dataset.quickConnect, { openDrawerOnSetup: true });
      });
    }
    const qFree = box.querySelector('[data-quick-free-vram]');
    if (qFree) {
      qFree.addEventListener('click', async () => {
        qFree.disabled = true;
        qFree.textContent = 'Clearing VRAM…';
        await resetGpuVram({ interrupt: false });
      });
    }
  }
}

async function startH3GpuOneClick({ openDrawer = false, leaseMinutes = 60, tier = 'fast_80gb' } = {}) {
  state.lastGpuError = null;
  try {
    if (openDrawer) openProvidersDrawer('runpod');
    const hero = $('#rpSimpleStatusCard');
    const tierDesc = tier === 'fast_80gb' ? '80 GB GPU (A100 · no model swaps)' : '48 GB GPU (from $0.59/hr)';
    if (hero) {
      hero.className = 'gpu-hero-card is-busy';
      hero.innerHTML = `
        <div class="gpu-hero-top">
          <div class="gpu-hero-title"><span class="spinner"></span><span>Starting MiniMax H3 GPU…</span></div>
        </div>
        <div class="muted-xs">Finding an available ${tierDesc} and setting up MiniMax H3 (auto-stops after ${leaseMinutes}m)…</div>
      `;
    }
    const res = await api('/api/runpod/start-h3', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ lease_minutes: leaseMinutes, tier }),
    });
    if (res.note) toast(res.note, 'info');
    if (res.ready) {
      if (state.project) await patchProject({ active_provider: 'minimax_h3' });
      toast('MiniMax H3 is connected and ready!', 'ok');
    } else {
      const gpuLabel = res.pod?.gpu || 'cloud GPU';
      toast(
        res.action === 'launched'
          ? `Launched ${gpuLabel} — preparing MiniMax H3 (~2–4 min)…`
          : `Resuming ${gpuLabel} — preparing MiniMax H3…`,
        'ok'
      );
    }
    await refreshRunpodOverview({ quiet: true });
    await refreshDiagnostics();
  } catch (err) {
    state.lastGpuError = err.message;
    toast(err.message, 'err');
    await refreshRunpodOverview({ quiet: true });
    await refreshDiagnostics();
  }
}

async function resetGpuVram({ interrupt = false } = {}) {
  try {
    const res = await api('/api/runpod/free-vram', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ interrupt }),
    });
    const freeGb = res.telemetry?.vram_free_gb;
    toast(freeGb != null ? `GPU VRAM cleared (${freeGb} GB free)` : 'GPU VRAM cleared', 'ok');
    await refreshRunpodOverview({ quiet: true });
    await refreshDiagnostics();
  } catch (err) {
    toast(`VRAM reset failed: ${err.message}`, 'err');
  }
}

async function smartConnectPod(podId, { openDrawerOnSetup = false } = {}) {
  try {
    const res = await api(`/api/runpod/pods/${encodeURIComponent(podId)}/connect`, { method: 'POST' });
    if (res.ready) {
      if (state.project) await patchProject({ active_provider: 'minimax_h3' });
      toast('MiniMax H3 is connected and ready!', 'ok');
      await refreshRunpodOverview();
      await renderProvidersTab();
    } else {
      toast('Preparing MiniMax H3 on your GPU…', 'ok');
      if (openDrawerOnSetup) openProvidersDrawer('runpod');
      await refreshRunpodOverview();
    }
  } catch (err) {
    toast(err.message, 'err');
  }
}

// ---------- Rendering ----------

function renderAll() {
  updateStageLayout();
  renderHeaderAndRail();
  renderReferences();
  renderOverview();
  renderExplore();
  renderWorkbench();
  renderConfirm();
  renderWardrobe();
  renderTurnaround();
  renderHandoff();
  if (state.stage === 'sculpt') sculptController?.render?.();
  if (state.stage === 'sheets') sheetsPage?.show();
  promptRecipeController?.refresh?.();
  if ($('#compiledDetails')?.open) refreshCompiledPrompt();
  if ($('#turnCompiledDetails')?.open) refreshTurnCompiledPrompt();
}

function updateStageLayout() {
  const stage = state.stage;
  for (const btn of $$('#stageNav .stage-btn')) {
    btn.classList.toggle('active', btn.dataset.stage === stage);
  }

  // Context-aware left studio rail: hidden on Overview, Casting & 3D Sculpt
  const rail = $('#studioRail');
  rail.hidden = !(stage === 'wardrobe' || stage === 'turnaround');
  $('#railModeComposer').hidden = true;
  $('#railModeWardrobe').hidden = stage !== 'wardrobe';
  $('#railModeTurnaround').hidden = stage !== 'turnaround';

  $('#footerExploreBtns').hidden = false;
  $('#footerConfirmBtns').hidden = true;

  // Main stage canvases
  const ovEl = $('#viewOverview');
  if (ovEl) ovEl.hidden = stage !== 'overview';
  const exploreEl = $('#viewExplore');
  exploreEl.hidden = stage !== 'explore';
  $('#viewConfirm').hidden = stage !== 'confirm';
  $('#viewWardrobe').hidden = stage !== 'wardrobe';
  $('#viewTurnaround').hidden = stage !== 'turnaround';
  $('#viewSheets').hidden = stage !== 'sheets';
  if (stage !== 'sheets') sheetsPage?.hide();
  const sculptEl = $('#viewSculpt');
  if (sculptEl) sculptEl.hidden = stage !== 'sculpt';
  $('#viewHandoff').hidden = true;

  // Side-by-side Docked Candidate Workbench alongside Casting Grid!
  const gridView = $('#castingGridView');
  const wbView = $('#candidateWorkbench');
  if (gridView && wbView) {
    const showWb = stage === 'explore' && Boolean(state.activeCandidateId);
    exploreEl.classList.toggle('wb-open', showWb);
    exploreEl.classList.toggle('wb-maximized', showWb && state.wbMaximized);
    gridView.hidden = false;
    wbView.hidden = !showWb;
    const expBtn = $('#wbToggleExpandBtn');
    if (expBtn) expBtn.textContent = state.wbMaximized ? '◫ Split' : '⤢ Expand';
  }
}

function renderHeaderAndRail() {
  const proj = state.project;
  if (!proj) return;

  // Stepper indicators
  $('#pipHero').hidden = !(proj.locked_candidate_id || proj.hero_front_id);
  const totalCastingCards = buildExploreRollGroups(proj).length;
  const pipC = $('#pipCandidates');
  if (pipC) pipC.textContent = totalCastingCards ? `${totalCastingCards}` : '';
  $('#pipLooks').textContent = proj.looks.length ? `${proj.looks.length}` : '';
  const turnCount = Object.keys(proj.turnaround_slots || {}).length;
  $('#pipTurn').textContent = `${turnCount}/10`;
  const pipSculpt = $('#pipSculpt');
  if (pipSculpt) {
    pipSculpt.hidden = !matchBakedSculptCharacter(proj, state.bootstrap?.sculpt_characters || []);
  }
  promptRecipeController?.refresh?.();
  $('#refCountBadge').textContent = String(proj.references.filter((r) => r.enabled).length);

  // Unified Top-Right Engine Pill
  const prov = getProviderMeta(proj.active_provider) || state.bootstrap.providers[0];
  if (prov) {
    const shortProv = {
      nano_banana: 'Nano Banana 3',
      minimax_h3: 'MiniMax H3',
      openai_imagegen: 'OpenAI ImageGen',
      custom_http: 'Custom HTTP',
      mock_studio: 'Studio Simulator',
    }[prov.id] || prov.name;

    $('#providerPillLabel').textContent = shortProv;
    const dot = $('#providerStatusDot');
    dot.className = `status-dot ${prov.status?.ready ? 'ready' : 'warn'}`;

    renderContextualReadiness(prov);
    setGenerationButtonsReady(prov);

    // Negative prompt badge
    $('#negModeBadge').textContent = prov.supports_negative_prompt ? 'Native' : 'Woven';
    $('#negModeBadge').className = `mini-badge ${prov.supports_negative_prompt ? 'ok' : ''}`;

    // Dynamic framing-aware Quality dropdowns (Explore uses state.framing, Turnaround is always full_body)
    const populateQualitySel = (sel, framingForLabels) => {
      const prevQ = state.quality;
      sel.innerHTML = '';
      for (const [key, qInfo] of Object.entries(prov.quality_presets || {})) {
        const opt = document.createElement('option');
        opt.value = key;
        opt.textContent = formatPresetLabel(key, qInfo, framingForLabels);
        sel.appendChild(opt);
      }
      sel.value = prevQ in (prov.quality_presets || {}) ? prevQ : 'draft';
    };
    populateQualitySel($('#qualitySelect'), state.framing);
    populateQualitySel($('#turnQualitySelect'), 'full_body');

    // Dynamic Stage 2 Confirm & Master button labels (compact so both fit cleanly in the rail)
    const confPreset = prov.quality_presets?.confirm;
    const mastPreset = prov.quality_presets?.master;
    const confFull = formatPresetLabel('confirm', confPreset, state.framing);
    const mastFull = formatPresetLabel('master', mastPreset, state.framing);
    const compactTier = (name, qInfo) => {
      const dims = qInfo?.[state.framing];
      if (Array.isArray(dims) && dims.length === 2) {
        const f = Number(qInfo?.downscale_factor || 1);
        const w = Math.round(dims[0] * (f > 0 && f < 0.999 ? f : 1));
        const h = Math.round(dims[1] * (f > 0 && f < 0.999 ? f : 1));
        return `${name} (${w}×${h})`;
      }
      if (qInfo?.image_size) return `${name} (${qInfo.image_size})`;
      return name;
    };
    $('#confirm2kBtn').textContent = compactTier('Confirm', confPreset);
    $('#confirm2kBtn').title = `Render ${confFull}`;
    $('#confirm4kBtn').textContent = compactTier('Master', mastPreset);
    $('#confirm4kBtn').title = `Render ${mastFull}`;

    // Hide full-body Pose & Studio Grey Wear controls when Portrait framing is selected
    $('#poseDetails').hidden = state.framing === 'portrait';
    const swWrap = $('#studioWearControls');
    if (swWrap) {
      swWrap.hidden = state.framing === 'portrait';
      const isMale = (proj.dna?.frame || 'female').toLowerCase() === 'male';
      if ($('#studioWearLabel')) $('#studioWearLabel').textContent = isMale ? '+ SFW Grey (1-pc)' : '+ SFW Grey';
      if ($('#studioWearToggle')) $('#studioWearToggle').checked = false;
      const dualPref = localStorage.getItem('thrum_dual_grey_nude');
      if ($('#dualGreyNudeToggle')) $('#dualGreyNudeToggle').checked = dualPref === null ? true : dualPref === '1';
    }

    // Stage 4 model compatibility notes for Bare Anatomy (cobalt pigment is strictly an automatic fallback on restricted hosts)
    const isRestrictedHost = prov.id === 'nano_banana' || prov.id === 'openai_imagegen';
    const compatEl = $('#coverageCompatHint');
    if (compatEl) {
      const showFallbackNote = (proj.active_coverage === 'unobstructed_anatomy' || proj.active_coverage === 'feathered_blue_pigment') && isRestrictedHost;
      compatEl.hidden = !showFallbackNote;
      if (showFallbackNote) {
        compatEl.textContent = `${shortProv} restricts nudity — automatically using a zero-thickness cobalt pigment stand-in. Switch to MiniMax H3 for bare anatomy.`;
      }
    }
    const viewsDoneCount = Object.keys(proj.turnaround_slots || {}).length;
    $('#runMapsBtn').textContent = viewsDoneCount
      ? `▶ Predict Normal & Depth (${viewsDoneCount})`
      : '▶ Predict Normal & Depth Maps';

    const qLabel = formatPresetLabel(state.quality, prov.quality_presets?.[state.quality], state.framing);
    const turnQLabel = formatPresetLabel(state.quality, prov.quality_presets?.[state.quality], 'full_body');
    const seedHtml = proj.seed_locked
      ? `<button type="button" class="seed-locked-inline-pill" data-quick-unlock-seed title="Seed is locked (every roll repeats this seed). Click to switch back to random seeds.">🔒 ${proj.seed} · Unlock</button>`
      : '🎲 Rand';
    $('#footerEngineSummary').innerHTML = state.stage === 'confirm'
      ? `${escapeHtml(shortProv)} · ${state.framing === 'portrait' ? 'Portrait' : 'Full Body'} · ${seedHtml}`
      : `${escapeHtml(shortProv)} · ${escapeHtml(qLabel)} · ${seedHtml}`;
    $('#footerEngineSummary').querySelector('[data-quick-unlock-seed]')?.addEventListener('click', async () => {
      await patchProject({ seed_locked: false });
      toast('Seed unlocked — next rolls will use fresh random seeds', 'ok');
    });
    const seedLabel = proj.seed_locked ? `🔒 ${proj.seed}` : '🎲 Rand';
    $('#wardrobeEngineSummary').textContent = `${shortProv} · ${seedLabel}`;
    $('#turnEngineSummary').textContent = `${shortProv} · ${turnQLabel} · ${seedLabel}`;

    const activeTurnJobs = state.activeJobs.filter((j) => j.character_id === proj.id && j.stage === 'turnaround');
    const all10Btn = $('#runAll10Btn');
    if (all10Btn) {
      if (activeTurnJobs.length > 0) {
        const j0 = activeTurnJobs[0];
        all10Btn.textContent = `⏳ Rendering ${Math.min((j0.completed || 0) + 1, j0.total || 1)}/${j0.total || 10} (${j0.current_view || 'working'})…`;
      } else if (!prov.status?.ready) {
        all10Btn.textContent = prov.id === 'minimax_h3'
          ? '⚡ Start MiniMax H3 GPU to Render'
          : `⚙ Configure ${shortProv} to Render`;
      } else {
        all10Btn.textContent = `▶ Render All 10 Views · ${state.quality.toUpperCase()}`;
      }
    }
  }

  // One unified prompt box: show assembled variables right inside #positiveInput when no custom prompt is set,
  // plus a single slim "+ Harness: ... ▾" disclosure line below it.
  const dna = proj.dna || {};
  const varKeys = ['age', 'gender_presentation', 'ancestry_complexion', 'build', 'face_structure', 'eyes', 'nose_lips', 'distinctive_marks'];
  const filledVars = varKeys.filter((k) => String(dna[k] || '').trim().length > 0);
  $('#varsCountBadge').textContent = String(filledVars.length);
  const recipePrefs = loadRecipePrefs(proj.id);
  const hasCustomPrompt = Boolean((proj.positive_template || '').trim().length > 0);
  const isPromptOverridingVars = hasCustomPrompt && recipePrefs.mode === 'override' && filledVars.length > 0;
  const clearPromptBtn = $('#clearPromptForVarsBtn');
  const jumpDnaBtn = $('#jumpToDnaBtn');
  const varsLabel = $('#activeVarsLabel');
  if (filledVars.length > 0) {
    if (varsLabel) {
      varsLabel.textContent = isPromptOverridingVars ? 'Custom prompt' : 'Synced from Variables';
    }
    if (clearPromptBtn) clearPromptBtn.hidden = !isPromptOverridingVars;
    if (jumpDnaBtn) jumpDnaBtn.hidden = false;
  } else {
    if (varsLabel) varsLabel.textContent = '';
    if (clearPromptBtn) clearPromptBtn.hidden = true;
    if (jumpDnaBtn) jumpDnaBtn.hidden = true;
  }
  const hSummary = $('#harnessSummaryText');
  if (hSummary) {
    const poseMeta2 = (state.bootstrap?.pose_presets || []).find((p) => p.id === proj.active_pose);
    const parts = [];
    if (state.framing === 'full_body') {
      parts.push(poseMeta2?.short_label || 'Forward-W');
      const useSw = proj.default_studio_wear !== false;
      const dual = Boolean($('#dualGreyNudeToggle')?.checked);
      parts.push(dual ? 'Grey + Bare' : (useSw ? 'Grey' : 'Bare'));
    } else {
      parts.push('Portrait');
    }
    parts.push(lightLabel(proj.style_preset, '85mm f/8'));
    hSummary.textContent = `+ Harness: ${parts.join(' · ')}`;
  }
  const sheetsHint = $('#sheetsHint');
  if (sheetsHint) {
    sheetsHint.textContent = proj.style_preset !== SHEETS
      ? 'This look has a lamp at one side. The character sheets want “For the Sheets”.'
      : (state.quality === SHEETS ? 'Choose and lock one of these rolls. They are large enough for the character sheets.' : 'Find the words at Draft size, then roll at the size “For the Sheets” and lock one of those.');
  }
  const dnaOverrideBanner = $('#dnaOverrideBanner');
  if (dnaOverrideBanner) dnaOverrideBanner.hidden = !isPromptOverridingVars;
  if (!$('#livePromptPeek')?.hidden) {
    refreshLivePromptPeek();
  }

  // Stage-specific Identity/Source Anchor Cards
  const heroGen = getGen(proj.hero_front_id);
  const selGen = getGen(state.selectedGenId);
  const confirmCard = $('#confirmAnchorCard');
  if (confirmCard) {
    confirmCard.hidden = state.stage !== 'confirm';
    if (selGen) {
      $('#confirmAnchorImg').src = fileUrl(proj.id, selGen.image_relpath);
      $('#confirmAnchorImg').hidden = false;
      $('#confirmAnchorTitle').textContent = `Seed ${selGen.seed} · ${selGen.width}×${selGen.height}`;
      $('#confirmAnchorSub').textContent = `${selGen.stage} take · locked seed for High-Res`;
    } else {
      $('#confirmAnchorImg').hidden = true;
      $('#confirmAnchorTitle').textContent = 'Fresh High-Res Take';
      $('#confirmAnchorSub').textContent = 'Or select a roll from Concept first';
    }
  }

  const updateIdentityAnchor = (cardEl, imgEl, titleEl, subEl) => {
    if (!cardEl) return;
    if (heroGen) {
      cardEl.classList.add('is-locked');
      imgEl.src = fileUrl(proj.id, heroGen.image_relpath);
      imgEl.hidden = false;
      titleEl.textContent = `Locked Hero · Seed ${heroGen.seed}`;
      subEl.textContent = 'Face & build anchored automatically';
    } else {
      cardEl.classList.remove('is-locked');
      imgEl.hidden = true;
      titleEl.textContent = proj.positive_template?.trim() ? 'Using Casting prompt' : 'No Hero locked yet';
      subEl.textContent = 'Lock an Identity in 1 · Casting for tighter face consistency';
    }
  };
  updateIdentityAnchor($('#wardrobeAnchorCard'), $('#wardrobeAnchorImg'), $('#wardrobeAnchorTitle'), $('#heroAnchorStatus'));
  updateIdentityAnchor($('#turnAnchorCard'), $('#turnAnchorImg'), $('#turnAnchorTitle'), $('#turnAnchorSub'));

  // Seed controls
  const seedInput = $('#seedInput');
  if (document.activeElement !== seedInput) {
    seedInput.value = proj.seed_locked ? proj.seed : '';
    seedInput.placeholder = proj.seed_locked ? String(proj.seed) : 'Random';
  }
  seedInput.classList.toggle('is-random-muted', !proj.seed_locked);
  const lockBtn = $('#seedLockBtn');
  lockBtn.textContent = proj.seed_locked ? '🔒' : '🎲';
  lockBtn.classList.toggle('locked', proj.seed_locked);
  $('#seedStateHint').textContent = proj.seed_locked ? 'Locked (repeatable)' : 'Random each roll';

  // Visual Style Picker (Photorealism default; Anime queued for later)
  const styleSel = $('#stylePresetSelect');
  if (styleSel) {
    const presets = state.bootstrap?.style_presets || [];
    if (presets.length && styleSel.options.length !== presets.length) {
      styleSel.innerHTML = presets.map((sp) => (
        `<option value="${sp.id}" ${sp.status === 'coming_soon' ? 'disabled' : ''}>${escapeHtml(sp.label)}</option>`
      )).join('');
    }
    styleSel.value = proj.style_preset || 'photoreal';
  }

  // Pose & guide controls
  $('#poseSelect').value = proj.active_pose;
  $('#turnPoseSelect').value = proj.active_pose;
  const poseMeta = (state.bootstrap.pose_presets || []).find((p) => p.id === proj.active_pose);
  $('#poseSummaryChip').textContent = poseMeta?.short_label || proj.active_pose;
  $('#guideStyleSelect').value = proj.guide_style || 'auto';
  $('#turnGuideStyleSelect').value = proj.guide_style || 'auto';

  // Prompts & Character DNA fields — never clobber while a local debounced edit is pending, and restore unsaved session drafts across reloads!
  if (!state.pendingSaveBuilder) {
    const posEl = $('#positiveInput');
    if (posEl && document.activeElement !== posEl) {
      const raw = (proj.positive_template || '').trim();
      const serverDefault = raw || buildAssembledVariablesText(proj);
      const draftPos = loadDraftText(`pos:${proj.id}`, serverDefault);
      posEl.value = draftPos !== null ? draftPos : serverDefault;
      posEl.style.height = 'auto';
      posEl.style.height = `${Math.min(140, Math.max(52, posEl.scrollHeight))}px`;
    }
    const negEl = $('#negativeInput');
    if (negEl && document.activeElement !== negEl) {
      const serverNeg = proj.negative_prompt || '';
      const draftNeg = loadDraftText(`neg:${proj.id}`, serverNeg);
      negEl.value = draftNeg !== null ? draftNeg : serverNeg;
    }

    // Character DNA fields
    for (const el of $$('[data-dna]')) {
      const key = el.dataset.dna;
      if (document.activeElement !== el) {
        el.value = proj.dna[key] ?? '';
      }
    }
  }

  // Turnaround Style dropdown in Stage 4 (map legacy feathered_blue_pigment cleanly onto Bare Sculpt)
  const effectiveUiCov = proj.active_coverage === 'feathered_blue_pigment' ? 'unobstructed_anatomy' : proj.active_coverage;
  const turnCovSel = $('#turnCoverageSelect');
  if (turnCovSel) turnCovSel.value = effectiveUiCov;
}

function renderReferences() {
  const proj = state.project;
  if (!proj) return;

  // 1. Inline compact strip inside Casting Composer (hidden when empty to keep composer uncluttered)
  const inlineStrip = $('#inlineRefStrip');
  const activeRefs = proj.references.filter((r) => r.enabled);
  if (!activeRefs.length) {
    inlineStrip.hidden = true;
    inlineStrip.innerHTML = '';
  } else {
    inlineStrip.hidden = false;
    inlineStrip.innerHTML = activeRefs.map((ref) => `
      <div class="inline-ref-thumb" title="${ref.label} (${ref.role})">
        <img src="${fileUrl(proj.id, 'refs/' + ref.filename)}" alt="${ref.label}">
        <span>${ref.role}</span>
      </div>
    `).join('');
  }

  // 2. Full Reference Library tab
  const list = $('#refList');
  if (!proj.references.length) {
    list.innerHTML = '<div class="muted-xs" style="padding:12px;text-align:center;">No reference images yet. Upload a portrait, outfit board, or hair inspiration above.</div>';
    return;
  }
  list.innerHTML = '';
  for (const ref of proj.references.filter((r) => !state.hiddenRefIds.has(r.id))) {
    const card = document.createElement('div');
    card.className = `ref-card ${ref.enabled ? '' : 'disabled'}`;
    card.innerHTML = `
      <img src="${fileUrl(proj.id, 'refs/' + ref.filename)}" alt="${escapeHtml(ref.label)}">
      <div class="ref-card-meta">
        <strong data-tip="${escapeHtml(ref.label)}">${escapeHtml(ref.label)}</strong>
        <select class="select-clean compact-select" data-ref-role="${ref.id}" aria-label="Reference role">
          ${state.bootstrap.reference_roles.map((r) => `<option value="${r}" ${r === ref.role ? 'selected' : ''}>${r}</option>`).join('')}
        </select>
        <span class="muted-xs">${ref.width}×${ref.height}</span>
      </div>
      <div style="display:flex;flex-direction:column;gap:5px;align-items:flex-end;">
        <input type="checkbox" ${ref.enabled ? 'checked' : ''} data-ref-toggle="${ref.id}" data-tip="Include in prompt" aria-label="Include reference">
        <button type="button" class="tiny-btn" data-ref-del="${ref.id}" data-tip="Remove reference (Undo with ⌘Z)" aria-label="Remove reference">✕</button>
      </div>
    `;
    list.appendChild(card);
  }

  for (const sel of $$('[data-ref-role]')) {
    sel.addEventListener('change', async () => {
      await api(`/api/projects/${proj.id}/references/${sel.dataset.refRole}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ role: sel.value }),
      });
      await reloadProjectInPlace();
    });
  }
  for (const chk of $$('[data-ref-toggle]')) {
    chk.addEventListener('change', async () => {
      await api(`/api/projects/${proj.id}/references/${chk.dataset.refToggle}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: chk.checked }),
      });
      await reloadProjectInPlace();
    });
  }
  for (const btn of $$('[data-ref-del]')) {
    btn.addEventListener('click', () => {
      const refId = btn.dataset.refDel;
      const projId = proj.id;
      runUndoableAction({
        message: 'Removed reference image',
        applyOptimistic: () => {
          state.hiddenRefIds.add(refId);
          renderReferences();
        },
        rollbackOptimistic: () => {
          state.hiddenRefIds.delete(refId);
          renderReferences();
        },
        commitAction: async () => {
          await api(`/api/projects/${encodeURIComponent(projId)}/references/${encodeURIComponent(refId)}`, { method: 'DELETE' });
          state.hiddenRefIds.delete(refId);
          if (state.project?.id === projId) await reloadProjectInPlace();
        },
      });
    });
  }
}

function renderExplore() {
  const proj = state.project;
  if (!proj) return;
  threadsStudio?.render?.();
  let groups = buildExploreRollGroups(proj);
  if (state.exploreFilter === 'starred') groups = groups.filter((grp) => grp.sfw?.starred || grp.nsfw?.starred);
  else if (state.exploreFilter === 'portrait') groups = groups.filter((grp) => grp.active.framing === 'portrait');
  else if (state.exploreFilter === 'full_body') groups = groups.filter((grp) => grp.active.framing === 'full_body');
  const items = groups.map((grp) => grp.active);

  const exploreJobs = (state.activeJobs || []).filter(
    (j) => j.character_id === proj.id && !['turnaround', 'maps', 'sheets'].includes(j.stage)
  );
  // Map completed rolls by pair_id so pending partner layers (e.g. Bare after Grey) attach
  // directly onto the existing card instead of spawning extra skeleton cards that collapse later.
  const completedByPairId = new Map();
  for (const grp of groups) {
    const pid = grp.sfw?.pair_id || grp.nsfw?.pair_id;
    if (pid) completedByPairId.set(pid, grp);
  }

  const pendingCards = [];
  const pendingPartnerByPairId = new Map();
  let firstRenderingShown = false;
  for (const job of exploreJobs) {
    const elapsedSec = Math.max(1, Math.round((Date.now() - (job._itemStartedAt || job._startedAt || Date.now())) / 1000));
    const provName = job.provider === 'minimax_h3'
      ? 'MiniMax H3'
      : (job.provider === 'nano_banana' ? 'Nano Banana 3' : job.provider);
    const isPortraitJob = (job._framing || job.framing) === 'portrait';
    const frameTag = isPortraitJob ? 'Portrait' : 'Full Body';
    const cleanDetail = (job.progress_detail || '').replace(/Rendering on \d+\s+/i, 'Rendering on ');
    const isHighVram = /critical|99\.\d%|100%/i.test(cleanDetail);

    const jobItems = Array.isArray(job.items) ? job.items.filter((it) => it.status !== 'cancelled') : [];
    if (jobItems.length > 0) {
      // Group items by pair_id so a 4x Grey+Bare batch occupies 4 stable slots from start to finish.
      const slotOrder = [];
      const slotMap = new Map();
      for (const it of jobItems) {
        const sKey = it.pair_id ? `pair:${it.pair_id}` : `item:${it.id}`;
        if (!slotMap.has(sKey)) {
          const slot = { key: sKey, pairId: it.pair_id || null, items: [] };
          slotMap.set(sKey, slot);
          slotOrder.push(slot);
        }
        slotMap.get(sKey).items.push(it);
      }
      const totalSlots = slotOrder.length;
      const covLabel = (cov) => (
        cov === 'unobstructed_anatomy' ? 'Bare'
          : (cov === 'minimal_neutral_cover' ? 'Grey' : '')
      );

      slotOrder.forEach((slot, sIdx) => {
        const pendingItems = slot.items.filter((it) => it.status === 'queued' || it.status === 'running');
        if (!pendingItems.length) return;
        const runningItem = pendingItems.find((it) => it.status === 'running') || null;
        const nextItem = runningItem || pendingItems[0];
        const targetLabel = covLabel(nextItem.cov_override) || 'Pair';

        // If this paired slot already has a completed roll (e.g. Grey finished, Bare on its way),
        // attach the pending status onto that card instead of rendering a separate skeleton.
        if (slot.pairId && completedByPairId.has(slot.pairId)) {
          const isRunning = Boolean(runningItem);
          if (isRunning) firstRenderingShown = true;
          pendingPartnerByPairId.set(slot.pairId, {
            job,
            isRunning,
            targetLabel,
            elapsedSec,
            isHighVram,
            isSlow: isRunning && (isHighVram || elapsedSec >= 95),
          });
          return;
        }

        const isCurrent = Boolean(runningItem) || (!firstRenderingShown && slot.items.every((it) => it.status !== 'done'));
        if (isCurrent) firstRenderingShown = true;
        const isPairedSlot = slot.items.length > 1;
        const isSlow = isCurrent && (isHighVram || elapsedSec >= 95);
        const layerTag = covLabel(nextItem.cov_override);
        const titleTxt = isCurrent
          ? `Generating ${sIdx + 1} of ${totalSlots}${layerTag ? ` (${layerTag})` : ''}…`
          : `Queued (${sIdx + 1} of ${totalSlots}${isPairedSlot ? ' · Bare → SFW Grey' : ''})`;
        const liveSub = isCurrent && cleanDetail
          ? `${cleanDetail}\n${elapsedSec}s elapsed`
          : `${frameTag} · ${provName}${isPairedSlot ? '\nBare first, then SFW Grey' : ''}`;
        const footStatus = isCurrent
          ? (isHighVram ? 'VRAM CRITICAL' : (isPairedSlot ? `RENDERING ${(layerTag || 'BARE').toUpperCase()} (1/2)` : 'RENDERING ON GPU'))
          : (isPairedSlot ? 'WAITING · BARE → GREY' : 'WAITING IN QUEUE');

        const sk = document.createElement('div');
        sk.className = `roll-card is-generating ${isCurrent ? 'is-active-render' : ''} ${isSlow ? 'is-stalled' : ''} ${isPortraitJob ? 'is-portrait' : ''}`;
        if (isCurrent) sk.dataset.activeJobCard = job.id;
        sk.innerHTML = `
          <div class="roll-skeleton-thumb">
            ${isCurrent ? '<span class="spinner"></span>' : '<span class="roll-queue-dot"></span>'}
            <div class="roll-skeleton-title">${titleTxt}</div>
            <div class="roll-skeleton-sub" style="white-space:pre-line;">${liveSub}</div>
            ${isCurrent ? `
              <div class="roll-skeleton-actions">
                <button type="button" class="btn btn-sm" data-card-unstick="${job.id}" title="Interrupt stuck GPU render and clear VRAM" ${isSlow ? '' : 'hidden'}>⚡ Unstick GPU</button>
                <button type="button" class="btn btn-sm" data-card-cancel="${job.id}" title="Cancel this render batch">✕ Cancel</button>
              </div>
            ` : ''}
          </div>
          <div class="roll-foot">
            <div class="roll-foot-top">
              <span class="muted-xs mono">${footStatus}</span>
            </div>
          </div>
        `;
        sk.querySelector('[data-card-unstick]')?.addEventListener('click', async (e) => {
          const b = e.currentTarget;
          b.disabled = true;
          b.textContent = 'Resetting GPU…';
          await resetGpuVram({ interrupt: true });
        });
        sk.querySelector('[data-card-cancel]')?.addEventListener('click', async (e) => {
          const b = e.currentTarget;
          b.disabled = true;
          b.textContent = 'Cancelling…';
          try {
            await api(`/api/jobs/${encodeURIComponent(b.dataset.cardCancel)}`, { method: 'DELETE' });
            toast('Render batch cancelled');
          } catch (err) {
            toast(err.message, 'err');
          }
        });
        pendingCards.push({ el: sk, job });
      });
    } else {
      // Fallback for jobs without per-item metadata
      const rem = Math.max(0, (job.total || 0) - (job.completed || 0));
      const completed = job.completed || 0;
      const total = job.total || rem;
      for (let i = 0; i < rem; i++) {
        const idx = completed + i + 1;
        const isCurrent = !firstRenderingShown && i === 0;
        if (isCurrent) firstRenderingShown = true;
        const isSlow = isCurrent && (isHighVram || elapsedSec >= 95);
        const liveSub = isCurrent && cleanDetail
          ? `${cleanDetail}\n${elapsedSec}s elapsed`
          : `${frameTag} · ${provName}`;
        const sk = document.createElement('div');
        sk.className = `roll-card is-generating ${isCurrent ? 'is-active-render' : ''} ${isSlow ? 'is-stalled' : ''} ${isPortraitJob ? 'is-portrait' : ''}`;
        if (isCurrent) sk.dataset.activeJobCard = job.id;
        sk.innerHTML = `
          <div class="roll-skeleton-thumb">
            ${isCurrent ? '<span class="spinner"></span>' : '<span class="roll-queue-dot"></span>'}
            <div class="roll-skeleton-title">${isCurrent ? `Generating ${idx} of ${total}…` : `Queued (${idx} of ${total})`}</div>
            <div class="roll-skeleton-sub" style="white-space:pre-line;">${liveSub}</div>
            ${isCurrent ? `
              <div class="roll-skeleton-actions">
                <button type="button" class="btn btn-sm" data-card-unstick="${job.id}" title="Interrupt stuck GPU render and clear VRAM" ${isSlow ? '' : 'hidden'}>⚡ Unstick GPU</button>
                <button type="button" class="btn btn-sm" data-card-cancel="${job.id}" title="Cancel this render batch">✕ Cancel</button>
              </div>
            ` : ''}
          </div>
          <div class="roll-foot">
            <div class="roll-foot-top">
              <span class="muted-xs mono">${isCurrent ? (isHighVram ? 'VRAM CRITICAL' : 'RENDERING ON GPU') : 'WAITING IN QUEUE'}</span>
            </div>
          </div>
        `;
        sk.querySelector('[data-card-unstick]')?.addEventListener('click', async (e) => {
          const b = e.currentTarget;
          b.disabled = true;
          b.textContent = 'Resetting GPU…';
          await resetGpuVram({ interrupt: true });
        });
        sk.querySelector('[data-card-cancel]')?.addEventListener('click', async (e) => {
          const b = e.currentTarget;
          b.disabled = true;
          b.textContent = 'Cancelling…';
          try {
            await api(`/api/jobs/${encodeURIComponent(b.dataset.cardCancel)}`, { method: 'DELETE' });
            toast('Render batch cancelled');
          } catch (err) {
            toast(err.message, 'err');
          }
        });
        pendingCards.push({ el: sk, job });
      }
    }
  }

  const pendingSlotsCount = pendingCards.length;
  const pendingPartnerCount = pendingPartnerByPairId.size;
  const hasContent = items.length > 0 || pendingSlotsCount > 0 || pendingPartnerCount > 0 || Boolean(state.lastJobError);

  if (pendingSlotsCount > 0 && pendingPartnerCount > 0) {
    $('#exploreCountLabel').textContent = `${items.length} roll${items.length === 1 ? '' : 's'} · ${pendingSlotsCount} generating · ${pendingPartnerCount} pair${pendingPartnerCount === 1 ? '' : 's'} queued`;
  } else if (pendingSlotsCount > 0) {
    $('#exploreCountLabel').textContent = `${items.length} roll${items.length === 1 ? '' : 's'} · ${pendingSlotsCount} generating…`;
  } else if (pendingPartnerCount > 0) {
    $('#exploreCountLabel').textContent = `${items.length} roll${items.length === 1 ? '' : 's'} · ${pendingPartnerCount} pair${pendingPartnerCount === 1 ? '' : 's'} rendering…`;
  } else {
    $('#exploreCountLabel').textContent = `${items.length} roll${items.length === 1 ? '' : 's'}`;
  }
  $('#exploreEmpty').hidden = hasContent;
  $('#bulkSelectBar').hidden = !state.selectMode;
  $('#selectModeBtn').classList.toggle('btn-accent', state.selectMode);
  const selGroupCount = groups.filter((grp) => grp.allIds.some((id) => state.selectedRollIds.includes(id))).length;
  $('#bulkDeleteBtn').disabled = selGroupCount === 0;
  $('#bulkDeleteBtn').textContent = selGroupCount > 0 ? `🗑 Delete Selected (${selGroupCount})` : '🗑 Delete Selected';
  $('#bulkSelectHint').textContent = selGroupCount > 0
    ? `${selGroupCount} card${selGroupCount === 1 ? '' : 's'} selected (Shift+Click for range, Esc to clear).`
    : 'Click or Shift+Click rolls below to select a range.';
  $('#compareSelectBar').hidden = !state.compareMode;
  $('#compareModeBtn').classList.toggle('btn-accent', state.compareMode);
  $('#openCompareNowBtn').disabled = state.compareIds.length !== 2;
  $('#compareSelectHint').textContent = state.compareIds.length === 2
    ? '2 rolls selected — ready to compare side-by-side.'
    : `Select 2 rolls below to compare (${state.compareIds.length}/2 selected).`;

  const grid = $('#exploreGrid');
  grid.hidden = !hasContent;
  grid.classList.toggle('is-grouped', state.groupByPrompt);
  grid.innerHTML = '';
  const grpBtn = $('#groupByPromptBtn');
  if (grpBtn) {
    grpBtn.classList.toggle('btn-accent', state.groupByPrompt);
    grpBtn.textContent = state.groupByPrompt ? '▤ Grouped' : '⊞ Flat';
  }

  if (state.lastJobError) {
    const errObj = state.lastJobErrorObj || { summary: state.lastJobError, action: 'retry', detail: '' };
    const errEl = document.createElement('div');
    errEl.className = 'gen-error-card';
    const actionBtn = errObj.action === 'free_vram'
      ? '<button type="button" class="btn btn-sm btn-primary" data-err-free-vram>🧹 Reset GPU VRAM</button>'
      : (errObj.action === 'open_gpu'
        ? '<button type="button" class="btn btn-sm btn-primary" data-err-open-gpu>Open Cloud GPU</button>'
        : '');
    const detailHtml = errObj.detail && errObj.detail !== errObj.summary
      ? `<details class="gen-error-detail"><summary>Technical details</summary><pre>${errObj.detail}</pre></details>`
      : '';
    errEl.innerHTML = `
      <div class="gen-error-body">
        <strong>Generation failed</strong>
        <span>${errObj.summary || state.lastJobError}</span>
        ${detailHtml}
        <div class="gen-error-actions">
          ${actionBtn}
          <button type="button" class="btn btn-sm" id="dismissGenErrBtn">Dismiss</button>
        </div>
      </div>
    `;
    errEl.querySelector('#dismissGenErrBtn')?.addEventListener('click', () => {
      state.lastJobError = null;
      state.lastJobErrorObj = null;
      renderExplore();
    });
    errEl.querySelector('[data-err-free-vram]')?.addEventListener('click', async (e) => {
      e.currentTarget.disabled = true;
      e.currentTarget.textContent = 'Resetting…';
      await resetGpuVram({ interrupt: true });
      state.lastJobError = null;
      state.lastJobErrorObj = null;
      renderExplore();
    });
    errEl.querySelector('[data-err-open-gpu]')?.addEventListener('click', () => openProvidersDrawer('runpod'));
    grid.appendChild(errEl);
  }
  const makeRollCardEl = (grp) => {
    const g = grp.active;
    const isHero = grp.allIds.includes(proj.hero_front_id);
    const isPicked = state.compareIds.includes(g.id);
    const isBulkPicked = grp.allIds.some((id) => state.selectedRollIds.includes(id));
    const isStarred = Boolean(grp.sfw?.starred || grp.nsfw?.starred);
    const candForCard = findCandidateForGen(g.id);
    const isWbSelected = Boolean(state.activeCandidateId && candForCard && candForCard.id === state.activeCandidateId);
    const pairKey = grp.sfw?.pair_id || grp.nsfw?.pair_id || null;
    const pendingPartner = pairKey ? pendingPartnerByPairId.get(pairKey) : null;
    const card = document.createElement('div');
    card.className = `roll-card ${g.framing === 'portrait' ? 'is-portrait' : ''} ${isHero ? 'is-hero' : ''} ${isWbSelected ? 'is-wb-selected' : ''} ${isPicked ? 'compare-picked' : ''} ${isBulkPicked ? 'bulk-picked' : ''} ${pendingPartner?.isRunning ? 'is-partner-rendering' : (pendingPartner ? 'is-partner-queued' : '')}`;
    if (pendingPartner?.isRunning) {
      card.dataset.activePairJob = pendingPartner.job.id;
      card.dataset.pairTargetLabel = pendingPartner.targetLabel;
    }
    const provShort = g.provider === 'mock_studio' ? 'DRY-RUN' : (g.provider === 'minimax_h3' ? 'H3' : g.provider.replace('_', ' '));
    const bulkBadge = state.selectMode
      ? `<div class="bulk-check-pill">${isBulkPicked ? '✓' : ''}</div>`
      : '';
    const partnerBadgeHtml = pendingPartner
      ? `<div class="pair-pending-badge ${pendingPartner.isRunning ? 'is-running' : ''}" title="${pendingPartner.targetLabel} layer ${pendingPartner.isRunning ? 'is rendering now' : 'is queued next'}">
          ${pendingPartner.isRunning ? '<span class="spinner spinner-xs"></span>' : '<span class="pair-queue-dot"></span>'}
          <span class="pair-pending-text">${pendingPartner.isRunning ? `${pendingPartner.targetLabel} rendering · ${pendingPartner.elapsedSec}s` : `${pendingPartner.targetLabel} queued`}</span>
          ${pendingPartner.isRunning ? `<button type="button" class="pair-pending-cancel" data-card-cancel="${pendingPartner.job.id}" title="Cancel remaining renders">✕</button>` : ''}
        </div>`
      : '';
    const pairControl = grp.hasPair
      ? `<button class="tiny-btn pair-pill" data-toggle-sfw-pair title="Paired SFW/NSFW roll — click or press Shift+P to toggle outfit">${state.sfwMode ? '◐ SFW' : '◑ Bare'}</button>`
      : (pendingPartner
        ? `<span class="tiny-btn pair-pill is-pending" title="${pendingPartner.targetLabel} layer is on its way">${pendingPartner.isRunning ? `◌ ${pendingPartner.targetLabel}…` : `◷ ${pendingPartner.targetLabel}`}</span>`
        : (g.framing === 'full_body'
          ? `<button class="tiny-btn" data-make-pair="${g.id}" title="Render matching ${isSensitiveGen(g) ? 'grey studio wear' : 'bare anatomy'} layer with the exact same seed">${isSensitiveGen(g) ? '+ Grey' : '+ Bare'}</button>`
          : ''));
    const awaitingSfwGrey = Boolean(
      state.sfwMode && !grp.hasPair && isSensitiveGen(g) && pendingPartner && pendingPartner.targetLabel === 'Grey'
    );
    card.innerHTML = `
      <div class="roll-thumb-wrap" tabindex="0" role="button" data-inspect="${g.id}">
        <img src="${fileUrl(proj.id, g.image_relpath)}" alt="${g.stage} roll" loading="lazy" class="${awaitingSfwGrey ? 'sfw-blur' : ''}">
        ${grp.hasPair || awaitingSfwGrey ? '' : sfwBarsHtml(g)}
        ${awaitingSfwGrey ? `<div class="roll-awaiting-sfw-pill">🛡 Bare ready · rendering SFW Grey…</div>` : ''}
        ${partnerBadgeHtml}
        ${bulkBadge}
        <div class="roll-hover-bar">
          ${isHero ? '<span class="hero-tag">★ LOCKED</span>' : '<span></span>'}
        </div>
      </div>
      <div class="roll-foot">
        <div class="roll-foot-top">
          <span class="muted-xs mono">${provShort.toUpperCase()} · ${g.width}×${g.height}</span>
          <div style="display:flex;align-items:center;gap:4px;">
            ${pairControl}
            <button type="button" class="tiny-btn" data-pin-thread="${g.id}" data-tip="Pin seed & prompt as an iterative Tweak Thread">⇄</button>
            <button type="button" class="tiny-btn ${isStarred ? 'starred' : ''}" data-star="${g.id}" data-tip="Add to Shortlist">★</button>
            <button type="button" class="tiny-btn" data-del-roll="${g.id}" data-tip="Delete roll (Undo with ⌘Z)">🗑</button>
          </div>
        </div>
        <div class="roll-foot-bot">
          <button class="tiny-btn mono" data-use-seed="${g.seed}" title="Lock this seed">🔒 ${g.seed}</button>
          <span class="muted-xs mono">${g.duration_s ? `${Number(g.duration_s).toFixed(1)}s · ` : ''}${g.quality_tier}</span>
        </div>
        ${sentLineHtml(g)}
        ${rollLineHtml([grp.nsfw, grp.sfw, g].find((x) => x?.sheet_check))}
      </div>
    `;
    card.querySelector('[data-card-cancel]')?.addEventListener('click', async (e) => {
      e.stopPropagation();
      const b = e.currentTarget;
      b.disabled = true;
      try {
        await api(`/api/jobs/${encodeURIComponent(b.dataset.cardCancel)}`, { method: 'DELETE' });
        toast('Render batch cancelled');
      } catch (err) {
        toast(err.message, 'err');
      }
    });
    return card;
  };

  if (state.groupByPrompt) {
    // One deterministic grouping key shared by both completed rolls and server-snapshotted jobs:
    //   displayPrompt (canonical subject) + framing + quality + sorted reference_ids.
    const promptBuckets = [];
    const bucketMap = new Map();
    const extractDisplayPrompt = (g) => {
      const rawPrompt = (g.prompt || '').trim();
      const paras = (g.compiled_prompt || '').split(/\n\n+/).map((p) => p.trim()).filter(Boolean);
      const firstHumanPara = (
        paras.find((p) => !/^(The person in <Picture|<Picture \d+>|Match the|Align exact|Preserve the exact)/i.test(p)) || paras[0] || ''
      ).replace(/\bof <Subject 1>,\s*/i, 'of ');
      return { rawPrompt, displayPrompt: rawPrompt || firstHumanPara || 'Studio render' };
    };
    const genRefKey = (g) => (Array.isArray(g.reference_ids) ? g.reference_ids : []).slice().sort().join(',');
    const makeBucketKey = (displayPrompt, framing, quality, refKey, parentId = '') => (
      `${displayPrompt.toLowerCase()}||${framing}||${quality}||refs:${refKey || ''}||parent:${parentId || ''}`
    );

    // 1. Place every completed roll group using its canonical anchor layer (sfw || nsfw)
    //    so toggling SFW On/Off NEVER moves a card between groups.
    for (const grp of groups) {
      const anchor = grp.sfw || grp.nsfw || grp.active;
      const { rawPrompt, displayPrompt } = extractDisplayPrompt(anchor);
      const refKey = genRefKey(anchor);
      const refCount = refKey ? refKey.split(',').length : 0;
      // One layer of a pair is drawn from the other. That is no enlargement: the pair stays with the rolls it was drawn with.
      const twin = [grp.sfw, grp.nsfw].find((x) => x && x.id === anchor.parent_id);
      const parentId = (twin || anchor).parent_id || '';
      const bKey = makeBucketKey(displayPrompt, anchor.framing, anchor.quality_tier, refKey, parentId);
      if (!bucketMap.has(bKey)) {
        const b = {
          key: bKey,
          displayPrompt,
          rawPrompt,
          framing: anchor.framing,
          quality: anchor.quality_tier,
          refKey,
          refCount,
          parentId,
          createdAt: anchor.created_at,
          rolls: [],
          pending: [],
        };
        bucketMap.set(bKey, b);
        promptBuckets.push(b);
      }
      bucketMap.get(bKey).rolls.push(grp);
    }

    // 2. Place every pending skeleton directly into its server-computed group_key bucket
    //    (exact match with what the completed roll will produce — zero guessing, zero jumping).
    for (const pc of pendingCards) {
      const job = pc.job;
      const jFraming = job._framing || job.framing || state.framing;
      const jQuality = job.quality_tier || state.quality || 'draft';
      const jRefIds = Array.isArray(job.reference_ids) ? job.reference_ids : [];
      const jRefKey = jRefIds.slice().sort().join(',');
      const jParentId = job._parentId || job.parent_id || '';
      const jDisplay = (job.display_prompt || job.raw_prompt || 'Studio render').trim();
      const jRaw = (job.raw_prompt || '').trim();
      const baseKey = job.group_key || `${jDisplay.toLowerCase()}||${jFraming}||${jQuality}||refs:${jRefKey}`;
      const bKey = baseKey.includes('||parent:') ? baseKey : `${baseKey}||parent:${jParentId}`;
      if (!bucketMap.has(bKey)) {
        const b = {
          key: bKey,
          displayPrompt: jDisplay,
          rawPrompt: jRaw,
          framing: jFraming,
          quality: jQuality,
          refKey: jRefKey,
          refCount: jRefIds.length,
          parentId: jParentId,
          createdAt: job.created_at,
          latestAt: Date.parse(job.created_at || '') || Date.now(),
          rolls: [],
          pending: [],
        };
        bucketMap.set(bKey, b);
        promptBuckets.push(b);
      } else {
        const b = bucketMap.get(bKey);
        const jTs = Date.parse(job.created_at || '') || Date.now();
        if (jTs > (b.latestAt || 0)) b.latestAt = jTs;
      }
      bucketMap.get(bKey).pending.push(pc.el);
    }

    // 3. Sort active buckets (most recently queued first!) above finished buckets (newest first).
    const isBucketRunning = (b) => b.pending.length > 0 || b.rolls.some((r) => {
      const pid = r.sfw?.pair_id || r.nsfw?.pair_id;
      return pid && pendingPartnerByPairId.has(pid);
    });
    const bucketTs = (b) => b.latestAt || Date.parse(b.createdAt || '') || 0;
    const orderedBuckets = [
      ...promptBuckets.filter((b) => isBucketRunning(b)).sort((a, b) => bucketTs(b) - bucketTs(a)),
      ...promptBuckets.filter((b) => !isBucketRunning(b)).sort((a, b) => bucketTs(b) - bucketTs(a)),
    ];

    for (const b of orderedBuckets) {
      const sec = document.createElement('div');
      sec.className = 'prompt-group';
      const frameLbl = b.framing === 'portrait' ? 'Portrait' : 'Full Body';
      const timeLbl = b.createdAt ? new Date(b.createdAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';
      const refLbl = b.refCount > 0 ? `· ${b.refCount} ref${b.refCount === 1 ? '' : 's'}` : '';
      const parentLbl = b.parentId ? `· upscale of ${b.parentId.slice(-6)}` : '';
      const bucketPartnerPending = b.rolls.filter((r) => {
        const pid = r.sfw?.pair_id || r.nsfw?.pair_id;
        return pid && pendingPartnerByPairId.has(pid);
      }).length;
      const isBucketActive = b.pending.length > 0 || bucketPartnerPending > 0;
      const countBadge = b.pending.length > 0
        ? `${b.rolls.length} done · ${b.pending.length} rendering`
        : (bucketPartnerPending > 0
          ? `${b.rolls.length} roll${b.rolls.length === 1 ? '' : 's'} · ${bucketPartnerPending} pair${bucketPartnerPending === 1 ? '' : 's'} rendering`
          : `${b.rolls.length} roll${b.rolls.length === 1 ? '' : 's'}`);
      sec.innerHTML = `
        <div class="prompt-group-head">
          <div class="prompt-group-text-wrap">
            <div class="prompt-group-text" title="Click to expand/collapse full prompt"></div>
            <div class="prompt-group-meta">
              <span class="mini-badge ${isBucketActive ? 'accent' : ''}">${countBadge}</span>
              <span>${frameLbl}</span>
              <span>· ${b.quality}</span>
              ${refLbl ? `<span>${refLbl}</span>` : ''}
              ${parentLbl ? `<span>${parentLbl}</span>` : ''}
              ${timeLbl ? `<span>· ${timeLbl}</span>` : ''}
            </div>
          </div>
          <div class="prompt-group-actions">
            ${b.rolls.length > 0 ? '<button type="button" class="btn btn-sm" data-pg-pin-thread data-tip="Pin this prompt group into the Tweak Thread Studio">⇄ Tweak Thread</button>' : ''}
            ${b.rawPrompt ? '<button type="button" class="btn btn-sm" data-pg-use-prompt data-tip="Load this prompt into the composer">↑ Use Prompt</button>' : ''}
            ${b.rolls.length > 0 ? '<button type="button" class="btn btn-sm" data-pg-del-all data-tip="Delete rolls in this prompt group (Undo with ⌘Z)">🗑 Delete</button>' : ''}
          </div>
        </div>
        <div class="prompt-group-grid"></div>
      `;
      const txtEl = sec.querySelector('.prompt-group-text');
      txtEl.textContent = b.displayPrompt;
      txtEl.addEventListener('click', () => txtEl.classList.toggle('is-expanded'));

      sec.querySelector('[data-pg-pin-thread]')?.addEventListener('click', () => {
        const firstGen = b.rolls[0]?.active;
        if (firstGen) {
          threadsStudio?.pinRollToThread(firstGen);
          document.querySelector('.casting-scroll-area')?.scrollTo({ top: 0, behavior: 'smooth' });
          toast(`Pinned Seed ${firstGen.seed} into Tweak Thread Studio`, 'ok');
        }
      });
      sec.querySelector('[data-pg-use-prompt]')?.addEventListener('click', async () => {
        $('#positiveInput').value = b.rawPrompt;
        await patchProject({ positive_template: b.rawPrompt });
        promptRecipeController?.refresh?.();
        toast('Prompt loaded into composer', 'ok');
      });
      sec.querySelector('[data-pg-del-all]')?.addEventListener('click', () => {
        const allIds = b.rolls.flatMap((r) => r.allIds);
        const count = b.rolls.length;
        const projId = state.project.id;
        runUndoableAction({
          message: `Deleted ${count} roll${count === 1 ? '' : 's'} in group`,
          applyOptimistic: () => {
            allIds.forEach((id) => state.hiddenGenIds.add(id));
            renderAll();
          },
          rollbackOptimistic: () => {
            allIds.forEach((id) => state.hiddenGenIds.delete(id));
            renderAll();
          },
          commitAction: async () => {
            for (const id of allIds) {
              try {
                await api(`/api/projects/${encodeURIComponent(projId)}/generations/${encodeURIComponent(id)}`, { method: 'DELETE' });
              } catch (_) {}
              state.hiddenGenIds.delete(id);
            }
            if (state.project?.id === projId) {
              state.project = await api(`/api/projects/${encodeURIComponent(projId)}`);
              await refreshProjectsList();
              renderAll();
            }
          },
        });
      });

      const pgGrid = sec.querySelector('.prompt-group-grid');
      // Pending cards reversed so the rightmost one (next to completed rolls) swaps in place as each image arrives!
      for (const sk of b.pending.slice().reverse()) pgGrid.appendChild(sk);
      for (const grp of b.rolls) pgGrid.appendChild(makeRollCardEl(grp));
      grid.appendChild(sec);
    }
  } else {
    for (const pc of pendingCards.reverse()) grid.appendChild(pc.el);
    for (const grp of groups) grid.appendChild(makeRollCardEl(grp));
  }

  // Build exact visible visual group order for Shift+Click contiguous range selection
  const visibleGroupsInDomOrder = [];
  for (const el of $$('#exploreGrid [data-inspect]')) {
    const grp = findPairGroupForGen(el.dataset.inspect);
    if (grp && !visibleGroupsInDomOrder.some((x) => x.key === grp.key)) {
      visibleGroupsInDomOrder.push(grp);
    }
  }

  for (const el of $$('#exploreGrid [data-inspect]')) {
    el.addEventListener('click', (ev) => {
      if (ev.target.closest('button')) return;
      const gid = el.dataset.inspect;
      const grp = findPairGroupForGen(gid);
      if (state.selectMode || ev.shiftKey || ev.metaKey || ev.ctrlKey) {
        const res = applyContiguousSelection({
          orderedGroups: visibleGroupsInDomOrder.length ? visibleGroupsInDomOrder : groups,
          clickedGroupKey: grp?.key || `single:${gid}`,
          anchorGroupKey: state.rangeAnchorGroupKey,
          selectedIds: state.selectedRollIds,
          shiftKey: ev.shiftKey,
          metaKey: ev.metaKey || ev.ctrlKey,
          selectMode: state.selectMode,
        });
        state.selectedRollIds = res.selectedIds;
        state.rangeAnchorGroupKey = res.anchorGroupKey;
        if (res.enterSelectMode) {
          state.selectMode = true;
          state.compareMode = false;
          state.compareIds = [];
        }
        renderExplore();
      } else if (state.compareMode) {
        if (state.compareIds.includes(gid)) {
          state.compareIds = state.compareIds.filter((x) => x !== gid);
        } else if (state.compareIds.length < 2) {
          state.compareIds.push(gid);
        } else {
          state.compareIds = [state.compareIds[1], gid];
        }
        renderExplore();
      } else {
        state.rangeAnchorGroupKey = grp?.key || `single:${gid}`;
        const cand = findCandidateForGen(gid);
        if (cand) {
          openCandidateWorkbench(cand.id, { genId: gid });
        } else {
          openInspectModal(gid);
        }
      }
    });
  }
  for (const btn of $$('#exploreGrid [data-pin-thread]')) {
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      const g = getGen(btn.dataset.pinThread);
      if (g) {
        threadsStudio?.pinRollToThread(g);
        document.querySelector('.casting-scroll-area')?.scrollTo({ top: 0, behavior: 'smooth' });
        toast(`Pinned Seed ${g.seed} as a Tweak Thread`, 'ok');
      }
    });
  }
  for (const btn of $$('#exploreGrid [data-use-seed]')) {
    btn.addEventListener('click', async () => {
      const s = Number(btn.dataset.useSeed);
      await patchProject({ seed: s, seed_locked: true });
      toast(`Locked seed ${s}`, 'ok');
    });
  }
  for (const btn of $$('#exploreGrid [data-toggle-sfw-pair]')) {
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      state.sfwMode = !state.sfwMode;
      applySfwMode({ rerender: true });
    });
  }
  for (const btn of $$('#exploreGrid [data-make-pair]')) {
    btn.addEventListener('click', async (ev) => {
      ev.stopPropagation();
      btn.disabled = true;
      btn.textContent = '…';
      await generateOppositePair(btn.dataset.makePair);
    });
  }
  for (const btn of $$('#exploreGrid [data-star]')) {
    btn.addEventListener('click', async () => {
      const grp = findPairGroupForGen(btn.dataset.star);
      const ids = grp ? grp.allIds : [btn.dataset.star];
      const nextStar = !(grp ? (grp.sfw?.starred || grp.nsfw?.starred) : getGen(btn.dataset.star)?.starred);
      for (const id of ids) {
        await patchGeneration(id, { starred: nextStar });
      }
    });
  }
  for (const btn of $$('#exploreGrid [data-del-roll]')) {
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      const gid = btn.dataset.delRoll;
      const grp = findPairGroupForGen(gid);
      const ids = grp ? grp.allIds : [gid];
      const projId = state.project.id;
      runUndoableAction({
        message: ids.length > 1 ? 'Deleted paired roll' : 'Deleted roll',
        applyOptimistic: () => {
          ids.forEach((id) => state.hiddenGenIds.add(id));
          if (ids.includes(state.selectedGenId)) state.selectedGenId = null;
          state.compareIds = state.compareIds.filter((id) => !ids.includes(id));
          state.selectedRollIds = state.selectedRollIds.filter((id) => !ids.includes(id));
          renderAll();
        },
        rollbackOptimistic: () => {
          ids.forEach((id) => state.hiddenGenIds.delete(id));
          renderAll();
        },
        commitAction: async () => {
          for (const id of ids) {
            await api(`/api/projects/${encodeURIComponent(projId)}/generations/${encodeURIComponent(id)}`, { method: 'DELETE' });
            state.hiddenGenIds.delete(id);
          }
          if (state.project?.id === projId) {
            state.project = await api(`/api/projects/${encodeURIComponent(projId)}`);
            await refreshProjectsList();
            renderAll();
          }
        },
      });
    });
  }
  for (const btn of $$('#exploreGrid [data-to-confirm]')) {
    btn.addEventListener('click', async (ev) => {
      ev.stopPropagation();
      const g = getGen(btn.dataset.toConfirm);
      state.selectedGenId = g.id;
      // Load THIS roll's own prompt into the composer so High-Res Confirm/Master uses its actual prompt,
      // not whatever stale prompt happened to be left over from another roll!
      const rollPrompt = (g.prompt || '').trim();
      $('#positiveInput').value = rollPrompt;
      await patchProject({ seed: g.seed, positive_template: rollPrompt });
      switchStage('confirm');
    });
  }
}

function openCompareModal() {
  const [a, b] = state.compareIds.map(getGen);
  if (!a || !b) return;
  const body = $('#compareModalBody');
  compareModalComparator?.destroy?.();
  compareModalComparator = createComparator(body, {
    defaultMode: 'blink',
    onSelectWinner: async (picked) => {
      const g = getGen(picked.id);
      if (!g) return;
      state.selectedGenId = g.id;
      state.compareMode = false;
      state.compareIds = [];
      $('#compareModal').hidden = true;
      await patchProject({ seed: g.seed, seed_locked: true });
      const cand = findCandidateForGen(g.id);
      if (cand) openCandidateWorkbench(cand.id, { genId: g.id });
      toast(`Selected Seed ${g.seed} in Workbench`, 'ok');
    },
  });
  compareModalComparator.setPair(
    {
      id: a.id,
      src: fileUrl(state.project.id, a.image_relpath),
      label: `Option A · Seed ${a.seed}`,
      sub: `${a.width}×${a.height} · ${a.provider}`,
      sfwHtml: sfwBarsHtml(a),
    },
    {
      id: b.id,
      src: fileUrl(state.project.id, b.image_relpath),
      label: `Option B · Seed ${b.seed}`,
      sub: `${b.width}×${b.height} · ${b.provider}`,
      sfwHtml: sfwBarsHtml(b),
    }
  );
  openManagedOverlay($('#compareModal'));
}

function renderConfirm() {
  // Consolidated into Side-by-Side Docked Candidate Workbench + P1 Comparator
}

function renderWardrobe() {
  const proj = state.project;
  if (!proj) return;

  const list = $('#looksList');
  list.innerHTML = '';
  if (!proj.looks.length) {
    list.innerHTML = '<div class="muted-xs" style="padding:4px 2px;">No saved looks yet. Describe a hairstyle &amp; outfit below to create your first Look.</div>';
  }
  for (const lk of proj.looks.filter((l) => !state.hiddenLookIds.has(l.id))) {
    const active = lk.id === proj.active_look_id;
    const item = document.createElement('div');
    item.className = `look-item ${active ? 'active' : ''}`;
    item.tabIndex = 0;
    item.setAttribute('role', 'button');
    item.innerHTML = `
      <div class="look-item-info">
        <strong>${escapeHtml(lk.name)}</strong>
        <span>${escapeHtml(lk.hair_color || '')} · ${escapeHtml(lk.outfit || '')}</span>
      </div>
      <button type="button" class="tiny-btn" data-del-look="${lk.id}" aria-label="Delete look" data-tip="Delete look (Undo with ⌘Z)">✕</button>
    `;
    item.addEventListener('click', async (ev) => {
      if (ev.target.closest('[data-del-look]')) return;
      await patchProject({ active_look_id: lk.id });
      renderWardrobe();
    });
    list.appendChild(item);
  }

  for (const b of $$('[data-del-look]')) {
    b.addEventListener('click', (ev) => {
      ev.stopPropagation();
      const lkId = b.dataset.delLook;
      const projId = proj.id;
      runUndoableAction({
        message: 'Deleted saved Look',
        applyOptimistic: () => {
          state.hiddenLookIds.add(lkId);
          renderWardrobe();
        },
        rollbackOptimistic: () => {
          state.hiddenLookIds.delete(lkId);
          renderWardrobe();
        },
        commitAction: async () => {
          await api(`/api/projects/${encodeURIComponent(projId)}/looks/${encodeURIComponent(lkId)}`, { method: 'DELETE' });
          state.hiddenLookIds.delete(lkId);
          if (state.project?.id === projId) await reloadProjectInPlace();
        },
      });
    });
  }

  const activeLook = proj.looks.find((l) => l.id === proj.active_look_id) || proj.looks[0] || null;
  $('#wardrobeActiveLookTitle').textContent = activeLook ? `Lookbook · ${activeLook.name}` : 'Lookbook Renders';
  $('#lookEditorHeading').textContent = activeLook ? 'EDIT ACTIVE LOOK' : 'CREATE FIRST LOOK';
  if (activeLook) {
    $('#lookNameInput').value = activeLook.name || '';
    $('#lookHairStyle').value = activeLook.hair_style || '';
    $('#lookHairColor').value = activeLook.hair_color || '';
    $('#lookFacialHair').value = activeLook.facial_hair || 'none';
    $('#lookOutfit').value = activeLook.outfit || '';
    $('#lookFootwear').value = activeLook.footwear || '';
    $('#lookAccessories').value = activeLook.accessories || 'none';
  } else {
    $('#lookNameInput').value = '';
    $('#lookHairStyle').value = '';
    $('#lookHairColor').value = '';
    $('#lookFacialHair').value = '';
    $('#lookOutfit').value = '';
    $('#lookFootwear').value = '';
    $('#lookAccessories').value = '';
  }

  const grid = $('#wardrobeGrid');
  const wItems = proj.generations.filter((g) => g.stage === 'wardrobe' && !state.hiddenGenIds.has(g.id)).slice().reverse();
  const cmpWrap = $('#wardrobeComparatorWrap');
  const cmpToggle = $('#wardrobeToggleCompareBtn');
  if (cmpToggle) {
    cmpToggle.classList.toggle('btn-accent', state.wardrobeCompareOpen);
  }
  if (cmpWrap) {
    const showCmp = Boolean(state.wardrobeCompareOpen && wItems.length > 0);
    cmpWrap.hidden = !showCmp;
    if (showCmp && wardrobeComparator) {
      const selLookGen = wItems.find((g) => g.id === state.wardrobeSelectedGenId) || wItems[0];
      state.wardrobeSelectedGenId = selLookGen?.id || null;
      const locked = getLockedCandidate(proj);
      const heroGen = (locked ? getCandidateDisplayGen(locked, { view: 'front' }) : null) || getGen(proj.hero_front_id);
      const lkName = proj.looks.find((l) => l.id === selLookGen.look_id)?.name || 'Active Look';
      wardrobeComparator.setPair(
        heroGen ? {
          id: heroGen.id,
          src: fileUrl(proj.id, heroGen.image_relpath),
          label: `Base Identity · Seed ${heroGen.seed}`,
          sub: `${heroGen.width}×${heroGen.height}`,
          sfwHtml: sfwBarsHtml(heroGen),
        } : null,
        {
          id: selLookGen.id,
          src: fileUrl(proj.id, selLookGen.image_relpath),
          label: `Look · ${lkName}`,
          sub: `Seed ${selLookGen.seed} · ${selLookGen.width}×${selLookGen.height}`,
          sfwHtml: sfwBarsHtml(selLookGen),
        }
      );
    }
  }

  grid.innerHTML = '';
  if (!wItems.length) {
    grid.innerHTML = '<div class="empty-inline" style="grid-column:1/-1;">Click <strong>Render Active Look</strong> in the left studio rail to test hairstyles, colours, and outfits on your locked character.</div>';
    return;
  }
  for (const g of wItems) {
    const lkName = proj.looks.find((l) => l.id === g.look_id)?.name || 'Look';
    const isCmpSel = state.wardrobeCompareOpen && g.id === state.wardrobeSelectedGenId;
    const card = document.createElement('div');
    card.className = `roll-card ${isCmpSel ? 'is-wb-selected' : ''}`;
    card.innerHTML = `
      <div class="roll-thumb-wrap" tabindex="0" role="button" data-inspect="${g.id}">
        <img src="${fileUrl(proj.id, g.image_relpath)}" alt="${escapeHtml(lkName)}" loading="lazy">
      </div>
      <div class="roll-foot">
        <div class="roll-foot-top">
          <strong class="roll-foot-title" data-tip="${escapeHtml(lkName)}">${escapeHtml(lkName)}</strong>
          <span class="muted-xs mono">${g.width}×${g.height}</span>
        </div>
        <div class="roll-foot-bot">
          <span class="muted-xs mono">Seed ${g.seed}</span>
          <div style="display:flex;gap:4px;">
            <button type="button" class="tiny-btn" data-cmp-look="${g.id}" data-tip="Compare this Look against Locked Hero Identity">⇄</button>
            <button type="button" class="tiny-btn ${g.starred ? 'starred' : ''}" data-star="${g.id}" data-tip="Shortlist Look">★</button>
          </div>
        </div>
      </div>
    `;
    grid.appendChild(card);
  }
  for (const el of $$('#wardrobeGrid [data-inspect]')) {
    el.addEventListener('click', () => openInspectModal(el.dataset.inspect));
  }
  for (const btn of $$('#wardrobeGrid [data-cmp-look]')) {
    btn.addEventListener('click', () => {
      state.wardrobeSelectedGenId = btn.dataset.cmpLook;
      state.wardrobeCompareOpen = true;
      renderWardrobe();
    });
  }
  for (const btn of $$('#wardrobeGrid [data-star]')) {
    btn.addEventListener('click', async () => {
      const g = getGen(btn.dataset.star);
      await patchGeneration(g.id, { starred: !g.starred });
    });
  }
}

function renderTurnaround() {
  const proj = state.project;
  if (!proj || !state.bootstrap) return;
  const views = state.bootstrap.views_10;
  const slots = proj.turnaround_slots || {};
  const maps = proj.turnaround_maps || {};
  const completedCount = Object.keys(slots).length;
  $('#turnProgressText').textContent = `${completedCount} / ${views.length} views ready`;

  // Compact Turntable Orbit Bar (no redundant 10-pill cloud duplicating the 2x5 contact sheet)
  const ring = state.bootstrap.orbit_ring || [];
  const curSpec = views.find((v) => v.id === state.activeTurnView) || views[0];
  const ringIdx = ring.indexOf(curSpec.id);
  $('#orbitPosLabel').textContent = ringIdx >= 0
    ? `${curSpec.short_label} · ${ringIdx + 1}/${ring.length}`
    : `${curSpec.short_label} · Pitch`;
  $('#orbitAboveBtn').classList.toggle('btn-accent', curSpec.id === 'above');
  $('#orbitBelowBtn').classList.toggle('btn-accent', curSpec.id === 'below');

  $('#turnActiveTitle').textContent = `${curSpec.label} · Wave ${curSpec.wave}`;
  const gid = slots[curSpec.id];
  const rec = gid ? getGen(gid) : null;
  const vmaps = maps[curSpec.id] || {};
  const heroGen = getGen(proj.hero_front_id);

  let mainSrc = null;
  if (state.turnChannel === 'guide') mainSrc = guideUrl(proj.guide_style, curSpec.id);
  else if (state.turnChannel === 'normal' && vmaps.normal) mainSrc = fileUrl(proj.id, vmaps.normal);
  else if (state.turnChannel === 'depth' && vmaps.depth) mainSrc = fileUrl(proj.id, vmaps.depth);
  else if (state.turnChannel === 'photo' && rec) mainSrc = fileUrl(proj.id, rec.image_relpath);

  const cmpTargetSel = $('#turnCompareTargetSelect');
  if (cmpTargetSel) cmpTargetSel.value = state.turnCompareTarget || 'none';

  // Mount Shared P1 Registered Comparator in Turnaround Loupe
  if (turnComparator) {
    const decodedQc = rec?.qc ? formatTurnaroundMetricBadge(rec.qc) : null;
    const chNames = { photo: 'Photo', normal: 'Normal Map', depth: 'Depth Map', guide: '3D Pose Guide' };
    const itemB = mainSrc ? {
      id: rec?.id || `${curSpec.id}:${state.turnChannel}`,
      src: mainSrc,
      label: `${curSpec.short_label} (${chNames[state.turnChannel] || state.turnChannel})`,
      sub: rec
        ? `${rec.width}×${rec.height} · Seed ${rec.seed}${decodedQc ? ` · ${decodedQc.label}` : ''}`
        : `${curSpec.label} Reference Guide`,
      sfwHtml: (rec && state.turnChannel === 'photo') ? sfwBarsHtml(rec) : '',
    } : null;

    let itemA = null;
    if (itemB && state.turnCompareTarget === 'guide') {
      itemA = {
        id: `guide:${curSpec.id}`,
        src: guideUrl(proj.guide_style, curSpec.id),
        label: `3D Pose Guide · ${curSpec.short_label}`,
        sub: 'Standard MakeHuman rig camera silhouette',
        sfwHtml: '',
      };
    } else if (itemB && state.turnCompareTarget === 'hero') {
      const locked = getLockedCandidate(proj);
      const hGen = heroGen || (locked ? getCandidateDisplayGen(locked, { view: 'front' }) : null) || (slots.front ? getGen(slots.front) : null);
      if (hGen) {
        itemA = {
          id: hGen.id,
          src: fileUrl(proj.id, hGen.image_relpath),
          label: `Hero Front (0°) · Seed ${hGen.seed}`,
          sub: `${hGen.width}×${hGen.height}`,
          sfwHtml: sfwBarsHtml(hGen),
        };
      }
    }
    turnComparator.setPair(itemA, itemB);
  }

  // Live rendering status for Stage 4 (sidebar banner + active tile overlays + main viewport pill)
  const turnJobs = state.activeJobs.filter(
    (j) => j.character_id === proj.id && (j.stage === 'turnaround' || j.stage === 'maps')
  );
  const liveBox = $('#turnLiveJobBox');
  const activeJob = turnJobs[0] || null;
  const activeViewId = activeJob?.current_view ? String(activeJob.current_view).split(' ')[0] : null;
  const pendingViews = new Set();
  for (const j of turnJobs) {
    if (Array.isArray(j._views)) {
      const doneN = j.completed || 0;
      for (const vid of j._views.slice(doneN)) pendingViews.add(vid);
    }
  }

  if (liveBox) {
    if (activeJob) {
      const elapsedSec = Math.max(1, Math.round((Date.now() - (activeJob._startedAt || Date.now())) / 1000));
      const stepNum = Math.min((activeJob.completed || 0) + 1, activeJob.total || 1);
      const label = activeJob.stage === 'maps' ? 'Predicting maps' : 'Rendering';
      liveBox.hidden = false;
      liveBox.classList.remove('is-error');
      liveBox.innerHTML = `
        <div class="turn-live-row">
          <div class="turn-live-title"><span class="spinner"></span><span>${label} ${activeJob.current_view || 'angle'} (${stepNum}/${activeJob.total || 1})</span></div>
          <span class="mono muted-xs">${elapsedSec}s</span>
        </div>
        <div class="muted-xs">${activeJob.progress_detail || `Active model: ${activeJob.provider} · streaming finished views into grid…`}</div>
      `;
    } else if (state.lastTurnError) {
      liveBox.hidden = false;
      liveBox.classList.add('is-error');
      const uniqueTurnErrs = Array.from(new Set(String(state.lastTurnError).split(/\s*·\s*/).filter(Boolean)));
      const turnErrDisplay = uniqueTurnErrs.length === 1 && String(state.lastTurnError).includes('·')
        ? `${uniqueTurnErrs[0]} (repeated across remaining queued views)`
        : uniqueTurnErrs.join(' · ');
      liveBox.innerHTML = `
        <div class="turn-live-row">
          <strong>✗ Render failed</strong>
          <button type="button" class="link-btn" id="dismissTurnErrBtn">Dismiss</button>
        </div>
        <div>${escapeHtml(turnErrDisplay)}</div>
      `;
      liveBox.querySelector('#dismissTurnErrBtn')?.addEventListener('click', () => {
        state.lastTurnError = null;
        renderTurnaround();
      });
    } else {
      liveBox.hidden = true;
    }
  }

  const turnStageEl = $('#turnComparatorMount .p1-stage');
  turnStageEl?.querySelectorAll('.turn-viewport-busy').forEach((el) => el.remove());
  if (activeJob && activeViewId === curSpec.id && turnStageEl) {
    const elapsedSec = Math.max(1, Math.round((Date.now() - (activeJob._startedAt || Date.now())) / 1000));
    turnStageEl.insertAdjacentHTML(
      'beforeend',
      `<div class="turn-viewport-busy"><span class="spinner spinner-xs"></span><span>Rendering ${escapeHtml(curSpec.short_label)}… ${elapsedSec}s</span></div>`
    );
  }
  renderTurnQueueInline();

  const grid = $('#turnGrid');
  grid.innerHTML = '';
  for (const v of views) {
    const vgid = slots[v.id];
    const vrec = vgid ? getGen(vgid) : null;
    const isNowRendering = Boolean(activeJob && activeViewId === v.id);
    const isQueued = !isNowRendering && pendingViews.has(v.id);
    const tile = document.createElement('div');
    tile.className = `turn-tile ${v.id === state.activeTurnView ? 'active' : ''} ${isNowRendering ? 'is-rendering' : ''}`;
    tile.tabIndex = 0;
    tile.setAttribute('role', 'button');
    let qcBadge = `<span class="qc-dot wait" data-tip="Wave ${v.wave} angle — not rendered yet">Wave ${v.wave}</span>`;
    if (isNowRendering) {
      qcBadge = '<span class="qc-dot wait">Rendering…</span>';
    } else if (vrec?.qc) {
      const m = formatTurnaroundMetricBadge(vrec.qc);
      if (m) {
        qcBadge = `<span class="qc-dot ${m.cls}" tabindex="0" data-tip="${escapeHtml(m.tip)}" data-tip-detail="${escapeHtml(m.detail)}">${escapeHtml(m.label)}</span>`;
      } else {
        qcBadge = '<span class="qc-dot pass">Ready</span>';
      }
    } else if (vrec) {
      qcBadge = '<span class="qc-dot pass">Ready</span>';
    }
    const busyOverlay = isNowRendering
      ? '<div class="turn-tile-overlay"><span class="spinner"></span><span>Rendering…</span></div>'
      : (isQueued ? '<div class="turn-tile-overlay"><span>Queued</span></div>' : '');
    tile.innerHTML = `
      <div class="turn-tile-img">
        ${vrec
          ? `<img src="${fileUrl(proj.id, vrec.image_relpath)}" alt="${v.label}" loading="lazy">${sfwBarsHtml(vrec)}`
          : `<img class="ghost-guide" src="${guideUrl('mono', v.id)}" alt="${v.label} guide" loading="lazy">`
        }
        ${busyOverlay}
      </div>
      <div class="turn-tile-foot">
        <strong>${v.short_label}</strong>
        ${qcBadge}
      </div>
    `;
    tile.addEventListener('click', () => {
      state.activeTurnView = v.id;
      syncStudioUrl({ push: false });
      renderTurnaround();
      if ($('#turnCompiledDetails').open) refreshTurnCompiledPrompt();
    });
    grid.appendChild(tile);
  }
}

function renderHandoff() {
  const proj = state.project;
  if (!proj || !state.bootstrap) return;
  const slots = proj.turnaround_slots || {};
  const maps = proj.turnaround_maps || {};
  const viewsDone = Object.keys(slots).length;
  const mapsDone = Object.keys(maps).length;

  $('#handoffViewCount').textContent = `${viewsDone}/10 views`;

  const checks = [
    { label: 'Locked Hero Front', ok: Boolean(proj.hero_front_id), detail: proj.hero_front_id ? 'Locked' : 'Lock in High-Res →', jump: 'confirm' },
    { label: 'Wardrobe & Hair Looks', ok: proj.looks.length > 0, detail: `${proj.looks.length} look(s)`, jump: 'wardrobe' },
    { label: '10-Point Turnaround Sheet', ok: viewsDone === 10, detail: viewsDone === 10 ? '10/10 ready' : `${viewsDone}/10 · Finish →`, jump: 'turnaround' },
    { label: 'Normal & Depth Maps', ok: mapsDone >= 4, detail: mapsDone >= 4 ? `${mapsDone}/10 mapped` : `${mapsDone}/10 · Predict →`, jump: 'turnaround' },
  ];

  $('#handoffChecklist').innerHTML = checks.map((c) => `
    <div class="check-item ${c.ok ? 'done' : ''}">
      <span>${c.ok ? '✓' : '○'} ${c.label}</span>
      ${c.ok
        ? `<span class="mini-badge ok">${c.detail}</span>`
        : `<button type="button" class="btn btn-sm" data-handoff-jump="${c.jump}">${c.detail}</button>`
      }
    </div>
  `).join('');
  for (const b of $$('[data-handoff-jump]')) {
    b.addEventListener('click', () => switchStage(b.dataset.handoffJump));
  }

  const strip = $('#handoffStrip');
  strip.innerHTML = '';
  for (const v of state.bootstrap.views_10) {
    const gid = slots[v.id];
    const rec = gid ? getGen(gid) : null;
    const slot = document.createElement('div');
    slot.className = 'handoff-strip-slot';
    slot.innerHTML = `
      ${rec ? `<img src="${fileUrl(proj.id, rec.image_relpath)}" alt="${v.label}">` : `<img style="opacity:0.2" src="${guideUrl('mono', v.id)}" alt="">`}
      <span>${v.short_label}</span>
    `;
    strip.appendChild(slot);
  }
}

// ---------- Navigation Helpers ----------

function switchStage(stage, { pushUrl = true } = {}) {
  if (stage === 'confirm') stage = 'explore';
  if (stage === 'handoff') stage = 'overview';
  state.stage = stage;
  if (stage !== 'explore') {
    state.activeCandidateId = null;
  }
  syncStudioUrl({ push: pushUrl });
  updateStageLayout();
  renderHeaderAndRail();
  if (stage === 'overview') renderOverview();
  if (stage === 'explore') {
    renderExplore();
    if (state.activeCandidateId) renderWorkbench();
  }
  if (stage === 'confirm') renderConfirm();
  if (stage === 'wardrobe') renderWardrobe();
  if (stage === 'sheets') sheetsPage?.show();
  if (stage === 'turnaround') renderTurnaround();
  if (stage === 'sculpt') sculptController?.render?.();
  if (stage === 'handoff') renderHandoff();
  if ($('#compiledDetails')?.open) refreshCompiledPrompt();
}

function openCastingToolsDrawer(tab = 'dna') {
  const drawer = $('#castingToolsDrawer');
  if (!drawer) return;
  switchCastingToolsTab(tab);
  openManagedOverlay(drawer);
}

function closeCastingToolsDrawer() {
  closeManagedOverlay($('#castingToolsDrawer'));
}

function switchCastingToolsTab(tab = 'dna') {
  for (const t of $$('[data-tools-tab]')) {
    t.classList.toggle('active', t.dataset.toolsTab === tab);
  }
  const dna = $('#railDna');
  const refs = $('#railRefs');
  const adv = $('#railAdvanced');
  if (dna) dna.hidden = tab !== 'dna';
  if (refs) refs.hidden = tab !== 'refs';
  if (adv) adv.hidden = tab !== 'advanced';
  if (tab === 'advanced' && $('#compiledDetails')?.open) refreshCompiledPrompt();
}

function switchRailTab(target) {
  openCastingToolsDrawer(target === 'refs' ? 'refs' : (target === 'dna' ? 'dna' : 'advanced'));
}

// ---------- Generation & Job Polling ----------

async function runGeneration(payload) {
  await flushProjectSave();
  const proj = state.project;
  if (!proj) return;
  state.lastJobError = null;
  if (payload.stage === 'turnaround') state.lastTurnError = null;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(proj.id)}/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const activeRefKey = (proj.references || []).filter((r) => r.enabled).map((r) => r.id).sort().join(',');
    watchJob(res.job, {
      framing: payload.framing || state.framing,
      views: payload.views || null,
      prompt: payload.custom_positive !== undefined ? payload.custom_positive : (proj.positive_template || ''),
      refKey: activeRefKey,
      parentId: payload.parent_id || '',
    });
    refreshJobsQueue({ quiet: true });
    const n = payload.count || payload.views?.length || 1;
    toast(
      state.activeJobs.length > 1
        ? `Queued ${n} more image(s)`
        : `Started rendering ${n} ${payload.stage === 'turnaround' ? 'turnaround view' : 'image'}${n === 1 ? '' : 's'}…`,
      'ok'
    );
    return res.job;
  } catch (err) {
    state.lastJobError = err.message;
    if (payload.stage === 'turnaround') {
      state.lastTurnError = err.message;
      renderTurnaround();
    } else {
      renderExplore();
    }
    toast(err.message, 'err');
    return null;
  }
}

function syncActiveJobState() {
  state.activeJob = state.activeJobs[0] || null;
  state.activeJobId = state.activeJob?.id || null;
  updateQueueTopPill();
  if (state.activeJobs.length > 0) {
    updateJobBanner();
  } else {
    setTimeout(() => {
      if (state.activeJobs.length === 0) $('#jobBanner').hidden = true;
    }, 1200);
  }
  if ($('#queueModal') && !$('#queueModal').hidden) {
    renderQueueDrawer();
  }
}

async function refreshJobsQueue({ quiet = true } = {}) {
  try {
    const data = await api('/api/jobs');
    state.allJobs = data.jobs || [];
    // Keep activeJobs synced with server-ordered running/queued jobs
    const activeById = new Map(state.activeJobs.map((j) => [j.id, j]));
    for (const srvJob of state.allJobs) {
      if (srvJob.status === 'running' || srvJob.status === 'queued') {
        const existing = activeById.get(srvJob.id);
        if (existing) {
          Object.assign(existing, srvJob);
        } else {
          watchJob(srvJob, { framing: srvJob.framing || (srvJob.stage === 'turnaround' ? 'full_body' : state.framing) });
        }
      }
    }
    // Remove cancelled/finished jobs from activeJobs immediately
    const liveIds = new Set(state.allJobs.filter((j) => j.status === 'running' || j.status === 'queued').map((j) => j.id));
    state.activeJobs = state.activeJobs.filter((j) => liveIds.has(j.id));
    syncActiveJobState();
    renderTurnQueueInline();
    if ($('#queueModal') && !$('#queueModal').hidden) {
      renderQueueDrawer();
    }
  } catch (err) {
    if (!quiet) toast(`Queue: ${err.message}`, 'err');
  }
}

function updateQueueTopPill() {
  const pill = $('#queueTopPill');
  const dot = $('#queueTopDot');
  const lbl = $('#queueTopLabel');
  if (!pill || !dot || !lbl) return;
  const active = state.allJobs.filter((j) => j.status === 'running' || j.status === 'queued');
  const pendingItems = active.reduce(
    (sum, j) => sum + ((j.items || []).filter((it) => it.status === 'running' || it.status === 'queued').length || Math.max(0, (j.total || 0) - (j.completed || 0))),
    0
  );
  if (pendingItems > 0) {
    dot.className = 'status-dot warn';
    lbl.textContent = `Queue · ${pendingItems}`;
    pill.classList.add('burning');
  } else {
    dot.className = 'status-dot';
    lbl.textContent = 'Queue';
    pill.classList.remove('burning');
  }
}

async function moveQueueItem(jobId, itemId, delta) {
  const job = state.allJobs.find((j) => j.id === jobId) || state.activeJobs.find((j) => j.id === jobId);
  if (!job) return;
  const queued = (job.items || []).filter((it) => it.status === 'queued');
  const idx = queued.findIndex((it) => it.id === itemId);
  const nextIdx = idx + delta;
  if (idx < 0 || nextIdx < 0 || nextIdx >= queued.length) return;
  const ids = queued.map((it) => it.id);
  [ids[idx], ids[nextIdx]] = [ids[nextIdx], ids[idx]];
  try {
    await api(`/api/jobs/${encodeURIComponent(jobId)}/reorder`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ item_ids: ids }),
    });
    await refreshJobsQueue();
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function removeQueueItem(jobId, itemId) {
  try {
    await api(`/api/jobs/${encodeURIComponent(jobId)}/items/${encodeURIComponent(itemId)}`, { method: 'DELETE' });
    toast('Removed item from queue', 'ok');
    await refreshJobsQueue();
    if (state.stage === 'turnaround') renderTurnaround();
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function moveQueuedJob(jobId, delta) {
  const queuedJobs = state.allJobs.filter((j) => j.status === 'queued');
  const idx = queuedJobs.findIndex((j) => j.id === jobId);
  const nextIdx = idx + delta;
  if (idx < 0 || nextIdx < 0 || nextIdx >= queuedJobs.length) return;
  const ids = queuedJobs.map((j) => j.id);
  [ids[idx], ids[nextIdx]] = [ids[nextIdx], ids[idx]];
  try {
    await api('/api/jobs/reorder', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job_ids: ids }),
    });
    await refreshJobsQueue();
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function cancelQueueJob(jobId) {
  try {
    await api(`/api/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' });
    toast('Cancelled render job', 'ok');
    await refreshJobsQueue();
    if (state.stage === 'turnaround') renderTurnaround();
  } catch (err) {
    toast(err.message, 'err');
  }
}

function renderTurnQueueInline() {
  const list = $('#turnQueueInlineList');
  const badge = $('#turnQueueCountBadge');
  if (!list || !badge) return;
  const activeJobs = (state.allJobs.length ? state.allJobs : state.activeJobs).filter(
    (j) => j.status === 'running' || j.status === 'queued'
  );
  const flatItems = [];
  for (const job of activeJobs) {
    const items = (job.items || []).filter((it) => it.status === 'running' || it.status === 'queued');
    const queuedItems = items.filter((it) => it.status === 'queued');
    for (const it of items) {
      flatItems.push({
        job,
        item: it,
        queuedIdx: queuedItems.findIndex((q) => q.id === it.id),
        queuedCount: queuedItems.length,
      });
    }
  }
  badge.textContent = String(flatItems.length);
  badge.className = `mini-badge ${flatItems.length > 0 ? 'accent' : ''}`;
  if (!flatItems.length) {
    list.innerHTML = '<div class="muted-xs">No active or queued renders.</div>';
    return;
  }
  const visible = flatItems.slice(0, 6);
  list.innerHTML = visible.map(({ job, item, queuedIdx, queuedCount }) => {
    const isRun = item.status === 'running';
    const controls = isRun
      ? `<button type="button" class="queue-mini-btn is-danger" data-q-cancel-job="${job.id}" title="Cancel active job">Stop</button>`
      : `
        <button type="button" class="queue-mini-btn" data-q-move-up="${job.id}|${item.id}" ${queuedIdx <= 0 ? 'disabled' : ''} title="Move earlier">↑</button>
        <button type="button" class="queue-mini-btn" data-q-move-dn="${job.id}|${item.id}" ${queuedIdx >= queuedCount - 1 ? 'disabled' : ''} title="Move later">↓</button>
        <button type="button" class="queue-mini-btn is-danger" data-q-rm-item="${job.id}|${item.id}" title="Remove from queue">✕</button>
      `;
    return `
      <div class="queue-item-row ${isRun ? 'is-running' : ''}">
        <span class="queue-item-label">
          ${isRun ? '<span class="spinner"></span>' : '<span class="muted-xs">○</span>'}
          <span>${escapeHtml(item.label || item.view)}</span>
        </span>
        <span class="queue-item-actions">${controls}</span>
      </div>
    `;
  }).join('') + (flatItems.length > visible.length
    ? `<button type="button" class="link-btn" id="turnQueueMoreBtn">+ ${flatItems.length - visible.length} more in queue →</button>`
    : '');

  bindQueueActionButtons(list);
  list.querySelector('#turnQueueMoreBtn')?.addEventListener('click', openQueueDrawer);
}

function renderQueueDrawer() {
  const container = $('#queueDrawerList');
  const sub = $('#queueDrawerSub');
  if (!container) return;
  const jobs = state.allJobs || [];
  const active = jobs.filter((j) => j.status === 'running' || j.status === 'queued');
  const queuedOnly = jobs.filter((j) => j.status === 'queued');
  const finished = jobs.filter((j) => j.status !== 'running' && j.status !== 'queued');
  if (sub) {
    sub.textContent = active.length
      ? `${active.length} active/queued batch${active.length === 1 ? '' : 'es'} · use ↑↓ to reorder or ✕ to remove`
      : 'Queue is idle · new renders appear here automatically';
  }
  if (!jobs.length) {
    container.innerHTML = '<div class="muted-xs">Queue is empty. Start a render from 1 · Casting, 2 · Looks, or 3 · Turnaround.</div>';
    return;
  }

  const renderJobCard = (job) => {
    const isRunning = job.status === 'running';
    const isQueued = job.status === 'queued';
    const qBatchIdx = queuedOnly.findIndex((q) => q.id === job.id);
    const items = job.items || [];
    const queuedItems = items.filter((it) => it.status === 'queued');
    const provLabel = job.provider === 'minimax_h3' ? 'MiniMax H3' : (job.provider === 'nano_banana' ? 'Nano Banana 3' : job.provider);
    const batchControls = isRunning
      ? `<button type="button" class="queue-mini-btn is-danger" data-q-cancel-job="${job.id}">Cancel Batch</button>`
      : (isQueued
        ? `
          <button type="button" class="queue-mini-btn" data-q-job-up="${job.id}" ${qBatchIdx <= 0 ? 'disabled' : ''} title="Move batch earlier">↑</button>
          <button type="button" class="queue-mini-btn" data-q-job-dn="${job.id}" ${qBatchIdx >= queuedOnly.length - 1 ? 'disabled' : ''} title="Move batch later">↓</button>
          <button type="button" class="queue-mini-btn is-danger" data-q-cancel-job="${job.id}">Remove</button>
        `
        : `<span class="mini-badge ${job.status === 'done' ? 'ok' : (job.status === 'error' ? 'warn' : '')}">${escapeHtml(job.status)}</span>`);

    const itemsHtml = items.map((it) => {
      const qi = queuedItems.findIndex((q) => q.id === it.id);
      const isItRun = it.status === 'running';
      const isItQ = it.status === 'queued';
      const icon = isItRun ? '<span class="spinner"></span>' : (it.status === 'done' ? '✓' : (it.status === 'error' ? '✗' : (it.status === 'cancelled' ? '—' : '○')));
      const rowBtns = isItQ
        ? `
          <button type="button" class="queue-mini-btn" data-q-move-up="${job.id}|${it.id}" ${qi <= 0 ? 'disabled' : ''} title="Move up">↑</button>
          <button type="button" class="queue-mini-btn" data-q-move-dn="${job.id}|${it.id}" ${qi >= queuedItems.length - 1 ? 'disabled' : ''} title="Move down">↓</button>
          <button type="button" class="queue-mini-btn is-danger" data-q-rm-item="${job.id}|${it.id}" title="Remove from batch">✕</button>
        `
        : `<span class="muted-xs mono">${escapeHtml(it.status)}</span>`;
      return `
        <div class="queue-item-row is-${it.status}">
          <span class="queue-item-label">${icon} <span>${escapeHtml(it.label || it.view)}</span></span>
          <span class="queue-item-actions">${rowBtns}</span>
        </div>
      `;
    }).join('');

    return `
      <div class="queue-job-card ${isRunning ? 'is-running' : ''}">
        <div class="queue-job-head">
          <div>
            <div class="queue-job-title">
              ${isRunning ? '<span class="spinner"></span>' : ''}
              <span>${escapeHtml(job.character_title || job.character_id)} · ${escapeHtml(job.stage)}</span>
            </div>
            <div class="muted-xs mono">${escapeHtml(provLabel)}${job.quality_tier ? ` · ${escapeHtml(job.quality_tier)}` : ''} · ${job.completed || 0}/${job.total || items.length} · ${escapeHtml(job.progress_detail || job.status)}</div>
          </div>
          <div class="queue-item-actions">${batchControls}</div>
        </div>
        ${itemsHtml ? `<div class="queue-job-items">${itemsHtml}</div>` : ''}
      </div>
    `;
  };

  let html = '';
  if (active.length) {
    html += `<div class="section-kicker">ACTIVE &amp; UPCOMING (${active.length})</div>` + active.map(renderJobCard).join('');
  } else {
    html += '<div class="muted-xs">No active or queued renders right now.</div>';
  }
  if (finished.length) {
    html += `<div class="section-kicker" style="margin-top:8px;">RECENT HISTORY (${finished.length})</div>` + finished.map(renderJobCard).join('');
  }
  container.innerHTML = html;
  bindQueueActionButtons(container);
}

function bindQueueActionButtons(root) {
  for (const b of root.querySelectorAll('[data-q-move-up]')) {
    b.addEventListener('click', () => {
      const [jid, iid] = b.dataset.qMoveUp.split('|');
      moveQueueItem(jid, iid, -1);
    });
  }
  for (const b of root.querySelectorAll('[data-q-move-dn]')) {
    b.addEventListener('click', () => {
      const [jid, iid] = b.dataset.qMoveDn.split('|');
      moveQueueItem(jid, iid, 1);
    });
  }
  for (const b of root.querySelectorAll('[data-q-rm-item]')) {
    b.addEventListener('click', () => {
      const [jid, iid] = b.dataset.qRmItem.split('|');
      removeQueueItem(jid, iid);
    });
  }
  for (const b of root.querySelectorAll('[data-q-job-up]')) {
    b.addEventListener('click', () => moveQueuedJob(b.dataset.qJobUp, -1));
  }
  for (const b of root.querySelectorAll('[data-q-job-dn]')) {
    b.addEventListener('click', () => moveQueuedJob(b.dataset.qJobDn, 1));
  }
  for (const b of root.querySelectorAll('[data-q-cancel-job]')) {
    b.addEventListener('click', () => cancelQueueJob(b.dataset.qCancelJob));
  }
}

async function openQueueDrawer() {
  openManagedOverlay($('#queueModal'));
  await refreshJobsQueue({ quiet: false });
  clearInterval(state.queuePollTimer);
  state.queuePollTimer = setInterval(() => {
    if ($('#queueModal').hidden) {
      clearInterval(state.queuePollTimer);
      return;
    }
    refreshJobsQueue({ quiet: true });
  }, 1500);
}

function closeQueueDrawer() {
  closeManagedOverlay($('#queueModal'));
  clearInterval(state.queuePollTimer);
}

async function resumeRunningJobs() {
  await refreshJobsQueue({ quiet: true });
}

function watchJob(initialJob, { framing = 'full_body', views = null, prompt = undefined, refKey = undefined, parentId = '' } = {}) {
  const parsedStart = initialJob.created_at ? Date.parse(initialJob.created_at) : NaN;
  const startedAt = Number.isFinite(parsedStart) ? parsedStart : Date.now();
  const initialItemStart = (initialJob.completed || 0) > 0 ? Date.now() : startedAt;
  const entry = {
    ...initialJob,
    _startedAt: startedAt,
    _itemStartedAt: initialItemStart,
    _lastItemId: initialJob.current_item_id || null,
    _framing: framing,
    _views: views,
    _prompt: prompt,
    _refKey: refKey,
    _parentId: parentId || initialJob.parent_id || '',
  };
  state.activeJobs.push(entry);
  syncActiveJobState();
  let lastCompleted = initialJob.completed || 0;
  renderHeaderAndRail();
  renderExplore();
  if (initialJob.stage === 'turnaround' || initialJob.stage === 'maps') renderTurnaround();

  const timer = setInterval(async () => {
    try {
      const { job } = await api(`/api/jobs/${encodeURIComponent(initialJob.id)}`);
      const idx = state.activeJobs.findIndex((j) => j.id === initialJob.id);
      if (idx >= 0) {
        const prev = state.activeJobs[idx];
        const itemChanged = job.current_item_id && job.current_item_id !== prev._lastItemId;
        state.activeJobs[idx] = {
          ...job,
          _startedAt: startedAt,
          _itemStartedAt: itemChanged ? Date.now() : (prev._itemStartedAt || initialItemStart),
          _lastItemId: job.current_item_id || prev._lastItemId,
          _framing: framing,
          _views: views,
          _prompt: prompt,
          _refKey: refKey,
          _parentId: parentId || job.parent_id || prev._parentId || '',
        };
      }
      syncActiveJobState();

      // Surface any per-item errors immediately (don't wait for the entire batch to finish!)
      if (job.errors?.length) {
        state.lastJobError = job.errors.join(' · ');
        state.lastJobErrorObj = job.error_items?.[job.error_items.length - 1] || { summary: state.lastJobError, action: 'retry', detail: '' };
      }

      // Stream newly finished images onto the canvas immediately as each one completes!
      if ((job.completed || 0) > lastCompleted && job.status !== 'done' && job.status !== 'error') {
        lastCompleted = job.completed;
        // Reset per-image timer for the next card in the batch
        const curIdx = state.activeJobs.findIndex((j) => j.id === initialJob.id);
        if (curIdx >= 0) state.activeJobs[curIdx]._itemStartedAt = Date.now();
        if (state.project && state.project.id === job.character_id) {
          state.project = await api(`/api/projects/${encodeURIComponent(state.project.id)}`);
          renderAll();
        }
      } else if (state.stage === 'explore') {
        // Update active card status text in place so CSS spinner & pulse never reset or jump!
        const curEntry = state.activeJobs.find((j) => j.id === initialJob.id);
        const itemStart = curEntry?._itemStartedAt || startedAt;
        const elapsedSec = Math.max(1, Math.round((Date.now() - itemStart) / 1000));
        const activeCardWrap = document.querySelector(`[data-active-job-card="${job.id}"]`);
        const activeCard = activeCardWrap?.querySelector('.roll-skeleton-sub');
        if (activeCard) {
          const cleanDetail = (job.progress_detail || '').replace(/Rendering on \d+\s+/i, 'Rendering on ');
          const provName = job.provider === 'minimax_h3' ? 'MiniMax H3' : (job.provider === 'nano_banana' ? 'Nano Banana 3' : job.provider);
          const frameTag = framing === 'portrait' ? 'Portrait' : 'Full Body';
          activeCard.textContent = cleanDetail ? `${cleanDetail}\n${elapsedSec}s elapsed` : `${frameTag} · ${provName}\n${elapsedSec}s elapsed`;
          const isHighVram = /critical|99\.\d%|100%/i.test(cleanDetail);
          const isSlow = isHighVram || elapsedSec >= 95;
          activeCardWrap.classList.toggle('is-stalled', isSlow);
          const unstickBtn = activeCardWrap.querySelector('[data-card-unstick]');
          if (unstickBtn) unstickBtn.hidden = !isSlow;
        }
        const activePairCard = document.querySelector(`[data-active-pair-job="${job.id}"]`);
        const pairTxt = activePairCard?.querySelector('.pair-pending-text');
        if (pairTxt) {
          const lbl = activePairCard.dataset.pairTargetLabel || 'Pair';
          pairTxt.textContent = `${lbl} rendering · ${elapsedSec}s`;
        }
      } else if (state.stage === 'turnaround') {
        renderHeaderAndRail();
        renderTurnaround();
      }

      if (job.status === 'done' || job.status === 'error' || job.status === 'cancelled') {
        clearInterval(timer);
        state.activeJobs = state.activeJobs.filter((j) => j.id !== initialJob.id);
        syncActiveJobState();
        refreshJobsQueue({ quiet: true });
        if (job.errors?.length) {
          state.lastJobError = job.errors.join(' · ');
          state.lastJobErrorObj = job.error_items?.[0] || { summary: state.lastJobError, action: 'retry', detail: '' };
          if (job.stage === 'turnaround' || job.stage === 'maps') {
            state.lastTurnError = state.lastJobError;
          }
        }
        if (state.project && state.project.id === job.character_id) {
          state.project = await api(`/api/projects/${encodeURIComponent(state.project.id)}`);
        }
        await refreshProjectsList();
        if (job.generated_ids?.length) {
          state.selectedGenId = job.generated_ids[job.generated_ids.length - 1];
          const thrId = state.pendingThreadByJobId.get(initialJob.id);
          if (thrId) {
            state.pendingThreadByJobId.delete(initialJob.id);
            threadsStudio?.registerGeneratedStep(thrId, state.selectedGenId);
          }
          toast(`Generated ${job.generated_ids.length} image(s)`, 'ok');
        }
        if (job.errors?.length && job.stage !== 'sheets') { // the Sheets page says it itself
          toast(`Error: ${job.errors[0]}`, 'err');
        }
        renderAll();
      }
    } catch (err) {
      clearInterval(timer);
      state.activeJobs = state.activeJobs.filter((j) => j.id !== initialJob.id);
      syncActiveJobState();
      state.lastJobError = `Lost connection to generation job (${err.message}). If the server restarted, please retry your roll.`;
      renderAll();
      toast(err.message, 'err');
    }
  }, 1000);
}

function updateJobBanner() {
  const jobs = state.activeJobs || [];
  if (!jobs.length) return;
  const banner = $('#jobBanner');
  banner.hidden = false;
  const primary = jobs[0];
  const totalAll = jobs.reduce((a, j) => a + (j.total || 0), 0);
  const doneAll = jobs.reduce((a, j) => a + (j.completed || 0), 0);
  const elapsed = Math.max(1, Math.round((Date.now() - (primary._startedAt || Date.now())) / 1000));
  const pct = totalAll ? Math.max(8, Math.round((doneAll / totalAll) * 100)) : 20;
  const provLabel = primary.provider === 'minimax_h3' ? 'MiniMax H3' : (primary.provider === 'nano_banana' ? 'Nano Banana 3' : primary.provider);
  const queueSuffix = jobs.length > 1 ? ` · ${jobs.length} batches queued` : '';
  $('#jobBannerTitle').textContent = `Generating · ${provLabel}${queueSuffix}`;
  $('#jobBannerDetail').textContent = primary.progress_detail
    ? `${primary.progress_detail} (${doneAll}/${totalAll}) · ${elapsed}s`
    : (primary.current_view
      ? `Rendering ${primary.current_view} (${doneAll}/${totalAll}) · ${elapsed}s`
      : `Completed ${doneAll}/${totalAll} · ${elapsed}s`);
  $('#jobProgressFill').style.width = `${pct}%`;
}

async function patchGeneration(genId, patch) {
  state.project = await api(`/api/projects/${encodeURIComponent(state.project.id)}/generations/${encodeURIComponent(genId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  });
  renderAll();
  resumeRunningJobs();
}

async function refreshCompiledPrompt() {
  if (!state.project) return;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/compile-prompt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        stage: state.stage === 'confirm' ? 'confirm' : 'explore',
        framing: state.framing,
        view_id: 'front',
        provider_id: state.project.active_provider,
        look_id: state.project.active_look_id,
        pose_preset: state.project.active_pose,
        coverage_mode: 'clothed_turnaround',
        custom_positive: $('#positiveInput').value,
        custom_negative: $('#negativeInput').value,
        use_pose_guide: $('#usePoseGuideToggle').checked,
        include_studio_wear: $('#studioWearToggle')?.checked ?? true,
      }),
    });
    $('#compiledText').textContent = res.positive + (res.negative ? `\n\n[NEGATIVE]\n${res.negative}` : '');
    $('#compiledWarnings').textContent = (res.warnings || []).join(' ');
    $('#compiledBindings').innerHTML = renderFriendlyBindingsHtml(res.reference_bindings, {
      project: state.project,
      fileUrlFn: fileUrl,
      guideUrlFn: guideUrl,
    });
  } catch (err) {
    $('#compiledText').textContent = `Preview error: ${err.message}`;
  }
}

async function refreshTurnCompiledPrompt() {
  if (!state.project) return;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/compile-prompt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        stage: 'turnaround',
        framing: 'full_body',
        view_id: state.activeTurnView,
        provider_id: state.project.active_provider,
        look_id: state.project.active_look_id,
        pose_preset: state.project.active_pose,
        coverage_mode: state.project.active_coverage,
        use_pose_guide: true,
      }),
    });
    $('#turnCompiledText').textContent = res.positive + (res.negative ? `\n\n[NEGATIVE]\n${res.negative}` : '');
    $('#turnCompiledBindings').innerHTML = renderFriendlyBindingsHtml(res.reference_bindings, {
      project: state.project,
      fileUrlFn: fileUrl,
      guideUrlFn: guideUrl,
      viewId: state.activeTurnView,
    });
  } catch (err) {
    $('#turnCompiledText').textContent = `Preview error: ${err.message}`;
  }
}

// ---------- Modals & RunPod Control Center ----------

function getInspectableRolls() {
  const proj = state.project;
  if (!proj) return [];
  // Match the exact visual order currently rendered in #exploreGrid (respecting Grouped vs Flat order!)
  const domCards = $$('#exploreGrid [data-inspect]');
  if (domCards.length > 0) {
    const out = [];
    for (const el of domCards) {
      const g = getGen(el.dataset.inspect);
      if (g) out.push(g);
    }
    if (out.length > 0) return out;
  }
  let groups = buildExploreRollGroups(proj);
  if (state.exploreFilter === 'starred') groups = groups.filter((grp) => grp.sfw?.starred || grp.nsfw?.starred);
  else if (state.exploreFilter === 'portrait') groups = groups.filter((grp) => grp.active.framing === 'portrait');
  else if (state.exploreFilter === 'full_body') groups = groups.filter((grp) => grp.active.framing === 'full_body');
  return groups.map((grp) => grp.active);
}

function stepInspectRoll(dir) {
  const list = getInspectableRolls();
  if (!list.length) return;
  const idx = list.findIndex((g) => g.id === state.inspectGenId);
  if (idx < 0) return;
  const nextIdx = (idx + dir + list.length) % list.length;
  openInspectModal(list[nextIdx].id, { preserveZoom: true });
}

function applyInspectTransform() {
  const stage = $('#inspectImgStage');
  if (stage) {
    stage.style.transform = `translate(${state.inspectPan.x}px, ${state.inspectPan.y}px) scale(${state.inspectZoom})`;
  }
  const pill = $('#inspectZoomResetBtn');
  if (pill) {
    pill.textContent = `${state.inspectZoom.toFixed(1)}×`;
  }
}

function resetInspectZoom() {
  state.inspectZoom = 1;
  state.inspectPan = { x: 0, y: 0 };
  applyInspectTransform();
}

function openInspectModal(genId, { preserveZoom = false } = {}) {
  const g = getGen(genId);
  if (!g) return;
  state.inspectGenId = genId;
  if (!preserveZoom) resetInspectZoom();
  else applyInspectTransform();
  const list = getInspectableRolls();
  const idx = list.findIndex((x) => x.id === genId);
  $('#inspectPosBadge').textContent = idx >= 0 ? `${idx + 1} / ${list.length}` : '1 / 1';
  $('#inspectPrevBtn').disabled = list.length <= 1;
  $('#inspectNextBtn').disabled = list.length <= 1;

  $('#inspectTitle').textContent = `${g.stage.toUpperCase()} · ${g.view}`;
  $('#inspectMeta').textContent = `${g.width}×${g.height} · ${g.provider} · Seed ${g.seed} · ${g.duration_s}s`;
  $('#inspectImg').src = fileUrl(state.project.id, g.image_relpath);
  const stage = $('#inspectImgStage');
  stage.querySelectorAll('.sfw-bars').forEach((el) => el.remove());
  if (isSensitiveGen(g)) stage.insertAdjacentHTML('beforeend', sfwBarsHtml(g));

  // Populate interactive Seed & Prompt editor
  $('#inspectSeedInput').value = g.seed;
  const isLocked = Boolean(state.project.seed_locked && Number(state.project.seed) === Number(g.seed));
  const lockBtn = $('#inspectSeedLockToggle');
  lockBtn.textContent = isLocked ? '🔒' : '🎲';
  lockBtn.classList.toggle('locked', isLocked);
  // Never fall back to current project.positive_template — always show THIS roll's actual prompt!
  let editablePrompt = (g.prompt || '').trim();
  let fromVariables = false;
  if (!editablePrompt && g.compiled_prompt) {
    fromVariables = true;
    const paras = g.compiled_prompt.split(/\n\n+/).map((p) => p.trim()).filter(Boolean);
    const subjPara = paras.find((p) => !/^(The person in <Picture|<Picture \d+>|Match the|Align exact|Preserve the exact)/i.test(p)) || '';
    editablePrompt = subjPara
      .replace(/^Unretouched colour studio casting photograph of (<Subject 1>,\s*)?(a |an )?/i, '')
      .replace(/\.$/, '');
  }
  const promptEl = $('#inspectPromptEdit');
  promptEl.value = editablePrompt;
  promptEl.dataset.fromVariables = fromVariables ? '1' : '0';
  promptEl.dataset.initialPrompt = editablePrompt;

  $('#inspectPromptPre').textContent = g.compiled_prompt + (g.negative_prompt ? `\n\n[NEGATIVE]\n${g.negative_prompt}` : '');
  $('#inspectExtraMeta').innerHTML = `
    <div><strong>References:</strong> ${sentDetailHtml(g)}</div>
    <div><strong>Model:</strong> ${g.model} · <strong>Framing:</strong> ${g.framing}</div>
    <div><strong>Pose:</strong> ${g.pose_preset || '—'} · <strong>Quality:</strong> ${g.quality_tier} · <strong>Coverage:</strong> ${g.coverage_mode}</div>
    <div><strong>Guide:</strong> ${g.guide_used || 'None'} · <strong>Time:</strong> ${g.duration_s}s · <strong>SHA:</strong> <code>${g.sha256.slice(0, 14)}…</code></div>
  `;
  const inspectGrp = findPairGroupForGen(g.id);
  const isStarred = Boolean(inspectGrp ? (inspectGrp.sfw?.starred || inspectGrp.nsfw?.starred) : g.starred);
  $('#inspectStarBtn').textContent = isStarred ? '★ Starred' : '☆ Star';
  openManagedOverlay($('#inspectModal'));
}

async function openProvidersDrawer(defaultTab = 'runpod') {
  toggleModelPopover(false);
  switchDrawerTab(defaultTab);
  openManagedOverlay($('#providersModal'));
  await Promise.all([renderProvidersTab(), refreshRunpodOverview(), loadRunpodCatalog()]);
}

function switchDrawerTab(tab) {
  for (const b of $$('.drawer-tab')) b.classList.toggle('active', b.dataset.drawerTab === tab);
  $('#drawerTabRunpod').hidden = tab !== 'runpod';
  $('#drawerTabProviders').hidden = tab !== 'providers';
}

async function renderProvidersTab() {
  const data = await api('/api/providers');
  state.bootstrap.providers = data.providers;
  renderHeaderAndRail();
  const list = $('#providersList');
  list.innerHTML = '';

  for (const p of data.providers) {
    const isSel = state.project?.active_provider === p.id;
    const card = document.createElement('div');
    card.className = `provider-card ${isSel ? 'selected' : ''}`;
    const schemaFields = (p.extra_settings_schema || []).map((f) => {
      const cur = p.config?.[f.key] ?? f.default ?? '';
      if (f.type === 'select') {
        return `<label class="field-stack"><span>${f.label}</span><select class="select-clean" data-pconf="${p.id}:${f.key}">${f.options.map((o) => `<option value="${o}" ${o === cur ? 'selected' : ''}>${o}</option>`).join('')}</select></label>`;
      }
      return `<label class="field-stack"><span>${f.label}</span><input class="text-clean" type="${f.type === 'number' ? 'number' : 'text'}" step="${f.step || '1'}" value="${cur}" data-pconf="${p.id}:${f.key}"></label>`;
    }).join('');

    card.innerHTML = `
      <div class="row-between">
        <div>
          <strong>${p.name}</strong>
          <span class="muted-xs"> · ${p.vendor}</span>
        </div>
        <div style="display:flex;gap:6px;align-items:center;">
          <span class="mini-badge ${p.status?.ready ? 'ok' : 'warn'}">${p.status?.ready ? 'Ready' : 'Setup Needed'}</span>
          <button class="btn btn-sm ${isSel ? 'btn-primary' : 'btn-accent'}" data-select-prov="${p.id}">${isSel ? 'Active' : 'Use'}</button>
        </div>
      </div>
      <div class="muted-xs">${p.tagline}</div>
      <div class="muted-xs" style="color:${p.status?.ready ? 'var(--ok)' : 'var(--warn)'}">${p.status?.detail || ''}</div>
      ${schemaFields ? `<div class="provider-settings-grid">${schemaFields}</div>` : ''}
      ${schemaFields ? `<div style="display:flex;gap:6px;justify-content:flex-end;">
        ${p.id === 'minimax_h3' ? '<button class="btn btn-sm" data-goto-runpod-tab>Manage RunPod Pods →</button><button class="btn btn-sm" data-test-h3>Test Manual URL</button>' : ''}
        <button class="btn btn-sm btn-accent" data-save-prov="${p.id}">Save Settings</button>
      </div>` : ''}
    `;
    list.appendChild(card);
  }

  for (const b of $$('[data-select-prov]')) {
    b.addEventListener('click', async () => {
      await patchProject({ active_provider: b.dataset.selectProv });
      await renderProvidersTab();
      toast(`Switched model to ${b.dataset.selectProv}`, 'ok');
    });
  }

  for (const b of $$('[data-save-prov]')) {
    b.addEventListener('click', async () => {
      const pid = b.dataset.saveProv;
      const cfg = {};
      for (const inp of $$(`[data-pconf^="${pid}:"]`)) {
        const key = inp.dataset.pconf.split(':')[1];
        cfg[key] = inp.type === 'number' ? Number(inp.value) : inp.value;
      }
      await api(`/api/providers/${pid}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config: cfg }),
      });
      toast(`Saved ${pid} settings`, 'ok');
      await renderProvidersTab();
    });
  }

  const gotoRp = $('[data-goto-runpod-tab]');
  if (gotoRp) gotoRp.addEventListener('click', () => switchDrawerTab('runpod'));

  const testH3 = $('[data-test-h3]');
  if (testH3) {
    testH3.addEventListener('click', async () => {
      const ep = $(`[data-pconf="minimax_h3:endpoint_url"]`)?.value || '';
      const res = await api('/api/providers/minimax_h3/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config: { endpoint_url: ep } }),
      });
      toast(res.has_h3_node ? `MiniMax H3 Ready at ${ep}` : (res.note || res.error || 'Not reachable'), res.has_h3_node ? 'ok' : 'err');
    });
  }
}

async function loadRunpodCatalog() {
  if (state.runpodCatalog) {
    updateCostEstimate();
    return;
  }
  try {
    const cat = await api('/api/runpod/catalog');
    state.runpodCatalog = cat;
    const sel = $('#rpGpuSelect');
    sel.innerHTML = '';
    for (const g of cat.gpus || []) {
      const priceStr = g.secure_price_hr ? `$${g.secure_price_hr.toFixed(2)}/hr` : 'quote on launch';
      const apprTag = g.approval === 'explicit' ? ' · ⚠ Explicit Approval' : (g.approval === 'auto_burst' ? ' · 48MP Burst' : '');
      const opt = document.createElement('option');
      opt.value = g.id;
      opt.textContent = `${g.name} · ${priceStr}${apprTag}`;
      sel.appendChild(opt);
    }
    updateCostEstimate();
  } catch (err) {
    $('#rpCostEstimate').textContent = `Catalog error: ${err.message}`;
  }
}

function updateCostEstimate() {
  const gpuId = $('#rpGpuSelect').value;
  const leaseMin = Number($('#rpLeaseSelect').value) || 60;
  const diskGb = Number($('#rpDiskInput').value) || 180;
  const g = (state.runpodCatalog?.gpus || []).find((x) => x.id === gpuId);
  const diskHr = (diskGb * 0.10) / 720.0;
  if (g?.secure_price_hr) {
    const totalHr = g.secure_price_hr + diskHr;
    const maxLease = totalHr * (leaseMin / 60.0);
    $('#rpCostEstimate').textContent = `$${totalHr.toFixed(3)}/hr ($${g.secure_price_hr.toFixed(2)} GPU + $${diskHr.toFixed(3)} disk) · Max $${maxLease.toFixed(2)} for ${leaseMin}m`;
  } else {
    $('#rpCostEstimate').textContent = `${gpuId || 'GPU'} · ${diskGb} GB disk · ${leaseMin}m auto-stop lease`;
  }
}

async function refreshDiagnostics() {
  try {
    const data = await api('/api/diagnostics');
    const events = data.events || [];
    const badge = $('#rpDiagCountBadge');
    const list = $('#rpDiagList');
    if (badge) {
      const errCount = events.filter((e) => e.severity === 'error').length;
      badge.textContent = errCount > 0 ? `${errCount} error${errCount === 1 ? '' : 's'} · ${events.length} total` : `${events.length} event${events.length === 1 ? '' : 's'}`;
      badge.className = `mini-badge ${errCount > 0 ? 'warn' : ''}`;
    }
    if (!list) return;
    if (!events.length) {
      list.innerHTML = '<div class="muted-xs">No recent errors or pod events.</div>';
      return;
    }
    list.innerHTML = '';
    for (const ev of events.slice(0, 15)) {
      const row = document.createElement('div');
      row.className = `diag-item ${ev.severity === 'error' ? 'is-error' : (ev.severity === 'warn' ? 'is-warn' : '')}`;
      const ts = ev.timestamp ? new Date(ev.timestamp).toLocaleTimeString() : '';
      row.innerHTML = `
        <div class="diag-item-head">
          <span>${ev.source || 'studio'}${ev.code ? ` · ${ev.code}` : ''}</span>
          <span>${ts}</span>
        </div>
        <div>${ev.summary}</div>
      `;
      list.appendChild(row);
    }
    if (events[0]?.severity === 'error' && $('#rpDiagDetails')) {
      $('#rpDiagDetails').open = true;
    }
  } catch (_) {}
}

async function refreshRunpodOverview({ quiet = false } = {}) {
  try {
    const ov = await api('/api/runpod/overview');
    const wasBoot = state.wasBootstrapping;
    const isBoot = Boolean(ov.bootstrap?.active);
    state.wasBootstrapping = isBoot;
    state.runpodOverview = ov;

    // When H3 finishes booting (or connects), refresh provider readiness so Generate buttons unlock automatically!
    if ((wasBoot && !isBoot) || (ov.tunnel?.connected && !getProviderMeta('minimax_h3')?.status?.ready)) {
      const pdata = await api('/api/providers');
      if (state.bootstrap && pdata.providers) {
        state.bootstrap.providers = pdata.providers;
      }
      if (wasBoot && !isBoot && ov.tunnel?.connected) {
        toast('MiniMax H3 GPU is ready to generate!', 'ok');
      }
    }

    renderRunpodUI(ov);
    renderHeaderAndRail();
    if (!$('#providersModal').hidden) {
      refreshDiagnostics();
    }
    const fastPoll = isBoot || (ov.running_count > 0 && !$('#providersModal').hidden);
    const slowPoll = ov.running_count > 0;
    clearTimeout(state.runpodPollTimer);
    if (fastPoll) {
      state.runpodPollTimer = setTimeout(() => refreshRunpodOverview({ quiet: true }), 4000);
    } else if (slowPoll) {
      state.runpodPollTimer = setTimeout(() => refreshRunpodOverview({ quiet: true }), 15000);
    }
  } catch (err) {
    if (!quiet) toast(`RunPod: ${err.message}`, 'err');
  }
}

function renderRunpodUI(ov) {
  const topPill = $('#runpodTopPill');
  const topDot = $('#runpodTopDot');
  const topLabel = $('#runpodTopLabel');
  const tun = ov.tunnel || {};
  const boot = ov.bootstrap || {};
  const pods = ov.pods || [];
  const runningPod = pods.find((p) => p.status === 'RUNNING');
  const stoppedPod = pods.find((p) => p.actions?.includes('start'));
  const h3ProvReady = Boolean(getProviderMeta('minimax_h3')?.status?.ready);
  const isH3Connected = Boolean(tun.connected || h3ProvReady);

  if (!ov.configured) {
    topDot.className = 'status-dot';
    topLabel.textContent = 'Cloud GPU';
    topPill.classList.remove('burning');
  } else if (boot.active) {
    const phaseLabel = {
      waiting_ssh: 'Booting GPU',
      uploading: 'Preparing H3',
      downloading: 'Loading Model',
      starting_comfy: 'Starting Engine',
      connecting_tunnel: 'Connecting',
    }[boot.phase] || 'Starting H3';
    const es = Number(boot.elapsed_s || 0);
    const timeStr = es >= 60 ? `${Math.floor(es / 60)}m ${es % 60}s` : (es > 0 ? `${es}s` : '');
    topDot.className = 'status-dot warn';
    topLabel.textContent = timeStr ? `${phaseLabel} · ${timeStr}` : `${phaseLabel}…`;
    topPill.classList.add('burning');
  } else if (ov.running_count > 0) {
    const aso = ov.auto_shutoff || {};
    const idleRemMin = aso.idle_remaining_min;
    const hardRemMin = runningPod?.remaining_min;
    const soonestIdle = !aso.busy && idleRemMin != null && aso.idle_timeout_min > 0;
    const lowIdle = soonestIdle && idleRemMin <= 3;
    const lowHard = hardRemMin != null && hardRemMin <= 10;
    topDot.className = `status-dot ${isH3Connected ? (lowIdle || lowHard ? 'warn' : 'ready') : 'warn'}`;
    if (isH3Connected) {
      if (aso.busy) {
        topLabel.textContent = `H3 Ready · $${ov.active_hourly_usd.toFixed(2)}/hr`;
      } else if (soonestIdle && (hardRemMin == null || idleRemMin <= hardRemMin)) {
        topLabel.textContent = `H3 Ready · Idle off ${Math.max(1, Math.ceil(idleRemMin))}m`;
      } else if (hardRemMin != null) {
        topLabel.textContent = `H3 Ready · Off in ${Math.max(1, Math.ceil(hardRemMin))}m`;
      } else {
        topLabel.textContent = `H3 Ready · $${ov.active_hourly_usd.toFixed(2)}/hr`;
      }
    } else {
      topLabel.textContent = `GPU Running · $${ov.active_hourly_usd.toFixed(2)}/hr`;
    }
    topPill.classList.add('burning');
  } else {
    topDot.className = `status-dot ${ov.online ? 'ready' : ''}`;
    topLabel.textContent = ov.balance_usd != null ? `GPU Off · $${ov.balance_usd.toFixed(2)}` : 'GPU Off';
    topPill.classList.remove('burning');
  }

  $('#runpodConnNote').textContent = ov.note
    || (ov.online ? `RunPod connected · ${ov.running_count} active GPU${ov.running_count === 1 ? '' : 's'}` : (ov.errors?.[0] || 'RunPod offline'));
  $('#rpBalanceVal').textContent = ov.balance_usd != null ? `$${ov.balance_usd.toFixed(2)}` : '—';
  $('#rpBillingMode').textContent = ov.billing_mode || 'RunPod Account';

  const curBurn = Math.max(ov.spend_rate?.current || 0, ov.active_hourly_usd || 0);
  const lim = ov.spend_rate?.limit;
  $('#rpBurnVal').textContent = `$${curBurn.toFixed(2)}/hr`;
  $('#rpLimitLabel').textContent = lim ? `Quota limit $${lim.toFixed(0)}/hr` : 'Quota limit —';
  $('#rpQuotaFill').style.width = lim ? `${Math.min(100, (curBurn / lim) * 100)}%` : '0%';
  $('#rpTodayVal').textContent = `$${(ov.spend_today_usd || 0).toFixed(2)}`;
  $('#rp30dVal').textContent = `$${(ov.spend_30d_usd || 0).toFixed(2)}`;
  $('#rp30dBreak').textContent = `GPU $${(ov.spend_gpu_30d_usd || 0).toFixed(2)} · Disk $${(ov.spend_disk_30d_usd || 0).toFixed(2)}`;

  // Simple-First Primary GPU Hero Card (one clear state, zero jargon)
  const hero = $('#rpSimpleStatusCard');
  if (hero) {
    hero.className = 'gpu-hero-card';
    if (!ov.configured) {
      hero.innerHTML = `
        <div class="gpu-hero-top">
          <div class="gpu-hero-title"><span class="status-dot"></span><span>RunPod API key not configured</span></div>
        </div>
        <div class="muted-xs">Add <code>RUNPOD_API_KEY</code> to <code>world-builder/craft/.env</code> to run MiniMax H3 on a cloud GPU.</div>
      `;
    } else if (boot.active) {
      hero.classList.add('is-busy');
      const phaseOrder = ['waiting_ssh', 'uploading', 'downloading', 'starting_comfy', 'connecting_tunnel', 'ready'];
      const curIdx = Math.max(0, phaseOrder.indexOf(boot.phase || 'waiting_ssh'));
      const stepMark = (idx) => (curIdx > idx ? '✓' : (curIdx === idx ? '●' : '○'));
      const es = Number(boot.elapsed_s || 0);
      const elapsedTag = es >= 60 ? `${Math.floor(es / 60)}m ${es % 60}s` : (es > 0 ? `${es}s` : '');
      const stopBtn = runningPod
        ? `<button class="btn btn-sm" data-hero-stop="${runningPod.id}">⏸ Stop GPU</button>`
        : '';
      hero.innerHTML = `
        <div class="gpu-hero-top">
          <div class="gpu-hero-title"><span class="spinner"></span><span>Starting MiniMax H3…</span></div>
          <span class="mono muted-xs">${elapsedTag}${runningPod ? ` · $${runningPod.total_per_hr.toFixed(2)}/hr` : ''}</span>
        </div>
        <div class="muted-xs">${boot.message || 'Starting MiniMax H3 on your cloud GPU…'}</div>
        <div class="gpu-steps-strip">
          <span class="${curIdx >= 0 ? 'active' : ''}">${stepMark(0)} Boot GPU</span>
          <span class="${curIdx >= 2 ? 'active' : ''}">${stepMark(2)} Load Model</span>
          <span class="${curIdx >= 3 ? 'active' : ''}">${stepMark(3)} Start Engine</span>
          <span class="${curIdx >= 4 ? 'active' : ''}">${stepMark(4)} Connect</span>
        </div>
        <div class="gpu-hero-actions">${stopBtn}</div>
      `;
    } else if (isH3Connected && runningPod) {
      hero.classList.add('is-ready');
      const is80gb = Number(runningPod.gpu_memory_gb || 0) >= 80;
      const switchTier = is80gb ? 'budget_48gb' : 'fast_80gb';
      const switchLabel = is80gb ? '⇄ Switch to Budget 48 GB' : '⇄ Switch to Fast 80 GB (A100)';
      const t = ov.gpu_telemetry;
      const aso = ov.auto_shutoff || {};
      const idleMin = Number(aso.idle_timeout_min ?? 15);
      const idleAct = aso.idle_action || 'terminate';
      const idleStatus = aso.busy
        ? 'Working — the idle time starts when it stops'
        : (idleMin > 0 && aso.idle_remaining_min != null
          ? `${idleAct === 'stop' ? 'Pauses' : 'Shuts down'} in ${Math.max(1, Math.ceil(aso.idle_remaining_min))}m if unused`
          : 'Disabled');
      const hardClock = runningPod.stop_at
        ? new Date(runningPod.stop_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        : '';
      const hardStatus = runningPod.remaining_min != null
        ? `Hard stop at ${hardClock} (${Math.max(1, Math.ceil(runningPod.remaining_min))}m left)`
        : 'No hard cutoff set';
      const vramHtml = t?.reachable
        ? `
          <div class="vram-strip">
            <div class="vram-row">
              <span>VRAM ${t.vram_used_gb} / ${t.vram_total_gb} GB (${t.vram_pct}%)${t.queue_running ? ` · ${t.queue_running} rendering` : ''}</span>
              <span class="mono">${t.vram_free_gb} GB free</span>
            </div>
            <div class="vram-bar"><div class="vram-fill ${t.vram_pressure === 'critical' ? 'is-critical' : (t.vram_pressure === 'high' ? 'is-high' : '')}" style="width:${Math.min(100, t.vram_pct)}%"></div></div>
          </div>
        `
        : '';
      hero.innerHTML = `
        <div class="gpu-hero-top">
          <div class="gpu-hero-title"><span class="status-dot ready"></span><span>MiniMax H3 Ready</span></div>
          <span class="mono muted-xs">$${runningPod.total_per_hr.toFixed(2)}/hr</span>
        </div>
        <div class="muted-xs">${runningPod.gpu} (${runningPod.gpu_memory_gb || '?'} GB) · Connected and ready to generate.</div>
        ${vramHtml}
        <div class="shutoff-panel">
          <div class="shutoff-row">
            <div>
              <strong>Idle Auto-Off</strong>
              <div class="muted-xs">${idleStatus}</div>
            </div>
            <div class="shutoff-controls">
              <select class="select-clean" data-idle-min-sel style="width:auto;padding:3px 7px;font-size:11.5px;">
                ${[0, 5, 10, 15, 20, 30, 45, 60].map((m) => `<option value="${m}" ${m === idleMin ? 'selected' : ''}>${m === 0 ? 'Off' : `${m}m idle`}</option>`).join('')}
              </select>
              <select class="select-clean" data-idle-act-sel style="width:auto;padding:3px 7px;font-size:11.5px;">
                <option value="terminate" ${idleAct === 'terminate' ? 'selected' : ''}>Shut down ($0/hr)</option>
                <option value="stop" ${idleAct === 'stop' ? 'selected' : ''}>Pause</option>
              </select>
              ${idleMin > 0 && !aso.busy ? '<button class="btn btn-sm" data-hero-keepalive title="Reset idle countdown">Keep Alive</button>' : ''}
            </div>
          </div>
          <div class="shutoff-row">
            <div>
              <strong>Final Hard Cutoff</strong>
              <div class="muted-xs">${hardStatus}</div>
            </div>
            <div class="shutoff-controls">
              <select class="select-clean" data-hero-lease-sel="${runningPod.id}" style="width:auto;padding:3px 7px;font-size:11.5px;">
                <option value="30">30m</option>
                <option value="60">60m</option>
                <option value="90">90m</option>
                <option value="120" selected>2 hours</option>
                <option value="180">3 hours</option>
                <option value="360">6 hours</option>
              </select>
              <button class="btn btn-sm" data-hero-lease-apply="${runningPod.id}" title="Update server-side hard cutoff without restarting GPU">Set Cutoff</button>
            </div>
          </div>
        </div>
        <div class="gpu-hero-actions">
          ${state.project && state.project.active_provider !== 'minimax_h3' ? '<button class="btn btn-sm btn-primary" data-hero-use-h3>Use MiniMax H3</button>' : ''}
          <button class="btn btn-sm" data-hero-free-vram title="Clear GPU VRAM cache without stopping the pod">🧹 Reset VRAM</button>
          <button class="btn btn-sm btn-accent" data-hero-switch="${switchTier}" title="Shut down this pod and launch a ${is80gb ? '48 GB' : '80 GB A100'} GPU">${switchLabel}</button>
          <button class="btn btn-sm" data-hero-stop="${runningPod.id}" title="Pause GPU billing (keeps pod disk for ~$0.01/hr)">⏸ Pause</button>
          <button class="btn btn-sm btn-danger" data-hero-terminate="${runningPod.id}" title="Shut down and delete this pod ($0.00/hr)">✕ Shut Down</button>
        </div>
      `;
    } else if (runningPod) {
      hero.classList.add('is-warn');
      const leaseNote = runningPod.remaining_min != null ? ` · Auto-stops in ${runningPod.remaining_min}m` : '';
      const is80gb = Number(runningPod.gpu_memory_gb || 0) >= 80;
      const switchTier = is80gb ? 'budget_48gb' : 'fast_80gb';
      const switchLabel = is80gb ? '⇄ Switch to Budget 48 GB' : '⇄ Switch to Fast 80 GB (A100)';
      hero.innerHTML = `
        <div class="gpu-hero-top">
          <div class="gpu-hero-title"><span class="status-dot warn"></span><span>${runningPod.gpu} is running</span></div>
          <span class="mono muted-xs">$${runningPod.total_per_hr.toFixed(2)}/hr</span>
        </div>
        <div class="muted-xs">GPU is active${leaseNote}, but MiniMax H3 isn't connected yet.</div>
        <div class="gpu-hero-actions">
          <button class="btn btn-sm btn-primary" data-hero-connect="${runningPod.id}">⚡ Connect MiniMax H3</button>
          <button class="btn btn-sm btn-accent" data-hero-switch="${switchTier}">${switchLabel}</button>
          <button class="btn btn-sm" data-hero-stop="${runningPod.id}">⏸ Pause</button>
          <button class="btn btn-sm btn-danger" data-hero-terminate="${runningPod.id}">✕ Shut Down</button>
        </div>
      `;
    } else {
      const errBanner = state.lastGpuError
        ? `<div class="gpu-inline-alert">${state.lastGpuError}</div>`
        : '';
      hero.innerHTML = `
        <div class="gpu-hero-top">
          <div class="gpu-hero-title"><span class="status-dot"></span><span>MiniMax H3 GPU is off</span></div>
          <span class="mono muted-xs">$0.59–$2.19/hr when on</span>
        </div>
        <div class="muted-xs">No GPU charges right now. Pick <strong>Fast 80 GB</strong> (keeps both models in VRAM for ~8–10s renders even on prompt edits) or <strong>Budget 48 GB</strong>.</div>
        ${errBanner}
        <div class="gpu-hero-actions">
          <select class="select-clean" data-hero-start-tier style="width:auto;padding:5px 8px;font-size:12px;" title="Choose GPU speed & VRAM tier">
            <option value="fast_80gb" selected>Fast 80 GB (A100 · ~$2.09/hr)</option>
            <option value="budget_48gb">Budget 48 GB (A40/A6000 · from $0.59/hr)</option>
          </select>
          <select class="select-clean" data-hero-start-lease style="width:auto;padding:5px 8px;font-size:12px;" title="Auto-stop safety timer">
            <option value="30">30 min</option>
            <option value="60" selected>60 min</option>
            <option value="90">90 min</option>
            <option value="120">2 hours</option>
            <option value="180">3 hours</option>
            <option value="360">6 hours</option>
          </select>
          <button class="btn btn-sm btn-primary" data-hero-quick-launch>▶ Start MiniMax H3 GPU</button>
        </div>
      `;
    }

    hero.querySelector('[data-hero-connect]')?.addEventListener('click', async (e) => {
      const b = e.currentTarget;
      b.disabled = true;
      b.textContent = 'Connecting…';
      await smartConnectPod(b.dataset.heroConnect);
    });
    hero.querySelector('[data-hero-use-h3]')?.addEventListener('click', async () => {
      if (state.project) await patchProject({ active_provider: 'minimax_h3' });
      $('#providersModal').hidden = true;
      renderAll();
      toast('Selected MiniMax H3', 'ok');
    });
    const saveIdleCfg = async () => {
      const mins = Number(hero.querySelector('[data-idle-min-sel]')?.value ?? 15);
      const act = hero.querySelector('[data-idle-act-sel]')?.value || 'terminate';
      try {
        await api('/api/runpod/auto-shutoff', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ idle_timeout_min: mins, idle_action: act }),
        });
        toast(mins > 0 ? `Idle auto-off set to ${mins}m (${act === 'stop' ? 'pause' : 'shut down'})` : 'Idle auto-off disabled', 'ok');
        await refreshRunpodOverview({ quiet: true });
      } catch (err) {
        toast(err.message, 'err');
      }
    };
    hero.querySelector('[data-idle-min-sel]')?.addEventListener('change', saveIdleCfg);
    hero.querySelector('[data-idle-act-sel]')?.addEventListener('change', saveIdleCfg);
    hero.querySelector('[data-hero-keepalive]')?.addEventListener('click', async () => {
      await api('/api/runpod/keep-alive', { method: 'POST' });
      toast('Idle time starts again', 'ok');
      await refreshRunpodOverview({ quiet: true });
    });
    hero.querySelector('[data-hero-lease-apply]')?.addEventListener('click', async (e) => {
      const b = e.currentTarget;
      const pid = b.dataset.heroLeaseApply;
      const sel = hero.querySelector(`[data-hero-lease-sel="${pid}"]`);
      const mins = Number(sel?.value || 60);
      b.disabled = true;
      b.textContent = 'Saving…';
      try {
        await api(`/api/runpod/pods/${encodeURIComponent(pid)}/lease`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ lease_minutes: mins }),
        });
        toast(`Auto-stop updated to ${mins}m from now`, 'ok');
        await refreshRunpodOverview({ quiet: true });
      } catch (err) {
        toast(err.message, 'err');
        b.disabled = false;
        b.textContent = 'Set Timer';
      }
    });
    hero.querySelector('[data-hero-free-vram]')?.addEventListener('click', async (e) => {
      const b = e.currentTarget;
      b.disabled = true;
      b.textContent = 'Clearing…';
      await resetGpuVram({ interrupt: false });
    });
    hero.querySelector('[data-hero-stop]')?.addEventListener('click', async (e) => {
      const pid = e.currentTarget.dataset.heroStop;
      hero.className = 'gpu-hero-card is-busy';
      hero.innerHTML = `
        <div class="gpu-hero-top"><div class="gpu-hero-title"><span class="spinner"></span><span>Pausing GPU…</span></div></div>
        <div class="muted-xs">Stopping GPU compute billing (pod disk stays saved for quick resume)…</div>
      `;
      try {
        await api(`/api/runpod/pods/${encodeURIComponent(pid)}/action`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: 'stop' }),
        });
        toast('GPU paused — compute billing stopped', 'ok');
        await refreshRunpodOverview({ quiet: true });
        await renderProvidersTab();
      } catch (err) {
        toast(err.message, 'err');
        await refreshRunpodOverview({ quiet: true });
      }
    });
    hero.querySelector('[data-hero-terminate]')?.addEventListener('click', async (e) => {
      const pid = e.currentTarget.dataset.heroTerminate;
      const ok = await confirmActionModal({
        title: 'Shut Down Cloud GPU Pod?',
        body: 'This will terminate the cloud pod completely ($0.00/hr). Your characters and generated images are saved locally and unaffected.',
        confirmLabel: 'Shut Down GPU',
        danger: true,
      });
      if (!ok) return;
      hero.className = 'gpu-hero-card is-busy';
      hero.innerHTML = `
        <div class="gpu-hero-top"><div class="gpu-hero-title"><span class="spinner"></span><span>Shutting down GPU…</span></div></div>
        <div class="muted-xs">Terminating cloud pod so all GPU &amp; disk charges stop completely…</div>
      `;
      try {
        await api(`/api/runpod/pods/${encodeURIComponent(pid)}/action`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: 'terminate' }),
        });
        toast('GPU shut down ($0.00/hr)', 'ok');
        await refreshRunpodOverview({ quiet: true });
        await renderProvidersTab();
      } catch (err) {
        toast(err.message, 'err');
        await refreshRunpodOverview({ quiet: true });
      }
    });
    hero.querySelector('[data-hero-switch]')?.addEventListener('click', async (e) => {
      const nextTier = e.currentTarget.dataset.heroSwitch;
      const tierName = nextTier === 'fast_80gb' ? 'Fast 80 GB (A100 · ~$2.09/hr)' : 'Budget 48 GB (from $0.59/hr)';
      const ok = await confirmActionModal({
        title: 'Switch Cloud GPU Tier?',
        body: `Shut down your current GPU pod and launch ${tierName}?`,
        confirmLabel: `Switch to ${nextTier === 'fast_80gb' ? '80 GB' : '48 GB'}`,
      });
      if (!ok) return;
      hero.className = 'gpu-hero-card is-busy';
      hero.innerHTML = `
        <div class="gpu-hero-top"><div class="gpu-hero-title"><span class="spinner"></span><span>Switching to ${tierName}…</span></div></div>
        <div class="muted-xs">Shutting down current pod and launching your new GPU…</div>
      `;
      try {
        const res = await api('/api/runpod/switch-gpu', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ tier: nextTier, lease_minutes: 60, terminate_old: true }),
        });
        if (res.note) toast(res.note, 'info');
        toast(`Switched to ${res.pod?.gpu || tierName} — preparing MiniMax H3…`, 'ok');
        await refreshRunpodOverview({ quiet: true });
        await refreshDiagnostics();
      } catch (err) {
        state.lastGpuError = err.message;
        toast(err.message, 'err');
        await refreshRunpodOverview({ quiet: true });
        await refreshDiagnostics();
      }
    });
    hero.querySelector('[data-hero-quick-launch]')?.addEventListener('click', async (e) => {
      const leaseSel = hero.querySelector('[data-hero-start-lease]');
      const tierSel = hero.querySelector('[data-hero-start-tier]');
      const mins = Number(leaseSel?.value || 60);
      const tier = tierSel?.value || 'fast_80gb';
      e.currentTarget.disabled = true;
      e.currentTarget.textContent = 'Starting GPU…';
      await startH3GpuOneClick({ leaseMinutes: mins, tier });
    });
  }

  // Only show the raw setup/error box when there is an error or live logs
  const bootBox = $('#rpBootstrapBox');
  const showBoot = boot.phase === 'error' || (boot.active && Boolean(boot.logs));
  bootBox.hidden = !showBoot;
  if (showBoot) {
    bootBox.classList.toggle('is-error', boot.phase === 'error');
    $('#rpBootSpinner').hidden = !boot.active;
    $('#rpBootTitle').textContent = boot.phase === 'error' ? 'MiniMax H3 Setup Issue' : 'Setup Progress';
    $('#rpBootMsg').textContent = boot.message || '';
    $('#rpUseH3NowBtn').hidden = true;
    $('#rpDisconnectTunnelBtn').hidden = !tun.connected;
    if (boot.logs) {
      $('#rpBootLogs').hidden = false;
      $('#rpBootLogs').textContent = boot.logs;
    } else {
      $('#rpBootLogs').hidden = true;
    }
  }

  $('#rpPodCountBadge').textContent = `${pods.length} pod${pods.length === 1 ? '' : 's'}`;
  const list = $('#runpodPodsList');
  if (!pods.length) {
    list.innerHTML = '<div class="muted-xs">No pods on your RunPod account yet.</div>';
    return;
  }
  list.innerHTML = '';
  const guard = ov.auto_shutoff || {};
  for (const pod of pods) {
    const isRunning = pod.status === 'RUNNING';
    const isTunneled = (tun.connected && tun.pod_id === pod.id) || (isRunning && isH3Connected);
    const isBootingThis = boot.active && boot.pod_id === pod.id;
    const row = document.createElement('div');
    row.className = `runpod-row ${isRunning ? 'is-running' : ''}`;
    const canStart = pod.actions.includes('start');
    const canStop = pod.actions.includes('stop');
    const leaseSelMin = Number($('#rpLeaseSelect')?.value) || 60;
    const leaseNote = pod.remaining_min != null ? ` · Auto-stop in ${pod.remaining_min}m` : '';
    const sessionNote = isRunning ? ` · Up ${pod.elapsed_min}m (~$${pod.est_session_usd.toFixed(2)})` : '';
    // Each machine is judged by its own work, whoever rented it.
    const own = guard.machines?.[pod.id];
    const everybody = Number(guard.idle_timeout_min ?? 15);
    const limitSet = guard.pods?.[pod.id];
    const workNote = !isRunning || everybody === 0 ? '' : {
      working: 'Working',
      idle: own?.remaining_min == null ? `Idle for ${Math.round(own?.idle_min || 0)}m` : `Idle for ${Math.round(own.idle_min)}m, ${guard.idle_action === 'stop' ? 'paused' : 'shut down'} in ${Math.max(1, Math.ceil(own.remaining_min))}m`,
      unknown: "Can't be checked for work, so it is left running",
      new: 'Checking for work…',
    }[own?.state || 'new'];
    row.innerHTML = `
      <div class="row-between">
        <div>
          <strong>${pod.name}</strong>
          <span class="mini-badge ${isRunning ? 'ok' : ''}">${pod.status}</span>
          ${isTunneled ? '<span class="mini-badge accent">Connected</span>' : ''}
          ${isBootingThis ? '<span class="mini-badge warn">Preparing…</span>' : ''}
        </div>
        <span class="mono muted-xs">$${pod.cost_per_hr.toFixed(2)}/hr + $${pod.disk_per_hr.toFixed(3)}/hr disk</span>
      </div>
      <div class="muted-xs">${pod.gpu} (${pod.gpu_memory_gb || '?'} GB) · ${pod.datacenter} · ${pod.disk_gb} GB disk${sessionNote}${leaseNote}</div>
      ${workNote ? `<div class="muted-xs">${workNote}</div>` : ''}
      <div class="runpod-row-actions">
        ${isRunning && everybody > 0 ? `<select class="select-clean" data-rp-idle="${pod.id}" title="How long this machine may do nothing before it is shut down" style="width:auto;padding:3px 7px;font-size:11.5px;">
          <option value="" ${limitSet == null ? 'selected' : ''}>Idle limit ${everybody}m (as all)</option>
          ${[5, 15, 30, 45, 60, 120].map((m) => `<option value="${m}" ${m === limitSet ? 'selected' : ''}>Idle limit ${m}m</option>`).join('')}
          <option value="0" ${limitSet === 0 ? 'selected' : ''}>Never when idle</option>
        </select>` : ''}
        ${canStart ? `<button class="btn btn-sm btn-ok" data-rp-act="start" data-rp-id="${pod.id}">▶ Start (${leaseSelMin}m)</button>` : ''}
        ${isRunning && !isTunneled && !isBootingThis ? `<button class="btn btn-sm btn-primary" data-rp-connect="${pod.id}">⚡ Connect MiniMax H3</button>` : ''}
        ${isRunning && pod.ssh_ready ? `<button class="btn btn-sm" data-rp-logs="${pod.id}">Logs</button>` : ''}
        ${canStop ? `<button class="btn btn-sm" data-rp-act="stop" data-rp-id="${pod.id}">⏸ Stop</button>` : ''}
        <button class="btn btn-sm btn-danger" data-rp-act="terminate" data-rp-id="${pod.id}">✕ Terminate</button>
      </div>
    `;
    list.appendChild(row);
  }

  for (const sel of $$('[data-rp-idle]')) {
    sel.addEventListener('change', async () => {
      try {
        await api('/api/runpod/auto-shutoff', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ pods: { [sel.dataset.rpIdle]: sel.value === '' ? null : Number(sel.value) } }),
        });
        toast('Idle limit saved for this machine', 'ok');
        await refreshRunpodOverview({ quiet: true });
      } catch (err) {
        toast(err.message, 'err');
      }
    });
  }
  for (const b of $$('[data-rp-act]')) {
    b.addEventListener('click', async () => {
      const act = b.dataset.rpAct;
      const pid = b.dataset.rpId;
      if (act === 'terminate') {
        const ok = await confirmActionModal({
          title: `Terminate Pod ${pid}?`,
          body: 'Its temporary cloud disk will be deleted and all RunPod billing for this pod will stop.',
          confirmLabel: 'Terminate Pod',
          danger: true,
        });
        if (!ok) return;
      }
      const lease = Number($('#rpLeaseSelect').value) || 60;
      try {
        await api(`/api/runpod/pods/${encodeURIComponent(pid)}/action`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: act, lease_minutes: lease }),
        });
        toast(`Pod ${pid}: ${act} requested`, 'ok');
        await refreshRunpodOverview();
        await renderProvidersTab();
      } catch (err) {
        toast(err.message, 'err');
      }
    });
  }
  for (const b of $$('[data-rp-connect]')) {
    b.addEventListener('click', async () => {
      b.disabled = true;
      b.textContent = 'Connecting…';
      await smartConnectPod(b.dataset.rpConnect);
    });
  }
  for (const b of $$('[data-rp-logs]')) {
    b.addEventListener('click', async () => {
      $('#rpLogsWrap').hidden = false;
      $('#rpPodLogsPre').textContent = 'Fetching GPU logs…';
      try {
        const res = await api(`/api/runpod/pods/${encodeURIComponent(b.dataset.rpLogs)}/logs`);
        $('#rpPodLogsPre').textContent = res.logs || '(No logs yet)';
      } catch (err) {
        $('#rpPodLogsPre').textContent = `Could not fetch logs: ${err.message}`;
      }
    });
  }
}

// ---------- Event Bindings ----------

function bindEvents() {
  // Stage stepper
  for (const btn of $$('#stageNav .stage-btn')) {
    btn.addEventListener('click', () => switchStage(btn.dataset.stage));
  }

  // Casting Tools Slide-Over Drawer (Variables, Refs, Pose & Negative)
  for (const btn of $$('[data-open-tools]')) {
    btn.addEventListener('click', () => openCastingToolsDrawer(btn.dataset.openTools));
  }
  $('#toggleLivePromptPeekBtn')?.addEventListener('click', () => {
    const peek = $('#livePromptPeek');
    if (!peek) return;
    peek.hidden = !peek.hidden;
    if (!peek.hidden) refreshLivePromptPeek();
  });
  $('#closeLivePromptPeekBtn')?.addEventListener('click', () => {
    const peek = $('#livePromptPeek');
    if (peek) peek.hidden = true;
  });
  $('#materializeVarsBtn')?.addEventListener('click', materializeVariablesIntoPromptBox);
  $('#livePromptMaterializeBtn')?.addEventListener('click', materializeVariablesIntoPromptBox);
  for (const tab of $$('[data-tools-tab]')) {
    tab.addEventListener('click', () => switchCastingToolsTab(tab.dataset.toolsTab));
  }
  $('#closeCastingToolsBtn')?.addEventListener('click', closeCastingToolsDrawer);
  $('#castingToolsDrawer')?.addEventListener('click', (e) => {
    if (e.target === $('#castingToolsDrawer')) closeCastingToolsDrawer();
  });

  // Overview & Candidate Workbench controls
  $('#copyAgentBriefBtn')?.addEventListener('click', copyAgentHandoffBrief);
  $('#openIntegratedSculptBtn')?.addEventListener('click', () => switchStage('sculpt'));
  $('#librarySearchInput')?.addEventListener('input', (e) => {
    state.librarySearch = e.target.value || '';
    renderCharacterLibrary();
  });
  for (const b of $$('#libraryFilterSeg button')) {
    b.addEventListener('click', () => {
      state.libraryFilter = b.dataset.libFilter || 'all';
      for (const x of $$('#libraryFilterSeg button')) x.classList.toggle('active', x === b);
      renderCharacterLibrary();
    });
  }
  $('#wbToggleExpandBtn')?.addEventListener('click', () => {
    state.wbMaximized = !state.wbMaximized;
    updateStageLayout();
  });
  $('#wbPinThreadBtn')?.addEventListener('click', () => {
    const g = getActiveWorkbenchGen();
    if (g) {
      threadsStudio?.pinRollToThread(g);
      state.wbMaximized = false;
      updateStageLayout();
      document.querySelector('.casting-scroll-area')?.scrollTo({ top: 0, behavior: 'smooth' });
      toast(`Pinned Seed ${g.seed} as a Tweak Thread`, 'ok');
    }
  });
  $('#wbBaselineSelect')?.addEventListener('change', (e) => {
    state.wbBaselineKey = e.target.value || 'auto';
    renderWorkbench();
  });
  $('#overviewOpenWorkbenchBtn')?.addEventListener('click', () => {
    const proj = state.project;
    if (!proj) return;
    const locked = getLockedCandidate(proj) || (proj.candidates || [])[0];
    if (locked) {
      openCandidateWorkbench(locked.id);
    } else {
      switchStage('explore');
    }
  });
  $('#wbBackBtn')?.addEventListener('click', closeCandidateWorkbench);
  $('#wbAcceptPromoBtn')?.addEventListener('click', () => reviewWorkbenchPromotion('accept'));
  $('#wbRejectPromoBtn')?.addEventListener('click', () => reviewWorkbenchPromotion('reject'));
  $('#wbPrevCandBtn')?.addEventListener('click', () => stepWorkbenchCandidate(-1));
  $('#wbNextCandBtn')?.addEventListener('click', () => stepWorkbenchCandidate(1));
  $('#wbShortlistBtn')?.addEventListener('click', toggleWorkbenchShortlist);
  $('#wbLockBtn')?.addEventListener('click', lockWorkbenchCandidate);
  $('#wbDeleteBtn')?.addEventListener('click', deleteWorkbenchCandidate);
  $('#wbCompareBtn')?.addEventListener('click', () => {
    state.wbCompare = !state.wbCompare;
    renderWorkbench();
  });
  $('#wbJumpLooksBtn')?.addEventListener('click', () => {
    closeCandidateWorkbench();
    switchStage('wardrobe');
  });
  $('#wbStageEditTraitsBtn')?.addEventListener('click', () => {
    openCastingToolsDrawer('dna');
  });
  $('#wbStageIntentSeg')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-wb-intent]');
    if (!btn) return;
    setWorkbenchStageTarget({ intent: btn.dataset.wbIntent });
  });
  $('#wbStageCompiledDetails')?.addEventListener('toggle', (e) => {
    if (e.target.open) refreshWorkbenchStagePreview();
  });
  $('#wbPromptSnapshot')?.addEventListener('input', () => {
    const cand = getActiveWorkbenchCandidate();
    const g = getActiveWorkbenchGen();
    if (state.project && cand) {
      const base = (g?.prompt || cand.prompt_snapshot || state.project.positive_template || '').trim();
      saveDraftText(`wb:${state.project.id}:${cand.id}`, $('#wbPromptSnapshot').value, base);
    }
    if ($('#wbStageCompiledDetails')?.open) {
      clearTimeout(state._wbPreviewTimer);
      state._wbPreviewTimer = setTimeout(() => refreshWorkbenchStagePreview(), 220);
    }
  });
  $('#wbRerollKeepSeed')?.addEventListener('change', () => {
    if ($('#wbStageCompiledDetails')?.open) refreshWorkbenchStagePreview();
  });
  $('#wbRefBadge')?.addEventListener('click', () => {
    const card = $('#wbProvenanceCard');
    card?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
  });
  for (const det of $$('#candidateWorkbench details.accordion-card')) {
    det.addEventListener('toggle', () => {
      if (det.open) {
        requestAnimationFrame(() => {
          det.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        });
      }
    });
  }
  $('#wbUsePromptBtn')?.addEventListener('click', async () => {
    const cand = getActiveWorkbenchCandidate();
    const g = getActiveWorkbenchGen();
    if (!cand || !state.project) return;
    const text = ($('#wbPromptSnapshot')?.value || g?.prompt || cand.prompt_snapshot || '').trim();
    const framing = g?.framing || 'full_body';
    const seedVal = g?.seed ?? cand.seed;
    const patch = {
      seed: seedVal,
      seed_locked: true,
    };
    if (text) {
      $('#positiveInput').value = text;
      patch.positive_template = text;
      clearDraftText(`pos:${state.project.id}`);
    }
    if (g?.pose_preset) patch.active_pose = g.pose_preset;
    if (g && framing === 'full_body') {
      patch.default_studio_wear = g.coverage_mode === 'minimal_neutral_cover';
    }
    if (g) patch.style_preset = $('#wbStageStyle')?.value || styleOf(g);
    state.framing = framing;
    for (const x of $$('#framingSeg button')) {
      x.classList.toggle('active', x.dataset.framing === framing);
    }
    await patchProject(patch);
    closeCandidateWorkbench();
    renderHeaderAndRail();
    $('#positiveInput')?.focus();
    toast(`Loaded ${cand.label || 'candidate'} prompt, seed & setup into Casting Composer`, 'ok');
  });
  $('#wbStageStyle')?.addEventListener('change', () => {
    if ($('#wbStageCompiledDetails')?.open) refreshWorkbenchStagePreview();
  });
  $('#wbReroll1Btn')?.addEventListener('click', () => executeWorkbenchStagedAction(1));
  $('#wbReroll4Btn')?.addEventListener('click', () => executeWorkbenchStagedAction(4));
  let wbBackTimer = null;
  $('#wbBackProfileInput')?.addEventListener('input', () => {
    const cand = getActiveWorkbenchCandidate();
    if (!cand || !state.project) return;
    const val = $('#wbBackProfileInput').value;
    cand.back_profile_note = val;
    if (state.project.dna) state.project.dna.back_profile = val;
    clearTimeout(wbBackTimer);
    wbBackTimer = setTimeout(async () => {
      try {
        await api(`/api/projects/${encodeURIComponent(state.project.id)}/candidates/${encodeURIComponent(cand.id)}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ back_profile_note: val }),
        });
        if ($('#wbStageCompiledDetails')?.open) refreshWorkbenchStagePreview();
      } catch (_) {}
    }, 380);
  });
  // Rail tabs & shortcuts
  for (const tab of $$('.rail-tab')) {
    tab.addEventListener('click', () => switchRailTab(tab.dataset.rail));
  }
  $('#jumpToDnaBtn')?.addEventListener('click', () => openCastingToolsDrawer('dna'));
  $('#jumpToRefsBtn')?.addEventListener('click', () => openCastingToolsDrawer('refs'));
  $('#insertVarSelect').addEventListener('change', (e) => {
    if (e.target.value) {
      insertToken(e.target.value);
      e.target.value = '';
    }
  });
  $('#deleteProjectBtn').addEventListener('click', async () => {
    if (!state.project) return;
    const verLabel = state.project.version_label || 'v1';
    const charName = state.project.character_name || state.project.title;
    const ok = await confirmActionModal({
      title: `Delete ${charName} (${verLabel})?`,
      body: `This will permanently remove "${charName} (${verLabel})" and all of its generated rolls from disk.`,
      confirmLabel: 'Delete Character Version',
      danger: true,
    });
    if (!ok) return;
    try {
      const deadId = state.project.id;
      const groupId = state.project.character_group || state.project.id;
      await api(`/api/projects/${encodeURIComponent(deadId)}`, { method: 'DELETE' });
      toast(`Deleted ${charName} (${verLabel})`);
      await refreshProjectsList();
      const sibling = state.projects.find((p) => (p.character_group || p.id) === groupId);
      if (sibling) {
        await loadProject(sibling.id);
      } else {
        state.project = null;
        showLibrary();
      }
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Unified Model Switcher Popover
  $('#modelSwitcherBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    toggleModelPopover();
  });
  document.addEventListener('click', (e) => {
    const sentLink = e.target.closest?.('[data-open-sent]');
    if (sentLink) openInspectModal(sentLink.dataset.openSent);
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.model-switcher-wrap')) toggleModelPopover(false);
  });
  $('#openAllProvidersBtn').addEventListener('click', () => openProvidersDrawer('providers'));
  $('#popoverRunpodBtn')?.addEventListener('click', () => openProvidersDrawer('runpod'));
  $('#runpodTopPill')?.addEventListener('click', () => openProvidersDrawer('runpod'));
  $('#skipToTurnaroundBtn')?.addEventListener('click', () => switchStage('turnaround'));

  // Providers & RunPod Drawer (click X or dimmed backdrop to close)
  const closeProvidersDrawer = () => {
    closeManagedOverlay($('#providersModal'));
    if (!state.wasBootstrapping) clearTimeout(state.runpodPollTimer);
  };
  $('#closeProvidersBtn').addEventListener('click', closeProvidersDrawer);
  $('#providersModal').addEventListener('click', (e) => {
    if (e.target === $('#providersModal')) closeProvidersDrawer();
  });
  for (const modalId of ['#newCharModal', '#newVersionModal', '#compareModal', '#inspectModal']) {
    const el = $(modalId);
    if (el) {
      el.addEventListener('click', (e) => {
        if (e.target === el) closeManagedOverlay(el);
      });
    }
  }
  for (const t of $$('.drawer-tab')) {
    t.addEventListener('click', () => switchDrawerTab(t.dataset.drawerTab));
  }
  $('#refreshRunpodBtn').addEventListener('click', () => refreshRunpodOverview());
  $('#clearDiagBtn')?.addEventListener('click', async (e) => {
    e.preventDefault();
    e.stopPropagation();
    await api('/api/diagnostics/clear', { method: 'POST' });
    state.lastGpuError = null;
    await refreshDiagnostics();
    if (state.runpodOverview) renderRunpodUI(state.runpodOverview);
  });
  $('#rpGpuSelect').addEventListener('change', updateCostEstimate);
  $('#rpLeaseSelect').addEventListener('change', () => {
    updateCostEstimate();
    if (state.runpodOverview) renderRunpodUI(state.runpodOverview);
  });
  $('#rpDiskInput').addEventListener('input', updateCostEstimate);
  $('#rpCloseLogsBtn').addEventListener('click', () => { $('#rpLogsWrap').hidden = true; });
  $('#rpUseH3NowBtn').addEventListener('click', async () => {
    await patchProject({ active_provider: 'minimax_h3' });
    $('#providersModal').hidden = true;
    toast('Active model set to MiniMax H3 Image (RunPod)', 'ok');
  });
  $('#rpDisconnectTunnelBtn').addEventListener('click', async () => {
    await api('/api/runpod/tunnel', { method: 'DELETE' });
    toast('Closed SSH tunnel');
    refreshRunpodOverview();
  });
  $('#rpLaunchBtn').addEventListener('click', async () => {
    const gpuId = $('#rpGpuSelect').value;
    const dcId = $('#rpDcSelect').value;
    const leaseMin = Number($('#rpLeaseSelect').value) || 60;
    const diskGb = Number($('#rpDiskInput').value) || 80;
    const autoBoot = $('#rpAutoBootCheck').checked;
    const est = $('#rpCostEstimate').textContent;
    const gpuInfo = (state.runpodCatalog?.gpus || []).find((x) => x.id === gpuId);
    const needsExplicit = gpuInfo?.approval === 'explicit';
    const warnLine = needsExplicit ? '\n\n⚠️ PREMIUM / EXPERIMENTAL GPU — EXPLICIT APPROVAL REQUIRED.' : '';
    const ok = await confirmActionModal({
      title: 'Launch Billable RunPod GPU?',
      body: `${gpuId} in ${dcId}\n${est}${warnLine}\n\nPod will automatically stop after ${leaseMin} min.`,
      confirmLabel: 'Launch GPU Pod',
    });
    if (!ok) {
      return;
    }
    try {
      $('#rpLaunchBtn').disabled = true;
      const res = await api('/api/runpod/pods', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          gpu_id: gpuId,
          datacenter_id: dcId,
          lease_minutes: leaseMin,
          disk_gb: diskGb,
          auto_bootstrap: autoBoot,
          global_volume_id: 'auto',
          confirm_explicit_gpu: needsExplicit,
        }),
      });
      toast(`Launched ${res.pod.name} (${res.pod.gpu})`, 'ok');
      await refreshRunpodOverview();
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      $('#rpLaunchBtn').disabled = false;
    }
  });

  // Project select + New character
  // Library & Version navigation
  $('#brandHomeBtn').addEventListener('click', () => {
    refreshProjectsList().then(showLibrary);
  });
  $('#backToLibraryBtn').addEventListener('click', () => {
    refreshProjectsList().then(showLibrary);
  });
  $('#libraryNewCharBtn').addEventListener('click', openNewCharModal);
  $('#versionSelect').addEventListener('change', (e) => loadProject(e.target.value));
  $('#newVersionBtn').addEventListener('click', () => {
    if (!state.project) return;
    const groupId = state.project.character_group || state.project.id;
    const charName = state.project.character_name || state.project.title;
    const siblings = state.projects.filter((p) => (p.character_group || p.id) === groupId);
    openNewVersionModal(state.project.id, charName, state.project.version_label || 'v1', siblings.length);
  });

  // New Character modal
  $('#closeNewCharBtn').addEventListener('click', () => { closeManagedOverlay($('#newCharModal')); });
  $('#cancelNewCharBtn').addEventListener('click', () => { closeManagedOverlay($('#newCharModal')); });
  $('#confirmNewCharBtn').addEventListener('click', async () => {
    const title = $('#newCharName').value.trim();
    if (!title) return toast('Enter a character name', 'err');
    const versionLabel = $('#newCharVersionLabel').value.trim() || 'v1';
    try {
      const created = await api('/api/projects', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title,
          character_name: title,
          version_label: versionLabel,
          preset_id: $('#newCharPreset').value,
        }),
      });
      $('#newCharModal').hidden = true;
      await loadProject(created.id);
      toast(`Created ${created.character_name || created.title} (${created.version_label})`, 'ok');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // New Version / Branch modal
  $('#closeNewVersionBtn').addEventListener('click', () => { closeManagedOverlay($('#newVersionModal')); });
  $('#cancelNewVersionBtn').addEventListener('click', () => { closeManagedOverlay($('#newVersionModal')); });
  $('#confirmNewVersionBtn').addEventListener('click', async () => {
    const sourceId = state.newVersionSourceId || state.project?.id;
    if (!sourceId) return;
    const mode = document.querySelector('input[name="newVersionMode"]:checked')?.value || 'branch';
    const versionLabel = $('#newVersionLabelInput').value.trim();
    try {
      const created = await api(`/api/projects/${encodeURIComponent(sourceId)}/versions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, version_label: versionLabel }),
      });
      $('#newVersionModal').hidden = true;
      await loadProject(created.id);
      toast(`Created version "${created.version_label}"`, 'ok');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Composer controls
  $('#stylePresetSelect')?.addEventListener('change', (e) => {
    patchProject({ style_preset: e.target.value }).then(() => {
      if ($('#compiledDetails').open) refreshCompiledPrompt();
    });
  });
  for (const b of $$('#framingSeg button')) {
    b.addEventListener('click', () => {
      state.framing = b.dataset.framing;
      for (const x of $$('#framingSeg button')) x.classList.toggle('active', x === b);
      renderHeaderAndRail();
      if ($('#compiledDetails').open) refreshCompiledPrompt();
    });
  }
  for (const b of $$('#wardrobeFramingSeg button')) {
    b.addEventListener('click', () => {
      state.wardrobeFraming = b.dataset.wframe;
      for (const x of $$('#wardrobeFramingSeg button')) x.classList.toggle('active', x === b);
    });
  }
  const onQualityChange = (val) => {
    state.quality = val;
    $('#qualitySelect').value = val;
    $('#turnQualitySelect').value = val;
    renderHeaderAndRail();
  };
  $('#qualitySelect').addEventListener('change', (e) => onQualityChange(e.target.value));
  $('#turnQualitySelect').addEventListener('change', (e) => onQualityChange(e.target.value));

  $('#seedLockBtn').addEventListener('click', () => patchProject({ seed_locked: !state.project.seed_locked }));
  $('#seedRandBtn').addEventListener('click', () => {
    const s = Math.floor(100000 + Math.random() * 899999999);
    $('#seedInput').value = s;
    patchProject({ seed: s, seed_locked: true });
  });
  $('#seedInput').addEventListener('change', (e) => {
    const raw = String(e.target.value || '').trim();
    if (!raw) {
      patchProject({ seed_locked: false });
    } else {
      patchProject({ seed: Number(raw) || 12345, seed_locked: true });
    }
  });

  const onPoseChange = (val) => patchProject({ active_pose: val });
  $('#poseSelect').addEventListener('change', (e) => onPoseChange(e.target.value));
  $('#turnPoseSelect').addEventListener('change', (e) => onPoseChange(e.target.value));

  const onGuideChange = (val) => patchProject({ guide_style: val }).then(() => renderTurnaround());
  $('#guideStyleSelect').addEventListener('change', (e) => onGuideChange(e.target.value));
  $('#turnGuideStyleSelect').addEventListener('change', (e) => onGuideChange(e.target.value));

  const autoSizePrompt = () => {
    const el = $('#positiveInput');
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(160, Math.max(56, el.scrollHeight))}px`;
  };
  $('#positiveInput').addEventListener('input', () => {
    autoSizePrompt();
    if (state.project) {
      const serverBase = (state.project.positive_template || '').trim() || buildAssembledVariablesText(state.project);
      saveDraftText(`pos:${state.project.id}`, $('#positiveInput').value, serverBase);
    }
    scheduleProjectSave(() => {
      const nextVal = $('#positiveInput').value;
      if (state.project) clearDraftText(`pos:${state.project.id}`);
      return { positive_template: nextVal };
    });
  });
  $('#positiveInput').addEventListener('blur', () => flushProjectSave());
  $('#negativeInput').addEventListener('input', () => {
    if (state.project) {
      saveDraftText(`neg:${state.project.id}`, $('#negativeInput').value, state.project.negative_prompt || '');
    }
    scheduleProjectSave(() => {
      const nextNeg = $('#negativeInput').value;
      if (state.project) clearDraftText(`neg:${state.project.id}`);
      return { negative_prompt: nextNeg };
    });
  });
  $('#negativeInput').addEventListener('blur', () => flushProjectSave());
  window.addEventListener('beforeunload', () => {
    if (state.project) {
      const posEl = $('#positiveInput');
      if (posEl) {
        const serverBase = (state.project.positive_template || '').trim() || buildAssembledVariablesText(state.project);
        saveDraftText(`pos:${state.project.id}`, posEl.value, serverBase);
      }
      const cand = getActiveWorkbenchCandidate();
      const g = getActiveWorkbenchGen();
      const wbEl = $('#wbPromptSnapshot');
      if (cand && wbEl) {
        const wbBase = (g?.prompt || cand.prompt_snapshot || state.project.positive_template || '').trim();
        saveDraftText(`wb:${state.project.id}:${cand.id}`, wbEl.value, wbBase);
      }
    }
  });

  const clearPromptAndUseVars = async () => {
    $('#positiveInput').value = '';
    await patchProject({ positive_template: '' });
    if ($('#compiledDetails').open) refreshCompiledPrompt();
    toast('Cleared custom prompt — now using Variables', 'ok');
  };
  $('#clearPromptForVarsBtn')?.addEventListener('click', clearPromptAndUseVars);
  $('#dnaClearPromptBtn')?.addEventListener('click', clearPromptAndUseVars);

  $('#refreshCompileBtn').addEventListener('click', (e) => {
    e.preventDefault();
    $('#compiledDetails').open = true;
    refreshCompiledPrompt();
  });
  $('#compiledDetails').addEventListener('toggle', () => {
    if ($('#compiledDetails').open) refreshCompiledPrompt();
  });
  $('#refreshTurnCompileBtn').addEventListener('click', (e) => {
    e.preventDefault();
    $('#turnCompiledDetails').open = true;
    refreshTurnCompiledPrompt();
  });
  $('#turnCompiledDetails').addEventListener('toggle', () => {
    if ($('#turnCompiledDetails').open) refreshTurnCompiledPrompt();
  });

  // Character DNA inputs — keep Trait Recipe textarea & prompt chips live-synced!
  for (const el of $$('[data-dna]')) {
    const saveDna = () => {
      const dna = {};
      for (const inp of $$('[data-dna]')) {
        dna[inp.dataset.dna] = inp.type === 'number' ? Number(inp.value) : inp.value;
      }
      if (state.project) {
        state.project.dna = { ...(state.project.dna || {}), ...dna };
        const prefs = loadRecipePrefs(state.project.id);
        if (prefs.mode !== 'override') {
          const assembled = assembleOrderedTraitProse(state.project, prefs);
          const posEl = $('#positiveInput');
          if (posEl && document.activeElement !== posEl) posEl.value = assembled;
        }
        promptRecipeController?.refresh?.();
      }
      scheduleProjectSave(() => {
        const prefs = state.project ? loadRecipePrefs(state.project.id) : { mode: 'auto' };
        return prefs.mode !== 'override' ? { dna, positive_template: '' } : { dna };
      });
    };
    el.addEventListener('input', saveDna);
    el.addEventListener('change', () => {
      saveDna();
      flushProjectSave();
    });
    el.addEventListener('blur', () => {
      flushProjectSave();
    });
  }

  // Reference uploads
  const uploadFiles = async (files) => {
    const role = $('#refRoleSelect').value;
    for (const file of files) {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('role', role);
      fd.append('label', file.name.replace(/\.[^.]+$/, ''));
      await api(`/api/projects/${encodeURIComponent(state.project.id)}/references`, { method: 'POST', body: fd });
    }
    await reloadProjectInPlace();
    toast(`Added ${files.length} reference image(s)`, 'ok');
  };
  $('#refFileInput').addEventListener('change', (e) => {
    if (e.target.files?.length) uploadFiles(Array.from(e.target.files));
    e.target.value = '';
  });
  const dz = $('#refDropZone');
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', (e) => {
    e.preventDefault();
    dz.classList.remove('dragover');
    if (e.dataTransfer.files?.length) uploadFiles(Array.from(e.dataTransfer.files));
  });

  // SFW Shield & Studio Grey Wear controls
  $('#sfwToggleBtn').addEventListener('click', () => {
    state.sfwMode = !state.sfwMode;
    applySfwMode({ rerender: true });
    toast(state.sfwMode ? 'SFW mode on (showing grey studio wear)' : 'SFW mode off (showing bare layers)');
  });
  $('#studioWearToggle').addEventListener('change', async (e) => {
    await patchProject({ default_studio_wear: e.target.checked });
    if ($('#compiledDetails').open) refreshCompiledPrompt();
  });
  $('#dualGreyNudeToggle').addEventListener('change', (e) => {
    try { localStorage.setItem('thrum_dual_grey_nude', e.target.checked ? '1' : '0'); } catch (_) {}
  });

  // Stage 1: Explore Rolls & Compare Mode
  const rollExplore = (count) => {
    const prov = getProviderMeta(state.project?.active_provider);
    if (prov && !prov.status?.ready && prov.id !== 'mock_studio') {
      toast(`${prov.name} isn't running yet — start its GPU or configure credentials to roll.`, 'info');
      openProvidersDrawer(prov.id === 'minimax_h3' ? 'runpod' : 'providers');
      return;
    }
    const prefs = loadRecipePrefs(state.project?.id);
    const rawVal = ($('#positiveInput').value || '').trim();
    const varsVal = buildAssembledVariablesText(state.project).trim();
    const effectiveCustom = (prefs.mode !== 'override' && rawVal === varsVal) ? '' : rawVal;
    return runGeneration({
      stage: 'explore',
      framing: state.framing,
      views: ['front'],
      count,
      quality_tier: state.quality,
      seed: Number($('#seedInput').value) || state.project.seed,
      seed_locked: state.project.seed_locked,
      seed_mode: 'increment',
      use_pose_guide: $('#usePoseGuideToggle').checked,
      coverage_mode: state.framing === 'full_body' && !$('#dualGreyNudeToggle').checked ? 'unobstructed_anatomy' : undefined,
      include_studio_wear: false,
      dual_grey_and_nude: $('#dualGreyNudeToggle').checked,
      custom_positive: effectiveCustom,
      custom_negative: $('#negativeInput').value,
    });
  };
  $('#roll1Btn').addEventListener('click', () => rollExplore(1));
  $('#roll2Btn').addEventListener('click', () => rollExplore(2));
  $('#roll4Btn').addEventListener('click', () => rollExplore(4));
  $('#emptyRoll1Btn').addEventListener('click', () => rollExplore(1));
  $('#emptyRoll4Btn').addEventListener('click', () => rollExplore(4));
  for (const b of $$('#exploreFilterSeg button')) {
    b.addEventListener('click', () => {
      state.exploreFilter = b.dataset.filter;
      for (const x of $$('#exploreFilterSeg button')) x.classList.toggle('active', x === b);
      renderExplore();
    });
  }
  $('#groupByPromptBtn')?.addEventListener('click', () => {
    state.groupByPrompt = !state.groupByPrompt;
    try { localStorage.setItem('thrum_group_by_prompt', state.groupByPrompt ? '1' : '0'); } catch (_) {}
    renderExplore();
  });
  $('#selectModeBtn').addEventListener('click', () => {
    state.selectMode = !state.selectMode;
    if (state.selectMode) {
      state.compareMode = false;
      state.compareIds = [];
    } else {
      state.selectedRollIds = [];
    }
    renderExplore();
  });
  $('#cancelSelectBtn').addEventListener('click', () => {
    state.selectMode = false;
    state.selectedRollIds = [];
    renderExplore();
  });
  $('#bulkSelectAllBtn').addEventListener('click', () => {
    let grps = buildExploreRollGroups(state.project);
    if (state.exploreFilter === 'starred') grps = grps.filter((grp) => grp.sfw?.starred || grp.nsfw?.starred);
    else if (state.exploreFilter === 'portrait') grps = grps.filter((grp) => grp.active.framing === 'portrait');
    else if (state.exploreFilter === 'full_body') grps = grps.filter((grp) => grp.active.framing === 'full_body');
    state.selectedRollIds = grps.flatMap((grp) => grp.allIds);
    renderExplore();
  });
  $('#bulkSelectUnstarredBtn').addEventListener('click', () => {
    let grps = buildExploreRollGroups(state.project);
    if (state.exploreFilter === 'starred') grps = grps.filter((grp) => grp.sfw?.starred || grp.nsfw?.starred);
    else if (state.exploreFilter === 'portrait') grps = grps.filter((grp) => grp.active.framing === 'portrait');
    else if (state.exploreFilter === 'full_body') grps = grps.filter((grp) => grp.active.framing === 'full_body');
    state.selectedRollIds = grps.filter((grp) => !(grp.sfw?.starred || grp.nsfw?.starred)).flatMap((grp) => grp.allIds);
    renderExplore();
  });
  $('#bulkClearBtn').addEventListener('click', () => {
    state.selectedRollIds = [];
    renderExplore();
  });
  $('#bulkDeleteBtn').addEventListener('click', () => {
    const picked = [...state.selectedRollIds];
    if (!picked.length || !state.project) return;
    const idsSet = new Set();
    for (const gid of picked) {
      const grp = findPairGroupForGen(gid);
      if (grp) grp.allIds.forEach((x) => idsSet.add(x));
      else idsSet.add(gid);
    }
    const ids = Array.from(idsSet);
    const projId = state.project.id;
    runUndoableAction({
      message: `Deleted ${picked.length} selected roll${picked.length === 1 ? '' : 's'}`,
      applyOptimistic: () => {
        ids.forEach((id) => state.hiddenGenIds.add(id));
        state.selectedRollIds = [];
        state.selectMode = false;
        if (ids.includes(state.selectedGenId)) state.selectedGenId = null;
        renderAll();
      },
      rollbackOptimistic: () => {
        ids.forEach((id) => state.hiddenGenIds.delete(id));
        renderAll();
      },
      commitAction: async () => {
        for (const gid of ids) {
          try {
            await api(`/api/projects/${encodeURIComponent(projId)}/generations/${encodeURIComponent(gid)}`, { method: 'DELETE' });
          } catch (_) {}
          state.hiddenGenIds.delete(gid);
        }
        if (state.project?.id === projId) {
          state.project = await api(`/api/projects/${encodeURIComponent(projId)}`);
          await refreshProjectsList();
          renderAll();
        }
      },
    });
  });

  $('#compareModeBtn').addEventListener('click', () => {
    state.compareMode = !state.compareMode;
    if (state.compareMode) {
      state.selectMode = false;
      state.selectedRollIds = [];
    }
    state.compareIds = [];
    renderExplore();
  });
  $('#cancelCompareBtn').addEventListener('click', () => {
    state.compareMode = false;
    state.compareIds = [];
    renderExplore();
  });
  $('#openCompareNowBtn').addEventListener('click', openCompareModal);
  $('#closeCompareBtn').addEventListener('click', () => { closeManagedOverlay($('#compareModal')); });

  // Stage 2: High-res promotion (consolidated into Workbench; legacy buttons guarded)
  const runConfirm = (tier) => runGeneration({
    stage: 'confirm',
    framing: state.framing,
    views: ['front'],
    count: 1,
    quality_tier: tier,
    seed: Number($('#seedInput').value) || state.project.seed,
    seed_locked: true,
    parent_id: state.selectedGenId,
    use_pose_guide: $('#usePoseGuideToggle').checked,
    include_studio_wear: $('#studioWearToggle').checked,
    dual_grey_and_nude: $('#dualGreyNudeToggle').checked,
    custom_positive: $('#positiveInput').value,
    custom_negative: $('#negativeInput').value,
  });
  $('#confirm2kBtn')?.addEventListener('click', () => runConfirm('confirm'));
  $('#confirm4kBtn')?.addEventListener('click', () => runConfirm('master'));

  // Stage 3: Wardrobe & Hair
  const collectLookPayload = () => ({
    name: $('#lookNameInput').value.trim() || `Look ${state.project.looks.length + 1}`,
    hair_style: $('#lookHairStyle').value.trim(),
    hair_color: $('#lookHairColor').value.trim(),
    facial_hair: $('#lookFacialHair').value.trim() || 'none',
    outfit: $('#lookOutfit').value.trim(),
    footwear: $('#lookFootwear').value.trim(),
    accessories: $('#lookAccessories').value.trim() || 'none',
  });
  const ensureActiveLookSaved = async () => {
    const lkId = state.project.active_look_id;
    if (!lkId) {
      const created = await api(`/api/projects/${encodeURIComponent(state.project.id)}/looks`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(collectLookPayload()),
      });
      await reloadProjectInPlace();
      return created.id;
    }
    await api(`/api/projects/${encodeURIComponent(state.project.id)}/looks/${lkId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(collectLookPayload()),
    });
    await reloadProjectInPlace();
    return lkId;
  };
  $('#newLookBtn').addEventListener('click', async () => {
    const created = await api(`/api/projects/${encodeURIComponent(state.project.id)}/looks`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: `Look ${state.project.looks.length + 1}`,
        hair_style: '',
        hair_color: '',
        facial_hair: 'none',
        outfit: '',
        footwear: '',
        accessories: 'none',
      }),
    });
    await reloadProjectInPlace();
    toast(`Created "${created.name}"`, 'ok');
  });
  $('#saveLookBtn').addEventListener('click', async () => {
    await ensureActiveLookSaved();
    toast('Look saved', 'ok');
  });
  const rollWardrobe = async (count) => {
    const lookId = await ensureActiveLookSaved();
    return runGeneration({
      stage: 'wardrobe',
      framing: state.wardrobeFraming,
      views: ['front'],
      count,
      quality_tier: state.quality === 'draft' ? 'confirm' : state.quality,
      look_id: lookId,
      seed: state.project.seed,
      seed_locked: state.project.seed_locked,
      use_pose_guide: false,
    });
  };
  $('#rollLookBtn').addEventListener('click', () => rollWardrobe(1));
  $('#rollLook2Btn').addEventListener('click', () => rollWardrobe(2));
  $('#goToTurnaroundBtn')?.addEventListener('click', () => switchStage('turnaround'));
  $('#wardrobeToggleCompareBtn')?.addEventListener('click', () => {
    state.wardrobeCompareOpen = !state.wardrobeCompareOpen;
    renderWardrobe();
  });

  // Stage 4: 10-Point Rotation
  $('#turnCoverageSelect')?.addEventListener('change', (e) => {
    patchProject({ active_coverage: e.target.value }).then(() => {
      if ($('#turnCompiledDetails').open) refreshTurnCompiledPrompt();
    });
  });
  for (const b of $$('#turnChannelSeg button')) {
    b.addEventListener('click', () => {
      state.turnChannel = b.dataset.ch;
      for (const x of $$('#turnChannelSeg button')) x.classList.toggle('active', x === b);
      renderTurnaround();
    });
  }
  $('#turnCompareTargetSelect')?.addEventListener('change', (e) => {
    state.turnCompareTarget = e.target.value || 'none';
    renderTurnaround();
  });
  $('#guideOpacity')?.addEventListener('input', (e) => {
    state.guideOpacity = Number(e.target.value);
    if ($('#guideOpacityOut')) $('#guideOpacityOut').textContent = `${state.guideOpacity}%`;
    renderTurnaround();
  });

  // Compact Turntable Orbit Bar buttons (zoom/pan handled by shared P1 turnComparator)
  $('#orbitPrevBtn').addEventListener('click', () => stepOrbit(-1));
  $('#orbitNextBtn').addEventListener('click', () => stepOrbit(1));
  $('#orbitAboveBtn').addEventListener('click', () => { state.activeTurnView = 'above'; renderTurnaround(); });
  $('#orbitBelowBtn').addEventListener('click', () => { state.activeTurnView = 'below'; renderTurnaround(); });

  const runTurnViews = (views, retryNote = '') => {
    const prov = getProviderMeta(state.project?.active_provider);
    if (!prov?.status?.ready) {
      const reason = prov?.status?.detail || `${prov?.name || 'Active model'} isn't ready yet`;
      state.lastTurnError = prov?.id === 'minimax_h3'
        ? `${reason}. Start or connect your MiniMax H3 GPU in Cloud GPU setup to render.`
        : `${reason}. Configure ${prov?.name || 'your model'} before rendering.`;
      renderTurnaround();
      toast(state.lastTurnError, 'err');
      openProvidersDrawer(prov?.id === 'minimax_h3' ? 'runpod' : 'providers');
      return;
    }
    const covMode = state.project.active_coverage === 'feathered_blue_pigment'
      ? 'unobstructed_anatomy'
      : state.project.active_coverage;
    runGeneration({
      stage: 'turnaround',
      framing: 'full_body',
      views,
      count: 1,
      quality_tier: state.quality,
      seed: state.project.seed,
      seed_locked: true,
      pose_preset: state.project.active_pose,
      coverage_mode: covMode,
      guide_style: state.project.guide_style,
      use_pose_guide: true,
      retry_note: retryNote,
    });
  };
  $('#runWave1Btn').addEventListener('click', () => runTurnViews(['front', 'back', 'west', 'east']));
  $('#runWave2Btn').addEventListener('click', () => runTurnViews(['front_west', 'front_east', 'back_west', 'back_east', 'above', 'below']));
  $('#runAll10Btn').addEventListener('click', () => runTurnViews(state.bootstrap.views_10.map((v) => v.id)));
  $('#rerollAngleBtn').addEventListener('click', () => runTurnViews([state.activeTurnView], $('#angleRetryNote').value.trim()));
  $('#goToHandoffBtn')?.addEventListener('click', () => switchStage('handoff'));
  $('#runMapsBtn').addEventListener('click', async () => {
    try {
      const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/maps`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ views: [], provider_id: state.project.active_provider }),
      });
      watchJob(res.job);
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Render Queue Drawer & Quick Openers (Top Bar, Job Banner, Stage 4 Inline Card)
  $('#queueTopPill')?.addEventListener('click', openQueueDrawer);
  $('#jobBannerQueueBtn')?.addEventListener('click', openQueueDrawer);
  $('#openQueueFromTurnBtn')?.addEventListener('click', openQueueDrawer);
  $('#closeQueueModalBtn')?.addEventListener('click', closeQueueDrawer);
  $('#queueModal')?.addEventListener('click', (e) => {
    if (e.target === $('#queueModal')) closeQueueDrawer();
  });
  $('#queueClearBtn')?.addEventListener('click', async () => {
    try {
      await api('/api/jobs/clear', { method: 'POST' });
      await refreshJobsQueue();
      toast('Cleared finished queue history', 'ok');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Stage 5: 3D Export (with Pre-Sculpt Reference Audit Gate)
  $('#exportSculptBtn').addEventListener('click', async () => {
    const box = $('#exportResultBox');
    const doExport = async (overrideGate) => {
      const resp = await fetch(`/api/projects/${encodeURIComponent(state.project.id)}/export-sculpt`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ override_gate: Boolean(overrideGate), generate_sheet: true }),
      });
      const payload = await resp.json().catch(() => ({}));
      if (resp.status === 422 && payload?.detail?.audit) {
        const audit = payload.detail.audit;
        const reasons = (audit.blocking_reasons || []).slice(0, 8).map((r) => `<li>${escapeHtml(r)}</li>`).join('');
        const firstFailView = Object.entries(audit.views || {}).find(([, v]) => v && v.passed === false)?.[0]
          || (audit.blocking_reasons?.[0]?.match(/^([a-z_]+):/i)?.[1])
          || 'front';
        box.hidden = false;
        box.innerHTML = `
          <strong style="color:var(--bad);">✗ Pre-Sculpt Reference Audit Flagged ${audit.blocking_count} Blocking Issue(s)</strong>
          <ul class="muted-xs" style="margin:6px 0 8px 18px;">${reasons}</ul>
          <button id="jumpFailingTurnBtn" type="button" class="btn btn-sm btn-accent">Inspect Failing Angle in 3 · Turnaround →</button>
        `;
        toast('Pre-sculpt reference audit flagged turnaround views to fix', 'err');
        $('#jumpFailingTurnBtn')?.addEventListener('click', () => {
          state.activeTurnView = firstFailView;
          switchStage('turnaround');
        });
        return;
      }
      if (!resp.ok) {
        throw new Error(typeof payload.detail === 'string' ? payload.detail : (payload.detail?.message || `HTTP ${resp.status}`));
      }
      box.hidden = false;
      const gateTag = payload.reference_audit?.gate_overridden
        ? ' <span style="color:var(--warn);">(gate overridden)</span>'
        : ' <span style="color:var(--ok);">(audit passed)</span>';
      box.innerHTML = `
        <strong>✓ Exported 3D Sculpt Package (${payload.views_completed}/${payload.views_total} views)${gateTag}</strong>
        <div>Saved to <code>${escapeHtml(payload.export_dir || '')}</code></div>
        <div class="muted-xs" style="margin-top:6px;">Includes <code>views/</code>, <code>guides/</code>, <code>maps/</code>, <code>reference_audit.json</code>, <code>reference_audit_sheet.png</code>, <code>cameras.json</code>, <code>recipe.json</code>, and <code>sculpt_package.json</code>.</div>
      `;
      toast('Sculpt package exported!', 'ok');
    };
    try {
      await doExport(false);
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Inspect Modal actions
  $('#closeInspectBtn').addEventListener('click', () => { closeManagedOverlay($('#inspectModal')); });
  $('#inspectStarBtn').addEventListener('click', async () => {
    const g = getGen(state.inspectGenId);
    if (!g) return;
    const grp = findPairGroupForGen(g.id);
    const ids = grp ? grp.allIds : [g.id];
    const nextStar = !(grp ? (grp.sfw?.starred || grp.nsfw?.starred) : g.starred);
    for (const id of ids) {
      await patchGeneration(id, { starred: nextStar });
    }
    openInspectModal(g.id, { preserveZoom: true });
  });
  $('#inspectLockSeedBtn').addEventListener('click', async () => {
    const g = getGen(state.inspectGenId);
    if (!g) return;
    await patchProject({ seed: g.seed, seed_locked: true });
    toast(`Locked seed ${g.seed}`, 'ok');
  });
  $('#inspectPromoteConfirmBtn').addEventListener('click', async () => {
    const g = getGen(state.inspectGenId);
    if (!g) return;
    closeManagedOverlay($('#inspectModal'));
    const cand = findCandidateForGen(g.id);
    if (cand) {
      openCandidateWorkbench(cand.id, { genId: g.id });
    } else {
      await runGeneration({
        stage: g.stage === 'wardrobe' ? 'wardrobe' : 'confirm',
        framing: g.framing || state.framing,
        views: [g.view || 'front'],
        count: 1,
        quality_tier: 'confirm',
        look_id: g.look_id || state.project?.active_look_id,
        seed: g.seed,
        seed_locked: true,
        parent_id: g.id,
        custom_positive: g.prompt || undefined,
      });
    }
  });
  $('#inspectHeroBtn').addEventListener('click', async () => {
    const g = getGen(state.inspectGenId);
    if (!g) return;
    await patchGeneration(g.id, { pin_hero_front: true });
    toast('Pinned as Hero Front!', 'ok');
    $('#inspectModal').hidden = true;
  });
  $('#inspectPrevBtn').addEventListener('click', () => stepInspectRoll(-1));
  $('#inspectNextBtn').addEventListener('click', () => stepInspectRoll(1));
  $('#inspectZoomResetBtn').addEventListener('click', resetInspectZoom);

  // Native Mac trackpad pinch-to-zoom, two-finger pan, drag-pan & double-click zoom in Inspect modal
  const iw = $('#inspectImgWrap');
  let draggingInspect = false;
  let inspectDragStart = { x: 0, y: 0 };
  const zoomInspectAt = (nextZoom, clientX, clientY) => {
    const clamped = Math.max(0.6, Math.min(8, nextZoom));
    const rect = iw.getBoundingClientRect();
    const cx = clientX - (rect.left + rect.width / 2);
    const cy = clientY - (rect.top + rect.height / 2);
    const ratio = clamped / state.inspectZoom;
    state.inspectPan = {
      x: cx - (cx - state.inspectPan.x) * ratio,
      y: cy - (cy - state.inspectPan.y) * ratio,
    };
    state.inspectZoom = clamped;
    applyInspectTransform();
  };
  iw.addEventListener('wheel', (e) => {
    e.preventDefault();
    const isPinch = e.ctrlKey || e.metaKey || e.altKey;
    const isDiscreteMouseWheel = e.deltaMode !== 0;
    if (isPinch) {
      const clampedDy = Math.max(-60, Math.min(60, e.deltaY));
      zoomInspectAt(state.inspectZoom * Math.exp(-clampedDy * 0.012), e.clientX, e.clientY);
    } else if (isDiscreteMouseWheel) {
      zoomInspectAt(state.inspectZoom * (e.deltaY < 0 ? 1.12 : 1 / 1.12), e.clientX, e.clientY);
    } else if (state.inspectZoom > 1.01) {
      state.inspectPan = { x: state.inspectPan.x - e.deltaX, y: state.inspectPan.y - e.deltaY };
      applyInspectTransform();
    }
  }, { passive: false });
  let inspectGestureBase = 1;
  iw.addEventListener('gesturestart', (e) => { e.preventDefault(); inspectGestureBase = state.inspectZoom; }, { passive: false });
  iw.addEventListener('gesturechange', (e) => { e.preventDefault(); zoomInspectAt(inspectGestureBase * e.scale, e.clientX, e.clientY); }, { passive: false });
  iw.addEventListener('dblclick', (e) => {
    if (e.target.closest('button')) return;
    if (Math.abs(state.inspectZoom - 1) > 0.15) resetInspectZoom();
    else zoomInspectAt(2.5, e.clientX, e.clientY);
  });
  iw.addEventListener('pointerdown', (e) => {
    if (e.target.closest('button')) return;
    draggingInspect = true;
    iw.style.cursor = 'grabbing';
    inspectDragStart = { x: e.clientX - state.inspectPan.x, y: e.clientY - state.inspectPan.y };
  });
  window.addEventListener('pointermove', (e) => {
    if (!draggingInspect) return;
    state.inspectPan = { x: e.clientX - inspectDragStart.x, y: e.clientY - inspectDragStart.y };
    applyInspectTransform();
  });
  window.addEventListener('pointerup', () => {
    if (!draggingInspect) return;
    draggingInspect = false;
    iw.style.cursor = '';
  });
  $('#inspectSeedLockToggle').addEventListener('click', async () => {
    const s = Number($('#inspectSeedInput').value) || state.project.seed;
    const nextLocked = !(state.project.seed_locked && Number(state.project.seed) === s);
    await patchProject({ seed: s, seed_locked: nextLocked });
    $('#inspectSeedLockToggle').textContent = nextLocked ? '🔒' : '🎲';
    $('#inspectSeedLockToggle').classList.toggle('locked', nextLocked);
    toast(nextLocked ? `Locked seed ${s}` : 'Seed unlocked (random)', 'ok');
  });
  $('#inspectSeedShuffleBtn').addEventListener('click', () => {
    $('#inspectSeedInput').value = Math.floor(100000 + Math.random() * 899999999);
  });
  $('#inspectApplySeedBtn').addEventListener('click', async () => {
    const s = Number($('#inspectSeedInput').value) || state.project.seed;
    await patchProject({ seed: s, seed_locked: true });
    $('#inspectSeedLockToggle').textContent = '🔒';
    $('#inspectSeedLockToggle').classList.add('locked');
    toast(`Applied & locked seed ${s}`, 'ok');
  });
  $('#inspectSavePromptBtn').addEventListener('click', async () => {
    const p = $('#inspectPromptEdit').value;
    const s = Number($('#inspectSeedInput').value) || state.project.seed;
    await patchProject({ positive_template: p, seed: s });
    $('#positiveInput').value = p;
    toast('Prompt & seed applied to composer', 'ok');
  });
  const rerollFromInspect = async (count) => {
    const g = getGen(state.inspectGenId);
    const promptEl = $('#inspectPromptEdit');
    const edited = promptEl.value;
    const keepVariablesMode = promptEl.dataset.fromVariables === '1' && edited.trim() === (promptEl.dataset.initialPrompt || '').trim();
    const p = keepVariablesMode ? '' : edited;
    const s = Number($('#inspectSeedInput').value) || g?.seed || state.project.seed;
    const locked = $('#inspectSeedLockToggle').classList.contains('locked');
    await patchProject({ positive_template: p, seed: s, seed_locked: locked });
    $('#positiveInput').value = p;
    $('#inspectModal').hidden = true;
    await runGeneration({
      stage: 'explore',
      framing: g?.framing || state.framing,
      views: ['front'],
      count,
      quality_tier: state.quality,
      seed: s,
      seed_locked: locked,
      seed_mode: 'increment',
      use_pose_guide: $('#usePoseGuideToggle').checked,
      coverage_mode: state.framing === 'full_body' && !$('#dualGreyNudeToggle').checked ? 'unobstructed_anatomy' : undefined,
      include_studio_wear: false,
      dual_grey_and_nude: $('#dualGreyNudeToggle').checked,
      custom_positive: p,
      custom_negative: $('#negativeInput').value,
    });
  };
  $('#inspectReroll1Btn').addEventListener('click', () => rerollFromInspect(1));
  $('#inspectReroll4Btn').addEventListener('click', () => rerollFromInspect(4));

  $('#inspectDeleteBtn').addEventListener('click', () => {
    const g = getGen(state.inspectGenId);
    if (!g) return;
    const grp = findPairGroupForGen(g.id);
    const ids = grp ? grp.allIds : [g.id];
    const projId = state.project.id;
    const beforeList = getInspectableRolls();
    const curIdx = beforeList.findIndex((x) => x.id === g.id);

    runUndoableAction({
      message: ids.length > 1 ? 'Deleted paired roll' : 'Deleted roll',
      applyOptimistic: () => {
        ids.forEach((id) => state.hiddenGenIds.add(id));
        if (ids.includes(state.selectedGenId)) state.selectedGenId = null;
        renderAll();
        const afterList = getInspectableRolls();
        if (afterList.length > 0) {
          const nextItem = afterList[Math.min(Math.max(0, curIdx), afterList.length - 1)];
          openInspectModal(nextItem.id, { preserveZoom: true });
        } else {
          $('#inspectModal').hidden = true;
        }
      },
      rollbackOptimistic: () => {
        ids.forEach((id) => state.hiddenGenIds.delete(id));
        renderAll();
        openInspectModal(g.id, { preserveZoom: true });
      },
      commitAction: async () => {
        for (const id of ids) {
          await api(`/api/projects/${encodeURIComponent(projId)}/generations/${encodeURIComponent(id)}`, { method: 'DELETE' });
          state.hiddenGenIds.delete(id);
        }
        if (state.project?.id === projId) {
          state.project = await api(`/api/projects/${encodeURIComponent(projId)}`);
          await refreshProjectsList();
          renderAll();
        }
      },
    });
  });

  // Keyboard activation (Enter / Space) for focusable visual cards & tiles
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    const t = e.target;
    if (!t || ['BUTTON', 'A', 'INPUT', 'TEXTAREA', 'SELECT', 'SUMMARY'].includes(t.tagName)) return;
    if (t.getAttribute?.('role') === 'button' || t.matches?.('[data-open-id], [data-inspect], .turn-tile, .overview-ref-tile')) {
      e.preventDefault();
      t.click();
    }
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (!$('#modelPopover').hidden) {
        toggleModelPopover(false);
        return;
      }
      if (closeTopManagedOverlay()) return;
      if (state.selectMode) {
        state.selectMode = false;
        state.selectedRollIds = [];
        renderExplore();
        return;
      }
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'a') {
      const inField = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);
      if (!inField && state.view === 'studio' && state.stage === 'explore' && !state.activeCandidateId) {
        e.preventDefault();
        state.selectMode = true;
        state.compareMode = false;
        state.selectedRollIds = buildExploreRollGroups(state.project).flatMap((grp) => grp.allIds);
        renderExplore();
        return;
      }
    }
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      if (e.target?.closest?.('.tweak-thread-card, #candidateWorkbench, #inspectModal, #newCharModal, #newVersionModal, #providersModal')) {
        return;
      }
      e.preventDefault();
      const prov = getProviderMeta(state.project?.active_provider);
      if (!prov?.status?.ready) {
        toast(`${prov?.name || 'Selected model'} isn't ready yet — start its GPU or configure credentials first.`, 'err');
        return;
      }
      if (state.stage === 'explore') rollExplore(4);
      else if (state.stage === 'confirm') runConfirm('confirm');
      else if (state.stage === 'wardrobe') rollWardrobe(1);
      else if (state.stage === 'turnaround') runTurnViews([state.activeTurnView], $('#angleRetryNote').value.trim());
      return;
    }
    const inInput = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);
    if (inInput || e.target?.closest?.('.p1-comparator, .tweak-thread-card')) return;
    if (e.shiftKey && e.key.toLowerCase() === 'p') {
      e.preventDefault();
      state.sfwMode = !state.sfwMode;
      applySfwMode({ rerender: true });
      toast(state.sfwMode ? 'SFW mode on (showing grey studio wear)' : 'SFW mode off (showing bare layers)');
      return;
    }
    if (!$('#inspectModal').hidden && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      e.preventDefault();
      stepInspectRoll(e.key === 'ArrowRight' ? 1 : -1);
      return;
    }
    if (state.stage === 'confirm' && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      const candidates = buildExploreRollGroups(state.project).map((grp) => grp.active);
      if (candidates.length > 1) {
        e.preventDefault();
        const curIdx = Math.max(0, candidates.findIndex((x) => x.id === state.selectedGenId));
        const dir = e.key === 'ArrowRight' ? 1 : -1;
        state.selectedGenId = candidates[(curIdx + dir + candidates.length) % candidates.length].id;
        syncStudioUrl({ push: false });
        renderConfirm();
      }
      return;
    }
    if (state.stage === 'explore' && state.activeCandidateId && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      e.preventDefault();
      stepWorkbenchCandidate(e.key === 'ArrowRight' ? 1 : -1);
      return;
    }
    if (state.stage === 'turnaround' && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      e.preventDefault();
      stepOrbit(e.key === 'ArrowRight' ? 1 : -1);
    }
  });
}

function buildAssembledVariablesText(proj) {
  return assembleOrderedTraitProse(proj);
}

function renderPromptBreakdownChips(proj, isOverridden) {
  const row = $('#promptChipsRow');
  if (!row || !proj) return;
  const dna = proj.dna || {};
  const chips = [];

  const idLabel = [
    dna.age ? `${dna.age}yo` : '',
    dna.gender_presentation || '',
    dna.height_cm ? `${dna.height_cm}cm` : '',
  ].filter(Boolean).join(' ');
  if (idLabel) chips.push({ key: 'Identity', val: idLabel, dnaField: 'gender_presentation', harness: false });
  if (dna.ancestry_complexion) chips.push({ key: 'Skin', val: dna.ancestry_complexion, dnaField: 'ancestry_complexion', harness: false });
  if (dna.build) chips.push({ key: 'Build', val: dna.build, dnaField: 'build', harness: false });
  if (dna.face_structure) chips.push({ key: 'Face', val: dna.face_structure, dnaField: 'face_structure', harness: false });
  if (dna.eyes) chips.push({ key: 'Eyes', val: dna.eyes, dnaField: 'eyes', harness: false });
  if (dna.nose_lips) chips.push({ key: 'Nose/Lips', val: dna.nose_lips, dnaField: 'nose_lips', harness: false });
  if (dna.distinctive_marks) chips.push({ key: 'Marks', val: dna.distinctive_marks, dnaField: 'distinctive_marks', harness: false });

  // Harness additions shown in order right after variables
  const poseMeta = (state.bootstrap?.pose_presets || []).find((p) => p.id === proj.active_pose);
  if (state.framing === 'full_body') {
    chips.push({ key: 'Harness · Pose', val: poseMeta?.short_label || proj.active_pose || 'Forward-W', harness: true });
    const useSw = proj.default_studio_wear !== false;
    const dual = Boolean($('#dualGreyNudeToggle')?.checked);
    chips.push({
      key: 'Harness · Layer',
      val: dual ? 'Grey + Bare pair' : (useSw ? 'Studio Grey' : 'Clothed / Bare'),
      harness: true,
    });
  } else {
    chips.push({ key: 'Harness · Framing', val: '105mm Portrait Bust', harness: true });
  }
  const styleLbl = lightLabel(proj.style_preset, '85mm f/8 Studio Light');
  chips.push({ key: 'Harness · Optics', val: styleLbl, harness: true });

  row.innerHTML = chips.map((c, idx) => `
    <button type="button" class="prompt-chip ${c.harness ? 'is-harness' : ''} ${(!c.harness && isOverridden) ? 'is-overridden' : ''}" data-chip-idx="${idx}" title="${escapeHtml(c.harness ? 'Click to inspect exact harness text' : `Click to edit ${c.key} variable`)}: ${escapeHtml(c.val)}">
      <span class="prompt-chip-k">${escapeHtml(c.key)}</span>
      <span class="prompt-chip-v">${escapeHtml(c.val)}</span>
    </button>
  `).join('');

  for (const btn of row.querySelectorAll('[data-chip-idx]')) {
    const c = chips[Number(btn.dataset.chipIdx)];
    btn.addEventListener('click', () => {
      if (c.harness) {
        const peek = $('#livePromptPeek');
        if (peek) {
          peek.hidden = !peek.hidden;
          if (!peek.hidden) refreshLivePromptPeek();
        }
      } else if (c.dnaField) {
        openCastingToolsDrawer('dna');
        setTimeout(() => {
          const inp = document.querySelector(`[data-dna="${c.dnaField}"]`);
          if (inp) {
            inp.scrollIntoView({ behavior: 'smooth', block: 'center' });
            inp.focus();
          }
        }, 60);
      }
    });
  }
}

async function materializeVariablesIntoPromptBox() {
  if (!state.project) return;
  const assembled = buildAssembledVariablesText(state.project);
  if (!assembled) {
    toast('No character variables to copy yet', 'info');
    return;
  }
  const ta = $('#positiveInput');
  if (ta) {
    ta.value = assembled;
    ta.style.height = 'auto';
    ta.style.height = `${Math.min(160, Math.max(56, ta.scrollHeight))}px`;
    ta.focus();
  }
  await patchProject({ positive_template: assembled });
  toast('Copied variables into the prompt box — edit or reorder freely!', 'ok');
}

async function refreshLivePromptPeek() {
  const proj = state.project;
  const body = $('#livePromptPeekBody');
  if (!proj || !body) return;
  body.textContent = 'Compiling exact prompt…';
  try {
    const res = await api(`/api/projects/${encodeURIComponent(proj.id)}/compile-prompt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        stage: 'explore',
        framing: state.framing,
        view_id: 'front',
        provider_id: proj.active_provider,
        pose_preset: state.framing === 'portrait' ? 'portrait_bust' : proj.active_pose,
        use_pose_guide: Boolean($('#usePoseGuideToggle')?.checked),
        include_studio_wear: proj.default_studio_wear !== false,
      }),
    });
    const paras = String(res.positive || '').split(/\n\n+/).map((p) => p.trim()).filter(Boolean);
    const harnessParas = (paras.length > 1 ? paras.slice(1) : paras).map((p) => (
      p.replace(/<Picture\s+(\d+)>/gi, '[Ref $1]').replace(/<Subject\s+\d+>/gi, '[Character]')
    ));
    body.textContent = harnessParas.join('\n\n') || '(No harness additions)';
  } catch (err) {
    body.textContent = `Could not compile prompt: ${err.message}`;
  }
}

function stepOrbit(dir) {
  const ring = state.bootstrap?.orbit_ring || [];
  if (!ring.length) return;
  const curIdx = Math.max(0, ring.indexOf(state.activeTurnView));
  state.activeTurnView = ring[(curIdx + dir + ring.length) % ring.length];
  renderTurnaround();
}

// ==========================================================================
// Character Overview Hub & In-Place Candidate Workbench
// ==========================================================================

const WB_LAYERS = [
  { id: 'clothed', label: 'Initial Clothed', short: 'Clothed', stageable: false },
  { id: 'studio_grey', label: 'Studio Grey (SFW)', short: 'Grey', stageable: true },
  { id: 'bare', label: 'Bare (Sculpt Source)', short: 'Bare', stageable: true },
  { id: 'bald_sculpt', label: 'Bald Sculpt Ref', short: 'Bald', stageable: true },
];

const WB_ANGLES = [
  { id: 'front', label: 'Front 0°' },
  { id: 'west', label: 'Left 90°' },
  { id: 'east', label: 'Right −90°' },
  { id: 'back', label: 'Back 180°' },
];

function getLockedCandidate(proj) {
  if (!proj) return null;
  const cands = proj.candidates || [];
  if (proj.locked_candidate_id) {
    const found = cands.find((c) => c.id === proj.locked_candidate_id);
    if (found) return found;
  }
  return cands.find((c) => c.status === 'locked') || null;
}

function findCandidateForGen(genId) {
  const proj = state.project;
  if (!proj || !genId) return null;
  const cand = rollOf(getGen(genId), (proj.candidates || []).filter((c) => !state.hiddenCandIds.has(c.id)));
  return cand || (genId === proj.hero_front_id ? getLockedCandidate(proj) : null);
}

function getCandidateDisplayGen(cand, { view = 'front', preferredLayer = null } = {}) {
  if (!cand) return null;
  const slots = cand.slots || {};
  const vmap = slots[view] || slots.front || {};
  if (preferredLayer && vmap[preferredLayer]) {
    const g = getGen(vmap[preferredLayer]);
    if (g) return g;
  }
  const order = state.sfwMode
    ? ['clothed', 'studio_grey', 'bare', 'bald_sculpt']
    : ['bare', 'bald_sculpt', 'studio_grey', 'clothed'];
  for (const lyr of order) {
    if (vmap[lyr]) {
      const g = getGen(vmap[lyr]);
      if (g) return g;
    }
  }
  return getGen(cand.root_generation_id) || null;
}

function renderOverview() {
  const proj = state.project;
  const idCard = $('#overviewIdentityCard');
  const refsStrip = $('#overviewRefsStrip');
  const pipeGrid = $('#overviewPipelineGrid');
  const checklistEl = $('#overviewChecklist');
  if (!proj || !idCard || !refsStrip || !pipeGrid) return;

  const cands = proj.candidates || [];
  const locked = getLockedCandidate(proj);
  let heroGen = locked
    ? getCandidateDisplayGen(locked, { view: 'front', preferredLayer: state.overviewHeroLayer })
    : getGen(proj.hero_front_id);
  if (state.overviewHeroLayer === 'bald_sculpt' && !locked?.slots?.front?.bald_sculpt && proj.turnaround_slots?.front) {
    heroGen = getGen(proj.turnaround_slots.front) || heroGen;
  }
  const turnCount = Object.keys(proj.turnaround_slots || {}).length;
  const hasBareOrBald = Boolean(
    locked && (
      (locked.slots?.front?.bare)
      || (locked.slots?.front?.bald_sculpt)
      || (proj.turnaround_slots?.front)
    )
  );
  const angleCount = locked ? Object.keys(locked.slots || {}).length : 0;

  // 1. Identity Anchor Hero Card
  if (heroGen) {
    const faceCropRel = locked?.face_crop_relpath || proj.sculpt_face_crop_relpath || heroGen.face_crop_relpath;
    const lockedLabel = locked ? (locked.label || `Seed ${locked.seed}`) : `Seed ${heroGen.seed}`;
    const frontSlots = locked?.slots?.front || {};
    const activeOvLayer = state.overviewHeroLayer || heroGen.layer || 'studio_grey';
    const layerPills = WB_LAYERS.map((l) => {
      const has = Boolean(frontSlots[l.id] || (l.id === 'bald_sculpt' && proj.turnaround_slots?.front));
      const isCur = has && activeOvLayer === l.id;
      if (has) {
        return `<button type="button" class="mini-badge ${isCur ? 'accent' : 'ok'}" data-ov-peel="${l.id}" style="border:none;cursor:pointer;" data-tip="Preview ${escapeHtml(l.label)} layer on Overview">✓ ${escapeHtml(l.short)}</button>`;
      }
      return `<span class="mini-badge" data-tip="Peel ${escapeHtml(l.label)} in Workbench">${escapeHtml(l.short)}</span>`;
    }).join('');
    const dnaSummary = (locked?.prompt_snapshot || proj.positive_template || [
      proj.dna?.age ? `${proj.dna.age}yo` : '',
      proj.dna?.gender_presentation || '',
      proj.dna?.ancestry_complexion || '',
      proj.dna?.build || '',
      proj.dna?.face_structure || '',
    ].filter(Boolean).join(', ')).trim();
    idCard.innerHTML = `
      <div class="overview-id-media" id="ovHeroMediaBtn" title="Open in Candidate Workbench">
        <img src="${fileUrl(proj.id, heroGen.image_relpath)}" alt="${escapeHtml(proj.title)}">
        ${sfwBarsHtml(heroGen)}
      </div>
      <div class="overview-id-body">
        <div style="display:flex;flex-direction:column;gap:8px;">
          <div>
            <span class="section-kicker">LOCKED CHARACTER IDENTITY</span>
            <h2>${escapeHtml(proj.character_name || proj.title)}</h2>
            <div class="muted-xs mono">${escapeHtml(lockedLabel)} · Seed ${heroGen.seed} · ${heroGen.width}×${heroGen.height} · ${escapeHtml(heroGen.quality_tier || 'draft')}</div>
            ${sentLineHtml(heroGen)}
          </div>
          <div class="overview-id-meta-pills">${layerPills}</div>
          ${dnaSummary ? `<div class="overview-id-prompt"><span class="overview-id-prompt-text">${escapeHtml(dnaSummary)}</span></div>` : ''}
          ${faceCropRel ? `
            <div class="overview-face-chip">
              <img src="${fileUrl(proj.id, faceCropRel)}" alt="Face anchor">
              <div>
                <div style="font-size:11.5px;font-weight:600;">Face Crop Anchor Ready</div>
                <div class="muted-xs">Auto-bound as Native 1:1 Face Reference</div>
              </div>
            </div>
          ` : ''}
        </div>
        <div class="overview-handoff-actions">
          <button type="button" class="btn btn-sm btn-accent" id="ovEditWorkbenchBtn">Inspect / Add Angles</button>
          <button type="button" class="btn btn-sm" id="ovChangeCastingBtn">Change in Casting</button>
        </div>
      </div>
    `;
    const openLockedWb = () => {
      if (locked) openCandidateWorkbench(locked.id);
      else switchStage('explore');
    };
    idCard.querySelector('#ovHeroMediaBtn')?.addEventListener('click', openLockedWb);
    idCard.querySelector('#ovEditWorkbenchBtn')?.addEventListener('click', openLockedWb);
    for (const pb of idCard.querySelectorAll('[data-ov-peel]')) {
      pb.addEventListener('click', () => {
        state.overviewHeroLayer = pb.dataset.ovPeel;
        renderOverview();
      });
    }
    idCard.querySelector('#ovChangeCastingBtn')?.addEventListener('click', () => {
      state.activeCandidateId = null;
      switchStage('explore');
    });
  } else {
    idCard.innerHTML = `
      <div class="overview-id-body">
        <div>
          <span class="section-kicker">CHARACTER IDENTITY</span>
          <h2>${escapeHtml(proj.character_name || proj.title)}</h2>
          <p class="muted-xs mt-6">No candidate is locked yet. Roll fast in <strong>1. Casting</strong>, open a favourite card in the Workbench to peel layers &amp; check angles, then click <strong>★ Lock Identity &amp; Hand Off</strong>.</p>
        </div>
        <div class="overview-handoff-actions">
          <button type="button" class="btn btn-primary" id="ovGoCastingBtn">Open 1. Casting →</button>
        </div>
      </div>
    `;
    idCard.querySelector('#ovGoCastingBtn')?.addEventListener('click', () => switchStage('explore'));
  }

  // 2. Agent Handoff Checklist
  const statusPill = $('#overviewStatusPill');
  if (statusPill) {
    if (turnCount >= 10) {
      statusPill.textContent = '10/10 Turnaround Ready';
      statusPill.className = 'mini-badge ok';
    } else if (locked && hasBareOrBald) {
      statusPill.textContent = 'Ready for Agent';
      statusPill.className = 'mini-badge accent';
    } else {
      statusPill.textContent = 'In Casting';
      statusPill.className = 'mini-badge';
    }
  }
  if (checklistEl) {
    const items = [
      {
        ok: Boolean(locked || proj.hero_front_id),
        title: 'Identity Locked',
        sub: locked ? `${locked.label} (Seed ${locked.seed})` : (proj.hero_front_id ? 'Legacy Hero Front locked' : 'Lock a candidate in 1. Casting'),
      },
      {
        ok: hasBareOrBald,
        title: 'Bare / Bald Sculpt Reference Checked',
        sub: hasBareOrBald ? 'Anatomical base ready to verify before turnaround' : 'Peel Bare or Bald Sculpt Ref in the Candidate Workbench',
      },
      {
        ok: angleCount > 1 || Boolean((proj.dna?.back_profile || '').trim()),
        title: 'Profile & Rear Traits',
        sub: (proj.dna?.back_profile || '').trim()
          ? proj.dna.back_profile.trim().slice(0, 72)
          : (angleCount > 1 ? `${angleCount} angles previewed` : 'Optional: add Back & Profile Traits or preview Left/Back angle'),
      },
      {
        ok: turnCount >= 10,
        title: '10-Point Master Turnaround',
        sub: turnCount > 0 ? `${turnCount}/10 views in Turnaround Review` : 'Agent will generate full 10-view master turnaround on handoff',
      },
    ];
    checklistEl.innerHTML = items.map((it) => `
      <div class="check-item ${it.ok ? 'ok' : ''}">
        <span class="check-dot">${it.ok ? '✓' : '○'}</span>
        <div>
          <strong>${escapeHtml(it.title)}</strong>
          <div class="muted-xs">${escapeHtml(it.sub)}</div>
        </div>
      </div>
    `).join('');
  }

  // 3. Signed-Off References Strip
  refsStrip.innerHTML = '';
  const refTiles = [];
  if (locked) {
    for (const [viewId, layerMap] of Object.entries(locked.slots || {})) {
      for (const [layerId, gid] of Object.entries(layerMap || {})) {
        const g = getGen(gid);
        if (g) refTiles.push({ viewId, layerId, g });
      }
    }
  }
  // Also show bald turnaround front if present and not already in locked candidate
  if (proj.turnaround_slots?.front && !refTiles.some((t) => t.g.id === proj.turnaround_slots.front)) {
    const tf = getGen(proj.turnaround_slots.front);
    if (tf) refTiles.push({ viewId: 'front', layerId: 'bald_sculpt', g: tf, fromTurnaround: true });
  }
  if (!refTiles.length) {
    refsStrip.innerHTML = '<div class="muted-xs">No candidate references signed off yet. Click any card in <strong>1. Casting</strong> to open its Workbench.</div>';
  } else {
    for (const t of refTiles) {
      const tile = document.createElement('div');
      tile.className = 'overview-ref-tile';
      tile.tabIndex = 0;
      tile.setAttribute('role', 'button');
      const lyrLbl = WB_LAYERS.find((x) => x.id === t.layerId)?.short || t.layerId;
      const viewLbl = WB_ANGLES.find((x) => x.id === t.viewId)?.label || t.viewId;
      tile.innerHTML = `
        <div class="overview-ref-tile-img">
          <img src="${fileUrl(proj.id, t.g.image_relpath)}" alt="${escapeHtml(viewLbl)}" loading="lazy">
          ${sfwBarsHtml(t.g)}
        </div>
        <div class="overview-ref-tile-meta">
          <strong>${escapeHtml(lyrLbl)}</strong>
          <span>${escapeHtml(viewLbl)}</span>
        </div>
      `;
      tile.addEventListener('click', () => {
        if (t.fromTurnaround) {
          state.activeTurnView = t.viewId;
          switchStage('turnaround');
        } else if (locked) {
          openCandidateWorkbench(locked.id, { view: t.viewId, layer: t.layerId });
        }
      });
      refsStrip.appendChild(tile);
    }
  }

  // 4. Pipeline Quick-Jump Strip (5 orthogonal stages)
  const totalCastingCount = buildExploreRollGroups(proj).length;
  const bakedSculpt = matchBakedSculptCharacter(proj, state.bootstrap?.sculpt_characters || []);
  const pipeCards = [
    {
      stage: 'explore',
      kicker: '1 · CASTING',
      title: `${totalCastingCount} Candidate${totalCastingCount === 1 ? '' : 's'}`,
      sub: 'Parallel Tweak Threads, Trait Recipe & Side-by-Side Workbench',
    },
    {
      stage: 'wardrobe',
      kicker: '2 · LOOKS',
      title: `${proj.looks.length} Saved Look${proj.looks.length === 1 ? '' : 's'}`,
      sub: 'Wardrobe & hair variations registered against your Hero Identity',
    },
    {
      stage: 'sheets',
      kicker: '3 · SHEETS',
      title: sheetsPage?.summary(proj.id) || 'Character Sheets',
      sub: 'Every view in one picture, checked, with normals and depth',
    },
    {
      stage: 'turnaround',
      kicker: '4 · TURNAROUND',
      title: `${turnCount}/10 Views Ready`,
      sub: '10-angle rig sheet, Pose Match audit & Normal/Depth maps',
    },
    {
      stage: 'sculpt',
      kicker: '5 · 3D SCULPT',
      title: bakedSculpt ? `${bakedSculpt.name} 3D Mesh Ready` : 'Awaiting 3D Fit',
      sub: bakedSculpt
        ? 'Inspect synced 2D references & 3D Clay / Error / Step-Δ mesh'
        : 'Export 10-view package to run the 3D sculpt fitting pipeline',
    },
  ];
  pipeGrid.innerHTML = pipeCards.map((c) => `
    <button type="button" class="overview-pipe-card" data-jump-stage="${c.stage}">
      <span class="section-kicker">${c.kicker}</span>
      <strong>${escapeHtml(c.title)}</strong>
      <span class="muted-xs">${escapeHtml(c.sub)}</span>
    </button>
  `).join('');
  for (const b of pipeGrid.querySelectorAll('[data-jump-stage]')) {
    b.addEventListener('click', () => switchStage(b.dataset.jumpStage));
  }
  if (state.stage === 'overview') {
    sheetsPage?.look().then((text) => {
      const title = pipeGrid.querySelector('[data-jump-stage="sheets"] strong');
      if (title && text && state.project?.id === proj.id) title.textContent = text;
    });
  }
}

async function copyAgentHandoffBrief() {
  const proj = state.project;
  if (!proj) return;
  const locked = getLockedCandidate(proj);
  const lines = [
    `Please run the full 10-view master turnaround, maps, and 3D sculpt for character "${proj.character_name || proj.title}" (project_id: ${proj.id}).`,
    locked ? `- Locked Candidate: ${locked.id} (Seed ${locked.seed})` : `- Hero Front: ${proj.hero_front_id || 'not locked yet'}`,
    proj.hero_front_id ? `- Hero Front Generation: ${proj.hero_front_id}` : null,
    proj.sculpt_face_crop_relpath ? `- Face Crop Anchor: ${proj.sculpt_face_crop_relpath}` : null,
    (proj.dna?.back_profile || '').trim() ? `- Back & Profile Traits: ${proj.dna.back_profile.trim()}` : null,
    `- Turnaround URL: http://127.0.0.1:5210/characters/${encodeURIComponent(proj.id)}/turnaround`,
  ].filter(Boolean);
  const text = lines.join('\n');
  await copyWithButtonFeedback($('#copyAgentBriefBtn'), text, {
    doneLabel: '✓ Copied Brief',
    fallbackToast: 'Copied Agent Handoff Brief to clipboard',
  });
}

// ---------- In-Place Candidate Workbench ----------

function getActiveWorkbenchCandidate() {
  if (!state.project || !state.activeCandidateId) return null;
  return (state.project.candidates || []).find((c) => c.id === state.activeCandidateId) || null;
}

function getActiveWorkbenchGen() {
  const cand = getActiveWorkbenchCandidate();
  if (!cand) return null;
  const slots = cand.slots || {};
  const vmap = slots[state.wbView] || {};
  const picked = state.wbPicked && getGen(state.wbPicked.id);
  if (picked && (picked.view || 'front') === state.wbView && layerIdOf(picked) === state.wbLayer && vmap[state.wbLayer] === state.wbPicked.slot) return picked;
  if (vmap[state.wbLayer]) {
    const g = getGen(vmap[state.wbLayer]);
    if (g) return g;
  }
  return getCandidateDisplayGen(cand, { view: state.wbView });
}

function openCandidateWorkbench(candId, { genId = null, view = null, layer = null } = {}) {
  const proj = state.project;
  if (!proj) return;
  const cand = (proj.candidates || []).find((c) => c.id === candId);
  if (!cand) return;
  state.stage = 'explore';
  state.activeCandidateId = cand.id;
  state.wbPicked = null;

  if (view && layer) {
    state.wbView = view;
    state.wbLayer = layer;
  } else if (genId) {
    let matched = false;
    for (const [v, lmap] of Object.entries(cand.slots || {})) {
      for (const [l, gid] of Object.entries(lmap || {})) {
        if (gid === genId) {
          state.wbView = v;
          state.wbLayer = l;
          matched = true;
          break;
        }
      }
      if (matched) break;
    }
    const g = getGen(genId);
    if (!matched && g) {
      // A picture the roll has since replaced: show the one that was clicked, until a newer one takes its place.
      state.wbView = g.view || 'front';
      state.wbLayer = layerIdOf(g);
      state.wbPicked = { id: genId, slot: cand.slots?.[state.wbView]?.[state.wbLayer] };
    }
  } else {
    state.wbView = 'front';
    const g = getCandidateDisplayGen(cand, { view: 'front' });
    state.wbLayer = g?.layer || Object.keys(cand.slots?.front || {})[0] || 'studio_grey';
  }

  syncStudioUrl({ push: true });
  resetWorkbenchStageToActiveView();
  updateStageLayout();
  renderWorkbench();
}

function closeCandidateWorkbench() {
  state.activeCandidateId = null;
  state.wbCompare = false;
  syncStudioUrl({ push: true });
  updateStageLayout();
  renderExplore();
}

function stepWorkbenchCandidate(dir) {
  const cands = (state.project?.candidates || []).slice().reverse();
  if (cands.length <= 1 || !state.activeCandidateId) return;
  const idx = Math.max(0, cands.findIndex((c) => c.id === state.activeCandidateId));
  const next = cands[(idx + dir + cands.length) % cands.length];
  if (next) openCandidateWorkbench(next.id);
}

function formatWorkbenchFidelityBadge(gen) {
  if (!gen) return '—';
  const tier = (gen.quality_tier || 'draft').toLowerCase();
  const dims = `${gen.width}×${gen.height}`;
  if (tier === 'confirm') return `Confirm · ${dims} (2× from 16.6 MP)`;
  if (tier === 'master') return `Master · ${dims} (2× from 47.6 MP)`;
  if (tier === 'sketch') return `Sketch · ${dims}`;
  if (tier === SHEETS) return `For the Sheets · ${dims}`;
  return `Draft · ${dims} (4.2 MP)`;
}

function resetWorkbenchStageToActiveView() {
  state.wbStageIntent = 'tweak';
  state.wbStageLayer = state.wbLayer;
  state.wbStageView = state.wbView;
  state.wbStageUseParentRef = true;
  state.wbStageUseFaceCrop = false;
}

function setWorkbenchStageTarget({ intent, targetLayer = null, targetView = null, scroll = false } = {}) {
  state.wbStageIntent = intent;
  if (intent === 'layer') {
    state.wbStageLayer = targetLayer || state.wbLayer;
    state.wbStageView = state.wbView || 'front';
    state.wbStageUseParentRef = true;
    state.wbStageUseFaceCrop = !['back', 'back_west', 'back_east'].includes(state.wbStageView);
  } else if (intent === 'angle') {
    state.wbStageView = targetView || state.wbView || 'west';
    state.wbStageLayer = state.wbLayer || 'studio_grey';
    state.wbStageUseParentRef = true;
    state.wbStageUseFaceCrop = !['back', 'back_west', 'back_east', 'above', 'below'].includes(state.wbStageView);
  } else if (intent === 'confirm' || intent === 'master') {
    state.wbStageView = state.wbView || 'front';
    state.wbStageLayer = state.wbLayer || 'studio_grey';
    // Default high-res re-renders to pure setup (no low-res draft PNG reference degradation!)
    state.wbStageUseParentRef = false;
    state.wbStageUseFaceCrop = false;
  } else {
    state.wbStageIntent = 'tweak';
    state.wbStageView = state.wbView || 'front';
    state.wbStageLayer = state.wbLayer || 'studio_grey';
    state.wbStageUseParentRef = true;
    state.wbStageUseFaceCrop = false;
  }
  renderWorkbench();
  if (scroll) {
    requestAnimationFrame(() => {
      $('#wbStageCard')?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
    });
  }
}

async function refreshWorkbenchStagePreview() {
  const pre = $('#wbStageCompiledPre');
  const proj = state.project;
  const cand = getActiveWorkbenchCandidate();
  const activeGen = getActiveWorkbenchGen();
  if (!pre || !proj || !cand) return;

  const seq = ++state.wbPreviewSeq;
  pre.textContent = 'Compiling exact prompt & reference bindings…';

  const intent = state.wbStageIntent || 'tweak';
  const targetView = state.wbStageView || state.wbView || 'front';
  const targetLayer = state.wbStageLayer || state.wbLayer || 'studio_grey';
  const layerToCov = {
    clothed: 'clothed_turnaround',
    studio_grey: 'minimal_neutral_cover',
    bare: 'unobstructed_anatomy',
    bald_sculpt: 'unobstructed_anatomy',
  };
  const peelNotes = {
    bald_sculpt: 'Completely smooth bald hairless scalp with both ears fully visible; remove all scalp hair while preserving exact face, skull shape, body proportions, and skin.',
    bare: 'Remove all clothing completely to show unobstructed natural bare anatomy while keeping exact face, hair, body proportions, skin, and upright standing pose.',
    studio_grey: 'Dress in minimal fitted matte neutral grey studio underwear (fitted grey tank and briefs) while keeping exact face, hair, body proportions, and upright standing pose.',
  };
  const cropRel = (targetLayer === 'bald_sculpt' && cand.bald_face_crop_relpath)
    ? cand.bald_face_crop_relpath
    : cand.face_crop_relpath;
  const editedText = ($('#wbPromptSnapshot')?.value || '').trim();
  const backNote = ($('#wbBackProfileInput')?.value || cand.back_profile_note || proj.dna?.back_profile || '').trim();

  try {
    const res = await api(`/api/projects/${encodeURIComponent(proj.id)}/compile-prompt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        stage: intent === 'tweak' ? 'explore' : 'confirm',
        framing: activeGen?.framing || 'full_body',
        view_id: targetView,
        pose_preset: activeGen?.pose_preset || proj.active_pose,
        coverage_mode: layerToCov[targetLayer] || activeGen?.coverage_mode || 'minimal_neutral_cover',
        layer: targetLayer,
        parent_id: state.wbStageUseParentRef && activeGen ? activeGen.id : null,
        face_crop_relpath: state.wbStageUseFaceCrop ? cropRel : null,
        include_face_crop: Boolean(state.wbStageUseFaceCrop && cropRel),
        back_profile_note: backNote,
        custom_positive: editedText || undefined,
        retry_note: intent === 'layer' ? (peelNotes[targetLayer] || '') : '',
        use_pose_guide: Boolean(activeGen?.guide_used),
        include_studio_wear: targetLayer === 'studio_grey',
        style_preset: intent === 'tweak' ? ($('#wbStageStyle')?.value || undefined) : (activeGen ? styleOf(activeGen) : undefined),
      }),
    });
    if (seq !== state.wbPreviewSeq) return;
    pre.textContent = res.positive || '(Empty prompt)';
  } catch (err) {
    if (seq !== state.wbPreviewSeq) return;
    pre.textContent = `Could not compile preview: ${err.message}`;
  }
}

function renderWorkbench() {
  const proj = state.project;
  const cand = getActiveWorkbenchCandidate();
  if (!proj || !cand) return;

  const activeGen = getActiveWorkbenchGen();
  $('#wbTitle').textContent = cand.label || `Seed ${cand.seed}`;
  $('#wbSeedBadge').textContent = `Seed ${cand.seed}`;
  const statusEl = $('#wbStatusBadge');
  if (statusEl) {
    statusEl.textContent = cand.status === 'locked' ? '★ Locked Identity' : (cand.status === 'shortlisted' ? '★ Shortlisted' : 'Candidate');
    statusEl.className = `mini-badge ${cand.status === 'locked' ? 'ok' : (cand.status === 'shortlisted' ? 'accent' : '')}`;
  }
  const slBtn = $('#wbShortlistBtn');
  if (slBtn) {
    slBtn.classList.toggle('btn-accent', cand.status === 'shortlisted' || cand.status === 'locked');
    slBtn.textContent = cand.status === 'shortlisted' ? '★ Shortlisted' : '★ Shortlist';
  }
  const lockBtn = $('#wbLockBtn');
  if (lockBtn) {
    lockBtn.textContent = cand.status === 'locked' ? '✓ Identity Locked (Overview →)' : '★ Lock Identity & Hand Off';
  }

  // Shared P1 Registered Comparator across Peel Layers & Key Angles
  const allRenderedSlots = [];
  for (const [v, lmap] of Object.entries(cand.slots || {})) {
    for (const [l, gid] of Object.entries(lmap || {})) {
      const g = getGen(gid);
      if (g) {
        const lLbl = WB_LAYERS.find((x) => x.id === l)?.short || l;
        const vLbl = WB_ANGLES.find((x) => x.id === v)?.label || v;
        allRenderedSlots.push({ key: `${v}:${l}`, v, l, g, label: `${lLbl} · ${vLbl}` });
      }
    }
  }

  const activePromoKey = `${state.wbView}:${state.wbLayer}`;
  const pendingPromo = cand.pending_promotions?.[activePromoKey] || null;
  const promoPrevGen = pendingPromo?.prev_id ? getGen(pendingPromo.prev_id) : null;
  const parentSourceGen = (!promoPrevGen && activeGen?.parent_id && activeGen.parent_id !== activeGen.id)
    ? getGen(activeGen.parent_id)
    : null;

  const promoBanner = $('#wbPromoReviewBanner');
  if (promoBanner) {
    if (pendingPromo && activeGen && promoPrevGen) {
      promoBanner.hidden = false;
      const prevTier = promoPrevGen.quality_tier || 'draft';
      const newTier = activeGen.quality_tier || pendingPromo.tier || 'confirm';
      $('#wbPromoReviewTitle').textContent = `⚠ Review High-Res Promotion (${prevTier} → ${newTier})`;
      $('#wbPromoReviewDetail').textContent = `Compare ${activeGen.width}×${activeGen.height} against previous ${promoPrevGen.width}×${promoPrevGen.height} (hold Space to blink) before keeping or locking.`;
    } else {
      promoBanner.hidden = true;
    }
  }

  const baseSel = $('#wbBaselineSelect');
  const otherSlots = allRenderedSlots.filter((s) => !activeGen || s.g.id !== activeGen.id);
  const extraBaselines = [];
  if (promoPrevGen) {
    extraBaselines.push({
      key: 'prev_promo',
      g: promoPrevGen,
      label: `Previous ${promoPrevGen.quality_tier || 'draft'} (${promoPrevGen.width}×${promoPrevGen.height})`,
    });
  } else if (parentSourceGen && !otherSlots.some((s) => s.g.id === parentSourceGen.id)) {
    extraBaselines.push({
      key: 'source_parent',
      g: parentSourceGen,
      label: `Source (${parentSourceGen.quality_tier || 'draft'} · ${parentSourceGen.width}×${parentSourceGen.height})`,
    });
  }
  const allCompareChoices = [...extraBaselines, ...otherSlots];
  if (baseSel) {
    baseSel.innerHTML = [
      '<option value="none">Single Layer View</option>',
      ...(allCompareChoices.length ? [`<option value="auto">Auto (${promoPrevGen ? 'Previous Version' : 'Previous Peel Layer'})</option>`] : []),
      ...allCompareChoices.map((s) => `<option value="${escapeHtml(s.key)}">vs. ${escapeHtml(s.label)}</option>`),
    ].join('');
    if (state.wbBaselineKey !== 'none' && state.wbBaselineKey !== 'auto' && !allCompareChoices.some((s) => s.key === state.wbBaselineKey)) {
      state.wbBaselineKey = allCompareChoices.length ? 'auto' : 'none';
    }
    if (!allCompareChoices.length) state.wbBaselineKey = 'none';
    baseSel.value = state.wbBaselineKey;
  }

  let baselineSlot = null;
  if (activeGen && state.wbBaselineKey !== 'none' && allCompareChoices.length) {
    if (state.wbBaselineKey !== 'auto') {
      baselineSlot = allCompareChoices.find((s) => s.key === state.wbBaselineKey) || null;
    }
    if (!baselineSlot) {
      baselineSlot = (promoPrevGen ? extraBaselines[0] : null)
        || otherSlots.find((s) => s.v === state.wbView)
        || allCompareChoices[0]
        || null;
    }
  }

  if (wbComparator) {
    const lyrLbl = WB_LAYERS.find((x) => x.id === state.wbLayer)?.label || state.wbLayer;
    const viewLbl = WB_ANGLES.find((x) => x.id === state.wbView)?.label || state.wbView;
    const itemB = activeGen
      ? {
        id: activeGen.id,
        src: fileUrl(proj.id, activeGen.image_relpath),
        label: `${lyrLbl} (${viewLbl})`,
        sub: `${activeGen.width}×${activeGen.height} · ${activeGen.quality_tier || 'draft'} · Seed ${activeGen.seed}`,
        sfwHtml: sfwBarsHtml(activeGen),
      }
      : null;
    const itemA = baselineSlot
      ? {
        id: baselineSlot.g.id,
        src: fileUrl(proj.id, baselineSlot.g.image_relpath),
        label: baselineSlot.label,
        sub: `Seed ${baselineSlot.g.seed} · ${baselineSlot.g.width}×${baselineSlot.g.height}`,
        sfwHtml: sfwBarsHtml(baselineSlot.g),
      }
      : null;
    wbComparator.setPair(itemA, itemB);
  }
  $('#wbCurrentResBadge').textContent = formatWorkbenchFidelityBadge(activeGen);

  // Prominent Reference Provenance (Topbar Pill + Unified "THIS IMAGE'S RECIPE" Card)
  const sent = activeGen ? picturesSent(activeGen) : null;
  const refBadge = $('#wbRefBadge');
  const provCard = $('#wbProvenanceCard');
  const provCount = $('#wbProvenanceCount');
  const sentLine = $('#wbSentLine');
  if (refBadge) {
    if (!activeGen) {
      refBadge.hidden = true;
    } else if (sent && sent.length > 0) {
      refBadge.hidden = false;
      refBadge.className = 'mini-badge accent wb-ref-pill';
      refBadge.textContent = sent.length === 1 ? `📎 1 Ref: ${sent[0].name}` : `📎 ${sent.length} Refs`;
      refBadge.dataset.tip = `Drawn with ${sent.map((s) => s.detail).join(' and ')}`;
    } else if (sent) {
      refBadge.hidden = false;
      refBadge.className = 'mini-badge wb-ref-pill';
      refBadge.textContent = 'Prompt + Seed only';
      refBadge.dataset.tip = 'No reference picture was sent along with the prompt';
    } else {
      refBadge.hidden = false;
      refBadge.className = 'mini-badge wb-ref-pill';
      refBadge.textContent = 'Refs unknown';
      refBadge.dataset.tip = 'Reference history was not recorded for this picture';
    }
  }
  if (provCard && provCount && sentLine) {
    if (!activeGen) {
      provCard.hidden = true;
    } else {
      provCard.hidden = false;
      const hasRefs = Boolean(sent && sent.length > 0);
      provCard.classList.toggle('is-has-refs', hasRefs);
      if (hasRefs) {
        provCount.className = 'mini-badge accent';
        provCount.textContent = sent.length === 1 ? '1 Reference' : `${sent.length} References`;
        sentLine.innerHTML = sent.map((s) => {
          const title = s.name === s.roleLabel ? s.name : `${s.name} · ${s.roleLabel}`;
          const sub = [s.sizeText, s.addedBy].filter(Boolean).join(' · ');
          const thumbHtml = s.thumbUrl
            ? `<img src="${s.thumbUrl}" alt="${escapeHtml(s.name)}" class="wb-ref-chip-thumb ${s.sensitive ? 'sfw-blur' : ''}">`
            : '';
          if (s.id) {
            return `
              <button type="button" class="wb-ref-chip" data-open-sent="${escapeHtml(s.id)}" data-tip="Inspect this reference picture">
                ${thumbHtml}
                <span class="wb-ref-chip-meta">
                  <span class="wb-ref-chip-title">${escapeHtml(title)}</span>
                  <span class="wb-ref-chip-sub">${escapeHtml(sub)}</span>
                </span>
                <span class="wb-ref-chip-open">Inspect ↗</span>
              </button>
            `;
          }
          return `
            <div class="wb-ref-chip wb-ref-chip-static">
              ${thumbHtml}
              <span class="wb-ref-chip-meta">
                <span class="wb-ref-chip-title">${escapeHtml(title)}</span>
                <span class="wb-ref-chip-sub">${escapeHtml(sub)}</span>
              </span>
            </div>
          `;
        }).join('');
      } else if (sent) {
        provCount.className = 'mini-badge';
        provCount.textContent = 'Prompt & Seed only';
        sentLine.innerHTML = '<span class="muted-xs">Generated directly from prompt and seed — no reference images were attached.</span>';
      } else {
        provCount.className = 'mini-badge';
        provCount.textContent = 'Not recorded';
        sentLine.innerHTML = '<span class="muted-xs">Reference provenance was not recorded for this picture.</span>';
      }
    }
  }

  showInWorkbench({ host: provCard, project: proj, cand, getGen, api, again: renderWorkbench });

  // Active view badge
  $('#wbActiveViewLabel').textContent = WB_ANGLES.find((x) => x.id === state.wbView)?.label || state.wbView;

  // 1. Layers Grid: solid = instant view switch; dashed = stages render below (never offer blind "Dressed + Peel"!)
  const layerBox = $('#wbLayerBtns');
  const viewSlots = cand.slots?.[state.wbView] || {};
  const visibleLayers = WB_LAYERS.filter((lyr) => Boolean(viewSlots[lyr.id] && getGen(viewSlots[lyr.id])) || lyr.stageable);
  layerBox.innerHTML = visibleLayers.map((lyr) => {
    const gid = viewSlots[lyr.id];
    const isReady = Boolean(gid && getGen(gid));
    const isViewing = isReady && state.wbLayer === lyr.id;
    const isStaged = !isReady && state.wbStageIntent === 'layer' && state.wbStageLayer === lyr.id;
    const subText = isReady
      ? (isViewing ? '● Viewing' : 'Switch View')
      : (isStaged ? '◆ Staged below' : 'Prepare…');
    const tipText = isReady
      ? `Switch viewer to rendered ${lyr.label}`
      : `Stage ${lyr.label} render below so you can inspect references & variables before running`;
    return `
      <button type="button"
        class="wb-slot-btn ${isReady ? 'is-ready' : 'is-stageable'} ${isViewing ? 'is-active' : ''} ${isStaged ? 'is-staged' : ''}"
        data-wb-layer="${lyr.id}"
        data-tip="${escapeHtml(tipText)}">
        <span>${escapeHtml(lyr.label)}</span>
        <span class="wb-slot-sub">${escapeHtml(subText)}</span>
      </button>
    `;
  }).join('');
  for (const b of layerBox.querySelectorAll('[data-wb-layer]')) {
    b.addEventListener('click', () => {
      const lyr = b.dataset.wbLayer;
      if (viewSlots[lyr] && getGen(viewSlots[lyr])) {
        state.wbLayer = lyr;
        resetWorkbenchStageToActiveView();
        renderWorkbench();
      } else {
        setWorkbenchStageTarget({ intent: 'layer', targetLayer: lyr, scroll: true });
      }
    });
  }

  // 2. Camera Angles Grid: solid = instant view switch; dashed = stages angle render below
  const angleBox = $('#wbAngleBtns');
  angleBox.innerHTML = WB_ANGLES.map((ang) => {
    const aSlots = cand.slots?.[ang.id] || {};
    const count = Object.keys(aSlots).filter((k) => getGen(aSlots[k])).length;
    const isReady = count > 0;
    const isViewing = isReady && state.wbView === ang.id;
    const isStaged = !isReady && state.wbStageIntent === 'angle' && state.wbStageView === ang.id;
    const subText = isReady
      ? (isViewing ? '● Viewing' : `Switch View (${count})`)
      : (isStaged ? '◆ Staged below' : 'Prepare…');
    const tipText = isReady
      ? `Switch viewer to ${ang.label}`
      : `Stage ${ang.label} render below so you can verify active angle traits & references before running`;
    return `
      <button type="button"
        class="wb-slot-btn ${isReady ? 'is-ready' : 'is-stageable'} ${isViewing ? 'is-active' : ''} ${isStaged ? 'is-staged' : ''}"
        data-wb-angle="${ang.id}"
        data-tip="${escapeHtml(tipText)}">
        <span>${escapeHtml(ang.label)}</span>
        <span class="wb-slot-sub">${escapeHtml(subText)}</span>
      </button>
    `;
  }).join('');
  for (const b of angleBox.querySelectorAll('[data-wb-angle]')) {
    b.addEventListener('click', () => {
      const ang = b.dataset.wbAngle;
      const aSlots = cand.slots?.[ang] || {};
      const availableLayers = Object.keys(aSlots).filter((k) => getGen(aSlots[k]));
      if (availableLayers.length > 0) {
        state.wbView = ang;
        if (!availableLayers.includes(state.wbLayer)) {
          state.wbLayer = availableLayers[0];
        }
        resetWorkbenchStageToActiveView();
        renderWorkbench();
      } else {
        setWorkbenchStageTarget({ intent: 'angle', targetView: ang, scroll: true });
      }
    });
  }

  // Active image prompt & setup summary (inside THIS IMAGE'S RECIPE)
  const setupEl = $('#wbSetupSummary');
  if (setupEl) {
    if (activeGen) {
      const fLbl = activeGen.framing === 'portrait' ? 'Portrait' : 'Full Body';
      const lLbl = WB_LAYERS.find((x) => x.id === state.wbLayer)?.label || state.wbLayer;
      setupEl.textContent = `${fLbl} · ${lLbl} · Seed ${activeGen.seed} · ${formatWorkbenchFidelityBadge(activeGen)}`;
    } else {
      setupEl.textContent = '';
    }
  }
  const compiledPre = $('#wbCompiledPre');
  if (compiledPre) {
    compiledPre.textContent = activeGen?.compiled_prompt || activeGen?.prompt || '(No compiled prompt recorded)';
  }

  // 3. Feed-Forward "STAGE NEXT RENDER" Card
  renderWorkbenchStageComposer(proj, cand, activeGen);

  // Filmstrip of all rendered slots on this candidate
  const strip = $('#wbFilmstrip');
  strip.innerHTML = '';
  for (const [v, lmap] of Object.entries(cand.slots || {})) {
    for (const [l, gid] of Object.entries(lmap || {})) {
      const g = getGen(gid);
      if (!g) continue;
      const tile = document.createElement('button');
      tile.type = 'button';
      tile.className = `wb-strip-tile ${v === state.wbView && l === state.wbLayer ? 'active' : ''}`;
      const lShort = WB_LAYERS.find((x) => x.id === l)?.short || l;
      const vShort = v === 'front' ? '' : ` · ${v}`;
      tile.innerHTML = `
        <img src="${fileUrl(proj.id, g.image_relpath)}" alt="${escapeHtml(lShort)}" class="${isSensitiveGen(g) ? 'sfw-blur' : ''}">
        <span>${escapeHtml(lShort + vShort)}</span>
      `;
      tile.addEventListener('click', () => {
        state.wbView = v;
        state.wbLayer = l;
        resetWorkbenchStageToActiveView();
        renderWorkbench();
      });
      strip.appendChild(tile);
    }
  }
}

function renderWorkbenchStageComposer(proj, cand, activeGen) {
  const intent = state.wbStageIntent || 'tweak';
  const targetView = (intent === 'angle' ? state.wbStageView : state.wbView) || 'front';
  const targetLayer = (intent === 'layer' ? state.wbStageLayer : state.wbLayer) || 'studio_grey';
  const viewLbl = WB_ANGLES.find((x) => x.id === targetView)?.label || targetView;
  const layerLbl = WB_LAYERS.find((x) => x.id === targetLayer)?.label || targetLayer;

  for (const b of $$('#wbStageIntentSeg button[data-wb-intent]')) {
    b.classList.toggle('active', b.dataset.wbIntent === intent);
  }

  const badgeEl = $('#wbStageTargetBadge');
  const explainEl = $('#wbStageExplain');
  const run1Btn = $('#wbReroll1Btn');
  const run4Btn = $('#wbReroll4Btn');
  const keepSeedWrap = $('#wbKeepSeedWrap');

  if (intent === 'layer') {
    if (badgeEl) badgeEl.textContent = `Layer → ${layerLbl}`;
    if (explainEl) {
      explainEl.textContent = targetLayer === 'bald_sculpt'
        ? `Strips scalp hair to inspect true cranial & ear proportions on ${viewLbl}, keeping face and body locked.`
        : (targetLayer === 'bare'
          ? `Removes studio clothing on ${viewLbl} while keeping face, hair, pose, and body proportions locked.`
          : `Renders ${layerLbl} on ${viewLbl} while preserving face, hair, and standing pose.`);
    }
    if (run1Btn) run1Btn.textContent = `Render ${layerLbl}`;
    if (run4Btn) run4Btn.hidden = true;
    if (keepSeedWrap) keepSeedWrap.hidden = true;
  } else if (intent === 'angle') {
    if (badgeEl) badgeEl.textContent = `Angle → ${viewLbl}`;
    if (explainEl) {
      explainEl.textContent = `Renders ${viewLbl} (${layerLbl}) using angle-scoped traits — frontal-only traits drop out automatically on rear views.`;
    }
    if (run1Btn) run1Btn.textContent = `Render ${viewLbl}`;
    if (run4Btn) run4Btn.hidden = true;
    if (keepSeedWrap) keepSeedWrap.hidden = true;
  } else if (intent === 'confirm' || intent === 'master') {
    const tierTitle = intent === 'master' ? 'Master (47.6 MP → 2816×4224)' : 'Confirm (16.6 MP → 1664×2496)';
    if (badgeEl) badgeEl.textContent = `High-Res → ${intent.toUpperCase()}`;
    if (explainEl) {
      explainEl.textContent = state.wbStageUseParentRef
        ? `${tierTitle}: guides the larger pixel grid with this image so pose & likeness stay locked across the resolution jump.`
        : `${tierTitle}: re-runs pure prompt + seed + original user references with zero low-res draft image attached (note: larger latent grids sample a fresh composition).`;
    }
    if (run1Btn) run1Btn.textContent = `Render ${intent === 'master' ? 'Master 47.6 MP' : 'Confirm 16.6 MP'}`;
    if (run4Btn) run4Btn.hidden = true;
    if (keepSeedWrap) keepSeedWrap.hidden = true;
  } else {
    if (badgeEl) badgeEl.textContent = `Tweak · ${layerLbl}`;
    if (explainEl) {
      explainEl.textContent = 'Edit the prompt or toggle references below to roll a tweaked variation without overwriting this candidate.';
    }
    if (run1Btn) run1Btn.textContent = 'Roll Tweak 1×';
    if (run4Btn) {
      run4Btn.hidden = false;
      run4Btn.textContent = 'Roll 4×';
    }
    if (keepSeedWrap) keepSeedWrap.hidden = false;
  }
  // The look the roll was made in, and the choice of another one for the next
  const styleWrap = $('#wbStageStyleWrap');
  if (styleWrap) {
    styleWrap.hidden = intent !== 'tweak';
    if (styleWrap.dataset.of !== (activeGen?.id || '')) {
      styleWrap.dataset.of = activeGen?.id || '';
      $('#wbStageStyle').value = activeGen ? styleOf(activeGen) : (proj.style_preset || SHEETS);
    }
  }

  // 1. Interactive Feed-Forward Reference Checklist
  const refsBox = $('#wbStageRefs');
  const refsCountEl = $('#wbStageRefsCount');
  if (refsBox) {
    const rows = [];
    let activeRefCount = 0;

    if (activeGen) {
      const parentChecked = Boolean(state.wbStageUseParentRef);
      if (parentChecked) activeRefCount += 1;
      const parentThumb = fileUrl(proj.id, activeGen.image_relpath);
      const parentSens = isSensitiveGen(activeGen);
      const parentWhy = (intent === 'confirm' || intent === 'master')
        ? (parentChecked ? 'Locks pose across resolution jump' : 'Unchecked — pure setup (no low-res draft ref)')
        : (parentChecked ? 'Preserves this person & pose while applying change' : 'Unchecked — roll fresh from prompt & seed');
      rows.push(`
        <label class="wb-ref-chip is-toggle-row ${parentChecked ? '' : 'is-unchecked'}">
          <input type="checkbox" data-wb-toggle-parent ${parentChecked ? 'checked' : ''}>
          <img src="${parentThumb}" alt="Current image" class="wb-ref-chip-thumb ${parentSens ? 'sfw-blur' : ''}">
          <span class="wb-ref-chip-meta">
            <span class="wb-ref-chip-title">${escapeHtml(cand.label || `Seed ${cand.seed}`)} · ${escapeHtml(WB_LAYERS.find((x) => x.id === state.wbLayer)?.short || state.wbLayer)}</span>
            <span class="wb-ref-chip-sub">${escapeHtml(parentWhy)}</span>
          </span>
        </label>
      `);
    }

    const isRearOrPitch = ['back', 'back_west', 'back_east', 'above', 'below'].includes(targetView);
    const cropRel = (targetLayer === 'bald_sculpt' && cand.bald_face_crop_relpath)
      ? cand.bald_face_crop_relpath
      : cand.face_crop_relpath;
    if ((intent === 'layer' || intent === 'angle') && cropRel && !isRearOrPitch) {
      const cropChecked = Boolean(state.wbStageUseFaceCrop && state.wbStageUseParentRef);
      if (cropChecked) activeRefCount += 1;
      const candHasBare = Object.values(cand.slots || {}).some((lm) => Boolean(lm?.bare || lm?.bald_sculpt));
      rows.push(`
        <label class="wb-ref-chip is-toggle-row ${cropChecked ? '' : 'is-unchecked'}">
          <input type="checkbox" data-wb-toggle-crop ${cropChecked ? 'checked' : ''} ${state.wbStageUseParentRef ? '' : 'disabled'}>
          <img src="${fileUrl(proj.id, cropRel)}" alt="Face crop" class="wb-ref-chip-thumb ${candHasBare ? 'sfw-blur' : ''}">
          <span class="wb-ref-chip-meta">
            <span class="wb-ref-chip-title">1:1 Face Crop</span>
            <span class="wb-ref-chip-sub">Keeps cranial &amp; facial proportions consistent</span>
          </span>
        </label>
      `);
    }

    // User-uploaded enabled references
    const userRefs = (proj.references || []).filter((r) => r.enabled && !state.hiddenRefIds.has(r.id));
    for (const ref of userRefs) {
      activeRefCount += 1;
      rows.push(`
        <div class="wb-ref-chip wb-ref-chip-static">
          <img src="${fileUrl(proj.id, 'refs/' + ref.filename)}" alt="${escapeHtml(ref.label)}" class="wb-ref-chip-thumb">
          <span class="wb-ref-chip-meta">
            <span class="wb-ref-chip-title">${escapeHtml(ref.label || ref.filename)} · ${escapeHtml(ref.role)}</span>
            <span class="wb-ref-chip-sub">User reference · enabled in References drawer</span>
          </span>
        </div>
      `);
    }

    if (!rows.length) {
      refsBox.innerHTML = '<span class="muted-xs">No reference images — will render from prompt and seed only.</span>';
    } else {
      refsBox.innerHTML = rows.join('');
    }
    if (refsCountEl) {
      refsCountEl.textContent = activeRefCount === 0 ? 'Prompt + Seed only' : `${activeRefCount} active`;
    }

    refsBox.querySelector('[data-wb-toggle-parent]')?.addEventListener('change', (e) => {
      state.wbStageUseParentRef = e.target.checked;
      if (!state.wbStageUseParentRef) state.wbStageUseFaceCrop = false;
      renderWorkbench();
      if ($('#wbStageCompiledDetails')?.open) refreshWorkbenchStagePreview();
    });
    refsBox.querySelector('[data-wb-toggle-crop]')?.addEventListener('change', (e) => {
      state.wbStageUseFaceCrop = e.target.checked;
      renderWorkbench();
      if ($('#wbStageCompiledDetails')?.open) refreshWorkbenchStagePreview();
    });
  }

  // 2. Scoped Variables for (targetView × targetLayer)
  const traitsBox = $('#wbStageTraits');
  const bpWrap = $('#wbBackProfileWrap');
  const bpInput = $('#wbBackProfileInput');
  const isSideOrRear = ['west', 'east', 'front_west', 'front_east', 'back_west', 'back_east', 'back'].includes(targetView);
  if (bpWrap) bpWrap.hidden = !isSideOrRear;
  if (bpInput && document.activeElement !== bpInput) {
    bpInput.value = cand.back_profile_note || proj.dna?.back_profile || '';
  }

  if (traitsBox) {
    const scoped = evaluateScopedTraits(proj, { viewId: targetView, layer: targetLayer });
    if (!scoped.hasStructuredTraits) {
      traitsBox.innerHTML = '<span class="muted-xs">Using freeform prompt text below (no structured character trait blocks filled).</span>';
    } else {
      const pills = [
        ...scoped.included.map((t) => (
          `<span class="wb-trait-pill is-inc" data-tip="Included for ${escapeHtml(viewLbl)} · ${escapeHtml(layerLbl)}: ${escapeHtml(t.value)}">✓ ${escapeHtml(t.label)}</span>`
        )),
        ...scoped.excluded.map((t) => (
          `<span class="wb-trait-pill is-exc" data-tip="Auto-excluded (${escapeHtml(t.reason)}): ${escapeHtml(t.value)}">⊘ ${escapeHtml(t.label)}</span>`
        )),
      ];
      traitsBox.innerHTML = pills.join('');
    }
  }

  // 3. Editable Prompt (preserving unsaved draft across hot-reload / refresh!)
  const pSnap = $('#wbPromptSnapshot');
  if (pSnap && document.activeElement !== pSnap) {
    const serverBase = (activeGen?.prompt || cand.prompt_snapshot || proj.positive_template || '').trim();
    const savedDraft = loadDraftText(`wb:${proj.id}:${cand.id}`, serverBase);
    pSnap.value = savedDraft !== null ? savedDraft : serverBase;
  }

  if ($('#wbStageCompiledDetails')?.open) {
    refreshWorkbenchStagePreview();
  }
}

async function executeWorkbenchStagedAction(count = 1) {
  const cand = getActiveWorkbenchCandidate();
  const g = getActiveWorkbenchGen();
  if (!cand || !state.project) return;

  const intent = state.wbStageIntent || 'tweak';
  const editedPrompt = ($('#wbPromptSnapshot')?.value || g?.prompt || cand.prompt_snapshot || '').trim();
  const backNote = ($('#wbBackProfileInput')?.value || cand.back_profile_note || state.project.dna?.back_profile || '').trim();

  clearDraftText(`wb:${state.project.id}:${cand.id}`);

  if (intent === 'layer') {
    await runWorkbenchPeel(state.wbStageLayer || 'bare', {
      customPositive: editedPrompt,
      useParentRef: state.wbStageUseParentRef,
      includeFaceCrop: state.wbStageUseFaceCrop,
    });
    return;
  }
  if (intent === 'angle') {
    await runWorkbenchAngle(state.wbStageView || 'west', {
      customPositive: editedPrompt,
      useParentRef: state.wbStageUseParentRef,
      includeFaceCrop: state.wbStageUseFaceCrop,
      backProfileNote: backNote,
    });
    return;
  }
  if (intent === 'confirm' || intent === 'master') {
    await runWorkbenchPromote(intent, {
      customPositive: editedPrompt,
      useParentRef: state.wbStageUseParentRef,
      includeFaceCrop: state.wbStageUseFaceCrop,
    });
    return;
  }

  // Default: Tweak & Roll
  const useRef = Boolean(state.wbStageUseParentRef && g);
  const keepSeed = Boolean($('#wbRerollKeepSeed')?.checked);
  const framing = g?.framing || 'full_body';
  const covMode = g?.coverage_mode || undefined;
  const includeStudioWear = g
    ? g.coverage_mode === 'minimal_neutral_cover'
    : state.project.default_studio_wear !== false;
  closeCandidateWorkbench();
  await runGeneration({
    stage: 'explore',
    framing,
    views: ['front'],
    count,
    quality_tier: state.quality || 'draft',
    seed: keepSeed ? (g?.seed ?? cand.seed) : undefined,
    seed_locked: keepSeed,
    seed_mode: keepSeed ? (count === 1 ? 'same' : 'increment') : 'random',
    pose_preset: g?.pose_preset || state.project.active_pose,
    coverage_mode: useRef ? covMode : undefined,
    use_pose_guide: Boolean(g?.guide_used),
    parent_id: useRef && g ? g.id : undefined,
    custom_positive: editedPrompt || undefined,
    include_studio_wear: includeStudioWear,
    style_preset: $('#wbStageStyle')?.value || (g ? styleOf(g) : undefined),
    dual_grey_and_nude: !useRef && framing === 'full_body' && Boolean($('#dualGreyNudeToggle')?.checked),
  });
}

async function runWorkbenchPeel(targetLayer, {
  customPositive = undefined,
  useParentRef = true,
  includeFaceCrop = true,
} = {}) {
  const cand = getActiveWorkbenchCandidate();
  if (!cand || !state.project) return;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/candidates/${encodeURIComponent(cand.id)}/peel`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        target_layer: targetLayer,
        view: state.wbView || 'front',
        quality_tier: state.quality || 'draft',
        custom_positive: customPositive || undefined,
        use_parent_ref: Boolean(useParentRef),
        include_face_crop: Boolean(includeFaceCrop),
      }),
    });
    const lbl = WB_LAYERS.find((x) => x.id === targetLayer)?.label || targetLayer;
    toast(`Queued ${lbl} render…`, 'ok');
    state.wbLayer = targetLayer;
    resetWorkbenchStageToActiveView();
    if (res.job) watchJob(res.job, { framing: 'full_body' });
    refreshJobsQueue({ quiet: true });
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function runWorkbenchAngle(viewId, {
  customPositive = undefined,
  useParentRef = true,
  includeFaceCrop = true,
  backProfileNote = undefined,
} = {}) {
  const cand = getActiveWorkbenchCandidate();
  if (!cand || !state.project) return;
  const note = backProfileNote !== undefined ? backProfileNote : ($('#wbBackProfileInput')?.value?.trim() || '');
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/candidates/${encodeURIComponent(cand.id)}/angle`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        view: viewId,
        layer: state.wbLayer,
        quality_tier: state.quality || 'draft',
        custom_positive: customPositive || undefined,
        use_parent_ref: Boolean(useParentRef),
        include_face_crop: Boolean(includeFaceCrop),
        back_profile_note: note,
      }),
    });
    const lbl = WB_ANGLES.find((x) => x.id === viewId)?.label || viewId;
    toast(`Queued ${lbl} angle render…`, 'ok');
    state.wbView = viewId;
    resetWorkbenchStageToActiveView();
    if (res.job) watchJob(res.job, { framing: 'full_body' });
    refreshJobsQueue({ quiet: true });
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function runWorkbenchPromote(tier, {
  customPositive = undefined,
  useParentRef = false,
  includeFaceCrop = false,
} = {}) {
  const cand = getActiveWorkbenchCandidate();
  const activeGen = getActiveWorkbenchGen();
  if (!cand || !state.project) return;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/candidates/${encodeURIComponent(cand.id)}/promote`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        quality_tier: tier,
        view: state.wbView || 'front',
        layer: state.wbLayer,
        custom_positive: customPositive || undefined,
        use_parent_ref: Boolean(useParentRef),
        include_face_crop: Boolean(includeFaceCrop),
      }),
    });
    toast(`Queued ${tier.toUpperCase()} high-res render (${useParentRef ? 'image-guided' : 'pure setup'})…`, 'ok');
    resetWorkbenchStageToActiveView();
    if (res.job) watchJob(res.job, { framing: activeGen?.framing || 'full_body' });
    refreshJobsQueue({ quiet: true });
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function toggleWorkbenchShortlist() {
  const cand = getActiveWorkbenchCandidate();
  if (!cand || !state.project) return;
  const nextStatus = cand.status === 'shortlisted' ? 'candidate' : 'shortlisted';
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/candidates/${encodeURIComponent(cand.id)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status: nextStatus }),
    });
    state.project = res.project;
    renderAll();
    toast(nextStatus === 'shortlisted' ? 'Added to Shortlist' : 'Removed from Shortlist', 'ok');
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function reviewWorkbenchPromotion(decision) {
  const cand = getActiveWorkbenchCandidate();
  if (!cand || !state.project) return;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/candidates/${encodeURIComponent(cand.id)}/review-promotion`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        view: state.wbView || 'front',
        layer: state.wbLayer || 'bare',
        decision,
      }),
    });
    state.project = res.project;
    state.wbBaselineKey = 'auto';
    renderAll();
    toast(
      decision === 'accept'
        ? 'Confirmed high-res version.'
        : 'Reverted to previous lower-res version.',
      'ok'
    );
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function lockWorkbenchCandidate() {
  const cand = getActiveWorkbenchCandidate();
  if (!cand || !state.project) return;
  if (cand.status === 'locked') {
    switchStage('overview');
    return;
  }
  if (cand.pending_promotions?.['front:bare']) {
    state.wbView = 'front';
    state.wbLayer = 'bare';
    state.wbBaselineKey = 'auto';
    renderWorkbench();
    toast('Review and confirm (or revert) the new high-res Bare render before locking identity.', 'info');
    return;
  }
  const hasBare = Boolean(cand.slots?.front?.bare && getGen(cand.slots.front.bare));
  if (!hasBare) {
    toast('Generate and validate the Bare (Sculpt Source) front render before locking identity.', 'info');
    return;
  }
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/candidates/${encodeURIComponent(cand.id)}/lock`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ layer: 'bare' }),
    });
    state.project = res.project;
    await refreshProjectsList();
    toast(...lockedText(res.for_sheets));
    switchStage('overview');
  } catch (err) {
    toast(err.message, 'err');
  }
}

async function deleteWorkbenchCandidate() {
  const cand = getActiveWorkbenchCandidate();
  if (!cand || !state.project) return;
  const projId = state.project.id;
  const candId = cand.id;
  const genIds = new Set([cand.root_generation_id]);
  for (const vmap of Object.values(cand.slots || {})) {
    for (const gid of Object.values(vmap || {})) genIds.add(gid);
  }
  runUndoableAction({
    message: `Deleted candidate "${cand.label || `Seed ${cand.seed}`}"`,
    applyOptimistic: () => {
      state.hiddenCandIds.add(candId);
      genIds.forEach((id) => state.hiddenGenIds.add(id));
      state.activeCandidateId = null;
      renderAll();
    },
    rollbackOptimistic: () => {
      state.hiddenCandIds.delete(candId);
      genIds.forEach((id) => state.hiddenGenIds.delete(id));
      state.activeCandidateId = candId;
      renderAll();
    },
    commitAction: async () => {
      const res = await api(`/api/projects/${encodeURIComponent(projId)}/candidates/${encodeURIComponent(candId)}`, {
        method: 'DELETE',
      });
      state.hiddenCandIds.delete(candId);
      genIds.forEach((id) => state.hiddenGenIds.delete(id));
      if (state.project?.id === projId) {
        state.project = res.project;
        await refreshProjectsList();
        renderAll();
      }
    },
  });
}

function startHotReloadWatcher() {
  let prev = null;
  let serverWasDown = false;
  const poll = async () => {
    if (document.visibilityState === 'hidden') return;
    try {
      const res = await fetch('/api/dev/version', { cache: 'no-store' });
      if (!res.ok) return;
      const cur = await res.json();
      if (!prev && !serverWasDown) {
        prev = cur;
        return;
      }
      if (serverWasDown || cur.boot_id !== prev?.boot_id || cur.html !== prev?.html || cur.js !== prev?.js) {
        serverWasDown = false;
        if (state.project) {
          const posEl = $('#positiveInput');
          if (posEl) {
            const serverBase = (state.project.positive_template || '').trim() || buildAssembledVariablesText(state.project);
            saveDraftText(`pos:${state.project.id}`, posEl.value, serverBase);
          }
          const cand = getActiveWorkbenchCandidate();
          const g = getActiveWorkbenchGen();
          const wbEl = $('#wbPromptSnapshot');
          if (cand && wbEl) {
            const wbBase = (g?.prompt || cand.prompt_snapshot || state.project.positive_template || '').trim();
            saveDraftText(`wb:${state.project.id}:${cand.id}`, wbEl.value, wbBase);
          }
        }
        await flushProjectSave();
        if (state.activeJobId || hasFocusedTextEditor()) {
          prev = cur;
          if (!state._notifiedPendingReload) {
            state._notifiedPendingReload = true;
            toast('Studio update ready — your prompt draft is saved; press ⌘R when ready', 'ok');
          }
          return; // Never yank focus mid-typing or interrupt an active render
        }
        window.location.reload();
        return;
      }
      if (cur.css !== prev.css) {
        prev = cur;
        const link = document.querySelector('link[rel="stylesheet"][href*="/playground.css"]');
        if (link) {
          link.href = `/playground.css?v=${cur.css}`;
        }
      }
    } catch (_) {
      // Server is briefly restarting via uvicorn --reload; reload once it comes back
      if (prev) serverWasDown = true;
    }
  };
  poll();
  setInterval(poll, 1200);
}

init().then(startHotReloadWatcher).catch((err) => {
  console.error(err);
  toast(`Failed to load Playground: ${err.message}`, 'err');
});
