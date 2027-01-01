/**
 * P2 — Transparent Prompt Recipe, Reorderable DNA Blocks & Invariant Inspector (WP-3)
 *
 * Mirrors the exact system rules of `thrum_pipeline/playground/prompt_engine.py`:
 *  1. Exposes explicit `Trait Recipe (Variables Active)` vs `Freeform Override` mode
 *     so structured DNA variables are NEVER silently bypassed without user intent.
 *  2. Lets users reorder (◀ / ▶) and toggle individual DNA trait blocks to control
 *     clause priority, assembling them cleanly on roll or syncing directly.
 *  3. Displays Locked Photoreal Optics & Rig Pose invariants explicitly so artists
 *     see which clauses hold photographic skin fidelity and rig alignment.
 *  4. Detects MiniMax H3 CGI-poison buzzwords (`_H3_POISON_RE`: "photorealistic",
 *     "hyperrealistic", "3d modelling studio", "skin pores", "unreal engine", "8k uhd")
 *     and offers a 1-click Clean Buzzwords action.
 *  5. Translates `<Picture 1..N>` compiler placeholders into human-readable named
 *     reference cards with thumbnails.
 */

import { escapeHtml } from './ui-kit.js';

export const H3_POISON_TERMS_RE = /\b(photo\s*-?\s*realistic|hyper\s*-?\s*realistic|ultra\s*-?\s*realistic|3d\s+model(?:ling)?(?:\s+studio)?|3d\s+render|cgi|unreal\s+engine|octane\s+render|(?:true|natural|visible)\s+(?:skin\s+)?pores|skin\s+pores|8k\s+uhd)\b/gi;

const DEFAULT_BLOCK_ORDER = [
  'identity',
  'ancestry_complexion',
  'build',
  'face_structure',
  'eyes',
  'nose_lips',
  'distinctive_marks',
  'back_profile',
  'hair',
  'outfit',
];

const REAR_VIEWS = new Set(['back', 'back_west', 'back_east']);
const SIDE_OR_REAR_VIEWS = new Set(['west', 'east', 'front_west', 'front_east', 'back_west', 'back_east', 'back']);

export const BLOCK_META = {
  identity: {
    label: 'Identity & Stature',
    dnaField: 'gender_presentation',
    scopeBadge: '',
    checkScope: () => ({ include: true }),
  },
  ancestry_complexion: {
    label: 'Complexion',
    dnaField: 'ancestry_complexion',
    scopeBadge: '',
    checkScope: () => ({ include: true }),
  },
  build: {
    label: 'Build',
    dnaField: 'build',
    scopeBadge: '',
    checkScope: () => ({ include: true }),
  },
  face_structure: {
    label: 'Face',
    dnaField: 'face_structure',
    scopeBadge: 'Front/Side',
    checkScope: (viewId) => (REAR_VIEWS.has(viewId)
      ? { include: false, reason: 'rear view (face turned away)' }
      : { include: true }),
  },
  eyes: {
    label: 'Eyes & Brows',
    dnaField: 'eyes',
    scopeBadge: 'Front/Side',
    checkScope: (viewId) => {
      if (REAR_VIEWS.has(viewId)) return { include: false, reason: 'rear view (eyes not visible)' };
      if (viewId === 'above') return { include: false, reason: 'overhead view (prevents upward eye-contact drift)' };
      return { include: true };
    },
  },
  nose_lips: {
    label: 'Nose & Lips',
    dnaField: 'nose_lips',
    scopeBadge: 'Front/Side',
    checkScope: (viewId) => (REAR_VIEWS.has(viewId)
      ? { include: false, reason: 'rear view (face turned away)' }
      : { include: true }),
  },
  distinctive_marks: {
    label: 'Marks',
    dnaField: 'distinctive_marks',
    scopeBadge: '',
    checkScope: () => ({ include: true }),
  },
  back_profile: {
    label: 'Back & Profile',
    dnaField: 'back_profile',
    scopeBadge: 'Side/Rear',
    checkScope: (viewId) => (SIDE_OR_REAR_VIEWS.has(viewId)
      ? { include: true }
      : { include: false, reason: 'front/pitch view (only active on profile & rear angles)' }),
  },
  hair: {
    label: 'Hair',
    dnaField: 'hair_style',
    scopeBadge: 'Hair layers',
    checkScope: (_viewId, layer) => (layer === 'bald_sculpt'
      ? { include: false, reason: 'Bald Sculpt layer removes scalp hair' }
      : { include: true }),
  },
  outfit: {
    label: 'Wardrobe',
    dnaField: 'outfit',
    scopeBadge: 'Look/Clothed',
    checkScope: (_viewId, layer) => (layer && layer !== 'clothed'
      ? { include: false, reason: `${layer.replace('_', ' ')} layer replaces outfit` }
      : { include: true }),
  },
};

function recipePrefsKey(charId) {
  return `thrum_recipe_prefs_${charId || 'default'}`;
}

export function loadRecipePrefs(charId) {
  try {
    const raw = JSON.parse(localStorage.getItem(recipePrefsKey(charId)) || '{}');
    const order = Array.isArray(raw.order)
      ? [
        ...raw.order.filter((k) => DEFAULT_BLOCK_ORDER.includes(k)),
        ...DEFAULT_BLOCK_ORDER.filter((k) => !raw.order.includes(k)),
      ]
      : [...DEFAULT_BLOCK_ORDER];
    const disabled = Array.isArray(raw.disabled) ? raw.disabled : [];
    return { order, disabled, mode: raw.mode || 'auto' };
  } catch (_) {
    return { order: [...DEFAULT_BLOCK_ORDER], disabled: [], mode: 'auto' };
  }
}

export function saveRecipePrefs(charId, prefs) {
  try {
    localStorage.setItem(recipePrefsKey(charId), JSON.stringify(prefs));
  } catch (_) {}
}

export function extractTraitBlocks(proj) {
  const dna = proj?.dna || {};
  const values = {};

  const idBits = [];
  const age = String(dna.age || '').trim();
  const gender = String(dna.gender_presentation || '').trim();
  if (age && gender) idBits.push(`${age}-year-old ${gender}`);
  else if (gender) idBits.push(gender);
  else if (age) idBits.push(`${age}-year-old adult`);
  if (dna.height_cm) idBits.push(`${dna.height_cm} cm tall`);
  values.identity = idBits.join(', ');

  for (const key of DEFAULT_BLOCK_ORDER) {
    if (key === 'identity' || key === 'hair' || key === 'outfit') continue;
    values[key] = String(dna[key] || '').trim();
  }
  const hairBits = [dna.hair_color, dna.hair_style]
    .map((x) => String(x || '').trim())
    .filter(Boolean);
  if (dna.facial_hair && String(dna.facial_hair).trim().toLowerCase() !== 'none') {
    hairBits.push(String(dna.facial_hair).trim());
  }
  values.hair = hairBits.join(', ');

  const outfitBits = [dna.outfit, dna.footwear]
    .map((x) => String(x || '').trim())
    .filter(Boolean);
  if (dna.accessories && String(dna.accessories).trim().toLowerCase() !== 'none') {
    outfitBits.push(String(dna.accessories).trim());
  }
  values.outfit = outfitBits.join(', ');
  return values;
}

export function evaluateScopedTraits(proj, {
  viewId = 'front',
  layer = null,
  prefs = null,
} = {}) {
  if (!proj) {
    return { included: [], excluded: [], muted: [], prose: '', hasStructuredTraits: false };
  }
  const p = prefs || loadRecipePrefs(proj.id);
  const vals = extractTraitBlocks(proj);
  const included = [];
  const excluded = [];
  const muted = [];
  let filledCount = 0;

  for (const key of p.order) {
    const val = vals[key];
    if (!val) continue;
    filledCount += 1;
    const meta = BLOCK_META[key] || { label: key, dnaField: key, scopeBadge: '' };
    if (p.disabled.includes(key)) {
      muted.push({ key, label: meta.label, dnaField: meta.dnaField, value: val, reason: 'muted by you' });
      continue;
    }
    const verdict = meta.checkScope ? meta.checkScope(viewId || 'front', layer) : { include: true };
    if (!verdict.include) {
      excluded.push({
        key,
        label: meta.label,
        dnaField: meta.dnaField,
        scopeBadge: meta.scopeBadge || '',
        value: val,
        reason: verdict.reason || 'not visible at this angle/layer',
      });
    } else {
      included.push({
        key,
        label: meta.label,
        dnaField: meta.dnaField,
        scopeBadge: meta.scopeBadge || '',
        value: val,
      });
    }
  }

  return {
    included,
    excluded,
    muted,
    prose: included.map((item) => item.value).join(', '),
    hasStructuredTraits: filledCount > 0,
  };
}

export function assembleOrderedTraitProse(proj, prefs = null, { viewId = 'front', layer = null } = {}) {
  return evaluateScopedTraits(proj, { viewId, layer, prefs }).prose;
}

export function detectPoisonBuzzwords(text) {
  const matches = String(text || '').match(H3_POISON_TERMS_RE) || [];
  return Array.from(new Set(matches.map((m) => m.toLowerCase())));
}

export function stripPoisonBuzzwords(text) {
  return String(text || '')
    .replace(H3_POISON_TERMS_RE, '')
    .replace(/\s*,\s*,+/g, ', ')
    .replace(/(^,\s*|\s*,\s*$)/g, '')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

/**
 * Translate raw `<Picture N>` reference bindings from `/compile-prompt` into
 * human-readable reference pills with optional image thumbnails.
 */
export function renderFriendlyBindingsHtml(bindings, {
  project = null,
  fileUrlFn = null,
  guideUrlFn = null,
  viewId = 'front',
} = {}) {
  if (!Array.isArray(bindings) || !bindings.length) {
    return '<span class="muted-xs">Text-only generation — no reference images bound to this roll.</span>';
  }
  const roleFriendly = {
    pose: '3D Pose Silhouette Guide',
    pose_guide: '3D Pose Silhouette Guide',
    face: 'Identity Face Anchor',
    face_crop: 'Native 1:1 Face Crop',
    hero_front: 'Locked Hero Front',
    body: 'Body Proportion Reference',
    outfit: 'Wardrobe Reference',
    hair: 'Hairstyle Reference',
    parent: 'Previous Step Anchor',
  };
  return bindings.map((b, idx) => {
    const slotNum = b.slot || b.index || (idx + 1);
    const label = b.label || roleFriendly[b.role] || `Reference ${slotNum}`;
    let thumbUrl = '';
    if (project && fileUrlFn && b.relpath) {
      thumbUrl = fileUrlFn(project.id, b.relpath);
    } else if (project && guideUrlFn && (b.role === 'pose' || b.role === 'pose_guide' || /guide/i.test(label))) {
      thumbUrl = guideUrlFn(project.guide_style || 'auto', b.view_id || viewId || 'front');
    } else if (project && fileUrlFn) {
      const matchedRef = (project.references || []).find((r) => r.id === b.ref_id || r.label === b.label);
      if (matchedRef?.filename) {
        thumbUrl = fileUrlFn(project.id, `refs/${matchedRef.filename}`);
      } else if (b.role === 'face_crop' || /face crop/i.test(label)) {
        const cropRel = project.sculpt_face_crop_relpath
          || (project.candidates || []).find((c) => c.id === project.locked_candidate_id)?.face_crop_relpath;
        if (cropRel) thumbUrl = fileUrlFn(project.id, cropRel);
      } else if (b.role === 'hero_front' || b.role === 'face' || /hero|front/i.test(label)) {
        const hGen = (project.generations || []).find((g) => g.id === project.hero_front_id || g.id === project.turnaround_slots?.front);
        if (hGen?.image_relpath) thumbUrl = fileUrlFn(project.id, hGen.image_relpath);
      }
    }
    return `
      <span class="ref-binding-pill" data-tip="Bound to engine slot Ref ${slotNum} (${escapeHtml(b.role || 'reference')})">
        ${thumbUrl ? `<img src="${escapeHtml(thumbUrl)}" alt="${escapeHtml(label)}">` : '<span class="mini-badge accent">Ref</span>'}
        <strong>Ref ${slotNum}:</strong>
        <span>${escapeHtml(label)}</span>
      </span>
    `;
  }).join('');
}

/**
 * Mount the interactive Transparent Prompt Recipe Header + Reorderable DNA Chips +
 * Locked Invariants + H3 Buzzword Guard directly above `#positiveInput`.
 */
export function mountPromptRecipeBar({
  containerEl,
  textareaEl,
  getProject,
  getFraming,
  getDualWear,
  getPoseLabel,
  onSyncPromptText,
  onOpenVariablesTab,
}) {
  if (!containerEl) return null;

  let chipsExpanded = false;

  containerEl.innerHTML = `
    <div class="recipe-header-bar">
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <div class="seg-group" data-recipe-mode-seg aria-label="Prompt assembly mode">
          <button type="button" data-rmode="recipe" data-tip="Compose subject automatically from ordered Character Trait blocks">Trait Recipe</button>
          <button type="button" data-rmode="override" data-tip="Custom freeform subject prose (bypasses trait blocks while keeping locked optics & pose)">Freeform Override</button>
        </div>
        <span class="muted-xs" data-recipe-status-note></span>
      </div>
      <div style="display:flex;align-items:center;gap:8px;">
        <button type="button" class="link-btn" data-recipe-toggle-wrap data-tip="Wrap or compact trait blocks strip">Wrap Chips ▾</button>
        <button type="button" class="link-btn" data-recipe-edit-all data-tip="Edit all character trait fields">Edit Traits ↗</button>
      </div>
    </div>
    <div class="recipe-blocks-strip is-compact-row" data-recipe-chips aria-label="Ordered trait blocks and locked invariants"></div>
    <div class="poison-warning-bar" data-poison-bar hidden>
      <span data-poison-msg></span>
      <button type="button" class="btn btn-sm btn-accent" data-poison-clean>Clean CGI Buzzwords</button>
    </div>
  `;

  const modeSeg = containerEl.querySelector('[data-recipe-mode-seg]');
  const statusNote = containerEl.querySelector('[data-recipe-status-note]');
  const chipsEl = containerEl.querySelector('[data-recipe-chips]');
  const wrapToggleBtn = containerEl.querySelector('[data-recipe-toggle-wrap]');
  const poisonBar = containerEl.querySelector('[data-poison-bar]');
  const poisonMsg = containerEl.querySelector('[data-poison-msg]');

  wrapToggleBtn?.addEventListener('click', () => {
    chipsExpanded = !chipsExpanded;
    chipsEl.classList.toggle('is-compact-row', !chipsExpanded);
    wrapToggleBtn.textContent = chipsExpanded ? 'Compact Row ▴' : 'Wrap Chips ▾';
  });

  function refresh() {
    const proj = getProject?.();
    if (!proj) return;
    const prefs = loadRecipePrefs(proj.id);
    const vals = extractTraitBlocks(proj);
    const filledKeys = prefs.order.filter((k) => Boolean(vals[k]));
    const assembled = assembleOrderedTraitProse(proj, prefs);
    const curText = String(textareaEl?.value ?? proj.positive_template ?? '').trim();

    const isOverridden = prefs.mode === 'override'
      || (prefs.mode === 'auto' && Boolean((proj.positive_template || '').trim()) && curText !== assembled && filledKeys.length > 0);
    const activeMode = filledKeys.length === 0 ? 'override' : (isOverridden ? 'override' : 'recipe');

    for (const b of modeSeg.querySelectorAll('button[data-rmode]')) {
      b.classList.toggle('active', b.dataset.rmode === activeMode);
    }

    if (filledKeys.length === 0) {
      statusNote.textContent = 'No structured traits filled yet — typing freeform subject.';
    } else if (activeMode === 'recipe') {
      statusNote.textContent = `${filledKeys.filter((k) => !prefs.disabled.includes(k)).length}/${filledKeys.length} trait blocks active · Click to toggle, ◀ ▶ to reorder`;
    } else {
      statusNote.textContent = `Freeform text overrides ${filledKeys.length} saved traits · Switch to Trait Recipe to re-enable blocks`;
    }

    // Render reorderable trait chips + angle/layer scope cues + locked invariant pills
    const chipHtml = [];
    prefs.order.forEach((key) => {
      const val = vals[key];
      if (!val) return;
      const isOff = prefs.disabled.includes(key);
      const meta = BLOCK_META[key];
      const frontScope = meta.checkScope ? meta.checkScope('front', null) : { include: true };
      const isAngleScopedOutOnFront = !frontScope.include;
      const activePos = filledKeys.indexOf(key);
      const tipPrefix = activeMode === 'override'
        ? 'Currently bypassed by Freeform Override'
        : (isOff
          ? 'Muted — click to include'
          : (isAngleScopedOutOnFront
            ? `Scoped (${meta.scopeBadge}) — omitted on Front 0°, auto-included on profile & rear angles`
            : `Active (${meta.scopeBadge || 'All views'}) — click to mute, or use arrows to reorder`));
      chipHtml.push(`
        <div class="recipe-chip ${isOff ? 'is-off' : ''} ${isAngleScopedOutOnFront ? 'is-scoped-standby' : ''} ${activeMode === 'override' ? 'is-bypassed' : ''}"
          data-trait-key="${key}"
          data-tip="${escapeHtml(tipPrefix)}: ${escapeHtml(val)}">
          ${activePos > 0 ? `<button type="button" class="recipe-chip-move" data-move-key="${key}" data-dir="-1" aria-label="Move ${escapeHtml(meta.label)} earlier">◀</button>` : ''}
          <span class="recipe-chip-k" data-toggle-key="${key}">${escapeHtml(meta.label)}${meta.scopeBadge ? ` <small class="muted-xs">(${escapeHtml(meta.scopeBadge)})</small>` : ''}</span>
          <span class="recipe-chip-v" data-edit-field="${meta.dnaField}">${escapeHtml(val)}</span>
          ${activePos < filledKeys.length - 1 ? `<button type="button" class="recipe-chip-move" data-move-key="${key}" data-dir="1" aria-label="Move ${escapeHtml(meta.label)} later">▶</button>` : ''}
        </div>
      `);
    });

    // Locked Style & Rig Invariants (always active!)
    const framing = getFraming?.() || 'full_body';
    const opticsLabel = framing === 'portrait'
      ? (proj.style_preset === 'photoreal' ? '105mm, window at one side' : '105mm, even light from all sides')
      : (proj.style_preset === 'cinematic_photo' ? '50mm Candid Daylight' : (proj.style_preset === 'photoreal' ? '85mm, window at one side' : '85mm, even light from all sides'));
    chipHtml.push(`
      <span class="recipe-chip is-invariant"
        data-tip="Locked Photoreal Optics Invariant"
        data-tip-detail="Enforces real camera focal length and unretouched skin optics automatically — no 'photorealistic' buzzwords needed.">
        <span aria-hidden="true">🔒</span>
        <span class="recipe-chip-k">Optics:</span>
        <span>${escapeHtml(opticsLabel)}</span>
      </span>
    `);

    if (framing === 'full_body') {
      const poseLbl = getPoseLabel?.() || 'Forward-W';
      const wearLbl = getDualWear?.() || 'Grey + Bare';
      chipHtml.push(`
        <span class="recipe-chip is-invariant"
          data-tip="Locked Rig Pose & Coverage Invariant"
          data-tip-detail="Keeps arms, stance, and studio coverage calibrated for 10-view turnaround & 3D sculpt fitting.">
          <span aria-hidden="true">🔒</span>
          <span class="recipe-chip-k">Rig:</span>
          <span>${escapeHtml(`${poseLbl} · ${wearLbl}`)}</span>
        </span>
      `);
    }

    chipsEl.innerHTML = chipHtml.join('');

    // Check for CGI poison buzzwords in current textarea
    const poison = detectPoisonBuzzwords(textareaEl?.value || '');
    if (poison.length > 0) {
      poisonBar.hidden = false;
      poisonMsg.textContent = `Heads-up: "${poison.join('", "')}" triggers plastic CGI shading on MiniMax H3 (and is stripped by the compiler). Locked 85mm/105mm Optics already enforces real photographic skin.`;
    } else {
      poisonBar.hidden = true;
    }
  }

  modeSeg.addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-rmode]');
    const proj = getProject?.();
    if (!btn || !proj) return;
    const prefs = loadRecipePrefs(proj.id);
    if (btn.dataset.rmode === 'recipe') {
      prefs.mode = 'recipe';
      saveRecipePrefs(proj.id, prefs);
      const assembled = assembleOrderedTraitProse(proj, prefs);
      await onSyncPromptText?.(assembled, { isTraitRecipe: true });
    } else {
      prefs.mode = 'override';
      saveRecipePrefs(proj.id, prefs);
      const cur = String(textareaEl?.value || '').trim() || assembleOrderedTraitProse(proj, prefs);
      await onSyncPromptText?.(cur, { isTraitRecipe: false });
    }
    refresh();
  });

  chipsEl.addEventListener('click', async (e) => {
    const proj = getProject?.();
    if (!proj) return;
    const moveBtn = e.target.closest('[data-move-key]');
    if (moveBtn) {
      e.stopPropagation();
      const key = moveBtn.dataset.moveKey;
      const dir = Number(moveBtn.dataset.dir);
      const prefs = loadRecipePrefs(proj.id);
      const vals = extractTraitBlocks(proj);
      const visible = prefs.order.filter((k) => Boolean(vals[k]));
      const visIdx = visible.indexOf(key);
      const swapKey = visible[visIdx + dir];
      if (swapKey) {
        const iA = prefs.order.indexOf(key);
        const iB = prefs.order.indexOf(swapKey);
        [prefs.order[iA], prefs.order[iB]] = [prefs.order[iB], prefs.order[iA]];
        prefs.mode = 'recipe';
        saveRecipePrefs(proj.id, prefs);
        await onSyncPromptText?.(assembleOrderedTraitProse(proj, prefs), { isTraitRecipe: true });
        refresh();
      }
      return;
    }

    const toggleEl = e.target.closest('[data-toggle-key]');
    if (toggleEl) {
      const key = toggleEl.dataset.toggleKey;
      const prefs = loadRecipePrefs(proj.id);
      if (prefs.disabled.includes(key)) {
        prefs.disabled = prefs.disabled.filter((k) => k !== key);
      } else {
        prefs.disabled.push(key);
      }
      prefs.mode = 'recipe';
      saveRecipePrefs(proj.id, prefs);
      await onSyncPromptText?.(assembleOrderedTraitProse(proj, prefs), { isTraitRecipe: true });
      refresh();
      return;
    }

    const editEl = e.target.closest('[data-edit-field]');
    if (editEl) {
      onOpenVariablesTab?.(editEl.dataset.editField);
    }
  });

  containerEl.querySelector('[data-recipe-edit-all]')?.addEventListener('click', () => {
    onOpenVariablesTab?.();
  });

  containerEl.querySelector('[data-poison-clean]')?.addEventListener('click', async () => {
    if (!textareaEl) return;
    const cleaned = stripPoisonBuzzwords(textareaEl.value);
    await onSyncPromptText?.(cleaned, { isTraitRecipe: false });
    refresh();
  });

  textareaEl?.addEventListener('input', () => {
    const proj = getProject?.();
    if (proj) {
      const prefs = loadRecipePrefs(proj.id);
      const assembled = assembleOrderedTraitProse(proj, prefs);
      if (textareaEl.value.trim() && textareaEl.value.trim() !== assembled) {
        prefs.mode = 'override';
        saveRecipePrefs(proj.id, prefs);
      }
    }
    refresh();
  });

  return { refresh };
}
