/**
 * WP-2 — Parallel Tweak-Thread Studio & Contiguous Range Selection
 *
 * 1. Parallel Tweak-Thread Clustering & Pinning:
 *    - Lets artists pin 1–2 promising casting seeds/prompts as active Tweak Threads
 *      above the raw casting feed so two parallel explorations never get lost in a
 *      300-roll chronological scroll.
 *    - Steps through `Step 1 → Step 2 → Step 3…` (`← / →` or pill clicks) with
 *      pinnable baseline (`vs. Previous Step` | `vs. Step 1 Origin`).
 *    - Shows a clean word-level semantic prompt diff (`-removed` / `+added`) right
 *      beside the embedded P1 Registered Visual Comparator (Blink / Flash / Wipe / Contour / Diff).
 *    - Provides an in-loop Seed- & Pose-Locked Next-Tweak Composer (`⌘↵`) so every
 *      trial isolates what the wording change actually did!
 *
 * 2. Contiguous Range Selection (`Click`, `Shift+Click`, `Cmd/Ctrl+Click`, `Cmd/Ctrl+A`, `Esc`).
 */

import { escapeHtml } from './ui-kit.js';
import { createComparator } from './comparator.js';
import { isSheet, SIZES, tierOf } from './casting.js';

// ---------- Word-Level LCS Diff for Iterative Prompt Tweaks ----------

export function renderWordDiffHtml(beforeText, afterText) {
  const aStr = String(beforeText || '').trim();
  const bStr = String(afterText || '').trim();
  if (!aStr && !bStr) return '<span class="muted-xs">No custom subject wording recorded.</span>';
  if (aStr === bStr) {
    return `<span class="muted-xs" style="display:block;margin-bottom:3px;">Same wording (seed / layer variation):</span><span>${escapeHtml(bStr)}</span>`;
  }

  const tokA = aStr.split(/(\s+)/).filter((t) => t.length > 0);
  const tokB = bStr.split(/(\s+)/).filter((t) => t.length > 0);
  if (tokA.length * tokB.length > 45000) {
    return `<span class="diff-del">${escapeHtml(aStr)}</span> → <span class="diff-add">${escapeHtml(bStr)}</span>`;
  }

  const n = tokA.length;
  const m = tokB.length;
  const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      if (tokA[i] === tokB[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const out = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (tokA[i] === tokB[j]) {
      out.push(escapeHtml(tokA[i]));
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      if (tokA[i].trim()) out.push(`<span class="diff-del">${escapeHtml(tokA[i])}</span>`);
      else out.push(tokA[i]);
      i++;
    } else {
      if (tokB[j].trim()) out.push(`<span class="diff-add">${escapeHtml(tokB[j])}</span>`);
      else out.push(tokB[j]);
      j++;
    }
  }
  while (i < n) {
    if (tokA[i].trim()) out.push(`<span class="diff-del">${escapeHtml(tokA[i])}</span>`);
    i++;
  }
  while (j < m) {
    if (tokB[j].trim()) out.push(`<span class="diff-add">${escapeHtml(tokB[j])}</span>`);
    j++;
  }
  return out.join('');
}

// ---------- Lineage & Seed Tweak-Thread Discovery + Persistence ----------

function threadStoreKey(charId) {
  return `thrum_tweak_threads_${charId || 'default'}`;
}

export function loadPinnedThreads(charId) {
  try {
    const parsed = JSON.parse(localStorage.getItem(threadStoreKey(charId)) || '[]');
    return Array.isArray(parsed) ? parsed : [];
  } catch (_) {
    return [];
  }
}

export function savePinnedThreads(charId, threads) {
  try {
    localStorage.setItem(threadStoreKey(charId), JSON.stringify(threads));
  } catch (_) {}
}

function cleanHumanPrompt(g) {
  const raw = String(g?.prompt || '').trim();
  if (raw) return raw;
  const paras = String(g?.compiled_prompt || '').split(/\n\n+/).map((p) => p.trim()).filter(Boolean);
  const human = paras.find((p) => !/^(The person in <Picture|<Picture \d+>|Match the|Align exact|Preserve the exact)/i.test(p)) || paras[0] || '';
  return human.replace(/\bof <Subject 1>,\s*/i, 'of ').trim();
}

/**
 * Given a starting roll group (or generation ID) and all explore roll groups (oldest -> newest),
 * trace all steps belonging to the same tweak lineage (same seed, explicit parent_id chain,
 * or explicitly appended thread step IDs).
 */
export function resolveThreadSteps(threadMeta, rollGroupsNewestFirst) {
  const chronological = [...rollGroupsNewestFirst].reverse();
  const byGenId = new Map();
  for (const grp of chronological) {
    for (const id of grp.allIds) byGenId.set(id, grp);
  }

  const includedKeys = new Set();
  const steps = [];
  const addGrp = (grp) => {
    if (!grp || includedKeys.has(grp.key)) return;
    includedKeys.add(grp.key);
    steps.push(grp);
  };

  // 1. Explicit step generation IDs saved on thread
  for (const gid of threadMeta.stepGenIds || []) {
    if (byGenId.has(gid)) addGrp(byGenId.get(gid));
  }

  // 2. Root generation + any rolls sharing the locked seed or parent_id chain
  const rootGrp = byGenId.get(threadMeta.rootGenId);
  if (rootGrp) addGrp(rootGrp);
  const targetSeed = threadMeta.seed;
  const targetTier = threadMeta.qualityTier ? tierOf(threadMeta.qualityTier) : null;

  for (const grp of chronological) {
    const g = grp.active;
    if (!g) continue;
    const sameFraming = g.framing === (threadMeta.framing || g.framing);
    const sameTier = !isSheet(g) || !targetTier || tierOf(g.quality_tier) === targetTier;
    if (targetSeed && g.seed === targetSeed && sameFraming && sameTier) {
      addGrp(grp);
    } else if (g.parent_id && byGenId.has(g.parent_id) && includedKeys.has(byGenId.get(g.parent_id).key)) {
      addGrp(grp);
    }
  }

  // Sort chronologically so Step 1 -> Step 2 -> Step N is always oldest to newest
  steps.sort((a, b) => {
    const ta = Date.parse(a.active?.created_at || '') || 0;
    const tb = Date.parse(b.active?.created_at || '') || 0;
    return ta - tb;
  });
  return steps;
}

export function createTweakThreadsStudio({
  mountEl,
  getProject,
  getRollGroups,
  fileUrlFn,
  viewerItemFn = null,
  onRollNextStep,
  onOpenWorkbench,
}) {
  if (!mountEl) return null;

  const comparators = new Map();

  function destroyComparators() {
    for (const cmp of comparators.values()) cmp.destroy?.();
    comparators.clear();
  }

  function pinRollToThread(gen, { label = '' } = {}) {
    const proj = getProject?.();
    if (!proj || !gen) return;
    const threads = loadPinnedThreads(proj.id);
    // Check if already in an active thread
    const genFraming = gen.framing || 'full_body';
    const genTier = isSheet(gen) ? tierOf(gen.quality_tier) : (gen.quality_tier || '');
    const existing = threads.find(
      (t) => (
        (t.seed === gen.seed
          && (t.framing || 'full_body') === genFraming
          && (!isSheet(gen) || !t.qualityTier || tierOf(t.qualityTier) === genTier))
        || (t.stepGenIds || []).includes(gen.id)
      )
    );
    if (existing) {
      if (!existing.stepGenIds.includes(gen.id)) existing.stepGenIds.push(gen.id);
      existing.collapsed = false;
      savePinnedThreads(proj.id, threads);
      render();
      return existing.id;
    }
    const nextNum = threads.length + 1;
    const tierLbl = isSheet(gen) ? ` · ${SIZES[genTier].label}` : '';
    const newThread = {
      id: `thr-${Date.now().toString(36)}`,
      title: label || `Thread ${nextNum} · Seed ${gen.seed}${tierLbl}`,
      rootGenId: gen.id,
      seed: gen.seed,
      framing: genFraming,
      qualityTier: genTier || undefined,
      stepGenIds: [gen.id],
      activeStepIdx: -1, // -1 means latest step
      baselineMode: 'prev', // 'prev' | 'origin'
      collapsed: false,
    };
    // Keep up to 3 pinned threads (typically 1-2 active at once)
    const updated = [...threads.slice(-2), newThread];
    savePinnedThreads(proj.id, updated);
    render();
    return newThread.id;
  }

  function registerGeneratedStep(threadId, genId) {
    const proj = getProject?.();
    if (!proj || !threadId || !genId) return;
    const threads = loadPinnedThreads(proj.id);
    const t = threads.find((x) => x.id === threadId);
    if (!t) return;
    if (!t.stepGenIds.includes(genId)) t.stepGenIds.push(genId);
    t.activeStepIdx = -1;
    savePinnedThreads(proj.id, threads);
    render();
  }

  function render() {
    destroyComparators();
    const proj = getProject?.();
    if (!proj) {
      mountEl.innerHTML = '';
      return;
    }
    const rollGroups = getRollGroups?.() || [];
    let threads = loadPinnedThreads(proj.id);

    // Filter out threads whose rolls were all deleted
    threads = threads.filter((t) => resolveThreadSteps(t, rollGroups).length > 0);
    savePinnedThreads(proj.id, threads);

    if (!threads.length) {
      mountEl.innerHTML = '';
      return;
    }

    mountEl.innerHTML = '';
    for (const thr of threads) {
      const steps = resolveThreadSteps(thr, rollGroups);
      const total = steps.length;
      const activeIdx = (thr.activeStepIdx >= 0 && thr.activeStepIdx < total)
        ? thr.activeStepIdx
        : total - 1;
      const baseIdx = total <= 1
        ? 0
        : (thr.baselineMode === 'origin' ? 0 : Math.max(0, activeIdx - 1));

      const activeGrp = steps[activeIdx];
      const baseGrp = steps[baseIdx];
      const activeGen = activeGrp.active;
      const baseGen = baseGrp.active;
      const activePrompt = cleanHumanPrompt(activeGen);
      const basePrompt = cleanHumanPrompt(baseGen);

      const card = document.createElement('section');
      card.className = 'tweak-thread-card';
      card.dataset.threadId = thr.id;
      card.innerHTML = `
        <div class="tweak-thread-head">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="mini-badge accent">⇄ Tweak Thread</span>
            <strong>${escapeHtml(thr.title)}</strong>
            <span class="mini-badge mono" data-tip="Seed and pose remain locked across steps so every trial isolates your prompt wording change">🔒 Seed ${activeGen.seed}</span>
            <span class="muted-xs">${total} step${total === 1 ? '' : 's'}</span>
          </div>
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <div class="seg-group" aria-label="Comparison baseline">
              <button type="button" data-thr-base="prev" class="${thr.baselineMode !== 'origin' ? 'active' : ''}" data-tip="Compare active step against the immediately preceding step">vs. Prev</button>
              <button type="button" data-thr-base="origin" class="${thr.baselineMode === 'origin' ? 'active' : ''}" data-tip="Compare active step against Step 1 origin">vs. Step 1</button>
            </div>
            <button type="button" class="btn btn-sm" data-thr-wb data-tip="Peel layers or test angles for this step in the Workbench">Open in Workbench</button>
            <button type="button" class="btn-icon" data-thr-collapse data-tip="${thr.collapsed ? 'Expand thread' : 'Minimize thread'}">${thr.collapsed ? '▾' : '▴'}</button>
            <button type="button" class="btn-icon" data-thr-unpin data-tip="Unpin thread (keeps all generated rolls in the grid)">✕</button>
          </div>
        </div>

        <div class="tweak-steps-bar" role="tablist" aria-label="Tweak history steps">
          <button type="button" class="btn btn-sm" data-thr-step-delta="-1" ${activeIdx <= 0 ? 'disabled' : ''} data-tip="Previous tweak step" data-kbd="←">‹</button>
          ${steps.map((s, idx) => `
            <button type="button" class="tweak-step-pill ${idx === activeIdx ? 'is-active' : ''} ${(idx === baseIdx && total > 1 && idx !== activeIdx) ? 'is-baseline' : ''}"
              data-thr-step="${idx}"
              data-tip="Step ${idx + 1}${idx === baseIdx && total > 1 && idx !== activeIdx ? ' (Baseline A)' : ''}">
              <span>Step ${idx + 1}</span>
            </button>
          `).join('')}
          <button type="button" class="btn btn-sm" data-thr-step-delta="1" ${activeIdx >= total - 1 ? 'disabled' : ''} data-tip="Next tweak step" data-kbd="→">›</button>
        </div>

        <div class="tweak-thread-body" ${thr.collapsed ? 'hidden' : ''}>
          <div data-thr-comparator-mount style="min-height:330px;display:flex;"></div>
          <div class="tweak-next-box">
            <div>
              <div class="row-between">
                <span class="section-kicker">${total > 1 && activeIdx !== baseIdx ? `WORDING DIFF (STEP ${baseIdx + 1} → STEP ${activeIdx + 1})` : 'STEP 1 ORIGIN PROMPT'}</span>
                <span class="muted-xs">Hold Space on image to blink</span>
              </div>
              <div class="tweak-diff-box mt-4">${total > 1 && activeIdx !== baseIdx ? renderWordDiffHtml(basePrompt, activePrompt) : escapeHtml(activePrompt)}</div>
            </div>

            <div class="composer-card" style="margin-top:auto;">
              <div class="row-between">
                <span class="section-kicker">TRY NEXT WORDING TWEAK (STEP ${total + 1})</span>
                <span class="mini-badge ok">Seed &amp; Pose Locked</span>
              </div>
              <textarea class="textarea-clean" data-thr-prompt rows="3" placeholder="Adjust specific phrasing (e.g. sharper cheekbones, lighter freckles)…">${escapeHtml(activePrompt)}</textarea>
              <div class="row-between">
                <span class="muted-xs">Appends Step ${total + 1} to this thread</span>
                <button type="button" class="btn btn-primary btn-sm" data-thr-roll data-tip="Render next step with locked seed ${activeGen.seed}" data-kbd="⌘↵">Roll Step ${total + 1} →</button>
              </div>
            </div>
          </div>
        </div>
      `;

      mountEl.appendChild(card);

      if (!thr.collapsed) {
        const cmpMount = card.querySelector('[data-thr-comparator-mount]');
        const cmp = createComparator(cmpMount, { defaultMode: 'blink', compact: true });
        comparators.set(thr.id, cmp);
        const makeItem = (g, grp, lbl) => (viewerItemFn
          ? viewerItemFn(g, lbl, grp)
          : {
            id: g.id,
            src: fileUrlFn(proj.id, g.image_relpath),
            label: lbl,
            sub: `Seed ${g.seed} · ${g.width}×${g.height}`,
          });
        const itemA = makeItem(baseGen, baseGrp, `Step ${baseIdx + 1}`);
        const itemB = makeItem(activeGen, activeGrp, `Step ${activeIdx + 1}`);
        cmp.setPair(total > 1 ? itemA : null, itemB);
      }

      const updateThread = (mutator) => {
        const list = loadPinnedThreads(proj.id);
        const target = list.find((x) => x.id === thr.id);
        if (!target) return;
        mutator(target);
        savePinnedThreads(proj.id, list);
        render();
      };

      card.addEventListener('click', async (e) => {
        const stepBtn = e.target.closest('[data-thr-step]');
        if (stepBtn) {
          updateThread((t) => { t.activeStepIdx = Number(stepBtn.dataset.thrStep); });
          return;
        }
        const deltaBtn = e.target.closest('[data-thr-step-delta]');
        if (deltaBtn) {
          const d = Number(deltaBtn.dataset.thrStepDelta);
          updateThread((t) => { t.activeStepIdx = Math.max(0, Math.min(total - 1, activeIdx + d)); });
          return;
        }
        const baseBtn = e.target.closest('[data-thr-base]');
        if (baseBtn) {
          updateThread((t) => { t.baselineMode = baseBtn.dataset.thrBase; });
          return;
        }
        if (e.target.closest('[data-thr-collapse]')) {
          updateThread((t) => { t.collapsed = !t.collapsed; });
          return;
        }
        if (e.target.closest('[data-thr-unpin]')) {
          const list = loadPinnedThreads(proj.id).filter((x) => x.id !== thr.id);
          savePinnedThreads(proj.id, list);
          render();
          return;
        }
        if (e.target.closest('[data-thr-wb]')) {
          onOpenWorkbench?.(activeGen.id);
          return;
        }
        if (e.target.closest('[data-thr-roll]')) {
          const ta = card.querySelector('[data-thr-prompt]');
          const nextPrompt = String(ta?.value || '').trim();
          if (!nextPrompt) return;
          await onRollNextStep?.({
            threadId: thr.id,
            seed: activeGen.seed,
            framing: activeGen.framing || 'full_body',
            posePreset: activeGen.pose_preset || undefined,
            qualityTier: activeGen.quality_tier || undefined,
            usePoseGuide: Boolean(activeGen.guide_used),
            parentId: isSheet(activeGen) ? undefined : activeGen.id,
            prompt: nextPrompt,
            negativePrompt: activeGen.negative_prompt || '',
          });
        }
      });

      const ta = card.querySelector('[data-thr-prompt]');
      ta?.addEventListener('keydown', async (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
          e.preventDefault();
          e.stopPropagation();
          card.querySelector('[data-thr-roll]')?.click();
        }
      });

      card.addEventListener('keydown', (e) => {
        const tag = e.target?.tagName;
        if (tag === 'TEXTAREA' || tag === 'INPUT' || e.target.closest('.p1-comparator')) return;
        if (e.key === 'ArrowLeft' && activeIdx > 0) {
          e.preventDefault();
          updateThread((t) => { t.activeStepIdx = activeIdx - 1; });
        } else if (e.key === 'ArrowRight' && activeIdx < total - 1) {
          e.preventDefault();
          updateThread((t) => { t.activeStepIdx = activeIdx + 1; });
        }
      });

      requestAnimationFrame(() => {
        const activePill = card.querySelector('.tweak-step-pill.is-active');
        activePill?.scrollIntoView?.({ block: 'nearest', inline: 'center' });
      });
    }
  }

  return {
    render,
    pinRollToThread,
    registerGeneratedStep,
    destroy: destroyComparators,
  };
}

// ---------- Contiguous Range Selection (Click + Shift+Click + Cmd/Ctrl+Click) ----------

export function applyContiguousSelection({
  orderedGroups,
  clickedGroupKey,
  anchorGroupKey,
  selectedIds,
  shiftKey = false,
  metaKey = false,
  selectMode = false,
}) {
  const curSet = new Set(selectedIds || []);
  const clickedIdx = orderedGroups.findIndex((g) => g.key === clickedGroupKey);
  if (clickedIdx < 0) return { selectedIds: Array.from(curSet), anchorGroupKey };

  const clickedGrp = orderedGroups[clickedIdx];

  if (shiftKey) {
    const anchorIdx = anchorGroupKey
      ? orderedGroups.findIndex((g) => g.key === anchorGroupKey)
      : 0;
    const effAnchorIdx = anchorIdx >= 0 ? anchorIdx : 0;
    const lo = Math.min(effAnchorIdx, clickedIdx);
    const hi = Math.max(effAnchorIdx, clickedIdx);
    for (let i = lo; i <= hi; i++) {
      for (const id of orderedGroups[i].allIds) curSet.add(id);
    }
    return {
      selectedIds: Array.from(curSet),
      anchorGroupKey: anchorGroupKey || orderedGroups[effAnchorIdx]?.key || clickedGroupKey,
      enterSelectMode: true,
    };
  }

  if (metaKey || selectMode) {
    const anyPresent = clickedGrp.allIds.some((id) => curSet.has(id));
    if (anyPresent) {
      for (const id of clickedGrp.allIds) curSet.delete(id);
    } else {
      for (const id of clickedGrp.allIds) curSet.add(id);
    }
    return {
      selectedIds: Array.from(curSet),
      anchorGroupKey: clickedGroupKey,
      enterSelectMode: true,
    };
  }

  return { selectedIds: Array.from(curSet), anchorGroupKey: clickedGroupKey, enterSelectMode: false };
}
