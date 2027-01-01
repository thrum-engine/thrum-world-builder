/**
 * Neutral Optics Atelier — Shared UI Kit (WP-4 & WP-1)
 * - 3-State Appearance Sync (System / Light / Dark) with live matchMedia listener
 * - Instant (~110ms) hover + :focus-visible floating accessible tooltips (role="tooltip")
 *   supporting shortcut badges and 4-part metric explanations (Name, Scale, Cause, Action)
 * - Non-blocking Undo Toast stack (Cmd/Ctrl+Z) & Styled In-App Confirmation Dialog
 * - Seam-collapsible ([ / Cmd+B) & pointer-resizable studio rails and composer splitters
 */

const THEME_STORAGE_KEY = 'thrum_theme_mode'; // 'system' | 'light' | 'dark'

export function escapeHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// ---------- 1. 3-State Appearance Picker (System / Light / Dark) ----------

export function createThemeController({ mountEl, onThemeResolved } = {}) {
  const mql = window.matchMedia('(prefers-color-scheme: dark)');
  let mode = localStorage.getItem(THEME_STORAGE_KEY) || 'system';
  if (!['system', 'light', 'dark'].includes(mode)) mode = 'system';

  function resolveTheme(m = mode) {
    if (m === 'light' || m === 'dark') return m;
    return mql.matches ? 'dark' : 'light';
  }

  function apply(nextMode = mode) {
    mode = ['system', 'light', 'dark'].includes(nextMode) ? nextMode : 'system';
    try {
      localStorage.setItem(THEME_STORAGE_KEY, mode);
    } catch (_) {}
    const resolved = resolveTheme(mode);
    document.documentElement.dataset.themeMode = mode;
    document.documentElement.dataset.theme = resolved;
    if (mountEl) {
      for (const btn of mountEl.querySelectorAll('button[data-theme-mode]')) {
        const active = btn.dataset.themeMode === mode;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      }
    }
    if (typeof onThemeResolved === 'function') {
      onThemeResolved({ mode, resolved });
    }
  }

  if (mountEl) {
    mountEl.innerHTML = `
      <button type="button" data-theme-mode="system" data-tip="Match operating system appearance" aria-label="System appearance">
        <span aria-hidden="true">◐</span><span class="theme-lbl">System</span>
      </button>
      <button type="button" data-theme-mode="light" data-tip="Daylight studio surround" aria-label="Light appearance">
        <span aria-hidden="true">☀</span><span class="theme-lbl">Light</span>
      </button>
      <button type="button" data-theme-mode="dark" data-tip="Darkroom studio surround" aria-label="Dark appearance">
        <span aria-hidden="true">☾</span><span class="theme-lbl">Dark</span>
      </button>
    `;
    mountEl.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-theme-mode]');
      if (!btn) return;
      apply(btn.dataset.themeMode);
    });
  }

  mql.addEventListener('change', () => {
    if (mode === 'system') apply('system');
  });

  apply(mode);
  return {
    getMode: () => mode,
    getResolved: () => resolveTheme(mode),
    setMode: apply,
  };
}

// ---------- 2. Instant Accessible Floating Tooltips (~110ms, hover + focus) ----------

let tooltipSingleton = null;

export function initAccessibleTooltips() {
  if (tooltipSingleton) return tooltipSingleton;

  const tipEl = document.createElement('div');
  tipEl.id = 'studioFloatingTooltip';
  tipEl.className = 'studio-tooltip';
  tipEl.setAttribute('role', 'tooltip');
  tipEl.hidden = true;
  document.body.appendChild(tipEl);

  let showTimer = null;
  let activeTarget = null;

  function upgradeNativeTitles(root = document) {
    const titled = root.querySelectorAll ? root.querySelectorAll('[title]') : [];
    for (const el of titled) {
      if (el.tagName === 'IFRAME' || el.tagName === 'STYLE') continue;
      const raw = el.getAttribute('title');
      if (raw && !el.dataset.tip) {
        // Extract trailing shortcut in parens if present, e.g. "Reset zoom (0)"
        const m = raw.match(/^(.*?)\s*\((⌘[^)]+|Shift\+[^)]+|Ctrl\+[^)]+|Space|Esc|←\s*\/\s*→|\[|\]|[A-Z0-9])\)\s*$/);
        if (m && m[1].trim()) {
          el.dataset.tip = m[1].trim();
          if (!el.dataset.kbd) el.dataset.kbd = m[2].trim();
        } else {
          el.dataset.tip = raw.trim();
        }
        if (!el.getAttribute('aria-label') && !el.textContent.trim()) {
          el.setAttribute('aria-label', el.dataset.tip);
        }
      }
      el.removeAttribute('title');
    }
  }

  function positionTip(target) {
    const rect = target.getBoundingClientRect();
    const tipRect = tipEl.getBoundingClientRect();
    const pad = 8;
    let top = rect.bottom + 7;
    if (top + tipRect.height > window.innerHeight - pad) {
      top = Math.max(pad, rect.top - tipRect.height - 7);
    }
    let left = rect.left + rect.width / 2 - tipRect.width / 2;
    left = Math.max(pad, Math.min(window.innerWidth - tipRect.width - pad, left));
    tipEl.style.top = `${Math.round(top)}px`;
    tipEl.style.left = `${Math.round(left)}px`;
  }

  function showFor(target) {
    const title = target.dataset.tip;
    if (!title) return;
    activeTarget = target;
    const kbd = target.dataset.kbd || '';
    const detail = target.dataset.tipDetail || '';
    const detailLines = detail
      ? detail.split('\n').filter(Boolean).map((line) => `<div>${escapeHtml(line)}</div>`).join('')
      : '';
    tipEl.innerHTML = `
      <div class="studio-tooltip-head">
        <span>${escapeHtml(title)}</span>
        ${kbd ? `<span class="studio-tooltip-kbd">${escapeHtml(kbd)}</span>` : ''}
      </div>
      ${detailLines ? `<div class="studio-tooltip-detail">${detailLines}</div>` : ''}
    `;
    tipEl.hidden = false;
    target.setAttribute('aria-describedby', tipEl.id);
    positionTip(target);
    requestAnimationFrame(() => tipEl.classList.add('is-visible'));
  }

  function hide() {
    clearTimeout(showTimer);
    showTimer = null;
    if (activeTarget) {
      activeTarget.removeAttribute('aria-describedby');
      activeTarget = null;
    }
    tipEl.classList.remove('is-visible');
    tipEl.hidden = true;
  }

  function resolveTipTarget(node) {
    if (!node || !node.closest) return null;
    const titled = node.closest('[title]');
    if (titled) upgradeNativeTitles(titled.parentElement || document);
    return node.closest('[data-tip]');
  }

  document.addEventListener('pointerover', (e) => {
    const t = resolveTipTarget(e.target);
    if (!t) {
      if (activeTarget) hide();
      return;
    }
    if (t === activeTarget) return;
    clearTimeout(showTimer);
    showTimer = setTimeout(() => showFor(t), 110);
  });

  document.addEventListener('pointerout', (e) => {
    if (!activeTarget) return;
    if (e.relatedTarget && activeTarget.contains(e.relatedTarget)) return;
    hide();
  });

  document.addEventListener('focusin', (e) => {
    const t = resolveTipTarget(e.target);
    if (!t) return;
    clearTimeout(showTimer);
    showFor(t);
  });

  document.addEventListener('focusout', () => hide());
  document.addEventListener('pointerdown', () => hide());
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') hide();
  });

  upgradeNativeTitles(document);
  const mo = new MutationObserver((mutations) => {
    for (const m of mutations) {
      for (const n of m.addedNodes) {
        if (n.nodeType === 1) {
          if (n.hasAttribute?.('title')) upgradeNativeTitles(n.parentElement || document);
          upgradeNativeTitles(n);
        }
      }
    }
  });
  mo.observe(document.body, { childList: true, subtree: true });

  tooltipSingleton = { upgradeNativeTitles, hide };
  return tooltipSingleton;
}

// ---------- 3. Non-Blocking Undo Toasts (Cmd/Ctrl+Z) & Styled Confirm Modal ----------

const undoStack = [];

export function pushToast(msg, kind = 'info', { durationMs = 4200 } = {}) {
  const stack = document.getElementById('toastStack');
  if (!stack) return;
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.setAttribute('role', 'status');
  el.innerHTML = `<span>${escapeHtml(msg)}</span>`;
  stack.appendChild(el);
  setTimeout(() => el.remove(), durationMs);
}

/**
 * Execute an optimistic UI removal immediately, offer a 6s Undo button + Cmd/Ctrl+Z,
 * and commit the backend destructive action only if not undone.
 */
export function runUndoableAction({
  message,
  applyOptimistic,
  rollbackOptimistic,
  commitAction,
  timeoutMs = 5800,
}) {
  const stack = document.getElementById('toastStack');
  if (typeof applyOptimistic === 'function') applyOptimistic();

  let settled = false;
  const entry = {
    undo() {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      const idx = undoStack.indexOf(entry);
      if (idx >= 0) undoStack.splice(idx, 1);
      el?.remove();
      if (typeof rollbackOptimistic === 'function') rollbackOptimistic();
      pushToast('Undone', 'ok', { durationMs: 2200 });
    },
    async commit() {
      if (settled) return;
      settled = true;
      const idx = undoStack.indexOf(entry);
      if (idx >= 0) undoStack.splice(idx, 1);
      el?.remove();
      try {
        if (typeof commitAction === 'function') await commitAction();
      } catch (err) {
        if (typeof rollbackOptimistic === 'function') rollbackOptimistic();
        pushToast(err?.message || 'Action failed — restored item', 'err');
      }
    },
  };

  const el = document.createElement('div');
  el.className = 'toast';
  el.setAttribute('role', 'status');
  el.innerHTML = `
    <span>${escapeHtml(message)}</span>
    <button type="button" class="toast-undo-btn" data-tip="Undo action" data-kbd="⌘Z">Undo</button>
  `;
  el.querySelector('.toast-undo-btn')?.addEventListener('click', () => entry.undo());
  stack?.appendChild(el);

  const timer = setTimeout(() => { entry.commit(); }, timeoutMs);
  undoStack.push(entry);
  return entry;
}

globalThis.window?.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && !e.shiftKey && e.key.toLowerCase() === 'z') {
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA') return;
    const latest = undoStack[undoStack.length - 1];
    if (latest) {
      e.preventDefault();
      latest.undo();
    }
  }
});

/**
 * Styled in-app consequence confirmation modal (replaces all raw window.confirm calls
 * for high-blast-radius actions such as billable RunPod GPU rent/termination or whole-project deletion).
 */
export function confirmActionModal({
  title = 'Confirm Action',
  body = '',
  confirmLabel = 'Confirm',
  cancelLabel = 'Cancel',
  danger = false,
} = {}) {
  return new Promise((resolve) => {
    const prevFocus = document.activeElement;
    const backdrop = document.createElement('div');
    backdrop.className = 'modal-backdrop';
    backdrop.setAttribute('role', 'dialog');
    backdrop.setAttribute('aria-modal', 'true');
    backdrop.innerHTML = `
      <div class="modal-card">
        <div class="modal-head">
          <strong>${escapeHtml(title)}</strong>
          <button type="button" class="btn-icon" data-dialog-cancel aria-label="Close">✕</button>
        </div>
        <div class="modal-body">
          <div style="white-space:pre-line;color:var(--text-soft);line-height:1.5;">${escapeHtml(body)}</div>
          <div class="modal-foot">
            <button type="button" class="btn" data-dialog-cancel>${escapeHtml(cancelLabel)}</button>
            <button type="button" class="btn ${danger ? 'btn-danger' : 'btn-primary'}" data-dialog-confirm>${escapeHtml(confirmLabel)}</button>
          </div>
        </div>
      </div>
    `;

    function cleanup(answer) {
      document.removeEventListener('keydown', onKey);
      backdrop.remove();
      if (prevFocus && typeof prevFocus.focus === 'function') prevFocus.focus();
      resolve(answer);
    }

    function onKey(e) {
      if (e.key === 'Escape') {
        e.preventDefault();
        cleanup(false);
      }
    }

    backdrop.addEventListener('click', (e) => {
      if (e.target === backdrop || e.target.closest('[data-dialog-cancel]')) cleanup(false);
      else if (e.target.closest('[data-dialog-confirm]')) cleanup(true);
    });
    document.addEventListener('keydown', onKey);
    document.body.appendChild(backdrop);
    backdrop.querySelector('[data-dialog-confirm]')?.focus();
  });
}

// ---------- 4. Inline Copy Morph Helper ----------

export async function copyWithButtonFeedback(btn, text, { doneLabel = '✓ Copied', fallbackToast = '' } = {}) {
  const origHtml = btn ? btn.innerHTML : '';
  try {
    await navigator.clipboard.writeText(text);
  } catch (_) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
  }
  if (btn) {
    btn.textContent = doneLabel;
    btn.classList.add('btn-ok');
    setTimeout(() => {
      btn.innerHTML = origHtml;
      btn.classList.remove('btn-ok');
    }, 1800);
  }
  if (fallbackToast) pushToast(fallbackToast, 'ok');
}

// ---------- 5. Seam-Collapsible & Resizable Rail + Composer Splitter ----------

export function initCollapsibleRail(railEl) {
  if (!railEl || railEl.dataset.seamReady) return;
  railEl.dataset.seamReady = '1';

  const seamBar = document.createElement('div');
  seamBar.className = 'rail-seam-bar';
  seamBar.innerHTML = `
    <span class="rail-seam-title section-kicker">Studio Parameters</span>
    <button type="button" id="railSeamToggleBtn" class="btn-icon" aria-expanded="true"
      data-tip="Collapse or expand parameter rail" data-kbd="⌘B">◧</button>
    <span class="rail-collapsed-label" title="Expand Studio Rail">Parameters</span>
  `;
  railEl.prepend(seamBar);

  const resizer = document.createElement('div');
  resizer.className = 'rail-resizer';
  resizer.setAttribute('aria-hidden', 'true');
  railEl.appendChild(resizer);

  let collapsed = localStorage.getItem('thrum_rail_collapsed') === '1';
  const savedW = Number(localStorage.getItem('thrum_rail_width') || 0);
  if (savedW >= 256 && savedW <= 440) {
    railEl.style.setProperty('--rail-w', `${savedW}px`);
  }

  function applyCollapse(next) {
    collapsed = Boolean(next);
    railEl.classList.toggle('is-collapsed', collapsed);
    const btn = seamBar.querySelector('#railSeamToggleBtn');
    if (btn) btn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    try {
      localStorage.setItem('thrum_rail_collapsed', collapsed ? '1' : '0');
    } catch (_) {}
  }

  seamBar.querySelector('#railSeamToggleBtn')?.addEventListener('click', () => applyCollapse(!collapsed));
  seamBar.querySelector('.rail-collapsed-label')?.addEventListener('click', () => applyCollapse(false));

  let dragging = false;
  resizer.addEventListener('pointerdown', (e) => {
    if (collapsed) return;
    dragging = true;
    resizer.classList.add('is-dragging');
    resizer.setPointerCapture(e.pointerId);
  });
  resizer.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const rect = railEl.parentElement.getBoundingClientRect();
    const w = Math.max(256, Math.min(440, Math.round(e.clientX - rect.left)));
    railEl.style.setProperty('--rail-w', `${w}px`);
    try {
      localStorage.setItem('thrum_rail_width', String(w));
    } catch (_) {}
  });
  resizer.addEventListener('pointerup', () => {
    dragging = false;
    resizer.classList.remove('is-dragging');
  });

  window.addEventListener('keydown', (e) => {
    if (railEl.hidden) return;
    const tag = document.activeElement?.tagName;
    const inInput = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'b') {
      e.preventDefault();
      applyCollapse(!collapsed);
    } else if (!inInput && !e.metaKey && !e.ctrlKey && !e.altKey && e.key === '[') {
      // Only toggle rail on '[' when not scrubbing inside a focused comparator
      if (document.activeElement?.closest('.p1-comparator, .tweak-thread-card')) return;
      e.preventDefault();
      applyCollapse(!collapsed);
    }
  });

  applyCollapse(collapsed);
}

export function initComposerSplitter(dockEl, textareaEl) {
  if (!dockEl || !textareaEl || dockEl.dataset.splitterReady) return;
  dockEl.dataset.splitterReady = '1';

  const handle = document.createElement('div');
  handle.className = 'composer-drag-handle';
  handle.dataset.tip = 'Drag to resize prompt editor';
  dockEl.prepend(handle);

  let dragging = false;
  let startY = 0;
  let startH = 0;

  handle.addEventListener('pointerdown', (e) => {
    dragging = true;
    startY = e.clientY;
    startH = textareaEl.getBoundingClientRect().height;
    handle.setPointerCapture(e.pointerId);
  });
  handle.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const nextH = Math.max(54, Math.min(280, Math.round(startH + (startY - e.clientY))));
    textareaEl.style.height = `${nextH}px`;
    textareaEl.dataset.userResized = '1';
  });
  handle.addEventListener('pointerup', () => { dragging = false; });
}

// ---------- 6. Accessible Overlay / Modal Focus Manager ----------

const activeOverlayStack = [];

export function openManagedOverlay(overlayEl, { initialFocusSelector = '' } = {}) {
  if (!overlayEl) return;
  const prevFocus = document.activeElement;
  overlayEl.hidden = false;
  if (!activeOverlayStack.some((x) => x.el === overlayEl)) {
    activeOverlayStack.push({ el: overlayEl, prevFocus });
  }
  requestAnimationFrame(() => {
    const target = (initialFocusSelector ? overlayEl.querySelector(initialFocusSelector) : null)
      || overlayEl.querySelector('input:not([hidden]), textarea:not([hidden]), select:not([hidden]), button:not([hidden])');
    target?.focus?.({ preventScroll: true });
  });
}

export function closeManagedOverlay(overlayEl) {
  if (!overlayEl || overlayEl.hidden) return false;
  overlayEl.hidden = true;
  const idx = activeOverlayStack.findIndex((x) => x.el === overlayEl);
  if (idx >= 0) {
    const [entry] = activeOverlayStack.splice(idx, 1);
    if (entry?.prevFocus && typeof entry.prevFocus.focus === 'function') {
      entry.prevFocus.focus({ preventScroll: true });
    }
  }
  return true;
}

export function closeTopManagedOverlay() {
  while (activeOverlayStack.length > 0) {
    const top = activeOverlayStack[activeOverlayStack.length - 1];
    if (top.el && !top.el.hidden) {
      return closeManagedOverlay(top.el);
    }
    activeOverlayStack.pop();
  }
  return false;
}

document.addEventListener('keydown', (e) => {
  if (e.key !== 'Tab' || activeOverlayStack.length === 0) return;
  const top = activeOverlayStack[activeOverlayStack.length - 1]?.el;
  if (!top || top.hidden) return;
  const focusables = Array.from(
    top.querySelectorAll('button:not([disabled]):not([hidden]), [href], input:not([disabled]):not([hidden]), select:not([disabled]):not([hidden]), textarea:not([disabled]):not([hidden]), [tabindex]:not([tabindex="-1"])')
  ).filter((el) => el.offsetParent !== null);
  if (!focusables.length) return;
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  if (e.shiftKey && document.activeElement === first) {
    e.preventDefault();
    last.focus();
  } else if (!e.shiftKey && document.activeElement === last) {
    e.preventDefault();
    first.focus();
  }
});

// ---------- 7. Self-Decoding 4-Part Pose & Photometric Metric Decoder ----------

export function formatTurnaroundMetricBadge(qc) {
  if (!qc) return null;
  const rawIou = Number(qc.aligned_iou ?? qc.silhouette_iou ?? NaN);
  const hasIou = Number.isFinite(rawIou) && rawIou > 0;
  const pct = hasIou ? Math.round(rawIou * 100) : null;
  const passed = Boolean(qc.passed);
  const hasWarn = qc.status === 'warn' || !passed;
  const blocking = Array.isArray(qc.blocking_reasons) ? qc.blocking_reasons : [];
  const warnings = Array.isArray(qc.warnings) ? qc.warnings : [];
  const lightNote = blocking.length ? blocking.join('; ') : (warnings.length ? warnings.join('; ') : '');

  if (pct !== null) {
    const poseHealthy = pct >= 72;
    const allHealthy = passed && !hasWarn && poseHealthy;
    const label = (!passed && poseHealthy)
      ? `Pose ${pct}% · Light ⚠`
      : `Pose Match ${pct}%`;
    const cls = allHealthy ? 'pass' : 'warn';
    let cause = 'Silhouette and studio lighting pass rig checks.';
    let action = 'No action needed — ready for 3D sculpt fitting.';
    if (!passed && lightNote) {
      cause = `Lighting/symmetry check flagged: ${lightNote}.`;
      action = 'Inspect lighting balance in Comparator; re-roll this angle if shadow crosses torso midline.';
    } else if (!poseHealthy) {
      cause = 'Below 72% standard rig overlap — common for petite, tall, or custom body proportions even when arm posture is clean.';
      action = 'Select "vs. 3D Pose Guide" in Comparator to verify arm angle; re-roll only if limbs drifted.';
    } else if (lightNote) {
      cause = lightNote;
      action = 'Review in Comparator before exporting 3D package.';
    }
    const detail = [
      `Scale: ${pct}% pose overlap (target ≥ 72%)${!passed ? ' · Photometric gate blocked' : ''}`,
      `Why: ${cause}`,
      `Action: ${action}`,
    ].join('\n');
    return { label, cls, tip: 'Pose & Lighting Readiness', detail };
  }

  const bgStops = Number(qc.bg_lr_stops ?? 0);
  const skinStops = Number(qc.skin_lr_stops ?? 0);
  const maxStops = Math.max(Math.abs(bgStops), Math.abs(skinStops));
  const allOk = passed && qc.status !== 'warn';
  const label = allOk ? 'Lighting Even' : 'Shadow Drift';
  const cls = allOk ? 'pass' : 'warn';
  const reasons = lightNote || 'Directional shadow asymmetry detected.';
  const detail = [
    `Scale: ${maxStops.toFixed(2)} stops L/R delta · Target ≤ 0.35 stops`,
    `Why: ${allOk ? 'Symmetric studio wrap-around daylight.' : reasons}`,
    `Action: ${allOk ? 'Ready for 3D sculpt.' : 'Inspect in Comparator; re-roll angle if shadow crosses torso midline.'}`,
  ].join('\n');
  return { label, cls, tip: 'Turnaround Photometric Balance', detail };
}
