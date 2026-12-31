/**
 * P1 — Unified Multi-Mode Registered Visual Comparator (WP-2)
 * Mounted across:
 *   1. Parallel Tweak-Thread Scrubber (1 · Casting)
 *   2. Candidate Multi-Roll Compare Dialog (replacing naive side-by-side compareModal)
 *   3. Docked Candidate Workbench (Dressed <-> Grey <-> Bare <-> Bald Sculpt peels)
 *   4. 2 · Looks Wardrobe Lab (Active Look vs. Locked Hero Identity)
 *   5. 3 · Turnaround 10-View Loupe (Angle / Normal / Depth / Guide vs. Hero Front)
 *
 * Modes & Consistent Keyboard Shortcuts:
 *   - Blink (B) + Hold-to-Peek (Space): zero-saccade registered A/B flip
 *   - Flash (F): rhythmic 680ms A<->B auto-flash (honours prefers-reduced-motion)
 *   - Wipe (W): interactive draggable curtain split
 *   - Contour (C): Sobel edge-silhouette outline of Baseline A superimposed onto B
 *   - Diff (D): perceptual pixel-difference heatmap with live % delta readout
 *   - Split 1:1 (S): synchronized dual-pane zoom & pan
 *   - Framing presets: Full · Face · Eyes · Hands · Feet + pointer-anchored zoom (0 reset)
 *   - Registration nudge: Align X / Y / Scale lock when two renders shift slightly
 */

import { escapeHtml } from './ui-kit.js';

const CROP_PRESETS = {
  full: { z: 1.0, xf: 0, yf: 0 },
  face: { z: 2.8, xf: 0, yf: 0.52 },
  eyes: { z: 4.3, xf: 0, yf: 0.88 },
  hands: { z: 2.3, xf: 0, yf: 0.04 },
  feet: { z: 2.7, xf: 0, yf: -0.60 },
};

export function createComparator(mountEl, {
  defaultMode = 'blink',
  compact = false,
  onSelectWinner = null,
} = {}) {
  if (!mountEl) return null;

  const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const st = {
    itemA: null, // { src, label, sub, sfwHtml, id }
    itemB: null, // { src, label, sub, sfwHtml, id }
    mode: defaultMode, // 'blink' | 'flash' | 'wipe' | 'contour' | 'diff' | 'split'
    showingA: false,   // false => showing active/after B; true => peeking baseline/before A
    spaceHeld: false,
    wipePct: 50,
    zoom: 1.0,
    panX: 0,
    panY: 0,
    activeCrop: 'full',
    nudgeX: 0,
    nudgeY: 0,
    nudgeScale: 1.0,
    showAlignPopover: false,
    diffPctText: '',
    flashTimer: null,
    imgCache: new Map(),
  };

  mountEl.innerHTML = `
    <div class="p1-comparator" tabindex="0" aria-label="Registered Visual Comparator">
      <div class="p1-toolbar">
        <div class="p1-toolbar-group">
          <div class="seg-group p1-mode-seg" role="tablist" aria-label="Comparison mode">
            <button type="button" data-p1-mode="blink" data-tip="Zero-saccade A/B flip (hold Space to peek baseline)" data-kbd="B">Blink</button>
            <button type="button" data-p1-mode="flash" data-tip="Rhythmic A/B auto-flash to spot subtle proportion shifts" data-kbd="F">Flash</button>
            <button type="button" data-p1-mode="wipe" data-tip="Interactive curtain split wipe" data-kbd="W">Wipe</button>
            <button type="button" data-p1-mode="contour" data-tip="Superimpose Baseline A silhouette edges over B" data-kbd="C">Contour</button>
            <button type="button" data-p1-mode="diff" data-tip="Perceptual pixel-difference heatmap" data-kbd="D">Diff</button>
            <button type="button" data-p1-mode="split" data-tip="Synchronized 1:1 dual-viewport zoom & pan" data-kbd="S">${compact ? '1:1' : '1:1 Split'}</button>
          </div>
        </div>
        <div class="p1-toolbar-group">
          <div class="seg-group p1-crop-seg" aria-label="Body framing presets">
            <button type="button" data-p1-crop="full" class="active" data-tip="Fit full figure">Full</button>
            <button type="button" data-p1-crop="face" data-tip="Zoom to head & face">Face</button>
            ${compact ? '' : '<button type="button" data-p1-crop="eyes" data-tip="Zoom to eyes & brows">Eyes</button>'}
            <button type="button" data-p1-crop="hands" data-tip="Zoom to hands">Hands</button>
            <button type="button" data-p1-crop="feet" data-tip="Zoom to feet & floor">Feet</button>
          </div>
          <button type="button" class="btn btn-sm mono" data-p1-reset data-tip="Reset zoom and pan" data-kbd="0">1.0×</button>
          <button type="button" class="btn btn-sm" data-p1-align-toggle data-tip="Fine-tune subject registration alignment (X/Y/Scale)">Align</button>
        </div>
      </div>

      <div class="p1-align-bar" hidden style="display:flex;align-items:center;gap:10px;padding:5px 10px;background:var(--surface-2);font-size:var(--fs-xs);flex-wrap:wrap;">
        <span class="section-kicker">Register B→A</span>
        <label style="display:inline-flex;align-items:center;gap:4px;">X <input type="range" data-p1-nx min="-40" max="40" value="0" style="width:70px;"></label>
        <label style="display:inline-flex;align-items:center;gap:4px;">Y <input type="range" data-p1-ny min="-40" max="40" value="0" style="width:70px;"></label>
        <label style="display:inline-flex;align-items:center;gap:4px;">Scale <input type="range" data-p1-ns min="90" max="110" value="100" style="width:70px;"></label>
        <button type="button" class="link-btn" data-p1-align-zero>Reset Align</button>
      </div>

      <div class="p1-stage" data-p1-stage>
        <div class="p1-hud-pill" data-p1-hud>—</div>
        <div class="p1-canvas-stack" data-p1-stack>
          <img class="p1-layer-a" data-p1-img-a alt="Baseline A" draggable="false" hidden>
          <img class="p1-layer-b" data-p1-img-b alt="Active B" draggable="false" hidden>
          <canvas class="p1-overlay-canvas" data-p1-canvas hidden></canvas>
          <div data-p1-sfw-mount></div>
        </div>
        <div class="p1-split-grid" data-p1-split hidden>
          <div class="p1-split-cell">
            <div style="position:relative;display:inline-flex;align-items:center;justify-content:center;max-width:100%;max-height:100%;" data-p1-split-wrap-a>
              <img data-p1-split-a alt="Baseline A" draggable="false">
              <div data-p1-split-sfw-a></div>
            </div>
            <span class="p1-hud-pill" data-p1-split-tag-a>A</span>
          </div>
          <div class="p1-split-cell">
            <div style="position:relative;display:inline-flex;align-items:center;justify-content:center;max-width:100%;max-height:100%;" data-p1-split-wrap-b>
              <img data-p1-split-b alt="Active B" draggable="false">
              <div data-p1-split-sfw-b></div>
            </div>
            <span class="p1-hud-pill is-b" data-p1-split-tag-b>B</span>
          </div>
        </div>
        <div class="p1-wipe-handle" data-p1-wipe hidden role="slider" aria-label="Comparison curtain split" aria-valuemin="2" aria-valuemax="98" aria-valuenow="50" tabindex="0">
          <div class="p1-wipe-knob">⇔</div>
        </div>
        <div class="empty-inline" data-p1-empty hidden>Select a render to inspect or compare.</div>
        <div class="p1-foot-hud">
          <span class="canvas-hud" data-p1-meta>Hold Space to peek baseline · Two-finger swipe to pan · Pinch to zoom</span>
          <div style="display:flex;gap:6px;" data-p1-winner-mount></div>
        </div>
      </div>
    </div>
  `;

  const root = mountEl.querySelector('.p1-comparator');
  const stageEl = root.querySelector('[data-p1-stage]');
  const stackEl = root.querySelector('[data-p1-stack]');
  const imgA = root.querySelector('[data-p1-img-a]');
  const imgB = root.querySelector('[data-p1-img-b]');
  const canvasEl = root.querySelector('[data-p1-canvas]');
  const splitEl = root.querySelector('[data-p1-split]');
  const splitImgA = root.querySelector('[data-p1-split-a]');
  const splitImgB = root.querySelector('[data-p1-split-b]');
  const splitWrapA = root.querySelector('[data-p1-split-wrap-a]');
  const splitWrapB = root.querySelector('[data-p1-split-wrap-b]');
  const splitSfwA = root.querySelector('[data-p1-split-sfw-a]');
  const splitSfwB = root.querySelector('[data-p1-split-sfw-b]');
  const splitTagA = root.querySelector('[data-p1-split-tag-a]');
  const splitTagB = root.querySelector('[data-p1-split-tag-b]');
  const wipeEl = root.querySelector('[data-p1-wipe]');
  const hudEl = root.querySelector('[data-p1-hud]');
  const metaEl = root.querySelector('[data-p1-meta]');
  const emptyEl = root.querySelector('[data-p1-empty]');
  const sfwMount = root.querySelector('[data-p1-sfw-mount]');
  const resetBtn = root.querySelector('[data-p1-reset]');
  const alignBar = root.querySelector('.p1-align-bar');
  const winnerMount = root.querySelector('[data-p1-winner-mount]');

  function stopFlash() {
    if (st.flashTimer) {
      clearInterval(st.flashTimer);
      st.flashTimer = null;
    }
  }

  function startFlashIfNeeded() {
    stopFlash();
    const hasPair = Boolean(st.itemA?.src && st.itemB?.src && st.itemA.src !== st.itemB.src);
    if (st.mode === 'flash' && hasPair && !prefersReducedMotion) {
      st.flashTimer = setInterval(() => {
        st.showingA = !st.showingA;
        renderVisualState();
      }, 680);
    }
  }

  function loadCachedImage(src) {
    if (!src) return Promise.resolve(null);
    if (st.imgCache.has(src)) return st.imgCache.get(src);
    const p = new Promise((resolve) => {
      const im = new Image();
      im.crossOrigin = 'anonymous';
      im.onload = () => resolve(im);
      im.onerror = () => resolve(null);
      im.src = src;
    });
    st.imgCache.set(src, p);
    return p;
  }

  async function renderCanvasOverlay() {
    if (!['contour', 'diff'].includes(st.mode)) {
      canvasEl.hidden = true;
      return;
    }
    const [imA, imB] = await Promise.all([
      loadCachedImage(st.itemA?.src),
      loadCachedImage(st.itemB?.src),
    ]);
    if (!imA || !imB) {
      canvasEl.hidden = true;
      return;
    }
    const w = 360;
    const h = Math.max(240, Math.round((imB.naturalHeight / Math.max(1, imB.naturalWidth)) * w));
    canvasEl.width = w;
    canvasEl.height = h;
    const ctx = canvasEl.getContext('2d', { willReadFrequently: true });

    const offA = document.createElement('canvas');
    offA.width = w;
    offA.height = h;
    const ctxA = offA.getContext('2d', { willReadFrequently: true });
    ctxA.drawImage(imA, 0, 0, w, h);

    const offB = document.createElement('canvas');
    offB.width = w;
    offB.height = h;
    const ctxB = offB.getContext('2d', { willReadFrequently: true });
    ctxB.save();
    ctxB.translate(w / 2 + st.nudgeX, h / 2 + st.nudgeY);
    ctxB.scale(st.nudgeScale, st.nudgeScale);
    ctxB.drawImage(imB, -w / 2, -h / 2, w, h);
    ctxB.restore();

    const dA = ctxA.getImageData(0, 0, w, h).data;
    const dB = ctxB.getImageData(0, 0, w, h).data;
    const out = ctx.createImageData(w, h);
    const od = out.data;

    if (st.mode === 'contour') {
      // Draw Candidate B underneath, then superimpose crisp Sobel edges of Baseline A in high-visibility amber-cyan
      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
          const i = (y * w + x) * 4;
          const lum = (px, py) => {
            const idx = (py * w + px) * 4;
            return 0.299 * dA[idx] + 0.587 * dA[idx + 1] + 0.114 * dA[idx + 2];
          };
          const gx = -lum(x - 1, y - 1) + lum(x + 1, y - 1)
            - 2 * lum(x - 1, y) + 2 * lum(x + 1, y)
            - lum(x - 1, y + 1) + lum(x + 1, y + 1);
          const gy = -lum(x - 1, y - 1) - 2 * lum(x, y - 1) - lum(x + 1, y - 1)
            + lum(x - 1, y + 1) + 2 * lum(x, y + 1) + lum(x + 1, y + 1);
          const mag = Math.hypot(gx, gy);
          if (mag > 68) {
            od[i] = 245;
            od[i + 1] = 138;
            od[i + 2] = 42;
            od[i + 3] = Math.min(245, Math.round(mag * 1.4));
          } else {
            od[i + 3] = 0;
          }
        }
      }
      st.diffPctText = 'A contour over B';
    } else {
      // Perceptual pixel-difference heatmap
      let changed = 0;
      for (let i = 0; i < dA.length; i += 4) {
        const delta = (Math.abs(dA[i] - dB[i]) + Math.abs(dA[i + 1] - dB[i + 1]) + Math.abs(dA[i + 2] - dB[i + 2])) / 3;
        if (delta > 16) changed++;
        const norm = Math.min(1, delta / 110);
        // Dim greyscale base + vivid heat hotspot where pixels changed
        const base = Math.round((dB[i] + dB[i + 1] + dB[i + 2]) / 9);
        od[i] = Math.round(base + norm * 235);
        od[i + 1] = Math.round(base + Math.max(0, norm - 0.35) * 140);
        od[i + 2] = Math.round(base + (1 - norm) * 28);
        od[i + 3] = 242;
      }
      const pct = ((changed / (w * h)) * 100).toFixed(1);
      st.diffPctText = `${pct}% pixels changed`;
    }
    ctx.putImageData(out, 0, 0);
    canvasEl.hidden = false;
    updateHudText();
  }

  function applyTransform() {
    const t = `translate(${st.panX}px, ${st.panY}px) scale(${st.zoom})`;
    stackEl.style.transform = t;
    const bNudge = `translate(${st.nudgeX}px, ${st.nudgeY}px) scale(${st.nudgeScale})`;
    imgB.style.transform = bNudge;
    if (splitWrapA) splitWrapA.style.transform = t;
    if (splitWrapB) splitWrapB.style.transform = `${t} ${bNudge}`;
    if (resetBtn) resetBtn.textContent = `${st.zoom.toFixed(1)}×`;
  }

  function updateHudText() {
    const hasA = Boolean(st.itemA?.src);
    const hasB = Boolean(st.itemB?.src);
    const hasDistinctPair = hasA && hasB && st.itemA.src !== st.itemB.src;

    if (!hasA && !hasB) {
      hudEl.hidden = true;
      return;
    }
    hudEl.hidden = false;

    if (!hasDistinctPair) {
      const only = st.itemB || st.itemA;
      hudEl.className = 'p1-hud-pill is-b';
      hudEl.textContent = only?.label || 'Active Take';
      metaEl.textContent = only?.sub || 'Two-finger swipe or drag to pan · Pinch (or ⌘/⌥ + scroll) to zoom · Double-click 2.5×';
      return;
    }

    const showBase = st.spaceHeld ? true : st.showingA;
    if (st.mode === 'blink' || st.mode === 'flash') {
      const cur = showBase ? st.itemA : st.itemB;
      hudEl.className = `p1-hud-pill ${showBase ? '' : 'is-b'}`;
      hudEl.textContent = `${showBase ? 'A · Baseline' : 'B · Active'}: ${cur.label || ''}`;
      metaEl.textContent = (st.mode === 'flash' && prefersReducedMotion)
        ? 'Auto-flash paused (OS Reduced Motion) · Press B or hold Space to flip manually'
        : `${cur.sub || ''} · Hold Space or press B to blink · F to auto-flash`;
    } else if (st.mode === 'wipe') {
      hudEl.className = 'p1-hud-pill is-b';
      hudEl.textContent = `A: ${st.itemA.label} ⇔ B: ${st.itemB.label} (${Math.round(st.wipePct)}%)`;
      metaEl.textContent = 'Drag curtain handle or press ← / → to wipe across registered subjects';
    } else if (st.mode === 'contour') {
      hudEl.className = 'p1-hud-pill is-b';
      hudEl.textContent = `Contour: ${st.itemA.label} edges over ${st.itemB.label}`;
      metaEl.textContent = `${st.diffPctText || 'Computing edges…'} · Orange lines mark Baseline A silhouette`;
    } else if (st.mode === 'diff') {
      hudEl.className = 'p1-hud-pill is-b';
      hudEl.textContent = `Diff Heatmap · ${st.diffPctText || 'Computing…'}`;
      metaEl.textContent = `Bright regions changed between ${st.itemA.label} and ${st.itemB.label}`;
    } else if (st.mode === 'split') {
      hudEl.hidden = true;
      splitTagA.textContent = `A · ${st.itemA.label}`;
      splitTagB.textContent = `B · ${st.itemB.label}`;
      metaEl.textContent = 'Synchronized 1:1 zoom & pan across both panes';
    }
  }

  function renderVisualState() {
    const hasA = Boolean(st.itemA?.src);
    const hasB = Boolean(st.itemB?.src);
    const hasDistinctPair = hasA && hasB && st.itemA.src !== st.itemB.src;

    for (const b of root.querySelectorAll('[data-p1-mode]')) {
      b.classList.toggle('active', b.dataset.p1Mode === st.mode);
      b.disabled = !hasDistinctPair && b.dataset.p1Mode !== 'blink';
    }
    for (const b of root.querySelectorAll('[data-p1-crop]')) {
      b.classList.toggle('active', b.dataset.p1Crop === st.activeCrop);
    }

    if (!hasA && !hasB) {
      emptyEl.hidden = false;
      stackEl.hidden = true;
      splitEl.hidden = true;
      wipeEl.hidden = true;
      updateHudText();
      return;
    }
    emptyEl.hidden = true;

    if (!hasDistinctPair) {
      const only = st.itemB || st.itemA;
      stackEl.hidden = false;
      splitEl.hidden = true;
      wipeEl.hidden = true;
      canvasEl.hidden = true;
      imgA.hidden = true;
      imgB.src = only.src;
      imgB.style.clipPath = 'none';
      imgB.hidden = false;
      sfwMount.innerHTML = only.sfwHtml || '';
      applyTransform();
      updateHudText();
      return;
    }

    if (st.mode === 'split') {
      stackEl.hidden = true;
      wipeEl.hidden = true;
      splitEl.hidden = false;
      splitImgA.src = st.itemA.src;
      splitImgB.src = st.itemB.src;
      if (splitSfwA) splitSfwA.innerHTML = st.itemA.sfwHtml || '';
      if (splitSfwB) splitSfwB.innerHTML = st.itemB.sfwHtml || '';
      applyTransform();
      updateHudText();
      return;
    }

    splitEl.hidden = true;
    stackEl.hidden = false;
    imgA.src = st.itemA.src;
    imgB.src = st.itemB.src;

    const showBase = st.spaceHeld ? true : st.showingA;
    if (st.mode === 'blink' || st.mode === 'flash') {
      wipeEl.hidden = true;
      canvasEl.hidden = true;
      imgB.style.clipPath = 'none';
      imgA.hidden = !showBase;
      imgB.hidden = showBase;
      sfwMount.innerHTML = (showBase ? st.itemA.sfwHtml : st.itemB.sfwHtml) || '';
    } else if (st.mode === 'wipe') {
      wipeEl.hidden = false;
      canvasEl.hidden = true;
      imgA.hidden = false;
      imgB.hidden = false;
      imgB.style.clipPath = `inset(0 0 0 ${st.wipePct}%)`;
      wipeEl.style.left = `${st.wipePct}%`;
      wipeEl.setAttribute('aria-valuenow', String(Math.round(st.wipePct)));
      sfwMount.innerHTML = st.itemB.sfwHtml || st.itemA.sfwHtml || '';
    } else if (st.mode === 'contour') {
      wipeEl.hidden = true;
      imgA.hidden = true;
      imgB.hidden = false;
      imgB.style.clipPath = 'none';
      sfwMount.innerHTML = st.itemB.sfwHtml || '';
      renderCanvasOverlay();
    } else if (st.mode === 'diff') {
      wipeEl.hidden = true;
      imgA.hidden = true;
      imgB.hidden = true;
      sfwMount.innerHTML = '';
      renderCanvasOverlay();
    }

    applyTransform();
    updateHudText();
  }

  function setMode(nextMode) {
    st.mode = nextMode;
    st.showingA = false;
    startFlashIfNeeded();
    renderVisualState();
  }

  function setCrop(crop) {
    const p = CROP_PRESETS[crop] || CROP_PRESETS.full;
    const h = Math.max(220, stageEl.clientHeight || 360);
    const w = Math.max(220, stageEl.clientWidth || 360);
    st.activeCrop = crop;
    st.zoom = p.z;
    st.panX = Math.round(w * p.xf);
    st.panY = Math.round(h * p.yf);
    renderVisualState();
  }

  function setPair(itemA, itemB) {
    st.itemA = itemA || null;
    st.itemB = itemB || itemA || null;
    st.showingA = false;
    if (winnerMount) {
      if (typeof onSelectWinner === 'function' && itemA && itemB && itemA.id && itemB.id && itemA.id !== itemB.id) {
        winnerMount.innerHTML = `
          <button type="button" class="btn btn-sm" data-pick-win="a">Pick A (${escapeHtml(itemA.label || 'A')})</button>
          <button type="button" class="btn btn-sm btn-primary" data-pick-win="b">Pick B (${escapeHtml(itemB.label || 'B')})</button>
        `;
        winnerMount.querySelector('[data-pick-win="a"]')?.addEventListener('click', () => onSelectWinner(itemA));
        winnerMount.querySelector('[data-pick-win="b"]')?.addEventListener('click', () => onSelectWinner(itemB));
      } else {
        winnerMount.innerHTML = '';
      }
    }
    startFlashIfNeeded();
    renderVisualState();
  }

  // Toolbar events
  root.addEventListener('click', (e) => {
    const mBtn = e.target.closest('[data-p1-mode]');
    if (mBtn && !mBtn.disabled) {
      setMode(mBtn.dataset.p1Mode);
      return;
    }
    const cBtn = e.target.closest('[data-p1-crop]');
    if (cBtn) {
      setCrop(cBtn.dataset.p1Crop);
      return;
    }
    if (e.target.closest('[data-p1-reset]')) {
      setCrop('full');
      return;
    }
    if (e.target.closest('[data-p1-align-toggle]')) {
      st.showAlignPopover = !st.showAlignPopover;
      alignBar.hidden = !st.showAlignPopover;
      return;
    }
    if (e.target.closest('[data-p1-align-zero]')) {
      st.nudgeX = 0;
      st.nudgeY = 0;
      st.nudgeScale = 1.0;
      root.querySelector('[data-p1-nx]').value = '0';
      root.querySelector('[data-p1-ny]').value = '0';
      root.querySelector('[data-p1-ns]').value = '100';
      renderVisualState();
    }
  });

  for (const [sel, prop, xform] of [
    ['[data-p1-nx]', 'nudgeX', (v) => Number(v)],
    ['[data-p1-ny]', 'nudgeY', (v) => Number(v)],
    ['[data-p1-ns]', 'nudgeScale', (v) => Number(v) / 100],
  ]) {
    root.querySelector(sel)?.addEventListener('input', (e) => {
      st[prop] = xform(e.target.value);
      renderVisualState();
    });
  }

  function syncCropButtons() {
    for (const b of root.querySelectorAll('[data-p1-crop]')) {
      b.classList.toggle('active', Boolean(st.activeCrop) && b.dataset.p1Crop === st.activeCrop);
    }
  }

  function zoomAt(targetZoom, clientX, clientY) {
    const rect = stageEl.getBoundingClientRect();
    const cx = clientX - (rect.left + rect.width / 2);
    const cy = clientY - (rect.top + rect.height / 2);
    const prevZ = st.zoom;
    const nextZ = Math.min(8, Math.max(1, targetZoom));
    if (nextZ <= 1.01) {
      st.zoom = 1;
      st.panX = 0;
      st.panY = 0;
      st.activeCrop = 'full';
    } else {
      const ratio = nextZ / prevZ;
      st.panX = cx - ratio * (cx - st.panX);
      st.panY = cy - ratio * (cy - st.panY);
      st.zoom = nextZ;
      st.activeCrop = null;
    }
    syncCropButtons();
    applyTransform();
  }

  // Mac trackpad gestures (two-finger pan + pinch-to-zoom) & physical mouse wheel support
  stageEl.addEventListener('wheel', (e) => {
    const isPinchOrModZoom = e.ctrlKey || e.metaKey || e.altKey;
    const isLineOrPageMouseWheel = e.deltaMode !== 0;
    if (isPinchOrModZoom) {
      e.preventDefault();
      const clampedDy = Math.max(-60, Math.min(60, e.deltaY));
      zoomAt(st.zoom * Math.exp(-clampedDy * 0.012), e.clientX, e.clientY);
      return;
    }
    if (isLineOrPageMouseWheel) {
      e.preventDefault();
      zoomAt(st.zoom * (e.deltaY < 0 ? 1.14 : 1 / 1.14), e.clientX, e.clientY);
      return;
    }
    // Pixel-mode two-finger trackpad scroll: pan naturally in X & Y when zoomed in
    e.preventDefault();
    if (st.zoom > 1.01) {
      st.panX -= e.deltaX;
      st.panY -= e.deltaY;
      st.activeCrop = null;
      syncCropButtons();
      applyTransform();
    }
  }, { passive: false });

  // Safari native trackpad pinch gestures
  let gestureLastScale = 1.0;
  stageEl.addEventListener('gesturestart', (e) => {
    e.preventDefault();
    gestureLastScale = e.scale || 1.0;
  }, { passive: false });
  stageEl.addEventListener('gesturechange', (e) => {
    e.preventDefault();
    const s = e.scale || 1.0;
    const factor = Math.max(0.72, Math.min(1.38, s / Math.max(0.01, gestureLastScale)));
    gestureLastScale = s;
    zoomAt(st.zoom * factor, e.clientX, e.clientY);
  }, { passive: false });
  stageEl.addEventListener('gestureend', (e) => {
    e.preventDefault();
  }, { passive: false });

  let panning = false;
  let startX = 0;
  let startY = 0;
  let origPanX = 0;
  let origPanY = 0;

  stageEl.addEventListener('pointerdown', (e) => {
    if (e.target.closest('[data-p1-wipe], button')) return;
    root.focus({ preventScroll: true });
    if (st.zoom <= 1.01 && st.mode === 'blink' && st.itemA?.src && st.itemB?.src && st.itemA.src !== st.itemB.src) {
      st.spaceHeld = true;
      renderVisualState();
      return;
    }
    if (st.zoom <= 1.01) return;
    panning = true;
    startX = e.clientX;
    startY = e.clientY;
    origPanX = st.panX;
    origPanY = st.panY;
    stageEl.setPointerCapture(e.pointerId);
  });
  stageEl.addEventListener('pointermove', (e) => {
    if (!panning) return;
    st.panX = origPanX + (e.clientX - startX);
    st.panY = origPanY + (e.clientY - startY);
    if (st.activeCrop) {
      st.activeCrop = null;
      syncCropButtons();
    }
    applyTransform();
  });
  const endStagePointer = () => {
    panning = false;
    if (st.spaceHeld) {
      st.spaceHeld = false;
      renderVisualState();
    }
  };
  stageEl.addEventListener('pointerup', endStagePointer);
  stageEl.addEventListener('pointercancel', endStagePointer);
  stageEl.addEventListener('dblclick', (e) => {
    if (e.target.closest('button')) return;
    if (st.zoom > 1.15) setCrop('full');
    else zoomAt(2.5, e.clientX, e.clientY);
  });

  // Curtain wipe drag
  let wiping = false;
  wipeEl.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    wiping = true;
    wipeEl.setPointerCapture(e.pointerId);
  });
  wipeEl.addEventListener('pointermove', (e) => {
    if (!wiping) return;
    const rect = stageEl.getBoundingClientRect();
    st.wipePct = Math.max(2, Math.min(98, ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100));
    renderVisualState();
  });
  wipeEl.addEventListener('pointerup', () => { wiping = false; });

  // Consistent keyboard shortcuts when comparator is focused or hovered
  root.addEventListener('keydown', (e) => {
    const tag = e.target?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    const k = e.key.toLowerCase();
    if (e.code === 'Space') {
      e.preventDefault();
      e.stopPropagation();
      if (!st.spaceHeld) {
        st.spaceHeld = true;
        renderVisualState();
      }
    } else if (k === 'b') {
      e.preventDefault();
      e.stopPropagation();
      if (st.mode !== 'blink') setMode('blink');
      else {
        st.showingA = !st.showingA;
        renderVisualState();
      }
    } else if (k === 'f') {
      e.preventDefault();
      e.stopPropagation();
      setMode(st.mode === 'flash' ? 'blink' : 'flash');
    } else if (k === 'w') {
      e.preventDefault();
      e.stopPropagation();
      setMode('wipe');
    } else if (k === 'c') {
      e.preventDefault();
      e.stopPropagation();
      setMode('contour');
    } else if (k === 'd') {
      e.preventDefault();
      e.stopPropagation();
      setMode('diff');
    } else if (k === 's') {
      e.preventDefault();
      e.stopPropagation();
      setMode('split');
    } else if (k === '0') {
      e.preventDefault();
      e.stopPropagation();
      setCrop('full');
    } else if (st.mode === 'wipe' && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      e.preventDefault();
      e.stopPropagation();
      st.wipePct = Math.max(2, Math.min(98, st.wipePct + (e.key === 'ArrowRight' ? 4 : -4)));
      renderVisualState();
    }
  });
  root.addEventListener('keyup', (e) => {
    if (e.code === 'Space' && st.spaceHeld) {
      st.spaceHeld = false;
      renderVisualState();
    }
  });

  renderVisualState();
  return {
    setPair,
    setMode,
    setCrop,
    destroy: stopFlash,
    getElement: () => root,
  };
}
