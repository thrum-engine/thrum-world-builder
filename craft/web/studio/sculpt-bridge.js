/**
 * S6 — Integrated `4 · Sculpt` 2D <-> 3D Inspector Surface (WP-6)
 *
 * Folds the 3D Sculpt Inspector directly into `/characters/:id/sculpt` on the
 * same origin (`/sculpt.html?embed=1`), syncing:
 *   - Active Character (`ciara` -> `ciara`, `mara-*` -> `mara`, etc.)
 *   - Active Turnaround Camera Angle (`front`, `west`, `east`, `back`, ...)
 *   - Active Theme (`light` | `dark`, updated live via postMessage)
 *   - Active SFW Privacy Guard (`sfw=1|0`, updated live via postMessage)
 *
 * Never drops the user onto Mara's fixture silently when viewing a character
 * without a baked 3D sculpt: instead presents an honest readiness card with
 * 1-click "Export 10-View Sculpt Package" plus an explicit optional preview
 * switcher if they want to inspect an existing baked rig (`Ciara` or `Mara`).
 */

import { escapeHtml } from './ui-kit.js';

export function matchBakedSculptCharacter(project, sculptCharacters = []) {
  if (!project || !Array.isArray(sculptCharacters) || !sculptCharacters.length) return null;
  const candidates = [
    project.id,
    project.character_group,
    project.character_name,
    project.title,
  ]
    .filter(Boolean)
    .map((s) => String(s).toLowerCase().trim());

  for (const sc of sculptCharacters) {
    const sid = String(sc.id || '').toLowerCase();
    const sname = String(sc.name || '').toLowerCase();
    if (candidates.some((c) => c === sid || c === sname || c.startsWith(`${sid}-`) || c.startsWith(`cohort_${sid}`))) {
      return sc;
    }
  }
  return null;
}

export function createSculptStageController({
  mountEl,
  getProject,
  getSculptCharacters,
  getResolvedTheme,
  getSfwMode,
  getActiveView,
  onExportPackage,
  onJumpTurnaround,
}) {
  if (!mountEl) return null;

  let activeIframe = null;
  let loadedUrlKey = '';
  let previewOverrideSlug = null;

  function syncLiveStateToIframe() {
    if (!activeIframe?.contentWindow) return;
    activeIframe.contentWindow.postMessage({
      source: 'thrum-studio',
      theme: getResolvedTheme?.() || 'light',
      sfw: Boolean(getSfwMode?.()),
      view: getActiveView?.() || 'front',
    }, window.location.origin);
  }

  function render({ forceReload = false } = {}) {
    const proj = getProject?.();
    if (!proj) return;
    const sculptChars = getSculptCharacters?.() || [];
    const matched = matchBakedSculptCharacter(proj, sculptChars);
    const activeSculpt = previewOverrideSlug
      ? sculptChars.find((c) => c.id === previewOverrideSlug) || matched
      : matched;

    if (!activeSculpt) {
      activeIframe = null;
      loadedUrlKey = '';
      const turnCount = Object.keys(proj.turnaround_slots || {}).length;
      const charTitle = proj.character_name || proj.title || proj.id;
      const previewButtons = sculptChars.map((sc) => (
        `<button type="button" class="btn btn-sm" data-preview-sculpt="${escapeHtml(sc.id)}">Preview ${escapeHtml(sc.name)} 3D Rig</button>`
      )).join('');

      mountEl.innerHTML = `
        <div class="sculpt-empty-state">
          <span class="section-kicker">4 · 3D SCULPT INSPECTOR</span>
          <h2 style="margin:0;font-size:var(--fs-lg);">No 3D sculpt baked yet for ${escapeHtml(charTitle)}</h2>
          <p class="muted" style="margin:0;">
            ${turnCount >= 10
              ? `${escapeHtml(charTitle)} has all 10 turnaround views ready. Export the 3D sculpt package below to run the mesh-fitting pipeline.`
              : `${escapeHtml(charTitle)} currently has ${turnCount}/10 turnaround views rendered. Complete the 10-view turnaround first, then export the 3D sculpt package.`}
          </p>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:4px;">
            ${turnCount >= 10
              ? '<button type="button" class="btn btn-primary" data-sculpt-export>Export 10-View Sculpt Package</button>'
              : `<button type="button" class="btn btn-primary" data-sculpt-go-turn>Finish Turnaround (${turnCount}/10) →</button>`}
            ${turnCount > 0 && turnCount < 10 ? '<button type="button" class="btn" data-sculpt-export>Export Partial Package</button>' : ''}
          </div>
          ${sculptChars.length ? `
            <div style="border-top:1px solid var(--border);padding-top:10px;margin-top:4px;display:flex;flex-direction:column;gap:6px;">
              <span class="muted-xs">Or inspect an existing baked 3D character rig in this viewport:</span>
              <div style="display:flex;gap:6px;flex-wrap:wrap;">${previewButtons}</div>
            </div>
          ` : ''}
        </div>
      `;

      mountEl.querySelector('[data-sculpt-export]')?.addEventListener('click', () => onExportPackage?.());
      mountEl.querySelector('[data-sculpt-go-turn]')?.addEventListener('click', () => onJumpTurnaround?.());
      for (const b of mountEl.querySelectorAll('[data-preview-sculpt]')) {
        b.addEventListener('click', () => {
          previewOverrideSlug = b.dataset.previewSculpt;
          render({ forceReload: true });
        });
      }
      return;
    }

    const theme = getResolvedTheme?.() || 'light';
    const sfw = getSfwMode?.() ? '1' : '0';
    const view = getActiveView?.() || 'front';
    const key = `${proj.id}::${activeSculpt.id}`;

    if (!forceReload && activeIframe && loadedUrlKey === key) {
      syncLiveStateToIframe();
      return;
    }

    loadedUrlKey = key;
    const isPreviewingOther = !matched || activeSculpt.id !== matched.id;
    const charTitle = proj.character_name || proj.title || proj.id;
    const iframeUrl = `/sculpt.html?embed=1&character=${encodeURIComponent(activeSculpt.id)}&view=${encodeURIComponent(view)}&theme=${encodeURIComponent(theme)}&sfw=${sfw}`;

    mountEl.innerHTML = `
      ${isPreviewingOther ? `
        <div class="stage-subbar">
          <div class="subbar-left">
            <span class="mini-badge warn">Preview Mode</span>
            <span class="muted-xs">Showing baked <strong>${escapeHtml(activeSculpt.name)}</strong> 3D sculpt (${escapeHtml(charTitle)} has no baked mesh yet).</span>
          </div>
          <div class="subbar-right">
            <button type="button" class="btn btn-sm" data-exit-preview>Back to ${escapeHtml(charTitle)} Readiness</button>
          </div>
        </div>
      ` : ''}
      <iframe class="sculpt-embed-frame" src="${escapeHtml(iframeUrl)}" title="3D Sculpt Inspector for ${escapeHtml(activeSculpt.name)}"></iframe>
    `;

    activeIframe = mountEl.querySelector('iframe');
    activeIframe?.addEventListener('load', () => syncLiveStateToIframe());
    mountEl.querySelector('[data-exit-preview]')?.addEventListener('click', () => {
      previewOverrideSlug = null;
      render({ forceReload: true });
    });
  }

  function resetOverride() {
    previewOverrideSlug = null;
  }

  return {
    render,
    syncLiveStateToIframe,
    resetOverride,
  };
}
