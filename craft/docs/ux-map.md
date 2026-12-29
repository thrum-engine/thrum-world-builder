# Thrum Character Creation Studio — UX Architecture & Surface Map

Updated for the **Neutral Optics Atelier** rebuild (`docs/ui/01-intent-and-tasks.md` .. `03-verification.md`).

## Global Calm Single-Row Shell (`48px`, Split-Pane Safe `960px–1440px+`)

- **Left Zone:** Studio Brand (`/characters`) · `← Characters` · Active Character Name · Disambiguated Version Switcher (`v1 · studio (10/10)` vs `v1 · cohort (10/10)`) · `+ Version`
- **Center Zone (`#stageNav`):**
  - `◈ Overview` (`/characters/:id/overview`)
  - `1 · Casting` (`/characters/:id/casting` and `?candidate=:candId`)
  - `2 · Looks` (`/characters/:id/looks`)
  - `3 · Turnaround` (`/characters/:id/turnaround?view=:viewId`)
  - `4 · Sculpt` (`/characters/:id/sculpt`)
- **Right Zone:** 3-State Appearance (`System · Light · Dark`) · `🛡 SFW` Privacy Filter (`Shift+P`) · Unified Engine & Cloud GPU Popover (`#modelPopover`) · Render Queue (`#queueTopPill`)

## Primary Surfaces

### Character Library (`/characters`)
- Searchable, stage-filterable (`All / Identity Locked / 10-View Ready / 3D Sculpt Baked`) portrait gallery.
- Disambiguates multiple versions sharing `"v1"` (`studio` vs `cohort` + roll/turnaround counts) and always lands existing characters predictably on **`◈ Overview`**.

### Overview — Character Hub (`/characters/:id/overview`)
- Hero Identity preview with interactive in-place Peel pills (`✓ Dressed`, `✓ Grey`, `✓ Bare`, `✓ Bald`), readiness checklist, inline `Copy Handoff Brief` (`✓ Copied Brief`), `Export 3D Package` (with 1-click jump to failing angle on reference audit gate), signed-off reference tiles, and 4 orthogonal stage cards (`1 · Casting`, `2 · Looks`, `3 · Turnaround`, `4 · 3D Sculpt`).

### 1. Casting & Side-by-Side Candidate Workbench (`/characters/:id/casting`)
- **Parallel Tweak-Thread Studio (`web/studio/threads.js`):** Pin 1–3 active seed/prompt branches above the raw roll grid, scrub `Step 1 → Step N` (`← / →`), inspect word-level inline prompt diffs alongside **`P1` Registered Visual Comparator**, and append seed/pose/quality-locked next steps (`⌘↵`).
- **Roll Grid:** Grouped or flat view with `Click`, `Shift+Click` contiguous range selection, `⌘/Ctrl+Click` toggle, `⌘/Ctrl+A`, `Esc`, and non-blocking `Undo` (`⌘Z`) deletion.
- **Side-by-Side Docked Candidate Workbench (`?candidate=:candId`):** Docks alongside the casting grid on desktop (`>= 1020px`) and mounts **`P1`** across `Dressed / Studio Grey / Bare / Bald Sculpt` peels and key angles (`0°`, `90°`, `−90°`, `180°`).
- **Transparent Prompt Recipe Dock (`P2`, `web/studio/prompt-recipe.js`):** Explicit `Trait Recipe` vs `Freeform Override` mode switch, reorderable/toggleable DNA blocks (`Identity`, `Complexion`, `Build`, `Face`, `Eyes`, `Nose & Lips`, `Marks`, `Hair`, `Wardrobe`), visible `🔒 Optics` & `🔒 Rig` invariants, live MiniMax H3 CGI-buzzword cleaner, resizable editor, full 10-digit seed input, and `Casting Studio Settings` slide-over drawer (`Variables`, `References`, `Pose & Prompt`).

### 2. Looks — Wardrobe & Hair Lab (`/characters/:id/looks`)
- `◧` seam-collapsible (`[` / `⌘B`) resizable Look Editor rail + Lookbook gallery + **`P1` Comparator** (`Active Look` vs. `Locked Hero Identity`).

### 3. Turnaround Review (`/characters/:id/turnaround`)
- `◧` seam-collapsible Wave & Rig Setup rail + **`P1` Registered Loupe** (`Photo / Normal / Depth / Guide` compared against `3D Pose Guide` or `Hero Front 0°`) + 10-point contact sheet with self-decoding **`Pose Match %`** / **`Pose % · Light ⚠`** badges and instant 4-part `role="tooltip"` disclosures.

### 4. Sculpt — Integrated 2D ↔ 3D Inspector (`/characters/:id/sculpt`)
- Same-origin embedded 3D Sculpt Inspector (`/sculpt.html?embed=1`) synced via `postMessage` to active character (`ciara`, `mara`), camera angle (including diagonals), Light/Dark theme, and SFW privacy filter—plus an honest readiness & export screen for characters without a baked 3D mesh yet.

## Global Drawers & Modals
- Accessible `role="dialog" aria-modal="true"` overlays with focus trapping, `Escape`-topmost dismissal, and focus restoration: `Casting Studio Settings`, `Cloud GPU & Image Models`, `Render Queue`, `Registered Comparison`, `Inspect Roll`, `New Character`, `New Version`, and `Confirm Action`.
