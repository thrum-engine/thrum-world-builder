---
name: thrum-visual-inspection
description: Visually inspect Thrum sculpts, reference maps, and Sculpt Inspector renders using zoomed regions and empirical hotspot sheets. Use before reporting a sculpt, reference map, or viewer build as ready, or when diagnosing a visual defect. Not for motion or rigging sweeps (thrum-motion-inspection) or hair grooms (thrum-hair-review).
---

# Thrum visual inspection

Full-frame overviews and global medians hide local failures: a body with a `3°` median normal error can still have a throat scar, an armpit fold, blobby fingers, or a crater on the back deltoid. Pair every overview with zoomed pixel checks driven by empirical diagnostics, and verify the live viewer matches offline renders.

## What done looks like

An inspection is complete when you have:

1. Run [audit_cli.py](../../craft/thrum_pipeline/verify/sculpt_fidelity/audit_cli.py) (with `--gate-profile grind` and `--trace-dir` when substeps exist; `--scope generic` for non-humanoid assets) on the exported GLB and read its JSON output alongside the generated high-zoom plates at high resolution:
   - **`audit_top_blobs_16x.png`** — asset-agnostic top-8 worst interior `>20°` error blobs and `|Mesh Clay − Ref Clay|` anomalies rendered at 16× (`Ref Clay | Mesh Clay | Ref Normal | Mesh Normal | Highlight Errors`).
   - **`audit_thin_appendages_15x.png`** — auto-detected thin extremities (fingers, claws, toes, horns) rendered Front AND Back at 15× with contour curvature (`p95_turn_deg`).
   - **`audit_regions_zoom.png`**, **`audit_hotspots.png`**, and (when tracing) **`audit_substep_trace.png`**.
2. Checked the same build live in `/sculpt.html` at **`14×+` zoom** on any previously problematic zone using a deep link pinned to the exact character, subject, stage, view, and mode (`mode=clay`, `mode=normal`, AND `mode=error&channel=normal`), confirming `0` console/WebGL errors and visual parity with offline plates.
3. Reported the main finding first, separating **verified observations** (seen directly in zoomed pixels or measured output, naming the region, angle, channel, and file path) from **suspected causes**, and stating clearly whether each defect is fixed or still open.

Passing global medians or `3×` Front-only overviews never waive a visible `14×` local defect. Always inspect `Ref Clay` vs `Mesh Clay` alongside `Highlight Errors` — smooth normals hide clay bumps, and clay alone hides gradual normal drift.

## What to look for (traps that fool a quick glance)

- **Map normals vs. triangle geometry:** Interpolated map normals can look smooth across an impossible fold. Check plain clay and flat-triangle abrupt turns, and rotate slightly off the registered camera so physical ridges separate from shading.
- **Input maps before the solver:** Inspect native reference `Normals`, `Depth`, and `Mask` at 1:1 before blaming geometry. Watch for tile seams across the torso or pelvis, privacy-cover borders imprinted as creases in normals, studio backdrop pockets webbed between fingers, and flat balloon depth maps.
- **Behind the first hit and off-axis views:** Two coinciding silhouettes can hide a duplicated limb or a flat back wall; side-profile arm overlap can carve craters into back deltoids and flanks. Always inspect unfamiliar obliques, profiles, and rear views—not just the fitting cameras.
- **Viewer parity:** Confirm `/sculpt.html` is serving the native-resolution stage mesh with per-stage vertex normals rather than a coarse proxy or stale base-stage normals, and that Reference and Sculpt panes stay 1:1 framed.
- **Contact sheets:** Label every column on every row so crops cannot be misread out of context.

For deeper multi-view merge diagnostics (field support, resampling controls, and depth-layer conflicts), see [proof/80-surface/thrum-merge-review/SKILL.md](../../craft/proof/80-surface/thrum-merge-review/SKILL.md).
