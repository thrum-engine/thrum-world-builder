---
name: thrum-sculpt-build
description: Builds, tunes, and debugs static 3D character sculpts from calibrated multi-view references. Use when reconstructing a head or full-body mesh, adding views to a locked sculpt, or diagnosing surface scars, folds, softness, or multi-view conflicts. Not for motion or rigging sweeps (thrum-motion-inspection), hair grooms (thrum-hair-review), or expression capture review (thrum-face-review).
---

# Thrum sculpt build

Build a clean, watertight bare-clay sculpt that honors the calibrated reference views before moving on to materials or rigging.

## What done looks like

A sculpt stage is ready only when you have run an **autonomous grind-to-zero loop** until `audit_cli.py` is clean on every audited view, inspected the generated 16×/15× microscope plates (`audit_top_blobs_16x.png`, `audit_thin_appendages_15x.png`, `audit_regions_zoom.png`, `audit_hotspots.png`) and the live `/sculpt.html` view at `14×+` zoom, and confirmed previously locked views show zero regression.

```sh
THRUM_OFFLINE=1 .venv/bin/python -P -m thrum_pipeline.verify.sculpt_fidelity.audit_cli \
  --mesh PATH/TO/sculpt.glb \
  --base-mesh PATH/TO/00_base_l0.glb \
  --trace-dir PATH/TO/substeps \
  --cameras PATH/TO/solved_cameras.json \
  --views-dir PATH/TO/views \
  --maps-dir PATH/TO/maps \
  --views front \
  --gate-profile grind \
  --out-dir PATH/TO/audit_out
```

Use `--scope generic` for non-humanoid assets (creatures, props, buildings), and add `--locked-mesh PREV.glb --locked-views front` whenever adding a new view on top of locked views.

### Autonomous grind-to-zero discipline

1. **Always bisect substeps before editing solver code:** Inspect `audit_top_blobs_16x.png` and `audit_substep_trace.png` (`00_base → 01_inplane → 02_prealign → 03_poisson → 04_sculpt`) to pinpoint *which exact substep* introduced a defect before changing parameters. Never patch downstream symptoms of an upstream shrinkage or misalignment.
2. **Use the generic backbone & fast checkpoints:** Route new characters, creatures, props, and buildings through `thrum_pipeline.sculpt.universal_sculpt.sculpt_single_view_universal(...)` rather than duplicating solver stages, and pass `--resume-from 01_inplane_l0` / `02_prealign_l1` during inner tuning loops to skip unchanged upstream steps.
3. **Do not hand off a view while real local blobs remain:** Never ask the user to approve or advance a view while `audit_top_blobs_16x.png` shows a real (`>3–4 mm` wide) interior red error cluster or clay bump, or while `audit_thin_appendages_15x.png` shows dipped tips, web creases, or back-side dents. Keep grinding autonomously until only unavoidable 1–2 px grazing seam hairlines remain, or report the exact failing blob, substep trace, and blocker.

## Prior art worth reading before inventing

This repository already solved several hard reconstruction problems. Check the matching study before designing a new workaround:

- [Sculpt architecture](../../craft/docs/sculpt-architecture.md) — shared backbone, people specialist fork, and exit gates.
- [Dec 18–20 connected surface solver](../../craft/proof/80-surface/HANDOFF.md) and [recipe](../../craft/proof/80-surface/recipe.json) — `pipeline/depth/shell/` (`solid.remesh`, `occluding.fit`, `screen.fit`, `strain_fit.recover`, `anchors.bind`, `safety.safe`). See [Lev's ridge study](../../craft/proof/80-surface/holdout/ridge.md) for how depth-layer contour matching and sub-step patch tracing resolved false creases.
- Full-body local defect studies in `proof/83-body/`: under-chin depth jumps ([CHIN.md](../../craft/proof/83-body/CHIN.md)), arm-over-torso overlap ([ARM-OVERLAP.md](../../craft/proof/83-body/ARM-OVERLAP.md)), and hand/finger contours ([HAND-OUTLINE.md](../../craft/proof/83-body/HAND-OUTLINE.md)).
- [Full-body multires and fairing](../../craft/proof/98-sculpt/README.md) — progressive Catmull-Clark displacement, Blender `Multires` transfer, and fairing controls.

## Non-obvious facts and ruled-out approaches

- **Head-to-body scale conversion:** Parameters in `proof/80-surface/recipe.json` were tuned for heads (`span ≈ 0.24 m`). On a full body (`span ≈ 0.85 m`), scale physical thresholds down by ~3.5× (for example, `occluding.fit(..., jump=0.014)` and `layers={"radius": 0.014, "spread": 0.028}` for ~1.2 cm overhang jumps) and keep face and hand mesh spacing at or below `1.0–1.35 mm`. Uniform `~3 mm` body meshes cannot resolve eyelids, lips, or fingers.
- **Self-contacts in starting bases:** Parametric rigs such as GNM often contain pre-existing self-contacting triangles (inner mouth bag, armpits, elbows) that cause `safety.safe()` to raise immediately. Clear them first (for example with `solid.remesh(..., clearance=1, genus=0)`).
- **Approaches already ruled out on forward-arm full bodies:** Unwelded multi-view `Sequence` sheets (stepped overlap seams and double-limb ghosts), two-layer `paired.close()` extrusion (thick slab forearms and hands), visual-hull carving (`hull.py`, carves phantom fins from forward arms), and `fit.refine` diagonal steps on coarse meshes (shreds fingers and adds facial noise).
- **Local environment quirks:** Run scripts under `scripts/` with `.venv/bin/python -P` so `scripts/profile.py` does not shadow Python's stdlib `profile`. Set `THRUM_OFFLINE=1` for offline replays and tests.
- **Input maps first:** Tile seams, pockets of backdrop between fingers and flat depth in the reference maps end up in the sculpt. Check the maps at full size before blaming the solver.
- **Viewer publication:** Keep the leading build promoted to `MAIN` in `web/public/sculpt-inspector/index.json` (not hidden under Experiments), and share direct deep links (`?character=...&subject=...&stage=...&view=...&mode=...`) when handing off a build for review.
