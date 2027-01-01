# Generating a street

From world-builder/craft, use a private job directory. Each build replaces the
street manifest and archive there. Only --preview refreshes street.png.

```sh
export THRUM_OFFLINE=1
py=.venv/bin/python
$py thrum.py asset street examples/assets/street.json workspace/market --plan
$py thrum.py asset street examples/assets/street.json workspace/market --preview
cp workspace/market/street.zip workspace/market-mixed.zip
$py thrum.py asset street examples/assets/street.json workspace/market --sealed
```

Copy [the example](../examples/assets/street.json) and edit designs and row.
Each design needs an ID, style and short uppercase sign. The seed and ID
choose finishes independently of row order. Repeat an ID to reuse its GLB.
Change the ID for another variation. Override width, depth and paint per design.

- timber and arcade use [waterside](waterside.md) store plans. Arcade also accepts
  plaster, tile, shade and balcony. Append /shell to an address to close it.
- gallery, customs and tower use sealed frontage plans with plaster and roof.
  The tower accepts time in HH:MM.
- gap_m adds clearance beyond the eaves. Lots sit on a flat pad facing +Z.
  The front wall is at Z=0. Allow space for projecting trim and door swings.

Unzip street.zip and read street.json. For each lot load model relative to kit
at the given XYZ position. Add this translation to local door hinges and
closed positions. Enterable lots include level geometry and scene.json with
local gameplay information. Use the shell instead of the building and doors
for distant views. The host game controls switching, collision and interaction.
A sealed lot supplies a footprint for blocking. No engine-specific loader is included.

Totals count visible mesh primitives and triangles per instance, and distinct
visible GLB bytes once per path. Archive size also reflects compression and
companion files. --sealed omits interior assets from the archive. The initial
shop build still generates and checks both versions. Subsequent runs verify
cached files. Use a fresh directory after generator changes. Inspect the
editable masters and access.json under designs/*/job before release.
These are private drafts without publication receipts.
