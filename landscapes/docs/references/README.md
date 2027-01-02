# Visual references

Asset craft and reviews use two distinct reference tiers (see [skills/build-asset-family/SKILL.md](../../../skills/build-asset-family/SKILL.md)):

1. **Real-world photographic references (ground truth for anatomy, silhouette, colour, and weathering):** Gathered per subject into temporary runs (`tmp/runs/` or `.orchestrate/evidence/`) during building and review so candidates are compared directly against reality, not just against earlier procedural assets. Do **not** commit third-party or web-fetched reference photos to this folder or feed them into texture builders unless they carry verified MIT/CC0 provenance recorded in `factory/environments/grove/sources/rights.json`.
2. **Committed internal gold sheets (ground truth for Thrum's technical bar):** Deterministic macro sheets committed here (referenced by `ORCHESTRATE.md` `References: docs/references`) that anchor cutout sharpness, collared wood joins, texel density, and 3D sculpted organ craft in our renderer.

| File | Species | What it anchors |
|---|---|---|
| `gold-salal.png` | Salal (*Gaultheria shallon*) | Dense, multi-stage photographic broadleaf foliage, sprawling low shrub skirt, natural interior shade/AO, and petiole joins |
| `gold-maple.png` | Vine maple (*Acer circinatum*) | Multi-order collared wood branching, continuous bark grain across forks, and layered broadleaf crown volume |
| `gold-flower.png` | Lupine (*Lupinus*) | Real 3D sculpted blossoms, curved overlapping petals, connected pedicels, and natural raceme rhythm (zero X-crossed billboards) |
| `gold-salmonberry.png` | Salmonberry (*Rubus spectabilis*) | Rebuilt procedural AAA bar: 4-stage photographic trifoliate leaves, gnarled peeling cane bark with lenticels, collared forks, 3D cupped 5-petal blossoms with connected stamens, and 3D aggregate drupelet berries on curved Bezier pedicels |
