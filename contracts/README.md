# Contracts Index

Canonical schema and lock pins for `thrum-world-builder` (see [`../docs/CONTRACTS.md`](../docs/CONTRACTS.md) for narrative rules):

| File | Canonical Source | Scope |
| --- | --- | --- |
| [`interchange.json`](interchange.json) | [`craft/assets/contract/interchange.json`](../craft/assets/contract/interchange.json) | Units, Blender↔glTF transforms, parts, UVs, landmarks, verification thresholds, holdouts |
| [`gnm_schema.json`](gnm_schema.json) | [`craft/assets/contract/gnm_schema.json`](../craft/assets/contract/gnm_schema.json) | `GNM Body v4` topology, 89-joint deform skeleton, runtime rules |
| [`m0c_schema.json`](m0c_schema.json) | [`craft/assets/contract/m0c_schema.json`](../craft/assets/contract/m0c_schema.json) | Archived `M0-C` baseline schema (78 joints) |
| [`thrum-assets.lock.json`](thrum-assets.lock.json) | [`landscapes/assets.lock.json`](../landscapes/assets.lock.json) | Pinned SHA-256 checksums for MIT raw botanical/terrain sources in Git LFS |

> Note: The files under `craft/assets/contract/` and `landscapes/assets.lock.json` remain intact in place for existing tool paths; update both locations together when a schema changes.
