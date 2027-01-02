# Thrum World Builder — Agent Guide

Tools that turn a conversation, brief or picture into landscapes, plants, buildings and characters for games.
[VISION.md](VISION.md) says what they are for. Read the guide for the part you work in:

- **Landscapes, plants, props and world layout** (Node 24): [`landscapes/AGENTS.md`](landscapes/AGENTS.md)
- **Characters and buildings** (Python 3.13, Blender, Three.js): [`craft/AGENTS.md`](craft/AGENTS.md)

[`docs/CONTRACTS.md`](docs/CONTRACTS.md) holds what the parts share, such as units, axes and the format of a kit.
[`docs/WORLD-BUILDING-ARCHITECTURE.md`](docs/WORLD-BUILDING-ARCHITECTURE.md) explains how it all fits together. Open
work is in [`docs/ROADMAP.md`](docs/ROADMAP.md). Keep it there and out of the guides and skills.

The skills are in [`skills/`](skills/), and each one's description says when to use it. `inspect-3d` is a copy of the
one in [`ryannel/skills`](https://github.com/ryannel/skills): change it there first.

## Limits

- **This repository is public.** Unclothed character pictures, clay, normals, depth and rolls never go into it, in any
  commit. Masters and accepted sheets belong in the private `thrum-characters`. A push stops at every picture or 3D file
  that isn't in [`public-pictures.json`](public-pictures.json). Approve one only if you know it shows no unclothed
  figure: `python3 tools/public_pictures.py approve <file> --shows "..."`. Run `python3 tools/public_pictures.py
  install` once per checkout, and never push with `--no-verify`.
- **Held-out characters.** `sanaa`, `lev`, `holdout_unseen_a` and `holdout_unseen_b` test whether the character tools
  work on people they weren't tuned on. Don't develop on them or look at them while developing.
- **Paid services.** Set `THRUM_OFFLINE=1` for tests and cached rebuilds, so nothing calls a paid image service or GPU.
- **Git LFS** holds the landscape sources. Check with `git lfs ls-files` before you push new ones.
