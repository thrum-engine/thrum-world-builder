# Working in Thrum (`thrum-world-builder/craft`)

Read the unified [World Builder vision](../VISION.md) and the craft vision [vision.md](vision.md) first. They are the authoritative guides for what we are
building, our quality and motion bars, the asset-versus-engine physics boundary,
our licensing and provenance rules, and how we prove capabilities.

Apply the `prompting-agents` skill before you hand a prompt to another agent.
Use `thrum-sculpt-build` when building or debugging static sculpts, and
`inspect-3d` before reporting any sculpt, reference map, or viewer
build as ready.

## How we build

- **Start with people; stay loyal to the outcome.** Digital humans are our first
  production focus. Existing code under `pipeline/`, `web/`, `thrum.py`, and
  `proof/` — including the earlier portrait-head workflow documented in
  `docs/build.md`, `docs/faces.md`, and `docs/hair.md` — is prior work and
  comparison history. Reuse whatever helps and replace any stage when a better
  method wins on evidence.
- **Prove transfer with development and holdout sets.** Develop across a varied
  development set, freeze the method, and test transfer on held-out subjects
  without per-subject hand-tuning. If you reuse the existing cast, keep
  **Sanaa** and **Lev** reserved as holdouts.
- **Inspect the real output visually.** Unit tests and fitting metrics cannot
  establish likeness, surface quality, clipping in motion, or clean engine
  imports. Judge outputs from unfamiliar angles, under moving light, in motion,
  and after reloading exported files.
- **Keep repeatable work scripted and replayable offline.** Cache approved
  inputs and generated observations immediately so replay never triggers
  unintended paid calls.
- **Protect baselines, provenance, and private data.** Keep secrets and private
  captures out of git. Do not delete or overwrite existing archived captures in
  `sources/` or prior baseline studies in `proof/`. Check
  [docs/provenance.md](docs/provenance.md) and
  [docs/provider-terms.md](docs/provider-terms.md) for existing licence and
  provider notes.
- **Never expose a bare render from the character studio.** Don't open, show, copy or send one. Bare clay, normals and
  depth maps are fine to look at while you inspect a sculpt.
- **Be practical with paid APIs and GPUs.** Cache per-render outputs right away,
  batch active GPU experiments while a pod is warm, and shut rented pods down
  cleanly as soon as a GPU block ends.

## Running tests and gates

Start with the smallest check that exercises your change. Run from the
repository root. For scripts inside `scripts/`, run `.venv/bin/python -P` so
`scripts/profile.py` does not shadow Python's stdlib `profile`.

| Scope | Command |
| --- | --- |
| Viewer and JavaScript | `npm test` |
| Character Playground suite | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_playground.py -v` |
| Focused Python example | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_fitting.py` |
| Full Python unit suite | `THRUM_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -p 'test_*.py'` |
| Sculpt empirical gate | `THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.verify.sculpt_fidelity.audit_cli --help` |

## Where to look

- [docs/asset-production.md](docs/asset-production.md): how a building goes from a concept to a Thrum package.
- [docs/sculpt-architecture.md](docs/sculpt-architecture.md): how sculpts are built and when one is good enough.
- [docs/hair.md](docs/hair.md), [docs/faces.md](docs/faces.md) and [docs/build.md](docs/build.md): the earlier portrait heads.
- The character studio starts with `.venv/bin/python -m thrum_pipeline.playground` on `http://127.0.0.1:5210`. Try
  changes to it with `.venv/bin/python -m thrum_pipeline.playground.trial`, which plays a whole run for free.
- The sculpt viewer starts with `npm run dev -- --port 5173 --strictPort`.
- Open work is in [../docs/ROADMAP.md](../docs/ROADMAP.md).
