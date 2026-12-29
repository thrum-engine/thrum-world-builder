# UI Site Map & Surface Catalogue (`9d65fd9658f2`)

- **Mediums:** web-desktop
- **Discovered route/command surfaces:** 8
- **Workspaces, rails & overlays:** 29
- **URL patterns in router:** `/characters`, `/playground.css?v=:param`

## Control-Density & Excise Hotspots

- `studioRail` (rail, web/playground.html:129) packs 25 interactive controls (14 buttons, 11 inputs/selects, 12 cards)
- `studioRail` (web/playground.html:129) contains 3 competing primary CTAs
- `viewExplore` (workspace-view, web/playground.html:351) packs 56 interactive controls (47 buttons, 9 inputs/selects, 8 cards)
- `viewExplore` (web/playground.html:351) contains 4 competing primary CTAs
- `viewTurnaround` (workspace-view, web/playground.html:667) packs 14 interactive controls (12 buttons, 2 inputs/selects, 0 cards)
- `castingToolsDrawer` (drawer, web/playground.html:750) packs 28 interactive controls (7 buttons, 21 inputs/selects, 8 cards)
- `railDna` (rail, web/playground.html:766) packs 17 interactive controls (2 buttons, 15 inputs/selects, 4 cards)
- `inspectModal` (modal-popover, web/playground.html:901) packs 17 interactive controls (15 buttons, 2 inputs/selects, 4 cards)
- `providersModal` (modal-popover, web/playground.html:1051) packs 14 interactive controls (9 buttons, 5 inputs/selects, 5 cards)

## Workspace Views, Rails & Overlays Inventory

| Surface / Container | Kind | Location | Controls | Primary CTAs | Cards | Accordions |
|---|---|---|---:|---:|---:|---:|
| `modelPopover` | modal-popover | `web/playground.html:73` | 2 | 0 | 0 | 0 |
| `modelPopoverList` | modal-popover | `web/playground.html:78` | 0 | 0 | 0 | 0 |
| `libraryView` | workspace-view | `web/playground.html:113` | 1 | 1 | 0 | 0 |
| `studioRail` | rail | `web/playground.html:129` | 25 | 3 | 12 | 1 |
| `railModeComposer` | rail | `web/playground.html:131` | 2 | 1 | 2 | 0 |
| `railModeWardrobe` | rail | `web/playground.html:147` | 13 | 1 | 4 | 0 |
| `railModeTurnaround` | rail | `web/playground.html:211` | 10 | 1 | 6 | 1 |
| `viewOverview` | workspace-view | `web/playground.html:311` | 3 | 1 | 3 | 0 |
| `viewExplore` | workspace-view | `web/playground.html:351` | 56 | 4 | 8 | 2 |
| `viewConfirm` | workspace-view | `web/playground.html:613` | 9 | 0 | 1 | 0 |
| `viewWardrobe` | workspace-view | `web/playground.html:653` | 1 | 0 | 0 | 0 |
| `viewTurnaround` | workspace-view | `web/playground.html:667` | 14 | 1 | 0 | 0 |
| `viewHandoff` | workspace-view | `web/playground.html:741` | 0 | 0 | 0 | 0 |
| `castingToolsDrawer` | drawer | `web/playground.html:750` | 28 | 1 | 8 | 3 |
| `railDna` | rail | `web/playground.html:766` | 17 | 1 | 4 | 0 |
| `railRefs` | rail | `web/playground.html:824` | 2 | 0 | 1 | 0 |
| `railAdvanced` | rail | `web/playground.html:846` | 5 | 0 | 3 | 3 |
| `inspectModal` | modal-popover | `web/playground.html:901` | 17 | 1 | 4 | 1 |
| `compareModal` | modal-popover | `web/playground.html:964` | 1 | 0 | 1 | 0 |
| `compareModalBody` | modal-popover | `web/playground.html:973` | 0 | 0 | 0 | 0 |
| `newCharModal` | modal-popover | `web/playground.html:978` | 6 | 1 | 1 | 0 |
| `newVersionModal` | modal-popover | `web/playground.html:1012` | 6 | 1 | 3 | 0 |
| `providersModal` | modal-popover | `web/playground.html:1051` | 14 | 1 | 5 | 2 |
| `drawerTabRunpod` | drawer | `web/playground.html:1067` | 11 | 1 | 5 | 2 |
| `drawerTabProviders` | drawer | `web/playground.html:1204` | 0 | 0 | 0 | 0 |
| `queueModal` | modal-popover | `web/playground.html:1211` | 2 | 0 | 0 | 0 |
| `queueDrawerSub` | drawer | `web/playground.html:1216` | 0 | 0 | 0 | 0 |
| `queueDrawerBody` | drawer | `web/playground.html:1223` | 0 | 0 | 0 | 0 |
| `queueDrawerList` | drawer | `web/playground.html:1224` | 0 | 0 | 0 | 0 |

## Navigation & User-Question Graph

```mermaid
flowchart LR
  character-library-characters["Character Library (`/characters`)"]
  character-library-characters -->|"Open this character"| characters-id-overview-if-id["`/characters/:id/overview` (if ide"]
  character-library-characters -->|"Start a new character"| new-character-modal-click-of["`+ New Character` modal (click-off"]
  overview-character-hub-chara["◈ Overview — Character Hub (`/characters/:id/overview`)"]
  overview-character-hub-chara -->|"Inspect or add layers/angles to my l"| characters-id-casting-candid["`/characters/:id/casting?candidate"]
  overview-character-hub-chara -->|"Roll new candidates or pick a differ"| characters-id-casting["`/characters/:id/casting`."]
  overview-character-hub-chara -->|"Hand this character off to the agent"| copy-agent-handoff-brief-cop["`📋 Copy Agent Handoff Brief` (copi"]
  overview-character-hub-chara -->|"Export 3D sculpt package"| export-3d-package-writes-off["`Export 3D Package` (writes offlin"]
  1-casting-prompt-centered-gr["1. Casting — Prompt-Centered Grid (`/characters/:id/casting`)"]
  1-casting-prompt-centered-gr -->|"Flesh out this candidate (peel layer"| in-place-candidate-workbench["In-Place Candidate Workbench (`/ch"]
  1-casting-prompt-centered-gr -->|"Edit persistent Variables, upload Re"| casting-studio-settings-slid["`Casting Studio Settings` slide-ov"]
  1-casting-prompt-centered-gr -->|"Hide/show bare anatomy safely"| top-bar-sfw-on-sfw-off-or-sh["Top-bar `🛡 SFW On` / `👁 SFW Off` ("]
  1b-in-place-candidate-workbe["1b. In-Place Candidate Workbench (`/characters/:id/casting?candidate=:candId`)"]
  1b-in-place-candidate-workbe -->|"Peel to Bare or Bald Sculpt Ref befo"| post-candidates-id-peel-auto["`POST /candidates/:id/peel` (auto-"]
  1b-in-place-candidate-workbe -->|"Check side/rear silhouette & glute/b"| post-candidates-id-angle-kee["`POST /candidates/:id/angle` (keep"]
  1b-in-place-candidate-workbe -->|"Lock this candidate as my character"| characters-id-overview["`/characters/:id/overview`."]
  1b-in-place-candidate-workbe -->|"Go back to the Casting grid"| characters-id-casting["`/characters/:id/casting`."]
  2-looks-wardrobe-hair-lab-ch["2. Looks — Wardrobe & Hair Lab (`/characters/:id/looks`)"]
  2-looks-wardrobe-hair-lab-ch -->|"Move on to turnaround inspection"| characters-id-turnaround["`/characters/:id/turnaround`."]
  2-looks-wardrobe-hair-lab-ch -->|"Go back"| browser-back-restores-previo["Browser Back restores previous sur"]
  3-turnaround-review-characte["3. Turnaround Review (`/characters/:id/turnaround`)"]
  3-turnaround-review-characte -->|"Compare this turnaround angle agains"| hero-toggle["`⇄ Hero` toggle."]
  3-turnaround-review-characte -->|"Export 3D Sculpt Package"| characters-id-overview["`/characters/:id/overview`."]
  3-turnaround-review-characte -->|"Go back"| browser-back-restores-previo["Browser Back restores previous sur"]
  global-drawers-popovers["Global Drawers & Popovers"]
```
