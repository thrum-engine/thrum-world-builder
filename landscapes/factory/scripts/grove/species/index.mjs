// Central index of per-species modules. Each species owns its own file under
// species/<id>.mjs so parallel builders can craft or upgrade individual species
// in isolated worktrees with zero merge conflicts.
import * as cedar from './cedar.mjs'
import * as alder from './alder.mjs'
import * as hemlock from './hemlock.mjs'
import * as salmonberry from './salmonberry.mjs'
import * as huckleberry from './huckleberry.mjs'
import * as dogwood from './dogwood.mjs'
import * as ladyfern from './ladyfern.mjs'
import * as deerfern from './deerfern.mjs'
import * as bleedingheart from './bleedingheart.mjs'
import * as trillium from './trillium.mjs'
import * as foamflower from './foamflower.mjs'
import * as polypore from './polypore.mjs'
import * as cushionmoss from './cushionmoss.mjs'
import * as mangrove from './mangrove.mjs'
import * as palmetto from './palmetto.mjs'
import * as sawgrass from './sawgrass.mjs'
import * as leatherfern from './leatherfern.mjs'

export const SPECIES_MODULES=[
  cedar,alder,hemlock,
  salmonberry,huckleberry,dogwood,
  ladyfern,deerfern,
  bleedingheart,trillium,foamflower,
  polypore,cushionmoss,mangrove,palmetto,sawgrass,leatherfern
]
