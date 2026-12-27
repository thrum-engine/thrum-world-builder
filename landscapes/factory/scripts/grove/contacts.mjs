// Check a retained world in place without switching the game or loading a renderer.
import {stagedScene} from './staged-scene.mjs'
import {plantContact} from './integration/plant-contact.mjs'
import {tillerContact} from './integration/tiller-contact.mjs'
import {needleContact} from './integration/needle-contact.mjs'
import {inspectSeam} from './integration/terrain-seam.mjs'
import {examine} from './integration/root-clearance.mjs'

export function issues({seating,plants,roots,needles,tillers,seam}){
  const flags=[]
  for(const [name,row] of Object.entries(seating))if(row.exposed)flags.push('seating/'+name)
  for(const [name,row] of Object.entries(plants))if(row.exposed||row.uncertain)flags.push('plants/'+name)
  for(const [name,row] of Object.entries(roots)){
    const gap=r=>r.exceeded||r.crests?.over||r.crests?.under
    if(gap(row))flags.push('joins/'+name)
    if(row.alternates&&gap(row.alternates))flags.push('joins/'+name+'/alternates')
  }
  if(needles&&(needles.actual.above2mm||needles.actual.below2mm))flags.push('needle litter')
  if(tillers&&(tillers.uncovered||tillers.uncertain))flags.push('tillers')
  if(seam&&!seam.valid)flags.push('survey rim')
  return flags
}

export function contacts(base,plan,edition){
  const {exhibit:dir,sceneFile,bankFile,version,engine,stats,projection,scene}=stagedScene(base,plan,edition)
  const plants=plantContact(dir,{sceneFile,bankFile})
  const roots={}
  for(const [kind,count] of Object.entries({roots:stats.rootTriangles,scarp:stats.escarpment?.triangles,holdfast:stats.holdfast?.triangles}))
    if(count)roots[kind]=examine(dir,kind)
  const checks={seating:stats.seating,plants,roots,
    needles:stats.needleFall?.needles?needleContact(dir):null,
    tillers:scene.scatter?tillerContact(dir):null,
    seam:stats.apron?inspectSeam(dir):null}
  const flagged=issues(checks)
  return {world:plan.id,edition,version,engine,projection,ok:!flagged.length,flagged,...checks}
}
