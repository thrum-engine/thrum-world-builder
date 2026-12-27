// Distinct waves of recruitment break up a skyline. World coordinates
// determine the age of a stand, the original seed ticket belongs to one
// individual. Neither depends on traversal order, occupancy or the camera.
import assert from 'node:assert/strict'
import {clamp,mix,noise,ramp,seed} from './math.mjs'

export function cohorts(root,spacing,strength=.84){
  assert(Number.isFinite(spacing)&&spacing>0&&Number.isFinite(strength)&&strength>=0&&strength<=1,
    'Forest cohorts use positive tree spacing and a strength from zero to one')
  const k=seed(root,'recruitment')
  const span=clamp(spacing*4.6,11,45)
  return (x,z)=>{
    const u=(.82*x+.572*z)/span,v=(.82*z-.572*x)/span
    const front=noise(u+.49*(noise(v*1.83,u*1.69,k+2)-.5),v*1.21,k)
    const pocket=noise(u*2.15+.37,v*2.27+.29,k+1)
    const phase=ramp(.22,.78,.72*front+.28*pocket)
    // The clearest breaks are where a recent opening has not closed yet.
    // Leave room for old survivors among saplings and recruits in old woods.
    return {phase,strength,space:1-strength*.36*ramp(.36,.03,phase)}
  }
}
export function localAge(history,ticket,maturity){
  const {phase,strength}=history
  const individual=maturity+ticket-.59
  const wave=maturity-.13+.59*(ticket-.5)+1.03*(phase-.5)
  const shared=ramp(.035,.145,ticket)*ramp(.975,.879,ticket)
  return clamp(mix(individual,wave,strength*shared))
}

