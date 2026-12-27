// The canopy has already cast shade, shed litter and affected moisture.
// Give the soil, short ground cover and taller crowns a common patch field.
// Retain open windows, with low growth running out into the margins. The
// underlying mineral, tread and the separate root purchase test win.
import assert from 'node:assert/strict'
import {clamp,noise,ramp} from './math.mjs'

export function forestFloor(spec){
  const {floor,understory}=spec
  const influence=floor?.mats??(understory?.fern?.length||understory?.sorrel?.length?1:0)
  assert(Number.isFinite(influence)&&influence>=0&&influence<=1,'Floor mats must be between zero and one')
  if(!influence)return
  const k=floor?.seed??spec.seed
  return (x,z,wet,shade,decay)=>{
    const u=.72*x-.41*z,v=.33*x+.89*z
    const seam=noise(.83*u,.98*v,k+694)-.5
    const colony=noise(.205*u+seam*.31,.358*v,k+822)-.5
    const grain=noise(x*2.7,z*2.61,k+14)-.5
    const feed=.49*wet+.225*shade+.285*decay
    return influence*ramp(.231,.718,feed+.51*colony+.345*seam+.22*grain)
  }
}

// A patch of arching and pendant growth has a fringe of sterile juvenile
// crowns. Tilt the longest fronds down a bank, keep an upright inner flush
// in the darker hollows and let small, open plants take the margins.
export function fernHabit(sample,vigour,damp,sun,grade,mat){
  const juvenile=sample()<clamp(.65-.52*vigour+.18*sun-.16*mat)
  const hanging=ramp(.22,.91,grade)*ramp(.16,.71,damp)
  let form
  if(juvenile)form=sample()<.48+.23*sun?5:4
  else{
    const draw=sample()
    const cascade=.055+.47*hanging
    const erect=.14+.26*(1-sun)*(1-mat)
    form=draw<cascade?6:draw<cascade+erect?3:2
  }
  const spread=juvenile?sample(.52,1.04):sample(.73,1.25)
  const size=spread*(.64+.47*damp+.23*mat)
  const upright=form===3
  return {form,size,sy:sample(.72,1.08)+(upright?.19:0),sz:sample(.87,1.13),cascade:hanging}
}

