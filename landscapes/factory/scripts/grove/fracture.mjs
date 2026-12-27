// The metre survey establishes the formation. At walking distance the
// smaller cleavage planes break up both the floor and its mineral surface.
// Evaluate in metres in the *unrefined* formation, including at a page edge.
import assert from 'node:assert/strict'
import {noise,ramp,clamp} from './math.mjs'

const frac=x=>x-Math.floor(x)
// A projected colour band and its standing rock detail must resolve
// the same defaults, even if the designer only supplied a band strength.
export function chartBeds(world){
  return {interval:4.2,strike:0,dip:0,above:0,...world.transects?.beds}
}

// A shared metre frame lets renderers follow the same beds without
// baking the slope or a camera into a texture. Leave unfractured terrain alone.
export function bedding(profile){
  if(profile?.fracture===undefined||profile.fracture===0)return
  const {strike=18,dip=19,spacing=8.4,fracture}=profile
  assert(Number.isFinite(fracture)&&fracture>0&&fracture<=2,'Choose a fracture amount from zero to two')
  assert([strike,dip,spacing].every(Number.isFinite)&&Math.abs(dip)<=65&&spacing>=3&&spacing<=65,'Invalid bedding')
  return [Math.cos(strike*Math.PI/180),Math.sin(strike*Math.PI/180),Math.tan(dip*Math.PI/180),clamp(spacing*.4,2.4,5.6)]
}
export function cleavage(world,profile){
  const axes=bedding(profile)
  if(!axes)return
  const {above=24,fracture}=profile
  const {seed,edits=[]}=world
  const [c,s,lean,pitch]=axes
  return (x,z,h,grade,stage)=>{
    let w=fracture*ramp(above,above+15,h-stage)*ramp(.59,1.58,grade)
    if(!w)return
    for(const e of edits)w*=ramp(e.radius,e.radius+7,Math.hypot(x-e.x,z-e.z))
    if(!w)return
    const a=c*x+s*z,b=c*z-s*x
    const bend=noise(a*.078,b*.092,seed+941)-.5
    const sweep=noise((a-.13*h)*.31,(b+.16*h)*.41,seed+661)-.5
    const grit=noise(.76*a+.17*h,1.15*b-.36*h,seed+107)-.5
    const weather=noise(.26*a-.132*h,.21*b+.11*h,seed+77)
    const plane=(h+lean*b)/pitch+1.24*bend+.18*sweep+.061*grit
    const f=frac(plane)
    const seam=1-ramp(.017,.119,Math.abs(f-.31))
    // Two oblique fracture families interrupt the beds. The offsets are
    // continuous across a plane, the sharp change happens at the break.
    const u=frac((a+.18*b-.13*h)*.316+1.4*bend+.46*sweep+.056*grit)-.5
    const v=frac((b-.42*a+.23*h)*.192-.68*bend+.27*sweep+.046*grit)-.5
    const j=1-ramp(.006,.106,Math.abs(u))
    const k=1-ramp(.016,.095,Math.abs(v))
    const crack=Math.max(j*(.27+.73*weather),k*(.89-.63*weather),seam*(.78+.37*sweep))
    const split=.61*(ramp(-.092,.109,u)-u-.5)+.78*(ramp(-.08,.09,v)-v-.5)
    const lip=ramp(.31,.56,f)-f
    const face=.41*split+.66*lip+.22*sweep+.196*grit-.151*crack
    const offset=w*clamp(face,-.46,.46)
    const flake=noise(a*2.7+.53*h,b*2.4-.92*h,seed+341)-.5
    const variation=.29*split+.38*sweep+.26*grit+.18*flake+.21*(weather-.5)
    return {offset,crack,variation,weight:clamp(w),weather}
  }
}
