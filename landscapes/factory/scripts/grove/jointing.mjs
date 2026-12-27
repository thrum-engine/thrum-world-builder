// Cut a single cooling front into adjacent pieces. Return each cell in
// counter-clockwise XZ order, with the live centres surrounded by a guard
// ring. Changes to erosion or detail never change the neighbours.
import {point,polar,random,line,arr,TAU,noise,ramp,clamp,mix} from './math.mjs'
import assert from 'node:assert/strict'

function clip(input,normal,boundary){
  const output=[]
  for(let i=0;i<input.length;i++){
    const a=input[i],b=input[(i+1)%input.length]
    const da=a.dot(normal)-boundary,db=b.dot(normal)-boundary
    if(da<=0)output.push(a)
    if((da<0&&db>0)||(da>0&&db<0))output.push(line(a,b,da/(da-db)))
  }
  return output
}

export function joints(key,pitch,jitter=.22){
  const start=random('seams',key)(0,TAU)
  const u=polar(start,pitch),v=polar(start+TAU/6,pitch)
  const nodes=[point()]
  for(let r=1;r<=2;r++){
    const ring=[]
    for(let i=-r;i<=r;i++)for(let j=-r;j<=r;j++){
      if(Math.max(Math.abs(i),Math.abs(j),Math.abs(i+j))!==r)continue
      const centre=u.clone().multiplyScalar(i).addScaledVector(v,j)
      const noise=random('disturb',key,i,j)
      ring.push(centre.add(polar(noise(0,TAU),pitch*noise(.03,jitter))))
    }
    nodes.push(...ring.sort((a,b)=>Math.atan2(a.z,a.x)-Math.atan2(b.z,b.x)))
  }
  return nodes.slice(0,7).map(centre=>{
    let corners=arr(4,i=>polar(i*TAU/4,4*pitch))
    for(const node of nodes){
      if(node===centre)continue
      const p=node.clone().sub(centre)
      corners=clip(corners,p,p.lengthSq()*.5)
    }
    // A very short edge is a chip in the rim. Clip it out so there is
    // enough room for both bevels and no sliver faces at the crack.
    corners=corners.filter((a,i,p)=>a.distanceTo(p[(i+1)%p.length])>pitch*.066)
    return {centre,corners}
  })
}


// A continuous exposed bed across page boundaries. The same field chooses
// the width of a ledge, the weathering of its edges and the dip of nearby
// columns. Height is measured from the river datum, in metres.
export function exposure(seed,options){
  const {strike=18,dip=12,interval=10,erosion=.6}=options
  assert([strike,dip,interval,erosion].every(Number.isFinite)&&Math.abs(dip)<75&&interval>=2&&interval<=230&&erosion>=0&&erosion<=1,
    'Jointing uses strike and dip in degrees, interval 2–230 m and erosion 0–1')
  const u=strike*Math.PI/180,c=Math.cos(u),s=Math.sin(u),v=Math.tan(dip*Math.PI/180)
  return function band(x,z,dy,slope){
    const across=x*c+z*s,along=x*s-z*c
    const cover=noise(across/14,along/20,seed+1342)
    const warp=noise(across/19,along/21,seed+872)
    const ridge=dy+v*across+interval*(.77*(warp-.5)+.185)
    const phase=ridge/interval
    const edge=noise(across*.29,along*.21,seed+912)
    const rubble=noise(across*.92,along*.77,seed+629)
    const wave=1-2*Math.abs((phase-Math.floor(phase))-.5)
    const seam=ramp(.22,.96,wave+.36*(edge-.5)+.18*(rubble-.5))
    const extent=ramp(.172,.71,cover+.08*edge+.23*(.6-erosion))
    const steep=ramp(.13,.74,slope)
    const bed=extent*(.08+.92*seam)
    // Incised channels breach the bed, breaking up runs of stone along a
    // contour. Low banks lose more material than steep exposures.
    const fault=.67*noise(across/18,along/10,seed+972)+.33*noise(across/8,along/5,seed+115)
    const intact=ramp(.22+.22*erosion,.69,fault)
    const scoured=1-ramp(.25,2.1,dy)
    const intensity=(.024+.72*steep+.08*scoured)*(.048+bed*2.52)*
      mix(.058,1.39,intact)*ramp(-.36,.62,dy)
    const exposed=clamp(.19+.62*bed+.31*steep+.32*(edge-.6)+.19*(rubble-.5)-.21*erosion
      -.24*scoured-.22*(1-intact))
    const yaw=u+1.23*(warp-.5)+.24*(edge-.5)+.084*(rubble-.5)
    return {intensity,exposed,yaw}
  }
}


// Fracture the slope itself between the free-standing parts of a bed.
// Use world coordinates on the original hillside, before any cuts or
// deposits. One page cannot erode the input to the next page.
export function weatheredBed(seed,options){
  const radians=Math.PI/180
  const {strike=18,dip=12,erosion=.6,relief=1}=options
  assert(Number.isFinite(relief)&&relief>=0&&relief<=2,'Bed relief is a multiplier between zero and two')
  const s=Math.sin(strike*radians),c=Math.cos(strike*radians),fall=Math.tan(dip*radians)
  const crack=a=>1-2*Math.abs(a-Math.floor(a)-.5)
  return function fracture(x,z,height,grade,macro,grain){
    const mask=ramp(.43,1.04,grade+.28*macro)*ramp(.42,1.65,height)
    if(!mask||!relief)return 0
    const a=x*c+z*s,b=z*c-x*s
    const slip=noise(a*.41,b*.46,seed+424)-.5
    const section=(height+a*fall+.31*slip+.19*macro)*.924
    const h=section-Math.floor(section)
    const cap=(ramp(.28,.65,h)-h)
    const k=crack(1.48*b+.09*a+slip*.39+.074*grain)
    const j=crack(.86*a-.26*b+slip*.56+.134*grain)
    const exposed=Math.min(k,j)
    const rib=.29*exposed-.133*(1-ramp(.04,.31,exposed))
    return mask*relief*(.56*cap+(.90-.46*erosion)*(rib-.063)+.145*slip)
  }
}
