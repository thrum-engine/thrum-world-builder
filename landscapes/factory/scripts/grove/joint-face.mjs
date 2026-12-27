// The same geological lattice that reserves soil and seats the rock caps
// also weathers the exposed face between them. The lookup is local to the
// requested tile. Coordinates, neighbouring joints and wear are global.
import assert from 'node:assert/strict'
import {fracture} from './bedrock.mjs'
import {clamp,ramp,noise} from './math.mjs'

export function jointFace(plates,patch){
  if(!plates)return
  const {pitch,strike,seed}=plates.meta
  const {toGrid,origin}=fracture(seed,pitch,strike*Math.PI/180)
  const [l,t,r,b]=patch
  const corners=[toGrid(l,t),toGrid(r,t),toGrid(l,b),toGrid(r,b)]
  const pad=4+Math.ceil((r-l+b-t)*.125/(pitch*.73))
  const left=Math.floor(Math.min(...corners.map(q=>q[0])))-pad
  const top=Math.floor(Math.min(...corners.map(q=>q[1])))-pad
  const w=Math.ceil(Math.max(...corners.map(q=>q[0])))+pad-left+1
  const h=Math.ceil(Math.max(...corners.map(q=>q[1])))+pad-top+1
  assert(w>0&&h>0&&w*h<=4e6)
  const U=new Float64Array(w*h),V=new Float64Array(w*h),tone=new Float32Array(w*h),hard=new Uint8Array(w*h)
  for(let k=0;k<w*h;k++){
    const i=left+k%w,j=top+Math.floor(k/w)
    const [u,v]=origin(i,j)
    U[k]=u;V[k]=v
    tone[k]=noise(i*2.6,j*2.3,seed+341)-.5
    hard[k]=+plates.has(i,j)
  }
  return (x,z,height,grade,grit)=>{
    const [u,v]=toGrid(x,z)
    const a=Math.round(u)-left,d=Math.round(v)-top
    assert(a>=2&&a<w-2&&d>=2&&d<h-2,'Outside the mineral tile and gutter')
    let first=Infinity,next=Infinity,key=0,other=0
    for(let j=d-2;j<=d+2;j++)for(let k=j*w+a-2;k<=j*w+a+2;k++){
      const delta=(U[k]-u)**2+(V[k]-v)**2
      if(delta<first){next=first;other=key;first=delta;key=k}
      else if(delta<next){next=delta;other=k}
    }
    const distance=.5*(next-first)/Math.sqrt((U[key]-U[other])**2+(V[key]-V[other])**2)
    const wash=noise(.36*u-.088*height,.27*v+.106*height,seed+77)
    const vein=noise(1.41*u+.84*height,2.7*v-.71*height,seed+482)-.5
    const lichen=noise(.074*u+.23*height,.09*v-.49*height,seed+603)
    const weather=clamp(.17+.51*wash+.55*vein+.48*tone[key])
    const open=1-ramp(.012,.153+.057*vein,distance+.034*vein)
    const crack=open*clamp(.34+.37*hard[key]+.78*wash-.56*lichen+.34*(grit-.71))
    const variation=.52*tone[key]+.33*vein+.38*(lichen-.5)+.19*(grit-.7)+.11*(weather-.5)
    const weight=ramp(.43,.99,grade+.28*(grit-.69))*ramp(.38,1.58,height)
    return {i:left+key%w,j:top+Math.floor(key/w),hard:!!hard[key],distance,weight,crack,weather,variation}
  }
}

