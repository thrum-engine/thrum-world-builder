// Every submerged point in one terrain triangle can reach each
// submerged corner by a straight segment. A route to just one such
// corner connects the point. Averaging three spill heights instead
// would create a fictitious slope on the dry side of a levee.
import {clamp} from './math.mjs'
import {sample} from '../world/terrain.mjs'

export function triangleStage(crest,p,nx,lower,y,delta=0,v=0){
  // When the channel drops by delta from row j to row j+1, the
  // downstream vertices have that much more head at the same bed Y.
  const gate=Math.min(crest[p],crest[p+nx+1]+delta,lower?crest[p+1]:crest[p+nx]+delta)
  return Math.max(y,gate-v*delta)
}

export function firstConnectedStage(data,world,x,z,ground){
  const {step,origin:[ax,az],width,length}=world.grid
  const {nx=width+1,nz=length+1,fields,hydrologyReport}=data
  if(!fields?.flood_threshold)return null
  const i=clamp((x-ax)/step,0,nx-1),j=clamp((z-az)/step,0,nz-1)
  const u=Math.min(nx-2,Math.floor(i)),v=Math.min(nz-2,Math.floor(j))
  const y=ground??sample({h:data.h,nx,nz},world,x,z)
  const drop=hydrologyReport?.controls?.kind==='river'?world.river.fall*step:0
  return triangleStage(fields.flood_threshold,u+v*nx,nx,i-u>=j-v,y,drop,j-v)
}
