// Authoring estimates in the undisturbed survey, BEFORE trees supply
// their own shade and humus. They are art controls, not measured geology.
// Keep this field out of runtime packages. The same bytes feed grow + why.
import assert from 'node:assert/strict'
import {clamp,ramp,noise,mix} from './math.mjs'
import {readPlates} from './plate-plan.mjs'
import {join} from 'node:path'
import {json} from './files.mjs'
import {nearestEdge} from './neighbours.mjs'
import {onFormation} from './formation.mjs'
import {cleavage} from './fracture.mjs'
import {exposure} from './jointing.mjs'

export const landChannels=['soilDepth','bedrock','wetness','fertility']
export function landReader({origin:[x0,z0],step,nx,nz},buffer,rocks,plates){
  assert(buffer.length===nx*nz*4&&nx>=2&&nz>=2&&step>0,'Missing ground survey')
  const read=onFormation((x,z)=>{
    const u=(x-x0)/step,v=(z-z0)/step
    if(u<0||u>nx-1||v<0||v>nz-1)return
    const i=Math.min(nx-2,Math.floor(u)),j=Math.min(nz-2,Math.floor(v))
    const a=4*(i+nx*j),b=a+4*nx
    const get=c=>mix(mix(buffer[a+c],buffer[a+c+4],u-i),mix(buffer[b+c],buffer[b+c+4],u-i),v-j)
    if(plates?.hard(x,z))return {soilDepth:0,bedrock:1,wetness:get(2)/255,fertility:0}
    return {soilDepth:get(0)*.01,bedrock:get(1)/255,wetness:get(2)/255,fertility:get(3)/255}
  },rocks)
  if(plates)read.plates=plates
  return read
}

// Use the original addresses even where a projection leaves a slab under
// the soil. An adapter may bevel a face, never grant new rooting space.
export function rootBed(area,field){
  const plates=readPlates(area,field)
  const rocks=field?.footprints&&json(join(area,'formation.json'))
  const hit=rocks?.length?nearestEdge(rocks,.04):undefined
  const hard=(x,z)=>!!(hit?.(x,z)?.distance<=0||plates?.hard(x,z))
  return {plates,hard:hit||plates?hard:undefined}
}

export function openLand(area,field,buffer,rocks){
  return landReader(field,buffer,rocks,readPlates(area,field))
}

export function landSurvey(spec,world,{h,nx,nz,rows},moistureAt,rocks,pockets,plates){
  const {step,origin}=world.grid,[ax,az]=origin
  const buffer=new Uint8Array(4*nx*nz)
  const split=cleavage(world,spec.strata)
  const band=spec.ground?.jointing?exposure(spec.seed,spec.ground.jointing):null
  const river=world.river?.enabled!==false
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
    const p=j*nx+i,x=ax+i*step,z=az+j*step,y=h[p],stage=rows[j].stage
    const a=h[p-(i?1:0)],b=h[p+(i+1<nx?1:0)],c=h[p-(j?nx:0)],d=h[p+(j+1<nz?nx:0)]
    const local=Math.hypot(a-b,c-d)/(2*step)
    const l=h[p-Math.min(i,3)],r=h[p+Math.min(nx-1-i,3)]
    const t=h[p-Math.min(j,3)*nx],s=h[p+Math.min(nz-1-j,3)*nx]
    const broad=Math.hypot((l-r)/(Math.min(i,3)+Math.min(nx-1-i,3)),(t-s)/(Math.min(j,3)+Math.min(nz-1-j,3)))/step
    // A lip can have a level crest between two very steep faces. Penalise
    // the convex edge, allowing thicker sediment in a concave bench.
    const hollow=clamp(((a+b+c+d-4*y)*.24+(l+r+t+s-4*y)*.07)/step,-1,1)
    const wet=moistureAt[p]
    const lost=ramp(.34,1.05,Math.max(local,.58*local+.42*broad)-.34*hollow)
    const vein=split?.(x,z,y,local,stage)
    const fissure=vein?vein.crack*vein.weight:0
    const seam=band?.(x,z,y-stage,local)?.exposed??0
    const mineral=clamp(lost+.54*seam*(1-lost)-.11*fissure)
    const trap=pockets?.[p]??0
    const lee=noise(.079*x,.082*z,spec.seed+1403)
    const flood=river?ramp(.05,.81,y-stage):1
    const soil=clamp(1.05+.77*(lee-.5)+.61*hollow+.56*wet,.27,2.4)
    const depth=clamp((soil*(1-mineral)**1.39+.098*fissure+.27*trap*(1-mineral))*mix(.13,1,flood),0,2.55)
    const fertility=clamp((.55+.36*wet+.36*lee+.26*hollow+.14*trap)*mix(.19,1,ramp(.05,.69,depth))*(1-.38*mineral))
    buffer[4*p]=Math.round(100*depth)
    buffer[4*p+1]=Math.round(255*mineral)
    buffer[4*p+2]=Math.round(255*wet)
    buffer[4*p+3]=Math.round(255*fertility)
  }
  const meta={nx,nz,origin,step,channels:landChannels,scale:[.01,1/255,1/255,1/255],source:'terrain proxy before vegetation'}
  if(plates)meta.plates=plates.meta
  return {meta,buffer,rocks,plates,at:landReader(meta,buffer,rocks,plates)}
}

// Shallow-rooted ground cover can exploit pockets too small for a tree.
// The value measures establishment at the centre, before competition.
export function seedbed(land,depth=.16){
  if(!land)return 0
  const anchorage=ramp(.016,depth,land.soilDepth)*(1-ramp(.5,.965,land.bedrock))
  return anchorage*clamp(.64+.37*land.fertility+.18*land.wetness)
}

