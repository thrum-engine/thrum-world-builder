// Share the actual fitted triangles and game-owned collision volumes between
// the Thrum window, the offscreen traversal and the agent's clearance tests.
import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import {save,fileHash,json} from './files.mjs'
import assert from 'node:assert/strict'
import {read} from './read.mjs'
import {sample} from './survey.mjs'
import {mix,ramp} from './math.mjs'
import {layoutFor} from './layout.mjs'
import {wallBodies} from './foundation.mjs'
export function support(source,bounds){
  const [L,T,R,B]=bounds
  return (x,z)=>{
    const fade=ramp(0,3,Math.min(x-L,z-T,R-x,B-z))
    if(fade>=1)return source.ground(x,z)
    const coarse=sample(source.data,source.scene.world,x,z)
    return fade>0?mix(coarse,source.ground(x,z),fade):coarse
  }
}
export function nav(source,dir,bounds,limits){
  const {scene}=source
  const {game:{player},world:{river},roam}=scene
  const [x0,z0,x1,z1]=bounds,step=scene.ground.step
  const size=[(x1-x0)/step+1,(z1-z0)/step+1]
  assert(size.every(Number.isInteger)&&size[0]*size[1]<=2e6,'Play surface is too large for a fixed preview')
  const h=support(source,bounds),rows=Buffer.alloc(4*size[0]*size[1])
  for(let j=0;j<size[1];j++)for(let i=0;i<size[0];i++){
    rows.writeFloatLE(h(x0+step*i,z0+step*j),4*(j*size[0]+i))
  }
  writeFileSync(join(dir,'floor.f32'),rows)
  const solids=new Map()
  const add=s=>solids.set(s.id,[s.x,s.z,s.endX??s.x,s.endZ??s.z,s.radius])
  for(const s of scene.solids)add(s)
  // Keep the full footprint even if the owner page of a long wall lies
  // outside the crop. Fine streamed cover uses the same keep-out areas.
  const footprints=[],posts=[],panels=[]
  const design=scene.world.features?.length?layoutFor(scene.world):null
  for(const f of design?.walkways??[])for(const edge of f.guards?.bodies??[])add(edge)
  const decks=[],abutments=[]
  for(const f of design?.walkways??[])for(const [i,body] of f.bodies.entries()){
    const {x,z,endX,endZ,radius:r}=body
    if(Math.max(x,endX)+r<x0||Math.min(x,endX)-r>x1||Math.max(z,endZ)+r<z0||Math.min(z,endZ)-r>z1)continue
    decks.push(f.runs[i])
    abutments.push(body)
  }
  for(const f of design?.footprints??[]){
    const {size,center,cos,sin,apron}=f,[x,z]=center
    const reach=(f.reach??Math.hypot(...size)*.5)+1
    if(x+reach<x0||x-reach>x1||z+reach<z0||z-reach>z1)continue
    footprints.push({center,size,cos,sin,apron})
    if(f.kind==='embed')wallBodies(f).forEach(add)
  }
  for(const f of design?.lines??[]){
    for(const body of f.bodies){
      const {x,z,endX=x,endZ=z,radius:r}=body
      if(Math.max(x,endX)+r>=x0&&Math.min(x,endX)-r<=x1&&Math.max(z,endZ)+r>=z0&&Math.min(z,endZ)-r<=z1){
        add(body)
        if(f.wall)panels.push(body)
      }
    }
    // Grass can grow under a high rail. Clear only the post bases.
    for(const {center:[x,z],id} of f.posts){
      const r=f.radius+.5
      if(x+r>=x0&&x-r<=x1&&z+r>=z0&&z-r<=z1)posts.push({id,x,z,radius:f.radius})
    }
  }
  const [l,t,r,b]=limits??[x0+4,z0+4,x1-4,z1-4]
  assert(l>=x0&&r<=x1&&t>=z0&&b<=z1&&l<r&&t<b,'Player area extends outside the collision mesh')
  const points=(roam?.points??[]).map(([x,z])=>[x,z])
  const canReplay=points.every(([x,z])=>x>l&&z>t&&x<r&&z<b)
  const data={player,origin:[x0,z0],step,size,bounds:[l,t,r,b],sha256:fileHash(join(dir,'floor.f32')),
    water:river.enabled===false?null:[river.datum??0,river.fall],
    ...(decks.length?{decks,abutments}:{}),
    ...(posts.length?{posts}:{}),...(panels.length?{panels}:{}),...(footprints.length?{footprints}:{}),
    solids:[...solids.values()],path:canReplay?points:[]}
  save(join(dir,'walk.json'),data)
  return data
}
export function attachWalk(base,projection,id){
  const {settings:{bounds}}=json(join(projection,'projection.json'))
  const source=read(join(base,'products'),id,bounds,{rootFilter:()=>false})
  return nav(source,projection,bounds)
}
