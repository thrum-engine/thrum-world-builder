// The pre-SDK foliage path reads a two-channel texture at the *vertex* UV.
// Project the masters' bend weights into that space only at the adapter.
// Repeated bark UVs and mixed attachment sites can't encode the hierarchy.
// Freeze wood, keep joints fixed and let outer growth respond to the breeze.
import {join} from 'node:path'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {clamp} from './math.mjs'
import {glaze} from './cuticle.mjs'
import {dye} from './pigment.mjs'
import {botanicalSurface} from './species-registry.mjs'

const size=256,block=4,side=size/block
const cell=(u,v)=>clamp(Math.floor(u*side),0,side-1)+side*clamp(Math.floor(v*side),0,side-1)
const project=(v)=>Math.round(255*clamp(v))
const free=new Set(['cane','culm','sward','underleaf','maple','maplefall','willow','willowfall','fir','verge','vista','salal','sorrel','petal','blade','wax','lamella','pileus','pnwleaves','pnwforbs'])
function intervals(name,uv){
  let side
  if(name==='salal')side=2
  else if(name==='willow')side=1
  else if(!free.has(name)){
    const group=botanicalSurface(name)?.group
    if(!group||group.windGrid===0||group.windGrid===false)return
    side=group.windGrid??group.traceGrid
    if(!side)return
  }else return
  const range=[]
  const key=i=>clamp(Math.floor(uv[2*i]*side),0,side-1)+side*clamp(Math.floor(uv[2*i+1]*side),0,side-1)
  for(let i=0;i<uv.length/2;i++){
    const slot=key(i),v=uv[2*i+1]
    const b=range[slot]??={lo:v,hi:v}
    b.hi=Math.max(b.hi,v);b.lo=Math.min(b.lo,v)
  }
  return i=>{
    const b=range[key(i)]
    if(!b||b.hi<=b.lo)return 0
    return clamp((b.hi-uv[2*i+1])/(b.hi-b.lo))
  }
}
function weight(name,type,a,i,station){
  const w=a._WIND
  const tip=w[i*4+2]/255
  // A continuous collector flexes at its throat. The mantle uses a
  // repeating planar map, so keep its response uniform. Its shared lip
  // meets the lamellae at the same displacement on every tier.
  if(name==='pileus'||name==='lamella'){
    const v=a.TEXCOORD_0[2*i+1]
    const t=name==='pileus'?1:clamp((.839-v)/.739)
    const rise=t*t*(3-2*t)
    return [.447*rise,.286*rise]
  }
  if(name==='wax')return [w[i*4]/255,1.14*w[i*4+1]/255]
  if(name==='maple'){
    // Opposite leaves share one pinned point on each of four colour tiles.
    const u=a.TEXCOORD_0[2*i]*2%1,v=a.TEXCOORD_0[2*i+1]*2%1
    const t=clamp(Math.hypot(u-.5,v-.658))
    return [.048*t*t,.194*t]
  }
  if(name==='maplefall')return [.145*w[i*4]/255,0]
  if(station){
    if(!free.has(name)&&!w[i*4]&&!w[i*4+1]&&!w[i*4+2])return [0,0]
    // Use the exposed axis of each leaf on its own tile. A photosource's
    // transparent margins and petiole length vary, even within an atlas.
    const along=station(i)
    return [.035*along*along,.178*along]
  }
  if(name==='underleaf')return [.27*w[i*4]/255,0]
  if(name==='sward')return [.39*w[i*4]/255,0]
  if(name==='willowfall')return [.074*w[i*4]/255,0]
  if(name==='vista')return [.94*w[i*4]/255,0]
  if(name==='pnwleaves'){
    const vLocal=(a.TEXCOORD_0[2*i+1]*2)%1
    const along=clamp((.94-vLocal)/.86)
    return [.20*along*along,.46*along]
  }
  if(name==='pnwforbs'){
    const u=clamp(a.TEXCOORD_0[2*i]),v=clamp(a.TEXCOORD_0[2*i+1])
    const col=Math.min(3,Math.floor(u*4)),row=Math.min(1,Math.floor(v*2))
    const slot=row*4+col
    if(slot>=6)return [0,0]
    const vLocal=(v*2)%1
    if(slot===3){
      const along=clamp((vLocal-.06)/.86)
      return [.16*along*along,.48*along]
    }
    if(slot===4||slot===5){
      const vHalf=(vLocal*2)%1
      const along=clamp((.92-vHalf)/.82)
      return [.13*along*along,.34*along]
    }
    const along=clamp((.94-vLocal)/.86)
    return [.15*along*along,.40*along]
  }
  if(name==='fir'){
    const t=clamp(tip/.42)
    return [.51*t*t,.83*t]
  }
  if(type==='tuft')return [w[i*4]/255,w[i*4+1]/255]
  // These leaves share a fixed stem, so flex only the lamina.
  const t=clamp(tip/({salal:.63,verge:.73,petal:.12,sorrel:.076}[name]||1))
  return [.019*t,.16*t]
}

export function field(parts){
  // One colour per ASTC/BC7 block. Include the UV quantisation envelope,
  // and prefer a protected vertex wherever islands share an address.
  const values=new Map(),vertices=[]
  const e=1/1550
  for(const {a,name,type} of parts){
    const uv=a.TEXCOORD_0,station=intervals(name,uv)
    for(let i=0;i<uv.length/2;i++){
      const u=clamp(uv[2*i]),v=clamp(uv[2*i+1])
      const [r,g]=weight(name,type,a,i,station).map(project)
      assert([r,g,u,v].every(Number.isFinite),name)
      vertices.push({u,v,r,g})
      for(const x of [u-e,u+e])for(const y of [v-e,v+e]){
        const index=cell(x,y),[b,t]=values.get(index)??[255,255]
        values.set(index,[Math.min(r,b),Math.min(g,t)])
      }
    }
  }
  const bytes=Buffer.alloc(size*size*3)
  for(const [index,[r,g]] of values){
    const x=(index%side)*block,y=Math.floor(index/side)*block
    for(let j=0;j<block;j++)for(let i=0;i<block;i++){
      const off=((j+y)*size+i+x)*3
      bytes[off]=r;bytes[off+1]=g
    }
  }
  const report={vertices:vertices.length,anchors:0,moving:0,suppressed:0,peak:[0,0]}
  for(const {u,v,r,g} of vertices){
    const [b,t]=values.get(cell(u,v))
    assert(b<=r&&t<=g,'Moved a protected vertex')
    if(!r&&!g)report.anchors++
    else if(b||t)report.moving++
    else report.suppressed++
    report.peak=[Math.max(report.peak[0],b),Math.max(report.peak[1],t)]
  }
  return {bytes,report}
}
export async function motionMasks(source,entries,dir,mesh){
  const report={},parts=new Map()
  for(const [type,asset] of Object.entries(source.registry)){
    if(asset.parent)continue
    for(const level of asset.levels){
      const model=source.models[level.name],family=type.split('-')[0]
      for(const entry of entries[model.name]){
        const name=entry.material
        if((!free.has(name)&&!botanicalSurface(name))||family==='litter')continue
        const part=model.parts.find(q=>q.material===name)
        const a=part.attributes
        if(name==='blade'&&(family!=='tuft'||entry.color))continue
        if(!parts.has(name))parts.set(name,[])
        parts.get(name).push({entry,name,type:family,a,part})
      }
    }
  }
  for(const [name,list] of parts){
    if(name==='cane'){
      // Reproject colour only. Leaf pivot and stem must remain together
      // until the host can read their common vertex wind attributes.
      report[name]={atlas:await dye(name,list,source,dir,mesh)}
      continue
    }
    const atlas=name==='wax'?await glaze(list,dir,mesh):['petal','sorrel','blade'].includes(name)?await dye(name,list,source,dir,mesh):null
    const fieldName=name+'-breeze'
    const {bytes,report:stats}=field(list)
    report[name]=atlas?{...stats,atlas}:stats
    if(!stats.moving)continue
    await sharp(bytes,{raw:{width:size,height:size,channels:3}}).png().toFile(join(dir,fieldName+'.linear.png'))
    for(const {entry} of list)entry.windTexture=fieldName
  }
  return report
}

