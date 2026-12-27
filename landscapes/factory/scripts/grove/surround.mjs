// The survey ends, but the valley does not. Dress the continuation mesh
// from its actual triangles. Reuse the game's cheapest rock, brush and
// reed levels. Nothing in this layer is part of the player collision map.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {appendFileSync,statSync} from 'node:fs'
import {instanceKey} from './probe.mjs'
import {noise,random,clamp,ramp} from './math.mjs'

const distance=([l,t,r,b],x,z)=>Math.hypot(x-clamp(x,l,r),z-clamp(z,t,b))
// One jittered candidate per cell. Ownership is independent of triangle
// order and density. Interpolating on the original survey would float
// shoreline plants beside the large triangles at the edge of the world.
export function bankSites({pos,indices},world,limits,{spacing=1.28,reach=144}={}){
  assert(Number.isFinite(reach)&&reach>=24&&reach<=480,'Choose a shore reach between 24 and 480 metres')
  assert(Number.isFinite(spacing)&&spacing>=.83&&spacing<=12,'Choose a shore spacing between .83 and 12 metres')
  const [l,t,r,b]=limits
  const cells=new Map()
  function candidate(i,j){
    const id='fringe/'+i+'/'+j
    if(!cells.has(id)){
      const sample=random('shore',world.seed,id)
      const x=(i+sample(.069,.931))*spacing,z=(j+sample(.069,.931))*spacing
      const d=distance(limits,x,z)
      cells.set(id,d<=reach?{id,x,z,d}:null)
    }
    return cells.get(id)
  }
  for(let n=0;n<indices.length;n+=3){
    const a=3*indices[n],u=3*indices[n+1],v=3*indices[n+2]
    const x=pos[a],z=pos[a+2],x1=pos[u],x2=pos[v],z1=pos[u+2],z2=pos[v+2]
    const startX=Math.max(l-reach,Math.min(x,x1,x2)),endX=Math.min(r+reach,Math.max(x,x1,x2))
    if(startX>endX)continue
    const startZ=Math.max(t-reach,Math.min(z,z1,z2)),endZ=Math.min(b+reach,Math.max(z,z1,z2))
    if(startZ>endZ)continue
    const dx=x1-x,dz=z1-z,ex=x2-x,ez=z2-z,det=dx*ez-ex*dz
    if(Math.abs(det)<1e-10)continue
    const dy=pos[u+1]-pos[a+1],ey=pos[v+1]-pos[a+1]
    const grade=Math.hypot(dy*ez-ey*dz,dx*ey-ex*dy)/Math.abs(det)
    for(let i=Math.floor(startX/spacing);i<=endX/spacing;i++)
      for(let j=Math.floor(startZ/spacing);j<=endZ/spacing;j++){
        const p=candidate(i,j)
        if(!p||p.height!=null)continue
        const a1=((p.x-x)*ez-(p.z-z)*ex)/det
        const a2=((p.z-z)*dx-(p.x-x)*dz)/det
        if(a1<0||a2<0||a1+a2>1)continue
        p.height=pos[a+1]+dy*a1+ey*a2
        p.grade=grade
      }
  }
  return [...cells.values()].filter(p=>p?.height!=null).sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0)
}
// The existence of a distant boulder or shrub belongs to the terrain
// recipe. A modeller changing tessellation must not remove one option
// from the seeded palette and reshuffle all the other placements.
export function fringePrototype(type,entry,far,model){
  if(typeof entry.fringe==='boolean')return entry.fringe
  if(type==='rock'){
    const form=model?.tags?.growth
    if(form==='water worn cobble')return true
    if(form==='eroded jointed rock')return false
  }
  if(model?.parts?.some(q=>['sward','maplefall','willowfall'].includes(q.material)))return true
  // Older imported levels can lack a role or an identified material.
  return far.triangles<=(type==='rock'?42:10)
}

export function surround(source,ridge,outer,limits,draws,dir,settings={}){
  const {world}=source.scene
  const {reach=144,density=1}=settings
  assert(Number.isFinite(density)&&density>=0&&density<=2,'Choose fringe density between zero and two')
  const candidates=bankSites(ridge,world,limits,settings)
  const templates=new Map(),types={rock:[],maple:[],willow:[],tuft:[]}
  for(const [id,e] of Object.entries(source.registry)){
    const type=id.split('-')[0]
    if(!Object.hasOwn(types,type))continue
    const far=e.levels.at(-1)
    if(!fringePrototype(type,e,far,source.models?.[far.name]))continue
    const d=draws.find(q=>q.bank&&q.mesh.startsWith('mesh-'+far.name+'-'))
    if(!d)continue
    types[type].push(id)
    templates.set(id,{d,sites:[],type})
  }
  const bank=type=>types[type].length?types[type]:types.tuft
  const stats={candidates:candidates.length,counts:{},total:0,triangles:0,draws:0,survey:0}
  const keys=new Set()
  function add(id,name,x,y,z,yaw,scale){
    const group=templates.get(name)
    if(!group||keys.has(id))return
    keys.add(id)
    group.sites.push({id,key:instanceKey(id),x,y,z,yaw,scale})
    stats.counts[name]=(stats.counts[name]??0)+1
    stats.total++
  }
  for(const p of candidates){
    const {x,z,d,height,grade,id}=p
    const stage=(world.river.datum??0)-z*world.river.fall
    const level=world.river.enabled===false?height:height-stage
    if(level<-.61||level>96||grade>1.41)continue
    const r=random('beyond',world.seed,id)
    const growth=noise(x*.091,z*.11,world.seed+571)
    const pocket=noise(x*.41,z*.39,world.seed+815)
    const low=1-ramp(.39,2.77,level)
    const shelf=ramp(.94,.28,grade)
    // A few alluvial bars and broken ledges. Allow runs of bare shore
    // and keep loose stones off the steep faces between ledges.
    const vein=noise((x-.54*z)*.093,(z+.54*x)*.187,world.seed+311)
    const field=ramp(.29,.83,vein+.39*(pocket-.51))
    const rockSeat=shelf*(.045+.955*field)*(1-ramp(1.13,4.4,level))
    const rough=clamp(.19+.76*low-.16*growth+.193*field)
    const occlusion=(1-ramp(reach*.56,reach,d))*(1-ramp(35,87,level))
    if(r()>density*occlusion*(.19+.45*low+.69*growth+.44*pocket))continue
    const stone=level<.17||r()<rough
    if(stone&&r()>rockSeat)continue
    const choice=stone?types.rock:bank(r()<.73*low+.27?'willow':pocket>.28?'maple':'tuft')
    if(!choice.length||(!stone&&r()>shelf+.24))continue
    const name=choice[Math.floor(r(0,choice.length))]
    const small=name.startsWith('tuft-')
    const scale=stone?r(.24,1.37)*(.52+.94*field)*(.69+.57*pocket):small?r(1.05,3.54):r(.51,1.21)*(.57+growth+.29*pocket)
    const depth=stone?.259+.199*grade:small?.052:.082+.13*grade
    add(id,name,x,height-scale*depth,z,r(-180,180),scale)
  }
  // Existing game edits inside the survey remain authoritative. Extend
  // visibility of distant stones which the normal near batches omit.
  if(outer)for(const p of source.instances){
    const group=templates.get(p.asset)
    if(!group||group.type!=='rock')continue
    const d=distance(limits,p.x,p.z)
    if(d<=32||d>=reach||p.scale[0]<.46)continue
    const base=source.bedrock?.ids.has(p.id)?source.bedrock.height:source.ground
    const y=outer.height(p.x,p.z)+p.y-base(p.x,p.z)
    add(p.id,p.asset,p.x,y,p.z,-p.yaw*180/Math.PI,Math.cbrt(p.scale[0]*p.scale[1]*p.scale[2]))
    stats.survey++
  }
  const file=join(dir,'plants.bin'),start=statSync(file).size/28
  assert(Number.isInteger(start))
  const out=Buffer.alloc(28*stats.total)
  let cursor=0
  for(const [name,{sites,d,type}] of templates){
    if(!sites.length)continue
    const offset=start+cursor
    for(const {id,key,x,y,z,scale,yaw} of sites){
      const o=28*cursor++
      out.writeBigUInt64LE(BigInt(key),o)
      out.writeFloatLE(x,o+8);out.writeFloatLE(y,o+12);out.writeFloatLE(z,o+16)
      out.writeFloatLE(scale,o+20);out.writeFloatLE(yaw,o+24)
      if(source.bedrock?.ids.has(id))source.bedrock.retained.push([id,name,out.subarray(o,o+28).toString('hex')])
    }
    const tone=type==='rock'?[.54,.59,.65]:[.54,.66,.68]
    draws.push({...d,bank:[offset,sites.length],band:[d.band[0],d.band[1],0,reach*2.7],shadow:false,
      tint:d.tint.map((v,i)=>i===3?1:clamp(v*tone[i]))})
    stats.draws++
    stats.triangles+=sites.length*source.registry[name].levels.at(-1).triangles
  }
  assert.equal(cursor,stats.total)
  appendFileSync(file,out)
  stats.bytes=out.length
  return stats
}
