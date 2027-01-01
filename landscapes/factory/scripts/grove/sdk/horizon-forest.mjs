// The canopy beyond the walkable boundary is built from the site's own
// stock. Use existing far views or orthographically capture the supplied
// meshes with Grove's regular crown baker. No change to a published kit.
import {copyFileSync,mkdtempSync,readFileSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {vista} from '../atlas.mjs'
import {describe} from '../gltf.mjs'
import {local} from '../project.mjs'
import {clamp,noise,random,ramp,TAU} from '../math.mjs'

function crowns(source){
  const pool=new Map()
  for(const p of source.instances){
    const type=source.registry[p.asset],model=type?.levels[0]
    if(!(type?.canopy||type?.radius>0)||!(model?.bounds?.[1][1]>2.5))continue
    if(!pool.has(p.asset))pool.set(p.asset,{asset:p.asset,type,scales:[]})
    pool.get(p.asset).scales.push(p.scale[1])
  }
  const all=[...pool.values()].sort((a,b)=>b.scales.length-a.scales.length||a.asset.localeCompare(b.asset)).slice(0,8)
  const ready=all.filter(({type})=>source.models[type.levels.at(-1).name].parts[0]?.material==='vista')
  // A snag in a stand with a prepared crown sheet needs no new sheet.
  return ready.length>=all.length*.75?ready:all
}

async function projections(source,pool){
  const far=pool.map(({type})=>source.models[type.levels.at(-1).name])
  if(far.every(m=>m.parts.length===1&&m.parts[0].material==='vista'&&m.parts[0].indices.length<=48)){
    return {views:far.map(m=>m.parts[0]),texture:readFileSync(local(source.kit,'vista.cutout.png'))}
  }
  const tmp=mkdtempSync(join(tmpdir(),'grove-crowns-'))
  try{
    const files=new Set()
    const trees=pool.map(({type})=>{
      const {name,parts}=source.models[type.levels[0].name]
      const draws=parts.map(({attributes,indices:i,material})=>{
        const {base}=describe(material)
        if(base)files.add(base)
        const {POSITION:p,NORMAL:n,TEXCOORD_0:uv,COLOR_0:c}=attributes
        return {p,n,uv,c,i,material,count:p.length/3}
      })
      return {name,tags:{},parts:()=>draws}
    })
    for(const file of files)copyFileSync(local(source.kit,file),local(tmp,file))
    const models=await vista(tmp,trees,1024)
    return {views:models.map(m=>m.parts()[0].buffers()),texture:readFileSync(join(tmp,'vista.cutout.png'))}
  }finally{rmSync(tmp,{recursive:true,force:true})}
}

function sow(source,mesh,pool,factor,water,grid,seed){
  const {surface:{indices:ids,attributes:{POSITION:p}},span,rings}=mesh
  const {width,length}=source.scene.world.grid
  const total=pool.reduce((a,t)=>a+t.scales.length,0)
  const distance=rings.at(-1).d
  const area=(span+distance*2)**2-span*span
  const density=Math.min(.056,total/(width*length)*factor*1.68,6700/area)
  const rng=random(seed,'stands'),trees=[]
  for(let i=0;i<ids.length;i+=3){
    const a=3*ids[i],b=3*ids[i+1],c=3*ids[i+2]
    const x=p[a],y=p[a+1],z=p[a+2]
    const dx=p[b]-x,dy=p[b+1]-y,dz=p[b+2]-z
    const ux=p[c]-x,uy=p[c+1]-y,uz=p[c+2]-z
    const up=dz*ux-dx*uz
    if(up<.001||Math.hypot(dy*uz-dz*uy,dx*uy-dy*ux)>up*.82)continue
    const count=Math.floor(.5*up*density+rng())
    for(let k=0;k<count;k++){
      const radius=Math.sqrt(rng()),u=radius*rng(),v=radius-u
      const east=x+dx*u+ux*v,south=z+dz*u+uz*v,floor=y+dy*u+uy*v
      const d=Math.max(Math.abs(east),Math.abs(south))-span/2
      if(d<3.6||water&&floor<water.offset-(grid.z+south)*water.fall+.15)continue
      const grove=noise(east/21,south/21,seed+21)
      if(rng()>.14+.85*ramp(.11,.68,grove))continue
      let pick=rng()*total,index=0
      while(index+1<pool.length&&pick>=pool[index].scales.length)pick-=pool[index++].scales.length
      const scale=pool[index].scales[Math.floor(pick)]*rng(.88,1.08)
      const spacing=clamp(.24*pool[index].type.levels[0].bounds[1][1]*scale,1.65,5)
      const rank=rng()+.48*d/distance
      trees.push({x:east,y:floor-.14,z:south,scale,index,yaw:rng(0,TAU),spacing,rank})
    }
  }
  // Prefer nearer stands, with the same minimum spacing across ring seams.
  const cells=new Map(),placed=[]
  for(const t of trees.sort((a,b)=>a.rank-b.rank)){
    const i=Math.floor(t.x/5),j=Math.floor(t.z/5)
    let near=false
    for(let u=i-1;u<=i+1;u++)for(let v=j-1;v<=j+1;v++){
      const row=cells.get(u+','+v)
      if(row&&row.some(q=>Math.hypot(t.x-q.x,t.z-q.z)<(q.spacing+t.spacing)*.5))near=true
    }
    if(near)continue
    const key=i+','+j
    if(!cells.has(key))cells.set(key,[])
    cells.get(key).push(t)
    placed.push(t)
    if(placed.length===1600)break
  }
  return placed
}

export async function treeline(source,mesh,grid,factor,water,seed){
  if(!factor)return null
  const pool=crowns(source)
  if(!pool.length)return null
  const trees=sow(source,mesh,pool,factor,water,grid,seed)
  if(!trees.length)return null
  const {views,texture}=await projections(source,pool)
  const positions=[],normals=[],uv=[],triangles=[]
  for(const {x,y,z,scale,index,yaw} of trees){
    const {attributes:{POSITION:p,NORMAL:n,TEXCOORD_0:tex},indices}=views[index]
    const base=positions.length/3,c=Math.cos(yaw),s=Math.sin(yaw)
    for(let i=0;i<p.length;i+=3){
      positions.push(x+scale*(c*p[i]+s*p[i+2]),y+scale*p[i+1],z+scale*(c*p[i+2]-s*p[i]))
      normals.push(c*n[i]+s*n[i+2],n[i+1],c*n[i+2]-s*n[i])
    }
    uv.push(...tex)
    for(const i of indices)triangles.push(base+i)
  }
  const attributes={
    POSITION:new Float32Array(positions),NORMAL:new Float32Array(normals),TEXCOORD_0:new Float32Array(uv)
  }
  const part={material:'vista',indices:new Uint16Array(triangles),attributes}
  return {part,texture,count:trees.length,species:pool.map(t=>t.asset)}
}
