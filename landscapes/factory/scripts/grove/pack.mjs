import assert from 'node:assert/strict'
import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import {gzipSync} from 'node:zlib'
import {pack,cellAt,cellKey} from './pages.mjs'
import {encode} from './stream.mjs'
import {instanceKey} from './probe.mjs'
import {sha} from './files.mjs'
import {clamp} from './math.mjs'
import {mineral} from './formation.mjs'
import {recordBed} from './mineral-footing.mjs'
import {embed} from './embed.mjs'
import {settleGravel,retention} from './sediment.mjs'
import {regionInputs,restore} from './regions.mjs'
import {clastBody,stemClearance} from './stone-hull.mjs'
import {SPECIES} from './species-registry.mjs'

export function occlusion(info){
  const {nx,nz,origin:[x0,z0],step}=info.meta
  const ao=new Uint8Array(nx*nz).fill(255)
  function spot(x,z,radius,amount){
    const u=(x-x0)/step,v=(z-z0)/step
    // A sub-texel pebble used to darken an entire terrain sample as
    // strongly as a boulder. Conserve the integrated shadow when filtering
    // the footprint out to the reconstruction radius.
    const width=radius/step,n=Math.max(1.25,width)
    amount*=width*width/(n*n)
    for(let j=Math.max(0,Math.floor(v-n));j<nz&&j<=v+n;j++){
      for(let i=Math.max(0,Math.floor(u-n));i<nx&&i<=u+n;i++){
        const d=((u-i)**2+(v-j)**2)/(n*n)
        if(d<1)ao[j*nx+i]=Math.max(46,Math.round(ao[j*nx+i]*(1-amount*(1-d)**2)))
      }
    }
  }
  function mark({x,z,asset,scale:[s],yaw},entry){
    const type=asset.split('-')[0]
    if(entry.bole){
      for(let j=-7;j<=7;j++){
        const offset=j*entry.bole.length*s/14
        spot(x+Math.cos(yaw)*offset,z-Math.sin(yaw)*offset,entry.bole.radius*s*2.39,.51)
      }
    }else if(entry.canopy){
      spot(x,z,entry.radius*s*3.1,.83)
      spot(x,z,entry.reach*s*1.6,.30)
    }else if(type==='column')spot(x,z,s*1.41,.84)
    else if(type==='rock')spot(x,z,s*1.27,.64)
    else if(type==='stump')spot(x,z,.94*s,.85)
    else if(type==='maple')spot(x,z,s*1.04,.71)
    else if(type==='willow')spot(x,z,s*.73,.61)
    else if(type==='sorrel')spot(x,z,.154*s,.26)
    else if(type==='tuft'||type==='glass')spot(x,z,(type==='glass'?.37:.183)*s,.42)
    else if(['fern','salal','flower'].includes(type))spot(x,z,.47*s,.48)
    else if(Object.hasOwn(SPECIES,type)){
      const sp=SPECIES[type]
      if(sp.layer==='tree')spot(x,z,s*1.25,.72)
      else if(sp.layer==='shrub')spot(x,z,.52*s,.48)
      else if(sp.archetype==='fern')spot(x,z,.42*s,.42)
      else if(sp.archetype==='forb'||sp.archetype==='bryophyte')spot(x,z,.20*s,.28)
    }
  }
  return {ao,mark}
}
export function cluster(sites,names,registry,side=8){
  const groups=new Map()
  for(const p of sites){
    const r=registry[p.asset].ranges.at(-1)*p.range
    const i=Math.floor(p.x/side),j=Math.floor(p.z/side)
    const code=i+'_'+j+'_'+(r<=12?0:r<=32?1:r<=70?2:3)
    if(!groups.has(code))groups.set(code,{x:(i+.5)*side,z:(j+.5)*side,limit:0,items:[]})
    const g=groups.get(code)
    g.items.push(p);g.limit=Math.max(g.limit,r)
  }
  const order=[],cells=[]
  for(const id of Array.from(groups.keys()).sort()){
    const {x,z,limit,items}=groups.get(id)
    cells.push({x,z,start:order.length,count:items.length,limit:Math.ceil(limit),margin:side*.708})
    for(const p of items)order.push(p)
  }
  const ids=order.map(p=>p.id),keys=ids.map(instanceKey)
  assert.equal(new Set(keys).size,keys.length,'Duplicate local placement key')
  const bytes=encode(order,names,keys)
  return {ids,cells,bytes}
}
function patch(page,info,ao){
  const {meta:{origin:[x0,z0],nx:W,nz:H,step},h,rockBed,cover}=info
  const {origin:[x,z],nx:w,nz:l}=page
  const height=new Float32Array(w*l),base=new Float32Array(w*l)
  const surface=new Uint8Array(w*l*4)
  for(let j=0;j<l;j++){
    const row=clamp((z-z0)/step+j,0,H-1)*W
    for(let i=0;i<w;i++){
      const index=row+clamp((x-x0)/step+i,0,W-1),k=j*w+i
      height[k]=h[index];base[k]=rockBed[index]
      surface[k*4]=cover[index*3];surface[k*4+1]=cover[index*3+1];surface[k*4+2]=cover[index*3+2];surface[k*4+3]=ao[index]
    }
  }
  return {height,surface,base}
}

// A small permanent horizon, plus independently decodable, checksummed
// pages. IDs, collision, layer weights and geometry belong to the same tile.
// The only world-sized pass is the coarse survey and competition between
// major obstacles. Fine samples and millions of placements live for one work
// rectangle. Span and bake order are scheduling choices, never seed inputs.
export function distribute(dir,spec,world,registry,stand,coarse,{span=3,reverse=false,onRegion,input,old}={}){
  const {origin:[x0,z0],width,length}=world.grid
  const size=spec.ground.cell,k=spec.ground.resolution,step=1/k
  assert(Number.isInteger(size)&&size>=24&&size<=64&&size%8===0)
  assert(Number.isInteger(span)&&span>0&&span<=8)
  const columns=Math.ceil(width/size),rows=Math.ceil(length/size)
  const layout={version:2,size,origin:[x0,z0],columns,rows,index:{}}
  const index=(x,z)=>cellKey(...cellAt(layout,x,z))
  const names=Object.keys(registry),pages=new Map(),horizon=[],counts={},results=new Map()
  const contact={roots:0,stones:0,caught:0,samples:0,min:0,max:0,centralPathMax:0}
  const whole={origin:layout.origin,step,nx:width*k+1,nz:length*k+1,triangles:'00-11',contact}
  let total=0,packedBytes=0,placementBytes=0,abs=0
  for(let i=0;i<columns;i++)for(let j=0;j<rows;j++){
    const key=cellKey(i,j),x=x0+i*size,z=z0+j*size,w=Math.min(size,width-i*size),h=Math.min(size,length-j*size)
    const meta={key,x,z,w,h,origin:[x-step,z-step],nx:w*k+3,nz:h*k+3,step,solids:[]}
    pages.set(key,{meta,list:[]})
  }
  // Competition uses the original obstacle. Only after the fine terrain is
  // final do we know the part of a stone that the character cannot step over.
  // Fragment fans at a pillar and lone bank cobbles use the same test as
  // outcrops. Their names describe origin, never physical behaviour.
  const rock=p=>p.asset.startsWith('rock-')&&registry[p.asset]?.hull
  const stepHeight=input?.recipe?.stepHeight??.23
  for(const p of stand.solids)if(!rock(p))pages.get(index(p.x,p.z)).meta.solids.push(p)
  const clear=stemClearance(stand.solids,registry)
  const blocks=[]
  whole.land={...stand.context.land.meta,file:'land.rgba',footprints:'formation.json'}
  writeFileSync(join(dir,whole.land.footprints),JSON.stringify(stand.context.land.rocks))
  writeFileSync(join(dir,whole.land.file),stand.context.land.buffer)
  if(whole.land.plates)writeFileSync(join(dir,'plates.bits'),stand.context.land.plates.bits)
  whole.habitat={...stand.context.meta,file:'habitat.rgba'}
  writeFileSync(join(dir,whole.habitat.file),stand.context.buffer)
  for(let i=0;i<columns;i+=span)for(let j=0;j<rows;j+=span){
    const l=x0+i*size,t=z0+j*size
    const keys=[]
    for(let a=i;a<Math.min(columns,i+span);a++)for(let b=j;b<Math.min(rows,j+span);b++)keys.push(cellKey(a,b))
    const rect=[l,t,Math.min(x0+width,l+span*size),Math.min(z0+length,t+span*size)]
    blocks.push({rect,keys,major:[]})
  }
  const pitch=span*size,nz=Math.ceil(rows/span)
  const bucket=v=>Math.floor(v/pitch)
  // Include all cross-border influences, including broad ambient occlusion
  // from a crown whose trunk belongs to another region.
  for(const p of stand.sites){
    const e=registry[p.asset]
    const shed=p.asset.startsWith('maple-')&&spec.understory.litter?.some(v=>v>=9)
    const halo=Math.max(shed?14:0,2+p.scale[0]*Math.max(3.2,(e.radius||0)*4.7,(e.reach||0)*1.6))
    for(let i=Math.max(0,bucket(p.x-x0-halo));i<=Math.min(bucket(p.x-x0+halo),Math.ceil(columns/span)-1);i++){
      for(let j=Math.max(0,bucket(p.z-z0-halo));j<=Math.min(bucket(p.z-z0+halo),nz-1);j++)blocks[i*nz+j].major.push(p)
    }
  }
  if(input)regionInputs(input,stand,blocks,names)
  function compile({rect,keys,major,hash}){
    const row={hash,counts:{},horizon:[],placements:0}
    const [l,t,r,b]=rect
    const info=embed(spec,world,{registry},major,coarse,rect,stand.context)
    row.bed={}
    row.contact=info.meta.contact
    row.channels=info.meta.channels
    const {mark,ao}=occlusion(info)
    const minerals=new Map(keys.map(k=>[k,[]]))
    function add(p,early=false){
      const e=registry[p.asset]
      mark(p,e)
      if(p.x<l||p.x>=r||p.z<t||p.z>=b)return
      const type=p.asset.split('-')[0]
      row.counts[type]=(row.counts[type]||0)+1
      if(type==='fall')p.y=info.ground(p.x,p.z)
      else if(e.bole){
        const placed=info.seat({...p,scale:p.scale.slice()})
        p=placed
      }else info.seat(p,early)
      if(early&&mineral(p))minerals.get(index(p.x,p.z)).push([p.id,p.asset,p.x,p.y,p.z,p.scale,p.yaw,p.tilt])
      if(rock(p)&&Math.max(...p.scale)>=stepHeight*.5){
        const body=clastBody(p,e.hull,info.ground,stepHeight)
        if(body)pages.get(index(p.x,p.z)).meta.solids.push(body)
      }
      if(e.canopy||type==='willow'||type==='maple'||SPECIES[type]?.layer==='tree'||type==='column'||type==='fall'||p.id.startsWith('scree/')&&p.scale[0]>.46){
        row.horizon.push(p)
      }else pages.get(index(p.x,p.z)).list.push(p)
    }
    for(const p of major)add(p,true)
    row.minerals=Object.fromEntries([...minerals].map(([key,points])=>[key,{count:points.length,geometry:sha(JSON.stringify(points))}]))
    // The overlap covers fine AO. The competition search expands the
    // rectangle further, but returns only candidates in this half-open box.
    const extra=2
    const bounds=[Math.max(x0,l-extra),Math.max(z0,t-extra),Math.min(x0+width,r+extra),Math.min(z0+length,b+extra)]
    // Fans from outcrops and post-canopy gravel appeared after the major
    // packing pass. Screen them before they can darken or displace a plant.
    const local=info.scatter.concat(stand.detail(bounds)).filter(p=>{
      if(!rock(p)||clear(p)>=1)return true
      if(p.id.startsWith('catch/')&&p.x>=l&&p.x<r&&p.z>=t&&p.z<b)row.contact.caught--
      return false
    })
    const sorted=retention(local,info.ground,rect,spec.seed)
    const {rows:remaining,stats}=settleGravel(registry,major,sorted.rows,rect)
    row.contact.caught-=stats.catchRemoved+sorted.stats.shedCatch
    row.contact.sorting={...stats,...sorted.stats}
    for(const p of remaining)add(p)
    for(const key of keys){
      const {meta,list}=pages.get(key)
      const {ids,cells,bytes}=cluster(list,names,registry)
      for(const p of list)assert(index(p.x,p.z)===key,'Incorrect page for '+p.id)
      const {height,surface,base}=patch(meta,info,ao)
      row.bed[key]=recordBed(dir,key,base,height)
      const raw=pack({...meta,ids,cells},bytes,height,surface)
      const data=gzipSync(raw,{level:3})
      const file='page-'+key+'.gz'
      writeFileSync(join(dir,file),data)
      results.set(key,{file,raw:raw.length,sha256:sha(raw),bytes:data.length,
        count:ids.length,solids:meta.solids.length,x:meta.x,z:meta.z,w:meta.w,h:meta.h})
      row.placements+=bytes.length
      list.length=0
    }
    return row
  }
  for(const block of reverse?[...blocks].reverse():blocks){
    const cached=restore(old,block,dir,results)
    block.row=cached??compile(block)
    onRegion?.({rect:block.rect,keys:block.keys,reused:!!cached})
  }
  const summaries={}
  for(const {keys,row} of blocks){
    summaries[keys[0]]=row
    const s=row.contact
    for(const key of ['samples','roots','stones','caught'])contact[key]+=s[key]
    const countsByRule=contact.sorting??={}
    for(const [key,n] of Object.entries(s.sorting))countsByRule[key]=(countsByRule[key]??0)+n
    contact.min=Math.min(contact.min,s.min);contact.max=Math.max(contact.max,s.max)
    contact.centralPathMax=Math.max(contact.centralPathMax,s.centralPathMax)
    abs+=s.sum;whole.channels=row.channels
    for(const [kind,n] of Object.entries(row.counts)){counts[kind]=(counts[kind]||0)+n;total+=n}
    placementBytes+=row.placements
    for(const p of row.horizon)horizon.push(p)
  }
  const strata=blocks.flatMap(({row})=>Object.entries(row.minerals)).sort(([a],[b])=>a<b?-1:1)
  // Keep the older cohort explicit for comparisons. A tiny fragment that
  // has no blocker is still part of the deposition event that produced it.
  const oldest=stand.sites.filter(mineral).map(p=>p.id).sort()
  assert.equal(oldest.length,strata.reduce((n,[,s])=>n+s.count,0),'Incomplete mineral layer')
  const ids=JSON.stringify(oldest)
  writeFileSync(join(dir,'formation-ids.json'),ids)
  const tiles=blocks.flatMap(({row})=>Object.entries(row.bed)).sort(([a],[b])=>a<b?-1:1)
  const bed=JSON.stringify({schema:1,pages:Object.fromEntries(tiles)})
  const terrain=sha(JSON.stringify(tiles.map(([key,p])=>[key,p.digest])))
  writeFileSync(join(dir,'mineral-bed.json'),bed)
  whole.formation={count:oldest.length,terrain,plates:whole.land.plates?.hash,geometry:sha(JSON.stringify(strata)),contact:sha(bed),
    ids:sha(ids),support:sha(stand.context.land.buffer)}
  if(input)writeFileSync(join(dir,'regions.json'),JSON.stringify(summaries))
  for(const key of pages.keys()){
    layout.index[key]=results.get(key)
    packedBytes+=results.get(key).bytes
  }
  assert.equal(contact.samples,whole.nx*whole.nz)
  contact.meanAbs=Number((abs/contact.samples).toFixed(12))
  // Stable streams even if a different worker produced every page.
  horizon.sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0)
  const distant=cluster(horizon,names,registry,16)
  writeFileSync(join(dir,'placements.bin'),distant.bytes)
  writeFileSync(join(dir,'placement-ids.json'),JSON.stringify(distant.ids))
  const stream={names,cells:distant.cells,bytes:distant.bytes.length,count:distant.ids.length}
  placementBytes+=stream.bytes
  assert.equal(Object.values(layout.index).reduce((a,b)=>a+b.count,stream.count),total)
  return {layout,stream,ground:whole,counts:Object.fromEntries(Object.entries(counts).sort()),total,placementBytes,packedBytes}
}
