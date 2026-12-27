// Reconcile a cheap per-family workload replay with recorded Thrum counters.
// Keep shared resources separate from the cost of using them at every site.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {existsSync,readdirSync,readFileSync,writeFileSync} from 'node:fs'
import sharp from 'sharp'
import {tools,json,save,fileHash,stamp,publish} from './files.mjs'
import {retainedScene} from './lens.mjs'
import {cameraPath,replayTarget} from './continuity.mjs'
import {arrays} from './integration/root-clearance.mjs'
import {selectSurface,placement} from './solid-view.mjs'
import {planes,enters,footprint} from './footprint.mjs'
import {crownChanges} from './crown-samples.mjs'
import {tierIndex,projected,coverage} from './foliage-detail.mjs'
import {identify} from './browser-fit.mjs'
import {compareWork,overview} from './workload-report.mjs'
import {charge} from './surface-audit.mjs'

const safe=id=>typeof id==='string'&&/^[a-z0-9-]+$/.test(id)
const round=n=>+n.toFixed(3)
const angle=-Math.PI/180
const empty=()=>({triangles:0,vertices:0,draws:0,instances:0,offscreen:0,subpixelOrOutside:0,sampled:0,fragments:0,empty:0,pixels:0})
const keys=Object.keys(empty())
const sum=(a,b)=>{for(const k of keys)a[k]+=b[k];return a}
const family=name=>{
  const id=/^mesh-([a-z0-9]+)-/.exec(name)?.[1]??name.split('-')[0]
  return ({bed:'terrain',joint:'roots',needledrop:'needles',ridgeline:'skyline',far:'survey'})[id]??id
}
function envelope(p){
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity]
  for(let i=0;i<p.length;i++){
    const c=i%3
    if(p[i]<min[c])min[c]=p[i]
    if(p[i]>max[c])max[c]=p[i]
  }
  return box([min,max])
}
const box=([lo,hi])=>[...lo.map((x,k)=>(x+hi[k])*.5),...lo.map((x,k)=>(hi[k]-x)*.5)]
const ext=(m,k,u,v,w)=>Math.abs(m[k])*u+Math.abs(m[k+4])*v+Math.abs(m[k+8])*w
function inside(s,lines,[x,y,z,u,v,w],m,pad=0){
  if(!m)return enters(lines,x-s.x,y-s.y,z-s.z,u,v,w)
  return enters(lines,m[0]*x+m[4]*y+m[8]*z+m[12]-s.x,m[1]*x+m[5]*y+m[9]*z+m[13]-s.y,
    m[2]*x+m[6]*y+m[10]*z+m[14]-s.z,ext(m,0,u,v,w)+pad,ext(m,1,u,v,w),ext(m,2,u,v,w)+pad)
}
export function registry(scene,folder,source){
  const file=join(folder,'plants.bin'),data=readFileSync(file)
  assert(data.length%28===0)
  const plants=new Float32Array(data.buffer,data.byteOffset,data.length/4)
  const models=new Map(),assets=new Map(),masks=new Map()
  const images=readdirSync(source).filter(f=>/\.(jpg|png)$/.test(f))
  const texture=(id,key)=>{
    if(!id)return
    if(!assets.has(id)){
      const name=images.find(n=>identify(n)===id)
      assert(name&&safe(id),'Missing texture '+id)
      assets.set(id,{name,keys:new Set()})
    }
    assets.get(id).keys.add(key)
  }
  for(const d of scene.draws){
    const key=family(d.mesh)
    for(const id of [d.color,d.mask,d.normal])texture(id,key)
    if(d.bank){
      const [start,n]=d.bank
      assert((d.band||n===1)&&[start,n].every(Number.isSafeInteger)&&start>=0&&n>0&&(start+n)*28<=data.length)
    }else assert(!d.instances||d.instances.length<=1,'Expected the packed game bank')
    for(const mesh of [d.mesh,...(d.alternatives?.levels??[]).map(([m])=>m)]){
      if(models.has(mesh))continue
      assert(safe(mesh))
      const [p,indices,uv]=arrays(join(source,mesh+'.glb'),true)
      const tier=/^mesh-[a-z0-9]+-\d+-(\d+)-/.exec(mesh)?.[1]??'-'
      const id=models.size+1
      models.set(mesh,{id,mesh,key,tier,p,indices,uv,bounds:envelope(p)})
    }
  }
  for(const d of scene.impostors??[]){
    for(const name of [d.colour,d.data])texture(name,'impostors')
    const [start,n]=d.bank
    assert([start,n].every(Number.isSafeInteger)&&start>=0&&n>0&&(start+n)*28<=data.length,'Invalid crown bank')
  }
  async function inventory(){
    const textures=[]
    for(const [id,{name,keys}] of assets){
      const image=sharp(join(source,name)),{width,height}=await image.metadata()
      if(keys.has('impostors')||scene.draws.some(d=>d.color===id&&d.cutout)){
        const data=await image.ensureAlpha().extractChannel(3).raw().toBuffer()
        assert(data.length===width*height)
        masks.set(id,{data,width,height})
      }
      textures.push({id,width,height,users:[...keys].sort(),RGBA8:charge(width,height,'RGBA8'),blocks:charge(width,height,'ASTC4x4')})
    }
    return textures.sort((a,b)=>b.RGBA8-a.RGBA8)
  }
  return {models,plants,masks,inventory,records:data,tiers:tierIndex(scene,data)}
}

function renders(scene,reg,s,prior,cache){
  const {models,plants,masks}=reg
  const [W,H]=scene.extent,w=Math.round(W*s.height/H),h=s.height
  const shot=t=>({eye:[t.x,t.y,t.z],fov:360/Math.PI*Math.atan(.5*H/t.focal)})
  const now=shot(s),then=prior&&shot(prior)
  const cam={...s,focal:s.focal*h/H},lines=planes(cam,w,h)
  const raster=footprint(cam,w,h,cache?.common)
  const diff=prior&&{old:footprint(cam,w,h,cache?.old),next:footprint(cam,w,h,cache?.next),
    common:raster,ids:new Map(),w,h}
  function change(id,model,mat,before,visible,v,cover,describe=true){
    let item=diff.ids.get(id)
    if(!item){
      const offset=id-1
      item={family:model.key,id,site:offset<plants.length/7?
        reg.records.readBigUInt64LE(28*offset).toString():'draw-'+(offset-plants.length/7),from:[],to:[]}
      diff.ids.set(id,item)
    }
    const names=before?item.from:item.to
    if(describe)names.push(model.mesh)
    if(visible)(before?diff.old:diff.next).draw(model,mat,id,v,cover)
  }
  const values=Array.from({length:models.size+1},empty)
  const foliage=empty(),direct=empty(),lod=empty()
  const m=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]
  const earlier={},later={}
  for(const [index,d] of scene.draws.entries()){
    const mesh=d.alternatives?selectSurface(d,now,[w,h]).mesh:d.mesh
    const model=models.get(mesh)
    const v=empty(),triangles=model.indices.length/3,vertices=model.p.length/3
    const pad=d.mask ? .005+.07*Math.min(12,Math.hypot(...d.wind)):0
    model.mask=d.cutout?masks.get(d.color):null
    if(d.bank){
      const [start,n]=d.bank,[height,pivot,low,high]=d.band??[0,0,0,Infinity]
      const rules=reg.tiers?.index.get(d)
      for(let j=start*7;j<(start+n)*7;j+=7){
        const x=plants[j+2],y=plants[j+3],z=plants[j+4],scale=plants[j+5]
        const centre=y+pivot*scale,slot=j/7
        let current,previous=false,changed=false
        if(rules){
          const r=rules[slot-start]
          current=coverage(r,slot,projected(s.referenceFocal,x-s.x,centre-s.y,z-s.z,height,scale),reg.tiers.cutoffs,later)
          if(prior){
            previous=coverage(r,slot,projected(prior.referenceFocal,x-prior.x,centre-prior.y,z-prior.z,height,scale),reg.tiers.cutoffs,earlier)
            changed=current!==previous||current&&(earlier.lo!==later.lo||earlier.hi!==later.hi||earlier.sink!==later.sink)
          }
        }else{
          const depth=s.fx*(x-s.x)+s.fy*(centre-s.y)+s.fz*(z-s.z)
          const distance=depth*s.adjust/scale
          current=!d.band||depth>.05&&distance>low&&distance<=high
          if(prior&&d.band){
            const z0=prior.fx*(x-prior.x)+prior.fy*(centre-prior.y)+prior.fz*(z-prior.z)
            const old=z0*prior.adjust/scale
            previous=z0>.05&&old>low&&old<=high
            changed=current!==previous
          }
        }
        if(!current&&!changed)continue
        const a=plants[j+6]*angle,c=Math.cos(a)*scale,t=Math.sin(a)*scale
        const sink=current&&rules?later.sink:1
        m[0]=m[10]=c*sink;m[2]=-t*sink;m[8]=t*sink;m[5]=scale*sink
        m[12]=x;m[13]=y;m[14]=z
        const inView=inside(s,lines,model.bounds,m,pad)
        if(changed){
          // A moving blend can need both masks in both passes. Name
          // the losing and gaining models separately for held retakes.
          const gain=!previous||current&&(later.hi-later.lo)*later.sink>(earlier.hi-earlier.lo)*earlier.sink
          if(current)change(slot+1,model,m,false,inView,v,rules&&later,gain)
          if(previous){
            const was=rules?earlier.sink:1
            if(was!==sink){
              m[0]=m[10]=c*was;m[2]=-t*was;m[8]=t*was;m[5]=scale*was
            }
            change(slot+1,model,m,true,was===sink?inView:inside(s,lines,model.bounds,m,pad),v,rules&&earlier,!gain)
          }
          continue
        }
        if(!inView)continue
        v.instances++
        raster.draw(model,m,model.id,v,rules&&later)
      }
    }else{
      const transform=placement(d).elements
      if(d.alternatives&&!inside(s,lines,box(d.alternatives.bounds)))continue
      const on=inside(s,lines,model.bounds,transform,pad)
      if(prior&&d.alternatives){
        const old=selectSurface(d,then,[w,prior.height]).mesh
        if(old!==mesh){
          const previous=models.get(old),id=plants.length/7+index+1
          previous.mask=model.mask
          change(id,previous,transform,true,inside(s,lines,previous.bounds,transform,pad),v)
          change(id,model,transform,false,on,v)
          continue
        }
      }
      if(!on&&d.mask)continue
      v.instances++
      // In the direct path, meshes without an LOD set or instance batch
      // still cost a submission even if wholly outside the main frustum.
      if(on)raster.draw(model,transform,model.id,v)
      else v.offscreen=triangles
    }
    if(diff||!v.instances)continue
    v.triangles=v.instances*triangles;v.vertices=v.instances*vertices;v.draws=1
    v.subpixelOrOutside=v.triangles-v.sampled
    sum(values[model.id],v)
    if(d.mask)sum(foliage,v)
    if(d.alternatives)sum(lod,v)
    sum(direct,v)
  }
  if(diff){
    if(scene.impostors?.length)crownChanges(scene.impostors,reg,cam,prior,lines,diff,change)
    return diff
  }
  const visible=new Uint32Array(values.length)
  for(const id of raster.owner)visible[id]++
  for(let i=1;i<values.length;i++)values[i].pixels=visible[i]
  return {values,w,h,foliage,direct,lod}
}


export const estimate=(scene,reg,s)=>renders(scene,reg,s)

// Keep the current camera and depth buffer fixed. Only the choice of
// representations is taken from the previous submitted frame. The two
// lists of changing objects are tested against the shared background.
export const switches=(scene,reg,s,previous,cache)=>renders(scene,reg,s,previous,cache)

export function sampling(path,count){
  assert(Number.isSafeInteger(count)&&count>=1&&count<=240&&path.length)
  const n=Math.min(count,path.length)
  return Array.from({length:n},(_,i)=>path[Math.floor(path.length*(i+.5)/n)])
}
const average=(row,n)=>Object.fromEntries(keys.map(k=>[k,round(row[k]/n)]))
function errors(rows,key){
  const valid=rows.filter(v=>Number.isFinite(v.reported[key]))
  if(!valid.length)return null
  let measured=0,absolute=0,worst=0
  for(const {reported,model} of valid){
    const d=Math.abs(reported[key]-model[key])
    measured+=reported[key];absolute+=d;worst=Math.max(worst,d)
  }
  return {samples:valid.length,mean:round(measured/valid.length),meanAbs:round(absolute/valid.length),worst,
    absFraction:measured>0?+(absolute/measured).toFixed(6):null}
}
function rowsBy(groups,n){
  return [...groups].map(([key,{bill,peak,at,uniqueFaces,uniqueVertices}])=>({key,...average(bill,n),
    peak,at,uniqueFaces,uniqueVertices})).sort((a,b)=>b.triangles-a.triangles||b.pixels-a.pixels)
}
// Counters come from the captured draw. A comparison replay of a different
// build must not inherit the original take's measured cover as its own.
export function streamed(poses){
  const valid=poses.map(s=>s.cover).filter(c=>c&&[c.triangles,c.draws].every(Number.isFinite))
  if(!valid.length)return null
  const samples=valid.length
  const all=valid.every(c=>[c.stoneTriangles,c.grassTriangles,c.needleTriangles].every(Number.isFinite))
  if(all)for(const c of valid){
    assert.equal(c.triangles,c.stoneTriangles+c.grassTriangles+c.needleTriangles,'Ground counter disagreement')
    assert.equal(c.instances,c.stones+c.grasses+c.needles,'Ground counts disagree')
    if(c.stonePadding!=null){
      assert(Number.isSafeInteger(c.stonePadding)&&c.stonePadding>=0&&c.stonePadding<=c.stones,'Impossible gravel padding')
      assert(Number.isSafeInteger(c.runBytes)&&c.runBytes>=0,'Missing ground index size')
      const detail=(c.stoneTriangles-28*c.stones)/84
      assert(Number.isSafeInteger(detail)&&detail>=0&&detail<=c.stones,'Gravel tier counts disagree')
    }
  }
  const metrics=['triangles','draws','instances','bytes','current','runBytes','stonePadding',
    ...(all?['stones','grasses','needles','stoneTriangles','grassTriangles','needleTriangles']:[])]
  const counters=Object.fromEntries(metrics.filter(k=>valid.every(c=>Number.isFinite(c[k])))
    .map(k=>[k,{mean:round(valid.reduce((s,c)=>s+c[k],0)/samples),peak:Math.max(...valid.map(c=>c[k]))}]))
  return {samples,counters}
}
function receiptWorld(base,receipt){
  if(receipt.delivery?.id)return receipt.delivery.id
  if(!receipt.package)return
  assert(/^[a-f0-9]{20}$/.test(receipt.package))
  const ids=readdirSync(join(base,'browser','packages')).filter(f=>f.endsWith('-'+receipt.package))
  assert.equal(ids.length,1,'Retain the matching browser package')
  return ids[0].slice(0,-receipt.package.length-1)
}
export function captureKey({source,scene,folder,projection,build},extra=[]){
  const signature=['workload','workload-report','footprint','foliage-detail','continuity','lens','solid-view','integration/root-clearance','surface-audit','browser-fit',...extra].map(q=>fileHash(join(tools,q+'.mjs')))
  const art=readdirSync(source).filter(f=>/\.(glb|jpg|png)$/.test(f)).sort().map(f=>[f,fileHash(join(source,f))])
  return stamp([signature,projection,build,scene,fileHash(join(folder,'plants.bin')),art])
}
// Films keep their camera clock in motion.json. Counters live beside it,
// in the source receipt. Reject an unrelated take with the same length.
export function filmCounters(dir,receipt,trip){
  const file=join(dir,receipt.package?'receipt.json':'thrum.json')
  assert.equal(fileHash(file),trip.source,'Film counters do not match this recording')
  const rows=receipt.package?receipt.images.map(row=>row.status):json(file).shots
  assert.equal(rows.length,trip.pose.length,'Missing film counters')
  for(const [i,row] of rows.entries()){
    const pose=trip.pose[i]
    assert.equal(pose.submission,receipt.package?row.presented:row.submission,'Different film submission')
    assert.deepEqual(pose.eye,row.eye,'Different film eye')
    assert.deepEqual(pose.at,row.at,'Different film target')
  }
  return rows
}
export async function workload(base,dir,count=17,against){
  const receipt=json(join(dir,'receipt.json'))
  const webImages=receipt.package&&receipt.mode==='inspect'
  const name=webImages?'receipt.json':['motion.json','measure.json','thrum.json'].find(q=>existsSync(join(dir,q)))
  assert(name,'Expected a Thrum walk, film or native stills')
  const source=join(dir,name),trip=webImages?{shots:receipt.images.filter(i=>/^review-/.test(i.name)).map(i=>i.status)}:json(source)
  if(webImages)assert(!receipt.standalone&&!receipt.diagnostic&&!receipt.issues.length&&trip.shots.length,'Use a successful local browser run with review frames')
  const world=trip.world??receiptWorld(base,receipt)
  const ref=retainedScene(base,dir,receipt,world)
  const candidate=against?replayTarget(base,world,against):ref
  const {scene}=candidate
  assert.deepEqual(scene.extent,ref.scene.extent,'Match output extents')
  const percent=receipt.package?json(join(ref.folder,'product.json')).config.percent:undefined
  const poses=name==='motion.json'&&trip.pose&&receipt.mode==='film'?filmCounters(dir,receipt,trip):
    trip.rows??trip.samples??trip.pose??trip.shots
  const path=cameraPath(trip.shots?{samples:poses.length>1?poses:[...poses,...poses]}:trip,ref.scene,percent)
  const selected=sampling(path,trip.shots?Math.min(count,poses.length):count)
  const capture=fileHash(source)
  const poseKey=stamp([scene.extent,selected])
  async function replay(take,baseline){
    // Include the actual meshes, masks and placements. A variant of a
    // recording can share its original projection while changing the bank
    // or forcing a detail band. Never reuse that as a normal benchmark.
    const key=stamp([captureKey(take),take.edition,capture,poseKey,baseline?.key??null])
    const out=join(base,'checks',world,'workload-'+key)
    const cached=existsSync(out)
    await publish(out,async dir=>{
      const summary=await measure(dir,take,poses,selected,world,capture,poseKey,baseline?.summary)
      writeFileSync(join(dir,'report.md'),overview(summary))
      const files=Object.fromEntries(['report.json','report.md','frames.json'].map(f=>[f,fileHash(join(dir,f))]))
      return {key,files}
    })
    return {out,key,cached,summary:json(join(out,'report.json'))}
  }
  const baseline=await replay(ref)
  const {out,cached,summary}=against?await replay(candidate,baseline):baseline
  const {frames,mean,cover,checks,families,delta}=summary
  return {out,report:join(out,'report.md'),cached,frames,mean,cover,checks,change:delta?.mean,
    leaders:families.slice(0,8).map(({key,triangles,pixels,draws})=>({key,triangles,pixels,draws}))}
}

async function measure(dir,take,poses,selected,world,capture,poseKey,before){
  const {folder,projection,scene}=take
  const against=!!before
  const reg=registry(scene,folder,take.source),textures=await reg.inventory()
  const summaries=Array.from({length:3},()=>new Map()),frames=[],total=empty()
  const meshes=[...reg.models.values()]
  for(const s of selected){
    const {w,h,values,direct,foliage,lod}=estimate(scene,reg,s)
    const row=poses[s.frame],d=row.draw
    const model={direct:direct.draws,draws:foliage.draws,instances:foliage.instances,triangles:foliage.triangles,rigid:lod.triangles}
    const reported={direct:d?.directDraws,draws:d?.drawsFoliage??row.draws,instances:d?.geometryFoliage,
      triangles:d?.trianglesFoliage??row.triangles,rigid:d?.rigidLevels?.triangles}
    const observed={coverDraws:row.cover?.draws,coverTriangles:row.cover?.triangles,
      stoneTriangles:row.cover?.stoneTriangles,grassTriangles:row.cover?.grassTriangles,needleTriangles:row.cover?.needleTriangles,
      geometryBytes:d?.geometryBytes??row.geometry,
      impostorDraws:d?.impostorDraws,impostors:d?.impostorPlants}
    const byFamily={}
    for(const [index,groups] of summaries.entries()){
      const batch=new Map()
      for(const m of meshes){
        const id=[m.key,m.key+'/'+m.tier,m.mesh][index]
        if(!groups.has(id))groups.set(id,{peak:0,at:null,uniqueFaces:0,uniqueVertices:0,bill:empty()})
        const r=groups.get(id)
        if(!frames.length){r.uniqueFaces+=m.indices.length/3;r.uniqueVertices+=m.p.length/3}
        if(!batch.has(id))batch.set(id,empty())
        sum(batch.get(id),values[m.id])
      }
      for(const [id,b] of batch){
        const r=groups.get(id)
        if(b.triangles>r.peak){r.peak=b.triangles;r.at=s.frame}
        sum(r.bill,b)
        if(!index){
          sum(total,b)
          byFamily[id]=b
        }
      }
    }
    frames.push({frame:s.frame,w,h,byFamily,model,reported,observed})
  }
  const n=frames.length
  const checks=against?null:Object.fromEntries(Object.keys(frames[0].model).map(key=>[key,errors(frames,key)]))
  const [families,tiers,prototypes]=summaries.map(m=>rowsBy(m,n))
  const note='Main camera estimate at rest using unjittered planes and source cutouts at pixel centres. Includes static, rigid LOD and instanced geometry. Excludes distant impostors, streamed surface details, water, sky, shadows and reflections from visibility. Reported cover and impostor counters are separate. Shared images counted once. Texture bytes include mips, exclude allocation padding. Model comparison reuses the recorded camera and resolution. A request to compare another delivery retains the original counters only for context.'
  const cover=against?null:streamed(selected.map(s=>poses[s.frame]))
  const summary={world,capture,path:poseKey,projection,foliageReplay:scene.foliageReplay??'planar',
    ...(take.edition&&{edition:take.edition}),cover,compared:!!against,frames:n,mean:average(total,n),checks,families,tiers,prototypes,textures,note}
  if(before)summary.delta=compareWork(before,summary)
  save(join(dir,'report.json'),summary)
  save(join(dir,'frames.json'),frames)
  return summary
}

