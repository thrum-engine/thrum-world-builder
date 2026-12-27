import {join} from 'node:path'
import {constants,copyFileSync,mkdirSync,writeFileSync,readFileSync} from 'node:fs'
import {endianness} from 'node:os'
import assert from 'node:assert/strict'
import {fileHash,save,verify,json} from './files.mjs'
import {instanceKey} from './probe.mjs'
import {sample} from '../world/terrain.mjs'
import {refined} from '../../viewers/grove/relief.js'
import {rotation} from './read.mjs'
import {cellKey} from './pages.mjs'

export function record(p){
  return {id:p.id,u64:p.key,prototype:p.asset,translation:[p.x,p.y,p.z],
    rotation:rotation(p),scale:p.scale,tone:p.tone,range:p.range}
}

// A portable page index. Package verified originals with relative paths. The
// standalone sample never has to resolve a sibling project or a vendor URL.
export function packageWorld(source,dir){
  const {scene,area,descriptor}=source
  const into=join(dir,'world')
  mkdirSync(into,{recursive:true})
  const {files,key}=verify(area)
  assert.equal(key,descriptor.area)
  const list=['heights.f32','surface.u32','habitat.rgba','placements.bin','placement-ids.json','manifest.json',
    ...Object.values(scene.layout.index).map(p=>p.file)]
  const digests={}
  for(const name of list){
    const dest=join(into,name)
    copyFileSync(join(area,name),dest,constants.COPYFILE_FICLONE)
    digests[name]=fileHash(dest)
    assert.equal(digests[name],files[name])
  }
  const doc={schema:1,game:scene.game,grid:scene.world.grid,origin:scene.world.grid.origin,units:'metres',up:'+Y',
    descriptor,step:scene.ground.step,area:'manifest.json',placementStride:40,encoding:'GRV2',ids:'SHA-256 first 8 bytes as u64 LE decimal',
    count:source.siteReport.instances,protected:scene.protected||[],files:digests}
  save(join(into,'index.json'),doc)
  return {file:'world/index.json',sha256:fileHash(join(into,'index.json')),count:doc.count,pages:list.length-6}
}

// The proposed Thrum terrain exchange uses one continuous refinement patch
// for contiguous relief. Page boundaries are storage boundaries. Only the
// outer perimeter meets the original field. Interior heights are left intact.
export function refinement(source,dir){
  const {scene:{world,layout,ground},data}=source
  const {origin:[x0,z0],step}=world.grid
  const factor=step/ground.step
  assert(endianness()==='LE'&&[2,4].includes(factor),'Thrum trial needs little-endian 2x or 4x refinement')
  const nx=(data.nx-1)*factor+1,nz=(data.nz-1)*factor+1
  const heights=new Float32Array(nx*nz)
  let written=0
  for(let j=0;j<layout.rows;j++)for(let i=0;i<layout.columns;i++){
    const tile=source.detail.page(cellKey(i,j)),{nx:w,nz:l,x,z}=tile.meta
    const a=(x-x0)/ground.step,b=(z-z0)/ground.step
    const cols=w-3+Number(i===layout.columns-1),rows=l-3+Number(j===layout.rows-1)
    for(let k=0;k<rows;k++){
      const lo=w*(k+1)+1
      heights.set(tile.heights.subarray(lo,lo+cols),a+(k+b)*nx)
      written+=cols
    }
  }
  assert.equal(written,nx*nz)
  const file='patch.f32',dest=join(dir,file)
  writeFileSync(dest,new Uint8Array(heights.buffer))
  const raw=readFileSync(dest)
  assert.equal(raw.length,4*nx*nz)
  const actual=new Float32Array(raw.buffer,raw.byteOffset,nx*nz)
  let perimeter=0,maxDelta=0,changed=0
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
    const h=actual[i+j*nx]
    assert(Number.isFinite(h))
    const y=sample(data,world,x0+i*ground.step,z0+j*ground.step)
    const delta=Math.abs(h-Math.fround(y))
    if(i===0||j===0||i===nx-1||j===nz-1){
      assert.equal(delta,0,'Irregular patch boundary at '+[i,j]);perimeter++
    }
    maxDelta=Math.max(maxDelta,delta)
    if(delta>0)changed++
  }
  assert.equal(perimeter,2*(nx+nz-2))
  const locked=!!json(join(source.site,'inputs.json')).spec.ground.locked
  if(locked)assert.equal(changed,0,'A locked survey acquired relief')
  // An unmodified survey, including a flat game-owned plane, is valid.
  const merged=refined(()=>NaN,{origin:[x0,z0],step:ground.step,nx,nz},actual)
  let probes=0,disagreement=0
  const bucket=p=>Math.floor((p.z-z0)/layout.size)*layout.columns+Math.floor((p.x-x0)/layout.size)
  for(const v of [...source.instances,...source.scene.views].sort((a,b)=>bucket(a)-bucket(b))){
    if(v.x<x0||v.z<z0||v.x>x0+world.grid.width||v.z>z0+world.grid.length)continue
    disagreement=Math.max(disagreement,Math.abs(merged(v.x,v.z)-source.ground(v.x,v.z)))
    probes++
  }
  assert(disagreement<.00001,'Exported and sampled ground disagree')
  const info={purpose:'WP83–84 proposed input, separate from the unchanged first terrain fixture',
    base:{file:'heights.f32',sha256:fileHash(join(dir,'heights.f32')),classes:'surface.u32'},
    diagonal:'00-11',order:'x-fastest then +Z',encoding:'f32 little-endian, absolute metres +Y',
    patches:[{minCell:[0,0],cellCount:[data.nx-1,data.nz-1],factor,nx,nz,file,sha256:fileHash(dest)}],
    verification:{perimeter,changed,maxDelta,probes,disagreement,locked}}
  assert.equal(info.base.sha256,source.siteReport.heights)
  save(join(dir,'terrain.json'),info)
  return {file:'world/terrain.json',sha256:fileHash(join(dir,'terrain.json')),verification:info.verification}
}

export function lifecycle(source){
  const {state,protected:keep=[],game}=source.scene
  const result={protected:keep.map(id=>({id,u64:instanceKey(id)})),worldBox:'[minX,maxX) [minZ,maxZ)',
    selector:'root',includeAttachments:true,player:game?.player}
  // The placement sample includes the horizon and a small set of pages.
  // A protected ground plant can belong to any page of the full world.
  // Verify its actual record without adding it to the sample or horizon.
  const missing=new Set(keep)
  if(missing.size)for(const p of source.instances)missing.delete(p.id)
  if(missing.size)for(const key of Object.keys(source.scene.layout.index)){
    const tile=source.detail.page(key)
    for(let i=0;i<tile.meta.ids.length;i++){
      const id=tile.meta.ids[i]
      if(!missing.has(id))continue
      const [p]=tile.records(source.scene.stream.names,i,1)
      assert.equal(p.key,instanceKey(id),'Protected placement identity changed '+id)
      missing.delete(id)
    }
    if(!missing.size)break
  }
  assert(!missing.size,'Missing protected object '+missing.values().next().value)
  if(!state)return result
  const {id,log}=state,p=source.instances.find(v=>v.id===id),body=source.scene.solids.find(v=>v.id===id)
  assert(p&&body&&!keep.includes(id),'Missing editable root '+id)
  const stump={...p,asset:state.stump,scale:[state.scale,state.scale,state.scale]}
  result.cut={restore:'explicit undo',standing:{placement:record(p),body},
    stump:{placement:record(stump),body:{id,asset:state.stump,x:p.x,z:p.z,radius:state.radius}},
    log:{placement:record(state.replacement),body:{id:log.id,x:log.start[0],z:log.start[1],
      endX:log.end[0],endZ:log.end[1],radius:log.radius}},
    child:'roots/'+id,probes:state.probes||[]}
  return result
}

