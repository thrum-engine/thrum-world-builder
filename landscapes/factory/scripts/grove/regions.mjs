// Reuse a group only if its full input footprint matches. The climate,
// competition, terrain guard samples and long obstacles all cross page seams.
import {join} from 'node:path'
import {existsSync,copyFileSync,constants} from 'node:fs'
import {createHash} from 'node:crypto'
import {json,sha,verify} from './files.mjs'
import assert from 'node:assert/strict'
const digest=data=>sha(JSON.stringify(data))
export function previous(out,id){
  const file=join(out,id+'.json')
  if(!existsSync(file))return
  const head=json(file)
  assert.equal(head.id,id)
  assert(/^area-[a-f0-9]{20}$/.test(head.area))
  const area=join(out,head.area)
  if(!existsSync(join(area,'regions.json')))return
  verify(area)
  const {layout}=json(join(area,'manifest.json'))
  return {area,layout,regions:json(join(area,'regions.json'))}
}
export function regionInputs(input,stand,blocks,keys){
  // Weathering is local here. The resulting elevations and habitat bytes
  // below own the page key, not another district's field hashes.
  const {decisions,zones=[],corridor,shallows=[],erosion,streets,...rest}=input.recipe
  const {paths=[],features=[],...survey}=input.survey
  const common=digest({...input,survey,recipe:rest,keys})
  const {meta:{origin:[x0,z0],step,nx,nz},buffer}=stand.context
  const climate=Buffer.from(buffer.buffer,buffer.byteOffset,buffer.byteLength)
  // Decisions are expressed in the surviving major list, obstacles and
  // canopy shade. Include fine-only zones even when no major plant changed.
  for(const block of blocks){
    const {rect,major}=block,[l,t,r,b]=rect
    const pad=16
    const intersects=(x,z,a=x,c=z,d=0)=>Math.max(x,a)+d>=l-pad&&Math.min(x,a)-d<=r+pad&&Math.max(z,c)+d>=t-pad&&Math.min(z,c)-d<=b+pad
    const local=zones.filter(zone=>{
      if(zone.center)return intersects(...zone.center,...zone.center,zone.radius)
      return zone.path.some(([x,z],i,p)=>i>0&&intersects(x,z,...p[i-1],zone.radius))
    })
    // Surface paint and population exclusions can change even on flat ground.
    for(const f of [...paths,...features]){
      if(f.kind==='walkway'&&f.path){
        const path=paths.find(p=>p.id===f.path)
        if(path.points.some(([x,z],i,p)=>i>0&&intersects(x,z,...p[i-1],f.width)))local.push(f)
        continue
      }
      // The exact post and rail sweeps, including bends, gate positions
      // and route offsets, are in stand.solids below. Paint is site-only.
      if(f.kind==='line')continue
      const radius=(f.size?Math.hypot(...f.size)/2:f.radius??f.width/2)+
        (f.shoulder??f.feather??4)+(f.kind==='embed'?(f.entry?.depth??0)+2:0)
      if(f.center?intersects(...f.center,...f.center,radius):
        f.points.some(([x,z],i,p)=>i>0&&intersects(x,z,...p[i-1],radius)))local.push(f)
    }
    const solids=stand.solids.filter(p=>intersects(p.x,p.z,p.endX,p.endZ,p.radius))
    const hash=createHash('sha256')
    hash.update(JSON.stringify([common,rect,major,solids,local]))
    // A pad can affect the far shoulder of a crossing road well beyond
    // either feature's bounds. Hash the resulting survey under the halo.
    if(stand.terrain){
      const {h,nx,nz}=stand.terrain,[ax,az]=survey.grid.origin
      const start=Math.max(0,Math.floor(l-pad-ax)),end=Math.min(nx,Math.ceil(r+pad-ax)+1)
      for(let j=Math.max(0,Math.floor(t-pad-az));j<=Math.min(nz-1,Math.ceil(b+pad-az));j++)
        hash.update(h.subarray(nx*j+start,nx*j+end))
    }
    // Each sill carries a digest of its exact changed terrain samples.
    // Neighbours outside its influence still reuse the same keyed pages.
    for(const entry of shallows)if(intersects(...entry.bounds))hash.update(entry.samples)
    if(corridor)hash.update(stand.works.local(l,t,r,b))
    const min=Math.max(0,Math.floor((l-pad-x0)/step)),max=Math.min(nx,Math.ceil((r+pad-x0)/step)+1)
    for(let i=Math.max(0,Math.floor((t-pad-z0)/step));i<=Math.min(nz-1,Math.ceil((b+pad-z0)/step));i++){
      const a=4*(i*nx+min),b=4*(i*nx+max)
      hash.update(climate.subarray(a,b))
      hash.update(stand.context.land.buffer.subarray(a,b))
    }
    block.hash=hash.digest('hex')
  }
}
export function restore(old,block,dir,results){
  const prev=old?.regions[block.keys[0]]
  if(!prev||prev.hash!==block.hash)return
  for(const key of block.keys){
    const page=old.layout.index[key]
    assert.equal(page.file,'page-'+key+'.gz')
    copyFileSync(join(old.area,page.file),join(dir,page.file),constants.COPYFILE_FICLONE|constants.COPYFILE_EXCL)
    if(prev.bed?.[key]?.delta){
      const file='bed-'+key+'.gz'
      copyFileSync(join(old.area,file),join(dir,file),constants.COPYFILE_FICLONE|constants.COPYFILE_EXCL)
    }
    results.set(key,page)
  }
  return prev
}
