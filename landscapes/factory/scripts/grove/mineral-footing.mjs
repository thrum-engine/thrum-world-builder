// Store the mineral surface before any tree mounds. Cliff ledges, scree fans
// and future exposed strata can sample places far outside a known boulder.
// Keep an exact bitwise change page in the build cache. Identical samples are
// zeroes, untouched pages need no file, and the player never loads this data.
import {join} from 'node:path'
import {readFileSync,writeFileSync} from 'node:fs'
import {gzipSync,gunzipSync} from 'node:zlib'
import assert from 'node:assert/strict'
import {fileHash,json,sha} from './files.mjs'
import {cellAt,cellKey} from './pages.mjs'
import {refined} from '../../viewers/grove/relief.js'
import {clamp} from './math.mjs'

const bytes=v=>Buffer.from(v.buffer,v.byteOffset,v.byteLength)
const words=v=>new Uint32Array(v.buffer,v.byteOffset,v.byteLength/4)

export function recordBed(dir,key,base,later){
  assert.equal(base.length,later.length)
  const before=words(base),after=words(later),delta=new Uint32Array(before.length)
  const digest=sha(bytes(before))
  let changed=0
  for(let i=0;i<before.length;i++){
    delta[i]=before[i]^after[i]
    if(delta[i])changed++
  }
  if(!changed)return {digest}
  const data=gzipSync(bytes(delta),{level:3})
  writeFileSync(join(dir,'bed-'+key+'.gz'),data)
  return {digest,changed,bytes:data.length,delta:sha(data)}
}

export function readBed(dir,key,entry,heights){
  if(!entry.delta){
    assert.equal(sha(bytes(heights)),entry.digest,'Missing mineral bed correction '+key)
    return heights
  }
  const data=readFileSync(join(dir,'bed-'+key+'.gz'))
  assert.equal(sha(data),entry.delta,'Changed mineral bed '+key)
  const raw=gunzipSync(data,{maxOutputLength:heights.byteLength})
  assert.equal(raw.length,heights.byteLength)
  const original=heights.slice(),out=words(original),delta=words(raw)
  for(let i=0;i<out.length;i++)out[i]^=delta[i]
  assert.equal(sha(bytes(original)),entry.digest,'Mismatched surface and mineral bed '+key)
  return original
}

// Retain the reader for existing sparse, footprint-only contact maps.
export function restoredBed({origin:[ox,oz],step,nx,nz},changes,surface){
  if(!changes.length)return surface
  const cache=new Map(changes)
  assert.equal(cache.size,changes.length,'Duplicate bed vertex')
  const read=(i,j)=>cache.get(i+j*nx)??surface(ox+i*step,oz+j*step)
  return (x,z)=>{
    const a=(x-ox)/step,b=(z-oz)/step
    if(a<0||b<0||a>nx-1||b>nz-1)return surface(x,z)
    const i=clamp(Math.floor(a),0,nx-2),j=clamp(Math.floor(b),0,nz-2),u=a-i,v=b-j
    return read(i,j)*(1-Math.max(u,v))+read(i+1,j+1)*Math.min(u,v)
      +(u>v?read(i+1,j):read(i,j+1))*Math.abs(u-v)
  }
}

export function mineralFooting({area,scene:{ground,layout},detail,ground:surface}){
  const rule=ground.formation
  if(!rule?.contact)return
  const ids=join(area,'formation-ids.json'),bed=join(area,'mineral-bed.json')
  assert(fileHash(ids)===rule.ids&&fileHash(bed)===rule.contact,'Changed mineral support data')
  const included=new Set(json(ids)),index=json(bed)
  assert.equal(included.size,rule.count,'Missing mineral IDs')
  if(Array.isArray(index))return {ids:included,height:restoredBed(ground,index,surface)}
  assert.equal(index.schema,1,'Unknown mineral bed index')
  const samples=new WeakMap()
  function height(x,z){
    const key=cellKey(...cellAt(layout,x,z)),page=detail.page(key)
    let sample=samples.get(page)
    if(!sample){
      const entry=index.pages[key]
      assert(entry,'Missing mineral bed '+key)
      const h=readBed(area,key,entry,page.heights)
      sample=refined(surface,page.meta,h)
      samples.set(page,sample)
    }
    return sample(x,z)
  }
  return {ids:included,height}
}

