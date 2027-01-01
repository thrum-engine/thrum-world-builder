import {trailEdge} from './layout.mjs'
// The contract is metres, Y up. Rows run from small Z to large Z with X
// varying fastest. A raw survey is the game's geometry, never a guide to
// reconstruct or smooth. Erosion and relief are opt-in before delivery.
import {join,resolve} from 'node:path'
import {readFileSync,writeFileSync} from 'node:fs'
import {endianness} from 'node:os'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {build,section as slice,sample} from '../world/terrain.mjs'
import {clamp,ramp} from './math.mjs'
import {publish,save,sha,tools,fileHash,stamp} from './files.mjs'
import {publishGeomaps} from './geomaps.mjs'
export {sample}

export function section(world,z){
  const row=slice(world,z)
  if(world.river.enabled===false)row.stage=world.river.datum
  else if(world.river.datum)row.stage+=world.river.datum
  return row
}
export function attach(spec,world,base){
  assert(endianness()==='LE','Provide a little-endian host for the binary game data')
  const {width:w,length:l,step,origin:[ax,az]}=world.grid
  assert(step===1&&[w,l].every(n=>Number.isSafeInteger(n)&&n>=8&&n<=2048),'Expected 8–2048 one-metre intervals per side')
  assert(Number.isFinite(ax+az)&&Number.isSafeInteger(world.seed))
  assert(world.river?.datum===undefined||Number.isFinite(world.river.datum),'Expected a finite river datum')
  if(!spec.surface)return
  const {file,sha256,detail=false}=spec.surface
  assert(typeof detail==='boolean'&&typeof file==='string'&&file.length,'Supply surface.file and optional detail flag')
  const n=(w+1)*(l+1),data=readFileSync(resolve(base,file))
  assert.equal(data.byteLength,4*n,'Expected '+n+' little-endian float32 elevations')
  const hash=sha(data)
  if(sha256)assert.equal(hash,sha256,'Game terrain has changed. Check the source revision.')
  const h=new Float32Array(data.buffer,data.byteOffset,n)
  let min=Infinity,max=-Infinity
  for(const height of h){
    assert(Number.isFinite(height),'The survey contains a missing or infinite height')
    min=Math.min(min,height);max=Math.max(max,height)
  }
  spec.surface={file,sha256:hash,detail}
  spec.ground.locked=!detail
  if(!world.river||world.river.enabled===false){
    world.river={enabled:false,datum:min-2.5,width:0,depth:0,fall:0,course:[[az,ax+w/2],[az+l,ax+w/2]]}
  }else{
    const {course,width,fall}=world.river
    assert(width>0&&Number.isFinite(width)&&Number.isFinite(fall)&&Array.isArray(course)&&course.length>1&&
      course.every((p,i)=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)&&(!i||p[0]>course[i-1][0]))&&
      course[0][0]<=az&&course.at(-1)[0]>=az+l,'Expected finite river width, fall and ordered [z,x] knots spanning the survey')
  }
  assert(!world.edits?.some(e=>e.raise),'Shape the source elevation field before importing it')
  return {h,min,max}
}
export function survey(world,input){
  if(!input){
    const data=build(world)
    // The procedural fixture is relative to zero. A game datum shifts
    // both surfaces together. Imported heights are already absolute.
    if(world.river.datum&&world.river.enabled!==false){
      for(const row of data.rows)row.stage+=world.river.datum
      for(let i=0;i<data.h.length;i++)data.h[i]+=world.river.datum
    }
    return data
  }
  const {h}=input
  const {width,length,origin:[ax,az]}=world.grid
  const nx=width+1,nz=length+1,rows=[],surface=new Uint32Array(nx*nz)
  for(let j=0;j<nz;j++){
    const row=section(world,az+j)
    rows.push(row)
    for(let i=0;i<nx;i++){
      const p=i+nx*j,shore=h[p]-row.stage
      const slope=Math.hypot(h[p+(i<width?1:0)]-h[p-(i?1:0)],h[p+(j<length?nx:0)]-h[p-(j?nx:0)])*.5
      const path=trailEdge(world,row,ax+i,az+j,true)
      const role=path<0?0:shore<.7?2:slope>.94?3:1
      const mask=role===1?ramp(.7,1.52,shore)*ramp(0,2,path)*ramp(1,.5,slope):0
      surface[p]=role|Math.round(255*mask)<<8|[8,11,18,24][role]<<16
    }
  }
  return {h,nx,nz,rows,surface,substrate:input.substrate,fields:input.fields,sinks:input.erosionReport?.sinks,
    hydrologyReport:input.hydrologyReport,weatherReport:input.weatherReport}
}

// A terrain-only output is useful to any game with its own ecosystem.
export async function publishSurvey(out,world,input){
  const {views,name,...region}=world
  const key='terrain-'+stamp([region,input?.geology,input?.relief,input?.erosionReport,input?.hydrologyReport,input?.weatherReport,input?.settlementReport,fileHash(join(tools,'geomaps.mjs')),input&&sha(Buffer.from(input.h.buffer,input.h.byteOffset,input.h.byteLength)),
    fileHash(join(tools,'survey.mjs')),fileHash(join(tools,'layout.mjs')),fileHash(join(tools,'../world/terrain.mjs')),fileHash(join(tools,'math.mjs')),sharp.versions,process.version])
  const dir=join(out,key)
  const report=await publish(dir,async path=>{
    const data=survey(world,input),{h,surface,nx,nz,rows}=data
    writeFileSync(join(path,'heights.f32'),Buffer.from(h.buffer,h.byteOffset,h.byteLength))
    writeFileSync(join(path,'surface.u32'),Buffer.from(surface.buffer))
    const color=Buffer.alloc(nx*nz*3)
    let low=Infinity,high=-Infinity
    for(let j=0,k=0;j<nz;j++)for(let i=0;i<nx;i++,k++){
      low=Math.min(low,h[k]);high=Math.max(high,h[k])
      const a=h[k-(i?1:0)]-h[k+(i<nx-1?1:0)]
      const b=h[k-(j?nx:0)]-h[k+(j<nz-1?nx:0)]
      const f=clamp((1.05-.73*a-.48*b)/Math.hypot(a,b,2),0,1)
      const palette=h[k]<rows[j].stage?[62,113,139]:[[228,197,143],[139,167,133],[202,189,155],[176,174,166]][surface[k]&255]
      for(let t=0;t<3;t++)color[k*3+t]=Math.round(palette[t]*(.39+.81*f))
    }
    await sharp(color,{raw:{width:nx,height:nz,channels:3}}).png().toFile(join(path,'relief.png'))
    const plates=await publishGeomaps(path,world,data)
    save(join(path,'survey.json'),{region,format:'f32le',nx,nz,units:'metres',up:'+Y',order:'X then Z',diagonal:'00-11',low,high,
      source:input?.erosionReport?.eroded?'eroded':input?.relief?'shoals':input?.geology?'stratified':input?'imported':'generated',
      geology:input?.geology,shallows:input?.relief,erosion:input?.erosionReport,hydrology:input?.hydrologyReport,weather:input?.weatherReport,settlement:input?.settlementReport})
    const files=Object.fromEntries(['heights.f32','surface.u32','survey.json','relief.png',...plates].map(f=>[f,fileHash(join(path,f))]))
    return {key,nx,nz,low,high,heights:files['heights.f32'],files}
  })
  return {dir,report}
}
