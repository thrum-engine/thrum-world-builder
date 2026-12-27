// Hold the camera, simulation and target resolution fixed. Vary only the
// projected size used to decide which foliage to submit. This intentionally
// measures shadows and history too. A repeat at ratio 1 estimates the noise.
import assert from 'node:assert/strict'
import {join,basename} from 'node:path'
import sharp from 'sharp'
import {sequence} from './sway.mjs'
import {publish,fileHash,stamp,tools} from './files.mjs'
const round=x=>Math.round(x*1e5)/1e5

export function response(a,b,w,h){
  assert(Number.isSafeInteger(w)&&w>0&&Number.isSafeInteger(h)&&h>0&&a.length===w*h*3&&b.length===a.length)
  const diff=Buffer.alloc(w*h),threshold=8
  let sum=0,count=0,large=0,peak=0,where=[0,0]
  const side=32,n=Math.ceil(w/side),blocks=new Uint16Array(n*Math.ceil(h/side))
  for(let i=0;i<diff.length;i++){
    const j=i*3,change=Math.max(Math.abs(a[j]-b[j]),Math.abs(a[j+1]-b[j+1]),Math.abs(a[j+2]-b[j+2]))
    sum+=change
    diff[i]=Math.min(255,change*6)
    if(change<threshold)continue
    count++
    if(change>=24)large++
    const x=(i%w)>>5,y=Math.floor(i/w)>>5
    const block=++blocks[x+n*y]
    if(block>peak){peak=block;where=[side*x,side*y]}
  }
  return {diff,stats:{pixels:w*h,threshold,count,large,mean:round(sum/(w*h)),percent:round(100*count/(w*h)),peak,where}}
}
export async function detailResponse(base,a,b){
  const A=sequence(base,a,'detail'),B=sequence(base,b,'detail')
  assert.deepEqual(A.identity,B.identity,'Match engine, settings, assets and target')
  assert.equal(A.settings,B.settings,'Only detailProbe.ratio may change')
  assert.equal(A.frames.length,B.frames.length)
  const {world}=A.identity
  const hash=stamp([fileHash(join(tools,'detail-response.mjs')),fileHash(join(tools,'sway.mjs')),
    A.identity,A.settings,...[A,B].map(s=>[s.probe,s.frames.map(f=>[f.time,f.hash])])])
  const path=join(base,'checks',world,'response-'+hash)
  const data=await publish(path,async out=>{
    const files={},results=[]
    for(const [i,left] of A.frames.entries()){
      const right=B.frames[i]
      for(const field of ['eye','at','fov'])assert.deepEqual(left[field],right[field])
      assert.equal(left.submission,right.submission,'Align temporal samples')
      assert(Math.abs(left.time-right.time)<1e-5,'Keep simulation times fixed')
      const [s,t]=await Promise.all([[a,left],[b,right]].map(([d,p])=>
        sharp(join(d,p.file)).removeAlpha().toColourspace('srgb').raw().toBuffer({resolveWithObject:true})))
      assert.equal(s.info.width,t.info.width)
      assert.equal(s.info.height,t.info.height)
      const {width,height}=s.info
      const {diff,stats}=response(s.data,t.data,width,height)
      const name='difference-'+String(i).padStart(3,'0')+'.png'
      await sharp(diff,{raw:{width,height,channels:1}}).png().toFile(join(out,name))
      files[name]=fileHash(join(out,name))
      results.push({name,first:left.file,second:right.file,hashes:[left.hash,right.hash],...stats})
    }
    return {...A.identity,method:'Absolute largest change per RGB pixel on a 0–255 scale. Count at 8 levels, large at 24, peak in a 32 px tile. Difference images use 6× gain. Includes indirect changes. Does not measure all sources of popping.',
      families:A.probe.families,ratios:[A.probe.ratio,B.probe.ratio],sources:[basename(a),basename(b)],results,files}
  })
  return {path,world,renderer:data.renderer,ratios:data.ratios,metrics:data.results.map(({count,large,mean,peak})=>({count,large,mean,peak}))}
}
