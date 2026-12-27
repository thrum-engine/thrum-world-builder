import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync} from 'node:fs'
import sharp from 'sharp'
import {Model} from './mesh.mjs'
import {point} from './math.mjs'
import {bladeSpans,crossings} from './crossings.mjs'
import {fitBlades} from './blade-reduce.mjs'
import {broadleaf} from './broadleaf.mjs'
import {salal} from './verge.mjs'
import {growWillow} from './willow.mjs'
import {relax} from './posture.mjs'

const size=96
const mask={data:Buffer.alloc(size*size,255),info:{width:size,height:size,channels:1}}
function plant(change){
  const tree=new Model('salal-3-0'),blade=tree.part('salal'),wood=tree.part('cane')
  for(let k=0;k<2;k++)for(let row=0;row<7;row++)for(let column=0;column<3;column++){
    const t=row/6,x=(column-1)*.025
    const a=blade.vertex(point(x+k,.1*t,0),point(0,0,1),.5+x*10,.87-t*.72)
    if(column&&row)blade.quad(a-4,a-3,a,a-1)
  }
  for(const [x,y,z] of [[3,0,0],[4,0,0],[3,1,0]])wood.vertex(point(x,y,z),point(0,0,1),x,y)
  wood.i.push(0,1,2)
  change?.(blade,21+10)
  return tree
}
test('reduce only spans which preserve crease, attributes and cutout',()=>{
  for(const change of [
    (s,k)=>s.p[3*k+2]+=.001,
    (s,k)=>s.n[3*k+1]+=.11,
    (s,k)=>s.c[4*k]-=23,
    (s,k)=>s.wind[4*k]=5,
    (s,k)=>{s.p[3*k-3]-=.01;s.uv[2*k-2]-=.1}
  ]){
    const model=plant(change)
    const result=fitBlades(model,'salal',mask)
    const s=model.surfaces.salal
    const pairs=Array.from({length:s.i.length/3},(_,i)=>s.i.slice(3*i,3*i+3))
    const [a,b]=bladeSpans(s.count,pairs.reverse().flat())
    assert.equal(a.length,6)
    assert(b.length>=9)
    assert.equal(result.leaves,2)
    assert(result.triangles<result.original)
  }
})
test('real blades keep every insertion and tip and remain clear of the supporting wood',async()=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-blades-'))
  try{
    for(const [kind,fn] of [['willow',growWillow],['salal',salal]]){
      const shape=await broadleaf(dir,kind)
      const alpha=await sharp(join(dir,kind+'.cutout.png')).extractChannel(3).raw().toBuffer({resolveWithObject:true})
      const models=[0,1,2].map(n=>fn(2,n,shape))
      relax(models,kind,alpha)
      const high=models[0],source=high.surfaces[kind]
      const fit=fitBlades(high,kind,alpha),out=high.surfaces[kind]
      const spans=bladeSpans(out.count,out.i)
      assert.equal(spans.length,source.count/21)
      for(const [i,s] of spans.entries()){
        for(const [field,w] of Object.entries({p:3,n:3,uv:2,wind:4,c:4})){
          const from=21*i*w,to=w*s.start
          for(const j of [0,1])assert.deepEqual(
            out[field].slice(to+j*(s.length-3)*w,to+j*(s.length-3)*w+3*w),
            source[field].slice(from+j*18*w,from+j*18*w+3*w))
        }
      }
      assert(fit.triangles<fit.original*.98)
      for(const [k,m] of Object.entries(fit.max))assert(m<=fit.threshold[k]+.000001)
      const audit=crossings(high.parts().map(p=>p.buffers()),new Map([[kind,alpha]]))
      assert.equal(audit.total,fit.leaves)
      assert.equal(audit.pierced,0)
    }
  }finally{rmSync(dir,{recursive:true,force:true})}
})

