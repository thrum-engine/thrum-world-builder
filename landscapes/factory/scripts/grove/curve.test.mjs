import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,rmSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {point} from './math.mjs'
import {stations,fitPair} from './curve.mjs'
import {bladeAtlas,sward} from './sward.mjs'
import {topology} from './topology.mjs'

test('straight paths reduce to endpoints, except for mandatory attachment and width stations',()=>{
  const stem=Array.from({length:13},(_,i)=>point(0,i,0))
  const options={turn:.1,distance:.001}
  assert.deepEqual(stations([stem],options),[0,12])
  assert.deepEqual(stations([stem],{...options,pins:[4,8]}),[0,4,8,12])
  assert.equal(stations([stem],{...options,maxSpan:.25}).length,5)
  const flare=stem.map((v,i)=>point(i===7?1:.1,v.y,0))
  assert.deepEqual(stations([stem,flare],options),[0,6,7,8,12])
  assert.throws(()=>stations([stem,[]],options),/matching/)
})
test('rail error stays bounded through an arc, kinks and a change of direction',()=>{
  const p=Array.from({length:49},(_,i)=>point(Math.cos(i*.076),Math.sin(i*.076),.06*Math.sin(i*.43)))
  const options={distance:.009,turn:.145}
  const keep=stations([p],options)
  assert(keep.length>8&&keep.length<32)
  for(let i=1;i<keep.length;i++){
    const a=keep[i-1],b=keep[i]
    const axis=p[b].clone().sub(p[a]).normalize()
    for(let k=a+1;k<=b;k++){
      const leg=p[k].clone().sub(p[k-1]),pt=p[k].clone().sub(p[a])
      assert(axis.angleTo(leg)<=options.turn+1e-8)
      assert(pt.cross(axis).length()<=options.distance+1e-8)
    }
  }
  assert.deepEqual(stations([[point(0,0,0),point(1,0,0),point(.8,0,0)]],{turn:1.55,distance:3}),[0,1,2])
})
test('the six authored specimens drive anchored tapered grass at both mesh distances',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-sedge-'))
  t.after(()=>rmSync(dir,{recursive:true}))
  const chart=await bladeAtlas(dir)
  assert.equal(new Set(chart).size,6)
  assert(chart.every(s=>s.height>12*s.width&&s.profile(.91).width<s.profile(.43).width))
  let near=0
  for(let i=3;i<=8;i++){
    const [high,low]=[0,1].map(l=>sward(i,l,chart))
    const [a,b]=[high,low].map(m=>topology({parts:m.parts().map(p=>p.buffers())}))
    assert.equal(a.degenerate+a.uvZero+a.shading.opposing+b.degenerate+b.uvZero+b.shading.opposing,0)
    assert(b.triangles<a.triangles*.28)
    near+=a.triangles
    // Every blade terminates at the same point and keeps
    // the same wind phase when vertex density changes.
    function points(m){
      const {uv,p,wind}=m.part('culm'),tips=new Set()
      for(let j=0;j<p.length/3;j++)if(Math.abs(uv[j*2+1]-12/512)<1e-6){
        tips.add([...p.slice(j*3,j*3+3),...wind.slice(j*4,j*4+4)].join('/'))
      }
      return tips
    }
    const original=points(high),simplified=points(low)
    assert(original.size>16)
    assert.deepEqual(simplified,original,'Every blade has to survive at the same place')
    if(i===4||i===7){
      const awns=m=>{
        const {p,uv,wind}=m.part('blade'),tips=[]
        for(let j=0;j<p.length/3;j++)if(uv[j*2+1]===0&&uv[j*2]===.578){
          tips.push([...p.slice(j*3,j*3+3),...wind.slice(j*4,j*4+4)])
        }
        return tips
      }
      assert.equal(awns(high).length,i===4?36:48)
      assert.deepEqual(awns(high),awns(low))
    }
  }
  assert(near<5634)
})


test('joint fitting follows both edges while preserving the insertion and the point',()=>{
  const keys=[0,5,10]
  const guides=[-1,1].map(s=>Array.from({length:11},(_,i)=>
    point(i*.1,s*.016*(1-i*.1),.01*i*(10-i))))
  const fixed=fitPair(guides,keys,0),fit=fitPair(guides,keys)
  for(const i of [0,10])assert.deepEqual(fit.get(i),fixed.get(i))
  for(let side=0;side<2;side++){
    function error(knots){
      let sum=0
      for(const [i,p] of guides[side].entries()){
        const a=i<5?0:5
        const interp=knots.get(a)[side].clone().lerp(knots.get(a+5)[side],(i-a)/5)
        sum+=p.distanceToSquared(interp)
      }
      return sum
    }
    assert(error(fit)<error(fixed))
  }
  assert.throws(()=>fitPair(guides,[0,0,10]))
  assert.throws(()=>fitPair(guides,[0,5,10],-1))
})

