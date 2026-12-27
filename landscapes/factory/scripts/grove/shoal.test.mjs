import test from 'node:test'
import assert from 'node:assert/strict'
import {shoals,armour,exposedSize} from './shoal.mjs'
import {balance,current} from './current.mjs'
import {obstructions} from './wake.mjs'
import {floorAt} from './reach.mjs'
const nx=69,nz=99,x0=-34,z0=-49
const world={seed:131,grid:{origin:[x0,z0],step:1},river:{width:31,fall:.003}}
function bowl(){
  const rows=Array.from({length:nz},(_,j)=>({stage:-(j+z0)*world.river.fall,center:1.4*Math.sin(j/9)}))
  const h=Float32Array.from({length:nx*nz},(_,k)=>{
    const {stage,center}=rows[Math.floor(k/nx)]
    return stage-Math.max(-1,2.4*(1-((x0+k%nx-center)/15)**2))
  })
  return {h,nx,nz,rows}
}
const requests=[{id:'riffle',between:[-30,30]}]
test('deposit in a generated channel, preserve edited ground and leave shallows for the character',()=>{
  const base=bowl(),before=base.h.slice()
  const a=shoals(world,base,requests),b=shoals(world,base,requests)
  assert.deepEqual(a,b);assert.deepEqual(before,base.h)
  assert.deepEqual(a.substrate.h,before)
  assert.equal(a.substrate.nx,nx);assert.equal(a.substrate.nz,nz)
  const {relief:{edits:[p]}}=a
  assert(p.exposedSamples>0&&p.minRetainedCapacity>=.36)
  const [l,t,r,d]=p.bounds
  let count=0
  for(let k=0;k<a.h.length;k++)if(before[k]!==a.h[k]){
    const x=x0+k%nx,z=z0+Math.floor(k/nx)
    assert(x>=l&&x<=r&&z>=t&&z<=d)
    assert(a.h[k]>before[k]);count++
  }
  assert.equal(count,p.changedSamples)
  assert.throws(()=>shoals(world,base,requests,{wadingDepth:0}),/wading/)
  assert.throws(()=>shoals({...world,edits:[{x:0,z:0,radius:100}]},base,requests),/credible/)
  assert.throws(()=>shoals(world,base,[...requests,...requests]),/distinct/)
  const grain=()=>{
    const terrain={origin:[x0,z0],size:[nx,nz],step:1}
    const height=(x,z)=>floorAt(terrain,a.h,x,z)
    const bank=(x,z)=>{
      const dx=height(x+.5,z)-height(x-.5,z),dz=height(x,z+.5)-height(x,z-.5)
      const y=height(x,z)
      return {y,dy:y+.003*z,dx,dz,slope:Math.hypot(dx,dz)}
    }
    return armour(world,[p],{coarse:1.3},{bank,allowed:()=>1,occupied:()=>false,rock:()=>true})
  }
  const stones=grain()
  assert(stones.length>1)
  assert.deepEqual(stones,grain())
  for(const [i,s] of stones.entries())for(const other of stones.slice(0,i))
    assert(Math.hypot(other.x-s.x,other.z-s.z)>=.97*(s.size+other.size))
})

test('retain cross-section discharge through a pinch and the wake behind boulders',()=>{
  const chart=new Float32Array(nx*nz*4)
  for(let i=0;i<nx*nz;i++){
    const x=x0+i%nx,z=z0+Math.floor(i/nx)
    const half=7+4*Math.abs(Math.sin(z*.09))
    chart[4*i]=Math.min(3,1.33*((x/half)**2-1))
  }
  const s=current(chart,nx,nz,1,{speed:.83,width:22,depth:2.1})
  assert(s.peakMs>1.78*.83)
  const wake=obstructions(chart,nx,nz,1,[x0,z0],[{asset:'rock-1',x:1,z:0,radius:.9}])
  assert(wake.stones)
  const flow=balance(chart,nx,nz,1,s.targetM3s,2)
  assert.equal(flow.limitedRows,0)
  assert(flow.maxErrorM3s<.00001)
  assert.equal(flow.closedRows,nz-4)
  for(let i=0;i<chart.length;i+=4){
    assert(Number.isFinite(chart[i+2]+chart[i+3]))
    assert(Math.max(Math.abs(chart[i+2]),Math.abs(chart[i+3]))<=2.5)
    if(chart[i]>=0)assert(!chart[i+2]&&!chart[i+3])
  }
})
test('flag an undersized river section without manufacturing flow, including a stationary lake',()=>{
  const a=new Float32Array(24)
  a[4]=a[16]=-.14
  const p={width:31,depth:3.71,speed:1}
  const {targetM3s}=current(a,3,2,1,p)
  const b=balance(a,3,2,1,targetM3s)
  assert.equal(b.limitedRows,2)
  assert(Math.abs(b.rangeM3s[1]-.35)<.00001)
  current(a,3,2,1,{...p,speed:0})
  assert.equal(balance(a,3,2,1,0).peakMs,0)
  a[0]=-.35
  assert.equal(balance(a,3,2,1,0).clippedRows,1)
})

test('bedrock outcrops grade down to cobbles where deep new gravel covers the original ground',()=>{
  for(const s of [.05,.118,.15,.46,.86,1.35]){
    let last=s
    assert.equal(exposedSize(s,0),s)
    for(let i=0;i<200;i++){
      const n=exposedSize(s,.016*i)
      assert(n<=last&&n>0);last=n
    }
    assert(last<.19)
    if(s<=.12)assert.equal(last,s)
  }
})
