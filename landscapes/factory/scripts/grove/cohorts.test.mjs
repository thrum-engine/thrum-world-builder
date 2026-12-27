import test from 'node:test'
import assert from 'node:assert/strict'
import {cohorts,localAge} from './cohorts.mjs'
import {clamp,random} from './math.mjs'

test('a recruitment field follows the world across crops, including negative cells',()=>{
  const a=cohorts(17569,4.7),b=cohorts(17569,4.7),c=cohorts(27534,4.7)
  const probes=Array.from({length:786},(_,i)=>[-170+i%33*6,-94+(i/33|0)*7])
  const first=probes.map(([x,z])=>a(x,z))
  assert.deepEqual(first,probes.toReversed().map(([x,z])=>b(x,z)).reverse())
  assert.notDeepEqual(first,probes.map(([x,z])=>c(x,z)))
  let near=0,far=0
  for(const [x,z] of probes){
    const t=a(x,z)
    near+=Math.abs(t.phase-a(x+1,z-1).phase)
    far+=Math.abs(t.phase-a(x+10,z-16).phase)
    assert(t.space>=.64&&t.space<=1)
  }
  assert(near<far*.4)
  assert.throws(()=>cohorts(4,5,1.3))
  assert.throws(()=>cohorts(4,NaN))
})
test('maturity keeps its direction and the stand keeps independent survivors and recruits',()=>{
  const off=cohorts(99,5,0),r=random('age')
  const young={phase:0,strength:1},old={phase:1,strength:1}
  for(let i=0;i<1000;i++){
    const x=r(),m=r()
    assert.equal(localAge(off(i,i),x,m),clamp(x+m-.59))
    for(const group of [old,young]){
      const age=localAge(group,x,m)
      assert(age>=0&&age<=1)
      assert(age<=localAge(group,x,m+.1))
    }
    assert(localAge(young,x,m)<=localAge(old,x,m)+1e-14)
  }
  assert(localAge(young,.5,.56)<.1&&localAge(old,.5,.56)>.9)
  assert(localAge(young,.99,.6)>.87)
  assert(localAge(old,.01,.6)<.08)
})
