import test from 'node:test'
import assert from 'node:assert/strict'
import {meshContact} from './mesh-contact.mjs'

const shelf=(x,h)=>({
  positions:[x-.84,h,-.33, x+1.04,h,-.33, x+1.04,h,.45, x-.84,h,.45],
  indices:[0,1,2, 0,3,2]
})
test('only the exposed footprint of a stone darkens its immediate ground',()=>{
  const buried=shelf(2.5,-.001)
  const shade=meshContact([shelf(0,.31),buried],(x,z)=>Math.max(0,-x))
  assert.equal(shade(.5,0),1)
  assert.equal(shade(-.82,0),0)
  assert.equal(shade(2.5,0),0)
  assert(shade(1.05,0)>shade(1.2,0)&&shade(1.2,0)>0)
  assert.equal(shade(1.5,0),0)
})
test('shelter remains continuous across two page edges after eviction and reordering',()=>{
  const left=shelf(-16,.047),right=shelf(-15.27,.152)
  const other=[left,right].map(p=>({...p,positions:p.positions.map((v,i)=>i%3===0?v+8:v)}))
  const a=meshContact([left,right],()=>0),b=meshContact(other.reverse(),()=>0)
  for(const x of [-16.69,-16.001,-16,-15.99,-15.22]){
    const s=a(x,.001)
    for(let i=0;i<21;i++)a(x+16*i,.1)
    assert.equal(a(x,.001),s)
    for(const z of [-.26,-.0031,0,.001,.36,.56]){
      assert(Math.abs(a(x,z)-b(x+8,z))<1e-6)
    }
  }
})
