import test from 'node:test'
import assert from 'node:assert/strict'
import {random} from './math.mjs'
import {forestFloor,fernHabit} from './forest-floor.mjs'
import {frondSpans} from './rachis.mjs'

test('live ground mats follow wet cover, survive crop boundaries and respect an empty or dry biome',()=>{
  const base={seed:8264,understory:{fern:[2,6]}}
  assert.equal(forestFloor({seed:8,understory:{glass:[3]}}),undefined)
  assert.equal(forestFloor({...base,floor:{mats:0}}),undefined)
  for(const mats of [-.01,1.66,NaN,'0'])assert.throws(()=>forestFloor({...base,floor:{mats}}))
  const a=forestFloor(base),b=forestFloor({...base,floor:{mats:.5}})
  const c=forestFloor({...base,floor:{seed:8211}})
  const points=Array.from({length:168},(_,i)=>[-16.41+i*.23,-1.7+Math.sin(.21*i)*3])
  const sample=(f,x,z)=>f(x,z,.51,.63,.44)
  const result=points.map(([x,z])=>sample(a,x,z))
  for(const [x,z] of points.toReversed()){
    const n=sample(a,x,z)
    assert(n>=0&&n<=1)
    assert.equal(sample(b,x,z)*2,n)
    assert(n>=a(x,z,.31,.16,.28)&&n<=a(x,z,.77,.78,.62))
    assert(Math.abs(n-sample(a,x+1e-8,z))<1e-5)
  }
  assert.notDeepEqual(result,points.map(([x,z])=>sample(c,x,z)))
  assert(Math.max(...result)-Math.min(...result)>.75)
})

test('the same fern family makes a low fringe, a mature colony and a hanging bank',()=>{
  const survey=(v,d,s,g,m)=>{
    const roles=[0,0,0,0,0,0,0]
    let spread=0
    for(let i=0;i<1000;i++){
      const p=fernHabit(random('fern',i),v,d,s,g,m)
      assert([2,3,4,5,6].includes(p.form))
      assert(p.sy>0&&p.sz>0&&p.size>0)
      roles[p.form]++
      spread+=p.size
    }
    return {roles,spread}
  }
  const bank=survey(.9,.91,.25,.92,.78),flat=survey(.9,.91,.25,0,.78),dry=survey(.14,.28,.8,.42,.13)
  assert(flat.roles.slice(2).every(Boolean))
  assert(bank.roles[6]>flat.roles[6]*3)
  assert(flat.spread>dry.spread*1.35)
  assert(dry.roles[4]+dry.roles[5]>flat.roles[4]+flat.roles[5])
})

test('cropped fern strips contain every opaque pinna on either side of the atlas, including worn tips',()=>{
  const h=256,w=512,data=new Uint8Array(w*h*4)
  // Two independent masks, with an isolated side tooth in just one.
  for(let i=0;i<h;i++){
    data[4*(i*w+126)+3]=230
    data[4*(i*w+421)+3]=107
  }
  data[4*(99*w+17)+3]=245
  const get=frondSpans(data,w,h)
  for(const rows of [3,6,9,16])for(const wear of [0,.16,.23]){
    const a=get(0,rows,wear),b=get(.5,rows,wear)
    assert.equal(a.length,rows+1)
    assert(Math.min(...a)<.14&&Math.max(...b)<.39)
    for(let i=0;i<h;i++){
      const t=(1012-1024*(i+.5)/h)/1006/(1-wear)
      if(t<0||t>=1)continue
      const j=Math.floor(t*rows)
      const min=i===99?111/128:2/128
      assert(a[j]>=min&&a[j+1]>=min)
      assert(Math.min(b[j],b[j+1])>37/128)
    }
  }
  assert.throws(()=>frondSpans(data,w-1,h))
})
