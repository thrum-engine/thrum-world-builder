import test from 'node:test'
import assert from 'node:assert/strict'
import {swatchPlan,chart,partition} from './pigment.mjs'

test('a small change in pigment variety stays on one page and favours broad surfaces',()=>{
  const make=n=>Array.from({length:n},(_,i)=>({area:i===0?100:1/(1+i),rect:i!==2}))
  for(const n of [1,15,16,17,63,64,65,73,170,250,256]){
    const slots=swatchPlan(make(n),1024)
    assert.equal(slots.length,n)
    assert.deepEqual(slots,swatchPlan(make(n),1024))
    const used=new Set()
    for(const {x,y,id,span,width,edge} of slots){
      assert.equal(width+2*edge,span)
      assert(x+span<=1024&&y+span<=1024&&x%span===0&&y%span===0)
      assert(span<=256&&edge>=8)
      if(id===2)assert.equal(span,64)
      for(let j=0;j<span;j+=64)for(let i=0;i<span;i+=64){
        const address=(y+j)*1024+x+i
        assert(!used.has(address))
        used.add(address)
      }
    }
    if(n===73)assert(slots[0].span>slots.at(-1).span)
  }
  assert.throws(()=>swatchPlan(make(257),1024),/Insufficient/)
})

test('linear-light filtering integrates the full source texel footprint inside each chart',()=>{
  const image={data:Buffer.from([255,0,0,0,255,0,0,0,255,0,0,255]),info:{width:4,height:1}}
  assert.deepEqual([...chart(image,[0,0,.5,1],1)],[.5,.5,0])
  assert.deepEqual([...chart(image,[0,0,1,1],1)],[.25,.25,.5])
  for(const side of [3,17,45]){
    const c=chart(image,[.5,0,1,1],side)
    for(let i=0;i<c.length;i++)assert(Math.abs(c[i]-Number(i%3===2))<1e-6)
  }
})

test('a petal, a wing, pollen and foliage stay separate when their tints match',()=>{
  const keys=new Set()
  for(const u of [.04,.54])for(const v of [.04,.54]){
    const attrs={COLOR_0:Uint8Array.of(...new Array(12).fill(255)),
      TEXCOORD_0:Float32Array.of(u,v,u+.42,v,u,v+.42)}
    const {rect,key}=partition('petal',[0,1,2],attrs)
    assert.deepEqual(rect,[u-.04,v-.04,u-.04+.5,v-.04+.5])
    keys.add(key)
  }
  assert.equal(keys.size,4)
})

