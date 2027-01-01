import test from 'node:test'
import assert from 'node:assert/strict'
import {BufferAttribute,BufferGeometry} from 'three'
import {Surface,Model} from './mesh.mjs'
import {Document} from './gltf.mjs'
import {point} from './math.mjs'

test('indexed bark keeps the reference tangent frame at folds, shared vertices and mirrored seams',()=>{
  const wood=new Surface('pnwbark')
  for(let i=0;i<5;i++){
    const a=point(0,0,.4*i).normalize().add(point(0,1,0)).normalize()
    wood.vertex(point(i,.016*i*i,-.3),a,i*.25,0)
    wood.vertex(point(i,.027*i*i,.71),a,i*.27,1)
    if(i>0)wood.quad(2*i-2,2*i,2*i+1,2*i-1)
  }
  for(const mirror of [-1,1]){
    const b=wood.count
    wood.vertex(point(),point(0,1,0),0,0)
    wood.vertex(point(1,0,0),point(0,1,0),mirror,0)
    wood.vertex(point(0,0,1),point(0,1,0),0,1)
    wood.i.push(b,b+1,b+2)
  }
  const {indices,attributes:a}=wood.buffers()
  const geo=new BufferGeometry()
  geo.setIndex(new BufferAttribute(indices,1))
  geo.setAttribute('position',new BufferAttribute(a.POSITION,3))
  geo.setAttribute('normal',new BufferAttribute(a.NORMAL,3))
  geo.setAttribute('uv',new BufferAttribute(a.TEXCOORD_0,2))
  geo.computeTangents()
  assert.deepEqual(a.TANGENT,geo.attributes.tangent.array)
  assert.equal(a.TANGENT.at(-1),-a.TANGENT.at(-13))
})

test('point samples have finite unit tangents and bulk export still rejects invalid input',()=>{
  function sample(){
    const m=new Model('grain'),s=m.part('bark')
    for(const p of [point(),point(1,0,0),point(0,0,1)])s.vertex(p,point(0,1,0),0,0)
    s.i.push(0,1,2)
    return {m,s}
  }
  const {m,s}=sample()
  const tangent=s.buffers().attributes.TANGENT
  assert.deepEqual([...tangent.slice(0,4)],[0,0,-1,1])
  assert.deepEqual(new Document().add(m).bounds,[[0,0,0],[1,0,1]])
  for(const [field,value,reason] of [['i',3,/Invalid index/],['p',NaN,/Non-finite POSITION/],
    ['p',Infinity,/Non-finite POSITION/],['uv',Infinity,/Non-finite TEXCOORD/],['n',NaN,/Non-finite NORMAL/]]){
    const {m,s}=sample()
    s[field][1]=value
    assert.throws(()=>new Document().add(m),reason)
  }
})
