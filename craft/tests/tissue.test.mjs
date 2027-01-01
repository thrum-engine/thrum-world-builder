import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Surface} from '../web/lab/surface.js'
import {Touch} from '../web/lab/touch.js'
import {decodeTissue,deflect,press,slide,travel,modeAt,compliance} from '../web/lab/tissue.js'

const m={outer:.00012,dermis:.0014,fat:.006,muscle:.009,fascia:0,organ:0,tie:0,tendon:0,nose:0,bone:0}
const close=(a,b,tol=1e-8)=>assert.ok(Math.abs(a-b)<tol,`${a} vs ${b}`)
test('deeper fat, shallow backing, fascial attachments and activation enter the force law',()=>{
  const fat={...m,fat:.011},thin={...m,muscle:0,fat:.001,bone:1}
  const tied={...m,tie:1},cord={...m,tendon:.8}
  const indent=(s,...k)=>press(s,3,.008,...k)
  assert.ok(indent(fat)>indent(m)&&indent(m)>indent(thin))
  assert.ok(compliance(fat)>compliance(m)&&compliance(m)>compliance(tied))
  assert.ok(indent(m,1)<indent(m,0))
  assert.ok(indent(cord,0,1)<indent(cord,0,0))
  assert.ok(travel(tied)<travel(m)&&travel(thin)<travel(tied))
  assert.ok(indent(m,0,0,.32)<indent(m))
  assert.ok(indent({...m,dermis:.0028})<indent(m))
  assert.ok(press(thin,1000,.008)<.001)
  assert.ok(press(thin,0,.008)===0)
  assert.ok(slide(m,.012,.008,travel(m),1)<slide(m,.012,.008,travel(m)))
  assert.equal(slide(m,.015,.008,0),0)
})
test('nasal support resists progressively and does not move the bridge',()=>{
  const c=new T.Vector3(),r=new T.Vector3(.022,.021,.020)
  assert.equal(modeAt(0,0,0,c,r),1)
  assert.equal(modeAt(0,.026,-.008,c,r),0)
  const rim=modeAt(.009,-.005,-.004,c,r)
  assert.ok(rim>.4&&rim<1)
  close(deflect(1.6,.02,.02),.0025)
  assert.ok(deflect(3.2,.02,.02)<.005)
})
function nose(){
  const P=new Float32Array([-.0005,0,0,.0005,0,0,0,.0005,0,.009,-.005,-.004,0,.026,-.008,-.009,-.005,-.004])
  const surface=new Surface({position:P,normal:new Float32Array(18),index:new Uint16Array([0,1,2,3,1,0,5,0,1,4,0,2]),
    skinIndex:new Uint16Array(24),skinWeight:new Float32Array(24),uv:new Float32Array(12)})
  const columns=['outer','dermis','fat','muscle','fascia','organ','bone','tie','nose','tendon','route','m0','w0','m1','w1','lining']
  const h={format:'thrum-tissue-1',source:'abc',vertices:6,center:[0,0,0],radii:[.022,.021,.02],columns,muscles:['A'],routes:[]}
  const data=Buffer.concat([Buffer.from(JSON.stringify(h)+'\n'),...columns.map(k=>Buffer.alloc(6,({outer:51,dermis:81,nose:255,fascia:4})[k]||0))])
  const tissue=decodeTissue(data,'abc',6)
  const q=new Touch({T,surface,skeleton:{bones:[{name:'Head'}]},body:{userData:{tissue}},uniforms:{},deform(){},patch(){}})
  const take=()=>q.take(0,{tri:0,b1:.5,b2:0,x:0,y:0,z:0,nx:0,ny:0,nz:1},{direction:new T.Vector3(0,0,-1)})
  const point=v=>{const p=new Float32Array(18);q.move(v,p,3*v);return new T.Vector3().fromArray(p,3*v)}
  return {data,q,take,point}
}
test('reject a stale or truncated field, even on an equally sized rig',()=>{
  const {data}=nose()
  assert.throws(()=>decodeTissue(data,'different',6))
  assert.throws(()=>decodeTissue(data,'abc',5))
  assert.throws(()=>decodeTissue(data.subarray(0,data.length-1),'abc',6))
})
test('the tip and both rims follow the support. No dent on the bridge or bounce at release',()=>{
  for(const fps of [20,30,60,120]){
    const {q,take,point}=nose()
    take()
    for(let i=0;i<fps;i++)q.step(1/fps)
    const tip=-point(0).z,rim=-point(3).z
    assert.ok(tip>.002&&tip<.008)
    assert.ok(q.hands[0].depth<tip*.15)
    assert.ok(rim>tip*.25&&rim<tip)
    close(point(3).z,point(5).z)
    assert.ok(point(4).length()<.00002)
    q.drag(0,new T.Vector3(.012,0,0))
    for(let i=0;i<fps;i++)q.step(1/fps)
    assert.ok(point(0).x>0&&point(3).x>0)
    q.drop(0)
    let before=point(0)
    for(let i=0;i<fps;i++){
      q.step(1/fps)
      const now=point(0)
      assert.ok(now.x>=-1e-7&&now.z<=1e-7)
      assert.ok(now.length()<=before.length()+1e-7)
      before=now
    }
    assert.ok(before.length()<1e-6)
  }
})
