import test from 'node:test'
import assert from 'node:assert/strict'
import {fallenMaple} from './maple.mjs'
import {roots} from './wood.mjs'
import {assembly} from './recipe.mjs'
import {basis} from './basis.mjs'
import {topology} from './topology.mjs'

const audit=m=>topology({...m,parts:m.parts().map(p=>basis(p.buffers()))})
test('newly shed maple blades and petioles share a joint at every detail level',()=>{
  for(const id of [9,10,11]){
    const forms=[0,1].map(level=>fallenMaple(id,level))
    assert.deepEqual(forms[0].tags.joints,forms[1].tags.joints)
    const faces=forms.map(m=>{
      const t=audit(m)
      assert.equal(t.shading.opposing+t.uvZero+t.degenerate+t.inconsistentWind,0)
      for(const s of m.parts()){
        assert(!s.wind.some(Boolean))
        for(const [x,y,z] of m.tags.joints){
          let nearest=Infinity
          for(let i=0;i<s.p.length;i+=3)nearest=Math.min(nearest,Math.hypot(s.p[i]-x,s.p[i+1]-y,s.p[i+2]-z))
          assert(nearest<.0011)
        }
      }
      return t.triangles
    })
    assert(faces[1]<faces[0]*.5)
  }
  const uses=v=>assembly({scope:'family',understory:{litter:[v]}}).includes
  assert(uses(9).includes('maple')&&!uses(5).includes('maple'))
  assert(uses(8).includes('bark'))
})
test('root runs follow a sloped bank and reach beyond the original buttress',()=>{
  const base={x:22,z:17,id:'fir/5/3',radius:.33,asset:'fir-1'}
  for(const level of [0,1]){
    const generate=h=>roots({...base,y:h(base.x,base.z)},h,level).model
    const a=generate(()=>0)
    const b=generate((x,z)=>.16*z-.25*x+17)
    assert.equal(audit(b).degenerate,0)
    const p=a.parts()[0].p,q=b.parts()[0].p
    assert.equal(p.length,q.length)
    assert.notDeepEqual(p,q)
    let reach=0
    for(let i=0;i<p.length;i+=3)reach=Math.max(reach,Math.hypot(p[i],p[i+2]))
    assert(reach>base.radius*8)
    assert.deepEqual(p,generate(()=>0).parts()[0].p)
  }
})

import {conform,leafSurface} from './drape.mjs'
test('a folded blade and its stem retain their own relief on a bank in Thrum',()=>{
  const models={}
  const placements=[]
  const h=(x,z)=>2.68-.45*z+Math.sin(6*x-z)*.077
  for(const id of [9,10,11]){
    const f=fallenMaple(id,0)
    const parts=f.parts().map(part=>basis(part.buffers()))
    const p={x:-.047*id,z:.18*id,yaw:id*3.1,scale:[.846,1.26,1.1]}
    models[f.name]={parts,tags:f.tags}
    placements.push({name:f.name,p})
    const [joint]=f.tags.joints
    for(const part of parts){
      const out={positions:[],indices:[],normals:[],uv:[]}
      conform(part,p,joint[1],h,out)
      assert.deepEqual(out.indices,[...part.indices])
      assert.deepEqual(out.uv,[...part.attributes.TEXCOORD_0])
      const a=part.attributes.POSITION
      let nearest=Infinity
      for(let j=0;j<a.length;j+=3){
        const [x,y,z]=out.positions.slice(j,j+3)
        const ny=out.normals.slice(j,j+3)
        const separation=y-h(x,z)
        assert(Math.abs(Math.hypot(...ny)-1)<1e-6)
        assert(Math.abs(separation-(a[j+1]-joint[1])*p.scale[1])<1e-6)
        nearest=Math.min(nearest,Math.hypot(x-p.x,z-p.z,separation))
      }
      assert(nearest<(part.material==='maple'?1e-6:.0015))
    }
  }
  const geometry=(name,dir,p,i)=>i.length/3,material=(mesh,color,tint,rough)=>({mesh,color,tint,rough})
  const result=leafSurface(placements,models,h,'.',geometry,material)
  assert.equal(result.draws.length,2)
  assert.equal(result.stats.triangles,3*36)
  assert.equal(result.draws.filter(d=>d.cutout).length,1)
  assert.deepEqual(result,leafSurface(placements,models,h,'.',geometry,material))
})


import {spatialBatches} from './spatial-batches.mjs'
test('separable patches ignore traversal and stop before drawing one batch per leaf',()=>{
  const pile=x=>Array.from({length:10},(_,i)=>({lo:[x,.1,i*.002],hi:[x+.6,.3,.2+i*.002],cost:6}))
  const input=[...pile(-9),...pile(1),...pile(7)],copy=structuredClone(input)
  const out=spatialBatches(input,8,35)
  assert.deepEqual(input,copy)
  assert.deepEqual(out,[pile(-9),pile(1),pile(7)])
  assert.equal(spatialBatches(input,2).length,2)
  assert.equal(spatialBatches(pile(3).map(()=>input[0]),14).length,1)
  assert.deepEqual(spatialBatches([],1),[])
  assert.throws(()=>spatialBatches([{cost:-1}],3))
  assert.throws(()=>spatialBatches([{lo:[0,0,0],hi:[-1,2,2],cost:1}],2))
})
test('visibility grouping preserves every draped triangle, normal and UV including the petiole',()=>{
  const data=fallenMaple(10,1)
  const models={leaf:{parts:data.parts().map(q=>basis(q.buffers())),tags:data.tags}}
  const floor=(x,z)=>Math.sin(.3*x)+.23*z
  const items=Array.from({length:975},(_,i)=>({p:{x:31*Math.sin(i),z:-44+88*((i%114)/114),
    yaw:i*.117,scale:[1,.88+(i%13)*.02,1.02]},name:'leaf'}))
  function read(budget){
    const faces=[]
    function mesh(name,dir,p,idx,uv,n){
      for(let j=0;j<idx.length;j+=3){
        faces.push(idx.slice(j,j+3).flatMap(i=>[...p.slice(3*i,3*i+3),...n.slice(3*i,3*i+3),...uv.slice(2*i,2*i+2)]).join(','))
      }
      return idx.length/3
    }
    const result=leafSurface(items,models,floor,'.',mesh,(mesh,color)=>({mesh,color}),budget)
    return {...result,faces:faces.sort()}
  }
  const whole=read(1),compact=read(8)
  assert.equal(whole.stats.groups,2)
  assert(compact.stats.groups>2&&compact.stats.groups<=16)
  assert(compact.draws.every(r=>r.mask==='still'&&!r.band&&!r.shadow&&r.instances.length===1&&r.cutout===(r.color==='maple')))
  assert.equal(new Set(compact.draws.map(d=>d.instances[0].key)).size,compact.draws.length)
  assert.equal(compact.stats.maxContactError,whole.stats.maxContactError)
  assert.deepEqual(compact.faces,whole.faces)
})

