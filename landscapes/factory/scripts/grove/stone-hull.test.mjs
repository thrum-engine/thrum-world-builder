import test from 'node:test'
import assert from 'node:assert/strict'
import {Matrix4,Vector3 as V} from 'three'
import {distanceTo} from '../world/habitat.mjs'
import {random} from './math.mjs'
import {rigidShape} from './rigid.mjs'
import {swept,supportVertices,clastBody,clastPacking} from './stone-hull.mjs'
import {gaps} from './foot.mjs'

const distance=(s,x,z)=>s.endX==null?Math.hypot(s.x-x,s.z-z)-s.radius:distanceTo(s,x,z)
test('a compact stone proxy encloses long, round and degenerate clasts at arbitrary bearings',()=>{
  const rng=random(537,'boulder')
  for(let n=1;n<80;n++){
    const points=Array.from({length:n},()=>[rng(-3,4),rng(-2,3)])
    const shape=swept(points)
    assert(points.every(([x,z])=>distance(shape,x,z)<=-.019))
    assert.deepEqual(shape,swept([...points].reverse()))
  }
  const body=swept([[.2,.2],[3,3],[2.5,2.4],[2.1,2.15]])
  assert(body.endX!==undefined&&body.radius<.14)
})
test('a buried rock loses its obstacle and high faces retain support regardless of the choice of tier',()=>{
  const p={asset:'rock-8',id:'scree/2/5/1',x:-2,y:0,z:13,yaw:.33,tilt:[-.14,.13],scale:[1,.8,1.3]}
  const shape=[-1,.52,-.4,-1,.48,.4,1,.67,-.4,1,.57,.4,0,-.5,0]
  const hull=supportVertices([shape,[1.34,.66,.28]])
  const ground=(x,z)=>.074*(x+2)-.026*(z-13)
  assert.equal(clastBody({...p,y:-1.9},hull,ground,.23),undefined)
  const body=clastBody(p,hull,ground,.23)
  assert.deepEqual(body.root,[p.x,p.z])
  const s=Math.cbrt(p.scale.reduce((a,b)=>a*b,1))
  const report={bounds:[[-1,-1,-1],[1.34,.67,1]],errors:[{metres:0},{metres:.1}]}
  const choice=rigidShape(report,['rib','tip'],{...p,scale:s},4)
  const transform=new Matrix4().fromArray(choice.matrix.flat())
  const gapsAt=gaps({...p,scale:[s,s,s]},hull,ground)
  for(const [i,point] of hull.entries()){
    const world=new V(...point).applyMatrix4(transform)
    assert(Math.abs(gapsAt[i]-world.y+ground(world.x,world.z))<1e-6)
    if(gapsAt[i]>.23)assert(distance(body,world.x,world.z)<0)
  }
})


test('low shingle stays traversable, exposed tips still stop the player on a slope',()=>{
  const p={asset:'rock-3',id:'scree/5/-2/1',x:0,y:0,z:0,yaw:0,tilt:[0,0],scale:[1,1,1]}
  const hull=[[-.2,.19,-.1],[.2,.18,.1],[.01,.209,.03]]
  assert.equal(clastBody(p,hull,()=>0,.23),undefined)
  assert(clastBody(p,hull,x=>x*.56,.23))
  assert(clastBody(p,hull,()=>0,.157))
})

test('loose fragments settle across page boundaries and respect the orientation of a long neighbour',()=>{
  const slab=(x,z,yaw=0)=>({asset:'rock-9',scale:[1,1,1],x,z,yaw})
  const kit={'rock-9':{hull:[[1,.4,0],[-1,.3,0],[0,.1,.4],[0,.1,-.4]]}}
  const run=x=>{
    const fit=clastPacking(kit)
    return [fit(slab(x,0)),fit(slab(x+.05,.03)),fit(slab(x+1.23,0)),
      fit(slab(x,.77)),fit(slab(x+1.23,.69,Math.PI*.5))]
  }
  const [whole,rejected,smaller,side,turned]=run(-.3)
  assert.equal(whole,1);assert.equal(rejected,0)
  assert(smaller>.38&&smaller<.5);assert.equal(side,1)
  assert(turned<side)
  assert.deepEqual(run(-.3).map(n=>n.toFixed(5)),run(3.8).map(n=>n.toFixed(5)))
})

test('overlap screening is independent of instance order and ignores insignificant slivers',async()=>{
  const {clusterAudit}=await import('./integration/stone-overlap.mjs')
  const square=x=>[[x,0],[x,1],[x+1,1],[x,0],[x+.5,.2],[x+1,0]]
  for(const list of [[0,.22,1.219,2.4],[2.4,1.219,.22,0]]){
    const c=clusterAudit()
    for(const x of list)c.add(square(x),[x,0,0])
    c.add([[.2,.3],[.2,.3],[.2,.3]],[1,1,1])
    const q=c.report()
    assert.equal(q.checked,4)
    assert.equal(q.overlaps,1);assert.equal(q.severe,1)
    assert(Math.abs(q.max-.78)<1e-6)
  }
})

test('jointed boulders share a forward facing normal across every facet and chart seam',async()=>{
  const {fracture}=await import('./stone.mjs')
  for(let id=6;id<=9;id++)for(let level=0;level<3;level++){
    const m=fracture(id,level).parts()[0]
    const vertex=i=>new V().fromArray(m.p,3*i)
    const normal=i=>new V().fromArray(m.n,3*i)
    const seen=new Map()
    for(let i=0;i<m.count;i++){
      const key=vertex(i).toArray().join(',')
      const n=normal(i),prev=seen.get(key)
      assert(Math.abs(n.length()-1)<1e-6)
      if(prev)assert(n.dot(prev)>.99999)
      seen.set(key,n)
    }
    for(let i=0;i<m.i.length;i+=3){
      const ids=m.i.slice(i,i+3)
      const [a,b,c]=ids.map(vertex)
      const face=b.sub(a).cross(c.sub(a)).normalize()
      assert(ids.every(j=>normal(j).dot(face)>.17))
    }
  }
})


test('stones reserve the stem flare across tile boundaries before their final surface tilt',async()=>{
  const {stemClearance}=await import('./stone-hull.mjs')
  const kit={'fir-1':{canopy:true},'rock-7':{hull:[[1,.6,0],[-.7,1.3,0],[0,.1,.76]]}}
  const sample=x=>{
    const trunks=[{asset:'fir-1',id:'fir/1/1',x,z:16,radius:.4}]
    const clear=stemClearance(trunks,kit)
    const p={asset:'rock-7',scale:[.57,1.35,.8],x:x+.86,z:16}
    const cap=clear(p)
    assert(cap>0&&cap<.27)
    assert.equal(clear({...p,x:x+.25}),0)
    assert.equal(clear({...p,x:x+3}),1)
    assert.equal(clear({...p,x:x+.44,scale:[.031,.02,.031]}),1)
    assert.equal(clear({...p,x:x+.75,scale:p.scale.map(v=>.5*v)})<1,true)
    return cap
  }
  assert(Math.abs(sample(-.55)-sample(47.45))<1e-8)
})
