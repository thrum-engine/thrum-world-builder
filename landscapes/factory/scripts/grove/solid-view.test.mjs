import test from 'node:test'
import assert from 'node:assert/strict'
import {Box3,Matrix4,Vector3 as V,Ray} from 'three'
import {selectSurface,visibleSolids,chartCrossing,solidContact,solidAngles} from './solid-view.mjs'
import {triangles} from './lens.mjs'

const shot={eye:[0,1.52,10],at:[0,1.52,0],fov:90}
const ray=new Ray(new V(...shot.eye),new V(0,0,-1))
test('rigid level tracks projected error using the distance to the box',()=>{
  const d={mesh:'slab',alternatives:{bounds:[[-1,0,-1],[1,2,1]],pixel:3,
    levels:[['clast',.08],['chip',.16]]}}
  assert.deepEqual(selectSurface(d,shot,[1280,720]),{mesh:'slab',level:0})
  assert.deepEqual(selectSurface(d,shot,[640,360]),{mesh:'clast',level:1})
  assert.deepEqual(selectSurface(d,{...shot,eye:[0,1,0]},[640,360]),{mesh:'slab',level:0})
  assert.equal(selectSurface(d,{...shot,eye:[0,1,22]},[1280,720]).level,2)
})
test('a nearer solid hides the plant behind it and preserves the actual sloping object frame',async()=>{
  const m=new Matrix4().makeRotationX(.26).scale(new V(.81,.8,.76)).setPosition(0,1.52,8)
  const matrix=Array.from({length:4},(_,j)=>m.elements.slice(j*4,j*4+4))
  const scene={draws:[{mesh:'bed-1'},{mesh:'mesh-rock-6-0-riverstone',matrix},
    {mesh:'mesh-fir-1-0-bark',bank:[0,2]}]}
  const p=new Float32Array([-2,-2,0,2,-2,0,0,2,0])
  const model=triangles(p,new Uint16Array([0,1,2]))
  const region=new Box3().setFromArray(p)
  for(const [prior,near] of [[4,true],[1,false]]){
    const best=[{distance:prior,key:'4'}]
    await visibleSolids({scene,shot,source:'test',extent:[1280,720]},[ray],best,async()=>model,()=>region)
    if(near){
      assert.equal(best[0].kind,'rigid')
      assert.deepEqual(best[0].location,[0,1.52,8])
      assert(Math.abs(best[0].distance-2)<1e-8)
    }else assert.equal(best[0].key,'4')
  }
})
test('water crossing reports an intervening wet cell but skips a dry area or a nearer stone',()=>{
  const water={origin:[-1,-1],size:[2,2],step:2,fall:.2}
  const chart=new Float32Array([-1,.2,0,0,-2,.2,2,0,-2,-.2,0,2,-1,-.2,2,2])
  const ray=new Ray(new V(0,2,0),new V(0,-1,0))
  const q=chartCrossing(water,chart,ray,3)
  assert.equal(q.distance,2)
  assert.equal(q.depth,1.5)
  assert.deepEqual(q.velocityXZ,[1,1])
  assert.equal(chartCrossing(water,chart,ray,1.9),null)
  for(let i=0;i<16;i+=4)chart[i]=1
  assert.equal(chartCrossing(water,chart,ray,4),null)
})

test('inspection aims at actual exposed feet on a tilted solid, with no manufactured contact',()=>{
  const geometry=[-1,0,-1, 0,1.1,0, 1,0,-1, 0,0,1.3],faces=[0,1,2,2,1,3,3,1,0,0,2,3]
  const M=new Matrix4().makeRotationZ(.13).setPosition(2,-.25,4)
  const hit={root:[2,-.25,4],location:[2,.5,4.4]},floor=(x,z)=>.32*Math.sin(x*3)-.2*Math.sin(z*1.1)
  const shape=solidContact(geometry,faces,M,floor)
  assert(shape.contacts.length>=3&&shape.minimum<0&&shape.maximum>0)
  const {samples,fit}=solidAngles(shot,hit,shape,floor)
  assert.equal(samples[0],shot);assert.equal(samples.length,8)
  assert.equal(fit.target,'sampled terrain crossing')
  for(const [i,s] of samples.entries()){
    if(!i)continue
    const [x,y,z]=s.eye
    assert(y-floor(x,z)>.189)
    if([2,3,5].includes(i))assert(Math.abs(s.at[1]-floor(s.at[0],s.at[2]))<.001)
  }
  assert(samples[3].eye[1]-samples[3].at[1]>.6)
  M.setPosition(2,1,4)
  const air=solidAngles(shot,hit,solidContact(geometry,faces,M,floor),floor)
  assert.equal(air.fit.edgeSamples,0);assert(air.fit.lowest>0)
  assert.equal(air.fit.target,'lowest sample')
})

test('a wide-angle solid trace rejects surfaces behind the Thrum near plane, even at the edge',async()=>{
  const off=new Ray(new V(...shot.eye),new V(1,0,-1).normalize())
  const scene={draws:[{mesh:'plate'}]}
  const p=new Float32Array([-1,1,9.92,1,1,9.92,0,2,9.92, -1,1,9.8,1,1,9.8,0,2,9.8])
  const model=triangles(p,new Uint16Array([0,1,2,3,4,5]))
  const best=[null,null]
  await visibleSolids({scene,shot,source:'test',extent:[1280,720]},[ray,off],best,async()=>model,()=>model.bounds)
  for(const item of best)assert(Math.abs(item.location[2]-9.8)<.00001)
  assert(Math.abs(best[1].distance-.2*Math.SQRT2)<.00001)
})

