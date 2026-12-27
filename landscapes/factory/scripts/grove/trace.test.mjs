import test from 'node:test'
import assert from 'node:assert/strict'
import {Vector3} from 'three'
import {sightline,investigation,shadingProbe,stemRadius} from './trace.mjs'
import {cutaway} from './browser-detail.mjs'
import {studyShots} from './views.mjs'

const shot={eye:[0,1.52,10],at:[0,1.52,0],fov:58}
test('trace matches the recorded eye and the projection bands through a scale change',()=>{
  const front=sightline(shot,[1280,720],.5,.5),root=new Vector3()
  assert(front.ray.distanceToPoint(new Vector3(0,1.52,0))<1e-8)
  const near=[3,1.52,0,10.5],mid=[3,1.52,10.5,23]
  assert(front.visible(near,root,1))
  assert(!front.visible(mid,root,1))
  const half=sightline(shot,[640,360],.5,.5)
  assert(half.visible(mid,root,1))
  assert(!half.visible(near,root,1))
  assert(half.visible(near,root,2))
  const edge=sightline(shot,[1280,720],1,0).ray.direction
  assert(edge.x>0&&edge.y>0&&edge.z<0)
  assert.throws(()=>sightline(shot,[2,2],1.1,0))
})

test('camera suggestions revisit the same joint at different heights and clear the floor',()=>{
  const hit={location:[1,1.25,4],root:[.4,0,3.8],height:3}
  const ground=(x,z)=>.16*x+.069*z
  const samples=investigation(shot,hit,ground)
  assert.deepEqual(samples[0],shot)
  const frames=studyShots({samples},samples.map((_,frame)=>frame),58)
  const target=new Vector3(...hit.location)
  for(const s of frames.slice(4,7)){
    assert(s.eye[1]>ground(s.eye[0],s.eye[2]))
    const {ray}=sightline(s,[1280,720],.5,.5)
    assert(ray.distanceToPoint(target)<1e-6)
  }
  assert(frames[5].eye[1]<target.y&&frames[6].eye[1]>target.y)
})

test('a diagnostic cutaway keeps its subject, distant plants, rock and shared LOD ranges',()=>{
  const key='14000222222888887777',bytes=Buffer.alloc(28*6)
  for(const [i,x] of [1,2,3,9,2,1.7].entries()){
    bytes.writeBigUInt64LE(i===1?BigInt(key):BigInt(16+i),28*i)
    bytes.writeFloatLE(x,28*i+8)
  }
  const stand=(mesh,start,count)=>({mesh,bank:[start,count]})
  const scene={draws:[{mesh:'ground'},stand('mesh-fir-0-0-bark',0,2),
    stand('mesh-fir-0-0-fir',0,2),stand('mesh-fir-0-2-fir',0,4),
    stand('mesh-rock-0-0-riverstone',4,1),stand('mesh-fern-2-2-fern',5,1)],
    impostors:[{bank:[0,4]}]}
  const detail={summary:{},bytes},input=Buffer.from(bytes)
  cutaway(scene,detail)
  assert.deepEqual(detail.bytes,input)
  const missing={...scene,review:{cutaway:{key:'102',radius:2}}}
  assert.throws(()=>cutaway(missing,detail),/missing/)
  scene.review={cutaway:{key,radius:2}}
  cutaway(scene,detail)
  assert.deepEqual(bytes,input)
  assert.equal(detail.bytes.length,28*3)
  assert.equal(detail.bytes.readBigUInt64LE(),BigInt(key))
  assert.deepEqual(scene.draws.slice(1).map(d=>d.bank),[[0,1],[0,1],[0,2],[2,1]])
  assert.deepEqual(scene.impostors[0].bank,[0,2])
  assert.equal(scene.review.cutaway.removed,3)
})

test('looking steeply down past a pivot distinguishes a Thrum band from the closest geometry',()=>{
  const front=sightline({eye:[.36,1.4,0],at:[0,.575,0],fov:58},[1280,720],.5,.5)
  assert(!front.visible([3.79,1.328,0,3.28],new Vector3(0,.485,0),1.062))
  const key='1435',bytes=Buffer.alloc(28*5)
  for(const [i,x] of [1,6,9,13,16].entries()){
    bytes.writeBigUInt64LE(1434n+BigInt(i),28*i)
    bytes.writeFloatLE(x,28*i+8)
  }
  const stand=(mesh,count,lo)=>({mesh,bank:[0,count],band:[4,1.3,lo,lo+3]})
  const scene={draws:[stand('mesh-fir-1-0-bark',2,0),stand('mesh-fir-1-0-fir',2,0),
    stand('mesh-fir-1-1-fir',3,3),stand('mesh-fir-1-2-fir',5,6)],
    impostors:[{bank:[0,5]}],review:{cutaway:{key,radius:3.3,closest:true}}}
  const detail={summary:{},bytes}
  cutaway(scene,detail)
  assert.deepEqual(scene.draws.map(d=>d.bank),[[0,1],[0,1],[0,1],[0,3],[3,1],[3,1]])
  assert.deepEqual(scene.impostors[0].bank,[0,3])
  assert.deepEqual(scene.review.cutaway.meshes,['mesh-fir-1-0-bark','mesh-fir-1-0-fir'])
  assert.deepEqual(scene.draws.filter(d=>!d.band).map(d=>d.mesh),scene.review.cutaway.meshes)
  assert.deepEqual(Array.from({length:4},(_,i)=>detail.bytes.readBigUInt64LE(i*28)),[1434n,1437n,1438n,1435n])
})

test('contact cameras can clear an overhanging branch without discarding the failed angle',()=>{
  const hit={location:[1,1.25,4],root:[.4,0,3.8],height:4}
  const ground=()=>0
  const blind=investigation(shot,hit,ground)[3]
  function score({eye,at}){
    const depth=new Vector3(...eye).distanceTo(new Vector3(...at))
    return {front:depth-1.42,covered:0,clipped:depth<1.53?2:0}
  }
  const set=investigation(shot,hit,ground,score)
  assert.deepEqual(set[8],blind)
  assert(score(set[3]).front>.05)
  assert(score(set[3]).clipped===0)
  assert(set[3].fov<blind.fov)
  assert.deepEqual(set[3].at,blind.at)
})
test('a broad plant gets a whole crown and a surface close-up outside the leaf tips',()=>{
  const hit={location:[.1,.42,.3],root:[0,0,0],height:.65}
  const camera={eye:[0,1.52,2.4],at:hit.location,fov:55}
  const floor=()=>0
  function study({eye,at}){
    const d=new Vector3(...eye).distanceTo(new Vector3(...at))
    return {front:d,clipped:d<.64?1:0,covered:d<.64?1:0}
  }
  study.envelope={center:[0,.325,0],width:1.75,height:.65}
  const shots=investigation(camera,hit,floor,study)
  const [whole,close]=shots.slice(-2)
  assert(whole.eye[1]>2&&whole.at[1]===.325)
  assert(study(close).clipped===0&&study(shots[2]).clipped===0)
  assert.deepEqual(close.at,camera.at)
  const view=q=>new Vector3(...q.at).sub(new Vector3(...q.eye)).normalize()
  assert(view(camera).dot(view(close))>.99999)
  assert(close.fov<camera.fov)
  assert(view(whole).y<-.95)
})
test('inspect identifies visible geometry shaded across the silhouette, independently of winding',()=>{
  const points=[0,0,0,1,0,0,0,1,0],idx=[0,1,2],normals=[0,0,1, 0,0,1, .6,0,.8]
  const mesh=[points,idx,normals],eye=[1,0,-.17]
  const a=shadingProbe(mesh,0,[.1,.8,0],eye)
  assert(a.faceDotView>0&&a.normalDotView<0&&a.oppositeSides)
  assert(shadingProbe(mesh,0,[.2,.1,0],eye).oppositeSides===false)
  const b=shadingProbe(mesh,0,[.1,.8,0],[-1,0,.17])
  assert(b.oppositeSides&&b.faceDotView===-a.faceDotView&&b.angleDegrees===a.angleDegrees)
  assert.throws(()=>shadingProbe(mesh,2,[0,0,0],eye))
})

test('the trunk section keeps the contact camera outside the bark without framing the whole canopy',()=>{
  const shape={bounds:{getSize:v=>v.set(14,32,14)},cast:(r,n,f)=>r.direction.z>.95?4:.75}
  assert.equal(stemRadius(shape,.12,1.3),.75*1.3)
  assert.equal(stemRadius({...shape,cast:(r,n,f)=>r.direction.z>0?.47:f},.12,1),0)
  const hit={location:[0,.12,.8],root:[0,0,0],height:31,scale:1.3}
  const camera={eye:[0,1.65,4],at:hit.location,fov:55}
  const check=()=>({front:1,clipped:0,covered:0})
  check.shape=shape
  check.envelope={height:31,width:14,center:[0,15,0]}
  const poses=investigation(camera,hit,()=>0,check)
  for(const i of [2,3]){
    const {at,eye,fov}=poses[i]
    const range=new Vector3(...eye).distanceTo(new Vector3(...at))
    assert(range>3&&range<5)
    assert(range*Math.tan(fov*Math.PI/360)>1.5)
  }
  assert(poses[8].eye[1]<1)
  assert(poses[4].eye[2]<2)
})


test('pick a neighbouring blade instead of the sky seen between its leaves',async()=>{
  const {pickHit}=await import('./trace.mjs')
  const rows=[{mesh:'distant'},{mesh:'leaf'}]
  assert.equal(pickHit(rows).mesh,'distant')
  assert.equal(pickHit(rows,1).mesh,'leaf')
  assert.equal(pickHit([]),undefined)
  for(const i of [-1,.5,2])assert.throws(()=>pickHit(rows,i))
})

import {mkdtempSync,writeFileSync,rmSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mesh} from './exhibit.mjs'
import {hitsAt} from './trace.mjs'
import {registry} from './workload.mjs'

test('picking a forced LOD reports the actual triangle instead of the floor behind it',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-hold-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const d={mesh:'mesh-stump-0-1-stump',bank:[0,1],band:[4,0,50,100],color:'wood'}
  mesh(d.mesh,dir,[-1,0,0,1,0,0,0,4,0],[0,1,2])
  const bytes=Buffer.alloc(28)
  bytes.writeBigUInt64LE(123456n)
  bytes.writeFloatLE(1.25,20)
  writeFileSync(join(dir,'plants.bin'),bytes)
  const scene={draws:[d]},state={shot,extent:[1280,720],scene,folder:dir,source:dir}
  assert.deepEqual(await hitsAt(state,.5,.5),[])
  delete d.band
  const [picked]=await hitsAt(state,.5,.5)
  assert.equal(picked.held,true)
  assert.equal(picked.key,'123456')
  assert.equal(picked.shading.triangle,0)
  assert.equal(picked.shading.normalDotView,1)
  assert.equal(picked.height,5)
  assert.equal(picked.distance,10)
  const reg=registry({draws:[{mesh:d.mesh,bank:d.bank}]},dir,dir)
  assert.equal(reg.models.get(d.mesh).tier,'1')
})
