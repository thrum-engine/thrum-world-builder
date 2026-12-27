import test from 'node:test'
import assert from 'node:assert/strict'
import {planes,enters,footprint} from './footprint.mjs'
import {estimate,sampling} from './workload.mjs'

const s={x:0,y:0,z:0,fx:0,fy:0,fz:-1,rightX:1,rightZ:0,upX:0,upY:1,upZ:0,focal:4,height:8,adjust:1}
const eye=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]
const sheet=(depth,size=1)=>({p:[-size,-size,-depth,size,-size,-depth,size,size,-depth,-size,size,-depth],
  indices:[0,1,2,2,3,0],uv:[0,0,1,0,1,1,0,1],bounds:[0,0,-depth,size,size,0]})
const empty=()=>({fragments:0,empty:0,sampled:0})
test('complementary plant weights partition the same screen pixels without holes or dependence on order',()=>{
  const both=[]
  for(const indices of [[0,1],[1,0]]){
    const r=footprint(s,8,8),parts=[{lo:0,hi:.47},{lo:.47,hi:1}]
    for(const i of indices)r.draw(sheet(2,2),eye,i+1,empty(),parts[i])
    assert(r.owner.every(x=>x===1||x===2))
    assert(r.owner.includes(1)&&r.owner.includes(2))
    both.push(r.owner)
  }
  assert.deepEqual(...both)
})
test('the nearer cutout only pays for visible pixels and shared edges are sampled once',()=>{
  const front={...sheet(1),mask:{width:2,height:1,data:[0,255]}}
  for(const order of [[0,1],[1,0]]){
    const raster=footprint(s,8,8),bills=[empty(),empty()]
    for(const i of order)raster.draw([sheet(2,2),front][i],eye,i+1,bills[i])
    assert.equal(bills[0].fragments,64)
    assert.equal(bills[1].empty,32)
    assert.equal(raster.owner.filter(k=>k===1).length,32)
    assert.equal(raster.owner.filter(k=>k===2).length,32)
    assert.deepEqual([...raster.owner.slice(8,16)],[1,1,1,1,2,2,2,2])
  }
})
test('geometry crossing the eye clips at the near plane and counts both windings',()=>{
  const f=footprint(s,8,8),bill=empty()
  const m=sheet(1);m.p[2]=.34
  f.draw(m,eye,3,bill)
  assert(bill.sampled===2&&bill.fragments>0)
  assert(f.depth.every(t=>t<=10+1.e-6))
  const other=footprint(s,8,8)
  m.indices.reverse();other.draw(m,eye,3,empty())
  assert.deepEqual(other.owner,f.owner)
  const planes8=planes(s,8,8)
  assert(!enters(planes8,0,0,1,.1,.1,.1))
  assert(enters(planes8,2,0,-2,.1,.1,.1))
  assert(!enters(planes8,3,0,-2,.1,.1,.1))
})
test('count static submissions even outside the camera, clip rigid alternatives and respect instanced bands',()=>{
  const scene={extent:[8,8],draws:[
    {mesh:'near',bank:[0,3],band:[1,0,0,2],mask:'still',wind:[0,0]},
    {mesh:'far',bank:[0,3],band:[1,0,2,5],mask:'still',wind:[0,0]},
    {mesh:'wall',matrix:[[1,0,0,0],[0,1,0,0],[0,0,1,0],[9,0,-1,1]]},
    {mesh:'wall',alternatives:{bounds:[[8,0,-2],[9,1,-1]],pixel:1,levels:[['far',.1]]}}
  ]}
  const models=new Map(['near','far','wall'].map((m,i)=>[m,{...sheet(0),id:i+1}]))
  const plants=new Float32Array([0,0,0,0,-2,1,0, 0,0,0,0,-3,1,0, 0,0,0,0,1,1,0])
  const result=estimate(scene,{models,plants},s)
  assert.equal(result.direct.draws,3)
  assert.equal(result.foliage.instances,2)
  assert.equal(result.values[1].pixels,16)
  assert.equal(result.values[2].pixels,0)
  assert.equal(result.values[3].offscreen,2)
  const held=estimate({extent:[8,8],draws:[{mesh:'near',bank:[1,1]}]},{models,plants},s)
  assert.equal(held.direct.instances,1)
  assert(held.values[1].pixels>0)
  assert.deepEqual(sampling([0,1,2,3,4],3),[0,2,4])
  assert.throws(()=>sampling([1],501))
})


test('ground costs come from the capture, with missing older channels left unreported',async()=>{
  const {streamed}=await import('./workload.mjs')
  const cover={draws:7,instances:7,stones:2,grasses:1,needles:4,triangles:124,stoneTriangles:56,grassTriangles:44,needleTriangles:24}
  const a=streamed([{cover},{cover:{...cover,draws:1}}])
  const run={...cover,stonePadding:1,runBytes:1088}
  const index=streamed([{cover:run},{cover:{...run,stonePadding:0,runBytes:512,stoneTriangles:140,triangles:208}}])
  assert.deepEqual(index.counters.stonePadding,{mean:.5,peak:1})
  assert.deepEqual(index.counters.runBytes,{mean:800,peak:1088})
  assert.throws(()=>streamed([{cover:{...run,stonePadding:3}}]),/gravel padding/)
  assert.throws(()=>streamed([{cover:{...run,stoneTriangles:55,triangles:123}}]),/tier counts/)
  assert.equal(streamed([{cover:run},{cover}]).counters.stonePadding,undefined)
  assert.equal(streamed([]),null)
  assert.deepEqual(a.counters.draws,{mean:4,peak:7})
  assert.equal(a.counters.needleTriangles.mean,24)
  assert.throws(()=>streamed([{cover:{...cover,triangles:1}}]),/counter disagreement/)
  assert.equal(streamed([{cover:{draws:7,triangles:123}}]).counters.grassTriangles,undefined)
})

import {summary as pace} from './integration/paired-pace.mjs'
test('a paired pace compares completion intervals and rejects an invalid run',()=>{
  const samples=Array.from({length:40},(_,i)=>({eye:[1,i,4],at:[1,i,3],width:1280,height:720,fov:57,
    elapsedUs:20000+i*500,wallUs:1010,latencyUs:112000,submitUs:957,residentDeviceBytes:4567+i}))
  const summary={frames:40,warmup:20,finish:{grounded:true},fps:31,omissions:0,p95Us:39000}
  const a=pace({samples,summary})
  assert.equal(a.p50,30)
  assert.equal(a.p95,39)
  assert.equal(a.deviceBytes,4606)
  samples[1].submitUs=100000
  assert.equal(a.path,pace({samples,summary}).path)
  samples[3].height=690
  assert.notEqual(a.path,pace({samples,summary}).path)
  assert.throws(()=>pace({samples,summary:{...summary,omissions:1}}))
  assert.throws(()=>pace({samples,summary:{...summary,p95Us:112000}}))
})

import {overview,compareWork,textureBill} from './workload-report.mjs'

test('cost deltas preserve independent dimensions, removed families, and shared texture accounting',()=>{
  const counts={triangles:10,vertices:20,draws:2,instances:4,subpixelOrOutside:1,empty:210,fragments:230,pixels:12}
  const fir={...counts,key:'fir',peak:45,at:0}
  const old={world:'valley',capture:'1234ef',frames:1,projection:'a',path:'cam',mean:counts,
    textures:[{id:'one',users:['fir','salal'],width:1024,height:1024,RGBA8:51,blocks:14}],
    families:[fir],tiers:[{...fir,key:'fir/2'}],note:'model'}
  const candidate={...fir,key:'fern',triangles:25,empty:4}
  const next={...old,compared:true,projection:'b',mean:candidate,families:[candidate],
    tiers:[{...candidate,key:'fern/1'}],textures:[]}
  const delta=compareWork(old,next)
  assert.equal(delta.plain,-51)
  assert.equal(delta.mean.triangles,15)
  assert.equal(delta.mean.empty,-206)
  assert.equal(delta.tiers[0].status,'added')
  assert.equal(delta.families[1].status,'removed')
  assert.equal(delta.families[1].triangles,-10)
  assert.deepEqual(textureBill(old.textures),{count:1,plain:51,blocks:14,shared:51})
  assert.throws(()=>textureBill([...old.textures,...old.textures]),/Repeated image/)
  assert.throws(()=>compareWork(old,{...next,path:'other'}),/same poses/)
  assert.throws(()=>compareWork(old,{...next,world:'badlands'}),/same poses/)
  assert.throws(()=>compareWork(next,old),/baseline/)
  const text=overview({...next,delta})
  assert(text.includes('fern (added)')&&text.includes('fir/2 (removed)')&&!text.includes('NaN'))
  assert(!text.includes('Recorded Thrum counters'))
})


import {switches} from './workload.mjs'
import {difference} from './switches.mjs'

test('freeze the eye across a detail change and account for a hidden side and a second material',()=>{
  const front=sheet(1)
  const scene={extent:[8,8],draws:[
    {mesh:'near',bank:[0,1],band:[1,0,0,2]},
    {mesh:'leaf',bank:[0,1],band:[1,0,0,2]},
    {mesh:'far',bank:[0,1],band:[1,0,2,4]},
    {mesh:'fence',cutout:true,color:'open'}
  ]}
  const models=new Map([['near',sheet(0,1)],['leaf',sheet(0,.4)],['far',sheet(0,.5)],['fence',front]]
    .map(([mesh,q],i)=>[mesh,{...q,mesh,id:i+1,key:'willow'}]))
  const plants=new Float32Array([0,0,0,0,-2,1,0])
  const records=Buffer.from(plants.buffer)
  records.writeBigUInt64LE(12345678901234567n)
  const mask={data:[0,255],width:2,height:1}
  const cache={common:{},old:{},next:{}}
  const run=p=>difference(switches(scene,{models,plants,records,masks:new Map([['open',mask]])},s,p,cache))
  assert.equal(run({...s,z:-.87}).pixels,0,'camera movement alone must not create a cut')
  const result=run({...s,z:1})
  assert.equal(result.pixels,6)
  assert.deepEqual(result.changes,[{family:'willow',site:'12345678901234567',id:1,
    from:['far'],to:['near','leaf'],gain:6,loss:0,kept:2,pixels:6,bounds:[2,2,3,5]}])
  assert.equal(run({...s,z:3}).pixels,8,'whole plant entry')
  mask.data=[255,255]
  assert.deepEqual(run({...s,z:1}),{pixels:0,changes:[]})
  mask.data=[0,0]
  assert.equal(run({...s,z:1}).pixels,12)
  assert.equal(run({...s,x:11}).pixels,0)
})
test('rigid mesh switches use the current view, previous LOD and real placement',()=>{
  const models=new Map([['a',sheet(2)],['b',sheet(2,.5)]].map(([mesh,q],i)=>[mesh,{...q,mesh,id:i+1,key:'rock'}]))
  const d={mesh:'a',alternatives:{bounds:[[-1,-1,-2],[1,1,-2]],levels:[['b',1]],pixel:1}}
  const r=switches({extent:[8,8],draws:[d]},{models,plants:new Float32Array()},s,{...s,z:4})
  const [cut]=difference(r).changes
  assert.deepEqual([cut.site,cut.from,cut.to,cut.gain,cut.kept],['draw-0',['b'],['a'],12,4])
})


import {directions} from './impostor.mjs'
import {captures} from './crown-samples.mjs'
import {radial,referenceFocal,tierIndex,dither} from './foliage-detail.mjs'
import {Vector3} from 'three'

function crownFixture(){
  const table={...directions(),pivot_m:[0,0,0]}
  for(const v of table.views)Object.assign(v,{extent_m:[2,2],depth_m:[0,0],tile:[0,0,2,1]})
  return {species:'fir-0',colour:'cover',data:'shape',table,threshold:3,bank:[0,1]}
}
test('view atlas selects each pole, equator, oblique direction and edge continuously',()=>{
  const {table}=crownFixture()
  for(const v of table.views){
    const layers=captures(table,new Vector3(...v.direction))
    assert.deepEqual(layers,[{view:v,weight:1}])
  }
  const v=table.views
  const edge=captures(table,new Vector3(...v[2].direction).add(new Vector3(...v[3].direction)))
  assert.equal(edge.length,2)
  for(const q of edge)assert(Math.abs(q.weight-.5)<1e-6)
})
test('real crown to mesh coverage, including yaw and occlusion by a retained tree',()=>{
  const impostor=crownFixture()
  const adjust=360/Math.tan(29*Math.PI/180)/4
  const pose={...s,adjust},prior={...pose,z:2}
  const tree={mesh:'near',bank:[0,1],band:[2,0,0,adjust*8/3]}
  const scene={extent:[8,8],draws:[tree],impostors:[impostor]}
  const models=new Map([['near',{...sheet(0),mesh:'near',id:1,key:'fir'}]])
  const plants=new Float32Array([0,0,0,0,-2,1,0, 0,0,0,0,-1,1,0])
  const records=Buffer.from(plants.buffer)
  records.writeBigUInt64LE(824n);records.writeBigUInt64LE(29n,28)
  // An object occupying the positive X half looks flipped from behind.
  impostor.table.views[4].tile=[2,0,2,1]
  const cover={width:4,height:1,data:[0,255,255,0]}
  const masks=new Map([['cover',cover],['shape',{width:4,height:1,data:[0,0,0,0]}]])
  const run=()=>difference(switches(scene,{models,plants,records,masks},pose,prior))
  const [cut]=run().changes
  assert.deepEqual([cut.site,cut.from,cut.to,cut.gain,cut.kept,cut.bounds],['824',['crown-fir-0'],['near'],8,8,[2,2,3,5]])
  plants[6]=180
  assert.deepEqual(run().changes[0].bounds,[4,2,5,5])
  cover.data=[255,255,255,255]
  assert.equal(run().pixels,0,'equal coverage')
  cover.data=[0,255,255,0]
  scene.impostors.push({...impostor,bank:[1,1],threshold:99})
  assert.equal(run().pixels,0,'nearer crown covers the right half')
  plants[6]=0
  assert.equal(run().pixels,8,'left half still visible')
})

test('a crown and its geometry trade complementary pixels across the blend, in either direction',()=>{
  const impostor={...crownFixture(),threshold:5,transition:[3,5]}
  impostor.table.views[4].tile=[2,0,2,1]
  const tree={mesh:'near',bank:[0,1],band:[2,0,0,referenceFocal(58)*.5]}
  const scene={extent:[8,8],draws:[tree],impostors:[impostor],foliageReplay:radial}
  const models=new Map([['near',{...sheet(0),mesh:'near',id:1,key:'fir'}]])
  const plants=new Float32Array([0,0,0,0,-2,1,0])
  const records=Buffer.from(plants.buffer),tiers=tierIndex(scene,records)
  const cover={width:4,height:1,data:[0,255,255,0]}
  const masks=new Map([['cover',cover],['shape',{width:4,height:1,data:[0,0,0,0]}]])
  const at=f=>({...s,referenceFocal:f})
  const run=(a,b)=>difference(switches(scene,{models,plants,records,masks,tiers},at(b),at(a)))
  const [gain]=run(2,4).changes,[loss]=run(4,2).changes
  let n=0
  for(let i=2;i<4;i++)for(let j=2;j<6;j++)if(dither(i,j)<32768/65535)n++
  assert(n>0&&n<8)
  assert.deepEqual([gain.from,gain.to,gain.gain,gain.loss],[['crown-fir-0'],['near'],n,0])
  assert.deepEqual([loss.from,loss.to,loss.gain,loss.loss],[['near'],['crown-fir-0'],0,n])
  assert.equal(run(4,6).pixels,8-n)
  assert.equal(run(3.9,4.1).pixels+run(2,3.9).pixels+run(4.1,6).pixels,8)
  cover.data.fill(255)
  assert.equal(run(3.5,4.5).pixels,0,'a matching silhouette never opens a hole')
})
