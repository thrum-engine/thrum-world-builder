import test from 'node:test'
import assert from 'node:assert/strict'
import {observation,readLips,SAMPLE_WIDTH} from '../web/lab/mouth/capture.js'
import {recordings,follow} from '../web/lab/mouth/tissue.js'

function pack(){
  const raw=new Int16Array([41,-1250,2200,500,1250,800,-1000,42])
  const rim=new Float32Array(12)
  rim[1]=1;rim[7]=3;rim[4]=-1;rim[10]=-2
  return {
    about:{tissue:{version:1,recordings:{first:{slot:0,frames:2},other:{slot:1,frames:2}}}},
    vertex:new Uint32Array([8,2,7]),tissue_vertex:new Uint32Array([2]),tissue_mix:new Float32Array([.8]),
    tissue_pose_0:new Uint16Array(raw.buffer,2,6),tissue_rim_0:rim,
    tissue_pose_1:new Float32Array([2.1234,0,1.2345,1.2345,0,1.2345]),tissue_rim_1:rim
  }
}
function target(data=pack()){
  const pairs=()=>[[{x:0,y:0,z:0}],[{x:0,y:0,z:0}]]
  return {recordings:recordings(data,10,1),tissue:new Float32Array(40),tissueMap:{needsUpdate:false},
    now:pairs(),rest:pairs(),pre:[new Float32Array(8)]}
}
function rows(end=1){
  return [0,end].map(t=>{
    const row=new Float32Array(SAMPLE_WIDTH)
    row[0]=t;row[2]=-1;row[104]=1
    return row
  })
}
const out=()=>new Float32Array(SAMPLE_WIDTH)
const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-7,x+' != '+y)

test('direct sampling, retimed speech and both fitted rims use one exposure pair',()=>{
  const lips=target(),data=out()
  for(const time of [1,2.1]){
    const d=observation(rows(time),time*.25,.5,data,'first')
    follow(lips,d)
    assert.equal(lips.tissueMap.needsUpdate,true)
    near(lips.tissue[8],-.000625)
    near(lips.tissue[9],.00185)
    near(lips.tissue[10],.000125)
    near(lips.tissue[11],.4)
    assert.equal(lips.tissue[4],0)
  }
  readLips(lips,data)
  near(lips.now[0][0].y,.00075)
  near(lips.now[1][0].y,-.000625)
  near(lips.pre[0][7],.001375)
  follow(lips,observation(rows(),-1,1,data,'first'))
  near(lips.tissue[8],-.00125)
  follow(lips,observation(rows(),2,1,data,'first'))
  near(lips.tissue[8],.00125)
  follow(lips,observation(rows(),0,1,data,'other'))
  near(lips.tissue[8],.0021234)
})

test('old takes, a different source, a released voice and missing fits cannot retain a displacement',()=>{
  const lips=target(),data=out(),take=rows()
  for(const next of [()=>observation([[0,1],[1,1]],0,1,data,'first'),
    ()=>observation(take,.5,1,data,'another'),()=>observation(take,.5,1,data),
    ()=>observation(take,.5,0,data,'first'),()=>null]){
    follow(lips,observation(take,.5,1,data,'first'))
    lips.tissueMap.needsUpdate=false
    follow(lips,next())
    assert.equal(lips.recordedRim,null)
    assert.ok(lips.tissue.every(x=>x===0))
    assert.ok(lips.tissueMap.needsUpdate)
  }
  const old=target({about:{}})
  follow(old,observation(take,0,1,data,'first'))
  assert.ok(!old.tissueMap.needsUpdate)
})

test('reject stale clocks, unbound vertices and incomplete or invalid records',()=>{
  const data=observation(rows(),.5,1,out(),'first')
  data.surface.count=3
  assert.throws(()=>follow(target(),data),/recorded lip/)
  for(const corrupt of [p=>p.about.tissue.version++,p=>p.tissue_vertex[0]=3,p=>p.tissue_mix[0]=1.1,
    p=>p.tissue_rim_1[0]=NaN,p=>p.tissue_pose_0=p.tissue_pose_0.subarray(1),
    p=>p.tissue_pose_1[4]=Infinity]){
    const p=pack()
    corrupt(p)
    assert.throws(()=>target(p),/recorded lip/)
  }
})

test('only the measured seal changes the optical depth on a recorded exposure',()=>{
  const data=pack(),outlet=out()
  data.tissue_contact_0=new Float32Array([1,1,.25,.5])
  const lips=target(data)
  follow(lips,observation(rows(),.5,1,outlet,'first'))
  near(lips.recordedContact[0],.625)
  near(lips.recordedContact[1],.75)
  follow(lips,observation(rows(),1,.5,outlet,'first'))
  near(lips.recordedContact[0],.625)
  follow(lips,observation(rows(),1,1,outlet,'other'))
  assert.equal(lips.recordedContact,null)
  follow(lips,observation(rows(),1,1,outlet,'first'))
  follow(lips,null)
  assert.equal(lips.recordedContact,null)
  data.tissue_contact_0[0]=-1
  assert.throws(()=>target(data),/Invalid recorded/)
  data.tissue_contact_0=new Float32Array([1,1])
  assert.throws(()=>target(data),/Invalid recorded/)
})

test('filmed crease depth follows the same pair, tissue coverage and voice as the pose',()=>{
  const data=pack(),d=out()
  data.tissue_shade_0=new Uint8Array([128,48])
  const lips=target(data)
  assert.equal(lips.recordings.hasShade,true)
  lips.fold=new Uint8Array(10)
  lips.foldMap={needsUpdate:false}
  follow(lips,observation(rows(),.25,.5,d,'first'))
  assert.equal(lips.shaded,true)
  assert.equal(lips.fold[2],43)
  assert.equal(lips.fold[1],0)
  assert.equal(lips.foldMap.needsUpdate,true)
  follow(lips,observation(rows(),.9,1,d,'other'))
  assert.equal(lips.shaded,false)
  follow(lips,observation(rows(),.5,1,d,'first'))
  follow(lips,null)
  assert.equal(lips.shaded,false)
})

test('incomplete or incorrectly encoded crease data fails at load time',()=>{
  assert.equal(target().recordings.hasShade,false)
  for(const a of [new Uint8Array(1),new Uint16Array(2)]){
    const data=pack()
    data.tissue_shade_0=a
    assert.throws(()=>target(data),/recorded lip/)
  }
})

test('jaw limits reject stale dimensions and invalid support',()=>{
  for(const field of [new Float32Array(2),new Uint16Array(4),
    ...[[NaN,1,0,0],[1,1.1,0,0],[0,0,-.1,.7],[1,0,0,Infinity]].map(x=>new Float32Array(x))]){
    const data=pack()
    data.tissue_limit_0=field
    assert.throws(()=>target(data),/recorded lip/)
  }
})
