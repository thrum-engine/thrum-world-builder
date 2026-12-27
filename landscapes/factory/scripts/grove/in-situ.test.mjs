import test from 'node:test'
import assert from 'node:assert/strict'
import {Surface} from './mesh.mjs'
import {point} from './math.mjs'
import {growInSituFern,growInSituShrub,growInSituCreeper,retirePromoted} from './in-situ.mjs'

function mockLeafForms(){
  return Array.from({length:4},(_,slot)=>{
    const ox=(slot%2)*.5,oy=Math.floor(slot/2)*.5
    return [0,.1,.3,.55,.8,.94,1].map(t=>{
      const w=.24*Math.sin(Math.max(.05,t)*Math.PI)
      return {
        t,
        v:oy+.46-.42*t,
        samples:[
          {u:ox+.25-w*.5,x:-w},
          {u:ox+.25,x:0},
          {u:ox+.25+w*.5,x:w}
        ]
      }
    })
  })
}

function mockEnv({slopeX=.45,boulder=null,trunk=null,trailX=-20}={}){
  const ground=(x,z)=>2+slopeX*x
  const surface=(x,z,hit)=>{
    let y=ground(x,z)
    if(hit)hit.kind='ground'
    if(boulder){
      const d=Math.hypot(x-boulder.x,z-boulder.z)
      if(d<boulder.r){
        const dome=ground(boulder.x,boulder.z)+boulder.h*Math.sqrt(Math.max(0,1-(d/boulder.r)**2))
        if(dome>y){y=dome;if(hit)hit.kind='mineral'}
      }
    }
    return y
  }
  const slope=(x,z)=>{
    const e=.15,dx=(ground(x+e,z)-ground(x-e,z))/(2*e),dz=(ground(x,z+e)-ground(x,z-e))/(2*e)
    const grade=Math.hypot(dx,dz)
    return {dx,dz,grade,downX:grade>1e-4?-dx/grade:0,downZ:grade>1e-4?-dz/grade:0}
  }
  const surfaceNormal=(x,z,e=.08)=>{
    const gx=(surface(x+e,z)-surface(x-e,z))/(2*e),gz=(surface(x,z+e)-surface(x,z-e))/(2*e)
    return point(-gx,1,-gz).normalize()
  }
  return {
    ground,surface,surfaceNormal,slope,
    nearSolid:()=>({rise:boulder?boulder.h:0,kind:boulder?'mineral':'ground',dx:0,dz:0}),
    trunkRepel:(x,z,margin=.16)=>{
      if(!trunk)return null
      const dx=x-trunk.x,dz=z-trunk.z,dist=Math.hypot(dx,dz),clear=dist-trunk.r
      if(clear>=margin)return null
      const push=(margin-clear)/margin
      return {x:(dx/Math.max(dist,1e-4))*push,z:(dz/Math.max(dist,1e-4))*push,clearance:clear}
    },
    habitatAt:()=>({moisture:.78,sun:.45,shelter:.62,debris:.7}),
    landAt:()=>({soilDepth:.65,bedrock:.15,wetness:.72,fertility:.8}),
    lightAt:()=>({x:-.28,z:.08,sky:.52}),
    trailClearance:(x)=>Math.abs(x-trailX)-1.2,
    aboveWater:(x,z)=>ground(x,z)-.5,
    stepHeight:.23,playerRadius:.24,player:{stepHeight:.23,radius:.24}
  }
}

test('in-situ fern deflects fronds around uphill bank and boulder without piercing',()=>{
  const env=mockEnv({slopeX:.52,boulder:{x:.38,z:.05,r:.42,h:.58}})
  const parts={cane:new Surface('cane'),fern:new Surface('fern')}
  const res=growInSituFern({x:0,z:0,scale:1,key:'1001'},env,null,parts)
  assert(res.fronds>=14,'Expected full fern crown')
  assert(res.deflected>0,'Expected uphill/boulder fronds to deflect instead of piercing')
  assert(parts.fern.i.length>200)
  // Every frond vertex must remain finite and keep unit normals
  for(let i=0;i<parts.fern.p.length;i+=3){
    assert(Number.isFinite(parts.fern.p[i])&&Number.isFinite(parts.fern.p[i+1])&&Number.isFinite(parts.fern.p[i+2]))
    const nLen=Math.hypot(parts.fern.n[i],parts.fern.n[i+1],parts.fern.n[i+2])
    assert(nLen>.95&&nLen<1.05,'Expected normalized frond normal')
  }
})

test('in-situ shrub roots along bank slope, avoids trunk and populates LeafSpace blades',()=>{
  const env=mockEnv({slopeX:.42,boulder:{x:.45,z:.2,r:.38,h:.48},trunk:{x:-.42,z:-.12,r:.26}})
  const parts={cane:new Surface('cane'),salal:new Surface('salal')}
  const res=growInSituShrub({x:0,z:0,scale:1,key:'2002'},env,mockLeafForms(),parts)
  assert(res.canes>=5&&res.leaves>=40,'Expected articulated multi-cane shrub')
  assert(res.avoided>0,'Expected obstacle avoidance near trunk/boulder')
  assert(parts.cane.i.length>0&&parts.salal.i.length>0)
})

test('in-situ creeper hugs boulder and steep bank, avoids trail and works in both biomes',()=>{
  const env=mockEnv({slopeX:.55,boulder:{x:-.55,z:.1,r:.65,h:.42},trailX:2.2})
  // River Bend woodland creeper
  const forest={cane:new Surface('cane'),salal:new Surface('salal')}
  const fRes=growInSituCreeper({x:0,z:0,key:'3003'},env,mockLeafForms(),forest,false)
  assert(fRes.runners>=3&&fRes.leaves>=12,'Expected leafy woodland runners')
  assert(fRes.onSolid>0,'Expected runner to crawl over the adjacent boulder')
  for(let i=0;i<forest.cane.p.length;i+=3){
    assert(env.trailClearance(forest.cane.p[i])>.05,'Runner must stay off the worn trail')
  }
  // Cinder Reach alien volcanic tendril
  const cinder={stipe:new Surface('stipe'),wax:new Surface('wax')}
  const cRes=growInSituCreeper({x:0,z:0,key:'4004'},env,null,cinder,true)
  assert(cRes.runners>=3&&cRes.leaves>=8,'Expected alien basalt tendrils with wax scales')
  assert(cinder.stipe.i.length>0&&cinder.wax.i.length>0)
})

test('retirePromoted compacts plants.bin while preserving nested LOD prefixes',()=>{
  const bank=Buffer.alloc(5*28)
  for(let i=0;i<5;i++){
    bank.writeBigUInt64LE(BigInt(100+i),i*28)
    bank.writeFloatLE(i*2,i*28+8)
  }
  const draws=[
    {mesh:'mesh-fern-2-0-fern',bank:[0,3],band:[.8,.3,0,5]},
    {mesh:'mesh-fern-2-1-fern',bank:[0,5],band:[.8,.3,5,15]},
    {mesh:'mesh-salal-0-0-salal',instances:[{key:'999',root:[0,0,0],scale:1,yaw:0}]}
  ]
  const res=retirePromoted(draws,bank,new Set(['101','104']))
  assert.equal(res.retired,2)
  assert.equal(res.bytes.length,3*28)
  assert.deepEqual(res.draws[0].bank,[0,2]) // keys 100, 102 remain from first 3
  assert.deepEqual(res.draws[1].bank,[0,3]) // keys 100, 102, 103 remain from all 5
  assert.equal(res.draws[2].mesh,'mesh-salal-0-0-salal')
  assert.equal(res.bytes.readBigUInt64LE(0),100n)
  assert.equal(res.bytes.readBigUInt64LE(28),102n)
  assert.equal(res.bytes.readBigUInt64LE(56),103n)
})
