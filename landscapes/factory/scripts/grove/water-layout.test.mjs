import test from 'node:test'
import assert from 'node:assert/strict'
import {survey,section} from './survey.mjs'
import {gradeLayout,compileLayout,featureDistance} from './layout.mjs'
import {waterProfiles} from './path-profile.mjs'
import {throughFlow,current} from './current.mjs'
import {driveWater,surfaceField} from './wake.mjs'

const grid={origin:[-16,-16],width:32,length:32,step:1}
const river={course:[[-16,7],[16,7]],width:6,depth:1,fall:.003,datum:14}
const trail={width:2,offset:2,side:1,enabled:false}
const pond={id:'pool',kind:'pond',center:[-7,5],radius:4,depth:1,feather:3}
const stream={id:'inlet',kind:'stream',points:[[-7,5],[-5.7,-2.4],[7,-9]],width:3,depth:.48}
const world={seed:907,grid,river,trail,features:[pond,stream]}
const at=(x,z)=>x+16+33*(z+16)
function heights(w=world){
  const h=Float32Array.from({length:33**2},(_,i)=>Math.abs(i%33-23)<3?12:15)
  return survey(w,{h})
}

test('a datum moves procedural bed and stage together while imported elevations stay absolute',()=>{
  const w={...world,trail:{...trail,enabled:true},relief:{height:3,slope:.2,weathering:0},bars:[],edits:[],
    views:[{x:0,z:0,pitch:-11,yaw:83,height:1.6}]}
  const datum=survey(w),relative=survey({...w,river:{...river,datum:0}})
  assert(datum.h.every((y,i)=>y===Math.fround(relative.h[i]+14)))
  assert.equal(datum.rows[4].stage,section(w,-12).stage)
  const imported=heights(w)
  assert.equal(imported.h[at(0,-12)],15)
  assert.equal(imported.rows[4].stage,datum.rows[4].stage)
})

test('a stream joins a pool and a deeper river on one absolute stage without filling either',()=>{
  const data=heights(),before=data.h.slice(),h=gradeLayout(world,data)
  assert.deepEqual(data.h,before)
  assert(h.every((n,i)=>n<=before[i]))
  assert.equal(h[at(7,-9)],12)
  assert.equal(h[at(-7,5)],Math.fround(13-.003*5))
  assert.equal(h[at(-15,5)],15)
  assert.deepEqual(h,gradeLayout({...world,features:[stream,pond]},data))
  assert.deepEqual(h,gradeLayout({...world,features:[pond,{...stream,points:stream.points.toReversed()}]},data))
  const [channel,pool]=waterProfiles(world,{...data,h})
  assert(channel.wet&&channel.samples>30&&channel.minDepth>.23)
  assert.equal(pool.minDepth,1)
  assert.equal(pool.maxDepth,1)
  const [dry]=waterProfiles(world,data,{resolution:4,height:(x,z)=>14-.003*z+Math.max(-.45,.05-2*Math.abs(x-.25))})
  assert(!dry.wet)
  assert.equal(dry.shallowest[0],.25)
  assert.equal(dry.minDepth,-.05)
})

test('fords and pad interiors respect newly excavated beds and a legacy trail stays dry',()=>{
  const path={id:'cross',points:[[-13,5],[1,5]],width:2}
  const data=heights()
  assert.throws(()=>gradeLayout({...world,paths:[path]},data),/mark a ford/)
  const h=gradeLayout({...world,paths:[{...path,crossing:'ford'}]},data)
  assert.equal(h[at(-7,5)],gradeLayout(world,data)[at(-7,5)])
  const pad={id:'camp',kind:'pad',center:[-7,5],size:[3,3],elevation:15}
  assert.throws(()=>gradeLayout({...world,features:[pond,pad]},data),/pad enters water/)
  const active={...world,trail:{...trail,enabled:true}}
  const x=section(active,0).path
  const flooded={...active,features:[{...pond,center:[x,0]}]}
  assert.throws(()=>gradeLayout(flooded,heights(flooded)),/floods the trail/)
})

test('water features require a stage, resolvable beds and finite dimensions',()=>{
  for(const f of [{...pond,radius:1.9},{...pond,depth:0},{...pond,feather:.5},{...pond,depth:Infinity},
    {...pond,size:[5,9]},{...pond,radius:undefined,size:[2,8]},{...pond,yaw:NaN},
    {...stream,width:2.9},{...stream,points:[[0,1],[0,1]]},{...stream,course:stream.points}])
    assert.throws(()=>compileLayout({...world,features:[f]}))
  assert.throws(()=>compileLayout({...world,river:{enabled:false}}),/active river/)
  assert.throws(()=>compileLayout({...world,river:{...river,speed:-1}}),/speed/)
})

test('a rotated pond follows the long axis and fades to unchanged ground',()=>{
  const {radius,...base}=pond
  const w={...world,features:[{...base,size:[13,5],yaw:90}]}
  const [site]=compileLayout(w).water
  const h=gradeLayout(w,heights(w))
  assert.equal(featureDistance(site,-7,5),-2.5)
  assert.equal(featureDistance(site,-7,10),-1.5)
  assert.equal(featureDistance(site,-2,5),2.5)
  assert(h[at(-7,10)]<13.9)
  assert(h[at(-2,5)]>14)
  assert.equal(h[at(-1,5)],15)
})

test('through flow follows only wet edges on the 00–11 split, including divided channels',()=>{
  const mask=rows=>{
    const data=new Float32Array(rows.length*rows[0].length*4)
    for(const [i,c] of [...rows.join('')].entries())data[4*i]=c==='w'?-1:1
    return [...throughFlow(data,rows[0].length,rows.length)]
  }
  assert.deepEqual(mask(['w..','.w.','..w']),[1,0,0,0,1,0,0,0,1])
  assert(!mask(['..w','.w.','w..']).some(Boolean))
  const rows=['wwwww','w...w','w.w.w','w...w','wwwww']
  assert.deepEqual(mask(rows),[1,1,1,1,1, 1,0,0,0,1, 1,0,0,0,1, 1,0,0,0,1, 1,1,1,1,1])
})

test('a closed basin takes no discharge, roughness or rock wake from a nearby river',()=>{
  const nx=19,nz=27
  function run(withPool){
    const chart=new Float32Array(4*nx*nz)
    const marks=new Uint8Array(2*nx*nz),power=new Float32Array(nx*nz)
    for(let i=0;i<nx*nz;i++){
      const x=i%nx,z=Math.floor(i/nx)
      chart[4*i]=x>=5&&x<10?-.8:withPool&&x>=11&&x<=14&&Math.abs(z-13)<=6?-.7:.8
    }
    const stats=driveWater(chart,nx,nz,1,[0,0],world,[{asset:'rock-2',x:9,z:9,radius:1.22}],{marks,power,guard:2})
    return {chart,marks,power,...stats}
  }
  const a=run(false),b=run(true)
  assert.equal(b.velocity.disconnectedSamples,4*13)
  assert.deepEqual(b.flow,a.flow)
  assert(b.wake.visits>0&&b.power.some(n=>n>0))
  assert(b.flow.maxErrorM3s<1e-6&&b.flow.closedRows===nz-4)
  assert.deepEqual(b.marks,a.marks)
  assert.deepEqual(b.power,a.power)
  for(let i=0;i<nx*nz;i++)for(const c of [2,3])assert.equal(a.chart[4*i+c],b.chart[4*i+c])
  assert.deepEqual(current(a.chart,nx,nz,1,{...river,speed:0}).rangeM3s,[0,0])
})

test('the portable water atlas samples the same datum and leaves isolated water at rest',()=>{
  const w={...world,features:[pond]}
  const data=heights(w),h=gradeLayout(w,data)
  const {bytes,info}=surfaceField({...data,h},w,[],{subdivision:2})
  const [x,z]=info.origin
  const k=4*((-7-x)+(5-z)*info.size[0])/info.step
  assert.deepEqual([...bytes.subarray(k,k+4)],[128,128,0,0])
  assert(info.preWake.disconnectedSamples>20&&info.moving>0)
})
