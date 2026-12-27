import test from 'node:test'
import assert from 'node:assert/strict'
import {patchProbe} from './patch.mjs'
import {landSurvey,landReader} from './land.mjs'
import {rooting,fitGrowth} from './rooting.mjs'
import {rule,fit,explainPoint,distributeSites} from './placement.mjs'

const soil={soilDepth:1.2,bedrock:0,wetness:.57,fertility:.92}
const empty={soilDepth:.02,bedrock:1,wetness:.12,fertility:.12}
const close=(a,b)=>assert(Math.abs(a-b)<1e-8,a+' != '+b)

test('a patch counts only contiguous usable ground, with area, volume and lateral support',()=>{
  const read=f=>patchProbe(2,(x,z)=>f(x,z)?soil:null)(0,0)
  const full=read(()=>true),half=read(x=>x<=0),strip=read((x,z)=>Math.abs(z)<.55)
  close(full.coverage,1);close(full.area,4*Math.PI)
  close(full.balance,1);close(full.soilVolume,1.2*full.area)
  assert(half.balance<.5&&strip.balance<half.balance)
  assert.deepEqual(half,read(x=>x!==.5)) // deep but disconnected
  assert.deepEqual(read((x,z)=>!x&&!z),read((x,z)=>x===z)) // corner only
  assert.equal(read((x,z)=>x||z).coverage,0)
  assert.throws(()=>patchProbe(0,()=>soil),/positive/)
})

test('coarse soil is reproducible and independent of trees and the sampling rectangle',()=>{
  const grid={origin:[-6,-6],step:1,width:12,length:12}
  const land=rise=>landSurvey({seed:11},{grid,river:{enabled:false}},{
    nx:13,nz:13,rows:Array.from({length:13},()=>({stage:0})),
    h:Float32Array.from({length:169},(_,i)=>rise*(i%13))},new Float32Array(169).fill(.55))
  const flat=land(0),cliff=land(1.75)
  const query=landReader(flat.meta,flat.buffer)
  assert.deepEqual(flat.buffer,land(0).buffer)
  assert.deepEqual(flat.at(-.2,.3),query(-.2,.3))
  assert.equal(query(-6.01,0),undefined)
  assert(query(6,6).soilDepth>1)
  assert(cliff.at(0,0).soilDepth<.1&&cliff.at(0,0).bedrock>.9)
  assert.throws(()=>landReader(flat.meta,new Uint8Array(0)),/survey/)
})

test('carrying capacity distinguishes a lip, connected shelf, fertile flat, stress and a flat slab',()=>{
  const calc=(fn,grade=.1,kind='fir')=>rooting(fn,kind)(0,0,grade)
  const plain=calc(()=>soil),pocket=calc((x,z)=>Math.hypot(x,z)<1.9?soil:empty)
  const strip=calc((x,z)=>Math.abs(z)<.65?soil:empty)
  assert(plain.limit>34)
  assert(pocket.limit>3&&pocket.limit<12)
  assert(strip.limit<pocket.limit)
  assert(calc(()=>({...soil,fertility:.05})).limit<pocket.limit)
  assert.equal(calc(()=>empty).survival,0)
  assert.equal(calc(()=>soil,1.23).limit,0)
  assert(calc(()=>({...soil,soilDepth:.31} ),.32,'parasol').limit>calc(()=>({...soil,soilDepth:.31}),.32).limit)
  assert.equal(calc((x,z)=>x||z?soil:empty).limit,0)
})

test('a fallback uses an available younger model and respects both scale contracts',()=>{
  const forms={snag:{height:4,role:'snag'},old:{height:28},small:{height:3},young:{height:6}}
  const p=fitGrowth(forms,'old',1.14,.91,6.3)
  assert.equal(p.asset,'young')
  assert(Math.round(p.s*4096)/4096*6<=6.3)
  close(p.sy/p.s,.91/1.14)
  assert.equal(fitGrowth(forms,'old',1,1,4.35).asset,'small')
  assert.equal(fitGrowth({old:forms.old},'old',1,1,3),undefined)
  assert.deepEqual(fitGrowth(forms,'snag',1,.98,9),{asset:'snag',s:1,sy:.98})
})

const world={seed:931,grid:{origin:[-32,-32],width:64,length:64},
  river:{course:[[-32,0],[32,0]],width:9,fall:0},trail:{side:1,width:1.9,offset:8}}
const env={world,solids:[],height:(x,z)=>2+.01*z,coarse:()=>2,canopy:'fir',
  land:(x,z)=>x>10?empty:soil,habitat:(x,z)=>[(x+32)/64,.7,.1,.23]}
const layer={schema:1,id:'camp',asset:'bivouac',spacing:6,radius:.5,prefer:{moisture:[.8,.2]},
  patch:{radius:2,filters:{soilDepth:[.1,2.55]},clear:true},
  filters:{balance:[.1,1],soilVolume:[1,40]},forms:[{asset:'tent',radius:1.4,filters:{area:[11,13],rise:[0,.13]}}]}
test('terrain, obstacles, alternatives, ranking and explanations agree on the same point',()=>{
  const at=(x,z=0,e=env)=>explainPoint(e,x,z,layer).layer
  assert.equal(at(0).site.asset,'tent')
  assert.equal(at(10).site.asset,'bivouac')
  assert.equal(at(10).attempts[0].failed[0].name,'area')
  assert.equal(at(11).rejected,'balance')
  const near={...env,solids:[{id:'trunk',x:-1,z:0,radius:.19}]}
  assert.equal(at(0,0,near).site.asset,'bivouac')
  assert.equal(at(0,0,near).attempts[0].blocker,'trunk')
  assert.equal(at(-1,0,near).rejected,'occupied')
  assert.equal(at(-31.9).rejected,'edge')
  assert.throws(()=>explainPoint(env,32,1,layer),/map/)
  assert.throws(()=>fit({...env,land:undefined},rule(layer)),/land survey/)
  assert.throws(()=>rule({...layer,patch:undefined}),/channel/)
  assert.throws(()=>rule({...layer,patch:{radius:3,foo:0}}),/patch field/)
  assert.throws(()=>rule({...layer,prefer:{rise:[1,1]}}),/ideal/)
  assert.throws(()=>rule({...layer,forms:[{asset:'shed',radius:3.1}]}),/footprint/)
})
test('form and soft preference selection replay across crops with a halo',()=>{
  const all=distributeSites(env,layer),base=distributeSites(env,{...layer,prefer:{}})
  assert(all.sites.length>9)
  assert.notDeepEqual(all.sites.map(s=>s.id),base.sites.map(s=>s.id))
  assert(all.sites.every(q=>q.suitability>=0&&q.suitability<=1))
  assert.deepEqual(all.sites.filter(q=>q.x<0),distributeSites(env,layer,[-32,-32,0,32]).sites)
  assert.deepEqual(all.sites.filter(q=>q.x>=0),distributeSites(env,layer,[0,-32,32,32]).sites)
  const d=distributeSites(env,layer)
  assert.deepEqual(all,d)
})
