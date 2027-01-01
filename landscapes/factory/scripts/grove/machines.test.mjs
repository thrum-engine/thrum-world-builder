import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,readFileSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {fileHash,json} from './files.mjs'
import {publishKit,verifyLibrary} from './kit.mjs'
import {generateMachine} from './machines/index.mjs'
import {inspectCycle,cycle} from './machines/cycle.mjs'
import {planRoutes,vehicles,waypoints} from './machines/routes.mjs'
import {routeMap} from './machines/route-map.mjs'
import {box,clearance} from './machines/site.mjs'
import {shapeHydrology,measureHydrology} from './hydrology.mjs'
import {survey} from './survey.mjs'

const boat={name:'inlet',kit:'skiff',start:[25,42],end:[25,6],yaw:0,speed:5,
  dock:{id:'pier',which:'start',maxStep:1.15,wadingDepth:.65}}
const truck={name:'depot',kit:'delivery-cart',start:[48,42],end:[48,6],speed:6}
function fixture(){
  const world={grid:{step:1,origin:[9,-9],width:64,length:64},seed:863,
    river:{course:[[-9,25],[55,25]],width:9,depth:2,datum:0,fall:0},
    trail:{enabled:false,width:1,side:1,offset:200}}
  const h=Float32Array.from({length:65*65},(_,i)=>i%65<25?-1.8:1.3-.06*(Math.floor(i/65)-51))
  const controls={kind:'coast',low:-.5,mean:0,high:.62,surge:1.55,events:0}
  const banks=shapeHydrology(world,survey(world,{h}),controls)
  const source={h,...measureHydrology(world,{h},banks)}
  const settlementReport={streets:[{id:'quay',speed:6,limit:.125}],graph:{
    nodes:[[48,1.3,42],[48,3.46,6]],edges:[{from:0,to:1,id:'quay',kind:'road',width:5.8}]}}
  const spec={id:'harbour',hydrology:banks.report.controls,settlementReport}
  const decks=[{id:'pier',points:[[40,42],[26.25,42]],width:1.8,levels:[1.4,.92]}]
  return {world,source,spec,decks}
}

test('published machines assemble on named sockets, drive and dock at 60 Hz and wind without interference',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-machines-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const library=join(dir,'stock')
  for(const id of ['skiff','delivery-cart','dock-winch']){
    const proof=await generateMachine(id,dir,{lod:2})
    for(const audit of Object.values(proof.models)){
      assert.equal(audit.assemblies,1)
      assert.equal(audit.nonManifold,0)
      assert.equal(audit.boundary,0)
    }
    const {manifest}=await publishKit(proof.kit,library)
    assert.equal(manifest.schema,2)
    for(const name of json(proof.kit).payload)
      assert.equal(manifest.files[name],fileHash(join(dir,id,name)))
  }
  await verifyLibrary(library)
  await t.test('a full reverse crank sweep approaches its frame within millimetres and detects a misplaced bearing',async()=>{
    const report=await cycle(library,'dock-winch',{turns:-2})
    assert(report.ok)
    assert.equal(report.steps,270)
    assert(report.sweep.minimum>.001&&report.sweep.minimum<.01)
    assert(report.travel<0&&report.drift<1e-8)
    const kit=json(join(dir,'dock-winch','kit.json'))
    kit.semantics.sockets[kit.semantics.joints[0].socket][1]-=.12
    const conflict=await inspectCycle(kit.semantics,file=>readFileSync(join(dir,'dock-winch',file)))
    assert(!conflict.ok)
    assert(conflict.issues.some(i=>i.code==='HANDLE_SOCKET'))
    assert(conflict.issues.some(i=>i.code==='SWEEP_RISK'))
  })
  const land=fixture(),requests=[boat,truck],kits=vehicles(library,requests)
  await t.test('tide changes boarding height, preserves prop clearance and submerges a low road',async()=>{
    const low=planRoutes({...land,tide:'low'},kits,requests)
    assert(low.ok,JSON.stringify(low.routes.map(r=>r.issues)))
    const [skiff,cart]=low.routes
    assert(Math.abs(skiff.clearance.underKeel-1.10)<1e-5)
    assert(Math.abs(skiff.clearance.underProp-.92)<1e-5)
    assert(skiff.dock.step<-.9&&skiff.dock.gap<.6)
    assert(cart.maximum.grade>.059&&cart.maximum.grade<.061)
    assert(cart.clearance.suspension>.07)
    for(const r of low.routes){
      assert(r.miss<.32)
      assert.equal(r.steps*low.stepSeconds,r.seconds)
      assert(r.maximum.speed<=6.01)
    }
    const rust=waypoints([low])
    assert(rust.includes('pub fn harbour_inlet()'))
    assert(rust.includes('Vec3::lit(-16.0, -0.5, 19.0)'))
    assert.deepEqual(planRoutes({...land,tide:'low'},kits,requests),low)
    const peak=planRoutes({...land,tide:'surge'},kits,requests)
    assert(peak.routes[0].ok)
    assert(Math.abs(peak.routes[0].dock.submerged-.63)<1e-5)
    assert(peak.routes[1].issues.some(i=>i.code==='ROAD_SUBMERGED'))
    assert.throws(()=>waypoints([peak]),/failed route/)
    const map=join(dir,'route.png')
    await routeMap(peak,map)
    assert.equal(readFileSync(map).toString('ascii',1,4),'PNG')
  })
  await t.test('closed channels, impassable docks, missing roads and broken wheel definitions are surfaced',()=>{
    const probe=(site,route)=>planRoutes(site,kits,[route]).routes[0].issues.map(i=>i.code)
    const blocked={...land,solids:[box('dam',41,26,66,2)]}
    assert.deepEqual(probe(blocked,boat),['NO_NAVIGABLE_CHANNEL'])
    assert(probe({...land,tide:'surge'},{...boat,dock:{id:'pier',which:'start'}}).includes('DOCK_SUBMERGED'))
    assert.deepEqual(probe({...land,spec:{id:'estuary'}},truck),['NO_ROADS'])
    const bad=structuredClone(kits)
    bad[truck.kit].physics.track*=1.2
    assert.throws(()=>planRoutes(land,bad,[truck]),/Wheel centres/)
    assert.throws(()=>planRoutes(land,kits,[{...boat,dock:{...boat.dock,maxStep:-2}}]),/maxStep/)
  })
})

test('machine authoring rejects malformed options and tests rotated obstacles with all axes',async()=>{
  await assert.rejects(generateMachine('skiff','.',{lod:3}),/Expected seed/)
  await assert.rejects(generateMachine('bike','.'),/Unknown machine/)
  const a=box('a',0,0,2,6,Math.PI/2),b=box('b',0,2.1,2,2)
  assert(Math.abs(clearance(a,b)-.1)<1e-5)
  assert(clearance(a,box('c',1,0,1,1))<0)
})
