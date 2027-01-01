import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,mkdirSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {sha} from './files.mjs'
import {growPatches} from './sdk/patches.mjs'
import {conceptKit,studies} from './sdk/concepts.mjs'
import {validateProduction} from './sdk/validate.mjs'
import {revise} from './sdk/propose.mjs'
import {publishGame} from './sdk/managed.mjs'
import {selection} from './sdk/inspect.mjs'
import {pack} from './sdk/compile.mjs'
import {stock} from './sdk/stock.mjs'

const world={grid:{origin:[-20,-20],width:40,length:40}}
const source={physical:{world,spec:{seed:11}},registry:{pine:{radius:1.75}}}
const clear=[{x:0,z:0,cos:1,sin:0,w:4,d:2}]
const patch={id:'bank',kit:'seedling',bounds:[-20,-20,20,20],spacing:1.2,density:.9,lod:1}
const stub={schema:2,id:'seedling',scope:'private',biome:'local',license:'reference-only',kind:'family',
  entry:'a.glb',rights:{decision:'private-review',source:'1'.repeat(64)},semantics:{members:{
    form:{model:'a.glb',lods:['a-far.glb'],growth:'tree',radius_m:.65,root_radius_m:.1,pivot:'ground',triangles:12}}},
  budgets:{models:{'a.glb':{triangles:12},'a-far.glb':{triangles:6}}}}
const ground=(x,z)=>1+z*.01
const context={source,kept:[{asset:'pine',x:-8,z:-8,scale:[1,1,1]}],clear,paved:{at:x=>x>14?255:0},ground,
  study:{why:(x,z)=>({height:ground(x,z),slope:.01,highDepth:z>6?.2:0,meanDepth:z>12?.1:0,storm_damage:x>4?.8:0})},
  stock:{kit:()=>({scene:stub.semantics,manifest:stub})}}

function game(t){
  const root=mkdtempSync(join(tmpdir(),'grove-reference-plants-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const images={'a.glb':'near','a-far.glb':'far','scene.json':JSON.stringify(stub.semantics),LICENSE:'Study only'}
  const files=Object.fromEntries(Object.entries(images).map(([name,value])=>[name,sha(value)]))
  const manifest=JSON.stringify({...stub,files})
  const pin=sha(manifest)
  const dir=join(root,'build/grove/concepts/seedling',pin)
  mkdirSync(dir,{recursive:true})
  for(const [name,data] of Object.entries({...images,'manifest.json':manifest}))writeFileSync(join(dir,name),data)
  return {root,dir,pin}
}

test('adding density preserves poses and keeps the yard, existing stems and tides clear',()=>{
  const params={...patch,scale:[1,1],clumps:{size:4,contrast:.81}}
  const a=growPatches([{...params,density:.44}],context)
  const b=growPatches([params],context)
  assert(a.instances.length>95&&a.instances.length<b.instances.length)
  assert.deepEqual(b.instances.slice(0,a.instances.length),a.instances)
  const [summary]=b.report
  assert.equal(summary.placed+Object.values(summary.rejected).reduce((a,b)=>a+b),summary.sampled)
  assert.equal(b.models.size,1)
  assert.equal([...b.models.values()][0].triangles,6)
  for(const p of b.instances){
    assert(p.z<=6&&p.x<=14)
    assert(Math.abs(p.x)>4||Math.abs(p.z)>2)
    assert(Math.hypot(p.x+8,p.z+8)>1.75)
    assert(ground(p.x,p.z)-p.y>=.018)
    assert.equal(p.scale[1],p.x>4?1-.32*.8:1)
  }
  for(const [flood,high] of [['periodic',12],['wet',20]]) {
    const {instances}=growPatches([{...params,flood,ranges:{height:[1.07,1.3]}}],context)
    assert(instances.length>50)
    assert(instances.every(p=>p.z>=7&&p.z<=high))
  }
})

test('authoring invalid sites or missing plant tiers produces explicit decisions',()=>{
  const data={schema:1,worlds:{river:{}}}
  const out=revise(data,'river','patches',[{op:'add',id:patch.id,value:patch}])
  assert.deepEqual(out.data.worlds.river.patches,[patch])
  assert.deepEqual(data.worlds.river,{})
  for(const extra of [{height:2},{spacing:0},{density:2}]){
    assert.throws(()=>validateProduction({schema:1,worlds:{river:{patches:[{...patch,...extra}]}}}))
  }
  for(const extra of [{bounds:[0,0,20,21]},{members:['b']},{ranges:{slope:[.3,.1]}},
    {ranges:{imaginary:[0,1]}},{minimum:9000},{lod:3}]){
    assert.throws(()=>growPatches([{...patch,...extra}],context))
  }
  assert.throws(()=>growPatches([patch,patch],context),/Duplicate/)
})

test('a pinned private kit stages only the requested LOD and refuses altered bytes',t=>{
  const {root,dir,pin}=game(t)
  const outputs=new Map(),concepts={seedling:pin}
  const shelf=stock(outputs,{},null,studies(root,{concepts}))
  const layer=growPatches([patch],{...context,stock:shelf})
  const [specimen]=layer.models.values()
  assert.match(specimen.model(),/seedling::A_FAR$/)
  assert.deepEqual([...outputs.keys()],['assets/world/stock/seedling/license.txt','assets/world/stock/seedling/a-far.glb'])
  assert.equal(shelf.receipt()[0].concept,pin)
  const grid={x:0,z:0}
  const name='assets/world/river/'+specimen.asset+'-p0.data.bin'
  outputs.set(name,pack(layer.instances,grid))
  publishGame(root,outputs,{worlds:[{id:'river',groups:[specimen],terrain:{grid},staging:{anchors:{}}}]})
  const item=selection(root,'river',layer.instances[2].id)
  assert.deepEqual([item.patch,item.kit,item.member,item.lod],['bank','seedling','form',1])
  assert.throws(()=>studies(root,{concepts,pins:{seedling:{}}}),/Both private/)
  writeFileSync(join(dir,'a.glb'),'revised')
  assert.throws(()=>conceptKit(root,'seedling',pin),/Changed private study/)
  assert.throws(()=>conceptKit(root,'seedling','0'.repeat(64)),/Rebuild/)
})
