import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {build,sample,section} from './terrain.mjs'
import {populate} from './banks.mjs'
import {key,wanted,tier,walk,distanceTo,collisionRule,keyForStem} from './habitat.mjs'

test('repeatable placement across cell seams, grounded plants, protected trail',()=>{
  const r=JSON.parse(readFileSync(new URL('../../../examples/world/world.json',import.meta.url)))
  const data=build(r)
  const c={id:'test',bounds:[-20,-40,40,20],seed:409,logs:[],sites:[],
    density:{cobble:1,sedge:1,fern:1,twig:1}}
  const a=populate(r,data,c)
  assert.deepEqual(populate(r,data,c),a)
  assert.equal(Object.keys(a.cells).length,9)
  const seen=new Set()
  for(const [name,items] of Object.entries(a.cells))for(const p of items){
    assert.equal(key(p.x,p.z),name)
    assert.ok(!seen.has(p.id))
    seen.add(p.id)
    assert.ok(Math.abs(sample(data,r,p.x,p.z)-p.y)<.000051)
    if(p.kind==='fern'||p.kind==='sedge'){
      assert.ok(p.y+p.z*r.river.fall>.1699)
      assert.ok(Math.abs(section(r,p.z).path-p.x)>=r.trail.width/2+p.size-.0001)
    }
  }
  for(const kind of Object.keys(c.density))assert.ok(a.counts[kind]>0)
  assert.ok(a.solids.length>0&&a.solids.every(p=>seen.has(p.id)))
})
test('streaming preloads ahead, retains on reversal and ultimately releases',()=>{
  assert.equal(key(-.001,-20),'-1_-1')
  const has=(x,dir,held=[])=>wanted(['1_0'],x,5,dir,0,new Set(held)).length
  assert.equal(has(-9,1),1)
  assert.equal(has(-9,-1),0)
  assert.equal(has(-9,-1,['1_0']),1)
  assert.equal(has(-15,-1,['1_0']),0)
  assert.equal(tier(12),'mid')
  assert.equal(tier(12,'near'),'near')
  assert.equal(tier(25,'mid'),'hidden')
})
test('a fast step cannot skip a log, clearing and restoring change contact without visuals',()=>{
  const log={id:'log',x:-2,z:0,endX:2,endZ:0,radius:.22}
  const edits=new Set()
  const allowed=collisionRule({fall:0,solids:[log]},()=>1,edits,new Map())
  const cross=()=>walk(0,-5,0,10,allowed)
  assert.ok(distanceTo(log,0,cross().z)>=.24 && cross().z<0)
  assert.ok(Math.abs(distanceTo(log,3,0)-.78)<1e-6)
  edits.add('log')
  assert.ok(Math.abs(cross().z-5)<1e-6)
  edits.clear()
  assert.ok(cross().z<0)
})
test('deep water, steep ground and tree trunks block walking',()=>{
  const move=(ground,stems=new Map())=>walk(1,1,2,0,collisionRule({fall:0,solids:[]},ground,new Set(),stems)).x
  assert.ok(move(x=>1.5-x)<1.9)
  assert.ok(move(x=>x<2?1:2)<2)
  assert.ok(move(()=>1,new Map([[keyForStem(2,1),[{x:2,z:1,radius:.2}]]]))<1.6)
})
