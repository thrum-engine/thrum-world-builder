import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,mkdtempSync,rmSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {build,sample} from './terrain.mjs'
import {generate,inspect} from './export.mjs'
const valley=new URL('../../../examples/world/world.json',import.meta.url)
const creek=new URL('./creek.json',import.meta.url)
const recipe=url=>JSON.parse(readFileSync(url))
for(const url of [valley,creek]){
  const r=recipe(url)
  test(r.name+' has a connected centreline and dry walk',()=>{
    const d=build(r),checks=inspect(r,d)
    assert.ok(checks.views.every(v=>v.dryMetres>0))
    assert.ok(checks.minChannelDepth>0.4)
    assert.ok(checks.minTrailClearance>1)
    assert.ok(checks.maxTrailGrade<0.15)
    for(let i=0;i<d.h.length;i++){
      assert.ok(Number.isFinite(d.h[i]))
      if(d.h[i]<=d.rows[Math.floor(i/d.nx)].stage)assert.equal((d.surface[i]>>8)&255,0)
    }
  })
}
test('00 to 11 triangle interpolation',()=>{
  const data={nx:2,nz:2,h:[0,1,2,4]},r={grid:{origin:[0,0],step:1}}
  assert.equal(sample(data,r,.5,.5),2)
  assert.equal(sample(data,r,.75,.25),1.5)
  assert.equal(sample(data,r,.25,.75),2)
})
test('repeatable packets, matching portable payload and Thrum headers',t=>{
  const dir=mkdtempSync(join(tmpdir(),'world-test-'))
  t.after(()=>rmSync(dir,{recursive:true}))
  const {folder,report}=generate(creek,dir)
  assert.deepEqual(generate(creek,dir).report,report)
  const read=f=>readFileSync(join(folder,f))
  const ground=read('ground.bin')
  assert.deepEqual(ground.subarray(0,28),read('surface.bin').subarray(0,28))
  assert.deepEqual([0,4,8].map(i=>ground.readInt32LE(i)),[1,257,513])
  assert.deepEqual([12,16,20,24].map(i=>ground.readFloatLE(i)),[.5,-64,0,-192])
  assert.deepEqual(ground.subarray(28),read('height.f32'))
})
test('seed changes relief and invalid course fails early',()=>{
  const r=recipe(creek)
  assert.notDeepEqual(build(r).h,build({...r,seed:66}).h)
  r.river.course.reverse()
  assert.throws(()=>build(r))
})

import {writeFileSync} from 'node:fs'
import {run} from './batch.mjs'
import {variation,evaluate} from './variants.mjs'
import {protectedChanges} from './measure.mjs'
test('seeded layout replaces manually positioned features',()=>{
  const base=recipe(creek)
  const controls={mode:'valley',seed:295}
  const generated=variation(base,controls)
  assert.deepEqual(generated,variation({...base,bars:[],views:[],river:{...base.river,course:[]}},controls))
  assert.deepEqual(evaluate(generated).issues,[])
  assert.notDeepEqual(base.river.course,generated.river.course)
})
test('ridge passes preserve original reach and trail elevations',()=>{
  const r=recipe(valley),a=build(r),b=build(variation(r,{mode:'ridges',seed:890}))
  assert.deepEqual(a.rows,b.rows)
  assert.notDeepEqual(a.h,b.h)
  for(const [j,row] of a.rows.entries()){
    for(const x of [row.center,row.path]){
      const k=j*a.nx+Math.round((x-r.grid.origin[0])/r.grid.step)
      assert.equal(a.h[k],b.h[k])
    }
  }
})
test('a pinned local change respects protection, caches, and detects damaged products',t=>{
  const dir=mkdtempSync(join(tmpdir(),'world-search-'))
  t.after(()=>rmSync(dir,{recursive:true}))
  const {report}=generate(creek,dir)
  const input=join(dir,'world.json'), brief=join(dir,'options.json')
  writeFileSync(input,readFileSync(creek))
  writeFileSync(join(dir,'feedback.jsonl'),JSON.stringify({revision:report.revision,point:[40,0,-10],camera:[-9,3,0,0,0]}))
  const options={mode:'local',count:3,keep:1,pin:1,edits:[{radius:10,raise:[1,3]}],
    protect:[{x:0,z:0,radius:8}],targets:{localHeight:[30,1]}}
  writeFileSync(brief,JSON.stringify(options))
  const result=run(input,brief,dir)
  assert.equal(result.passed,3)
  assert.equal(result.best.length,1)
  assert.equal(run(input,brief,dir).cached,true)
  const path=join(result.folder,result.best[0].revision)
  const original=recipe(input),a=build(original),b=build(recipe(join(path,'world.json')))
  assert.equal(protectedChanges(original,a,b,options.protect),false)
  assert.equal(protectedChanges(original,a,b,[{x:40,z:-10,radius:5}]),true)
  writeFileSync(join(path,'ground.bin'),'corrupt')
  assert.throws(()=>run(input,brief,dir),/Cached output/)
  options.protect.push({x:40,z:-10,radius:5})
  writeFileSync(brief,JSON.stringify(options))
  assert.equal(run(input,brief,dir).passed,0)
})
