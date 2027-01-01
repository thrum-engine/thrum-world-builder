import assert from 'node:assert/strict'
import {copyFileSync,mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import test from 'node:test'
import {json,repo} from './files.mjs'
import {publishKit,verifyLibrary} from './kit.mjs'
import {inspectSoil} from './soil/audit.mjs'
import {buildSoil,profile} from './soil/family.mjs'
import {field,maps,pixel,side} from './soil/field.mjs'

const example=name=>json(join(repo,'examples/soils',name+'.json'))

test('periodic fields and physical sample addresses agree across both boundaries',()=>{
  assert.equal(pixel(-1,side),side-1)
  assert.equal(pixel(side,-1),side*(side-1))
  const sample=(x,y)=>field(x,y,7,9,425)
  assert.equal(sample(-.125,.75),sample(.875,1.75))
  assert.equal(sample(1.25,1),sample(.25,0))
  assert.notEqual(sample(.25,.25),sample(.25,.375))
})

test('soil profiles reject controls for a different surface, bad units and unbounded density',()=>{
  const p=example('quaystone')
  assert.throws(()=>profile({...p,profile:'unknown'}),/registered soil profile/)
  assert.throws(()=>profile({...p,leaves_m2:3}),/Unknown courses control/)
  assert.throws(()=>profile({...p,repeat_m:2500}),/repeat_m must/)
  assert.throws(()=>profile({...p,rows:8.5}),/rows must be an integer/)
  assert.throws(()=>profile({...p,tint:[1,1]}),/tint/)
  assert.throws(()=>profile({...example('tidal-peat'),shells_m2:1000}),/shells_m2 must/)
})

test('stone and peat reopen as four registered maps, preserve the job and reject a swapped normal',async t=>{
  const dir=mkdtempSync(join(tmpdir(),'soil-test-')),root=join(dir,'library')
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const jobs={}
  for(const name of ['quaystone','tidal-peat']){
    const plan=example(name),out=join(dir,name)
    const {kit,cached,tile,counts}=await buildSoil(plan,out)
    assert(!cached)
    const {manifest}=await publishKit(kit,root)
    const s=manifest.semantics
    jobs[name]={dir:out,semantics:s}
    assert.deepEqual(s.maps,maps)
    assert.equal(s.repeat_m,plan.repeat_m)
    assert.equal(s.side_px,1024)
    assert.equal(s.normal_space,'OpenGL')
    assert.equal(manifest.entry,maps.color)
    assert(tile.maxNormalError<.075)
    for(const channel of Object.values(tile.maps))assert(channel.seamToInterior.every(v=>v<1.85))
    if(plan.profile==='courses')assert(counts.courses===plan.rows&&counts.setts>plan.rows)
    else for(const family of ['leaves','reeds','shells'])
      assert.equal(counts[family],Math.round(plan.repeat_m**2*plan[family+'_m2']))
    assert((await buildSoil(plan,out)).cached)
    await assert.rejects(buildSoil({...plan,seed:plan.seed+1},out),/Soil inputs changed/)
  }
  assert.equal((await verifyLibrary(root)).count,2)
  const peat=jobs['tidal-peat']
  copyFileSync(join(jobs.quaystone.dir,maps.normal),join(peat.dir,maps.normal))
  await assert.rejects(inspectSoil(peat.dir,peat.semantics),/Inconsistent tangent normal/)
  await assert.rejects(buildSoil(example('tidal-peat'),peat.dir),/Changed product/)
})
