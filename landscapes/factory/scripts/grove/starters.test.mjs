import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync,existsSync} from 'node:fs'
import {init} from './project.mjs'
import {gamePlan} from './game.mjs'
import {worldData,planWorldPalette} from './game-data.mjs'
import {withWorldSpecies} from './game-species.mjs'
import {SPECIES} from './species-registry.mjs'
import {assetInputs} from './asset-inputs.mjs'
import {growSpecies} from './archetypes.mjs'
import {contactGraph} from './crossings.mjs'
import {topology} from './topology.mjs'
import {landscape} from './build.mjs'
import {blueprint} from './blueprint.mjs'
import {json,fileHash} from './files.mjs'

function project(t,engine,selection){
  const root=mkdtempSync(join(tmpdir(),'grove starter '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  init(root,engine,selection)
  return root
}

test('editable starters have level camps attached to walkable routes and distinct hydrology',t=>{
  for(const id of ['alpine','canyon']){
    const root=project(t,'preview',id)
    const [plan]=gamePlan(root)
    const {summary}=blueprint(landscape(plan.file,plan),plan.profile.player)
    assert.equal(summary.water.enabled,id==='alpine')
    if(id==='alpine')assert(summary.features.some(f=>f.kind==='pond'))
    const camp=summary.features.find(f=>f.id==='camp'),spur=summary.paths.find(p=>p.id==='camp-spur')
    const main=summary.paths.find(p=>p!==spur)
    assert.equal(camp.kind,'pad')
    assert.equal(summary.pads.length,1)
    const [pad]=summary.pads
    assert.equal(pad.id,'camp')
    assert.equal(pad.areaM2,30)
    assert(pad.samples>30&&pad.maxError<=.001)
    assert.deepEqual(spur.points.at(-1),camp.center)
    assert(main.points.some(([x,z])=>x===spur.points[0][0]&&z===spur.points[0][1]))
    assert(main.length>80)
    for(const p of summary.paths){
      assert.deepEqual(p.issues,[])
      assert(p.maxGrade<=p.gradeLimit)
      assert.equal(p.maxDepth,0)
    }
    assert.deepEqual(summary.conflicts,[])
    for(const engine of ['godot','thrum'])assert(!existsSync(join(root,'world',id+'.'+engine+'.json')))
    assert(!existsSync(join(root,'build')))
  }
})

test('the installed canyon grows four sealed cactus forms on one rooted assembly per level',async t=>{
  const root=project(t,'thrum','all')
  const [game]=gamePlan(root,'canyon')
  const spec=worldData(root,json(game.file))
  assert.equal(spec.canopy,null)
  assert.deepEqual(spec.understory.beavertail,[0,1,2,3])
  assert(!SPECIES.beavertail)
  await withWorldSpecies(root,game.file,()=>{
    const palette=planWorldPalette(spec)
    assert.deepEqual(palette.admitted,['beavertail'])
    const inputs=assetInputs(root)
    inputs.species('beavertail')
    const proof=inputs.review('species','beavertail')
    assert.equal(proof.license,'MIT')
    for(const path of ['world/art/beavertail.png','world/species/beavertail.mjs'])
      assert.equal(proof.files[path],fileHash(join(root,path)))
    for(const v of spec.understory.beavertail){
      let triangles=Infinity
      for(const lod of [0,1,2]){
        const m=growSpecies('beavertail',v,lod)
        const parts=m.parts().map(s=>s.buffers())
        assert.equal(m.tags.closed,true)
        const checked=topology({name:m.name,tags:m.tags,parts})
        assert.equal(checked.shading.opposing+checked.shading.inverted,0,m.name)
        assert(checked.triangles<triangles,m.name)
        triangles=checked.triangles
        const graph=contactGraph(parts)
        assert.equal(graph.assemblies,1,m.name)
        assert.deepEqual(graph.unrooted,[],m.name)
      }
    }
  })
  assert(!SPECIES.beavertail)
})
