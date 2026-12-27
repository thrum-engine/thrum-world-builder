import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {existsSync,mkdirSync,mkdtempSync,readdirSync,readFileSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {tools,json,sha,save,verify} from './files.mjs'
import {find} from './project.mjs'
import {makeProp,loadPrebuiltProp} from './prop-kit.mjs'
import {propLevel} from './prop-level.mjs'
import {publishAsset} from './release-asset.mjs'
import {verifyAsset} from './verify-asset.mjs'
import {propPlan} from './props/index.mjs'

const id='waylamp'
function workspace(t){
  const root=mkdtempSync(join(tmpdir(),'trail-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const game=join(root,'game'),assetsRoot=join(root,'library')
  mkdirSync(game)
  const cli=(...args)=>JSON.parse(execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',game,...args],
    {encoding:'utf8',env:{...process.env,THRUM_ASSETS:assetsRoot}}))
  return {game,assetsRoot,cli}
}

test('discovery and name checks work without generating or installing any props',async t=>{
  const {game,assetsRoot,cli}=workspace(t)
  assert.equal(find(game,'lantern').find(q=>q.id===id).command,'prop waylamp')
  assert.equal(cli('describe','assets',id).props[0].front,'+z')
  assert.equal(cli('describe','command','prop').flags.as,'string')
  for(const name of ['../test','constructor','a'.repeat(60),'Lamp','']){
    await assert.rejects(makeProp(game,[id],{as:name,assetsRoot}),e=>e.diagnostic?.path==='--as')
  }
  for(const args of [[],[id,'extra'],['missing'],['__proto__'],['../test']]){
    await assert.rejects(makeProp(game,args,{assetsRoot}),e=>e.diagnostic?.code==='UNKNOWN_PROP')
  }
  assert.deepEqual(readdirSync(game),[])
  assert(!existsSync(assetsRoot))
})

test('a stock release shares its textures and extracts exactly the same game GLBs with or without a library',async t=>{
  const {game,assetsRoot,cli}=workspace(t)
  const cold=await makeProp(game,[id],{assetsRoot})
  assert.equal(cold.cache,'fallback')
  assert(!existsSync(assetsRoot)&&!existsSync(join(game,'world')))
  const {assetDir,manifest}=await publishAsset('prop',id,assetsRoot)
  const src=json(join(assetDir,id+'.gltf'))
  assert.equal(src.scenes.length,3)
  assert.equal(src.extensions.KHR_lights_punctual.lights.length,1)
  assert.equal(new Set(src.images.map(q=>q.uri)).size,src.images.length)
  // Timber and copper each have tangent and surface maps. Keep their
  // atlases and the opal emission shared across levels.
  for(const name of ['-normal.linear.png','-orm.linear.png'])
    assert.equal(src.images.filter(row=>row.uri.endsWith(name)).length,2)
  const lenses=src.meshes.map(m=>m.primitives.map(p=>src.materials[p.material]).find(p=>p.emissiveTexture))
  assert(lenses.every(lens=>lens===lenses[0]&&lens?.emissiveTexture))
  assert(!readdirSync(assetDir).some(file=>file.endsWith('.glb')))
  assert(manifest.rights.stock.drift&&!manifest.rights.record)
  const hit=cli('prop',id,'--as','beacon')
  assert.equal(hit.cache,'hit')
  assert.equal(cli('describe','assets',id).library.assets[0].cache,'hit')
  assert.equal(hit.directory,cold.directory)
  assert.deepEqual(hit.levels,verify(cold.directory).levels)
  assert.equal(hit.asset,'../props/beacon.glb')
  const prop=name=>join(game,'world/props',name)
  assert.deepEqual(json(prop('beacon.json')),propPlan(id,'beacon'))
  assert.deepEqual(readFileSync(prop('beacon.LICENSE.txt')),readFileSync(join(assetDir,'LICENSE')))
  const {report}=await verifyAsset(game,'prop','beacon',{panelSize:148})
  assert.equal(report.provenance.license,null)
  assert(report.sheets.every(s=>!s.misses.length))
  assert.deepEqual(manifest.continuity,report.continuity)
  assert.deepEqual(report.continuity,verify(cold.directory).continuity)
  assert.equal(report.transitions.length,2)
  for(const t of report.transitions){
    assert.equal(t.views.length,11)
    assert.equal(t.summary.scored,t.views.length)
    assert.equal(t.summary.minimum,Math.min(...t.views.map(v=>v.iou)))
    assert(t.summary.minimum>=.95&&t.summary.mean>=t.summary.minimum&&!t.summary.capped)
    assert(report.files[t.file])
  }
  const solid=[3944,896,484]
  for(const [i,l] of report.levels.entries()){
    const data=readFileSync(prop(l.id+'.glb'))
    assert.equal(sha(data),manifest.lods[i].sha256)
    assert(data.equals(readFileSync(join(cold.directory,cold.levels[i].file))))
    assert.equal(l.triangles,solid[i])
    assert.equal(l.bearing.assemblies,1)
    assert(!l.mesh.boundary&&!l.mesh.nonManifold&&!l.mesh.uvZero)
    const glb=JSON.parse(data.toString('utf8',20,20+data.readUInt32LE(12)))
    assert.equal(glb.meshes.length,1)
    assert.equal(glb.scenes.length,1)
    assert.equal(glb.nodes.length,3)
    assert.equal(l.lights.length,2)
    assert(glb.images.every(m=>m.uri===undefined&&m.mimeType==='image/png'))
    assert(glb.meshes[0].primitives.every(p=>glb.accessors[p.attributes.NORMAL].componentType===5122))
  }
  const install=as=>makeProp(game,[id],{assetsRoot,as})
  assert((await install('beacon')).installed.every(f=>f.reused))
  const privateFile=prop('beacon-far.glb')
  writeFileSync(privateFile,'edited in game')
  await assert.rejects(install('beacon'),e=>e.diagnostic?.code==='PROP_CONFLICT')
  assert.equal(readFileSync(privateFile,'utf8'),'edited in game')
  writeFileSync(prop('other-mid.glb'),'held')
  await assert.rejects(install('other'),/Existing file differs/)
  assert(!existsSync(prop('other.glb'))&&!existsSync(prop('other.json')))
  symlinkSync(privateFile,prop('linked-mid.glb'))
  await assert.rejects(install('linked'),/Refusing linked/)
  assert(!existsSync(prop('linked.json')))
  mkdirSync(prop('.grove-props'))
  await assert.rejects(install('busy'),{code:'EEXIST'})
  assert(!existsSync(prop('busy.glb'))&&existsSync(prop('.grove-props')))

  const path=join(assetDir,'manifest.json')
  save(path,{...manifest,generator:'stale'})
  assert.equal(loadPrebuiltProp(id,assetsRoot),null)
  save(path,manifest)
  const bin=readFileSync(join(assetDir,id+'.bin'))
  const check=()=>propLevel(src,bin,manifest.lods[0],()=>assert.fail('read unverified URI'))
  const uri=src.images[0].uri
  src.images[0].uri='../private.png'
  assert.throws(check,/Unexpected prop texture/)
  writeFileSync(join(assetDir,uri),'damaged')
  assert.equal(loadPrebuiltProp(id,assetsRoot),null)
  const repaired=await makeProp(game,[id],{assetsRoot})
  assert.deepEqual(repaired,cold)
  assert.equal(readFileSync(join(assetDir,uri),'utf8'),'damaged')
})

test('publishing a game prop with a stock name still requires an explicit review of those bytes',async t=>{
  const {game,assetsRoot}=workspace(t)
  const {makeStockProp}=await import('./props/stock.mjs')
  await makeStockProp(game,id)
  await assert.rejects(publishAsset('prop',id,assetsRoot,{game,panelSize:128}),/Missing release record/)
  await assert.rejects(publishAsset('prop','other',assetsRoot),/Unknown trail prop/)
  await assert.rejects(publishAsset('prop',id,assetsRoot,{game:''}),/explicit game/)
  assert(!existsSync(assetsRoot))
})
