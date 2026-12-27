// Compare the installed stock reader with an independent offline build.
// Supply --against only for a read-only check of an existing MIT library.
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,readFileSync} from 'node:fs'
import {join,relative,resolve} from 'node:path'
import {parseArgs} from 'node:util'
import {fileHash,json,save,verify} from '../files.mjs'
import {trailProps} from '../props/index.mjs'
import {makeProp} from '../prop-kit.mjs'
import {publishAsset} from '../release-asset.mjs'
import {verifyAsset} from '../verify-asset.mjs'

const {values:{against},positionals:[folder,...selection]}=parseArgs({
  allowPositionals:true,options:{against:{type:'string'}}})
assert(folder&&!existsSync(folder),'Pass a new study directory, optional stock IDs and optional --against DIR')
const root=resolve(folder),assetsRoot=against?resolve(against):join(root,'kits')
const cold=join(root,'offline'),hit=join(root,'cached'),proof=join(root,'proof')
mkdirSync(proof,{recursive:true})
const report=[]
for(const id of selection.length?selection:Object.keys(trailProps).sort()){
  const fresh=await makeProp(cold,[id],{as:id,assetsRoot:null})
  assert.equal(fresh.cache,'fallback')
  if(!against)await publishAsset('prop',id,assetsRoot)
  const cached=await makeProp(hit,[id],{as:id,assetsRoot})
  assert.equal(cached.cache,'hit',id+' missing or outdated')
  const a=verify(fresh.directory),b=verify(cached.directory)
  assert.deepEqual(a.levels,b.levels)
  assert.deepEqual(a.continuity,b.continuity)
  assert.equal(a.generator,b.generator)
  const files=[]
  for(const [i,{path}] of fresh.installed.entries()){
    const data=readFileSync(path)
    assert(data.equals(readFileSync(cached.installed[i].path)),id+' changed between fallback and hit')
    files.push({file:relative(cold,path).replaceAll('\\','/'),sha256:fileHash(path)})
  }
  const {directory,report:review}=await verifyAsset(hit,'prop',id,{outDir:proof,panelSize:384})
  assert.equal(review.provenance.license,null)
  for(const [i,level] of review.levels.entries()){
    assert.equal(level.sha256,a.levels[i].sha256)
    assert.equal(level.mesh.uvZero+level.mesh.boundary+level.mesh.nonManifold,0)
    assert.equal(level.bearing.assemblies,1)
    assert.equal(level.gltf.warnings,0)
    assert.deepEqual(review.sheets[i].misses,[])
  }
  assert.deepEqual(review.continuity,a.continuity)
  for(const t of review.transitions){
    assert(t.summary.minimum>=.95&&t.summary.scored===t.views.length&&t.file)
    assert(existsSync(join(directory,t.file)))
  }
  const manifest=json(join(assetsRoot,'assets/props',id,'manifest.json'))
  const row={id,files,review:relative(proof,directory),levels:b.levels.length,
    sheets:review.sheets.length,transitions:review.continuity,fingerprint:b.fingerprint,
    triangles:b.levels.map(l=>l.triangles),bytes:b.levels.map(l=>l.bytes),kitFiles:Object.keys(manifest.files).length,
    previewMatch:fileHash(cached.preview)===fileHash(fresh.preview)}
  if(!against)assert.deepEqual(a,b)
  report.push(row)
  console.log(JSON.stringify({id,triangles:row.triangles,minimum:row.transitions.map(t=>t.minimum),files:files.length}))
}
save(join(proof,'props.json'),report)
