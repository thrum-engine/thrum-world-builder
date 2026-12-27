// Compare the stock library to independent builds through the installed
// runtime. A study never modifies an existing --against library.
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,statSync} from 'node:fs'
import {join,relative,resolve} from 'node:path'
import {parseArgs} from 'node:util'
import {fileHash,json,save,verify} from '../files.mjs'
import {catalog} from '../catalog.mjs'
import {familySpec,families} from '../recipe.mjs'
import {stampKinds} from '../stamp-source.mjs'
import {loadPrebuiltStamps} from '../stamp-cache.mjs'
import {makeStamp} from '../stamps.mjs'
import {publishAsset} from '../release-asset.mjs'
import {verifyAsset} from '../verify-asset.mjs'

const {values:{against},positionals:[folder,...selection]}=parseArgs({
  allowPositionals:true,options:{against:{type:'string'}}})
assert(folder&&!existsSync(folder)&&selection.every(id=>stampKinds.includes(id)),
  'Pass a new study directory, optional stamp families and optional --against DIR')
const root=resolve(folder),assetsRoot=against?resolve(against):join(root,'kits')
const cold=join(root,'offline'),hit=join(root,'cached'),proof=join(root,'proof')
mkdirSync(proof,{recursive:true})

async function compare(spec,expected){
  const a=await catalog(join(cold,'build'),spec,undefined,{assetsRoot:null})
  const b=await catalog(join(hit,'build'),spec,undefined,{assetsRoot})
  assert.deepEqual(b.cache.stamps??[],expected)
  assert.equal(a.key,b.key)
  assert.deepEqual(a.registry,b.registry)
  assert.deepEqual(a.report,b.report)
  assert.equal(a.report.fallbacks,0)
  assert.equal(fileHash(join(a.dir,'product.json')),fileHash(join(b.dir,'product.json')))
  return {key:a.key,spec,stamps:expected,files:Object.keys(b.report.files).length+1}
}

const report=[]
for(const id of selection.length?selection:stampKinds){
  if(!against)await publishAsset('family',id,assetsRoot)
  const fresh=await makeStamp(cold,[id],{assetsRoot:null})
  const cached=await makeStamp(hit,[id],{assetsRoot})
  assert.equal(fresh.cache,'fallback')
  assert.equal(cached.cache,'hit',id+' missing or outdated')
  const a=verify(fresh.directory),b=verify(cached.directory)
  const m=json(cached.manifest),original=json(fresh.manifest)
  assert.deepEqual(m.registry,original.registry)
  assert.deepEqual(m.continuity,original.continuity)
  assert.equal(a.generator,b.generator)
  if(!against)assert.deepEqual(a,b)
  for(const [name,hash] of Object.entries(m.files))if(name!=='preview.png')assert.equal(original.files[name],hash)
  const {directory,report:review}=await verifyAsset(hit,'family',id,{outDir:proof,panelSize:448})
  assert.equal(review.provenance.license,'MIT')
  assert.deepEqual(review.continuity,m.continuity)
  assert.equal(review.transitions.length,2*m.variants.length)
  assert.equal(review.sheets.length,m.variants.length)
  const kit=loadPrebuiltStamps(id,assetsRoot)
  for(const shot of review.sheets){
    assert.deepEqual(shot.misses,[])
    assert(shot.worstDetached<=.05&&shot.views.length===6&&existsSync(join(directory,shot.file)))
    const key=shot.asset
    const levels=m.registry[key].levels
    assert.equal(levels.length,3)
    for(const [i,lod] of levels.entries()){
      const {topology,sha256}=review.packed[key][i]
      assert.equal(topology.support.assemblies,1,key+' level '+i)
      assert.equal(topology.shading.inverted+topology.uvZero+topology.degenerate,0)
      assert.equal(sha256,lod.sha256)
      // Reconstruct every self-contained GLB from the published bytes.
      assert(kit.level(lod).length>lod.bytes)
    }
  }
  for(const t of review.transitions){
    assert(t.summary.minimum>=.95&&t.summary.scored===t.views.length&&!t.summary.capped)
    assert(existsSync(join(directory,t.file)))
  }
  const tests=[await compare(familySpec({kind:id}),[id])]
  if(id==='windthrow'){
    for(const variants of [[0,1,2],[5,3]])tests.push(await compare(familySpec({kind:id,variants}),[id]))
  }else{
    const variants=families.rock.variants
    tests.push(await compare(familySpec({kind:id,variants:[...variants].reverse()}),[id]))
    tests.push(await compare(familySpec({kind:id,variants:[7]}),[]))
    tests.push(await compare({canopy:null,understory:{rock:variants},
      materials:{layers:{gneiss:{source:'gneiss',gain:.86}}}},[]))
  }
  const row={id,variants:m.variants.length,levels:review.sheets.length*3,review:relative(proof,directory),
    fingerprint:m.fingerprint,bytes:statSync(join(cached.directory,id,id+'.bin')).size,
    cameras:review.sheets.reduce((n,s)=>n+s.views.length,0),angles:review.transitions.reduce((n,t)=>n+t.views.length,0),
    minimum:Math.min(...review.transitions.map(t=>t.summary.minimum)),detached:Math.max(...review.sheets.map(s=>s.worstDetached)),
    previewMatch:fileHash(cached.preview)===fileHash(fresh.preview),tests}
  report.push(row)
  console.log(JSON.stringify(row))
}
save(join(proof,'stamps.json'),report)
