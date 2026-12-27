// Verify the real interchange for every published variant. A cache hit and
// a missing library must produce the same game kit, including colour, wind
// bytes, shared textures and distant levels. Keep all publications local.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {mkdirSync,existsSync} from 'node:fs'
import {fileHash,json,save} from '../files.mjs'
import {SPECIES} from '../species-registry.mjs'
import {catalog} from '../catalog.mjs'
import {familySpec} from '../recipe.mjs'
import {loadPrebuiltSpecies,publishSpeciesAsset} from '../thrum-assets.mjs'

const [folder,...only]=process.argv.slice(2)
assert(folder&&!existsSync(folder),'Pass a fresh output directory and optional species IDs')
const root=resolve(folder),assetsRoot=join(root,'kits'),missing=join(root,'empty')
mkdirSync(root,{recursive:true})
const report=[],failures=[]
for(const id of only.length?only:Object.keys(SPECIES)){
  try{
    const {variants}=SPECIES[id]
    const {assetDir,manifest}=await publishSpeciesAsset(id,assetsRoot,{panelSize:288})
    assert.equal(manifest.license,'MIT')
    assert.equal(loadPrebuiltSpecies(id,variants,null,{assetsRoot:missing}),null)
    const loaded=loadPrebuiltSpecies(id,variants,null,{assetsRoot})
    assert.equal(loaded?.byVariant.size,variants.length,'Failed to load '+id)
    for(const levels of loaded.byVariant.values())assert.equal(levels.length,3)
    const spec=familySpec({kind:id})
    process.env.THRUM_ASSETS=missing
    const fallback=await catalog(join(root,'fallback'),spec)
    process.env.THRUM_ASSETS=assetsRoot
    const hit=await catalog(join(root,'cached'),spec)
    assert.equal(hit.key,fallback.key)
    const files=[...new Set([...Object.keys(hit.report.files),...Object.keys(fallback.report.files)])]
    const changed=files.filter(name=>hit.report.files[name]!==fallback.report.files[name])
    assert.deepEqual(changed,[],id+' changed products '+changed.join(', '))
    const row={id,variants:variants.length,levels:hit.report.meshes,files:files.length,
      key:hit.key,sha256:fileHash(join(assetDir,'manifest.json')),continuity:manifest.continuity}
    report.push(row);console.log(JSON.stringify(row))
  }catch(error){
    const problem={id,reason:error.message.slice(0,320)}
    failures.push(problem);console.error(JSON.stringify(problem))
  }
}
save(join(root,'cache.json'),{report,failures})
assert.deepEqual(failures,[])
assert.equal(json(join(assetsRoot,'index.json')).count,report.length)
