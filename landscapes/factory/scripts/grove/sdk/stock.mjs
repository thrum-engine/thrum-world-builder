// A delivery includes only the members selected by its recipes. A shared
// catalogue entry is checked once and shared across levels in the same game.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolveKit} from '../kit-library.mjs'
import {defaultAssetsRoot} from '../thrum-assets.mjs'
import {json,sha} from '../files.mjs'
import {local} from '../project.mjs'
import {propLevel} from '../prop-level.mjs'
import {symbol,word} from './syntax.mjs'

export function stock(outputs, pins = {}, root = defaultAssetsRoot(), studies = new Map()) {
  const sources = new Map(), applied = new Map()
  function kit(id) {
    symbol(id)
    if (!sources.has(id)) {
      const study=studies.get(id)
      assert(root||study,'Set THRUM_ASSETS to the published asset library for '+id)
      const pin = Object.hasOwn(pins,id) ? pins[id] : {}
      const {assetDir,manifest} = study??resolveKit(root,id,pin)
      assert.equal(manifest.schema,2,'Publish '+id+' as a version 2 kit')
      const file = name => {
        assert(Object.hasOwn(manifest.files,name),'Unknown member '+name+' of '+id)
        const bytes = readFileSync(local(assetDir,name))
        assert.equal(sha(bytes),manifest.files[name],'Asset changed during delivery '+id+'/'+name)
        return bytes
      }
      const category=manifest.kind==='soil'?'soils':'stock'
      const path = 'assets/world/'+category+'/'+id+'/'
      const art = 'crate::art::world::stock::'+symbol(id)+'::'
      const receipt = {id,biome:manifest.biome,kind:manifest.kind,license:manifest.license,
        fingerprint:manifest.fingerprint,files:{},...(study?{concept:study.pin,reference:manifest.rights.source}:{})}
      function use(name,bytes) {
        const hash = sha(bytes)
        assert(!outputs.has(path+name)||sha(outputs.get(path+name))===hash,'Two sources for '+id+'/'+name)
        outputs.set(path+name,bytes)
        receipt.files[name]=hash
      }
      function model(name = manifest.entry) {
        assert(/^[a-z][a-z0-9-]*\.glb$/.test(name),'Expected one runtime GLB of '+id+', got '+name)
        use(name,file(name))
        return art+word(name.slice(0,-4)).toUpperCase()
      }
      function mesh(index = 0) {
        const lod = manifest.lods?.[index]
        assert(lod && manifest.entry===id+'.gltf','No packaged mesh '+index+' of '+id)
        const result = propLevel(JSON.parse(file(manifest.entry)),file(id+'.bin'),lod,file)
        assert.equal(sha(result),lod.sha256,'Mismatch for '+lod.name)
        return result
      }
      function soil() {
        assert.equal(manifest.kind,'soil','Expected a soil kit '+id)
        for(const name of Object.values(manifest.semantics.maps)) use(name,file(name))
        return 'crate::art::world::soils::'+symbol(id).toUpperCase()
      }
      function cast() {
        const modelName = model()
        const rig = id+'.figure.ron'
        if (Object.hasOwn(manifest.files,rig)) use(rig,file(rig))
        return modelName
      }
      use('license.txt',file('LICENSE'))
      const scene = manifest.files['scene.json'] && json(local(assetDir,'scene.json'))
      sources.set(id,{manifest,scene,model,mesh,soil,cast,file,art,use,pin:study?.pin})
      applied.set(id,receipt)
    }
    return sources.get(id)
  }
  return {kit,receipt:()=>[...applied.values()].sort((a,b)=>a.id<b.id?-1:1)}
}
