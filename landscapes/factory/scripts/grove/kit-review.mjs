// A world may add shared maps or another distance representation to a
// family. Read the actual build, without regenerating the standalone kit.
import {join} from 'node:path'
import {existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import {json,verify} from './files.mjs'
export function builtFamily(products,world,kind){
  assert(/^[a-z][a-z0-9-]+$/.test(world)&&/^[a-z][a-z0-9-]*$/.test(kind),'Select a built world and family name')
  const head=join(products,world+'.json')
  assert(existsSync(head),'Build '+world+' before reviewing its assembled kit')
  const descriptor=json(head),key=descriptor.kit
  assert(descriptor.id===world&&/^kit-[a-f0-9]{20}$/.test(key),'Invalid world kit reference')
  const dir=join(products,key)
  assert.equal(verify(dir).key,key,'Different kit at world reference')
  const production=json(join(dir,'production.json'))
  const registry=Object.fromEntries(Object.entries(json(join(dir,'registry.json')))
    .filter(([id])=>id.startsWith(kind+'-')&&/^\d+$/.test(id.slice(kind.length+1))))
  assert.equal(production.kit,key)
  assert(Object.hasOwn(production.families,kind)&&Object.keys(registry).length,'No '+kind+' family in '+world)
  const family=production.families[kind]
  const assets=Object.entries(registry)
  assert.equal(assets.length,family.variants)
  assert.equal(assets.reduce((n,[,e])=>n+e.levels.length,0),family.levels)
  const kit={dir,descriptor,key,registry,cache:{hit:true}}
  const report={kind,key:world+'-'+key+'-'+kind,prototypes:assets.length,meshes:family.levels,
    production:{review:production.review.filter(q=>Object.hasOwn(registry,q.id))}}
  return {kit,dir,report,family}
}
