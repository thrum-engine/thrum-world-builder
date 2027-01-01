// The portable runtime and the authoring workspace share one dependency
// graph. A change to a sibling tool such as Vite mustn't regrow the forest.
import {join} from 'node:path'
import {tools,json,sha} from './files.mjs'
import assert from 'node:assert/strict'
export function dependencies(lock=json(join(tools,'../../package-lock.json')),{generator=false}={}){
  const wanted=['gltf-validator','meshoptimizer','sharp','three']
  // Recipe validation is in the installed authoring tools, never in the
  // dependency fingerprint for a mesh or texture.
  if (!generator) wanted.push('ajv')
  const all=lock.packages
  const dependencies=Object.fromEntries(wanted.map(name=>[name,all['node_modules/'+name].version]))
  const name='grove-production',selected=new Map()
  function visit(key){
    if(selected.has(key))return
    const row=all[key]
    assert(row?.integrity&&row.resolved.startsWith('https://registry.npmjs.org/'),'Expected a pinned npm package '+key)
    const {dev,devOptional,...production}=row
    selected.set(key,production)
    for(const child of Object.keys({...row.dependencies,...row.optionalDependencies})){
      let dir=key
      while(dir&&!all[dir+'/node_modules/'+child])dir=dir.slice(0,Math.max(0,dir.lastIndexOf('/node_modules/')))
      const found=(dir?dir+'/':'')+'node_modules/'+child
      if(!all[found]&&Object.hasOwn(row.optionalDependencies||{},child))continue
      visit(found)
    }
  }
  for(const name of wanted)visit('node_modules/'+name)
  const manifest={name,private:true,type:'module',dependencies}
  const packages={'':{name,dependencies}}
  for(const key of [...selected.keys()].sort())packages[key]=selected.get(key)
  return {manifest,lock:{name,lockfileVersion:3,requires:true,packages}}
}
export const dependencyHash=sha(JSON.stringify(dependencies(undefined,{generator:true}).lock))
