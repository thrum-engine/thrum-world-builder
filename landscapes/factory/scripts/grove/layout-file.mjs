// A world can share a survey with another world. Its additional paths,
// features and zones belong to its own recipe, beside the saved choices.
import {join,dirname,relative} from 'node:path'
import {existsSync} from 'node:fs'
import {json} from './files.mjs'
import {local} from './project.mjs'
import {requireValue} from './problems.mjs'

export const sections=['paths','features','zones']
export function layoutFile(file,id,root){
  const dir=dirname(file)
  const path=join(dir,id+'.layout.json')
  return local(root??dir,relative(root??dir,path))
}
export function readLayout(file,id){
  return existsSync(file)?validateLayout(json(file),id):{schema:1,id}
}
export function validateLayout(data,id){
  requireValue(data?.schema===1&&data.id===id,'Layout does not belong to '+id,
    'LAYOUT_WORLD','layout/id',data?.id,id,'Use schema 1 and the world ID from grove.json.')
  const names=new Set()
  for(const [key,items] of Object.entries(data)){
    if(key==='schema'||key==='id')continue
    requireValue(sections.includes(key)&&Array.isArray(items),'Expected paths, features or zones arrays',
      'LAYOUT_SECTION','layout/'+key,key,sections,'Check describe schema layout before applying the file.')
    for(const row of items){
      const name=row?.id
      requireValue(typeof name==='string'&&/^[a-z][a-z0-9-]{0,62}$/.test(name)&&!names.has(name)&&name!=='trail',
        'Duplicate or invalid layout id '+name,'LAYOUT_ID',key,name,null,
        'Give each addition a unique lowercase ID. The name trail is reserved.')
      names.add(name)
      if(key==='zones'){
        const allowed=['id','center','path','radius','density','maturity','feather']
        for(const k of Object.keys(row))requireValue(allowed.includes(k),'Unknown zone field '+name+'.'+k,
          'LAYOUT_FIELD','zones/'+name+'/'+k,k,allowed,'Check the zone example in describe schema zone.')
      }
    }
  }
  return data
}
export function combineLayout(spec,world,layout){
  for(const key of sections){
    if(!layout[key]?.length)continue
    const base=key==='zones'?spec:world
    requireValue(base[key]===undefined||Array.isArray(base[key]),'Expected a list in the base recipe',
      'LAYOUT_ARRAY',key,null,'array','Correct the original recipe before combining additions.')
    base[key]=[...base[key]??[],...layout[key]]
  }
}
