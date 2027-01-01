// Batch changes by stable authoring IDs. A dry run executes exactly the SDK
// survey and compiler. Its digest binds the proposed edit to both the source
// text and the measured result, so a stale review can never overwrite a file.
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,readFileSync,renameSync,unlinkSync,writeFileSync} from 'node:fs'
import {dirname} from 'node:path'
import {randomUUID} from 'node:crypto'
import {local} from '../project.mjs'
import {sha} from '../files.mjs'
import {failure,issue} from '../problems.mjs'
import {validateCast,validateProduction} from './validate.mjs'
import {sdk} from '../sdk.mjs'
import {word} from './syntax.mjs'

const collections=['marks','props','decks','buildings','patches','actors']

export function revise(source,world,group,changes) {
  word(world)
  assert(collections.includes(group),'Unknown collection '+group)
  const validate=group==='actors'?validateCast:validateProduction
  validate(source)
  const data=structuredClone(source)
  const design=data.worlds[world]??=(group==='actors'?[]:{})
  let rows
  if(group==='actors')rows=design
  else if(group==='buildings')rows=(design.buildings??={}).places??=[]
  else rows=design[group]??=[]
  const seen=new Set(),diff=[]
  assert(changes.length>=1&&changes.length<=128,'Batch one to 128 edits at a time')
  for(const {op,id,value} of changes) {
    word(id)
    assert(!seen.has(id),'Repeated edit '+id)
    seen.add(id)
    assert(['add','replace','remove'].includes(op),'Unsupported edit '+op)
    const i=rows.findIndex(p=>p.id===id)
    assert(op==='add'?i<0:i>=0,(i<0?'No such ':'Already present ')+group+'/'+id)
    if(op==='remove')assert(!value,'Remove by ID only')
    else assert(value&&value.id===id,'Set the same ID on the row '+id)
    diff.push({op,id,before:rows[i],after:value})
    if(op==='remove')rows.splice(i,1)
    else if(i<0)rows.push(value)
    else rows[i]=value
  }
  validate(data)
  return {data,diff}
}

function conflict(path,actual,expected) {
  throw failure('The proposal changed. Keep the current file and recompute the layout.',
    issue('STALE_PROPOSAL',path,actual,expected,'Repeat the same query without commit. Review the new diff and apply its digest.'))
}
export async function propose(root,{world,group,changes,concepts,commit},compile=sdk) {
  const name=group==='actors'?'cast':'production'
  const path='world/'+name+'.json'
  const file=local(root,path)
  const contents=()=>existsSync(file)?readFileSync(local(root,path),'utf8'):null
  const old=contents()
  const before=old!==null?JSON.parse(old):{schema:1,worlds:{}}
  if(group==='pins')assert(!changes&&Object.keys(concepts??{}).length,'Supply only a concepts map to change pins')
  else assert(changes,'Specify the edits to make')
  const {data,diff}=group==='pins'?{data:before,diff:[]}:revise(before,world,group,changes)
  if(concepts) {
    assert(name==='production','Use a production edit to change a concept pin')
    data.concepts??={}
    for (const [id,pin] of Object.entries(concepts)){
      word(id)
      if(pin!==data.concepts[id])diff.push({op:'pin',id,before:data.concepts[id],after:pin})
      data.concepts[id]=pin
    }
    validateProduction(data)
  }
  let result
  const check=await compile(root,{dryRun:true,preview:{[name]:data},observe:report=>{result=report}})
  const site=result.worlds.find(w=>w.id===world)
  assert(site,'Missing selected world '+world)
  const revision=sha(JSON.stringify([old,world,group,changes,concepts,result]))
  if(commit&&commit!==revision)conflict(path,commit,revision)
  const selected=new Set(diff.map(d=>d.id))
  const {staging}=site
  const actions={placements:site.placements,
    anchors:Object.fromEntries(Object.entries(staging.anchors).filter(([id])=>selected.has(id))),
    foundations:staging.foundations.filter(f=>selected.has(f.id)),
    berths:staging.moorings.filter(b=>selected.has(b.id)),
    ...(group==='patches'?{patches:site.patches.filter(p=>selected.has(p.id))}:{}),
    affected:check.delta}
  if(commit) {
    mkdirSync(dirname(file),{recursive:true})
    const scratch=file+'.'+randomUUID()+'.tmp'
    writeFileSync(scratch,JSON.stringify(data,null,2)+'\n',{flag:'wx'})
    try {
      if(contents()!==old)conflict(path,null,revision)
      renameSync(scratch,file)
    } catch(error) {
      unlinkSync(scratch)
      throw error
    }
  }
  return {world,group,path,revision,applied:!!commit,diff,actions,
    next:commit?'Deliver the game to update its generated files.':'Repeat this request with commit set to revision to write this recipe.'}
}
