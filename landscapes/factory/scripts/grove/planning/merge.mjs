// The generated rows remain ordinary source files. Re-author only fields
// which still agree with the previous generation. Lists with identities
// merge by ID, never by ordinal. Measurements and polylines are atomic.
import assert from 'node:assert/strict'
import {isDeepStrictEqual as same} from 'node:util'
import {existsSync,readFileSync,mkdirSync,writeFileSync} from 'node:fs'
import {dirname} from 'node:path'
import {local} from '../project.mjs'
import {sha} from '../files.mjs'
import {applyFiles} from '../sdk/bootstrap.mjs'

const record=v=>v!==null&&typeof v==='object'&&!Array.isArray(v)
const indexed=xs=>Array.isArray(xs)&&xs.every(x=>typeof x?.id==='string')&&new Set(xs.map(x=>x.id)).size===xs.length
const clean=p=>!['constructor','prototype','__proto__'].includes(p)
const serial=data=>JSON.stringify(data,null,2)+'\n'
const manifest='world/plan.lock.json'
const value=(o,key)=>Object.hasOwn(o,key)?o[key]:undefined
const read=path=>existsSync(path)?readFileSync(path,'utf8'):null

export function adjust(input,patch) {
  assert(record(patch),'Adjust using an object. Use null to remove an option.')
  const base={...input}
  for(const [k,v] of Object.entries(patch)){
    assert(clean(k),'Invalid key '+k)
    if(v===null)delete base[k]
    else base[k]=record(v)?adjust(value(base,k),v):v
  }
  return base
}

export function merge(prior,current,next,path,preserved) {
  if(same(prior,current)||same(current,next))return next
  if(same(prior,next)){
    preserved.push(path)
    return current
  }
  if([prior,current,next].every(record)) {
    const out={}
    for(const key of new Set([...Object.keys(next),...Object.keys(current),...Object.keys(prior)])){
      assert(clean(key),'Invalid key '+key)
      const v=merge(value(prior,key),value(current,key),value(next,key),path+'/'+key,preserved)
      if(v!==undefined)out[key]=v
    }
    return out
  }
  if([prior,current,next].every(indexed)) {
    const byId=rows=>Object.fromEntries(rows.map(row=>[row.id,row]))
    const oldOrder=prior.map(row=>row.id)
    const common=oldOrder.filter(id=>current.some(row=>row.id===id)&&next.some(row=>row.id===id))
    const project=list=>list.map(x=>x.id).filter(k=>common.includes(k))
    const reordered=!same(common,project(current))
    if(reordered)assert(same(common,project(next))||same(project(current),project(next)),'Conflicting order in '+path)
    const rows=merge(byId(prior),byId(current),byId(next),path,preserved)
    const order=new Set((reordered?[...current,...next]:[...next,...current]).map(row=>row.id))
    return [...order].filter(k=>Object.hasOwn(rows,k)).map(k=>rows[k])
  }
  assert.fail('Conflicting human and generated changes at '+path+'. Keep the manual setting or resolve that field explicitly.')
}

// The small lock is portable. Retain the previous base locally to merge
// edits to the same file. On a clean checkout unmodified files need no base.
export function proposal(root,files,{partial=false}={}) {
  const priorLock=read(local(root,manifest))
  const previous=priorLock===null?{}:JSON.parse(priorLock).sources
  const rows=[],preserved=[],sources={},snapshot=new Map()
  const pathFor=hash=>{
    assert(/^[a-f0-9]{64}$/.test(hash),'Bad source digest in '+manifest)
    return local(root,'build/grove/plans/base/'+hash+'.json')
  }
  if(!partial)for(const path of Object.keys(previous))assert(files.has(path),'Keep or deliberately retire '+path+' before removing its design')
  for(const [path,data] of files) {
    const raw=serial(data),afterHash=sha(raw)
    const before=read(local(root,path))
    let after=raw
    const base=previous[path]
    if(base){
      assert(before!==null,'Authored source removed. Resolve '+path+' before revising.')
      if(sha(before)!==base&&before!==raw){
        if(base===afterHash){preserved.push(path);after=before}
        else {
          const content=read(pathFor(base))
          assert(content&&sha(content)===base,'Missing prior base for '+path+'. Recreate the prior plan before merging local edits.')
          const live=JSON.parse(before)
          const updated=merge(JSON.parse(content),live,JSON.parse(raw),path,preserved)
          after=same(live,updated)?before:serial(updated)
        }
      }
    }else if(before!==null) {
      assert(same(JSON.parse(before),JSON.parse(raw)),'Keeping existing '+path+'. Start a new design in an empty location.')
      after=before
    }
    sources[path]=afterHash
    snapshot.set(pathFor(afterHash),raw)
    rows.push({path,before,after})
  }
  rows.push({path:manifest,before:priorLock,after:serial({schema:1,sources})})
  const changes=rows.filter(r=>r.before!==r.after)
  async function apply(extra=[],verify) {
    for(const [file,data] of snapshot) {
      if(existsSync(file)){assert(read(file)===data,'Changed prior plan '+file);continue}
      mkdirSync(dirname(file),{recursive:true})
      writeFileSync(file,data,{flag:'wx'})
    }
    for(const {path,before} of rows)assert(read(local(root,path))===before,'Changed during design '+path)
    const update=[...changes,...extra]
    if(update.length)applyFiles(root,update)
    try{
      return await verify?.()
    }catch(error){
      // A late validation or SDK failure must not leave a half-installed
      // host and plan. Never roll a concurrent human edit back with them.
      const undo=update.filter(({path,after})=>read(local(root,path))===after)
        .map(({path,before,after})=>({path,before:after,after:before}))
      if(undo.length)applyFiles(root,undo)
      throw error
    }
  }
  return {rows,apply,preserved,changed:changes.map(r=>r.path)}
}
