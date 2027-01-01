// Install a first public SDK walk once. Ask the installed CLI for its exact
// template so comparisons do not assume a particular SDK revision. Custom
// host code, project settings and partially edited templates stay untouched.
import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import {existsSync,mkdirSync,mkdtempSync,readFileSync,renameSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {basename,dirname,isAbsolute,join,relative,resolve} from 'node:path'
import {gamePlan} from '../game.mjs'
import {local,toolchain} from '../project.mjs'
import {json} from '../files.mjs'
import {validateCast,validateProduction} from './validate.mjs'
import {starter} from './starter.mjs'

const source=['src/lib.rs','src/rules.rs']
const files=['AGENTS.md','Cargo.toml','Cargo.lock','rust-toolchain.toml','.gitignore','tests/game.rs','src/main.rs','src/art.rs']
const read=file=>existsSync(file)?readFileSync(file,'utf8'):null
const serial=value=>JSON.stringify(value,null,2)+'\n'

function skeleton(program,name,template,root) {
  const temp=mkdtempSync(join(tmpdir(),'grove-sdk-'))
  try{
    const child=spawnSync(program,['new',name,'--template',template],
      {cwd:temp,encoding:'utf8',env:{...process.env,THRUM_OFFLINE:'1',THRUM_HOME:process.env.THRUM_HOME??join(temp,'home')}})
    if(child.error)throw child.error
    assert.equal(child.status,0,child.stderr||'Could not create an SDK template')
    const game=join(temp,name)
    const result=Object.fromEntries([...source,...files].map(path=>[path,read(join(game,path))]))
    result['Cargo.toml']=result['Cargo.toml'].replace(/(thrum-engine\s*=\s*\{\s*path\s*=\s*)"([^"]+)"/,
      (all,lhs,path)=>isAbsolute(path)?lhs+JSON.stringify(relative(root,path)):all)
    return result
  }finally{
    rmSync(temp,{recursive:true,force:true})
  }
}

function gameFiles(root,plans,changes) {
  const production=local(root,'world/production.json')
  const castFile=local(root,'world/cast.json')
  const authored=existsSync(production)
  const settings=authored?json(production):{schema:1,worlds:{}}
  const cast=existsSync(castFile)?json(castFile):{schema:1,worlds:{}}
  validateCast(cast)
  validateProduction(settings)
  const worlds=plans.map(({id,file})=>{
    const spec=json(local(root,file))
    if(!authored) {
      const survey=json(local(root,resolve(dirname(file),spec.terrain)))
      const {x,z}=survey.views?.[0]??{}
      const at=Number.isFinite(x)&&Number.isFinite(z)?[x,z]:survey.paths?.[0]?.points?.[0]
      assert(at,'Add world/production.json with a start mark or give '+id+' a view')
      settings.worlds[id]={marks:[{id:'start',at}]}
    }
    assert(settings.worlds[id]?.marks?.some(m=>m.id==='start'),'Add a start mark for '+id+' in world/production.json')
    return {id,name:spec.name||id,tide:!!spec.hydrology,cast:!!cast.worlds[id]?.length}
  })
  const {lib,rules,visits}=starter(plans[0].profile,worlds)
  changes.set(source[0],lib)
  changes.set(source[1],rules)
  if(!authored)changes.set('world/production.json',serial(settings))
  if(!existsSync(local(root,'world/visits.json')))changes.set('world/visits.json',serial(visits))
}

export function applyFiles(root,rows) {
  const stage=mkdtempSync(join(root,'.grove-walk-'))
  const saved=[],installed=[]
  let done=false
  try{
    for(const {path,after} of rows){
      if(after===null)continue
      const temp=join(stage,'next',path)
      mkdirSync(dirname(temp),{recursive:true})
      writeFileSync(temp,after,{flag:'wx'})
    }
    for(const {path,before,after} of rows){
      const file=local(root,path)
      assert(read(file)===before,'The project changed. Keeping '+path)
      mkdirSync(dirname(file),{recursive:true})
      if(before!==null){
        const copy=join(stage,'prior',path)
        mkdirSync(dirname(copy),{recursive:true})
        renameSync(file,copy)
        saved.push([copy,file])
      }
      if(after===null)continue
      const next=join(stage,'next',path)
      renameSync(next,file)
      installed.push([file,next])
    }
    done=true
  }catch(error){
    for(const pair of installed.reverse())renameSync(...pair)
    for(const pair of saved.reverse())renameSync(...pair)
    done=true
    throw error
  }finally{
    if(done)rmSync(stage,{recursive:true,force:true})
  }
}

export function planWalk(root,{recipes=root,program=toolchain().thrum}={}) {
  root=resolve(root)
  const plans=gamePlan(recipes,'all')
  assert.equal(plans[0].profile.engine,'thrum','Expected a Thrum game')
  const cargo=read(local(root,'Cargo.toml'))
  const name=cargo?.match(/^name\s*=\s*"([^"]+)"/m)?.[1]??
    basename(root).toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-|-$/g,'')
  assert(/^[a-z][a-z0-9_-]*$/.test(name),'Use a game directory or Cargo package name starting with a letter')
  const changes=new Map()
  gameFiles(recipes,plans,changes)
  if(existsSync(local(root,'world/visits.json')))changes.delete('world/visits.json')
  const current=path=>read(local(root,path))
  if(!source.every(path=>current(path)===changes.get(path))){
    assert(program,'Put thrum on PATH and run grove bootstrap')
    let sample=skeleton(program,name,'3d-empty',root)
    const matches=()=>source.every(path=>current(path)===sample[path])
    if(cargo&&!matches())sample=skeleton(program,name,'first-person',root)
    if(cargo)assert(matches(),'Keeping existing game code. Call the generated world functions from your own scenes.')
    else {
      for(const path of source)assert.equal(current(path),null,'Keeping '+path)
      for(const path of files){
        if(sample[path]===null)continue
        if(['AGENTS.md','.gitignore'].includes(path)&&current(path)!==null)continue
        assert(current(path)===null||current(path)===sample[path],'Keeping '+path)
        if(path==='.gitignore')sample[path]+='\n# Local references, transient builds and generated delivery\n/world/refs/\n/build/\n/assets/world/\n/src/rules/world.rs\n'
        changes.set(path,sample[path])
      }
    }
  }
  const rows=Array.from(changes,([path,after])=>({path,after,before:current(path)})).filter(r=>r.before!==r.after)
  return {name,rows,plans}
}

export function bootstrap(root,{dryRun=false,program=toolchain().thrum}={}) {
  const {name,rows,plans}=planWalk(root,{program})
  if(!dryRun&&rows.length)applyFiles(resolve(root),rows)
  return {game:name,dryRun,files:rows.map(r=>r.path),next:['grove sdk','thrum check --cook','grove visit '+plans[0].id]}
}
