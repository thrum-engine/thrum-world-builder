#!/usr/bin/env node
// Portable, dependency-free bootstrap. Keep the game and build products separate.
import {spawnSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {mkdirSync,readFileSync,writeFileSync,lstatSync,realpathSync,existsSync,mkdtempSync,renameSync,rmSync,copyFileSync} from 'node:fs'
import {resolve,dirname,join,relative,sep,isAbsolute} from 'node:path'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {parseArgs} from 'node:util'
import assert from 'node:assert/strict'

const io=dirname(fileURLToPath(import.meta.url))
const read=file=>readFileSync(file,'utf8')
const sum=data=>createHash('sha256').update(data).digest('hex')
const digest=file=>sum(readFileSync(file))
function within(root,path){
  assert(path&&!isAbsolute(path)&&!path.includes('\\'),'Expected a relative package path')
  const file=resolve(root,path)
  const parts=relative(root,file).split(sep)
  assert(parts[0]&&parts[0]!=='..','Path outside package')
  let check=root
  for(const name of parts){
    check=join(check,name)
    assert(!lstatSync(check,{throwIfNoEntry:false})?.isSymbolicLink(),'Refusing to follow a link at '+path)
  }
  return file
}

function npm(folder,offline){
  const cmd=process.platform==='win32'?'npm.cmd':'npm'
  const args=['ci','--ignore-scripts','--no-fund','--no-audit','--include=optional','--include=dev',...(offline?['--offline']:[])]
  const proc=spawnSync(cmd,args,{cwd:folder,stdio:'inherit',shell:process.platform==='win32'})
  if(proc.error)throw proc.error
  assert.equal(proc.status,0,'Unable to install the pinned Node dependencies')
}
function planInstall(root,manifest){
  const own=within(root,'.grove/installed.json')
  let old
  if(existsSync(own)){
    old=JSON.parse(read(own))
    assert(old.tool==='grove'&&old.schema===1,'Unknown owner for '+own)
  }
  const plan=[],conflicts=[]
  for(const [path,hash] of Object.entries(manifest.game)){
    const dest=within(root,path)
    const actual=existsSync(dest)?digest(dest):null
    if(actual===hash)continue
    if(actual&&old?.game?.[path]!==actual)conflicts.push(path)
    else plan.push({path,dest,hash})
  }
  assert(!conflicts.length,'Resolve local edits before installation: '+conflicts.join(', '))
  return {own,plan}
}
export async function install(target,{offline=false,dry=false}={}){
  assert(Number(process.versions.node.split('.')[0])>=22,'Use Node 24 or a current Node 22 release')
  const manifest=JSON.parse(read(join(io,'manifest.json')))
  const {revision}=manifest
  assert(manifest.schema===1&&manifest.tool==='grove')
  assert.equal(sum(JSON.stringify([manifest.runtime,manifest.game])).slice(0,20),revision,'Package identity mismatch')
  const root=realpathSync(resolve(target))
  assert(lstatSync(root).isDirectory(),'Choose a game folder')
  assert(digest(join(io,'install.mjs'))===manifest.installer,'Changed installer')
  for(const part of ['runtime','game'])for(const [path,sha] of Object.entries(manifest[part])){
    assert.equal(digest(within(join(io,part),path)),sha,'Changed package input '+path)
  }
  const dir=within(root,'.grove/runtime/'+revision)
  const {own,plan}=planInstall(root,manifest)
  const summary={root,revision,files:plan.map(e=>e.path),runtime:relative(root,dir)}
  if(dry)return {...summary,dry:true}
  if(!existsSync(dir)){
    mkdirSync(dirname(dir),{recursive:true})
    const scratch=mkdtempSync(join(dirname(dir),'.install-'))
    try{
      for(const path of Object.keys(manifest.runtime)){
        const dest=join(scratch,path)
        mkdirSync(dirname(dest),{recursive:true})
        copyFileSync(join(io,'runtime',path),dest)
      }
      npm(join(scratch,'factory'),offline)
      const checked=spawnSync(process.execPath,['--input-type=module','-e',"import('./factory/scripts/grove/catalog.mjs').then(()=>import('node:fs'))"],{cwd:scratch,stdio:'inherit'})
      assert.equal(checked.status,0,'Toolchain runtime failed to load')
      renameSync(scratch,dir)
    }finally{
      if(existsSync(scratch))rmSync(scratch,{recursive:true})
    }
  }
  for(const [path,sha] of Object.entries(manifest.runtime)){
    assert.equal(digest(within(dir,path)),sha,'Local toolchain is modified: '+path)
  }
  assert(existsSync(join(dir,'factory/node_modules/three/package.json')),'Incomplete local runtime, run npm ci in its factory folder')
  const write=(path,data)=>{
    mkdirSync(dirname(path),{recursive:true})
    const tmp=path+'.'+process.pid+'.tmp'
    writeFileSync(tmp,data,{flag:'wx'})
    renameSync(tmp,path)
  }
  for(const e of plan)write(e.dest,readFileSync(join(io,'game',e.path)))
  write(own,JSON.stringify(manifest,null,2)+'\n')
  return {...summary,next:'node tools/grove.mjs doctor'}
}
if(process.argv[1]&&pathToFileURL(realpathSync(process.argv[1])).href===import.meta.url){
  const {values,positionals}=parseArgs({allowPositionals:true,options:{
    'dry-run':{type:'boolean'},offline:{type:'boolean'},help:{type:'boolean'}}})
  if(values.help||positionals.length!==1)console.log('node install.mjs <existing game folder> [--dry-run] [--offline]')
  else console.log(JSON.stringify(await install(positionals[0],{dry:values['dry-run'],offline:values.offline}),null,2))
}
