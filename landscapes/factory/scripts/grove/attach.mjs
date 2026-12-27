// Atomically stage a habitat with a stable res:// URL. Only replace files we
// own, and only while they are byte-identical to the previous publication.
import {join,basename,dirname} from 'node:path'
import {lstatSync,readdirSync,mkdirSync,renameSync,mkdtempSync,existsSync,rmSync,copyFileSync,constants} from 'node:fs'
import {json,fileHash,save} from './files.mjs'
import {local,names} from './project.mjs'
import assert from 'node:assert/strict'

const note='.grove-mount.json'
function regular(dir,name){
  assert(name===basename(name)&&!name.includes('\\')&&name!=='.'&&name!=='..','Bad file name')
  const file=join(dir,name)
  assert(lstatSync(file).isFile(),'Expected a regular file '+file)
  return file
}
function current(dst,id){
  if(!existsSync(dst))return {uids:[]}
  assert(existsSync(join(dst,note)),'Refusing a folder the game already owns: '+dst)
  const {tool,world,files,key}=json(regular(dst,note))
  assert(tool==='grove'&&id===world&&files&&key,'Unknown habitat receipt')
  for(const [name,hash] of Object.entries(files))assert.equal(fileHash(regular(dst,name)),hash,'Keep your local change before updating '+name)
  const uids=[]
  for(const name of readdirSync(dst)){
    if(name===note||Object.hasOwn(files,name))continue
    assert(name.endsWith('.uid')&&Object.hasOwn(files,name.slice(0,-4)),'Local file in the generated habitat: '+name)
    uids.push(regular(dst,name))
  }
  return {uids,key,files}
}
export function mountedGodot(root,id){
  assert(names.test(id))
  return current(local(root,'grove/'+id),id).key
}
export function attach(root,dir,report,dry=false){
  const {descriptor:{id},entry,key}=report
  assert(names.test(id)&&report.engine==='godot'&&entry==='grove/'+id+'/habitat.tscn')
  assert(existsSync(local(root,'project.godot')),'Attach requires an existing project.godot')
  const prefix=dirname(entry)+'/',path=local(root,dirname(entry)),url='res://'+entry
  const files=Object.fromEntries(Object.entries(report.files).filter(([f])=>f.startsWith(prefix)).map(([f,v])=>[f.slice(prefix.length),v]))
  assert(Object.hasOwn(files,'site.grove')&&Object.hasOwn(files,'habitat.gd')&&Object.hasOwn(files,'habitat.tscn'))
  const prev=current(path,id)
  const unchanged=prev.key===key&&JSON.stringify(prev.files)===JSON.stringify(files)
  const result={id,key,url,unchanged,dry,files:Object.keys(files).length,previous:prev.key}
  if(dry||unchanged)return result
  const parent=dirname(path)
  mkdirSync(parent,{recursive:true})
  const stage=mkdtempSync(join(parent,'.'+id+'-'))
  const backup=stage+'-previous'
  const copy=(src,dest)=>copyFileSync(src,dest,constants.COPYFILE_EXCL|constants.COPYFILE_FICLONE)
  try{
    for(const [name,hash] of Object.entries(files)){
      const dest=join(stage,name)
      copy(regular(join(dir,prefix),name),dest)
      assert.equal(fileHash(dest),hash,'Changed delivery '+name)
    }
    for(const uid of prev.uids)if(Object.hasOwn(files,basename(uid).slice(0,-4)))copy(uid,join(stage,basename(uid)))
    save(join(stage,note),{schema:1,tool:'grove',world:id,key,files})
    // Recheck for local modifications between discovery and the final rename.
    assert.deepEqual(current(path,id),prev,'Host changed while preparing delivery')
    if(prev.key)renameSync(path,backup)
    try{
      renameSync(stage,path)
    }catch(error){
      if(prev.key)renameSync(backup,path)
      throw error
    }
    if(prev.key)rmSync(backup,{recursive:true})
    return result
  }finally{if(existsSync(stage))rmSync(stage,{recursive:true})}
}
