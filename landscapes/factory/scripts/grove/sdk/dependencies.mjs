// A fast hit still checks the exact files the build owns and the kits it
// consumed. Missing products may be restored from recipes. Changed files
// are human work until the person who changed them decides otherwise.
import assert from 'node:assert/strict'
import {existsSync,lstatSync,readdirSync} from 'node:fs'
import {join,relative} from 'node:path'
import {fileHash,json,repo,sha,sourceIndex,tools} from '../files.mjs'
import {inside,local} from '../project.mjs'
import {inputs,rules} from '../reuse.mjs'
import {defaultAssetsRoot} from '../thrum-assets.mjs'
import {resolveKit} from '../kit-library.mjs'
import {previous} from './managed.mjs'
import {soundscapeRevision} from './soundscape.mjs'

const digest = value=>sha(JSON.stringify(value))

function collect(root,dir,files,include) {
  const folder=local(root,dir)
  if(!existsSync(folder)) return
  for (const leaf of readdirSync(folder).sort()) {
    if(leaf==='.DS_Store') continue
    const name=join(dir,leaf), file=local(root,name), stat=lstatSync(file)
    if(stat.isDirectory()) collect(root,name,files,include)
    else if(include(name)) {
      assert(stat.isFile(),'Expected a regular SDK input '+name)
      files[name]=fileHash(file)
    }
  }
}

// Hold review pins to the actual game code. Artist-owned controls and
// camera settings are outside the generated asset manifest.
export function gameRevision(root) {
  const sources={}
  collect(root,'src',sources,name=>name.endsWith('.rs'))
  for (const name of ['Cargo.toml','Cargo.lock','rust-toolchain.toml']) {
    const file=local(root,name)
    if(existsSync(file))sources[name]=fileHash(file)
  }
  return digest(sources)
}

export function compilerRevision(audio=false) {
  const modules={}
  if(audio)modules.foley=soundscapeRevision()
  for (const folder of ['sdk','species','props','machines','soil','settle']) {
    // Reference plants arrive as independent, content-pinned kits. Their
    // offline authoring code is never imported during world compilation.
    collect(tools,folder,modules,name=>!name.startsWith(join('species','ref-plant')+'/')&&
      /\.(?:mjs|js|rs|in)$/.test(name)&&!name.endsWith('.test.mjs'))
  }
  return digest([rules(),modules,fileHash(join(repo,'assets.lock.json'))])
}

// A world whose sources reach outside the authoring folder deliberately
// uses the normal incremental Grove path. A game module may have its own
// dependencies, so treat it the same way.
export function authoring(root,plans,revision) {
  const world = local(root,'world')
  const files={'grove.json':fileHash(local(root,'grove.json'))}
  if(!plans.every(p=>inside(world,p.file))) return null
  let share = true
  collect(root,'world',files,name=>{
    // Questions and route controls are review inputs. An edit does not
    // change the delivered art, terrain or placement page bytes.
    if(['world/visits.json','world/brief.json','world/plan.lock.json','world/walks.json'].includes(name))return false
    if(/\.(?:mjs|js|cjs)$/.test(name)) share=false
    return true
  })
  for(const name of Object.keys(files)) {
    // Locked Reference Studio view paths are relative to their own pack.
    // The full file set above already includes their bytes. referenceLocks
    // also verifies that the exact manifest and each view still agree.
    if(!name.endsWith('.json')||/^world\/refs\/[a-z][a-z0-9-]*\/manifest\.json$/.test(name))continue
    const match=value=>{
      if(!value||typeof value!=='object')return
      for(const [key,v] of Object.entries(value)){
        if(typeof v==='string' && ['file','asset','terrain','module'].includes(key) &&
          (/\.\.\//.test(v)||/\.(?:glb|mjs|jpg|webp|png|jpeg)$/i.test(v)&&!inside(world,join(root,v)))) share=false
        else match(v)
      }
    }
    match(json(local(root,name)))
  }
  return share?digest([revision,files]):null
}

export function reuse(root,out,key) {
  const {files,report}=previous(root)
  if(!key||key!==report?.key||!Object.keys(files).every(name=>existsSync(local(root,name)))) return
  for(const scene of report.worlds) {
    if(!existsSync(join(out,scene.id+'.json')))return
    const product=inputs(out,scene.id)
    if(digest(product)!==scene.product) return
  }
  const store=defaultAssetsRoot()
  for(const {id,biome,kind,fingerprint,concept} of report.stock) {
    // The full private manifests and all file digests were verified before
    // looking up the cache key, which includes the recipe's exact pins.
    if(concept)continue
    if(!store||resolveKit(store,id,{biome,kind}).manifest.fingerprint!==fingerprint)return
  }
  sourceIndex()
  const bytes=Object.keys(files).reduce((sum,path)=>sum+lstatSync(local(root,path)).size,0)
  return {report,bytes,delta:{created:[],changed:[],removed:[],unchanged:Object.keys(files).length}}
}

export function referenceLocks(root,locks={}) {
  const references=[]
  for(const [id,pin] of Object.entries(locks)) {
    assert(/^[a-z][a-z0-9-]{0,47}$/.test(id)&&/^[a-f0-9]{64}$/.test(pin),'Expected a pinned reference '+id)
    const folder=local(root,'world/refs/'+id),file=local(folder,'manifest.json')
    assert.equal(fileHash(file),pin,'Reference '+id+' was revised. Review the new lock before repinning.')
    const m=json(file)
    assert(m.id===id&&m.schema===1&&m.kind==='references'&&m.locked===true&&m.license==='reference-only','Not a locked reference '+id)
    assert(Array.isArray(m.views)&&m.views.length>0,'Missing views '+id)
    for(const v of m.views) {
      assert(/^[a-z][a-z0-9-]{0,47}\.png$/.test(v.file)&&m.files[v.file]===v.sha256,'Invalid view '+v.file)
      assert.equal(fileHash(local(folder,v.file)),v.sha256,'Changed view '+v.file)
    }
    references.push({id,sha256:pin,path:relative(root,file),views:m.views.length})
  }
  return references
}
