// Read the game's metadata as data. A fresh chat should see the creator's
// decisions and where to investigate next, without running any host code.
import {join,resolve,dirname,basename,delimiter,relative,extname,sep,isAbsolute} from 'node:path'
import {existsSync,readFileSync,readdirSync,lstatSync,statSync,mkdirSync,renameSync,mkdtempSync,rmSync,copyFileSync,writeFileSync,accessSync,constants} from 'node:fs'
import {createRequire} from 'node:module'
import assert from 'node:assert/strict'
import {repo,family,json,save,sha,fileHash,sources,sourceIndex} from './files.mjs'
import {selectStarters,starters,starterFiles} from './starters.mjs'
import {detect,game} from './game.mjs'
import {search,familySpec} from './recipe.mjs'
import {propList} from './props/index.mjs'
export const templates=join(repo,'examples')
export const names=/^[a-z][a-z0-9-]{1,63}$/
export const inside=(root,file)=>{
  const path=relative(root,file)
  return path&&path!=='..'&&!path.startsWith('..'+sep)&&!isAbsolute(path)
}
export function local(root,name){
  const dest=resolve(root,name)
  assert(inside(root,dest),'Expected a path inside the game')
  let path=root
  for(const entry of relative(root,dest).split(sep)){
    path=join(path,entry)
    assert(!lstatSync(path,{throwIfNoEntry:false})?.isSymbolicLink(),'Refusing linked destination '+name)
  }
  return dest
}
export function once(root,name,bytes){
  const path=local(root,name)
  mkdirSync(dirname(path),{recursive:true})
  if(existsSync(path)){
    assert.equal(fileHash(path),sha(bytes),'Existing file differs. Keep the original or choose a new name: '+name)
    return {path,reused:true}
  }
  writeFileSync(path,bytes,{flag:'wx'})
  return {path,reused:false}
}
export const record=(root,name,value)=>once(root,name,JSON.stringify(value,null,2)+'\n')
const ignored=new Set(['build','dist','Library','LibraryCache','target','out','node_modules','logs','tmp','Temp','Saved','DerivedDataCache','Binaries','Intermediate','addons','vendor','grove','obj','bin'])
const matchable=/\.(gltf|glb|obj|blend|fbx|tscn|tres|uasset|prefab|material|mat|exr|hdr|ktx2|png|jpe?g|webp|wav|ogg)$/i
export function inventory(root,limit=25000){
  const kinds={},marks=[],files=[],assets=[],dirs=[root]
  let scanned=0
  while(dirs.length&&scanned<limit){
    const dir=dirs.shift()
    for(const entry of readdirSync(dir,{withFileTypes:true}).sort((a,b)=>a.name<b.name?-1:a.name>b.name?1:0)){
      if(entry.name.startsWith('.')||entry.isSymbolicLink())continue
      if(++scanned>limit)break
      const path=join(dir,entry.name),name=relative(root,path).split(sep).join('/')
      if(entry.isDirectory()){
        if(!ignored.has(entry.name))dirs.push(path)
      }else if(entry.isFile()){
        if(entry.name==='asset.json')assets.push(path)
        if(matchable.test(entry.name)){
          const ext=extname(name).slice(1).toLowerCase()
          kinds[ext]=(kinds[ext]||0)+1
          files.push(name)
        }
        if(/(controller|motor|handling|player|movement|physics|vehicle|budget|performance|agent[s]?\.md|style|art[-_ ]?direction|game[-_ ]?design|brief|project.godot|Cargo.toml|\.uproject|ProjectVersion\.txt|README\.md)/i.test(entry.name)&&!matchable.test(entry.name))marks.push(name)
      }
    }
  }
  return {kinds,files,marks,assets,scanned,truncated:scanned>=limit}
}
function host(root){
  const godot=join(root,'project.godot')
  const cargo=join(root,'Cargo.toml')
  let name
  const hints={}
  if(existsSync(godot)){
    const text=readFileSync(godot,'utf8')
    for(const [key,re] of [['application',/^config\/name="(.*)"/m],['entry',/^run\/main_scene="(.*)"/m],
      ['renderer',/^renderer\/rendering_method="(.*)"/m],['physicsHz',/^common\/physics_ticks_per_second=(\d+)/m],
      ['gravity',/^3d\/default_gravity=([\d.]+)/m]]){
      const value=re.exec(text)?.[1]
      if(value)hints[key]=value
    }
    name=hints.application
  }else if(existsSync(cargo))name=readFileSync(cargo,'utf8').match(/^name\s*=\s*"([^"]+)"/m)?.[1]
  return {name:name||basename(root),engines:detect(root),hints}
}
function executable(...names){
  for(const name of names.filter(Boolean)){
    const test=(name.includes('/')||name.includes('\\'))?[resolve(name)]:(process.env.PATH||'').split(delimiter).flatMap(dir=>[join(dir,name),...(process.platform==='win32'?[join(dir,name+'.exe')]:[])])
    for(const path of test){
      try{accessSync(path,constants.X_OK);if(statSync(path).isFile())return path}catch{}
    }
  }
  return null
}
export function toolchain(){
  let playwright=false
  try{playwright=!!createRequire(import.meta.url).resolve(process.env.PLAYWRIGHT_PATH||'playwright')}catch{}
  const client=join(repo,'factory/scripts/nano_banana/generate.py')
  return {node:process.version,godot:executable(process.env.GODOT_BIN,'godot','godot4','/Applications/Godot.app/Contents/MacOS/Godot'),
    thrum:executable(process.env.THRUM_BIN,'thrum'),
    cargo:executable(process.env.CARGO,'cargo'),wasmBindgen:executable('wasm-bindgen'),
    thrumCook:executable(process.env.THRUM_COOK,'thrum-cook'),blender:executable(process.env.BLENDER_BIN,'blender','/Applications/Blender.app/Contents/MacOS/Blender'),
    ffmpeg:executable('ffmpeg'),ffprobe:executable('ffprobe'),playwright,
    nanoBanana:{cli:executable('nano-banana'),python:executable('python3'),script:existsSync(client)?client:null},
    nanoBananaKeyInEnvironment:!!(process.env.GEMINI_API_KEY||process.env.GOOGLE_API_KEY),
    tripo:'Check the current session for a connected Tripo Studio tool. No credentials read.'}
}
export function doctor(root){
  const project=host(root),scan=inventory(root),receipts=join(root,'.grove/installed.json')
  let selection
  if(existsSync(join(root,'grove.json'))){
    const {worlds,profile}=game(root)
    selection={...profile,worlds:Object.fromEntries(Object.entries(worlds).map(([id,f])=>[id,relative(root,f)]))}
  }
  const tools=toolchain()
  return {project,selection,revision:existsSync(receipts)?json(receipts).revision:'workspace',
    inspect:scan.marks.slice(0,20),existing:{types:scan.kinds,assetRecords:scan.assets.length,examples:scan.files.slice(0,7),truncated:scan.truncated},
    inventory:{generators:search().length,gameFamilies:familiesHere(root).map(r=>r.id),extensions:extensions(root),
      references:here(root,'references').map(f=>relative(root,f))},
    tools,next:selection?'Read the game’s inputs, then build only what changed.':'Select a game profile with init, or make a standalone asset.'}
}
export function init(root,target,example='both'){
  const dest=local(root,'grove.json')
  assert(!existsSync(dest),'This game already has grove.json. Its recipes are game-owned.')
  const context=host(root),engine=target??(context.engines.length===1?context.engines[0]:null)
  assert(['godot','thrum','preview'].includes(engine),'Set the target to godot, thrum or preview')
  assert(engine==='preview'||!context.engines.length||context.engines.includes(engine),'Target differs from this game')
  const gorge=example==='gorge'
  assert(!gorge||engine==='thrum','The flood study requires the public Thrum SDK')
  const ids=selectStarters(example)
  const flood=join(repo,'factory/examples/flood')
  const profile=json(join(gorge?flood:templates,'grove.json'))
  profile.game=context.name
  profile.engine=engine
  if(!gorge)profile.worlds=Object.fromEntries(ids.map(id=>[id,'world/grove/'+starters[id].file+'.json']))
  if(gorge)profile.intent='Explore how channel erosion and flash floods affect the transport route, banks and store.'
  else if(ids.some(id=>starters[id].local))
    profile.intent='Free first-person exploration on foot, with close views along trails and at camp.'
  if(engine==='godot'){
    profile.delivery.devices={desktop:profile.delivery.devices.mac}
    profile.delivery.textureFormat='bc7'
  }
  const pairs=[]
  if(gorge)for(const path of ['world/stand.json','world/river.json','world/production.json']){
    pairs.push([path,readFileSync(join(flood,path))])
  }
  else for(const id of ids)for(const {to,from,source,optional} of starterFiles(id,[engine])){
    const file=source?join(sources,sourceIndex([source])[source].file):join(templates,from)
    if(optional&&!existsSync(file))continue
    pairs.push([to,readFileSync(file)])
  }
  for(const [name,data] of pairs){
    const path=local(root,name)
    assert(!existsSync(path)||fileHash(path)===sha(data),'A game file already exists at '+name)
  }
  for(const [name,data] of pairs)once(root,name,data)
  record(root,'grove.json',profile)
  return {created:dest,worlds:profile.worlds,engine,settings:'Sample movement and budgets. Match these to your host game before delivery.'}
}
// Discovery is a directory listing. A game module can be incomplete or
// untrusted, so doctor and list never import one or decode a prop.
export function extensions(root){
  const rows=[]
  for(const [kind,folder,suffix] of [['biome','biomes','.json'],['material','materials','.json'],
    ['species','species','.mjs'],['prop','props','.glb']]){
    const dir=local(root,'world/'+folder)
    if(!existsSync(dir))continue
    for(const entry of readdirSync(dir,{withFileTypes:true})){
      if(!entry.isFile()||entry.name.startsWith('.')||!entry.name.endsWith(suffix))continue
      rows.push({kind,id:entry.name.slice(0,-suffix.length),path:'world/'+folder+'/'+entry.name})
    }
  }
  return rows.sort((a,b)=>a.path<b.path?-1:a.path>b.path?1:0)
}
function here(root,what){
  const dir=local(root,'world/'+what)
  return existsSync(dir)?readdirSync(dir,{withFileTypes:true}).filter(e=>e.isFile()&&e.name.endsWith('.json')).map(e=>join(dir,e.name)).sort():[]
}
export function familyPaths(root){
  return here(root,'families').map(file=>({kind:'family',id:basename(file,'.json'),path:'world/families/'+basename(file)}))
}
function familiesHere(root){
  return familyPaths(root).map(({path})=>({...json(join(root,path)),path}))
}
export function requestFor(root,name){
  if(name.endsWith('.json'))return json(resolve(name))
  const row=familiesHere(root).find(f=>f.id===name)
  if(row)return json(join(root,row.path))
  return name
}
export function adopt(root,brief){
  assert(brief&&names.test(brief.id)&&!search().some(row=>row.kind===brief.id),'Name the new family independently of its generator')
  familySpec(brief)
  return record(root,'world/families/'+brief.id+'.json',brief)
}
export function find(root,terms='',mount=process.env.GROVE_LIBRARY){
  const tokens=terms.toLowerCase().split(/[\s,]+/).filter(Boolean)
  const match=what=>tokens.every(t=>what.toLowerCase().includes(t))
  const results=search(terms)
  for(const item of propList())if(match([item.id,item.kind,item.label,...item.tags].join(' ')))results.push(item)
  const entries=extensions(root)
  const registered=new Set(entries.map(q=>q.path))
  for(const entry of entries)if(match(entry.kind+' '+entry.path))results.push({source:'game',...entry})
  for(const {path,id,intent,kind,tags} of familiesHere(root)){
    if(match([path,id,intent,kind,tags].join(' ')))results.push({id,kind,intent,path,source:'game recipe'})
  }
  const trees=[[root,'game']]
  if(mount)trees.push([resolve(mount),'library'])
  else if(existsSync(join(repo,'factory/ASSET-STORAGE.md'))&&root!==repo)trees.push([join(repo,'factory'),'library'])
  for(const [base,source] of trees){
    const {assets,files}=inventory(base)
    for(const path of assets){
      try{
        const {id,kind,tags,status,displayName}=json(path)
        if(!id||!match([id,kind,tags,displayName].join(' ')))continue
        results.push({source,id,kind,path:relative(base,path),visualAcceptance:String(status?.visualAcceptance||'unverified').slice(0,164)})
      }catch{continue}
    }
    if(terms&&source==='game'){
      const matches=files.filter(f=>!registered.has(f)&&match(f))
      for(const path of matches.slice(0,30))results.push({source,path})
      if(matches.length>30)results.push({additionalFileMatches:matches.length-30})
    }
  }
  return results
}
