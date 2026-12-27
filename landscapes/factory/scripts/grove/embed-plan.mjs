// The terrain recipe owns layout. Game meshes live in the site product so
// repainting a roof does not invalidate a single population page.
import {readFileSync,writeFileSync} from 'node:fs'
import {dirname,join,relative,resolve,isAbsolute} from 'node:path'
import assert from 'node:assert/strict'
import {failure,issue,requireValue} from './problems.mjs'
import {Matrix4,Vector3} from 'three'
import {fileHash,json,publish,save,stamp,tools} from './files.mjs'
import {local} from './project.mjs'
import {decodeProp,checkProp} from './prop.mjs'
import {fittedPoints} from './prop-light.mjs'
import {bearing,wallBodies,worldXZ} from './foundation.mjs'
import {layoutFor} from './layout.mjs'
import {seatLine} from './line-seat.mjs'
import {lineConflict} from './line-clearance.mjs'
import {survey,sample} from './survey.mjs'
import {makeWalkway} from './walkway-mesh.mjs'
import {checkWalkway,checkPiles} from './walkway-check.mjs'
import {pose} from './support.mjs'

export async function planEmbeds(terrain,root,world,player,devices={}){
  const design=layoutFor(world)
  const models=new Map(),assets={},images={},instances=[],files=new Map()
  async function read(f){
    assert(!isAbsolute(f.asset),f.id+' needs an asset path relative to the terrain file')
    const file=local(root,relative(root,resolve(dirname(terrain),f.asset)))
    if(!files.has(file)){
      let model
      try{model=await decodeProp(readFileSync(file))}
      catch(error){
        const missing=error.code==='ENOENT'
        throw failure(f.id+' ('+f.asset+'): '+error.message,
          issue(missing?'MISSING_ASSET':'INVALID_ASSET','features/'+f.id+'/asset',f.asset,'GLB',
            missing?'Set a game-local path relative to the terrain file.':'Inspect the GLB with craft prop before fitting it.'))
      }
      files.set(file,model)
    }
    return files.get(file)
  }
  function register(model){
    const {hash,triangles,meshBytes,pivot,size,warnings}=model
    const key='prop-'+hash.slice(0,20)
    if(!models.has(key)){
      models.set(key,model)
      assets[key]={file:key+'.glb',sha256:hash,triangles,meshBytes,pivot,size,warnings}
      for(const [name,{data,...image}] of model.maps)images[name]=image
    }
    return key
  }
  const load=async f=>register(await read(f))
  for(const f of design.embeds){
    const asset=await load(f),model=models.get(asset)
    const contact=checkProp(f,model,player)
    const walls=wallBodies(f)
    for(const wall of walls){
      const hit=design.blocker(wall)
      requireValue(!hit,f.id+' wall overlaps '+hit+'. Stop the path at the apron or widen the doorway.',
        'WALL_CONFLICT','features/'+f.id,hit,null,'Stop the path at the apron or widen the doorway.')
    }
    instances.push({id:f.id,asset,contact,walls})
  }
  const lines=[]
  async function sequence(id,asset,count){
    if(!Array.isArray(asset))return load({asset,id})
    // Load only the parts used by this run. Repeated entries are allowed
    // so the game can choose a cadence such as post, post, lantern.
    const keys=[]
    for(const file of asset.slice(0,count))keys.push(await load({asset:file,id}))
    return keys
  }
  for(const f of design.lines){
    for(const body of f.bodies){
      const hit=lineConflict(world,design,body)
      requireValue(!hit,body.id+' overlaps '+hit+'. Move the line or add a gap through the crossing.',
        'LINE_CONFLICT','features/'+f.id,hit,null,'Move the line or add a gap through the crossing.',{element:body.id})
    }
    const post=await sequence(f.id,f.asset,f.posts.length)
    const rail=f.rail?await sequence(f.id+' rail',f.rail.asset,f.spans.length):undefined
    const panel=f.wall?await sequence(f.id+' panel',f.wall.asset,f.spans.length):undefined
    lines.push({id:f.id,post,...(rail?{rail}:{}),...(panel?{panel}:{})})
  }
  const walkways=[]
  const maxBytes=Math.min(Infinity,...Object.values(devices).map(p=>p.meshMiB*1024**2))
  for(const f of design.walkways){
    const boards=[]
    for(const asset of [f.asset].flat().slice(0,f.boards))boards.push(await read({id:f.id,asset}))
    const timber=await read({id:f.id+' support',asset:f.support.asset})
    const guards=f.guard?{post:await read({id:f.id+' guard',asset:f.guard.asset}),
      rail:await read({id:f.id+' handrail',asset:f.guard.rail.asset})}:undefined
    const {model,piles,at,maxError,thickness,braces,ties}=await makeWalkway(f,boards,timber,maxBytes,guards)
    const inputs={boards:boards.map(b=>b.hash),timber:timber.hash}
    if(guards)Object.assign(inputs,{post:guards.post.hash,rail:guards.rail.hash})
    walkways.push({...pose(f.id,register(model),model,new Matrix4().makeTranslation(...at)),
      kind:'walkway',inputs,piles,maxError,thickness,braces,ties})
  }
  const manifest={assets,images,instances,lines,...(walkways.length?{walkways}:{})}
  const code=['embed-plan','prop','prop-light','foundation',...(lines.length?['dresser','line-clearance','line-seat','path-profile','wall-seat','support']:[])]
  if(walkways.length)code.push('walkway','walkway-check','walkway-mesh','support','gltf','basis','path-profile','../world/deck')
  return {models,manifest,player,key:stamp([manifest,...code.map(k=>fileHash(join(tools,k+'.mjs')))])}
}

function columns(matrix){
  const a=matrix.elements
  return [0,4,8,12].map(i=>a.slice(i,i+4))
}
export function seatEmbeds(plan,world,ground,resolution=1){
  const {assets,images}=plan.manifest
  const {embeds:sites,lines,walkways}=layoutFor(world)
  const placements=plan.manifest.instances.map((row,i)=>{
    const f=sites[i],model=plan.models.get(row.asset)
    const [x,z]=f.center,level=ground(x,z)
    const support=bearing(f,ground,level,world.grid,resolution)
    // Test the actual bearing vertices too. A hollow in the interior
    // could leave a central post suspended with all corners still level.
    const [px,py,pz]=model.pivot,angle=(f.yaw??0)*Math.PI/180
    const scale=f.scale
    for(const {attributes:{POSITION:p},indices} of model.geometry){
      for(const j of new Set(indices))if(p[3*j+1]*scale<=.01){
        const [u,v]=worldXZ(f,p[3*j]*scale,p[3*j+2]*scale)
        const delta=Math.abs(ground(u,v)-level)
        if(delta>.001)throw failure(f.id+' loses support at '+u+','+v,
          issue('FOUNDATION_CONTACT','features/'+f.id,delta,.001,'Fit all base vertices within the level pad.',{at:[u,v],unit:'m'}))
        support.maxError=Math.max(support.maxError,delta)
      }
    }
    // A one-centimetre seat keeps the lower edge buried after f32 packing.
    const at=[x,level-.01,z]
    const matrix=new Matrix4().makeRotationY(-angle).scale(new Vector3(scale,scale,scale)).setPosition(...at)
    const cooked=columns(matrix)
    matrix.multiply(new Matrix4().makeTranslation(-px,-py,-pz))
    return {...row,at,level,scale,yaw:f.yaw??0,matrix:columns(matrix),cooked,support}
  })
  for(const [i,f] of lines.entries()){
    const line=plan.manifest.lines[i]
    assert.equal(line.id,f.id)
    for(const p of seatLine(f,line,plan.models,ground,world.grid,resolution))placements.push(p)
  }
  for(const [i,f] of walkways.entries()){
    const {maxError,...row}=plan.manifest.walkways[i]
    assert.equal(row.id,f.id)
    const support={...checkWalkway(f,world,ground,plan.player,resolution),
      ...checkPiles(f.id,row.piles,world.grid,ground,resolution),maxError}
    placements.push({...row,runs:f.runs,support})
  }
  assert.equal(new Set(placements.map(p=>p.id)).size,placements.length,'Duplicate GLB placement ID')
  for(const p of placements){
    const points=fittedPoints(plan.models.get(p.asset).lights,p.cooked)
    if(points.length)p.lights=points
  }
  return {schema:1,up:'+Y',units:'metres',assets,images,placements}
}
export function saveEmbeds(dir,plan,manifest){
  for(const [key,model] of plan.models)writeFileSync(join(dir,manifest.assets[key].file),model.bytes)
  save(join(dir,'embeds.json'),manifest)
}

export async function loadEmbeds({site,siteReport}){
  const {assets,placements}=json(join(site,'embeds.json'))
  const models=new Map()
  for(const [key,{file,sha256}] of Object.entries(assets)){
    assert.equal(file,key+'.glb')
    assert.equal(siteReport.files[file],sha256)
    const model=await decodeProp(readFileSync(join(site,file)))
    assert.equal(model.hash,sha256)
    models.set(key,model)
  }
  for(const p of placements){
    const points=fittedPoints(models.get(p.asset).lights,p.cooked)
    if(p.lights)assert.deepEqual(p.lights,points,'Mismatched light positions on '+p.id)
    if(points.length)p.lights=points
  }
  return {models,placements}
}

export async function previewEmbeds(out,root,file,{spec,world,source},player){
  const {embeds,lines,walkways}=layoutFor(world)
  assert(embeds.length||lines.length||walkways.length,'Add an embed, line or walkway feature to the terrain recipe')
  const plan=await planEmbeds(resolve(dirname(file),spec.terrain),root,world,player)
  const data=survey(world,source)
  const manifest=seatEmbeds(plan,world,(x,z)=>sample(data,world,x,z))
  const key=stamp([plan.key,manifest])
  const dir=join(out,'embeds',spec.id+'-'+key)
  await publish(dir,async path=>{
    saveEmbeds(path,plan,manifest)
    const files=Object.fromEntries(Object.values(manifest.assets).map(a=>[a.file,a.sha256]))
    files['embeds.json']=fileHash(join(path,'embeds.json'))
    return {key,files}
  })
  return {id:spec.id,manifest:join(dir,'embeds.json'),assets:Object.keys(manifest.assets).length,
    placements:manifest.placements.map(({id,at,support,contact,line,kind})=>({id,at,line,kind,
      maxError:support.maxError,terraces:support.terraces,burial:support.burial,gap:support.gap,
      ...(kind==='walkway'?support:{}),...contact}))}
}
