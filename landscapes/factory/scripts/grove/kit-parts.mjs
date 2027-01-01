// Adapt published semantics to one row per placeable object. Detached meshes
// are available separately. No dependency on a game, renderer or authoring tool.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {Box3,Matrix4,Quaternion,Vector3} from 'three'
import {local} from './project.mjs'

const stem=name=>name.replace(/\.(glb|gltf)$/,'')
const xyz=values=>values.map(v=>+v.toFixed(5))
const vec=v=>new Vector3().fromArray(v)
const pose=({matrix,translation=[0,0,0],rotation=[0,0,0,1],scale=[1,1,1]})=>
  matrix?new Matrix4().fromArray(matrix):new Matrix4().compose(vec(translation),new Quaternion().fromArray(rotation),vec(scale))

// Use the checked glTF POSITION extrema. Transform all eight corners, including
// ancestor transforms. A rest-pose box is conservative for a rotated mesh. It
// does not predict the sweep of moving props, wind or animated skins.
function measure(doc,name){
  const scene=name===undefined?doc.scenes?.[doc.scene??0]:doc.scenes?.find(s=>s.name===name)
  if(!scene)return {}
  const seen=new Set(),box=new Box3()
  let triangles=0
  function visit(index,parent){
    assert(!seen.has(index),'Repeated node in kit scene')
    seen.add(index)
    const node=doc.nodes[index]
    const matrix=pose(node).premultiply(parent)
    if(node.mesh!==undefined)for(const primitive of doc.meshes[node.mesh].primitives){
      const position=doc.accessors[primitive.attributes.POSITION]
      assert(position.min?.length===3&&position.max?.length===3,'Missing kit position bounds')
      box.union(new Box3(vec(position.min),vec(position.max)).applyMatrix4(matrix))
      triangles+=(primitive.indices===undefined?position:doc.accessors[primitive.indices]).count/3
    }
    for(const child of node.children??[])visit(child,matrix)
  }
  for(const node of scene.nodes??[])visit(node,new Matrix4())
  if(box.isEmpty())return {}
  assert([...box.min,...box.max].every(Number.isFinite)&&Number.isInteger(triangles),'Invalid measured kit geometry')
  return {box,triangles}
}

function dimensions({assetDir,manifest:m}){
  const documents=new Map()
  function one(model,scene){
    assert(Object.hasOwn(m.files,model),'Missing model '+model)
    if(!documents.has(model)){
      const raw=readFileSync(local(assetDir,model))
      const bytes=model.endsWith('.glb')?raw.subarray(20,20+raw.readUInt32LE(12)):raw
      documents.set(model,JSON.parse(bytes.toString('utf8')))
    }
    return measure(documents.get(model),scene)
  }
  return (model,scene,children)=>{
    if(!/\.(glb|gltf)$/.test(model))return {}
    let {box,triangles}=one(model,scene)
    if(!box)return {}
    for(const child of children){
      const part=one(child.model)
      if(!part.box||!child.translation)return {}
      box.union(part.box.applyMatrix4(pose(child)))
      triangles+=part.triangles
    }
    return {size_m:xyz(box.getSize(new Vector3()).toArray()),triangles}
  }
}

function footprint(item){
  if(item.footprint_m)return item.footprint_m
  const polygon=item.footprint
  if(!Array.isArray(polygon)||!polygon.length)return
  return xyz([0,1].map(i=>{
    const values=polygon.map(pt=>pt[i])
    return Math.max(...values)-Math.min(...values)
  }))
}

// The original soil profile packages predate semantic surface tags.
// Prefer explicit tags on new kits. Never guess materials from a kit's name.
function surfaces(m,item){
  const tags=item.surface??m.semantics?.surface
  if(tags)return Array.isArray(tags)?tags:[tags]
  if(m.kind!=='soil')return []
  if(m.rights?.generator==='landscapes/factory/scripts/grove/soil/family.mjs'){
    if(item.profile==='courses')return ['stone','rock','courses']
    if(item.profile==='silt')return ['mud','silt']
  }
  return item.profile?[item.profile]:[]
}

function* entries(m){
  const s=m.semantics??{},entry=m.entry??m.id+'.gltf'
  if(m.kind==='family'&&s.members&&!Array.isArray(s.members)){
    for(const [member,item] of Object.entries(s.members))yield {member,item,model:item.model}
  }else if(m.kind==='building'){
    for(const [model,proof] of Object.entries(s.access??{})){
      // The dry mesh is the input to the weathering pass. It carries a
      // timetable but no pile marks and is not an assembled site variant.
      if(model===s.water_history?.control)continue
      const children=(s.doors??[]).map(d=>({
        model:d.model,translation:d.at,
        rotation:[0,Math.sin((d.yaw_radians??0)/2),0,Math.cos((d.yaw_radians??0)/2)]
      }))
      yield {member:stem(model),model,item:s,children,access:proof.passed?'enterable':undefined,
        opening_m:proof.passed?proof.aperture_m:undefined,foundation:[s.elevated,s.unmarked].includes(model)?'piles':'pad'}
    }
    for(const [model,item] of Object.entries(s.street??{})){
      yield {member:stem(model),model,item:{...s,...item},access:item.enterable===false?'sealed':undefined}
    }
    if(!s.access?.[entry]&&!s.street?.[entry])yield {member:m.id,model:entry,item:s}
    for(const model of new Set((s.doors??[]).map(d=>d.model))){
      yield {member:stem(model),model,item:{},part:true}
    }
  }else if(Array.isArray(s.members)||((m.kind??'species')==='species'&&m.variants?.length)){
    const members=s.members??m.variants.map(n=>m.id+'-'+n)
    for(const member of members)yield {member,item:s,model:entry,scene:member+'-0'}
  }else{
    const children=(s.parts??[]).map(p=>({...p,translation:s.sockets?.[p.socket]}))
    yield {member:m.id,model:s.body??entry,item:s,children}
    for(const model of new Set(children.map(c=>c.model)))yield {member:stem(model),model,item:{},part:true}
  }
}

export function* kitParts(kit){
  const {manifest:m}=kit,measured=dimensions(kit)
  for(const {part,item,children=[],...entry} of entries(m)){
    const tags=surfaces(m,item)
    const sockets=Object.keys(item.sockets??{}).sort()
    const clear_depth_m=item.clear_depth_m??item.physics?.clearDepth
    const facts={...entry,scope:part?'part':'assembly',footprint_m:footprint(item),zone:item.zone,
      pivot:item.pivot??item.origin,rig_family:item.rig_family,sockets:sockets.length?sockets:undefined,
      clear_depth_m,draft_m:item.draft_m??item.physics?.draft,surface:tags[0],repeat_m:item.repeat_m,
      sign:item.sign,layer:item.layer??m.layer,growth:item.growth}
    yield {facts,tags,measure:()=>measured(entry.model,entry.scene,children)}
  }
}
