// Final interchange checks shared by the Grove generator, independent Craft
// exports and the offline catalogue audit. No dependency on a game or SDK.
import assert from 'node:assert/strict'
import {readFileSync,statSync} from 'node:fs'
import {join} from 'node:path'
import sharp from 'sharp'
import validator from 'gltf-validator'
import {json,sha} from './files.mjs'
import {local} from './project.mjs'

const total=(list,fn)=>list.reduce((sum,value)=>sum+fn(value),0)

// Count what is stored in each mesh. For static kits each mesh is one
// variant/LOD. A skinned multi-mesh model may share views between meshes.
function meshCost(doc,mesh){
  const views=new Set()
  let triangles=0,vertices=0
  function accessor(id){
    const a=doc.accessors[id]
    if(a.bufferView!==undefined)views.add(a.bufferView)
    if(a.sparse)for(const part of ['indices','values'])views.add(a.sparse[part].bufferView)
    return a.count
  }
  for(const p of mesh.primitives){
    assert((p.mode??4)===4,'Publish triangle lists for portability')
    const count=accessor(p.attributes.POSITION)
    vertices+=count
    for(const id of Object.values(p.attributes))accessor(id)
    for(const target of p.targets??[])for(const id of Object.values(target))accessor(id)
    triangles+=(p.indices===undefined?count:accessor(p.indices))/3
  }
  return {name:mesh.name??'',triangles,vertices,meshBytes:total([...views],i=>doc.bufferViews[i].byteLength)}
}

async function modelCost(dir,name,files){
  const bytes=readFileSync(local(dir,name))
  const resource=async key=>{
    assert(Object.hasOwn(files,key),'Undeclared resource '+key)
    const data=readFileSync(local(dir,key))
    assert.equal(sha(data),files[key],'Changed resource '+key)
    // The validator reads the backing buffer. Small Node buffers can be
    // slices of an unrelated allocation with a nonzero byteOffset.
    return new Uint8Array(data)
  }
  const {issues,info}=await validator.validateBytes(new Uint8Array(bytes),{maxIssues:0,externalResourceFunction:resource})
  assert(!issues.numErrors&&!issues.numWarnings,name+' '+JSON.stringify(issues.messages.filter(i=>i.severity<2).slice(0,5)))
  const binary=name.endsWith('.glb')
  const doc=binary?JSON.parse(bytes.subarray(20,20+bytes.readUInt32LE(12))):json(join(dir,name))
  for(const row of [...doc.buffers??[],...doc.images??[]]){
    if(row.uri===undefined)continue
    assert(!binary&&Object.hasOwn(files,row.uri),'Expected a self-contained glTF payload in '+name)
  }
  const meshes=(doc.meshes??[]).map(mesh=>meshCost(doc,mesh))
  const imageViews=new Set((doc.images??[]).map(i=>i.bufferView).filter(i=>i!==undefined))
  const textureBytes=total([...imageViews],i=>doc.bufferViews[i].byteLength)
  return {triangles:info.totalTriangleCount??0,vertices:info.totalVertexCount??0,
    meshBytes:total(doc.buffers??[],b=>b.byteLength)-textureBytes,
    textureBytes,animations:info.animationCount??0,skins:doc.skins?.length??0,meshes}
}

// Storage totals, not residency. Shared external textures count once and
// companion/preview/licence bytes remain visible in the payload total.
export async function inspectPayload(dir,files){
  const result={triangles:0,vertices:0,meshBytes:0,textureBytes:0,payloadBytes:0,models:{}}
  for(const name of Object.keys(files).sort()){
    const size=statSync(local(dir,name)).size
    assert(size>0,'Empty payload '+name)
    result.payloadBytes+=size
    if(/\.(gltf|glb)$/.test(name)){
      const cost=await modelCost(dir,name,files)
      result.models[name]=cost
      for(const field of ['triangles','vertices','meshBytes','textureBytes'])result[field]+=cost[field]
    }else if(name!=='preview.png'&&/\.(png|jpe?g)$/.test(name))result.textureBytes+=size
  }
  return result
}

// Validate the named connections that a placement, rig or mechanics tool
// dereferences. The schema covers their shape. A string alone doesn't
// establish that a detached part, socket or animation survived the export.
export function checkPayloadLinks({kind,entry,semantics:s,files,budgets:{models}}){
  const mesh=(name,role)=>{
    assert(models[name]?.triangles>0,'Missing '+role+' model '+name)
    return models[name]
  }
  assert(Object.hasOwn(files,entry),'Missing entry '+entry)
  if(kind==='vehicle'||kind==='mechanism'){
    mesh(s.body??entry,'body')
    const socket=name=>assert(Object.hasOwn(s.sockets,name),'Unknown socket '+name)
    for(const seat of s.seats??[])socket(seat)
    const joints=new Map()
    for(const {id,socket:name} of s.joints??[]){
      socket(name)
      assert(!joints.has(id),'Duplicate joint '+id)
      joints.set(id,name)
    }
    for(const part of s.parts){
      mesh(part.model,'part')
      socket(part.socket)
      if(part.joint)assert.equal(joints.get(part.joint),part.socket,'Unknown or misplaced joint '+part.joint)
    }
    return
  }
  if(kind==='motion'){
    assert(models[entry]?.animations>0,'Missing motion clips')
    return
  }
  if(['overlay','material','soil','bark','leaves'].includes(kind))return
  const body=mesh(entry,'entry')
  if(kind==='being'){
    assert(body.skins>0,'Expected a skinned being')
    assert(Object.keys(s.motions??{}).length<=body.animations,'Missing declared motions')
  }else if(kind==='building'){
    for(const door of s.doors)mesh(door.model,'door')
    for(const role of ['level','elevated','unmarked'])if(s[role]!=null)mesh(s[role],role)
    for(const [name,street] of Object.entries(s.street??{})){
      const model=mesh(name,'street')
      if(street.model)assert.equal(street.model,name,'Street entry mismatch')
      if(street.triangles!==undefined)assert.equal(street.triangles,model.triangles,'Stale street cost')
    }
  }else if(kind==='family'&&!Array.isArray(s.members)){
    for(const member of Object.values(s.members)){
      const model=mesh(member.model,'member')
      const levels=new Set([member.model])
      for(const path of member.lods??[]){
        assert(!levels.has(path),'Repeated LOD '+path)
        mesh(path,'LOD')
        levels.add(path)
      }
      if(member.triangles!==undefined)assert.equal(member.triangles,model.triangles,'Stale member cost')
      const {pivot,bearings_m=[],bounds_m,size_m,centre_m}=member
      for(const point of bearings_m){
        const axis=pivot==='ground'?1:pivot==='wall'?2:-1
        assert(Math.abs(point[axis])<.0001,'Mounting witness off the support plane in '+member.model)
      }
      if(bounds_m){
        const [low,high]=bounds_m
        for(let i=0;i<3;i++){
          assert(high[i]>=low[i],'Reversed member bounds in '+member.model)
          if(size_m)assert(Math.abs(high[i]-low[i]-size_m[i])<.0001,'Stale member size in '+member.model)
        }
        for(const point of centre_m?[centre_m,...bearings_m]:bearings_m){
          assert(point.every((n,i)=>n>=low[i]-.0001&&n<=high[i]+.0001),'Point outside member bounds in '+member.model)
        }
      }
    }
  }
}

// The common authoring interchange uses six square panels. The existing
// Grove sheet format includes measurements and gutters and verifies its
// six cameras during rendering instead.
export async function checkPreview(dir){
  const image=sharp(local(dir,'preview.png'),{limitInputPixels:6*1536**2})
  const {width,height,format}=await image.metadata()
  const size=width/3
  assert(format==='png'&&Number.isInteger(size)&&size>=128&&height===2*size,'Use six square PNG panels in three columns')
  const seen=new Set()
  for(let i=0;i<6;i++){
    const panel=await image.clone().extract({left:i%3*size,top:Math.floor(i/3)*size,width:size,height:size})
      .flatten({background:'#ffffff'}).resize(64,64).greyscale().raw().toBuffer()
    assert(Math.max(...panel)-Math.min(...panel)>6,'Empty preview panel '+(i+1))
    seen.add(sha(panel))
  }
  assert.equal(seen.size,6,'Duplicate preview panels')
}

// Keep the original Grove generator fingerprint. These extra fields describe
// the checked product and must never invalidate geometry-only cache keys.
export async function groveEnvelope(pack,m){
  const {id,kind,files}=m
  const entry=files[id+'.gltf']?id+'.gltf':Object.values(m.textures)[0]
  const semantics=kind==='prop'?{size:m.lods[0].size,distances:m.lods.map(l=>l.distance)}:
    kind==='family'?{members:Object.keys(m.registry)}:
    kind==='species'?{layer:m.layer,archetype:m.archetype}:{channels:Object.keys(m.textures)}
  return {...m,schema:2,version:'1.0.0',entry,semantics,budgets:await inspectPayload(pack,files)}
}
