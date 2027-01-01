// Reload the exported GLBs with Grove's regular prop decoder. Reassemble
// dynamic parts using only the transforms the game will receive.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {Box3,Quaternion,Vector3} from 'three'
import sharp from 'sharp'
import {decodeProp} from '../prop.mjs'
import {topology} from '../topology.mjs'
import {contactGraph} from '../crossings.mjs'
import {studioPart} from '../prop-studio.mjs'
import {renderView} from '../macro-inspect.mjs'

const vec=p=>new Vector3(...p)
const localToRoot=(model,{rotation},at)=>{
  const q=new Quaternion(...rotation),pivot=vec(model.pivot),v=new Vector3()
  return model.geometry.map(part=>{
    const {POSITION,NORMAL}=part.attributes
    const p=POSITION.slice(),n=NORMAL.slice()
    for(let i=0;i<p.length;i+=3){
      v.fromArray(p,i).add(pivot).applyQuaternion(q).add(at).toArray(p,i)
      v.fromArray(n,i).applyQuaternion(q).toArray(n,i)
    }
    return {...part,material:String(part.slot),attributes:{...part.attributes,POSITION:p,NORMAL:n}}
  })
}

export async function inspectMachine(dir,{id,semantics,views},panelSize=384){
  const {body,parts:attachments,sockets}=semantics
  const bounds=new Box3(),textures={},models=new Map(),parts=[],stats={}
  const base={model:body,rotation:[0,0,0,1]}
  for(const item of [base,...attachments]){
    const {model:file,socket}=item
    if(!models.has(file)){
      const bytes=readFileSync(join(dir,file))
      const model=await decodeProp(bytes)
      assert.equal(model.warnings,0,file+' glTF warnings')
      models.set(file,model)
      for(const [name,map] of model.maps)if(!textures[name]){
        const data=await sharp(map.data).toColourspace('srgb').ensureAlpha().raw().toBuffer()
        textures[name]={w:map.width,h:map.height,data}
      }
      if(file===body){
        const doc=JSON.parse(bytes.toString('utf8',20,20+bytes.readUInt32LE(12)))
        for(const [id,p] of Object.entries(sockets))assert.deepEqual(doc.nodes.find(n=>n.name===id)?.translation,p,id)
      }
    }
    const model=models.get(file)
    const geometry=localToRoot(model,item,socket?vec(sockets[socket]):vec([0,0,0]))
    if(!stats[file]){
      const mesh=topology({name:file,parts:geometry,tags:{closed:true}})
      assert(!mesh.shading.opposing,file+' opposing normals')
      const contact=contactGraph(geometry)
      assert.equal(contact.assemblies,1,file+' has unsupported pieces '+JSON.stringify(contact.separated))
      stats[file]={triangles:mesh.triangles,vertices:mesh.points,uvZero:mesh.uvZero,components:mesh.components,
        boundary:mesh.boundary,nonManifold:mesh.nonManifold,assemblies:contact.assemblies}
    }
    for(const part of geometry){
      bounds.union(new Box3().setFromArray(part.attributes.POSITION))
      parts.push(studioPart(part,model,textures))
    }
  }
  const layers=[],coverage=[]
  const size=panelSize*2
  assert.equal(views.length,6)
  for(const [i,[eye,point,width]] of views.entries()){
    const stats={}
    const fov=360/Math.PI*Math.atan(.5*width/vec(eye).distanceTo(vec(point)))
    const data=renderView({parts:()=>parts},textures,eye,point,fov,size,size,{stats,bg:[225,230,222]})
    assert(stats.pixels>size*size*.02,id+' empty view '+i)
    if(i<3)assert.equal(stats.edge,0,id+' clipped at view '+i)
    const input=await sharp(data,{raw:{width:size,height:size,channels:3}})
      .resize(panelSize,panelSize).png().toBuffer()
    layers.push({input,top:Math.floor(i/3)*panelSize,left:i%3*panelSize})
    coverage.push(stats.pixels/(size*size))
  }
  await sharp({create:{width:3*panelSize,height:2*panelSize,channels:3,background:'#eee'}})
    .composite(layers).png({compressionLevel:9}).toFile(join(dir,'preview.png'))
  return {models:stats,assembled:[bounds.min.toArray(),bounds.max.toArray()],coverage}
}
