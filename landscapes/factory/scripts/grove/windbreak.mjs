// Convert the radial stump GLB once. GLBs produced here have no codec
// dependency at runtime. Reject unexpected data layouts rather than guessing.
import {MeshoptDecoder} from 'meshoptimizer'
import {join} from 'node:path'
import sharp from 'sharp'
import {readUnion} from './fuse.mjs'
import {boxBake} from './box-bake.mjs'
import {tierChoice} from './tier-choice.mjs'
import {sources} from './files.mjs'
import {reducedShell,refitNormals} from './reduce.mjs'
import assert from 'node:assert/strict'
import {readStump} from './materials.mjs'
import {Model} from './mesh.mjs'
import {point,scale,white,ramp} from './math.mjs'

export async function windbreak(){
  await MeshoptDecoder.ready
  const {data,doc}=readStump()
  assert.equal(doc.nodes.length,1)
  assert(!['translation','rotation','scale','matrix'].some(k=>k in doc.nodes[0]))
  const primitive=doc.meshes[0].primitives[0]
  function decode(id){
    const a=doc.accessors[id],v=doc.bufferViews[a.bufferView],e=v.extensions.EXT_meshopt_compression
    assert(!a.byteOffset&&e.buffer===0&&e.count===a.count&&e.count*e.byteStride===v.byteLength)
    const raw=new Uint8Array(v.byteLength)
    MeshoptDecoder.decodeGltfBuffer(raw,e.count,e.byteStride,data.subarray(e.byteOffset,e.byteOffset+e.byteLength),e.mode,e.filter)
    if(a.componentType===5126)return new Float32Array(raw.buffer)
    if(a.componentType===5123)return Uint32Array.from(new Uint16Array(raw.buffer))
    if(a.componentType===5120&&e.byteStride===4)return new Int8Array(raw.buffer)
    throw Error('Unrecognised stump buffer')
  }
  const pos=decode(primitive.attributes.POSITION),normal=decode(primitive.attributes.NORMAL)
  const uv=decode(primitive.attributes.TEXCOORD_0),src=decode(primitive.indices)
  assert.equal(normal.length*3,pos.length*4)
  assert.equal(uv.length*3,pos.length*2)
  assert(pos.every(Number.isFinite)&&uv.every(Number.isFinite))
  const output=[]
  for(const {points,corners,repaired,target:budget} of reducedShell(pos,uv,src,[12500,4200,1940])){
    const level=output.length,mesh=new Model('stump-0-'+level)
    const m=mesh.part('windbreak')
    for(const v of points){
      const p=v.p.clone().multiplyScalar(1.62)
      const n=point().fromArray(normal,4*v.source).normalize()
      if(n.lengthSq()<.9)n.set(0,1,0)
      const tint=scale(white,.52+.48*ramp(.04,.44,p.y))
      p.y-=.13
      m.vertex(p,n,v.uv[0],v.uv[1],tint)
    }
    m.i=Array.from(corners)
    const shading=refitNormals(m)
    mesh.tags={shading,source:'windbreak',originalTriangles:src.length/3,level,budget,uvRepairs:repaired,shells:1,inspect:[
      {name:'torn-wood',point:[0,.81,.05],pitch:43,yaw:129,width:.91,requires:['windbreak']},
      {name:'rind',point:[0,.44,0],pitch:6,yaw:52,width:.61,requires:['windbreak']},
      {name:'root-collar',point:[0,.134,0],pitch:21,yaw:-97,width:1.3,requires:['windbreak']},
      {name:'underside',point:[0,.033,0],pitch:-63,yaw:81,width:1.7,requires:['windbreak']}
    ]}
    output.push(mesh)
  }
  return output
}

// Preserve the torn lip at walking distance. The source has dozens of
// tunnels through the root flare, so collapsing edges alone eventually
// destroys its shape. Compare the lower-genus sculpt at the actual cut.
export async function distantStump(dir,models){
  const [master,medium,backup]=models
  const [sculpt]=readUnion(master,join(sources,'stump-0-union.json'))
  const {data,info:{width,height}}=await sharp(join(dir,'windbreak.jpg')).removeAlpha().raw().toBuffer({resolveWithObject:true})
  const shell=sculpt.parts()[0]
  for(let i=0;i<shell.count;i++){
    const tint=Math.round(255*(.52+.48*ramp(.04,.44,shell.p[3*i+1]+.13)))
    shell.c.fill(tint,i*4,i*4+3)
  }
  const bake=boxBake(master.parts()[0],shell,{data,width,height},'snag')
  const model=new Model(backup.name)
  model.surfaces.snag=bake.surface
  model.tags={source:'windbreak',originalTriangles:master.tags.originalTriangles,level:2,shells:1,
    sculpt:sculpt.tags.sculpt,charts:6,budget:bake.surface.i.length/3}
  const choice=await tierChoice(dir,medium,model,
    {heightPx:47,minMean:.952,minView:.931,minArea:.94,maxArea:1.04,minSaving:.74})
  if(choice.chosen){
    const {width,height}=bake
    await sharp(bake.data,{raw:{width,height,channels:3}}).jpeg({quality:94,chromaSubsampling:'4:4:4'}).toFile(join(dir,'snag.jpg'))
    models[2]=model
  }
  return choice
}
