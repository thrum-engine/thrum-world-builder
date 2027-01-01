// Rooted shoots use Grove's actual limb collars, on the triangles of
// each tier. No sockets or bevels survive as separate draw calls.
import {BufferAttribute,BufferGeometry} from 'three'
import {Model} from '../../mesh.mjs'
import {growStem,junctionStats} from '../../shoot-junction.mjs'
import {Document} from '../../gltf.mjs'
import {leafMesh,formAxes} from './blade.mjs'

const sides=[[14,9,6,5,3],[9,6,5,4,3],[6,5,4,3,3]]

export function makeModel(name,plan,sections,fit,tier){
  const model=new Model(name)
  const {stems,leaves}=plan
  const sockets=[],joins=junctionStats()
  const leafy=fit.options.form==='rosette'
  const woody=model.part(leafy?'stem':'bark')
  const blade=model.part('blade'),stem=model.part('stem')
  for(const s of stems){
    const {order,motion}=s
    const retain=(_,i)=>order<4||tier===0||!(i%(tier===1?2:4))||i===s.path.length-1
    const path=s.path.filter(retain),radii=s.radii.filter(retain)
    const n=sides[tier][order]
    const index=s.path.map((_,i)=>i).filter(retain)
    const wind=tier&&order===4?(_,p,k)=>motion(index[k]/(s.path.length-1),p):motion
    const opt={contour:true,tile:order?.28:.65,taperUV:true,wind,cap:order?true:'both'}
    if(!order){
      if(!tier&&!leafy)opt.flare={rings:2,factor:3}
      opt.pith=true
      opt.flute=(t,_,angle)=>{
        const a=angle+t*.91
        const lobe=.5+.5*Math.cos(a*5+.59*Math.sin(2*a))
        const root=lobe**3*(.82+.24*Math.cos(3*a))
        return 1+.038*Math.cos(a*4)+Math.exp(-t*13)*root
      }
      opt.color=t=>leafy?[.31,.36,.13]:[.91-.33*Math.exp(-t*11),.89-.17*Math.exp(-t*12),.86-.35*Math.exp(-t*14)]
    }else{
      opt.color=(_,p)=>order>1?[.82,.86,.65]:[.97,.91,.85]
    }
    const parent=sockets[s.parent]
    sockets[s.id]=growStem(woody,path,radii,n,opt,{parent,report:joins,detail:tier===0,support:order<4})
  }
  let count=0,target=null,best=-Infinity
  for(const leaf of leaves){
    if(leaf.order===4&&!leaf.terminal&&tier&&leaf.ordinal%(tier===1?2:4))continue
    leafMesh(blade,stem,sections,leaf,fit.observations.blade,tier)
    // Keep an outward-facing blade above the crown for a repeatable
    // inspection in the source UV frame under opposed grazing lights.
    const score=leaf.origin.y+.36*leaf.face.y-.13*Math.abs(leaf.turn)+.18*leaf.size
    if(leaf.age===0&&score>best){best=score;target=formAxes(leaf)}
    count++
  }
  target??=formAxes(leaves[0])
  const width=sections[0].cols.length
  const root=sections.findIndex(s=>Math.abs(s.t)<1e-6)
  if(root<0)throw Error('Missing blade attachment')
  model.tags={organ:'plant',form:fit.options.form,tier,leaves:count,
    pivot_vertex:root*width+Math.floor(width/2)}
  return {model,count,joins,target}
}

function finish(part){
  const {material,attributes:a,indices}=part
  if(material==='blade'){
    const geo=new BufferGeometry()
    geo.setIndex(new BufferAttribute(indices,1))
    geo.setAttribute('position',new BufferAttribute(a.POSITION,3))
    geo.setAttribute('normal',new BufferAttribute(a.NORMAL,3))
    geo.setAttribute('uv',new BufferAttribute(a.TEXCOORD_0,2))
    geo.computeTangents()
    const tangent=geo.attributes.tangent.array
    for(let i=0;i<tangent.length;i+=4)
      if(Math.hypot(tangent[i],tangent[i+1],tangent[i+2])<.95)throw Error('Degenerate leaf tangent')
    a.TANGENT=tangent
  }
  if(material==='stem')delete a.TEXCOORD_0
  return part
}

export function exportPlant(plant,textures,file){
  const doc=new Document({processPart:finish})
  const baseColorTexture=doc.texture('blade.png')
  const normalTexture=doc.texture('blade-normal.jpg')
  const orm=doc.texture('blade-orm.jpg')
  doc.materials.set('blade',doc.g.materials.push({
    name:'blade',alphaMode:'MASK',doubleSided:true,alphaCutoff:.49,
    pbrMetallicRoughness:{baseColorTexture,metallicFactor:0,roughnessFactor:1,metallicRoughnessTexture:orm},
    normalTexture,occlusionTexture:{...orm,strength:.55}
  })-1)
  doc.materials.set('stem',doc.g.materials.push({
    name:'petiole',pbrMetallicRoughness:{metallicFactor:0,roughnessFactor:.63}
  })-1)
  const info=doc.add(plant.model)
  doc.place(plant.model.name)
  const binary=doc.binary(name=>textures[name])
  return {binary,info:{...info,file,bytes:binary.length,joins:plant.joins,leaves:plant.count}}
}
