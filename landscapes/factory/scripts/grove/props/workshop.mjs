// Shared construction methods for weathered, fitted trail fixtures.
// The caller owns the material files, the model and its review cameras.
import {join} from 'node:path'
import {existsSync} from 'node:fs'
import {BoxGeometry,Vector3,Quaternion,CylinderGeometry} from 'three'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'
import {Document} from '../gltf.mjs'
import {asModel} from '../read.mjs'
import {basis} from '../basis.mjs'
import {attachPoints} from '../prop-light.mjs'

export function workshop(root,use,seed=6,repeat={}){
  const doc=new Document({wind:false,processPart:part=>{
    if(!doc.g.materials[doc.materials.get(part.material)].normalTexture)return part
    part.attributes.TANGENT=new Float32Array(part.attributes.POSITION.length/3*4)
    return basis(part)
  }})
  const bins=new Map()
  function paint(id,texture,tint,rough=.86,metal=0){
    if(use&&!use.includes(id))return
    const pbr={baseColorFactor:[...tint,1],roughnessFactor:rough,metallicFactor:metal}
    if(texture)pbr.baseColorTexture=doc.texture(texture+'.png')
    const m={name:id,pbrMetallicRoughness:pbr}
    // Keep the enamel and the metal roof's authored finish. The sawn
    // boards and split stone share physical surface maps with the game.
    if(texture&&!metal&&id!=='oxide'&&existsSync(join(root,texture+'.orm.png'))){
      pbr.metallicRoughnessTexture=doc.texture(texture+'.orm.png')
      pbr.roughnessFactor=1
      m.occlusionTexture={...pbr.metallicRoughnessTexture,strength:.72}
    }
    if(texture==='drift')m.normalTexture={...doc.texture('drift.normal.png'),scale:.36}
    if(texture==='gneiss'&&use?.includes('grout'))m.normalTexture={...doc.texture('gneiss.normal.png'),scale:.65}
    doc.materials.set(id,doc.g.materials.push(m)-1)
    bins.set(id,{p:[],n:[],uv:[],i:[]})
    return m
  }
  paint('timber','drift',[.58,.36,.19]);paint('heart','drift',[.47,.29,.145]);paint('pale','drift',[.64,.45,.28])
  paint('structural','drift',[.31,.17,.095]);paint('eaves','drift',[.18,.108,.073])
  paint('masonry','gneiss',[.59,.66,.68]);paint('coping','gneiss',[.87,.88,.85])
  paint('roof','gneiss',[.068,.165,.174],.58,.38);paint('seam','gneiss',[.14,.28,.27],.5,.48)
  paint('oxide','drift',[.72,.123,.064],.65);paint('iron',null,[.044,.041,.039],.5,.47);paint('brass',null,[.78,.44,.155],.43,.57)
  const r=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
  function add(id,g,[x,y,z],rotation,axis){
    const a=bins.get(id),b=a.p.length/3,dx=r(),dy=r(),rate=repeat[id]??1
    // Keep a metric grain along the timber, including around the bevels.
    // Projecting every face along the beam collapses UVs at both ends.
    const {position:t,uv}=g.attributes
    g.computeBoundingBox()
    const extent=g.boundingBox.getSize(new Vector3()).toArray()
    const box=g instanceof BoxGeometry
    for(let i=0;i<t.count;i++){
      const u=uv.getX(i)-.5,v=uv.getY(i)-.5
      if(!box){
        // The last radial sample at 2π must meet the first at exactly 0.
        if(Math.abs(t.getX(i))<1e-12)t.setX(i,0)
        a.uv.push(u+.5,v+.5)
        continue
      }
      const face=Math.floor(i*3/t.count)
      const [across,up]=[[2,1],[0,2],[0,1]][face]
      const s=u*extent[across],tall=v*extent[up]
      const along=axis===across
      a.uv.push(dx+(along?tall:s)*.89*rate,dy+(along?-s:tall)*.61*rate)
    }
    if(rotation)g.applyQuaternion(rotation)
    g.translate(x,y,z)
    a.p.push(...t.array);a.n.push(...g.attributes.normal.array)
    for(let i=0;i<(g.index?.count??t.count);i++)a.i.push(b+(g.index?.getX(i)??i))
  }
  function box(id,x,y,z,w,h,d,bevel=.007,angle=0){
    const g=bevel?new RoundedBoxGeometry(w,h,d,1,bevel):new BoxGeometry(w,h,d)
    const rot=angle?new Quaternion().setFromAxisAngle(new Vector3(0,0,1),angle):null
    add(id,g,[x,y,z],rot,w>h&&w>d?0:h>d?1:2)
  }
  const wood=()=>['heart','timber','pale','timber'][Math.floor(r()*4)]
  function nail(x,y,z,sign=1,axis='z',s=.018,id='iron'){
    const mesh=new CylinderGeometry(s*.76,s,.018,6)
    add(id,mesh,[x,y,z],new Quaternion().setFromUnitVectors(new Vector3(0,1,0),new Vector3(axis==='x'?sign:0,0,axis==='z'?sign:0)),1)
  }
  function save(file,name=file,lights){
    // A short pier can skip one of the stone colours. Empty primitives
    // have no tangent basis. Remove unused slots before indexing them.
    for(const [id,b] of bins)if(!b.i.length)bins.delete(id)
    doc.g.materials=doc.g.materials.filter(m=>bins.has(m.name))
    doc.materials=new Map(doc.g.materials.map(({name},i)=>[name,i]))
    const parts=[...bins].map(([material,{p,n,uv,i}])=>({material,indices:Uint32Array.from(i),attributes:{
      POSITION:Float32Array.from(p),NORMAL:Float32Array.from(n),TEXCOORD_0:Float32Array.from(uv)}}))
    const info=doc.add(asModel({name,parts}))
    doc.place(name)
    attachPoints(doc,lights)
    doc.glb(join(root,file+'.glb'),root)
    return info
  }
  return {r,box,nail,wood,save,paint,add,doc}
}
