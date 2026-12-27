// One cooked mesh per primitive, one draw per placement. The source GLB
// stays intact in the site product for games which use their own importer.
import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {Document} from './gltf.mjs'
import {asModel} from './read.mjs'
import {inspect} from './catalog.mjs'
import {loadEmbeds} from './embed-plan.mjs'
import {fitAttributes,rigidProp} from './prop-fit.mjs'
import {propMaterial} from './prop.mjs'
import {basis} from './basis.mjs'
import {finish} from './geometry-finish.mjs'

// A .map.png belongs to the model. The cooker reads it by URI without
// also cooking a standalone image with unrelated mip semantics. Keep the
// source external so the browser can still resize a shared map once.
const imageFile=file=>file.replace(/\.png$/,'.map.png')

export async function publishEmbeds(source,dir,check,textures){
  if(!source.scene.embeds)return
  const {models,placements}=await loadEmbeds(source)
  const meshes=new Map(),draws=[],lights=[],path=join(dir,'source')
  let meshCount=0,triangles=0
  for(const model of models.values()){
    for(const [name,{file:source,data,width,height,linear}] of model.maps){
      const file=imageFile(source)
      if(textures[file])continue
      const key=check(file)
      assert.equal(key,name)
      writeFileSync(join(path,file),data)
      textures[file]={key,file,width,height,linear,mask:false}
    }
  }
  async function cook(model,id,ratio){
    const parts=[]
    for(const [i,{attributes,indices,slot}] of model.geometry.entries()){
      const file=id+'-'+i+'.glb',mesh=check(file)
      // Imported bevels can arrive as triangle soup. Match the library's
      // lossless packing after fitting and splitting tangent frames.
      const doc=new Document({wind:false,processPart:part=>finish(basis(part))})
      const paint=model.paints.get(slot),sides=model.sided.has(slot)
      const texture=key=>doc.texture(imageFile(model.maps.get(key).file))
      doc.materials.set('finish',doc.g.materials.push(propMaterial(doc,paint,texture,{sides}))-1)
      const fitted=fitAttributes(attributes,ratio)
      const surface=paint.normal?{...fitted,TANGENT:new Float32Array(fitted.POSITION.length/3*4)}:fitted
      const part={material:'finish',attributes:surface,indices}
      const meta=doc.add(asModel({name:mesh,parts:[part]}))
      doc.place(mesh)
      doc.glb(join(path,file))
      await inspect(join(path,file))
      parts.push({mesh,ownMaterial:true,...paint,triangles:meta.triangles})
      meshCount++
    }
    assert.equal(parts.reduce((sum,p)=>sum+p.triangles,0),model.triangles)
    meshes.set(id,parts)
  }
  for(const p of placements){
    // The full placement already includes the span ratio. A point on a
    // stretched rail must move with its socket, even for cached meshes.
    for(const {position,color,intensity,range} of p.lights??[]){
      const candela=color.map(c=>c*intensity)
      if(candela.some(Boolean))lights.push({position,candela,radius:range})
    }
    const {ratio,key,matrix}=rigidProp(p)
    const scales=matrix.slice(0,3).map(axis=>Math.hypot(...axis))
    assert(Math.min(...scales)>0&&Math.max(...scales)/Math.min(...scales)<1.00001,
      'Thrum requires a uniform scale on '+p.id)
    if(!meshes.has(key))await cook(models.get(p.asset),key,ratio)
    for(const part of meshes.get(key)){
      draws.push({...part,matrix,owner:p.id})
      triangles+=part.triangles
    }
  }
  return {meshCount,placements:placements.length,draws,triangles,...(lights.length?{lights}:{})}
}
