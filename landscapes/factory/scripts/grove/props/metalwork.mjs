// Cast bronze, weathered iron and the raised trail badge.
import {join} from 'node:path'
import {ExtrudeGeometry,Quaternion,Shape,Vector3} from 'three'
import sharp from 'sharp'
import {TAU as tau} from '../math.mjs'

// A continuous hammered finish beneath the patina. Fine pitting
// scatters the highlights and the oxide is less metallic in the pits.
export async function copper(dir){
  const side=128,size=side*side
  const colour=Buffer.alloc(3*size),orm=Buffer.alloc(3*size),normal=Buffer.alloc(3*size)
  const relief=new Float32Array(size)
  let state=7509
  const noise=()=>((state=Math.imul(state,1664525)+1013904223>>>0)/4294967296)
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const u=tau*(x+.5)/side,v=tau*(y+.5)/side
    const ribbon=Math.sin(4*u+Math.sin(5*v+2*u)+.7*Math.cos(8*v-7*u))
    const fleck=Math.sin(13*u+8*v+Math.cos(11*u-2*v))*Math.cos(4*u+7*v)
    const pit=Math.min(1,Math.max(0,.41*ribbon+.33*fleck+.79*noise()-.243))
    const value=1-.12*noise(),i=x+y*side
    relief[i]=.11*fleck-.26*pit+.09*noise()
    colour[3*i]=Math.round((245-99*pit)*value)
    colour[3*i+1]=Math.round((241-57*pit)*value)
    colour[3*i+2]=Math.round((227-48*pit)*value)
    orm[3*i]=Math.round(255-19*pit)
    orm[3*i+1]=Math.round(161+71*pit)
    orm[3*i+2]=Math.round(240-141*pit)
  }
  const at=(x,y)=>relief[(x+side)%side+(y+side)%side*side]
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){
    const v=new Vector3(at(x-1,y)-at(x+1,y),at(x,y-1)-at(x,y+1),1).normalize()
    v.toArray().forEach((a,k)=>{normal[3*(x+y*side)+k]=Math.round(127.5*(1+a))})
  }
  for(const [name,data] of Object.entries({copper:colour,'copper.orm':orm,'copper.normal':normal}))
    await sharp(data,{raw:{width:side,height:side,channels:3}}).png().toFile(join(dir,name+'.png'))
}

export function hammered(doc,metals){
  for(const id of metals){
    const m=doc.g.materials[doc.materials.get(id)]
    const pbr=m.pbrMetallicRoughness
    pbr.baseColorTexture=doc.texture('copper.png')
    pbr.metallicRoughnessTexture=doc.texture('copper.orm.png')
    pbr.roughnessFactor=id==='brass'?.76:.98
    m.occlusionTexture={...pbr.metallicRoughnessTexture,strength:.74}
    m.normalTexture={...doc.texture('copper.normal.png'),scale:.55}
  }
}

export function arrow(add,s,y,z,bevel,scale=1){
  const mark=new Shape()
  mark.moveTo(-.096,-.034)
  for(const [x,y] of [[0,.076],[.096,-.034],[.08,-.049],[.011,.029],[.011,-.072],
    [-.011,-.072],[-.011,.029],[-.08,-.049]])mark.lineTo(x,y)
  mark.closePath()
  const pin=new ExtrudeGeometry(mark,{depth:.012,bevelEnabled:bevel,bevelSegments:1,
    bevelThickness:.002,bevelSize:.0015})
  if(scale!==1)pin.scale(scale,scale,scale)
  add('brass',pin,[0,y,s*z],s<0?new Quaternion(0,1,0,0):null,1)
}
