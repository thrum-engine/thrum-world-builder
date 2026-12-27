// The Thrum cooked mesh path supplies one colour per placement. Group
// faces by paint family to preserve metric UVs. Keep each block's original
// geometry and collision in the portable master and projection manifest.
import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {fileHash} from './files.mjs'
import {assemblyFor,finishes} from './structures.mjs'
import {inspect} from './catalog.mjs'
import {Document} from './gltf.mjs'
import {asModel} from './read.mjs'
function bucket(id,r,g,b){
  if(id==='basalt')return g>1.3*r&&g>b*1.6?'lichen':'stone'
  if(id==='chute')return r>81?'spray':'fall'
  if(['alloy','pearl','shell'].includes(id)){
    if(r>2.2*g)return 'oxide'
    if(r>135)return 'ivory'
    return r<19?'carbon':r<55?'iron':'chalk'
  }
  return 'base'
}
export function facets(models){
  const blocks=new Map()
  for(const m of models){
    for(const src of m.parts()){
      const id=src.material,pass=m.tags.detail?'trim':'solid'
      const use=new Map()
      for(let i=0;i<src.i.length;i+=3){
        const s=src.i[i]*4
        const hue=bucket(id,src.c[s],src.c[s+1],src.c[s+2])
        const key='civil-'+pass+'-'+id+'-'+hue
        if(!blocks.has(key))blocks.set(key,{mesh:key,id,cutoff:m.tags.cutoff,
          total:[0,0,0],p:[],n:[],uv:[],i:[]})
        if(!use.has(key))use.set(key,new Map())
        const poly=blocks.get(key),map=use.get(key)
        for(let j=0;j<3;j++){
          const v=src.i[i+j]
          if(!map.has(v)){
            map.set(v,poly.p.length/3)
            for(let k=0;k<3;k++){
              poly.p.push(src.p[3*v+k])
              poly.n.push(src.n[3*v+k])
              poly.total[k]+=src.c[4*v+k]
            }
            poly.uv.push(src.uv[v*2],src.uv[v*2+1])
          }
          poly.i.push(map.get(v))
        }
      }
    }
  }
  return Array.from(blocks.values())
}
export async function publishStructures(source,dir,check){
  const assembly=assemblyFor(source)
  if(!assembly)return
  const path=join(dir,'source'),draws=[]
  const texture='civil-white.png',color=check(texture)
  // Unique dimensions avoid a content alias with the terrain reference.
  await sharp({create:{width:12,height:8,channels:3,background:'#ffffff'}}).png().toFile(join(path,texture))
  let triangles=0
  for(const {mesh,id,cutoff,p,n,uv,total,i} of facets(assembly.models)){
    const tex=finishes[id],file=mesh+'.glb',key=check(file)
    const tint=total.map(channel=>channel/(255*p.length/3)).concat([1])
    const part={material:'blade',attributes:{POSITION:Float32Array.from(p),NORMAL:Float32Array.from(n),
      TEXCOORD_0:Float32Array.from(uv)},indices:Uint32Array.from(i)}
    const doc=new Document({wind:false})
    const meta=doc.add(asModel({name:key,parts:[part]}))
    doc.place(key)
    doc.glb(join(path,file))
    await inspect(join(path,file))
    const material=Object.keys(finishes).indexOf(id)+1
    draws.push({mesh:key,color,tint,rough:tex.rough,metal:tex.metal??0,finish:id,material,cutoff,
      triangles:meta.triangles})
    triangles+=meta.triangles
  }
  const master=assembly.models.flatMap(q=>q.parts()).reduce((v,p)=>v+p.i.length/3,0)
  assert.equal(triangles,master,'Lost faces in the Thrum structure projection')
  const file=join(dir,'construction.json')
  writeFileSync(file,JSON.stringify(assembly.data))
  return {draws,triangles,design:fileHash(file),file:'construction.json',lots:assembly.data.plots.length,
    swatch:{key:color,file:texture,width:12,height:8,mask:false,linear:false}}
}
