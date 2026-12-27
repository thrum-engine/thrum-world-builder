// A compact, local colour and composition record. A quantised mood board is
// useful for comparing revisions. It says nothing about species or true depth.
import {join,resolve,relative} from 'node:path'
import {existsSync} from 'node:fs'
import sharp from 'sharp'
import assert from 'node:assert/strict'
import {record,inside,local} from './project.mjs'
import {json,fileHash,stamp} from './files.mjs'
const linear=v=>v<.04045?v/12.92:((v+.055)/1.055)**2.4
const hex=arr=>'#'+arr.map(a=>Math.round(a).toString(16).padStart(2,'0')).join('')
const square=v=>v*v
function convert([r,g,b]){
  const R=linear(r/255),G=linear(g/255),B=linear(b/255)
  const l=Math.cbrt(.4122214708*R+.5363325363*G+.0514459929*B)
  const m=Math.cbrt(.2119034982*R+.6806995451*G+.1073969566*B)
  const s=Math.cbrt(.0883024619*R+.2817188376*G+.6299787005*B)
  return [.2104542553*l+.793617785*m-.0040720468*s,1.9779984951*l-2.428592205*m+.4505937099*s,.0259040371*l+.7827717662*m-.808675766*s]
}
const d=(a,b)=>square(a[0]-b[0])+square(a[1]-b[1])+square(a[2]-b[2])
const round=x=>Math.round(10000*x)/10000
function palette(pixels){
  const k=7
  const sorted=[...pixels].sort((a,b)=>a.lab[0]-b.lab[0])
  const centres=Array.from({length:k},(_,i)=>sorted[Math.floor((i+.5)*pixels.length/k)].lab)
  let groups
  for(let pass=0;pass<14;pass++){
    groups=centres.map(()=>({n:0,rgb:[0,0,0],lab:[0,0,0]}))
    for(const {rgb,lab} of pixels){
      let min=Infinity,idx
      for(let i=0;i<k;i++){const e=d(centres[i],lab);if(e<min){idx=i;min=e}}
      const group=groups[idx];group.n++
      for(let j=0;j<3;j++){group.rgb[j]+=rgb[j];group.lab[j]+=lab[j]}
    }
    for(const [i,row] of groups.entries())if(row.n)centres[i]=row.lab.map(x=>x/row.n)
  }
  const colours=groups.filter(g=>g.n).map(g=>({srgb:hex(g.rgb.map(v=>v/g.n)),share:round(g.n/pixels.length)})).sort((a,b)=>b.share-a.share)
  return {colours,lightness:[.05,.5,.95].map(f=>round(sorted[Math.floor(f*pixels.length)].lab[0]))}
}
export async function reference(root,file,intent=''){
  file=resolve(file)
  const hash=fileHash(file),key=stamp([1,hash,intent]),name='world/references/'+key+'.json'
  const path=local(root,name)
  if(existsSync(path)){
    const row=json(path)
    assert.equal(row.sha256,hash)
    return {path,reused:true,...row}
  }
  const image=sharp(file,{limitInputPixels:100_000_000})
  const meta=await image.metadata()
  const {data,info}=await image.rotate().resize(180,180,{fit:'inside',withoutEnlargement:true}).toColourspace('srgb').ensureAlpha().raw().toBuffer({resolveWithObject:true})
  const points=[],zones=Array.from({length:9},()=>({n:0,rgb:[0,0,0]}))
  for(let y=0;y<info.height;y++)for(let x=0;x<info.width;x++){
    const i=4*(y*info.width+x)
    if(data[i+3]<128)continue
    const rgb=[data[i],data[i+1],data[i+2]]
    points.push({rgb,lab:convert(rgb)})
    const zone=zones[3*Math.floor(y*3/info.height)+Math.floor(x*3/info.width)]
    zone.n++
    for(let c=0;c<3;c++)zone.rgb[c]+=rgb[c]
  }
  assert(points.length,'Reference has no visible pixels')
  const result={schema:1,sha256:hash,source:inside(root,file)?relative(root,file):undefined,intent,
    image:[meta.width,meta.height],...palette(points),thirds:zones.map(q=>q.n?hex(q.rgb.map(v=>v/q.n)):null)}
  return {...record(root,name,result),...result}
}
