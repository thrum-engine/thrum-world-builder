// Read back the UVs, constant draw tints, and encoded colour in the
// projection. This estimates a material change across a geometric seam,
// independent of lighting, mip selection or the renderer's compression.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import sharp from 'sharp'
import {json} from '../files.mjs'
import {arrays} from './root-clearance.mjs'
import {retainedScene} from '../lens.mjs'

const linear=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4
const display=x=>255*(x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055)
async function tile(dir,id){
  const file=join(dir,id+(existsSync(join(dir,id+'.png'))?'.png':'.jpg'))
  const {data,info:{width:w,height:h}}=await sharp(file).removeAlpha().raw().toBuffer({resolveWithObject:true})
  const at=(x,y,k)=>linear(data[3*((y+h)%h*w+(x+w)%w)+k]/255)
  return ([u,v],tint,c)=>{
    const x=(u%1)*w-.5,y=(v%1)*h-.5,i=Math.floor(x),j=Math.floor(y),p=x-i,q=y-j
    const a=at(i,j,c)*(1-p)+at(i+1,j,c)*p,b=at(i,j+1,c)*(1-p)+at(i+1,j+1,c)*p
    return display(((1-q)*a+q*b)*tint[c])
  }
}

export async function inspectJoin(dir,run){
  const id=json(join(dir,'projection.json')).source.id
  const retained=run&&retainedScene(resolve(dir,'../..'),run,json(join(run,'receipt.json')),id)
  if(run)assert.equal(resolve(dir),resolve(retained.exhibit))
  const {draws}=retained?.scene??json(join(dir,'probe.json')),source=retained?.source??join(dir,'source')
  const stem=await tile(source,'stipe'),gills=await tile(source,'lamella')
  const errors=[],families=new Set(),tiers=[0,0,0],palette=new Map()
  let parts=0,roughness=0,shift=0
  for(const d of draws){
    const type=/^mesh-parasol-(\d+)-(\d+)-stipe$/.exec(d.mesh)
    if(!type)continue
    const g=draws.find(q=>q.mesh===d.mesh.replace('stipe','lamella')&&q.bank[0]===d.bank[0])
    assert(g)
    families.add(type[1])
    parts++
    const map=new Map()
    const before=errors.length
    for(const obj of [d,g]){
      const [p,,uv,normal]=arrays(join(source,obj.mesh+'.glb'),true,true)
      const key=type[1]+'-'+obj.color
      if(!palette.has(key))palette.set(key,obj.tint)
      const old=palette.get(key)
      shift=Math.max(shift,...obj.tint.map((n,k)=>Math.abs(n-old[k])))
      for(let i=0;i<p.length/3;i++){
        const point=p.subarray(i*3,i*3+3).join('/')
        const coord=uv.subarray(2*i,2*i+2),n=normal.subarray(i*3,i*3+3)
        if(obj===d)map.set(point,{uv:coord,n})
        else if(map.has(point)){
          const base=map.get(point)
          assert.deepEqual(n,base.n,'Unexpected normal split')
          assert(Math.abs(base.uv[1]-.56)<1e-5&&Math.abs(coord[1]-.92)<1e-5,'Unexpected material join')
          assert(Math.abs(base.uv[0]-coord[0]-Math.round(base.uv[0]-coord[0]))<1e-5)
          const changes=[0,1,2].map(c=>Math.abs(stem(base.uv,d.tint,c)-gills(coord,g.tint,c)))
          errors.push(Math.max(...changes))
          tiers[+type[2]]++
        }
      }
    }
    assert(errors.length>before)
    roughness=Math.max(roughness,Math.abs(d.rough-g.rough))
  }
  assert(parts>0&&errors.every(Number.isFinite))
  errors.sort((a,b)=>a-b)
  return {variants:families.size,parts,tiers,joined:errors.length,maxTintShift:shift,roughness,
    median:errors[errors.length>>1],p95:errors[Math.floor(.95*errors.length)],worst:errors.at(-1),over8:errors.filter(x=>x>8).length}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const result=await inspectJoin(process.argv[2],process.argv[3])
  console.log(JSON.stringify(result))
  if(result.p95>4||result.roughness>.005||result.maxTintShift>.005)process.exitCode=1
}
