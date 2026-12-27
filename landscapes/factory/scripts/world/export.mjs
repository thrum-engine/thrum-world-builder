import {build} from './terrain.mjs'
import {mkdirSync,writeFileSync,readFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {resolve,join} from 'node:path'
import {fileURLToPath} from 'node:url'
const sha=data=>createHash('sha256').update(data).digest('hex')
import {inspect} from './inspect.mjs'
export {inspect}
export function generate(file,root) {
  const source=readFileSync(file)
  return publish(JSON.parse(source),root,source)
}
export function publish(recipe,root,source=Buffer.from(JSON.stringify(recipe,null,2)+'\n'),d=build(recipe)) {
  const {nx,nz,h,surface,rows}=d, {step,origin:[x,z]}=recipe.grid
  const checks=inspect(recipe,d)
  const header=Buffer.alloc(28)
  header.writeUInt32LE(1); header.writeInt32LE(nx,4); header.writeInt32LE(nz,8)
  ;[step,x,0,z].forEach((a,i)=>header.writeFloatLE(a,12+4*i))
  const raw=Buffer.alloc(h.length*4), fields=Buffer.alloc(raw.length)
  h.forEach((v,i)=>{raw.writeFloatLE(v,4*i);fields.writeUInt32LE(surface[i],4*i)})
  const products={'ground.bin':Buffer.concat([header,raw]),'surface.bin':Buffer.concat([header,fields]),
    'height.f32':raw,'world.json':source,'sections.json':JSON.stringify(rows)}
  const hashes=Object.fromEntries(Object.entries(products).map(([k,v])=>[k,sha(v)]))
  const revision=sha(JSON.stringify(hashes)).slice(0,12)
  const folder=join(root,revision)
  const report={revision,recipe,nx,nz,hashes,checks}
  mkdirSync(folder,{recursive:true})
  for(const [name,value] of Object.entries({...products,'build.json':JSON.stringify(report,null,2)})){
    const path=join(folder,name)
    if(existsSync(path)){
      if(sha(readFileSync(path))!==sha(value)) throw Error('Changed build product: '+path)
    }else writeFileSync(path,value,{flag:'wx'})
  }
  return {folder,report}
}
if(resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {folder,report}=generate(process.argv[2],process.argv[3])
  console.log(folder,report.checks)
}
