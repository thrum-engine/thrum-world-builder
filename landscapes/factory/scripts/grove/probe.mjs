// Minimal external contract. No vendor images or project-specific code required.
import {join,resolve} from 'node:path'
import {readFileSync,mkdirSync,readdirSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {createHash} from 'node:crypto'
import {spawnSync} from 'node:child_process'
import {validateBytes} from 'gltf-validator'
import {Document} from './gltf.mjs'
import {fern} from './fern.mjs'
import {stone,siltTexture} from './stone.mjs'
import {swordAtlas} from './leaves.mjs'
import {save,fileHash} from './files.mjs'
import assert from 'node:assert/strict'

// Fixed UTF-8 bytes and byte order. A decimal string survives JSON/JS precision.
export const instanceKey=id=>createHash('sha256').update(id,'utf8').digest().readBigUInt64LE(0).toString()
export function checkCook(stdout){
  // The cooker can publish a subset and exit zero. Require a clean scan.
  assert(!/^\s*(failed|refused) /m.test(stdout),stdout.slice(0,1200))
  const result=stdout.match(/unstable (\d+)\), cooked (\d+) reused (\d+)/)
  assert(result&&result[1]==='0',stdout)
  return {cooked:+result[2],reused:+result[3]}
}
export async function makeProbe(out,cooker){
  const dir=join(out,'source')
  mkdirSync(dir,{recursive:true})
  const parts={}
  await swordAtlas(dir);await siltTexture(dir)
  for(const [name,builder] of [['frond-a',l=>fern(0,l)],['frond-b',l=>fern(1,l)],['shingle',l=>stone(1,l,'silt')]]){
    const lod=[]
    for(let i=0;i<3;i++){
      const model=builder(i),doc=new Document({wind:false})
      const stats=doc.add(model);doc.place(model.name)
      const file=name+'-'+i+'.glb',dest=join(dir,file)
      doc.glb(dest)
      const report=await validateBytes(new Uint8Array(readFileSync(dest)),{
        uri:file,externalResourceFunction:async uri=>new Uint8Array(readFileSync(join(dir,uri)))})
      assert.equal(report.issues.numErrors,0,JSON.stringify(report.issues.messages.slice(0,4)))
      const n=stats.triangles
      if(i)assert(lod.at(-1).triangles>n,'Reduction is ineffective')
      lod.push({file,triangles:n,bounds:stats.bounds,bytes:stats.bytes,warnings:report.issues.numWarnings})
    }
    const plant=name!=='shingle'
    parts[name]={lod,base:plant?'sword.cutout.png':'silt.png',...(plant?{mask:'sword-motion.linear.png',cutoff:.5,doubleSided:true}:{})}
  }
  const placements=['frond-a','frond-b','shingle'].map((family,i)=>{
    const id='bank/probe/'+i
    return {family,id,u64:instanceKey(id),x:(i-1)*1.5,y:0,z:0}
  })
  const files=[...Object.values(parts).flatMap(p=>p.lod.map(l=>l.file)),'sword.cutout.png','sword-motion.linear.png','silt.png'].sort()
  assert.deepEqual(readdirSync(dir).sort(),files,'Use an empty or matching source directory')
  const hashes=Object.fromEntries(files.map(f=>[f,fileHash(join(dir,f))]))
  const manifest={schema:1,units:'metres',up:'+Y',parts,placements,hashes}
  save(join(out,'source.json'),manifest)
  if(cooker){
    const runs=[]
    for(let i=0;i<2;i++){
      const run=spawnSync(cooker,['cook',dir,join(out,'store')],{encoding:'utf8'})
      if(run.error)throw run.error
      if(run.status!==0)throw Error(run.stderr+' '+run.stdout)
      const counts=checkCook(run.stdout)
      runs.push(counts)
      if(i)assert.equal(counts.cooked,0,'Cold work repeated on warm cook')
      console.log(run.stdout.trim())
    }
    const read=spawnSync(cooker,['read-publication',join(out,'store')],{encoding:'utf8'})
    if(read.status!==0)throw Error(read.stderr)
    const [generation,head,entries]=read.stdout.trim().split(/\s+/)
    const expected=files.reduce((n,f)=>n+(f.endsWith('.glb')?1:3),0)
    assert.equal(+entries,expected,'Expected one portable mesh per GLB and three products per texture')
    assert.equal(runs[1].reused,expected,'Incomplete re-use')
    save(join(out,'publication.json'),{cookerSha256:fileHash(cooker),runs,generation,head,entries:+entries})
    console.log(read.stdout.slice(0,280))
  }
  return manifest
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const m=await makeProbe(resolve(process.argv[2]),process.argv[3])
  console.log(Object.keys(m.hashes).length,'files',Object.values(m.parts).map(p=>p.lod.map(l=>l.triangles)))
}
