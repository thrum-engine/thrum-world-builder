// Promote an accepted generator output with its recipe. Submitting a job is
// independent, so a failed review or a new build never incurs another charge.
import {join,resolve,basename} from 'node:path'
import {fileURLToPath} from 'node:url'
import {writeFileSync,mkdirSync,renameSync,existsSync,readFileSync} from 'node:fs'
import sharp from 'sharp'
import assert from 'node:assert/strict'
import {fileHash,json,save} from './files.mjs'
export async function retain(dir,id,job){
  assert(/^[a-z][a-z0-9-]{0,62}$/.test(id))
  const request=join(job,'request.json'),image=join(job,'image.png')
  assert.equal(fileHash(request),basename(resolve(job)),'Different job payload')
  const input=json(request),receipt=json(join(job,'receipt.json'))
  const sha256=fileHash(image)
  assert.equal(sha256,receipt.sha256,'Image cache mismatch')
  const {width:w,height:h,channels:c,format,hasAlpha}=await sharp(image).metadata()
  assert(format==='png'&&w>0&&h>0&&w*h<=8192**2&&(!input.transparent||hasAlpha))
  if(input.transparent){
    const {channels}=await sharp(image).stats()
    assert(channels.at(-1).min<32&&channels.at(-1).max>223,'Expected a cutout')
  }
  mkdirSync(dir,{recursive:true})
  const index=join(dir,'inputs.json'),list=existsSync(index)?json(index):{}
  const file=id+'.png',dest=join(dir,file)
  const entry={file,shape:[w,h,c],input,id:receipt.id??null,sha256}
  if(Object.hasOwn(list,id))assert.deepEqual(list[id],entry,'This source name already belongs to a different job')
  if(existsSync(dest))assert.equal(fileHash(dest),sha256,'Different existing source')
  else writeFileSync(dest,readFileSync(image),{flag:'wx'})
  list[id]=entry
  const next=join(dir,'.inputs-'+process.pid+'.json')
  save(next,list);renameSync(next,index)
  return {file,shape:entry.shape,sha256}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert(process.argv.length===5,'Provide destination folder, short name and cached job folder')
  console.log(await retain(...process.argv.slice(2)))
}
