// Pair one rigid quad with the same mesh in a foliage batch. Built against
// the small hemisphere fixture so feedback can travel without game content.
import {join,resolve} from 'node:path'
import {mkdirSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {json,save,sha,fileHash} from '../files.mjs'
import sharp from 'sharp'

const [input,target,probe]=process.argv.slice(2)
const root=resolve(input),out=resolve(target),binary=resolve(probe)
const src=json(join(root,'probe.json')),rows=[],images=[]
mkdirSync(out,{recursive:true})
for(const kind of ['rigid','solid-batch','leaf-batch']){
  const pair=[]
  for(const on of [false,true]){
    const conf=structuredClone(src),draw=conf.draws[0]
    conf.grove={indexed:true,detail:on}
    conf.shots=[src.shots[0]]
    conf.settle=22
    draw.mesh='flat'
    draw.rough=.937
    draw.cutout=kind==='leaf-batch'
    if(kind==='rigid'){delete draw.mask;delete draw.instances}
    const name=kind+(on?'-hook':'-base'),file=join(out,name+'.json'),dir=join(out,name)
    save(file,conf)
    const env={...process.env,THRUM_ASSET_STORE:join(root,'store'),GROVE_SCENE_DATA:root}
    const log=execFileSync(binary,[file,dir,'stills'],{env,stdio:['ignore','pipe','pipe']})
    writeFileSync(join(dir,'stdout.log'),log)
    const image=join(dir,'00000.png')
    const {data,info:{width,height}}=await sharp(image).removeAlpha().raw().toBuffer({resolveWithObject:true})
    pair.push(data)
    const mid=3*((height>>1)*width+(width>>1))
    images.push({input:await sharp(image).resize(352,198).png().toBuffer(),top:Math.floor(images.length/2)*201,left:on?355:0})
    rows.push({name,sha256:sha(data),rgb:[...data.slice(mid,mid+3)]})
  }
  rows.at(-1).changedPixels=0
  for(let i=0;i<pair[0].length;i+=3)if(pair[0][i]!==pair[1][i]||pair[0][i+1]!==pair[1][i+1]||pair[0][i+2]!==pair[1][i+2])rows.at(-1).changedPixels++
}
const report={binary:fileHash(binary),source:fileHash(join(root,'probe.json')),rows}
save(join(out,'batch-material.json'),report)
await sharp({create:{width:707,height:600,channels:3,background:'#191e22'}}).composite(images).png().toFile(join(out,'pair.png'))
console.log(JSON.stringify(rows.map(({name,rgb,changedPixels})=>[name,rgb,changedPixels])))

