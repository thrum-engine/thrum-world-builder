import {join,resolve} from 'node:path'
import {mkdtempSync,readFileSync,rmSync,statSync,writeFileSync,mkdirSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {stamp,tools,fileHash,save,publish,verify,json} from './files.mjs'
import {fullChain,compareChain} from './mips.mjs'

// A texture is cached by the source, compiler, conversion and mip hashes.
// An edit to one material should never recompress all of a game's textures.
export async function compress(kit,out,editor,files){
  const product=verify(kit)
  assert(editor,'Set GODOT_BIN to a Godot editor for BC7')
  const version=spawnSync(editor,['--version'],{encoding:'utf8'}).stdout?.trim()
  assert(version?.startsWith('4.'),'Godot 4 editor required')
  const tool=join(tools,'compress.gd')
  const script=[tool,join(tools,'compress.mjs'),join(tools,'mips.mjs')].map(fileHash)
  const table={}
  const base=resolve(out,'texture-cache')
  mkdirSync(base,{recursive:true})
  const scratch=mkdtempSync(join(base,'.encode-'))
  writeFileSync(join(scratch,'project.godot'),'config_version=5\n[application]\nconfig/name="Grove Offline"\n')
  try{
    for(const name of files){
      const digest=product.files[name],mips=product.files[name+'.mips']
      assert(digest,'Untracked source '+name)
      const format=name.includes('.normal.')?'BC5':'BC7'
      const key=format.toLowerCase()+'-'+stamp([version,script,name,digest,mips]),dir=join(base,key)
      const summary=await publish(dir,async folder=>{
        const ref=await fullChain(kit,name)
        const job={format,input:join(scratch,'input'),output:join(folder,'blocks'),decoded:join(scratch,'decoded'),width:ref.width,height:ref.height}
        const input=Buffer.from(ref.pixels)
        if(ref.mode==='mask'){
          // Keep the 0.5 contour as authored. Prevent compression error
          // from flipping low-confidence pixels across it.
          for(let i=3;i<input.length;i+=4)input[i]=input[i]<128?Math.min(input[i],109):Math.max(input[i],146)
        }
        writeFileSync(job.input,input)
        const jobPath=join(scratch,'job.json')
        save(jobPath,job)
        const result=spawnSync(editor,['--headless','--path',scratch,'--script',tool,'--',jobPath],{encoding:'utf8'})
        const log=result.stdout+'\n'+result.stderr
        assert(result.status===0&&log.includes('GROVE BLOCKS '+ref.levels.length)&&!log.includes('ERROR:'),name+' '+log.slice(0,600))
        assert.equal(statSync(job.output).size,ref.bc)
        const decoded=readFileSync(job.decoded)
        if(format==='BC5')for(let i=0;i<decoded.length;i+=4){
          const x=decoded[i]-127.5,y=decoded[i+1]-127.5
          decoded[i+2]=Math.round(127.5+Math.sqrt(Math.max(0,127.5**2-x*x-y*y)))
        }
        const levels=compareChain(ref,decoded)
        const report={key,source:digest,compiler:version,format,mode:ref.mode,width:ref.width,height:ref.height,
          bytes:ref.bc,rgbaBytes:ref.pixels.length,levels,files:{blocks:fileHash(job.output)}}
        return report
      })
      table[name]={...summary,path:join(dir,'blocks')}
    }
  }finally{rmSync(scratch,{force:true,recursive:true})}
  return table
}
export function summary(table){
  const maps=Object.values(table),levels=maps.flatMap(m=>m.levels),coarse=levels.filter(l=>Math.min(l.w,l.h)>=16)
  return {format:'BC7 + BC5',textures:maps.length,normalMaps:maps.filter(m=>m.format==='BC5').length,mips:levels.length,
    bytes:maps.reduce((a,m)=>a+m.bytes,0),rgbaBytes:maps.reduce((a,m)=>a+m.rgbaBytes,0),
    maxMeanNormalAngleDeg:Math.max(...coarse.map(l=>l.meanAngleDeg||0)),
    maxCoverageDifference:Math.max(...coarse.map(l=>Math.abs((l.before||0)-(l.after||0)))),
    maxChangedMask:Math.max(...coarse.map(l=>l.changed||0))}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [out,id,dest]=process.argv.slice(2)
  const kit=resolve(out,json(join(out,id+'.json')).kit)
  const maps=json(join(kit,'maps.json'))
  const table=await compress(kit,dest,process.env.GODOT_BIN,Object.keys(maps.textures))
  console.log(summary(table))
}
