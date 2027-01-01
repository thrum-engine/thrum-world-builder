// Standalone texture audits can still inspect an existing offline cooker
// store. Game compilation and publishing live in sdk.mjs.
import {join} from 'node:path'
import {readFileSync,readdirSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import assert from 'node:assert/strict'
import {checkCook} from './probe.mjs'
import {save,fileHash} from './files.mjs'

export const keyOf=f=>f.replace(/(\.(cutout|linear))?(\.map)?\.(png|jpg|glb)$/,'')

export function storeReport(store){
  const profiles={},magic='ab4b5458203230bb0d0a1a0a'
  for(const prefix of readdirSync(join(store,'cas'))){
    const sub=join(store,'cas',prefix)
    for(const file of readdirSync(sub)){
      const buffer=readFileSync(join(sub,file))
      if(buffer.subarray(0,12).toString('hex')!==magic)continue
      const fmt=buffer.readUInt32LE(12),width=buffer.readUInt32LE(20),height=buffer.readUInt32LE(24)
      const levels=buffer.readUInt32LE(40),expected=1+Math.floor(Math.log2(Math.max(width,height)))
      assert.equal(levels,expected,'Incomplete texture mip chain')
      const kind=({37:'RGBA8',43:'RGBA8',145:'BC7',146:'BC7',157:'ASTC4x4',158:'ASTC4x4'})[fmt]
      assert(kind,'Unexpected KTX2 format '+fmt)
      let total=0
      for(let j=0;j<levels;j++){
        const w=Math.max(1,width>>j),h=Math.max(1,height>>j)
        const size=Number(buffer.readBigUInt64LE(88+24*j))
        assert.equal(size,kind==='RGBA8'?w*h*4:Math.ceil(w/4)*Math.ceil(h/4)*16)
        total+=size
      }
      const p=profiles[kind]??={files:0,levels:0,payload:0,bytes:0,srgb:0}
      p.files++;p.levels+=levels;p.payload+=total;p.bytes+=buffer.length
      if([43,146,158].includes(fmt))p.srgb++
    }
  }
  return profiles
}
export function cook(result,cooker,final=false){
  const {dir,expected}=result,source=join(dir,'source')
  const store=join(dir,final?'final-store':'store')
  const run=args=>{
    const p=spawnSync(cooker,args,{encoding:'utf8',maxBuffer:8<<20,env:{...process.env,RAYON_NUM_THREADS:'4'}})
    if(p.error)throw p.error
    if(p.status!==0)throw Error(p.stderr.slice(-1400)+' '+p.stdout.split('\n').filter(s=>s.includes('failed')||s.includes('refused')).slice(0,4).join('\n')+' '+p.stdout.slice(-500))
    return p.stdout
  }
  const digest=fileHash(cooker)
  const runs=[]
  let total
  for(let i=0;i<2;i++){
    const counts=checkCook(run(['cook',source,store,...(final?['--final']:[])]))
    const seen=counts.cooked+counts.reused
    assert(seen>=expected,'Expected at least '+expected+' cooked entries, got '+seen)
    if(i===0)total=seen
    else{
      assert.equal(seen,total)
      assert.equal(counts.reused,total)
    }
    runs.push(counts)
  }
  const [generation,head,count]=run(['read-publication',store]).trim().split(/\s+/)
  assert.equal(+count,total)
  const publication={generation,head,entries:+count,runs}
  const profiles=storeReport(store)
  assert.equal(Object.keys(profiles).length,3)
  for(const meta of Object.values(profiles))assert.equal(meta.files,result.textureCount,'Unexpected unique texture count')
  const receipt={cooker:digest,final,...publication,profiles}
  save(join(dir,final?'final-publication.json':'publication.json'),receipt)
  return receipt
}
