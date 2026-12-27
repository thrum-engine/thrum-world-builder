// Use a trusted local Thrum checkout. No changes to the engine or GPU
// access are needed. Compare decisions, then the three uploaded weights.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {copyFileSync,mkdtempSync,rmSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {tools,fileHash} from '../files.mjs'
import {coverage,radial,referenceFocal,tierIndex,referenceFor} from '../foliage-detail.mjs'

const engine=process.env.THRUM_ROOT
assert.equal(referenceFor(engine),radial,'Set THRUM_ROOT to a Thrum checkout with radial foliage')
const dir=mkdtempSync(join(process.env.THRUM_RUN||tmpdir(),'tier-proof-'))
try{
  const file=join(engine,'crates/thrum-asset-gpu/src/foliage/tiers.rs')
  copyFileSync(file,join(dir,'tiers.rs'))
  copyFileSync(join(tools,'integration/tier-probe.rs'),join(dir,'probe.rs'))
  execFileSync(process.env.RUSTC||'rustc',['--edition=2024','probe.rs','-o','probe'],{cwd:dir,stdio:'inherit'})
  const result=execFileSync(join(dir,'probe'),[],{encoding:'utf8',maxBuffer:12<<20})
  const bytes=Buffer.alloc(13*28)
  for(let i=0;i<13;i++)bytes.writeBigUInt64LE(BigInt.asUintN(64,BigInt(i)*12345678901234567891n),28*i)
  const cases=[[72,40,12],[50,47,26],[86,42,20],[86,42,20]].map((limits,i)=>{
    const distance=px=>referenceFocal(58)*3/px
    const counts=i===3?[7,9,11]:[7,9,13]
    const draws=limits.map((px,j)=>({bank:[0,counts[j]],band:[3,.5,j?distance(limits[j-1]):0,distance(px)]}))
    const impostors=i<2?[]:[i===2?{bank:[0,13],threshold:20}:{bank:[0,13],threshold:21.5,transition:[18.5,21.5]}]
    const {index,cutoffs}=tierIndex({draws,impostors,foliageReplay:radial},bytes)
    return {levels:[...draws,...impostors].map(d=>index.get(d)),cutoffs}
  })
  const q=x=>Math.round(x*65535)
  let checked=0,admitted=0,maxError=0
  for(const line of result.trim().split('\n')){
    const [i,level,slot,px,active,lo,hi,sink]=line.split(' ').map(Number)
    const {levels,cutoffs}=cases[i],sample={}
    assert.equal(coverage(levels[level][slot],slot,px,cutoffs,sample),!!active,line)
    checked++
    if(!active)continue
    admitted++
    maxError=Math.max(maxError,Math.abs(q(lo)-q(sample.lo)),Math.abs(q(hi)-q(sample.hi)),Math.abs(q(sink)-q(sample.sink)))
  }
  assert.equal(checked,800*(29*3+13+27+13))
  assert(maxError<=1,'Coverage error '+maxError+' quantisation units')
  console.log(JSON.stringify({reference:fileHash(file),checked,admitted,maxError}))
}finally{
  rmSync(dir,{recursive:true,force:true})
}
