// Match measured player samples before discussing a performance change.
// Do not add pass times or subtract their span to invent a queue duration.
import {join,basename} from 'node:path'
import {existsSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {json,fileHash,sha} from './files.mjs'
import {footprint} from './native.mjs'
import {compareBrowser} from './browser-compare.mjs'

const rounded=v=>+v.toFixed(3)
const key=x=>sha(JSON.stringify(x))
function quantile(values,k){
  if(!values.length)return null
  return values[Math.max(0,Math.ceil(k*values.length)-1)]
}
export function summary(data){
  const values=data.filter(Number.isFinite).sort((a,b)=>a-b)
  return {count:values.length,p50:quantile(values,.5),p95:quantile(values,.95),peak:values.at(-1)??null}
}
export function observe(dir){
  const file=join(dir,'measure.json'),manifest=join(dir,'scene.json')
  const {summary:s,samples:rows}=json(file)
  const {draws,...scene}=json(manifest)
  const rec=join(dir,'receipt.json'),receipt=existsSync(rec)?json(rec):null
  const hash=fileHash(file)
  if(receipt){
    assert.equal(receipt.hash,hash,'Measure has changed')
    assert.equal(receipt.manifest,fileHash(manifest),'Inputs have changed')
  }
  assert.equal(s.frames,rows.length)
  assert.equal(s.omissions,0)
  assert(rows.length>0&&rows.every((r,i)=>r.width>0&&r.height>0&&r.elapsedUs>0&&
    r.move?.grounded&&(!i||r.order===rows[i-1].order+1)),'Broken submission or unsupported player')
  const path=key(rows.map(r=>[r.tick,r.width,r.height,r.eye,r.move.foot]))
  const workload=key(rows.map(r=>[r.draw?.geometryFoliage,r.draw?.trianglesFoliage,r.draw?.visibleCells,r.draw?.directDraws]))
  const stats=f=>summary(rows.map(f))
  const times=Object.fromEntries(['elapsedUs','submitUs','encodeUs','latencyUs','tickUs','uploadUs','extractUs','gpuSpanUs'].map(k=>[k,stats(v=>v[k])]))
  const memory=Object.fromEntries(['residentDeviceBytes','hostUploadBytes','geometryBytes','stagingBytes','currentStageBytes','detailBytes','maxCopy','lastCopy']
    .map(k=>[k,stats(v=>v[k]??v.draw?.[k])]))
  const encode={}
  for(const name of ['prepare','scene','output','finish','submit']){
    encode[name]={threadUs:stats(r=>r.recording?.[name]?.threadNs/1000),wallUs:stats(r=>r.recording?.[name]?.wallNs/1000)}
  }
  const cover={}
  for(const k of ['visibleCells','geometryFoliage','trianglesFoliage','casters','visibleMeshlets','directDraws'])cover[k]=stats(r=>r.draw?.[k])
  const errors=rows.filter(v=>v.timingFault)
  assert.equal(s.timed,times.gpuSpanUs.count,'GPU interval is incomplete')
  const run=join(dir,'run.log')
  const actual=existsSync(run)?footprint(readFileSync(run,'utf8')):null
  return {name:basename(dir),hash,manifest:fileHash(manifest),recipe:key(scene),draws:key(draws),
    workload,path,build:receipt?.consumer?.revision??null,store:receipt?.store??null,
    frames:s.frames,depth:s.depth,warmup:s.warmup,diagnostics:s.diagnostics,timestamps:s.timestamps,
    faults:errors.length,fps:rounded(s.fps),frameMs:[s.p50Us/1000,s.p95Us/1000,s.maxUs/1000],
    times,encode,cover,memory:{...actual,...memory,textureBytes:stats(r=>r.draw?.drawResidency?.textures),
      instanceBytes:stats(r=>r.draw?.drawResidency?.instances),surfaceBytes:s.surfaceBytes}}
}
export function compare(dirs){
  assert(dirs.length&&new Set(dirs).size===dirs.length,'Give unique Thrum measure or pace directories in capture order')
  const web=dirs.map(d=>join(d,'receipt.json')).map(f=>existsSync(f)&&json(f).renderer==='Thrum / Chrome WebGPU')
  if(web.some(Boolean)){
    assert(web.every(Boolean),'Compare Chrome and native routes separately')
    return compareBrowser(dirs)
  }
  const runs=dirs.map(observe)
  const same=k=>runs.every(r=>r[k]===runs[0][k])
  for(const k of ['path','frames','warmup','depth','build','diagnostics'])assert(same(k),'Unmatched '+k)
  const report={runs,sameRecipe:same('recipe'),sameContent:same('draws')&&same('store'),sameWorkload:same('workload'),
    sameTimestamps:same('timestamps'),units:'Whole frame milliseconds p50, p95, max. Device and process memory overlap. Missing samples have null statistics.'}
  if(runs.length===4){
    const [a,b,c,d]=runs
    const twin=(x,y)=>['manifest','store','timestamps','workload'].every(k=>x[k]===y[k])
    const delta=(x,y)=>x.frameMs.map((v,i)=>rounded(v-y.frameMs[i]))
    if(twin(a,d)&&twin(b,c)){
      const first=delta(b,a),second=delta(c,d),repeat=[delta(d,a),delta(c,b)]
      const spread=first.map((_,i)=>Math.max(...repeat.map(a=>Math.abs(a[i]))))
      report.paired={BminusAms:[first,second],unchangedMs:repeat,
        clearsRepeatVariation:first.map((v,i)=>v*second[i]>0&&Math.min(Math.abs(v),Math.abs(second[i]))>spread[i]),
        note:'Two orders and a repeat are diagnostic only. Verify matched images independently.'}
    }
  }
  return report
}
