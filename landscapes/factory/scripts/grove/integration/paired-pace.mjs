// Repeat two retained games through exactly the same camera path in ABBA
// order. Compare like-for-like builds without invalidating the cook cache.
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {copyFileSync,mkdirSync,mkdtempSync,writeFileSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import {loadavg} from 'node:os'
import assert from 'node:assert/strict'
import {json,fileHash,save,stamp} from '../files.mjs'
import {retainedScene} from '../lens.mjs'
import {timed,footprint} from '../native.mjs'

const camera=({eye,at,fov,width,height})=>[eye,at,fov,width,height]
const times=s=>s.map(p=>p.elapsedUs*.001).sort((a,b)=>a-b)
const percentile=(v,p)=>v[Math.floor(p*v.length)]
export function summary(data){
  const frames=data.samples.length
  assert(frames===data.summary.frames&&frames>=2&&!data.summary.omissions&&data.summary.finish.grounded)
  const wall=times(data.samples)
  assert(wall.every(x=>Number.isFinite(x)&&x>=0))
  assert.equal(wall[Math.floor(frames*.95)],data.summary.p95Us*.001)
  const mean=key=>data.samples.reduce((a,b)=>a+b[key],0)/frames
  return {path:stamp(data.samples.map(camera)),frames,fps:data.summary.fps,meanMs:mean('elapsedUs')/1000,
    p50:percentile(wall,.5),p95:percentile(wall,.95),p99:percentile(wall,.99),slowest:wall.at(-1),
    averageSubmitMs:mean('submitUs')/1000,deviceBytes:Math.max(...data.samples.map(q=>q.residentDeviceBytes))}
}
export function ABBA(bin,dirs,out){
  assert(dirs.length===2)
  const hash=fileHash(bin)
  const scenarios=dirs.map(dir=>{
    const base=resolve(dir,'../../..')
    const r=json(join(dir,'receipt.json'))
    assert(r.mode==='pace'&&r.consumer.binary===hash,'Choose a native pace built with the supplied host binary')
    const source=join(dir,'measure.json')
    assert.equal(fileHash(source),r.hash)
    const {exhibit,scene}=retainedScene(base,dir,r,r.delivery.id)
    const {publication}=json(join(exhibit,'projection.json'))
    assert.equal(publication.head,r.store)
    const store=join(exhibit,publication.final?'final-store':'store')
    const env={...process.env,THRUM_ASSET_STORE:store,GROVE_SCENE_DATA:exhibit,GROVE_NO_TIMING:'1'}
    delete env.GROVE_SCATTER
    if(r.scatter){
      assert.match(r.scatter.version,/^[0-9a-f]{20}$/)
      env.GROVE_SCATTER=join(base,'scatter',r.scatter.version)
    }
    const manifest=join(dir,'scene.json')
    return {env,manifest,local:!!scene.localBank,original:summary(json(source)),dir,projection:r.projection,extent:scene.extent}
  })
  const expected=scenarios[0].original.path
  assert.equal(expected,scenarios[1].original.path,'Capture the same eyes, lenses, output sizes and frame count')
  mkdirSync(out,{recursive:true})
  const root=mkdtempSync(join(out,'paired-'))
  const results=[]
  for(const [i,which] of [0,1,1,0].entries()){
    const {env,manifest,projection}=scenarios[which]
    const sub=join(root,String(i))
    mkdirSync(sub)
    if(scenarios[which].local)copyFileSync(join(scenarios[which].dir,'plants.bin'),join(sub,'plants.bin'))
    const [cmd,args]=timed(bin,[manifest,sub,'pace'])
    const before=loadavg()[0]
    const child=spawnSync(cmd,args,{env,timeout:3600000,encoding:'utf8',maxBuffer:16000000})
    const after=loadavg()[0]
    writeFileSync(join(sub,'run.log'),(child.stdout||'')+'\n'+(child.stderr||''))
    if(child.error)throw child.error
    assert.equal(child.status,0,'Check '+join(sub,'run.log'))
    const report=summary(json(join(sub,'measure.json')))
    assert.equal(report.path,expected,'Playback diverged')
    const row={i,which,projection,...report,...footprint(child.stderr),hostLoad:[before,after]}
    results.push(row)
    console.log(JSON.stringify({root,...row}))
    save(join(root,'runs.json'),{binary:hash,scenarios:scenarios.map(({dir,projection,original})=>({dir,projection,original})),results})
  }
  return {root,results}
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert.equal(process.argv.length,6,'Pass the trusted native game binary, two retained pace runs and output directory')
  const [bin,a,b,out]=process.argv.slice(2).map(p=>resolve(p))
  ABBA(bin,[a,b],out)
}

